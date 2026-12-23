# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Star colour measured from the stack: each star's total light per channel, a white point from Sun-like stars,
and the colour painted back onto the star layer.

Why this is needed: a refractor brings blue to a slightly different focus, so a star's blue light is spread into a
wide halo while red and green stay in the core. The colour of the core alone is too red, and the halo is too
blue. The star's true colour is the ratio of its *total* light in each channel, core and halo together. In a
crowded field the halos overlap, so each star's light has to be separated from its neighbours'.

Method (milestone 3 Phase A, recipes ``validation/m3/findings.md``):

1. `gaia_stars`: catalogue positions on the image (Gaia DR3, moved to the date of the image).
2. `psf_model`: the PSF per channel, measured on isolated stars, varying across the field.
3. `star_fluxes`: every catalogue star fitted at once at its known position (so neighbours' light is assigned to
   them), then each star's fitted flux plus its own leftover light inside a small circle (so a star whose shape
   differs a little from the average PSF is still measured correctly).
4. `sun_white` and `shrink`: colour t = ln(B/R); white is the median colour of isolated Sun-like stars; faint,
   noisy stars are pulled toward white by their own noise.
5. `paint` and `apply`: each star's colour is written onto its pixels; a much brighter star paints over the faint
   stars inside its halo; luminance is unchanged.

Gaia is used to place the stars and to choose the Sun-like reference stars. It never sets a star's colour.

Left out on purpose, each measured in Phase A against Gaia on real fields and on synthetic twins:

- averaging the colours of close pairs (and its ``pair_good`` repair): the joint fit separates pairs instead;
  averaging greyed out real colour differences.
- a white from the 200 brightest stars, then a per-image white shift: replaced by `sun_white`, which needs no
  tuning per image.
- clamping t to a percentile range: it hid measurement errors rather than fixing them.
- the clipped-core wing ring: the fit leaves clipped pixels out and uses the wings directly.
- capping blue at max(R, G) in star halos (the older M31 recipe): it removed real colour. The hottest stars kept
  79 % of their blue, and after re-whitening red stars were shifted +0.07 in t.

Where it fails: catalogue positions off by more than ~1 px (a bad plate solve; `star_fluxes` warns); stars fully
clipped out to their wings (NaN); very crowded cores (the Double Cluster h core still scatters ~0.07 in t after the
far-halo fix, against 0.13 in Phase A); close Gaia doubles (0.2-0.7 px apart) and stars inside a much brighter star's
glow, which take that star's colour by design (`paint_over`).
"""

from dataclasses import dataclass

import numpy as np
from astropy.nddata import NDData
from astropy.stats import SigmaClip, mad_std
from astropy.table import Table
from photutils.background import Background2D, MedianBackground
from photutils.psf import GriddedPSFModel
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

PSF_RADIUS = 45
"""PSF stamp half-width, px. Phase A (bench.py): 30 px stamps cut off the Evolux 62ED's blue halo, whose B/R is still
6-7x the core's beyond 10 px on the Double Cluster. Wider optics may need more; the radius is a parameter."""
ISOLATION_PX = 50.0
"""A PSF star has no catalogue star brighter than its own G + ISOLATION_DMAG within this many px: the stamp radius plus
the 5 px Phase A used (bench.isolated), so no neighbour's core falls in the stamp."""
ISOLATION_DMAG = 4.0
"""Neighbours fainter than this (< 2.5 % of the star's flux) are allowed in a PSF star's stamp (Phase A)."""
STARS_PER_CELL = 100
"""Stars stacked into each grid point's PSF: the nearest usable stars to that point. Phase A stacked 100 per zone; on M33
100 per point gave colour scatter 0.0457 against 0.0461 with 30 (Phase B, b_flux_diag.py)."""
MIN_PSF_STARS = 30
"""Fewer usable stars than this (or than stars_per_cell, if smaller): no PSF. Phase A needed 30 per zone for a stable halo
(fewer -> it used the whole field's stars)."""
PSF_MIN_SNR = 50.0
"""A PSF star's peak is at least this many sky sigmas above the sky (Phase A kept stars with a 50-sigma total)."""
SAT_PERCENTILE = 99.999
SAT_FRACTION = 0.98
"""Default saturation level: the 99.999th percentile of each channel (the plateau of clipped star cores in a stack)
x 0.98, checked on the Phase A fields (bench.model). Pass `sat` when the camera's level is known."""
LINEAR_FRACTION = 0.5
"""PSF stars peak below this fraction of saturation, clear of the sensor's non-linear top (Phase A, bench.model)."""
CENTROID_RADIUS = 5
"""PSF stamps are centred on the green centroid within this radius, px (Phase A, bench.model)."""
SHIFT_ORDER = 3
"""Spline order of the sub-pixel centring shift. Phase A shifted bilinearly (order 1), which softens the core: 3 % of a
3.5 px FWHM core moved out of the central 3 px (tests)."""
EDGE_RING = 4
"""PSF stamps: the sky is the median of the outer EDGE_RING px of each stamp (Phase A, bench.model)."""
SKY_BOX = 64
"""Background2D box, px: about the prototype's 65 px smoothing (psf_fit.background), larger than a star's halo
core and small enough to follow a galaxy's disk."""
SKY_MASK_R = 10
"""Catalogue stars are masked out to this radius, px, before the sky is measured (Phase A, psf_fit.background)."""
SKY_EXCLUDE_PERCENT = 50.0
"""A sky box is used when at most this share of it is masked; photutils fills the others from their neighbours. Its
default (10 %) leaves no box in a cluster core or a dense star field (tests: one star per 60 px)."""
GAIA_EPOCH = 2016.0
"""Gaia DR3 reference epoch (Gaia Collaboration, Vallenari et al. 2023)."""
FIT_RADIUS = 12
"""Pixels within this radius of each star enter the joint fit (core and inner halo; Phase A psf_fit.R_FIT). The fitted
flux is the PSF's whole-stamp total, so the outer halo is accounted for by the PSF model itself."""
FIT_DEPTH = 2.0
"""The fit models stars this many magnitudes fainter than the faintest scored star. Phase A, Double Cluster: adding Gaia
stars G 14-16 to a G <= 14 score cut the colour scatter 0.100 -> 0.082 (0.15-0.35 deg from the core 0.106 -> 0.064):
unmodelled faint stars put their light into their neighbours' circles."""
CLIP_FRACTION = 0.95
"""Pixels at or above this fraction of the saturation level are left out of the fit (Phase A psf_fit)."""
MIN_WING = 0.05
"""A star whose unclipped fit pixels hold less of its PSF than this is not measured (NaN): its flux would be
extrapolated 20x or more from the faint wing."""
R_MIN = 4.0
"""Smallest circle, px. Phase A: below 4 px the circle misses the leftover of a 2-3 px HFR core (Hyades r 4 was right,
r 3 was not tried)."""
CIRCLE_SIGMA = 3.0
"""Default circle: as far out as the star's own modelled light (green) stays above this many sky sigmas, and no further
than half the way to its nearest comparable neighbour. Phase B Task 4 (recipes validation/m3/b_cap_result.txt): on
Hyades, DC, Pleiades, M33 and M31 it beat or tied each field's best fixed circle on four and missed M31 by 4 % scatter;
no single multiple of the HFR (2x, 3x, 4x) passed on any four. Rerun after the far-halo fix (b_cap2_result.txt): the
circle still matters (without it, scatter M33 0.079 vs 0.043, M31 0.057 vs 0.026, Pleiades 0.064 vs 0.029) and this rule
stays within rounding of each field's best fixed circle."""
NEIGHBOUR_DMAG = 2.0
"""For the circle, a neighbour is a star at most this much fainter (>= 16 % of the flux); fainter stars are fitted
and their leftover is small (Phase A psf_fit.nn_dist)."""
CLIP_GROW = 2
"""Pixels within this many px of a clipped pixel are also left out of the fit (survey pipelines grow their saturation
masks the same way). In a stack the ring round a clipped core
was clipped in some subs (seeing, tracking, registration) and reads low; the sensor itself is linear to the plateau:
unclipped stars up to 0.95 of it measure within 0.03 mag of Gaia on four G9 fields (recipes validation/m3/b_sat_trust.py).
Clipped stars' G flux vs Gaia (mag, + = too faint) at 0 / 1 / 2 / 3 / 5 px (validation/m3/b_clip_grow.py): Hyades (G80,
7 stars) +.17/+.17/.00/-.11/+.09; Double Cluster +.15/+.06/+.02/+.01/-.03; Pleiades (76 deeply clipped) +.56/+.26/+.12/
+.03/-.02; M33 +.14/+.05/+.05/+.04/+.08; M31 +.07/+.05/+.03/+.04/+.05. Unclipped stars do not change. The smear is set
by how far the stack wandered and how deep the clipping goes, not by the star's size: raise it for stacks with large
registration jitter or very saturated stars, 0 for a single frame."""
MAX_OFFSET_PX = 1.0
"""A median catalogue-to-star offset above this warns: the fit assumes the positions are right to a fraction of the core
(Phase A matched Gaia to 0.4 px)."""
SUN_RANGE = (0.72, 0.92)
"""Gaia BP-RP of "Sun-like" for the white point: the Sun's 0.82 (Casagrande & VandenBerg 2018) +- 0.10."""
WHITE_ISOLATION_PX = 40.0
"""White-point stars have no comparable neighbour within this many px (Phase A, diag_fit.to_t): a blend's colour is mixed."""
WHITE_MIN_STARS = 20
"""Fewer white-point stars than this raises. The median of 20 stars with Phase A's ~0.03-0.08 per-star scatter is good to
about 0.01-0.02 in t, well inside the 0.12 that the report card calls a colour."""
SHRINK_N_REF = 200
"""Brightest stars that set the natural spread of colours in `shrink` (the frozen recipe's 200)."""
PAINT_OVER = 30.0
"""Default flux ratio (3.7 mag) above which a bright star paints over the fainter stars inside its halo; stars closer
in brightness keep their own colour. The author's call (23 Dec 2026) from sheets at 10/20/30/50/100x of the Double Cluster
h core, the Trapezium and the Pleiades with the measured halo (recipes validation/m3/sheets/*_10-100.jpg): 30x keeps
faint stars of a visibly different colour distinct; 100x shows small stars that belong to a bright star's halo. Gaia
agrees (b_paint_zoom_po.py, stars freed going from 10x, own colour vs the colour they would be painted with): Pleiades
own colour closer for 90 % at 30x (median error 0.08 vs 0.51 in t), Double Cluster a tie (52-54 % up to 50x, the freed
stars there as blue as the giants). An earlier pass without the measured halo chose 10x: at 100x and up faint stars
inside bright glows showed as blue specks, the halo light the PSF model then missed."""
HALO_SIGMA = 1.0
"""A star's light is painted where it is above this many sky sigmas: below the noise the glow is not visible."""
HALO_RADIUS = 120
"""How far out the far halo is measured and drawn, px. On the Double Cluster (G9 + Evolux 62ED, 1.9"/px) a G 6 star's
halo is still 0.1 sky sigma at 100 px (recipes validation/m3/b_halo_proto.py). Scale it with the optics."""
HALO_STARS = 40
"""Brightest usable stars whose halos are stacked (median) into the far halo (the DC prototype used 40)."""
HALO_MIN_STARS = 5
"""Fewer usable bright stars than this: no far halo is measured and the PSF alone is used (a field without bright
stars has no far halos worth drawing)."""
HALO_JOIN_HFR = (2.0, 4.0)
"""Each bright star's halo is scaled, per channel, to the PSF over this range of radii (in HFR): out of the clipped
core, and still where the PSF stars measure the PSF well (no negative pixels inside 12 px on the DC)."""
HALO_ISOLATION_PX = 30.0
HALO_ISOLATION_DMAG = 1.0
"""A halo star has no star brighter than its own G + HALO_ISOLATION_DMAG within HALO_ISOLATION_PX (DC prototype)."""
HALO_MASK_PX = 8.0
"""Other stars are masked within this many px when a halo is measured (the clipped ring means drop the rest)."""
HALO_SKY_RING = 10
"""A halo star's sky is the median of the outer HALO_SKY_RING px of its stamp."""
HALO_RENDER_SIGMA = 0.05
"""A star's far halo is drawn when its light at `halo_from` is above this many sky sigmas (fainter halos are far below
the noise everywhere and cost time)."""


@dataclass(frozen=True)
class PsfModel:
    psf: tuple  # one photutils GriddedPSFModel per channel (R, G, B); flux = light within the stamp
    sat: np.ndarray  # saturation level per channel
    noise: np.ndarray  # sky noise per pixel, per channel
    hfr: float  # green half-flux radius at the field centre, px
    radius: int  # stamp half-width, px
    used: tuple  # per grid point, the indices (into `stars`) of the stars stacked into its ePSF
    halo: np.ndarray | None = None  # (n, 3) light per pixel in 1 px rings for unit flux, measured on bright stars
    halo_from: float = FIT_RADIUS  # beyond this radius stars are drawn with `halo`, inside it with `psf`


def sky(img, xy, *, box=SKY_BOX, mask_r=SKY_MASK_R):
    """Sky background and noise per channel, with the catalogue stars masked (photutils Background2D).

    Parameters
    ----------
    img : (H, W, 3) array
        Linear stack.
    xy : (n, 2) array
        Star positions, px.
    box : int
        Background box, px.
    mask_r : float
        Radius masked round each star, px.

    Returns
    -------
    (background (H, W, 3) float32, noise (3,))

    Example
    -------
    >>> bg, noise = sky(img, np.c_[stars["x"], stars["y"]])
    """
    H, W = img.shape[:2]
    mask = np.zeros((H, W), bool)
    r = int(np.ceil(mask_r))
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    disc = np.hypot(yy, xx) <= mask_r
    for x, y in np.rint(np.asarray(xy)).astype(int):
        y0, y1, x0, x1 = max(y - r, 0), min(y + r + 1, H), max(x - r, 0), min(x + r + 1, W)
        if y0 < y1 and x0 < x1:
            mask[y0:y1, x0:x1] |= disc[y0 - y + r : y1 - y + r, x0 - x + r : x1 - x + r]
    bg = np.empty((H, W, 3), np.float32)
    noise = np.empty(3)
    for c in range(3):
        b = Background2D(
            img[..., c],
            box,
            mask=mask,
            filter_size=3,
            sigma_clip=SigmaClip(3.0),
            bkg_estimator=MedianBackground(),
            exclude_percentile=SKY_EXCLUDE_PERCENT,
        )
        bg[..., c] = b.background
        noise[c] = b.background_rms_median
    return bg, noise


def _isolated(xy, g, px, dmag):
    ok = np.ones(len(xy), bool)
    for i, js in enumerate(cKDTree(xy).query_ball_point(xy, px)):
        ok[i] = not any(j != i and g[j] < g[i] + dmag for j in js)
    return ok


def psf_model(
    img,
    stars,
    *,
    grid=3,
    stars_per_cell=STARS_PER_CELL,
    radius=PSF_RADIUS,
    isolation_px=ISOLATION_PX,
    isolation_dmag=ISOLATION_DMAG,
    sat=None,
    halo_radius=HALO_RADIUS,
    halo_stars=HALO_STARS,
) -> PsfModel:
    """Measure the PSF per channel on isolated stars, on a grid x grid set of points across the field.

    Each grid point's PSF stacks the `stars_per_cell` usable stars nearest to it: each stamp's sky (its edge)
    removed, all channels shifted by the green centroid, each channel divided by its own total, then the median
    (Phase A's method, bench.model). Between the points photutils' GriddedPSFModel interpolates. A refractor's halo changes across the field
    (Phase A: Pleiades blue halo x4 at the centre, x2 at the edge), so `grid` = 1 is only right for small fields.

    Parameters
    ----------
    img : (H, W, 3) array
        Linear stack, sky not subtracted.
    stars : table
        Catalogue stars on the image, columns ``x``, ``y``, ``g`` (as `gaia_stars` returns them).
    grid : int
        PSF points per side.
    stars_per_cell : int
        Stars stacked per grid point.
    radius : int
        Stamp half-width, px.
    isolation_px, isolation_dmag : float
        PSF stars have no catalogue star brighter than G + `isolation_dmag` within `isolation_px`.
    sat : 3 floats, optional
        Saturation level per channel; default from the data (`SAT_PERCENTILE`, `SAT_FRACTION`). On data with no
        clipped stars (HDR, synthetic) pass the real level, or the brightest half of the stars is left out.

    Limits
    ------
    - Each stamp's sky is the median of its outer `EDGE_RING` px, so halo light at and beyond `radius` is not in
      the model. Every star loses the same share, so colours shift by one constant that the white point removes;
      make `radius` larger if the halo is still bright at the stamp edge.
    - Each grid point's ePSF is the mean PSF of the stars stacked there. In a sparse field those stars spread far
      from the point and the model follows the field less closely (tests: 10 stars per point were needed on a
      field with one star per 140 px).

    Why not photutils' EPSFBuilder (milestone 3 Phase B, recipes ``validation/m3/b_flux_diag.py``): measured with
    `star_fluxes` on the real M33 stack (circle 6 px, same stars, same grid), EPSFBuilder's per-channel PSFs give
    a colour scatter of 0.058 against Gaia BP-RP, this stacking 0.045. EPSFBuilder centres and fits each channel on
    its own; shifting every channel by the green centroid keeps the channels registered to each other, which is
    what a colour needs. photutils' GriddedPSFModel is kept for the layout: Phase A's radial zones did a little
    better on M33 (0.043), but a grid also follows tilted or off-axis optics, which radial zones cannot.

    Example
    -------
    >>> model = psf_model(img, gaia_stars(wcs, img.shape, g_max=14, epoch=2026.95))
    >>> model.hfr
    2.7
    """
    if int(grid) < 1 or int(stars_per_cell) < 1:
        raise ValueError(f"grid and stars_per_cell must be >= 1 (got {grid}, {stars_per_cell})")
    img = np.asarray(img, np.float32)
    H, W = img.shape[:2]
    xy = np.c_[np.asarray(stars["x"], float), np.asarray(stars["y"], float)]
    g = np.asarray(stars["g"], float)
    bg, noise = sky(img, xy)
    if sat is None:
        sat = np.array([np.percentile(img[::3, ::3, c], SAT_PERCENTILE) for c in range(3)]) * SAT_FRACTION
    sat = np.asarray(sat, float)
    m = radius + 3  # the stamp plus the 2 px the centring shift needs
    inside = (xy[:, 0] >= m) & (xy[:, 1] >= m) & (xy[:, 0] < W - m) & (xy[:, 1] < H - m)
    use = inside & _isolated(xy, g, isolation_px, isolation_dmag)
    for i in np.nonzero(use)[0]:
        X, Y = np.rint(xy[i]).astype(int)
        peak = img[Y - 2 : Y + 3, X - 2 : X + 3].reshape(-1, 3).max(0)
        use[i] = np.all(peak < LINEAR_FRACTION * sat) and peak[1] - bg[Y, X, 1] > PSF_MIN_SNR * noise[1]
    k = np.nonzero(use)[0]
    if len(k) < min(stars_per_cell, MIN_PSF_STARS):
        raise ValueError(
            f"{len(k)} usable stars for the PSF, need {min(stars_per_cell, MIN_PSF_STARS)} (isolated, unclipped, bright enough)"
        )
    n_stack = min(stars_per_cell, len(k))  # sparse fields: fewer stars per point, each spread wider (see Limits)
    pts = [((i + 0.5) * W / grid, (j + 0.5) * H / grid) for j in range(grid) for i in range(grid)]
    planes = [[] for _ in range(3)]
    used = []
    tree = cKDTree(xy[k])
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1].astype(float)
    edge = np.hypot(yy, xx) > radius - EDGE_RING
    core = np.hypot(yy, xx) <= CENTROID_RADIUS
    for px, py in pts:
        near = k[np.atleast_1d(tree.query([px, py], n_stack)[1])]
        used.append(near)
        stack = []
        for x, y in xy[near]:
            X, Y = int(np.rint(x)), int(np.rint(y))
            q = img[Y - radius - 2 : Y + radius + 3, X - radius - 2 : X + radius + 3].astype(np.float32)
            # local sky from the stamp's edge (Phase A bench.model): a wider sky estimate would take the halo for sky
            q = q - np.median(q[2:-2, 2:-2][edge], 0)
            gc = np.clip(q[2:-2, 2:-2, 1], 0, None) * core
            cy, cx = (gc * yy).sum() / gc.sum(), (gc * xx).sum() / gc.sum()
            # every channel shifted by the green centroid: the channels keep their offsets from each other
            q = ndi.shift(q, (-cy, -cx, 0), order=SHIFT_ORDER, mode="nearest")
            q = q[2:-2, 2:-2]
            stack.append(q / q.sum((0, 1)))
        p = np.median(stack, 0)
        for c in range(3):
            planes[c].append(p[..., c] / p[..., c].sum())
    psf = tuple(GriddedPSFModel(NDData(np.array(planes[c]), meta={"grid_xypos": pts, "oversampling": 1})) for c in range(3))
    xc, yc = W / 2, H / 2
    p = psf[1].evaluate(xx + xc, yy + yc, 1.0, xc, yc).ravel()
    r = np.hypot(yy, xx).ravel()
    o = np.argsort(r)
    cum = np.cumsum(p[o]) / p.sum()
    hfr = float(np.interp(0.5, cum, r[o]))
    halo = _measure_halo(img, xy, g, psf, hfr, sat, int(halo_radius), int(halo_stars))
    # past the join range the bright stars measure the wings better than the faint PSF stars do
    return PsfModel(psf, sat, noise, hfr, int(radius), tuple(used), halo, HALO_JOIN_HFR[1] * hfr if halo is not None else FIT_RADIUS)


def _measure_halo(img, xy, g, psf, hfr, sat, R, n_stars):
    """The far halo per channel from the brightest isolated stars whose core reaches LINEAR_FRACTION of saturation (the
    stars the PSF leaves out): 3-sigma clipped ring means about the true centre (other stars masked, sky from the
    stamp edge), each channel scaled to the PSF over `HALO_JOIN_HFR`, median over stars. -> (R + 1, 3) light per pixel for
    unit flux, or None with fewer than `HALO_MIN_STARS` usable stars.

    The PSF stars are unclipped, so faint: beyond a few HFR their halo is under the noise and the stamp-edge sky makes
    it negative. The bright stars' wings are far above the noise there, and only their clipped cores are lost, which
    the join range avoids. On the Double Cluster this halo (B/R 4.8 at 15 px) took the stars inside bright glows from
    19.9 % to 12.3 % wrong side (recipes validation/m3/b_halo_proto.py).

    This is the standard extended-PSF recipe (Infante-Sainz, Trujillo & Roman 2020, MNRAS 491, 5317; Gnuastro's
    astscript-psf-stamp / -scale-factor / -unite): bright stars for the wings, faint ones for the core, one scaled to the
    other over a ring of radii and joined at a radius. Differences: the halo here is a radial profile, not a 2-D stamp
    stack (no spikes or ghosts; the DC halo is round to ellipticity 0.04, validation/m3/b_halo_sectors.py), the scale is
    a ratio of ring sums rather than a clipped median of pixel ratios, and it runs per colour channel. Gnuastro itself is
    C and POSIX shell (GPL-3, no native Windows build), so it is not a dependency of this pure-Python package."""
    H, W = img.shape[:2]
    yy, xx = np.mgrid[-R : R + 1, -R : R + 1].astype(float)
    rr = np.hypot(yy, xx)
    join = (np.arange(R + 1) + 0.5 >= HALO_JOIN_HFR[0] * hfr) & (np.arange(R + 1) + 0.5 <= HALO_JOIN_HFR[1] * hfr)
    tree = cKDTree(xy)
    profs = []
    for i in np.argsort(g):
        if len(profs) >= n_stars:
            break
        x, y = xy[i]
        if not (R + 2 <= x < W - R - 2 and R + 2 <= y < H - R - 2):
            continue
        near = [j for j in tree.query_ball_point(xy[i], R + HALO_MASK_PX) if j != i]
        if any(g[j] < g[i] + HALO_ISOLATION_DMAG and np.hypot(*(xy[j] - xy[i])) < HALO_ISOLATION_PX for j in near):
            continue
        if not np.any(img[int(np.rint(y)) - 2 : int(np.rint(y)) + 3, int(np.rint(x)) - 2 : int(np.rint(x)) + 3].reshape(-1, 3).max(0) >= LINEAR_FRACTION * sat):
            continue  # too faint to show a far halo: the PSF stars cover these (peak below LINEAR_FRACTION)
        X, Y = int(np.rint(x)), int(np.rint(y))
        q = img[Y - R : Y + R + 1, X - R : X + R + 1].astype(np.float64)
        free = np.ones(rr.shape, bool)
        for j in near:
            free &= np.hypot(yy - (xy[j, 1] - Y), xx - (xy[j, 0] - X)) > HALO_MASK_PX
        q = q - np.median(q[(rr > R - HALO_SKY_RING) & free], 0)
        rt = np.hypot(yy - (y - Y), xx - (x - X))  # from the star's centre: on an r^-4 halo 0.5 px is 20 % at 10 px
        rings = [(rt >= r) & (rt < r + 1) for r in range(R + 1)]
        # 3-sigma clipped ring means: a median sits low on a ring this steep (a 1 px ring spans up to 1.5x in light), the
        # clipping drops stars the catalogue lacks
        clipper = SigmaClip(sigma=3.0, maxiters=3)
        pr = np.array([np.ma.mean(clipper(q[m & free], axis=0), axis=0).filled(np.nan) if (m & free).sum() > 8 else np.full(3, np.nan) for m in rings])
        clipped = np.array([np.any(q[m] >= CLIP_FRACTION * sat) for m in rings])
        k = join & ~clipped & np.all(np.isfinite(pr), 1)
        if k.sum() < 3:
            continue
        mp = np.array([[psf[c].evaluate(xx[rings[r]] + X, yy[rings[r]] + Y, 1.0, x, y).mean() for c in range(3)] for r in np.nonzero(k)[0]])
        scale = mp.sum(0) / pr[k].sum(0)
        if np.all(scale > 0):
            profs.append(pr * scale)
    if len(profs) < HALO_MIN_STARS:
        return None
    P = np.array(profs)
    seen = np.isfinite(P).any(0)  # the stamp corners: rings no star covers
    out = np.zeros(P.shape[1:])
    out[seen] = np.nanmedian(P[:, seen], 0)
    return np.clip(out, 0, None)


@dataclass(frozen=True)
class Fluxes:
    flux: np.ndarray  # (n, 3) total flux per channel of the scored stars, in the PSF's units; NaN when not measured
    r: np.ndarray  # (n,) circle radius used, px
    clipped: np.ndarray  # (n,) a clipped pixel inside the circle: the plain fit was used
    index: np.ndarray  # (n,) row of each scored star in `stars`
    left: np.ndarray  # (H, W, 3) sky-subtracted image minus every fitted star (whole PSF stamp)
    noise: np.ndarray  # (3,) sky noise per pixel
    nn: np.ndarray  # (n,) distance to the nearest comparable neighbour, px (inf when none within 2 x the cap)


def _disc(r):
    k = int(np.ceil(r))
    dy, dx = np.mgrid[-k : k + 1, -k : k + 1]
    m = np.hypot(dy, dx) <= r
    return dy[m], dx[m]


def _render(model, xy, F, shape, outside=None):
    """Image of every star's light x its flux: the PSF out to ``model.halo_from``, the measured far halo (if any) from
    there to its end. With `outside`, only the pixels farther than that from the star's (rounded) centre: the part its
    fit disc leaves out."""
    H, W = shape[:2]
    out = np.zeros((H, W, 3))
    halo = model.halo
    R = model.radius
    Rh = len(halo) - 1 if halo is not None else 0
    lim = HALO_RENDER_SIGMA * float(model.noise[1])
    for i, (x, y) in enumerate(xy):
        if not np.any(F[i]):
            continue
        X, Y = int(np.rint(x)), int(np.rint(y))
        y0, y1, x0, x1 = max(Y - R, 0), min(Y + R + 1, H), max(X - R, 0), min(X + R + 1, W)
        if y0 < y1 and x0 < x1:
            gy, gx = np.mgrid[y0:y1, x0:x1].astype(float)
            d = np.hypot(gy - Y, gx - X)  # the fit disc is a pixel set round the rounded centre
            keep = d > outside if outside is not None else np.ones(d.shape, bool)
            if halo is not None:
                keep &= np.hypot(gy - y, gx - x) <= model.halo_from
            for c in range(3):
                if F[i, c]:
                    out[y0:y1, x0:x1, c] += np.where(keep, F[i, c] * model.psf[c].evaluate(gx, gy, 1.0, x, y), 0.0)
        if halo is None or not F[i, 1] * halo[min(int(model.halo_from), Rh), 1] > lim:
            continue
        y0, y1, x0, x1 = max(Y - Rh, 0), min(Y + Rh + 1, H), max(X - Rh, 0), min(X + Rh + 1, W)
        if y0 >= y1 or x0 >= x1:
            continue
        gy, gx = np.mgrid[y0:y1, x0:x1].astype(float)
        d = np.hypot(gy - y, gx - x)
        m = (d > model.halo_from) & (d <= Rh)
        if outside is not None:
            m &= np.hypot(gy - Y, gx - X) > outside
        for c in range(3):
            if F[i, c]:
                out[y0:y1, x0:x1, c][m] += F[i, c] * np.interp(d[m], np.arange(Rh + 1) + 0.5, halo[:, c])
    return out


def _fit(resid, clip, model, xy, fit_radius):
    """Joint linear least squares at fixed positions, per channel (normal equations, one sparse LU factorisation per
    channel, reused by both passes). -> flux (n, 3), unmeasured (n, 3), left image.

    Each star's design column covers its fit disc. Pixels in one star's disc also hold its neighbours' halos beyond
    *their* discs, so the fit runs twice: the second time with every star's outer halo (from the first fluxes)
    subtracted. Without this, a faint star 15 px from one 100x brighter absorbs that star's blue halo (tests: +2.3 %
    in B; the Phase A prototype fitted once).

    Why not photutils' PSFPhotometry (positions fixed, SourceGrouper): on the Double Cluster twin (5943 stars) it
    needed 650 s per channel and was stopped at the 30 min limit; this solve takes about 1 min for all three."""
    from scipy import sparse
    from scipy.sparse.linalg import splu

    H, W = resid.shape[:2]
    n = len(xy)
    dy, dx = _disc(fit_radius)
    bad = np.zeros((n, 3), bool)
    systems = []
    for c in range(3):
        rows, cols, vals = [], [], []
        for i, (x, y) in enumerate(xy):
            px, py = int(np.rint(x)) + dx, int(np.rint(y)) + dy
            ok = (px >= 0) & (py >= 0) & (px < W) & (py < H)
            if not ok.any():
                continue
            rows.append(py[ok] * W + px[ok])
            cols.append(np.full(ok.sum(), i))
            v = model.psf[c].evaluate(px[ok].astype(float), py[ok].astype(float), 1.0, x, y)
            if model.halo is not None:  # the same light as _render: the measured halo beyond halo_from
                d = np.hypot(px[ok] - x, py[ok] - y)
                far = d > model.halo_from
                v[far] = np.interp(d[far], np.arange(len(model.halo)) + 0.5, model.halo[:, c])
            vals.append(v)
        rows, cols, vals = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
        keep = ~clip[..., c].ravel()[rows]
        share = np.bincount(cols[keep], vals[keep], n) / np.maximum(np.bincount(cols, vals, n), 1e-30)
        bad[:, c] = share < MIN_WING
        used, inv = np.unique(rows[keep], return_inverse=True)
        A = sparse.csr_matrix((vals[keep], (inv, cols[keep])), shape=(len(used), n))
        AtA = (A.T @ A).tocsc()
        AtA = AtA + sparse.diags((AtA.diagonal() == 0).astype(float))  # stars with no unclipped pixel: flux 0 (flagged bad)
        systems.append((A, used, splu(AtA)))

    def solve(img):
        F = np.zeros((n, 3))
        for c, (A, used, lu) in enumerate(systems):
            F[:, c] = lu.solve(A.T @ img[..., c].ravel()[used].astype(np.float64))
        return F

    F = solve(resid)
    F = solve(resid - _render(model, xy, F, resid.shape, outside=fit_radius))
    return F, bad, resid - _render(model, xy, F, resid.shape)


def _check_positions(resid_g, xy, ok):
    """Warn when the catalogue sits off the stars (photutils centroids of up to 200 isolated, unclipped stars)."""
    import warnings

    from photutils.centroids import centroid_quadratic, centroid_sources

    k = np.nonzero(ok)[0][:200]
    if len(k) < 5:
        return
    cx, cy = centroid_sources(resid_g, xy[k, 0], xy[k, 1], box_size=11, centroid_func=centroid_quadratic)
    d = np.nanmedian(np.hypot(cx - xy[k, 0], cy - xy[k, 1]))
    if d > MAX_OFFSET_PX:
        warnings.warn(f"the catalogue sits {d:.1f} px off the stars (median of {len(k)}): check the plate solve", UserWarning, stacklevel=3)


def star_fluxes(
    img,
    stars,
    model,
    *,
    score_g_max,
    fit_depth=FIT_DEPTH,
    r_min=R_MIN,
    r_cap=None,
    circle_sigma=CIRCLE_SIGMA,
    clip_grow=CLIP_GROW,
    neighbour_dmag=NEIGHBOUR_DMAG,
    fit_radius=FIT_RADIUS,
) -> Fluxes:
    """Total light per channel of each catalogue star: a joint fit of every star, then each star's own leftover.

    1. Every star down to ``score_g_max + fit_depth`` is fitted at once at its catalogue position with the PSF model
       (one sparse linear least-squares solve per channel; clipped pixels left out). This assigns each pixel's light
       to the stars that sent it, so neighbours no longer bleed into each other.
    2. For each scored star (down to `score_g_max`, centre on the frame): its fitted flux plus the leftover light
       inside a circle reaching as far as its own modelled light stays above `circle_sigma` x sky noise, at most half
       the distance to its nearest comparable neighbour and at least `r_min` (or a fixed `r_cap`, if given). The
       leftover holds whatever the average PSF got wrong about this star (focus, a position 0.4 px off on an
       undersampled core), so its own shape no longer biases its colour. Stars with a clipped pixel in the circle,
       or a circle off the frame, keep the plain fit.

    Measure on the linear stack before star removal (StarNet redraws stars: Phase A, M33's star layer doubled the
    fit's scatter, 0.072 -> 0.135).

    Parameters
    ----------
    img : (H, W, 3) array
        Linear stack.
    stars : table
        ``x``, ``y``, ``g`` (as `gaia_stars` returns them, fetched to ``score_g_max + fit_depth``).
    model : PsfModel
        From `psf_model`.
    score_g_max : float
        Faintest G magnitude returned.
    fit_depth : float
        Extra magnitudes fitted but not returned.
    r_min, r_cap : float
        Circle limits, px. ``r_cap=None``: each star's own, from `circle_sigma` (up to the PSF radius).
    clip_grow : int
        Pixels within this many px of a clipped pixel are left out too (see `CLIP_GROW`).
    circle_sigma : float
        Sky sigmas above which a star's modelled light counts for its circle.
    neighbour_dmag : float
        A neighbour for the circle is at most this much fainter.
    fit_radius : float
        Pixels within this radius of each star enter the fit.

    Returns
    -------
    Fluxes. Stars with too little unclipped light have NaN flux.

    Phase A evidence (recipes ``validation/m3/findings.md``): at each field's best circle, Spearman of colour vs Gaia
    BP-RP / scatter: M31 -0.95 / 0.027 (aperture -0.90 / 0.035), M33 -0.91 / 0.044 (-0.77 / 0.070), Double Cluster
    -0.90 / 0.086 (-0.60 / 0.179).

    Example
    -------
    >>> stars = gaia_stars(wcs, img.shape, g_max=16, epoch=2026.95, cache="gaia.ecsv")
    >>> f = star_fluxes(img, stars, psf_model(img, stars[stars["g"] <= 14]), score_g_max=14)
    >>> t = colour_t(f.flux)
    """
    if fit_depth < 0 or r_min <= 0 or (r_cap is not None and r_cap < r_min):
        raise ValueError(f"need fit_depth >= 0 and 0 < r_min <= r_cap (got {fit_depth}, {r_min}, {r_cap})")
    img = np.asarray(img, np.float32)
    H, W = img.shape[:2]
    xy_all = np.c_[np.asarray(stars["x"], float), np.asarray(stars["y"], float)]
    g_all = np.asarray(stars["g"], float)
    fi = np.nonzero(g_all <= score_g_max + fit_depth)[0]
    xy, g = xy_all[fi], g_all[fi]
    bg, noise = sky(img, xy)
    resid = img - bg
    clip = img >= CLIP_FRACTION * np.asarray(model.sat, float)
    if clip_grow > 0:  # the ring round clipped pixels was clipped in some subs: read low (see CLIP_GROW)
        disc = np.hypot(*np.mgrid[-clip_grow : clip_grow + 1, -clip_grow : clip_grow + 1]) <= clip_grow
        clip = np.stack([ndi.binary_dilation(clip[..., c], structure=disc) for c in range(3)], -1)
    F, bad, left = _fit(resid, clip, model, xy, fit_radius)
    if model.halo is not None:  # halos are not sky (standard in low-surface-brightness work): sky again without them, refit
        bg, noise = sky(img - _render(model, xy, np.nan_to_num(np.maximum(F, 0)), img.shape, outside=model.halo_from), xy)
        resid = img - bg
        F, bad, left = _fit(resid, clip, model, xy, fit_radius)
    s = np.nonzero((g <= score_g_max) & (xy[:, 0] >= 0) & (xy[:, 1] >= 0) & (xy[:, 0] < W) & (xy[:, 1] < H))[0]
    cap = float(model.radius) if r_cap is None else float(r_cap)
    tree = cKDTree(xy)
    nn = np.full(len(s), np.inf)
    for a, (i, js) in enumerate(zip(s, tree.query_ball_point(xy[s], 2 * cap))):
        d = [np.hypot(*(xy[j] - xy[i])) for j in js if j != i and g[j] < g[i] + neighbour_dmag]
        nn[a] = min(d) if d else np.inf
    if r_cap is None:
        rc, prof = _radial_profile(model, img.shape)
        seen = np.maximum(F[s, 1], 0)[:, None] * prof[None, :] >= circle_sigma * noise[1]
        reach = np.where(seen.any(1), rc[np.where(seen, np.arange(len(rc)), -1).max(1)] + 0.5, r_min)
        nn_r = np.minimum(nn / 2, reach)
    else:
        nn_r = nn / 2
    r = np.clip(nn_r, r_min, max(cap, r_min))
    out = F[s].copy()
    clipped = np.zeros(len(s), bool)
    anyclip = clip.any(2)
    for a, i in enumerate(s):
        X, Y = np.rint(xy[i]).astype(int)
        dy, dx = _disc(r[a])
        py, px = Y + dy, X + dx
        if px.min() < 0 or py.min() < 0 or px.max() >= W or py.max() >= H:
            continue
        if anyclip[py, px].any():
            clipped[a] = True
            continue
        out[a] += left[py, px].sum(0)
    out[bad[s].any(1)] = np.nan
    clipped |= bad[s].any(1)
    xs = xy[s]
    inner = (xs[:, 0] >= 6) & (xs[:, 1] >= 6) & (xs[:, 0] < W - 6) & (xs[:, 1] < H - 6)  # the centroid box fits
    _check_positions(resid[..., 1], xs, inner & ~clipped & (nn > 2 * r_min) & (F[s, 1] > 50 * noise[1]))
    return Fluxes(out, r, clipped, fi[s], left, noise, nn)


def colour_t(flux) -> np.ndarray:
    """Star colour t = ln(B/R) from total fluxes (n, 3); 0 is the camera's grey. NaN where B or R is not positive.

    Example
    -------
    >>> t = colour_t(f.flux)
    """
    flux = np.asarray(flux, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        ok = (flux[:, 0] > 0) & (flux[:, 2] > 0)
        return np.where(ok, np.log(np.where(ok, flux[:, 2], 1.0) / np.where(ok, flux[:, 0], 1.0)), np.nan)


def sun_white(t, bp_rp, nn, *, sun_range=SUN_RANGE, isolation_px=WHITE_ISOLATION_PX, min_stars=WHITE_MIN_STARS) -> float:
    """The t of white: the median colour of isolated stars with the Sun's colour (Gaia BP-RP in `sun_range`).

    Gaia only chooses which stars are Sun-like; their colour comes from the image. One white per image: Phase A found
    white flat across the field to 0.007 in t on four fields, 0.028 on the Double Cluster (recipes ``white_zones.py``).

    Parameters
    ----------
    t : array
        Colour per star (`colour_t`).
    bp_rp : array
        Gaia BP-RP per star (NaN allowed).
    nn : array
        Distance to the nearest comparable neighbour, px (``Fluxes.nn``).
    sun_range : (lo, hi)
        BP-RP of "Sun-like".
    isolation_px : float
        Only stars with no comparable neighbour this close.
    min_stars : int
        Fewer such stars than this raises: the white would be noise.

    Example
    -------
    >>> white = sun_white(colour_t(f.flux), stars["bp_rp"][f.index], f.nn)
    """
    t, bp, nn = (np.asarray(a, float) for a in (t, bp_rp, nn))
    k = np.isfinite(t) & (bp >= sun_range[0]) & (bp <= sun_range[1]) & (nn > isolation_px)
    if k.sum() < min_stars:
        raise ValueError(
            f"{k.sum()} isolated Sun-like stars (BP-RP {sun_range[0]}-{sun_range[1]}, no neighbour within {isolation_px} px),"
            f" need {min_stars}: widen sun_range, lower isolation_px, or set the white yourself"
        )
    return float(np.median(t[k]))


def shrink(t, flux, r, noise, *, n_ref=SHRINK_N_REF) -> np.ndarray:
    """Pull each star's colour toward white by its own measurement noise: t x tau^2 / (tau^2 + sigma_t^2).

    sigma_t is the star's colour noise from the sky noise in its circle (B and R); tau is the spread of colours of the
    `n_ref` brightest stars (robust). A bright star keeps its colour; a star whose colour is mostly noise goes to
    white instead of to a random tint. Pass t relative to white (``colour_t(...) - white``).

    Ported from the frozen recipe (m31_keeper/process.py, ``shrink='noise'``), which Phase A found sound; the circle
    area is now each star's own (`star_fluxes` circles differ per star) instead of one fixed aperture.

    Parameters
    ----------
    t : array
        Colour relative to white.
    flux : (n, 3) array
        Total fluxes (``Fluxes.flux``).
    r : array
        Circle radius per star, px (``Fluxes.r``).
    noise : 3 floats
        Sky noise per pixel (``Fluxes.noise``).
    n_ref : int
        Brightest stars that set the natural spread of colours.

    Example
    -------
    >>> t = shrink(colour_t(f.flux) - white, f.flux, f.r, f.noise)
    """
    t, flux = np.asarray(t, float), np.asarray(flux, float)
    area = np.array([len(_disc(ri)[0]) for ri in np.asarray(r, float)])
    with np.errstate(invalid="ignore", divide="ignore"):
        var_t = area * ((noise[0] / flux[:, 0]) ** 2 + (noise[2] / flux[:, 2]) ** 2)
    ok = np.isfinite(t)
    bright = np.argsort(np.where(ok, np.nansum(flux, 1), -np.inf))[-n_ref:]
    bright = bright[ok[bright]]
    tau2 = mad_std(t[bright]) ** 2
    return t * tau2 / (tau2 + var_t)


def _radial_profile(model, shape):
    """Mean green PSF light per pixel in 1 px rings at the field centre, unit flux. -> ring centres (px), means."""
    H, W = shape[:2]
    R = model.radius
    yy, xx = np.mgrid[-R : R + 1, -R : R + 1].astype(float)
    rr = np.hypot(yy, xx)
    c = model.psf[1].evaluate(xx + W / 2, yy + H / 2, 1.0, W / 2, H / 2)
    rb = np.arange(R + 1)
    return rb + 0.5, np.array([c[(rr >= r) & (rr < r + 1)].mean() for r in rb])


def _paint_profile(model, shape):
    """The green light per pixel at radius r for unit flux, for painting: the PSF's radial profile out to
    ``model.halo_from``, the measured far halo beyond (the PSF stars' own halo is lost in the noise there). -> f(r)."""
    rc, prof = _radial_profile(model, shape)
    if model.halo is None:
        return lambda r: np.interp(r, rc, np.maximum(prof, 0))
    hc = np.arange(len(model.halo)) + 0.5
    return lambda r: np.where(r <= model.halo_from, np.interp(r, rc, np.maximum(prof, 0)), np.interp(r, hc, model.halo[:, 1], right=0.0))


def paint(shape, stars_xy, flux, t, model, *, paint_over=PAINT_OVER, halo_sigma=HALO_SIGMA) -> np.ndarray:
    """Which colour each pixel gets: a map of t (NaN where no star is visible).

    Each pixel takes the colour of the star whose modelled light there is strongest (green PSF x the star's green
    flux), counted only where that light is above `halo_sigma` x the sky noise: the star's visible extent, set by
    its own flux and the measured PSF. A star at least `paint_over` times fainter than a star whose halo it sits in
    loses its pixels to the bright star, so a bright star's glow is one colour instead of a mottle of its faint
    neighbours' colours; this reaches `model.radius` (the PSF stamp), beyond which a faint star outshines the far halo
    and keeps its own colour. Stars closer in brightness keep their own colour (the Trapezium stays four stars). Stars
    without a measured colour (NaN t: clipped out to their wings) are painted white.

    Parameters
    ----------
    shape : (H, W, ...)
        Image shape.
    stars_xy : (n, 2) array
        Star positions, px.
    flux : (n, 3) array
        Total fluxes (``Fluxes.flux``); the green flux sets each star's light.
    t : array
        Colour to paint per star, relative to white (after `shrink`).
    model : PsfModel
        The PSF (green) and sky noise.
    paint_over : float
        Flux ratio above which a bright star paints over a fainter star inside its halo (10 = 2.5 mag).
    halo_sigma : float
        A star's light counts where it is above this many sky sigmas.

    Example
    -------
    >>> tmap = paint(img.shape, xy, f.flux, t, model)
    >>> coloured = apply(star_layer, tmap)
    """
    if paint_over < 1 or halo_sigma <= 0:
        raise ValueError(f"need paint_over >= 1 and halo_sigma > 0 (got {paint_over}, {halo_sigma})")
    H, W = shape[:2]
    xy = np.asarray(stars_xy, float)
    fg = np.asarray(flux, float)[:, 1]
    t = np.where(np.isfinite(t), np.asarray(t, float), 0.0)
    floor = halo_sigma * float(model.noise[1])
    prof = _paint_profile(model, shape)
    best = np.zeros((H, W))  # strongest visible light so far
    owner = np.full((H, W), -1)
    top = np.zeros((H, W))  # flux of the brightest star whose halo covers the pixel
    top_id = np.full((H, W), -1)
    R = model.radius if model.halo is None else max(model.radius, len(model.halo) - 1)  # as far as the light is modelled
    for i in np.argsort(-np.nan_to_num(fg, nan=-1.0)):
        if not fg[i] > 0:
            continue
        x, y = xy[i]
        X, Y = int(np.rint(x)), int(np.rint(y))
        y0, y1, x0, x1 = max(Y - R, 0), min(Y + R + 1, H), max(X - R, 0), min(X + R + 1, W)
        if y0 >= y1 or x0 >= x1:
            continue
        gy, gx = np.mgrid[y0:y1, x0:x1].astype(float)
        d = np.hypot(gx - x, gy - y)
        light = fg[i] * prof(d)
        seen = light > floor
        b, o = best[y0:y1, x0:x1], owner[y0:y1, x0:x1]
        win = seen & (light > b)
        b[win], o[win] = light[win], i
        tp, ti = top[y0:y1, x0:x1], top_id[y0:y1, x0:x1]
        # brightest first: the first halo to reach a pixel is its brightest. Painting over only within the PSF radius,
        # where paint_over was chosen: further out a much fainter star still outshines the thin far halo (Task 7, M33)
        first = seen & (ti < 0) & (d <= model.radius)
        tp[first], ti[first] = fg[i], i
    over = (owner >= 0) & (top_id >= 0) & (fg[np.maximum(owner, 0)] * paint_over <= top)
    owner = np.where(over, top_id, owner)
    return np.where(owner >= 0, t[np.maximum(owner, 0)], np.nan)


def apply(stars_rgb, t_map, *, sky=0.0) -> np.ndarray:
    """Colour a star layer: in each painted pixel the light above `sky` keeps its luminance (mean of R, G, B) and takes
    the colour t of its star on the orange-white-blue line (B/R = e^t, G the geometric mean), as the frozen recipe did;
    the sky under it keeps its own colour. Pixels with NaN t are left as they are.

    `sky`: what is not starlight, per channel (a scalar, (3,) or an (H, W, 3) background map). 0 for a StarNet star
    layer; for a whole stack, its background (e.g. `sky(img, xy)[0]`). Without it a pedestal or sky glow under a
    star's faint halo turns the star's colour (Task 7, Double Cluster: a blue haze between the core's blue stars).

    Example
    -------
    >>> coloured = apply(star_layer, paint(star_layer.shape, xy, f.flux, t, model))
    """
    rgb = np.asarray(stars_rgb, np.float32)
    bg = np.broadcast_to(np.asarray(sky, np.float32), rgb.shape)
    L = np.clip(rgb - bg, 0, None).mean(2)
    tm = np.nan_to_num(t_map, nan=0.0)
    col = np.stack([np.exp(-tm / 2), np.ones_like(tm), np.exp(tm / 2)], -1)
    col = col / col.mean(-1, keepdims=True)
    return np.where(np.isfinite(t_map)[..., None], bg + L[..., None] * col, rgb).astype(np.float32)


def gaia_stars(wcs, shape, *, g_max, epoch, cache=None, margin=PSF_RADIUS) -> Table:
    """Gaia DR3 stars on the image, moved from Gaia's epoch to the image's by their proper motion.

    Parameters
    ----------
    wcs : astropy.wcs.WCS
        The image's plate solution (Siril writes one into the FITS header).
    shape : (H, W, ...)
        Image shape.
    g_max : float
        Faintest G magnitude. For `star_fluxes` this is the scored depth plus its `fit_depth`.
    epoch : float or astropy.time.Time
        Date of the image (decimal year, or a Time from the header's DATE-OBS).
    cache : path, optional
        ECSV file. Read when it exists; otherwise the query result is written to it, with its `g_max`. A cache
        written to a shallower `g_max` than asked raises (it would silently lack the faint stars). Without it, every
        call queries the ESA Gaia archive (needs ``astroquery``: ``pip install rawsky[gaia]``).
    margin : float
        Stars up to this many px outside the frame are kept: their halos reach into it.

    Returns
    -------
    Table with ``x``, ``y`` (px, 0-based), ``g``, ``bp_rp`` (NaN when Gaia has none), ``excess``
    (``phot_bp_rp_excess_factor``), plus the raw columns.

    Example
    -------
    >>> stars = gaia_stars(WCS(header), img.shape, g_max=16, epoch=Time(header["DATE-OBS"]), cache="gaia.ecsv")
    """
    from pathlib import Path

    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astropy.time import Time

    H, W = shape[:2]
    if cache is not None and Path(cache).exists():
        t = Table.read(cache)
        if t.meta.get("g_max", np.inf) < g_max:  # written by an earlier call, to a shallower depth
            raise ValueError(f"the cache {cache} holds G <= {t.meta['g_max']}, asked for G <= {g_max}: delete it or pass another path")
    else:
        from astroquery.gaia import Gaia

        c0 = wcs.pixel_to_world(W / 2, H / 2)
        rad = max(c0.separation(wcs.pixel_to_world(x, y)).deg for x, y in ((-margin, -margin), (W + margin, H + margin), (-margin, H + margin), (W + margin, -margin)))
        q = (
            "SELECT ra, dec, pmra, pmdec, phot_g_mean_mag, bp_rp, phot_bp_rp_excess_factor FROM gaiadr3.gaia_source "
            f"WHERE 1 = CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {c0.ra.deg:.6f}, {c0.dec.deg:.6f}, {rad:.5f})) "
            f"AND phot_g_mean_mag <= {g_max:.3f}"
        )
        t = Gaia.launch_job_async(q).get_results()
        t = Table({n: np.ma.filled(np.asarray(t[n], float) if not np.ma.isMaskedArray(t[n]) else t[n].astype(float), np.nan) for n in t.colnames})
        t.meta["g_max"] = float(g_max)
        if cache is not None:
            t.write(cache, overwrite=True)
    t = t[np.asarray(t["phot_g_mean_mag"], float) <= g_max]
    pmra = np.nan_to_num(np.asarray(t["pmra"], float))
    pmdec = np.nan_to_num(np.asarray(t["pmdec"], float))
    c = SkyCoord(
        ra=np.asarray(t["ra"], float) * u.deg,
        dec=np.asarray(t["dec"], float) * u.deg,
        pm_ra_cosdec=pmra * u.mas / u.yr,
        pm_dec=pmdec * u.mas / u.yr,
        obstime=Time(GAIA_EPOCH, format="jyear"),
    )
    when = epoch if isinstance(epoch, Time) else Time(float(epoch), format="jyear")
    import warnings

    from erfa import ErfaWarning

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ErfaWarning)  # no parallax given: ERFA assumes a distant star, as wanted
        c = c.apply_space_motion(new_obstime=when)
    x, y = wcs.world_to_pixel(c)
    on = (x > -margin) & (y > -margin) & (x < W + margin) & (y < H + margin)
    out = t[on]
    out["x"], out["y"] = x[on], y[on]
    out["g"] = np.asarray(out["phot_g_mean_mag"], float)
    out["bp_rp"] = np.asarray(out["bp_rp"], float)
    out["excess"] = np.asarray(out["phot_bp_rp_excess_factor"], float)
    return out
