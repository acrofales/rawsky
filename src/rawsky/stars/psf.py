# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The point spread function per colour channel, measured on the stack, and the sky under the stars.

A refractor brings blue to a slightly different focus than red and green, so each channel has its own PSF: blue's
is a wide halo round a core that red and green share. `Psf.measure` builds that PSF from the stars themselves:

- the core and inner halo from faint, isolated, unclipped stars, stacked at each point of a grid across the field
  (the halo changes from the centre to the corners);
- the far halo from the brightest isolated stars, whose wings stand far above the noise where the faint stars'
  wings are lost in it.

The result is used to measure each star's light (`rawsky.stars.photometry`) and to paint its colour
(`rawsky.stars.colour`). It can also be built directly from a known PSF (as the tests' synthetic twins do).

Where it fails: too few faint isolated unclipped stars raises (`PsfSettings.min_stars`); with too few bright ones
there is no far halo (`Psf.halo` is None) and the core PSF alone is used. On data with no clipped stars, pass the
real saturation level (`Psf.measure`). On a frame clipped at 0, pass ``mask_zeros=False``: its zeros are data.

Example
-------
>>> stars = gaia.stars(header, img.shape, g_max=16, epoch=2026.95, cache="gaia.ecsv")
>>> psf = Psf.measure(img, stars[stars["g"] <= 14])
>>> psf.hfr
2.7
"""

from dataclasses import dataclass

import numpy as np
from astropy.nddata import NDData
from astropy.stats import SigmaClip
from astropy.table import Table
from photutils.background import Background2D, MedianBackground
from photutils.psf import GriddedPSFModel
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from rawsky import _check

SKY_BOX = 64
"""Background2D box, px: larger than a star's halo core and small enough to follow a galaxy's disk."""
SKY_MASK_R = 10
"""Catalogue stars are masked out to this radius, px, before the sky is measured."""
SKY_EXCLUDE_PERCENT = 50.0
"""A sky box is used when at most this share of it is masked; photutils fills the others from their neighbours. Its
default (10 %) leaves no box in a cluster core or a dense star field (tests: one star per 60 px)."""
SKY_CLIP_SIGMA = 3.0
"""Pixels more than this many sigmas from a sky box's median (stars the catalogue lacks, hot pixels) are left out."""
SKY_FILTER = 3
"""The box values are median-filtered over this many boxes (photutils' default), so one bad box does not show."""

CLIP_FRACTION = 0.95
"""Pixels at or above this fraction of the saturation level count as clipped: left out of the fit, and halo rings
holding one are not used."""

_SHIFT_PAD = 2
"""Stamps are cut this many px wider on each side than the PSF, so the sub-pixel centring shift has pixels to pull
in. A shift is at most 0.5 px of rounding plus the centroid's error, well inside 2 px."""
_STAMP_SPARE = 2
"""A halo star's stamp keeps this many px from the frame edge beyond its radius (its centre is rounded)."""
_PEAK_BOX = 2
"""A star's peak is the brightest pixel within this many px of its rounded position."""
_MIN_RING_PIXELS = 8
"""A halo ring with fewer free pixels than this is not measured."""
_MIN_JOIN_RINGS = 3
"""A halo star with fewer usable rings in the join range than this is not used: its scale would be noise."""


@dataclass(frozen=True)
class PsfSettings:
    """How `Psf.measure` builds the PSF. Every default was set on the test fields of `rawsky.stars.colour`; the
    ones to look at first for other optics are `radius` and `halo_radius`."""

    radius: int = 45
    """PSF stamp half-width, px. 30 px stamps cut off the Evolux 62ED's blue halo, whose B/R is still 6-7x the core's
    beyond 10 px on the Double Cluster. Wider optics may need more."""
    grid: int = 3
    """PSF points per side across the field. A refractor's halo changes across the field (on the Pleiades the blue
    halo is 4x the red at the centre, 2x at the edge), so 1 is only right for small fields."""
    stars_per_cell: int = 100
    """Stars stacked into each grid point's PSF: the nearest usable stars to that point. On the M33 stack 100 per
    point gave colour scatter 0.0457, 30 per point 0.0461."""
    min_stars: int = 30
    """Fewer usable stars than this (or than `stars_per_cell`, if smaller): no PSF. With fewer stars the stacked halo
    was not stable on the test fields."""
    isolation_px: float = 50.0
    """A PSF star has no catalogue star brighter than its own G + `isolation_dmag` within this many px: the stamp
    radius plus 5 px, so no neighbour's core falls in the stamp."""
    isolation_dmag: float = 4.0
    """Neighbours fainter than this (< 2.5 % of the star's flux) are allowed in a PSF star's stamp."""
    min_snr: float = 50.0
    """A PSF star's peak is at least this many sky sigmas above the sky."""
    linear_fraction: float = 0.5
    """PSF stars peak below this fraction of saturation, clear of the sensor's non-linear top. Halo stars are the
    ones that reach it."""
    sat_percentile: float = 99.999
    sat_fraction: float = 0.98
    """Default saturation level: the `sat_percentile` of each channel (the plateau of clipped star cores in a stack)
    x `sat_fraction`, checked on the test fields. Pass ``sat`` to `Psf.measure` when the camera's level is known."""
    sat_subsample: int = 3
    """The saturation percentile is taken on every `sat_subsample`-th pixel in each direction: the plateau covers
    hundreds of pixels per clipped star, so 1 in 9 pixels finds it as well and is 9x faster."""
    centroid_radius: int = 5
    """PSF stamps are centred on the green centroid within this radius, px."""
    shift_order: int = 3
    """Spline order of the sub-pixel centring shift. A bilinear shift (order 1) softens the core: 3 % of a 3.5 px
    FWHM core moved out of the central 3 px (tests)."""
    edge_ring: int = 4
    """A PSF stamp's sky is the median of its outer `edge_ring` px. Halo light at and beyond `radius` is therefore
    not in the model; every star loses the same share, so colours shift by one constant that the white point
    removes. Make `radius` larger if the halo is still bright at the stamp edge."""
    halo_radius: int = 120
    """How far out the far halo is measured and drawn, px. On the Double Cluster (G9 + Evolux 62ED, 1.9"/px) a G 6
    star's halo is still 0.1 sky sigma at 100 px. Scale it with the optics."""
    halo_stars: int = 40
    """Brightest usable stars whose halos are stacked (median) into the far halo."""
    halo_min_stars: int = 5
    """Fewer usable bright stars than this: no far halo is measured and the PSF alone is used (a field without bright
    stars has no far halos worth drawing)."""
    halo_join_hfr: tuple = (2.0, 4.0)
    """Each bright star's halo is scaled, per channel, to the PSF over this range of radii (in HFR): out of the
    clipped core, and still where the PSF stars measure the PSF well (no negative pixels inside 12 px on the DC).
    Beyond its end the far halo replaces the PSF."""
    halo_isolation_px: float = 30.0
    halo_isolation_dmag: float = 1.0
    """A halo star has no star brighter than its own G + `halo_isolation_dmag` within `halo_isolation_px`."""
    halo_mask_px: float = 8.0
    """Other stars are masked within this many px when a halo is measured."""
    halo_sky_ring: int = 10
    """A halo star's sky is the median of the outer `halo_sky_ring` px of its stamp."""
    halo_clip_sigma: float = 3.0
    halo_clip_iterations: int = 3
    """Each halo ring is a mean clipped at `halo_clip_sigma` (`halo_clip_iterations` passes): a median sits low on a
    ring this steep (a 1 px ring spans up to 1.5x in light), and the clipping drops stars the catalogue lacks."""
    halo_render_sigma: float = 0.05
    """A star's far halo is drawn when its light at the join radius is above this many sky sigmas (fainter halos are
    far below the noise everywhere and cost time)."""

    def __post_init__(self):
        if int(self.grid) < 1 or int(self.stars_per_cell) < 1:
            raise ValueError(f"grid and stars_per_cell must be >= 1 (got {self.grid}, {self.stars_per_cell})")


def sky(
    img: np.ndarray,
    xy: np.ndarray,
    *,
    box: int = SKY_BOX,
    mask_r: float = SKY_MASK_R,
    exclude_percent: float = SKY_EXCLUDE_PERCENT,
    missing: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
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
    exclude_percent : float
        A box more masked than this is filled from its neighbours.
    missing : (H, W) bool array, optional
        Pixels with no data, left out of the sky and given background 0. Default: pixels exactly 0 in every channel
        (Siril's mark for no data, e.g. a registered stack's rotation wedges). Pass all-False for a frame clipped at
        0: there a dark sky has real zeros, and counting them as missing biases the sky high (+8 % on a sky of 0.005
        with noise 0.01) and leaves pinholes of background 0.

    Returns
    -------
    (background (H, W, 3) float32, noise (3,))

    Example
    -------
    >>> bg, noise = sky(img, np.c_[stars["x"], stars["y"]])
    """
    _check.rgb("img", img)
    _check.points("xy", xy)
    H, W = img.shape[:2]
    if missing is None:
        missing = (img == 0).all(2)
    missing = np.asarray(missing)
    if missing.shape != (H, W) or missing.dtype != bool:
        raise ValueError(f"missing must be (H, W) = {(H, W)} bool, got {missing.shape} {missing.dtype}")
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
            coverage_mask=missing,
            filter_size=SKY_FILTER,
            sigma_clip=SigmaClip(SKY_CLIP_SIGMA),
            bkg_estimator=MedianBackground(),
            exclude_percentile=exclude_percent,
        )
        bg[..., c] = b.background
        noise[c] = b.background_rms_median
    return bg, noise


def _isolated(xy, g, px, dmag):
    """True for each star with no other star brighter than its own G + `dmag` within `px`."""
    ok = np.ones(len(xy), bool)
    for i, js in enumerate(cKDTree(xy).query_ball_point(xy, px)):
        ok[i] = not any(j != i and g[j] < g[i] + dmag for j in js)
    return ok


def _peak(img, x, y):
    """Brightest value per channel within `_PEAK_BOX` px of the star's rounded position."""
    X, Y = int(np.rint(x)), int(np.rint(y))
    b = _PEAK_BOX
    return img[Y - b : Y + b + 1, X - b : X + b + 1].reshape(-1, 3).max(0)


@dataclass(frozen=True, eq=False)  # == is identity: the dataclass default raises on array fields
class Psf:
    """The PSF of one stack, per channel. Build it with `Psf.measure`, or directly from a known PSF."""

    channels: tuple
    """One photutils GriddedPSFModel per channel (R, G, B); flux = light within the stamp."""
    sat: np.ndarray
    """Saturation level per channel."""
    noise: np.ndarray
    """Sky noise per pixel, per channel."""
    hfr: float
    """Green half-flux radius at the field centre, px."""
    radius: int
    """Stamp half-width, px."""
    used: tuple = ()
    """Per grid point, the indices (into the stars given to `measure`) of the stars stacked into its PSF."""
    halo: np.ndarray | None = None
    """(n, 3) light per pixel in 1 px rings for unit flux, measured on the bright stars, or None if there is no far halo."""
    halo_from: float = np.inf
    """Beyond this radius, px, a star's light is the far `halo`; inside it, the PSF."""
    render_sigma: float = PsfSettings.halo_render_sigma
    """A star's far halo is drawn when its light at `halo_from` is above this many sky sigmas."""

    def __post_init__(self):
        if self.halo is not None and not np.isfinite(self.halo_from):
            raise ValueError("a Psf with a far halo needs halo_from, the radius where the halo takes over from the PSF")

    @classmethod
    def measure(cls, img: np.ndarray, stars: Table, settings: PsfSettings = PsfSettings(), *, sat=None, mask_zeros=True) -> "Psf":
        """Measure the PSF per channel on isolated stars, on a ``grid x grid`` set of points across the field.

        Each grid point's PSF stacks the `stars_per_cell` usable stars nearest to it: each stamp's sky (its edge)
        removed, all channels shifted by the green centroid, each channel divided by its own total, then the median.
        Between the points photutils' GriddedPSFModel interpolates. The far halo is then measured on the brightest
        stars (`Psf._measure_halo`).

        Parameters
        ----------
        img : (H, W, 3) array
            Linear stack, sky not subtracted.
        stars : table
            Catalogue stars on the image, columns ``x``, ``y``, ``g`` (as `rawsky.stars.gaia.stars` returns them).
        settings : PsfSettings
            Every choice the measurement makes, with its default and the evidence for it.
        sat : 3 floats, optional
            Saturation level per channel; default from the data (`PsfSettings.sat_percentile`). On data with no
            clipped stars (HDR, synthetic) pass the real level, or the brightest half of the stars is left out.
        mask_zeros : bool, default True
            Pixels exactly 0 in every channel are no data for the sky (see `sky`); False for a frame clipped at 0.

        Limits
        ------
        - Halo light at and beyond `PsfSettings.radius` is not in the PSF (see `PsfSettings.edge_ring`).
        - Each grid point's PSF is the mean PSF of the stars stacked there. In a sparse field those stars spread far
          from the point and the model follows the field less closely (tests: 10 stars per point were needed on a
          field with one star per 140 px).

        Why not photutils' EPSFBuilder: measured on the real M33 stack (circle 6 px, same stars, same grid),
        EPSFBuilder's per-channel PSFs give a colour scatter of 0.058 against Gaia BP-RP, this stacking 0.045.
        EPSFBuilder centres and fits each channel on its own; shifting every channel by the green centroid keeps the
        channels registered to each other, which is what a colour needs. photutils' GriddedPSFModel is kept for the
        layout: one PSF per radial zone did a little better on M33 (0.043), but a grid also follows tilted or
        off-axis optics, which radial zones cannot.

        Example
        -------
        >>> psf = Psf.measure(img, stars, PsfSettings(radius=60))
        """
        _check.rgb("img", img)
        _check.columns(stars, ["x", "y", "g"])
        s = settings
        img = np.asarray(img, np.float32)
        H, W = img.shape[:2]
        xy = np.c_[np.asarray(stars["x"], float), np.asarray(stars["y"], float)]
        g = np.asarray(stars["g"], float)
        bg, noise = sky(img, xy, missing=None if mask_zeros else np.zeros(img.shape[:2], bool))
        if sat is None:
            sub = img[:: s.sat_subsample, :: s.sat_subsample]
            sat = np.array([np.percentile(sub[..., c], s.sat_percentile) for c in range(3)]) * s.sat_fraction
        sat = np.asarray(sat, float)
        radius = int(s.radius)
        pad = _SHIFT_PAD
        # the padded stamp must fit, for a centre rounded by up to 0.5 px
        m = radius + pad + 1
        inside = (xy[:, 0] >= m) & (xy[:, 1] >= m) & (xy[:, 0] < W - m) & (xy[:, 1] < H - m)
        use = inside & _isolated(xy, g, s.isolation_px, s.isolation_dmag)
        for i in np.nonzero(use)[0]:
            peak = _peak(img, *xy[i])
            X, Y = np.rint(xy[i]).astype(int)
            use[i] = np.all(peak < s.linear_fraction * sat) and peak[1] - bg[Y, X, 1] > s.min_snr * noise[1]
        k = np.nonzero(use)[0]
        need = min(s.stars_per_cell, s.min_stars)
        if len(k) < need:
            raise ValueError(f"{len(k)} usable stars for the PSF, need {need} (isolated, unclipped, bright enough)")
        n_stack = min(s.stars_per_cell, len(k))  # sparse fields: fewer stars per point, each spread wider (see Limits)
        grid = int(s.grid)
        # one point at the centre of each grid cell, row by row
        points = [((i + 0.5) * W / grid, (j + 0.5) * H / grid) for j in range(grid) for i in range(grid)]
        planes = [[] for _ in range(3)]
        used = []
        tree = cKDTree(xy[k])
        yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1].astype(float)
        edge = np.hypot(yy, xx) > radius - s.edge_ring
        core = np.hypot(yy, xx) <= s.centroid_radius
        for px, py in points:
            near = k[np.atleast_1d(tree.query([px, py], n_stack)[1])]
            used.append(near)
            stamps = []
            for x, y in xy[near]:
                X, Y = int(np.rint(x)), int(np.rint(y))
                padded = img[Y - radius - pad : Y + radius + pad + 1, X - radius - pad : X + radius + pad + 1]
                padded = padded.astype(np.float32)
                # local sky from the stamp's edge: a wider sky estimate would take the halo for sky
                padded = padded - np.median(padded[pad:-pad, pad:-pad][edge], 0)
                green_core = np.clip(padded[pad:-pad, pad:-pad, 1], 0, None) * core
                cy = (green_core * yy).sum() / green_core.sum()
                cx = (green_core * xx).sum() / green_core.sum()
                # every channel shifted by the green centroid: the channels keep their offsets from each other
                padded = ndi.shift(padded, (-cy, -cx, 0), order=s.shift_order, mode="nearest")
                stamp = padded[pad:-pad, pad:-pad]
                stamps.append(stamp / stamp.sum((0, 1)))
            p = np.median(stamps, 0)
            for c in range(3):
                planes[c].append(p[..., c] / p[..., c].sum())
        meta = {"grid_xypos": points, "oversampling": 1}
        channels = tuple(GriddedPSFModel(NDData(np.array(planes[c]), meta=meta)) for c in range(3))
        hfr = _hfr(channels[1], W / 2, H / 2, radius)
        psf = cls(channels, sat, noise, hfr, radius, tuple(used), render_sigma=s.halo_render_sigma)
        halo = psf._measure_halo(img, xy, g, s)
        if halo is None:
            return psf
        # past the join range the bright stars measure the wings better than the faint PSF stars do
        return cls(channels, sat, noise, hfr, radius, tuple(used), halo, s.halo_join_hfr[1] * hfr, s.halo_render_sigma)

    def _measure_halo(self, img, xy, g, s: PsfSettings):
        """The far halo per channel from the brightest isolated stars whose core reaches `linear_fraction` of
        saturation (the stars the PSF leaves out): clipped ring means about the true centre (other stars masked, sky
        from the stamp edge), each channel scaled to the PSF over `halo_join_hfr`, median over stars. -> (R + 1, 3)
        light per pixel for unit flux, or None with fewer than `halo_min_stars` usable stars.

        The PSF stars are unclipped, so faint: beyond a few HFR their halo is under the noise and the stamp-edge sky
        makes it negative. The bright stars' wings are far above the noise there, and only their clipped cores are
        lost, which the join range avoids. On the Double Cluster this halo (B/R 4.8 at 15 px) took the stars inside
        bright glows from 19.9 % to 12.3 % wrong side.

        This is the standard extended-PSF recipe (Infante-Sainz, Trujillo & Roman 2020, MNRAS 491, 5317; Gnuastro's
        astscript-psf-stamp / -scale-factor / -unite): bright stars for the wings, faint ones for the core, one scaled
        to the other over a ring of radii and joined at a radius. Differences: the halo here is a radial profile, not
        a 2-D stamp stack (no spikes or ghosts; the DC halo is round to ellipticity 0.04), the scale is a ratio of
        ring sums rather than a clipped median of pixel ratios, and it runs per colour channel. Gnuastro itself is C
        and POSIX shell (GPL-3, no native Windows build), so it is not a dependency of this pure-Python package."""
        H, W = img.shape[:2]
        R = int(s.halo_radius)
        yy, xx = np.mgrid[-R : R + 1, -R : R + 1].astype(float)
        rr = np.hypot(yy, xx)
        ring_mid = np.arange(R + 1) + 0.5
        join = (ring_mid >= s.halo_join_hfr[0] * self.hfr) & (ring_mid <= s.halo_join_hfr[1] * self.hfr)
        clipper = SigmaClip(sigma=s.halo_clip_sigma, maxiters=s.halo_clip_iterations)
        tree = cKDTree(xy)
        profiles = []
        for i in np.argsort(g):
            if len(profiles) >= s.halo_stars:
                break
            x, y = xy[i]
            m = R + _STAMP_SPARE
            if not (m <= x < W - m and m <= y < H - m):
                continue
            near = [j for j in tree.query_ball_point(xy[i], R + s.halo_mask_px) if j != i]
            if any(g[j] < g[i] + s.halo_isolation_dmag and np.hypot(*(xy[j] - xy[i])) < s.halo_isolation_px for j in near):
                continue
            if not np.any(_peak(img, x, y) >= s.linear_fraction * self.sat):
                continue  # too faint to show a far halo: the PSF stars cover these
            X, Y = int(np.rint(x)), int(np.rint(y))
            stamp = img[Y - R : Y + R + 1, X - R : X + R + 1].astype(np.float64)
            free = np.ones(rr.shape, bool)
            for j in near:
                free &= np.hypot(yy - (xy[j, 1] - Y), xx - (xy[j, 0] - X)) > s.halo_mask_px
            stamp = stamp - np.median(stamp[(rr > R - s.halo_sky_ring) & free], 0)
            r_true = np.hypot(yy - (y - Y), xx - (x - X))  # from the star's centre: on an r^-4 halo 0.5 px is 20 % at 10 px
            rings = [(r_true >= r) & (r_true < r + 1) for r in range(R + 1)]
            profile = np.array(
                [
                    np.ma.mean(clipper(stamp[ring & free], axis=0), axis=0).filled(np.nan)
                    if (ring & free).sum() > _MIN_RING_PIXELS
                    else np.full(3, np.nan)
                    for ring in rings
                ]
            )
            clipped = np.array([np.any(stamp[ring] >= CLIP_FRACTION * self.sat) for ring in rings])
            k = join & ~clipped & np.all(np.isfinite(profile), 1)
            if k.sum() < _MIN_JOIN_RINGS:
                continue
            model = np.array(
                [[self.channels[c].evaluate(xx[rings[r]] + X, yy[rings[r]] + Y, 1.0, x, y).mean() for c in range(3)] for r in np.nonzero(k)[0]]
            )
            scale = model.sum(0) / profile[k].sum(0)
            if np.all(scale > 0):
                profiles.append(profile * scale)
        if len(profiles) < s.halo_min_stars:
            return None
        P = np.array(profiles)
        seen = np.isfinite(P).any(0)  # the stamp corners: rings no star covers
        out = np.zeros(P.shape[1:])
        out[seen] = np.nanmedian(P[:, seen], 0)
        return np.clip(out, 0, None)

    def render(self, xy: np.ndarray, flux: np.ndarray, shape: tuple, *, outside: float | None = None) -> np.ndarray:
        """Image of every star's light x its flux: the PSF out to `halo_from`, the far halo (if any) from there to its
        end.

        Parameters
        ----------
        xy : (n, 2) array
            Star positions, px.
        flux : (n, 3) array
            Flux per channel.
        shape : (H, W, ...)
            Image shape.
        outside : float, optional
            Only the pixels farther than this from each star's rounded centre: the part a fit disc of that radius
            leaves out.

        Example
        -------
        >>> model_image = psf.render(xy, fluxes.flux, img.shape)
        """
        H, W = shape[:2]
        out = np.zeros((H, W, 3))
        halo = self.halo
        R = self.radius
        Rh = len(halo) - 1 if halo is not None else 0
        lim = self.render_sigma * float(self.noise[1])
        for i, (x, y) in enumerate(xy):
            if not np.any(flux[i]):
                continue
            X, Y = int(np.rint(x)), int(np.rint(y))
            y0, y1, x0, x1 = max(Y - R, 0), min(Y + R + 1, H), max(X - R, 0), min(X + R + 1, W)
            if y0 < y1 and x0 < x1:
                gy, gx = np.mgrid[y0:y1, x0:x1].astype(float)
                d = np.hypot(gy - Y, gx - X)  # the fit disc is a pixel set round the rounded centre
                keep = d > outside if outside is not None else np.ones(d.shape, bool)
                if halo is not None:
                    keep &= np.hypot(gy - y, gx - x) <= self.halo_from
                for c in range(3):
                    if flux[i, c]:
                        out[y0:y1, x0:x1, c] += np.where(keep, flux[i, c] * self.channels[c].evaluate(gx, gy, 1.0, x, y), 0.0)
            if halo is None or not flux[i, 1] * halo[min(int(self.halo_from), Rh), 1] > lim:
                continue
            y0, y1, x0, x1 = max(Y - Rh, 0), min(Y + Rh + 1, H), max(X - Rh, 0), min(X + Rh + 1, W)
            if y0 >= y1 or x0 >= x1:
                continue
            gy, gx = np.mgrid[y0:y1, x0:x1].astype(float)
            d = np.hypot(gy - y, gx - x)
            m = (d > self.halo_from) & (d <= Rh)
            if outside is not None:
                m &= np.hypot(gy - Y, gx - X) > outside
            for c in range(3):
                if flux[i, c]:
                    out[y0:y1, x0:x1, c][m] += flux[i, c] * np.interp(d[m], np.arange(Rh + 1) + 0.5, halo[:, c])
        return out

    def radial_profile(self, shape: tuple) -> tuple[np.ndarray, np.ndarray]:
        """Mean green PSF light per pixel in 1 px rings at the field centre, unit flux. -> ring centres (px), means."""
        H, W = shape[:2]
        R = self.radius
        yy, xx = np.mgrid[-R : R + 1, -R : R + 1].astype(float)
        rr = np.hypot(yy, xx)
        c = self.channels[1].evaluate(xx + W / 2, yy + H / 2, 1.0, W / 2, H / 2)
        rb = np.arange(R + 1)
        return rb + 0.5, np.array([c[(rr >= r) & (rr < r + 1)].mean() for r in rb])

    def light_at(self, shape: tuple):
        """The green light per pixel at radius r for unit flux: the PSF's radial profile out to `halo_from`, the far
        halo beyond (the PSF stars' own halo is lost in the noise there). -> f(r)."""
        rc, prof = self.radial_profile(shape)
        if self.halo is None:
            return lambda r: np.interp(r, rc, np.maximum(prof, 0))
        hc = np.arange(len(self.halo)) + 0.5
        return lambda r: np.where(
            r <= self.halo_from, np.interp(r, rc, np.maximum(prof, 0)), np.interp(r, hc, self.halo[:, 1], right=0.0)
        )

    @property
    def reach(self) -> int:
        """How far a star's modelled light reaches, px: the far halo's end, or the PSF stamp without one."""
        return self.radius if self.halo is None else max(self.radius, len(self.halo) - 1)


def _hfr(channel, xc, yc, radius):
    """Half-flux radius of one channel's PSF at (xc, yc), px."""
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1].astype(float)
    p = channel.evaluate(xx + xc, yy + yc, 1.0, xc, yc).ravel()
    r = np.hypot(yy, xx).ravel()
    o = np.argsort(r)
    return float(np.interp(0.5, np.cumsum(p[o]) / p.sum(), r[o]))
