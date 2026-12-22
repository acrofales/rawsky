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
"""

from dataclasses import dataclass

import numpy as np
from astropy.nddata import NDData
from astropy.stats import SigmaClip
from astropy.table import Table
from photutils.background import Background2D, MedianBackground
from photutils.psf import EPSFBuilder, EPSFStar, EPSFStars, GriddedPSFModel
from scipy.spatial import cKDTree

PSF_RADIUS = 45
"""PSF stamp half-width, px. Phase A (bench.py): 30 px stamps cut off the Evolux 62ED's blue halo, whose B/R is still
6-7x the core's beyond 10 px on the Double Cluster. Wider optics may need more; the radius is a parameter."""
ISOLATION_PX = 50.0
"""A PSF star has no catalogue star brighter than its own G + ISOLATION_DMAG within this many px: the stamp radius plus
the 5 px Phase A used (bench.isolated), so no neighbour's core falls in the stamp."""
ISOLATION_DMAG = 4.0
"""Neighbours fainter than this (< 2.5 % of the star's flux) are allowed in a PSF star's stamp (Phase A)."""
STARS_PER_CELL = 30
"""Stars stacked into each grid point's ePSF: the nearest usable stars to that point. Phase A needed at least 30 per
zone for a stable halo (fewer -> it used all zones' stars)."""
PSF_MIN_SNR = 50.0
"""A PSF star's peak is at least this many sky sigmas above the sky (Phase A kept stars with a 50-sigma total)."""
SAT_PERCENTILE = 99.999
SAT_FRACTION = 0.98
"""Default saturation level: the 99.999th percentile of each channel (the plateau of clipped star cores in a stack)
x 0.98, checked on the Phase A fields (bench.model). Pass `sat` when the camera's level is known."""
LINEAR_FRACTION = 0.5
"""PSF stars peak below this fraction of saturation, clear of the sensor's non-linear top (Phase A, bench.model)."""
EDGE_RING = 4
"""PSF stamps: the sky is the median of the outer EDGE_RING px of each stamp (Phase A, bench.model)."""
SKY_BOX = 64
"""Background2D box, px: about the prototype's 65 px smoothing (psf_fit.background), larger than a star's halo
core and small enough to follow a galaxy's disk."""
SKY_MASK_R = 10
"""Catalogue stars are masked out to this radius, px, before the sky is measured (Phase A, psf_fit.background)."""
GAIA_EPOCH = 2016.0
"""Gaia DR3 reference epoch (Gaia Collaboration, Vallenari et al. 2023)."""


@dataclass(frozen=True)
class PsfModel:
    psf: tuple  # one photutils GriddedPSFModel per channel (R, G, B); flux = light within the stamp
    sat: np.ndarray  # saturation level per channel
    noise: np.ndarray  # sky noise per pixel, per channel
    hfr: float  # green half-flux radius at the field centre, px
    radius: int  # stamp half-width, px
    used: tuple  # per grid point, the indices (into `stars`) of the stars stacked into its ePSF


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
            img[..., c], box, mask=mask, filter_size=3, sigma_clip=SigmaClip(3.0), bkg_estimator=MedianBackground()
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
    oversampling=1,
    sat=None,
) -> PsfModel:
    """Measure the PSF per channel on isolated stars, on a grid x grid set of points across the field.

    Each grid point's PSF is a photutils ePSF (EPSFBuilder) of the `stars_per_cell` usable stars nearest to it;
    between the points photutils' GriddedPSFModel interpolates. A refractor's halo changes across the field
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
    oversampling : int
        ePSF oversampling. 1 recovers a 3.5 px FWHM PSF to 0.5 % per ring (tests); raise it for sharper cores.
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

    Library check (milestone 3 Phase B, recipes ``validation/m3/b_psf_builder.py``): on the same stars, photutils'
    EPSFBuilder and Phase A's own stacking (green-centroid shift, median) give halo-to-core B/R within 4 points
    of each other on the Double Cluster, M33 and M31. That is far less than the 25 points by which that measure
    changes between two samples of the same field's stars, so photutils is used.

    Example
    -------
    >>> model = psf_model(img, gaia_stars(wcs, img.shape, g_max=14, epoch=2026.95))
    >>> model.hfr
    2.7
    """
    if int(grid) < 1 or int(stars_per_cell) < 1 or int(oversampling) < 1:
        raise ValueError(f"grid, stars_per_cell and oversampling must be >= 1 (got {grid}, {stars_per_cell}, {oversampling})")
    img = np.asarray(img, np.float32)
    H, W = img.shape[:2]
    xy = np.c_[np.asarray(stars["x"], float), np.asarray(stars["y"], float)]
    g = np.asarray(stars["g"], float)
    bg, noise = sky(img, xy)
    if sat is None:
        sat = np.array([np.percentile(img[::3, ::3, c], SAT_PERCENTILE) for c in range(3)]) * SAT_FRACTION
    sat = np.asarray(sat, float)
    m = radius + 2
    inside = (xy[:, 0] >= m) & (xy[:, 1] >= m) & (xy[:, 0] < W - m) & (xy[:, 1] < H - m)
    use = inside & _isolated(xy, g, isolation_px, isolation_dmag)
    for i in np.nonzero(use)[0]:
        X, Y = np.rint(xy[i]).astype(int)
        peak = img[Y - 2 : Y + 3, X - 2 : X + 3].reshape(-1, 3).max(0)
        use[i] = np.all(peak < LINEAR_FRACTION * sat) and peak[1] - bg[Y, X, 1] > PSF_MIN_SNR * noise[1]
    k = np.nonzero(use)[0]
    if len(k) < stars_per_cell:
        raise ValueError(f"{len(k)} usable stars for the PSF, need {stars_per_cell} (isolated, unclipped, bright enough)")
    pts = [((i + 0.5) * W / grid, (j + 0.5) * H / grid) for j in range(grid) for i in range(grid)]
    planes = [[] for _ in range(3)]
    used = []
    tree = cKDTree(xy[k])
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1].astype(float)
    edge = np.hypot(yy, xx) > radius - EDGE_RING
    for px, py in pts:
        near = k[np.atleast_1d(tree.query([px, py], stars_per_cell)[1])]
        used.append(near)
        for c in range(3):
            st = []
            for x, y in xy[near]:
                X, Y = int(np.rint(x)), int(np.rint(y))
                q = img[Y - radius : Y + radius + 1, X - radius : X + radius + 1, c]
                # local sky from the stamp's edge (Phase A bench.model): a wider sky estimate would take the halo for sky
                st.append(EPSFStar(q - np.median(q[edge]), cutout_center=(x - X + radius, y - Y + radius), origin=(X - radius, Y - radius)))
            epsf, _ = EPSFBuilder(oversampling=oversampling, progress_bar=False)(EPSFStars(st))
            planes[c].append(epsf.data / epsf.data.sum() * oversampling**2)
    psf = tuple(
        GriddedPSFModel(NDData(np.array(planes[c]), meta={"grid_xypos": pts, "oversampling": oversampling}))
        for c in range(3)
    )
    xc, yc = W / 2, H / 2
    p = psf[1].evaluate(xx + xc, yy + yc, 1.0, xc, yc).ravel()
    r = np.hypot(yy, xx).ravel()
    o = np.argsort(r)
    cum = np.cumsum(p[o]) / p.sum()
    return PsfModel(psf, sat, noise, float(np.interp(0.5, cum, r[o])), int(radius), tuple(used))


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
        ECSV file. Read when it exists; otherwise the query result is written to it. Without it, every call
        queries the ESA Gaia archive (needs ``astroquery``: ``pip install rawsky[gaia]``).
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
