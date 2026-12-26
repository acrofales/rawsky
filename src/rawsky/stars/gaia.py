# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Everything Gaia: the star catalogue on the image, and the Gaia-specific numbers used to judge its colours.

`stars` fetches Gaia DR3 stars (ESA Gaia archive, via ``astroquery``; or a cache file) and moves them to the image's
date and pixels. `blended` flags stars whose Gaia BP-RP is itself mixed by a neighbour, so they are not used as a
colour yardstick. Every constant here is a property of Gaia DR3 or a published calibration of it.

Gaia only places stars and measures results: rawsky never paints a colour from it.

Where it fails: the positions are only as good as the image's plate solution (without one, `stars` raises; off by a
pixel or more, `rawsky.stars.photometry.StarFit` warns). Stars with no Gaia proper motion (two-parameter solutions)
stay where Gaia put them at its epoch. A cache that does not record its depth and sky circle, or holds another
field, raises: delete it and it is fetched again.

Usage
-----
>>> stars = gaia.stars(header, img.shape, g_max=16, epoch=2026.95, cache="gaia.ecsv")  # header from read_fits
>>> mixed = gaia.blended(stars, pixel_scale=1.9)  # Gaia's own colour is not a yardstick for these
"""

import numpy as np
from astropy.table import Table
from numpy.polynomial.polynomial import polyval

from rawsky import _check
from rawsky.siril import plate_solution, world_to_pixel
from rawsky.stars.psf import PsfSettings, _isolated

GAIA_EPOCH = 2016.0
"""Gaia DR3 reference epoch (Gaia Collaboration, Vallenari et al. 2023)."""
_CACHE_TOLERANCE_DEG = 1e-9
"""A cached circle still covers a frame that overshoots it by this much: float error in recomputing the separation.
The stored circle is the one queried (centre rounded to 1e-6 deg as sent, radius rounded up to cover that)."""
SUN_BP_RP = 0.82
"""Gaia DR3 BP-RP of the Sun (Casagrande & VandenBerg 2018, MNRAS 479, L102). White in a balanced image."""

_C_STAR_PIECES = (
    (0.5, (1.154360, 0.033772, 0.032277)),
    (4.0, (1.162004, 0.011464, 0.049255, -0.005879)),
    (np.inf, (1.057572, 0.140537)),
)
"""Expected ``phot_bp_rp_excess_factor`` of a clean, isolated star as a function of x = BP-RP (Riello et al. 2021,
A&A 649, A3, eq. 6 and Table 2): one polynomial per piece, (upper bound of x, coefficients a0, a1, ... of x^0, x^1, ...).
The measured excess minus this is the corrected excess C*, about 0 for clean photometry. A property of Gaia DR3: a new
calibration means a new version of this module, not a parameter."""
_C_STAR_SIGMA = (0.0059898, 8.817481e-12, 7.618399)
"""1 sigma scatter of C* for clean stars at magnitude G: a + b * G**c (Riello et al. 2021, eq. 18), as (a, b, c)."""
_BLEND_WINDOW_ARCSEC = 3.5
"""Gaia's BP/RP window is 3.5 x 2.1 arcsec (Riello et al. 2021). Its angle on the sky changes from scan to scan, so
any neighbour within the long side counts."""

BLEND_SIGMA = 3.0
"""Default cut: ``|C*|`` beyond this many sigma_C*(G) = BP/RP photometry blended or contaminated. Riello et al. 2021 leave
the multiple to the user (their examples use 1, 3 and 5); 3 is the usual choice."""
BLEND_DMAG = 2.5
"""Default: a neighbour at most this much fainter (>= 10 % of the star's flux) mixes the star's colour."""


def stars(header, shape: tuple, *, g_max: float, epoch, cache=None, margin: float = PsfSettings().radius) -> Table:
    """Gaia DR3 stars on the image, moved from Gaia's epoch to the image's by their proper motion.

    Parameters
    ----------
    header : astropy.io.fits.Header
        The image's header from `rawsky.siril.read_fits`, with its plate solution (Siril writes one): x, y come out
        in the pixels of the array `read_fits` returns, whichever way the file stores its rows.
    shape : (H, W, ...)
        Image shape.
    g_max : float
        Faintest G magnitude. For `rawsky.stars.photometry.StarFit` this is the scored depth plus its `fit_depth`.
    epoch : float or astropy.time.Time
        Date of the image (decimal year, or a Time from the header's DATE-OBS).
    cache : path, optional
        ECSV file. Read when it exists; otherwise the query result is written to it, with its `g_max` and the sky
        circle it covers (``meta``: ``g_max``, ``ra``, ``dec``, ``radius`` in deg). A cache written to a shallower
        `g_max`, for a circle that does not hold this frame and its margin (another target, another framing), or
        without these records (by hand, or by rawsky before it recorded the circle) raises: it could silently lack
        stars. Without a cache, every
        call queries the ESA Gaia archive (needs ``astroquery``: ``pip install rawsky[gaia]``).
    margin : float
        Stars up to this many px outside the frame are kept: their halos reach into it. Default: the PSF radius
        (`rawsky.stars.psf.PsfSettings.radius`), as far as the fit models a star's light.

    Returns
    -------
    Table with ``x``, ``y`` (px, 0-based, top-down as `rawsky.siril.read_fits` arrays), ``g``, ``bp_rp`` (NaN when Gaia has none), ``excess``
    (``phot_bp_rp_excess_factor``), plus the raw columns.

    Example
    -------
    >>> s = stars(header, img.shape, g_max=16, epoch=Time(header["DATE-OBS"]), cache="gaia.ecsv")
    """
    from pathlib import Path

    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astropy.time import Time

    wcs = plate_solution(header)  # the query box is symmetric, so the file's row order does not change it
    H, W = shape[:2]
    c0 = wcs.pixel_to_world((W - 1) / 2, (H - 1) / 2)  # 0-based pixel centres: the frame spans -0.5 to W - 0.5
    lo_x, hi_x, lo_y, hi_y = -0.5 - margin, W - 0.5 + margin, -0.5 - margin, H - 0.5 + margin
    rad = max(c0.separation(wcs.pixel_to_world(x, y)).deg for x, y in ((lo_x, lo_y), (hi_x, hi_y), (lo_x, hi_y), (hi_x, lo_y)))
    if cache is not None and Path(cache).exists():
        t = Table.read(cache)
        if not {"g_max", "ra", "dec", "radius"} <= t.meta.keys():
            raise ValueError(f"the cache {cache} does not say what it holds (its G depth and sky circle): delete it")
        if t.meta["g_max"] < g_max:  # written by an earlier call, to a shallower depth
            raise ValueError(f"the cache {cache} holds G <= {t.meta['g_max']}, asked for G <= {g_max}: delete it or pass another path")
        held = SkyCoord(t.meta["ra"], t.meta["dec"], unit="deg")
        if c0.separation(held).deg + rad > t.meta["radius"] + _CACHE_TOLERANCE_DEG:
            raise ValueError(
                f"the cache {cache} holds the stars within {t.meta['radius']:.3f} deg of RA {held.ra.deg:.3f}, "
                f"Dec {held.dec.deg:.3f}, which does not cover this frame and its margin: pass another path"
            )
    else:
        try:
            from astroquery.gaia import Gaia
        except ImportError:
            raise ImportError("querying the Gaia archive needs astroquery: pip install rawsky[gaia], or pass a cache "
                              "file that already holds the stars") from None

        ra0, dec0 = round(float(c0.ra.deg), 6), round(float(c0.dec.deg), 6)  # the centre as sent
        rad_q = np.ceil((rad + SkyCoord(ra0, dec0, unit="deg").separation(c0).deg) * 1e5) / 1e5  # covers the frame
        q = (
            "SELECT ra, dec, pmra, pmdec, phot_g_mean_mag, bp_rp, phot_bp_rp_excess_factor FROM gaiadr3.gaia_source "
            f"WHERE 1 = CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra0:.6f}, {dec0:.6f}, {rad_q:.5f})) "
            f"AND phot_g_mean_mag <= {g_max:.3f}"
        )
        t = Gaia.launch_job_async(q).get_results()
        t = Table({n: np.ma.filled(np.asarray(t[n], float) if not np.ma.isMaskedArray(t[n]) else t[n].astype(float), np.nan) for n in t.colnames})
        t.meta.update(g_max=float(g_max), ra=ra0, dec=dec0, radius=float(rad_q))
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
    x, y = world_to_pixel(header, c, H)
    on = (x > -margin) & (y > -margin) & (x < W + margin) & (y < H + margin)
    out = t[on]
    out["x"], out["y"] = x[on], y[on]
    out["g"] = np.asarray(out["phot_g_mean_mag"], float)
    out["bp_rp"] = np.asarray(out["bp_rp"], float)
    out["excess"] = np.asarray(out["phot_bp_rp_excess_factor"], float)
    return out


def blended(stars: Table, *, pixel_scale: float, n_sigma: float = BLEND_SIGMA, dmag: float = BLEND_DMAG) -> np.ndarray:
    """Flag Gaia stars whose BP-RP is itself mixed: excess flux in BP+RP beyond `n_sigma` of the corrected C*
    (Riello et al. 2021, eq. 6 and 18), or a neighbour within Gaia's BP/RP window that is bright enough to matter.

    Parameters
    ----------
    stars : table
        Columns ``x``, ``y`` (px), ``g``, ``bp_rp`` and ``excess`` (``phot_bp_rp_excess_factor``), as
        `stars` returns them.
    pixel_scale : float
        Image scale, arcsec/px.
    n_sigma : float
        ``|C*|`` beyond this many sigma_C*(G) flags the star.
    dmag : float
        A neighbour inside the window at most this much fainter flags the star (a brighter one always does).

    Example
    -------
    >>> keep = ~blended(stars, pixel_scale=1.9)
    """
    _check.columns(stars, ["x", "y", "g", "bp_rp", "excess"])
    x, g = np.asarray(stars["bp_rp"], float), np.asarray(stars["g"], float)
    expected = np.select(
        [x < hi for hi, _ in _C_STAR_PIECES], [polyval(x, c) for _, c in _C_STAR_PIECES], np.nan
    )
    c_star = np.asarray(stars["excess"], float) - expected
    a, b, c = _C_STAR_SIGMA
    sigma = a + b * g**c
    out = np.abs(c_star) > n_sigma * sigma
    xy = np.c_[np.asarray(stars["x"], float), np.asarray(stars["y"], float)]
    return out | ~_isolated(xy, g, _BLEND_WINDOW_ARCSEC / pixel_scale, dmag)
