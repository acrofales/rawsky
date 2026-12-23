# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Remove the optical starburst rays round bright stars and keep everything else: nebula striations, field stars,
satellite and asteroid trails.

Why this is needed: an objective's edges, or anything in the light path, throw thin straight rays out of every
bright star. They are fixed to the optics, not the sky (on the Pleiades they did not appear in DSS2 and stayed put
across sessions). The Merope nebula's parallel striations are real and look much like them, so a blur or a star
mask that hides the rays hides the striations too.

Method (ported from recipes ``2026-12-08_pleiades_double_cluster/pl_rays.py``, Andrew's Pleiades final): unwrap
the image round the star into polar coordinates (rows = angle, columns = radius, OpenCV ``warpPolar``). A ray is thin
in angle and long in radius. So:

1. residual = polar image - its median over a window of `arc_px` px of arc at each radius (the smooth halo goes);
2. ray = the median of that residual over `radial_px` px of radius (field stars and trails that cross the radial
   direction are shorter than that and drop out);
3. rays below `ray_sigma` x their own noise are dropped (noise is not a ray);
4. the rays are mapped back, ramped in over `ramp_px` from `r_in` and tapered out over `taper_px` before `r_out`,
   and subtracted. Nothing changes outside `r_in` < r < `r_out`.

The same polar-unwrap-and-median-over-angle idea finds diffraction spikes in survey images (Diego et al. 2024,
arXiv:2401.16473, PLCK G287.0+32.9); no Python library removes rays this way (photutils, scikit-image and the
astropy-affiliated packages were checked, 23 Dec 2026), so this is rawsky's own.

Where it fails: a real filament that points straight at the star is removed with the rays; rays inside the clipped
core (r < `r_in`) are left; a neighbour bright enough to have its own wide halo inside the zone must be protected
(`protect`), or its halo edge reads as a ray.
"""

import cv2
import numpy as np
from scipy.ndimage import median_filter

ARC_PX = 6.0
"""Half-width of the median over angle, px of arc at each radius. A ray is ~2 px wide; a fixed +-3 deg window (the
first pl_rays version) was too narrow in px inside r ~80 and missed the rays there."""
RADIAL_PX = 41
"""Length of the median over radius, px (odd). Longer than a field star's core and than the stretch of a slanted
trail inside one angle bin, shorter than a ray (pl_rays: rays ran 100-170 px)."""
TAPER_PX = 20.0
"""The rays fade out over this many px before `r_out` (pl_rays: Atlas, r_out 140, with Pleione 159 px away)."""
RAMP_PX = 4.0
"""The rays are ramped in over this many px from `r_in`. Starting 2 px further out left visible inner spikes
(pl_rays, 11 Dec v1)."""
RAY_SIGMA = 3.0
"""A ray is kept where it is above this many times its own noise (the sky noise in the residual, reduced by the radial
median). pl_rays kept every positive median (``ray_sigma=0``), which takes ~0.04 sky sigma of noise off a star
without rays (tests)."""
_MEDIAN_EFF = 1.2533
"""Noise of a median of n Gaussian samples is sqrt(pi/2) / sqrt(n) of one sample's."""


def derays(img, x, y, r_in, r_out, *, protect=None, arc_px=ARC_PX, radial_px=RADIAL_PX, taper_px=TAPER_PX, ramp_px=RAMP_PX, ray_sigma=RAY_SIGMA):
    """Remove the rays round one star at (x, y) between `r_in` and `r_out`. Returns a float32 copy.

    Parameters
    ----------
    img : (H, W) or (H, W, C) array
        Linear image; each channel is done on its own. NaN pixels stay NaN and are left out.
    x, y : float
        Star centre, px.
    r_in : float
        Where the rays start: the edge of the clipped core, px.
    r_out : int
        Where they end, px: where the star's light is lost in the sky.
    protect : (H, W) bool array, optional
        Pixels never taken for rays: other stars and anything real inside the zone.
    arc_px, radial_px, taper_px, ramp_px, ray_sigma
        See the module constants.

    Near the frame edge the missing side is filled by reflecting the image, so the medians stay sane; only pixels in
    the image are written.

    Example
    -------
    >>> clean = derays(stack, 2836, 2141, r_in=14, r_out=170, protect=other_stars)
    """
    R = int(r_out)
    if not 0 <= r_in < R or arc_px <= 0 or radial_px < 1 or radial_px % 2 == 0 or taper_px < 0 or ramp_px < 0 or ray_sigma < 0:
        raise ValueError(
            f"need 0 <= r_in < r_out, arc_px > 0, odd radial_px >= 1, taper_px, ramp_px, ray_sigma >= 0"
            f" (got {r_in}, {r_out}, {arc_px}, {radial_px}, {taper_px}, {ramp_px}, {ray_sigma})"
        )
    a = np.asarray(img, np.float32)
    out = a.copy()
    H, W = a.shape[:2]
    X, Y = int(np.rint(x)), int(np.rint(y))
    p = R + 2
    y0, y1, x0, x1 = Y - p, Y + p + 1, X - p, X + p + 1
    cy0, cy1, cx0, cx1 = max(y0, 0), min(y1, H), max(x0, 0), min(x1, W)
    if cy0 >= cy1 or cx0 >= cx1:
        return out
    pad = ((cy0 - y0, y1 - cy1), (cx0 - x0, x1 - cx1))
    n = 2 * p + 1
    if protect is None:
        prot = np.zeros((n, n), bool)
    else:
        prot = np.pad(np.asarray(protect, bool)[cy0:cy1, cx0:cx1], pad, mode="reflect")
    c = (float(x) - x0, float(y) - y0)
    yy, xx = np.mgrid[:n, :n]
    rr = np.hypot(xx - c[0], yy - c[1])
    wgt = (np.clip((rr - r_in) / ramp_px, 0, 1) if ramp_px else (rr > r_in)) * (np.clip((R - 2 - rr) / taper_px, 0, 1) if taper_px else (rr < R - 2))
    inside = np.zeros((n, n), bool)
    inside[cy0 - y0 : cy1 - y0, cx0 - x0 : cx1 - x0] = True
    chans = [None] if a.ndim == 2 else range(a.shape[2])
    for ch in chans:
        w = a[cy0:cy1, cx0:cx1] if ch is None else a[cy0:cy1, cx0:cx1, ch]
        bad = ~np.isfinite(w)
        if bad.all():
            continue
        w = np.where(bad, np.nanmedian(w), w)  # NaN left out: filled, protected, and restored below
        win = np.pad(w, pad, mode="reflect").astype(np.float32)
        pr = prot | np.pad(bad, pad, mode="reflect")
        ray = _ray_image(win, c, R, pr, arc_px, radial_px, ray_sigma)
        new = win - ray * wgt
        new = np.where(np.pad(bad, pad, mode="reflect"), np.nan, new)
        sl = (slice(cy0, cy1), slice(cx0, cx1)) if ch is None else (slice(cy0, cy1), slice(cx0, cx1), ch)
        out[sl] = new[inside].reshape(cy1 - cy0, cx1 - cx0)
    return out


def _ray_image(win, c, R, protect, arc_px, radial_px, ray_sigma):
    """The rays in a (2R+5)^2 window centred on c, as an image (polar residual -> radial median -> back)."""
    n_th = int(2 * np.pi * R)
    P = cv2.warpPolar(win, (R, n_th), c, R, cv2.WARP_POLAR_LINEAR | cv2.INTER_LINEAR)  # rows = angle, cols = radius
    med = np.empty_like(P)
    for j in range(R):  # +-arc_px of arc at every radius
        med[:, j] = median_filter(P[:, j], size=2 * int(np.ceil(arc_px * R / max(j, arc_px))) + 1, mode="wrap")
    res = P - med
    if protect.any():
        res[cv2.warpPolar(protect.astype(np.float32), (R, n_th), c, R, cv2.WARP_POLAR_LINEAR) > 0.01] = 0
    ray = median_filter(res, size=(1, radial_px), mode="nearest")
    if ray_sigma > 0:
        q = np.percentile(res, [25, 75], axis=0)
        s = median_filter((q[1] - q[0]) / 1.349, size=radial_px, mode="nearest")  # residual noise per radius (robust)
        ray = np.where(ray > ray_sigma * _MEDIAN_EFF * s / np.sqrt(radial_px), ray, 0)
    ray = np.clip(ray, 0, None).astype(np.float32)
    C = cv2.warpPolar(ray, win.shape[::-1], c, R, cv2.WARP_POLAR_LINEAR | cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
    return np.nan_to_num(C)
