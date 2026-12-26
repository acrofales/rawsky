# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Remove the optical starburst rays round bright stars and keep everything else: nebula striations, field stars,
satellite and asteroid trails.

Why this is needed: an objective's edges, or anything in the light path, throw thin straight rays out of every
bright star. They are fixed to the optics, not the sky (on the Pleiades they did not appear in DSS2 and stayed put
across sessions). The Merope nebula's parallel striations are real and look much like them, so a blur or a star
mask that hides the rays hides the striations too.

Method (first tuned by hand on a Pleiades stack, Lumix G9 + Evolux 62ED at 1.9"/px, where the defaults below were
set; "the hand-tuned version" below is that first one): unwrap the image round the star into polar coordinates
(rows = angle, columns = radius, OpenCV ``warpPolar``). A ray is thin in angle and long in radius. So:

1. residual = polar image - its median over a window of `arc_px` px of arc at each radius (the smooth halo goes);
2. ray = the median of that residual over `radial_px` px of radius (field stars and trails that cross the radial
   direction are shorter than that and drop out);
3. rays below `ray_sigma` x their own noise are dropped (noise is not a ray), and no pixel loses more than its own
   light above the angular median (small stars lined up on one radius read as a ray to step 2, and without this cap
   the hand-tuned version dug a dark hole in the sky between them, e.g. among Alcyone's companions);
4. the rays are mapped back, ramped in over `ramp_px` from `r_in` and tapered out over `taper_px` before `r_out`,
   and subtracted. Nothing changes outside `r_in` < r < `r_out`.

`arc_px`, `radial_px`, `ray_sigma`, `ramp_px` and `taper_px` are fields of `DeraySettings`; which stars are treated
(`min_clip_px`) and how far their rays reach are set by `RayFindSettings`.

The same polar-unwrap-and-median-over-angle idea finds diffraction spikes in survey images (Diego et al. 2024,
arXiv:2401.16473, PLCK G287.0+32.9); no Python library removes rays this way (photutils, scikit-image and the
astropy-affiliated packages were checked, 23 Dec 2026), so this is rawsky's own.

Where it fails: a real filament that points straight at the star is removed with the rays; rays inside the clipped
core (r < `r_in`) are left; a neighbour bright enough to have its own wide halo inside the zone must be protected
(`protect`), or its halo edge reads as a ray. `find_ray_stars` reads a star's ray reach from ring medians, so a star
inside bright nebula gets a reach well past its rays (Pleiades: Maia and Merope 229 px, against 130-140 px set by
eye); with the noise cut on that only costs time, as nothing above the noise is found out there. Stars whose clipped
core is under `min_clip_px` are skipped (Pleiades: Celaeno, Asterope, two G 5.4-5.6 stars; no visible rays left).

Usage
-----
>>> from rawsky.stars import psf, rays
>>> noise = psf.sky(stack, np.c_[stars["x"], stars["y"]])[1].mean()
>>> todo = rays.find_ray_stars(stack, stars, sat=sat, noise=noise)  # the stars with rays, and their reach
>>> clean = rays.derays_stars(stack, todo, stars)  # each one de-rayed, the other catalogue stars protected
>>> gentle = rays.derays_stars(stack, todo, stars, settings=rays.DeraySettings(ray_sigma=5.0))  # a stricter noise cut
"""

from dataclasses import dataclass
from typing import NamedTuple

import cv2
import numpy as np
from astropy.table import Table
from scipy import ndimage as ndi
from scipy.ndimage import median_filter
from scipy.stats import iqr

from rawsky import _check
from rawsky.stars.psf import CLIP_FRACTION

_MEDIAN_EFF = float(np.sqrt(np.pi / 2))
"""Noise of a median of n Gaussian samples is sqrt(pi/2) / sqrt(n) of one sample's."""
_PROTECT_POLAR_MIN = 0.01
"""A polar pixel is protected when any protected pixel feeds its interpolation (warped mask above ~0)."""


class ProtectRadius(NamedTuple):
    """Catalogue stars brighter than `g_below` are protected out to `radius_px`."""

    g_below: float
    radius_px: float


@dataclass(frozen=True)
class DeraySettings:
    """How `derays` finds and takes off the rays, and how `protect_mask` guards the other stars. The defaults were
    set on a Pleiades stack (Lumix G9 + Evolux 62ED, 1.9"/px)."""

    arc_px: float = 6.0
    """Half-width of the median over angle, px of arc at each radius. A ray is ~2 px wide; a fixed +-3 deg window was
    too narrow in px inside r ~80 and missed the rays there."""
    radial_px: int = 41
    """Length of the median over radius, px (odd). Longer than a field star's core and than the stretch of a slanted
    trail inside one angle bin, shorter than a ray (on the Pleiades rays ran 100-170 px)."""
    taper_px: float = 20.0
    """The rays fade out over this many px before `r_out` (on the Pleiades: Atlas's rays end at 140 px, with Pleione
    159 px away)."""
    ramp_px: float = 4.0
    """The rays are ramped in over this many px from `r_in`. Starting 2 px further out left visible inner spikes on the
    Pleiades."""
    ray_sigma: float = 3.0
    """A ray is kept where it is above this many times its own noise (the sky noise in the residual, reduced by the
    radial median). The hand-tuned version kept every positive median (0), which takes ~0.04 sky sigma of noise off a
    star without rays."""
    protect_radii: tuple[ProtectRadius, ...] = (ProtectRadius(6.0, 32.0), ProtectRadius(8.0, 20.0), ProtectRadius(np.inf, 9.0))
    """Other catalogue stars inside a ray zone are protected out to these radii, by G (set on the Pleiades: 32 px for
    G < 6, 20 for G < 8, 9 for the rest). Scale them with the plate scale and the seeing. The last must cover every G
    (``g_below = inf``)."""
    protect_exclude_px: float = 5.0
    """Catalogue entries closer than this to the ray star are the star itself (or its unresolved companion): not
    protected."""

    def __post_init__(self):
        if self.arc_px <= 0 or self.radial_px < 1 or self.radial_px % 2 == 0 or self.taper_px < 0 or self.ramp_px < 0 or self.ray_sigma < 0:
            raise ValueError(
                f"need arc_px > 0, odd radial_px >= 1, taper_px, ramp_px, ray_sigma >= 0"
                f" (got {self.arc_px}, {self.radial_px}, {self.taper_px}, {self.ramp_px}, {self.ray_sigma})"
            )
        g = [r.g_below for r in self.protect_radii]
        if not g or g != sorted(g) or g[-1] != np.inf or any(r.radius_px < 0 for r in self.protect_radii):
            raise ValueError(f"protect_radii {self.protect_radii}: by rising g_below, the last inf, radii >= 0")


@dataclass(frozen=True)
class RayFindSettings:
    """Which stars `find_ray_stars` treats, and how far their rays reach. The defaults were set on the same Pleiades
    stack."""

    min_clip_px: float = 6.0
    """A star gets its rays removed when its clipped core reaches at least this far, px: on the Pleiades, bursts were
    still seen round Pleione, Taygeta and Electra until every star whose clipped core reached 6 px was treated. The rays
    scale with how far the star is overexposed, so the clip radius is the measure, not the magnitude."""
    extent_sigma: float = 1.0
    """The rays end where the star's ring-median light falls below this many sky sigmas (per pixel): where its halo,
    and so its rays, are lost in the noise (the visible extent `rawsky.stars.colour` paints)."""
    max_r: int = 250
    """Largest ray radius searched, px (the longest on the Pleiades: Alcyone, 170 px)."""
    sky_ring_px: int = 10
    """The sky under a ray star is the median of the outer this many px of the `max_r` circle."""

    def __post_init__(self):
        if self.min_clip_px <= 0 or self.extent_sigma <= 0 or self.max_r < 1 or not 0 < self.sky_ring_px <= self.max_r:
            raise ValueError(
                f"need min_clip_px, extent_sigma > 0, max_r >= 1 and 0 < sky_ring_px <= max_r"
                f" (got {self.min_clip_px}, {self.extent_sigma}, {self.max_r}, {self.sky_ring_px})"
            )


def derays(img, x, y, r_in, r_out, *, protect=None, settings: DeraySettings | None = None) -> np.ndarray:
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
    settings : DeraySettings, optional
        The medians, ramp, taper and noise cut; the defaults when omitted.

    Near the frame edge the missing side is filled by reflecting the image, so the medians stay sane; only pixels in
    the image are written.

    Example
    -------
    >>> clean = derays(stack, 2836, 2141, r_in=14, r_out=170, protect=other_stars)
    """
    ds = settings or DeraySettings()
    R = int(r_out)
    if not 0 <= r_in < R:
        raise ValueError(f"need 0 <= r_in < r_out (got {r_in}, {r_out})")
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
    wgt = (np.clip((rr - r_in) / ds.ramp_px, 0, 1) if ds.ramp_px else (rr > r_in)) * (np.clip((R - 2 - rr) / ds.taper_px, 0, 1) if ds.taper_px else (rr < R - 2))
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
        ray = _ray_image(win, c, R, pr, ds.arc_px, ds.radial_px, ds.ray_sigma)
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
        res[cv2.warpPolar(protect.astype(np.float32), (R, n_th), c, R, cv2.WARP_POLAR_LINEAR) > _PROTECT_POLAR_MIN] = 0
    ray = median_filter(res, size=(1, radial_px), mode="nearest")
    if ray_sigma > 0:
        s = median_filter(iqr(res, axis=0, scale="normal"), size=radial_px, mode="nearest")  # residual noise per radius (robust)
        ray = np.where(ray > ray_sigma * _MEDIAN_EFF * s / np.sqrt(radial_px), ray, 0)
    # never more than the pixel's own light above the angular median: stars lined up on a radius read as a ray to the
    # radial median, and the sky between them would lose light it never had (a dark hole)
    ray = np.clip(np.minimum(ray, res), 0, None).astype(np.float32)
    C = cv2.warpPolar(ray, win.shape[::-1], c, R, cv2.WARP_POLAR_LINEAR | cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
    return np.nan_to_num(C)


def _xyg(stars):
    return np.asarray(stars["x"], float), np.asarray(stars["y"], float), np.asarray(stars["g"], float)


def find_ray_stars(img, stars, *, sat, noise, settings: RayFindSettings | None = None) -> Table:
    """The stars bright enough to throw rays, with where their rays start and end.

    A star qualifies when its clipped core reaches `RayFindSettings.min_clip_px`; `r_in` is that clip radius, measured from the clipped
    core's own centre, which is also the returned ``x``, ``y`` (Gaia lacks some of the brightest stars, and then a faint
    entry inside the core is the only one that finds it; ``g`` is the brightest entry in the core). A fainter catalogue
    star whose position falls in a brighter star's clipped core is that star's companion, not a ray star. `r_out` is where
    the star's ring-median light (other light in the ring is mostly not the star's, so the median) above the sky falls
    below `RayFindSettings.extent_sigma` x `noise`, capped at `RayFindSettings.max_r`; the sky is the median of the outer
    `RayFindSettings.sky_ring_px` of that circle.

    Parameters
    ----------
    img : (H, W) or (H, W, C) array
        Linear stack.
    stars : table
        Catalogue stars ``x``, ``y``, ``g`` (as `rawsky.stars.gaia.stars` gives them).
    sat : float or one per channel
        Saturation level.
    noise : float
        Sky noise per pixel (of the channel mean), e.g. ``rawsky.stars.psf.sky(img, xy)[1].mean()``.
    settings : RayFindSettings, optional
        Which stars, and how far their rays reach; the defaults when omitted.

    Returns
    -------
    Table ``x``, ``y``, ``g``, ``r_in``, ``r_out``, brightest first.

    Example
    -------
    >>> model = Psf.measure(stack, stars[stars["g"] <= 14], PsfSettings(), sat=sat)  # rawsky.stars.psf
    >>> todo = find_ray_stars(stack, stars, sat=model.sat, noise=model.noise.mean())
    """
    _check.columns(stars, ["x", "y", "g"])
    fs = settings or RayFindSettings()
    if not noise > 0:
        raise ValueError(f"need noise > 0 (got {noise})")
    max_r = fs.max_r
    a = np.asarray(img, np.float32)
    a3 = a if a.ndim == 3 else a[..., None]
    H, W = a3.shape[:2]
    clip = (a3 >= CLIP_FRACTION * np.broadcast_to(np.asarray(sat, float), (a3.shape[2],))).any(2)
    lab, _ = ndi.label(clip)
    L = a3.mean(2)
    x, y, g = _xyg(stars)
    out, taken = [], set()
    for i in np.argsort(g):
        X, Y = int(np.rint(x[i])), int(np.rint(y[i]))
        if not (0 <= X < W and 0 <= Y < H) or not lab[Y, X] or lab[Y, X] in taken:
            continue
        taken.add(lab[Y, X])
        py, px = np.nonzero(lab == lab[Y, X])
        cx, cy = px.mean(), py.mean()  # the clipped core's own centre: the catalogue may lack the star that owns it
        r_in = float(np.hypot(px - cx, py - cy).max())
        if r_in < fs.min_clip_px:
            continue
        X, Y = int(np.rint(cx)), int(np.rint(cy))
        y0, y1, x0, x1 = max(Y - max_r, 0), min(Y + max_r + 1, H), max(X - max_r, 0), min(X + max_r + 1, W)
        gy, gx = np.mgrid[y0:y1, x0:x1]
        rr = np.hypot(gx - cx, gy - cy).astype(int)
        q = L[y0:y1, x0:x1]
        sky = np.median(q[(rr >= max_r - fs.sky_ring_px) & (rr <= max_r)])
        prof = ndi.median(q, rr, index=np.arange(max_r + 1))
        below = np.nonzero((np.arange(max_r + 1) > r_in) & (np.asarray(prof) - sky < fs.extent_sigma * noise))[0]
        r_out = int(below[0]) if len(below) else int(max_r)
        out.append((cx, cy, g[i], r_in, r_out))
    cols = list(zip(*out)) or [()] * 5  # columns, not rows: astropy 6 refuses an empty rows list
    return Table([np.array(c, t) for c, t in zip(cols, (float, float, float, float, int))], names=("x", "y", "g", "r_in", "r_out"))


def protect_mask(shape, stars, x, y, r_out, *, settings: DeraySettings | None = None) -> np.ndarray:
    """The pixels round the other catalogue stars inside one ray zone, never taken for rays: a disc of
    `DeraySettings.protect_radii` (by G) round every star whose disc reaches the zone, except the ray star itself
    (within `DeraySettings.protect_exclude_px`).

    Example
    -------
    >>> clean = derays(stack, s["x"], s["y"], s["r_in"], s["r_out"], protect=protect_mask(stack.shape, stars, s["x"], s["y"], s["r_out"]))
    """
    H, W = shape[:2]
    m = np.zeros((H, W), np.uint8)
    sx, sy, sg = _xyg(stars)
    ds = settings or DeraySettings()
    d = np.hypot(sx - x, sy - y)
    for xi, yi, gi, di in zip(sx, sy, sg, d):
        rad = next(p.radius_px for p in ds.protect_radii if gi < p.g_below)
        if ds.protect_exclude_px < di < r_out + rad:
            cv2.circle(m, (round(xi), round(yi)), int(rad), 1, -1)
    return m > 0


def derays_stars(img, ray_stars, stars, *, settings: DeraySettings | None = None) -> np.ndarray:
    """`derays` for every star of `find_ray_stars`, brightest first, each with `protect_mask` round the others.

    Example
    -------
    >>> model = Psf.measure(stack, stars[stars["g"] <= 14], PsfSettings(), sat=sat)  # rawsky.stars.psf
    >>> clean = derays_stars(stack, find_ray_stars(stack, stars, sat=model.sat, noise=model.noise.mean()), stars)
    """
    out = np.array(img, np.float32)  # a copy, as `derays` returns, even with nothing to do
    for s in ray_stars:
        out = derays(out, s["x"], s["y"], s["r_in"], s["r_out"], protect=protect_mask(out.shape, stars, s["x"], s["y"], s["r_out"], settings=settings), settings=settings)
    return out
