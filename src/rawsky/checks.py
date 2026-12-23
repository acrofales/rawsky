# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Checks that measure a result without changing it: the star-colour report card and the glow check.

**Report card.** Each star's measured colour t = ln(B/R) (0 = white) is compared with its Gaia BP-RP. A real
star colour only has to land on the right side of white: a star clearly bluer than the Sun (BP-RP well
below 0.82) must have t > 0, a clearly redder one t < 0. The card counts the stars on the wrong side, the rank
correlation (Spearman) of t with BP-RP, the scatter about a smooth colour curve, and where the colour curve
crosses white (which should be the Sun's BP-RP). Gaia is only the measuring stick here: nothing in this module
sets a colour.

**Gaia's own colours** are mixed for blended stars (two stars inside Gaia's BP/RP window). `gaia_blended`
flags them so a crowded cluster core is not judged against Gaia colours that are themselves wrong.

**Glow check.** A bright star's halo should have one colour all round. A patch of another colour (a faint
neighbour's colour painted into the halo) shows up as a large spread of t between sectors round the star.

Where it fails: the card assumes the image's colour scale is already balanced to the Sun (pass the white you
used); it says nothing about how saturated the colours are, only about their order and side. The glow check
needs a halo brighter than the sky noise in at least five of its eight sectors.

Measured on the Phase A synthetic twins of real fields (recipes ``validation/m3/stick.py``), where every
star's true colour is known.
"""

from dataclasses import dataclass, field

import numpy as np
from astropy.stats import mad_std
from numpy.polynomial.polynomial import polyval
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

SUN_BP_RP = 0.82
"""Gaia DR3 BP-RP of the Sun (Casagrande & VandenBerg 2018, MNRAS 479, L102). White in a balanced image."""
FAR = 0.25
"""Stars closer than this to the Sun in BP-RP are not judged: their true t is within the noise of 0."""
T_MIN = 0.12
"""A star on the wrong side counts only when |t| is above this (about twice a bright star's scatter, 0.03-0.06,
on the Phase A fields): smaller is noise about white, not a colour."""
BP_RP_BINS = ((-1, 0.5), (0.5, 0.57), (1.07, 1.5), (1.5, 2.0), (2.0, 5))
"""BP-RP bins for the per-bin medians: blue, blue-white, the two sides of the Sun past FAR, red, very red."""
CROWD_BINS = ((0, 10, "<10 px"), (10, 20, "10-20 px"), (20, np.inf, ">20 px"))
"""Nearest-neighbour bins, px: inside a star's core, inside its inner halo, isolated (Phase A breakdown)."""

GLOW_FLAG = 0.5
"""Sector spread of t in a halo that counts as a patch: x1.65 in B/R. A clean painted halo stays under 0.1 on the
Phase A twins; the blue speckles round Double Cluster core stars measured 0.6-1.2."""
GLOW_RINGS = ((12, 20), (20, 30), (30, 40))
"""Halo rings, px from the star: outside the core (which is the star's own colour) and inside the halo."""
GLOW_FLOOR_SIGMA = 3.0
"""Sectors fainter than this many sky sigmas are left out of `glow` (Phase A stick.glow: 3 x the noisiest channel)."""
GLOW_SECTORS = 8
GLOW_MIN_PIXELS = 10
"""Fewer free pixels in a sector than this: that sector is not measured."""

C_STAR_PIECES = (
    (0.5, (1.154360, 0.033772, 0.032277)),
    (4.0, (1.162004, 0.011464, 0.049255, -0.005879)),
    (np.inf, (1.057572, 0.140537)),
)
"""Expected ``phot_bp_rp_excess_factor`` of a clean, isolated star as a function of x = BP-RP (Riello et al. 2021,
A&A 649, A3, eq. 6 and Table 2): one polynomial per piece, (upper bound of x, coefficients a0, a1, ... of x^0, x^1, ...).
The measured excess minus this is the corrected excess C*, about 0 for clean photometry."""
C_STAR_SIGMA = (0.0059898, 8.817481e-12, 7.618399)
"""1 sigma scatter of C* for clean stars at magnitude G: a + b * G**c (Riello et al. 2021, eq. 18), as (a, b, c)."""
BLEND_SIGMA = 3.0
"""|C*| beyond this many sigma_C*(G) = BP/RP photometry blended or contaminated (Riello et al. 2021, A&A 649, A3)."""
BLEND_WINDOW_ARCSEC = 3.5
"""Gaia's BP/RP window is 3.5 x 2.1 arcsec (Riello et al. 2021). Its angle on the sky changes from scan to scan, so
any neighbour within the long side counts."""
BLEND_DMAG = 2.5
"""A neighbour at most this much fainter (>= 10 % of the star's flux) mixes its colour."""


@dataclass(frozen=True)
class Crowd:
    n: int  # stars in this bin that are judged (far from the Sun's colour)
    wrong: float  # share of them on the wrong side of white


@dataclass(frozen=True)
class Card:
    n: int  # stars scored (with a measured t and a Gaia BP-RP)
    n_no_colour: int  # stars left out: t or BP-RP missing
    wrong: float  # share of judged stars on the wrong side of white
    n_wrong: int
    spearman: float  # rank correlation of t with BP-RP (a perfect order is -1)
    scatter: float  # robust scatter of t about a quadratic in BP-RP
    white_bp: float  # BP-RP where the colour curve crosses white (the Sun is 0.82)
    bins: dict = field(
        default_factory=dict
    )  # median t per BP_RP_BINS bin (NaN with fewer than 6 stars)
    crowd: dict = field(
        default_factory=dict
    )  # Crowd per CROWD_BINS label, when nn was given


def _wrong(t, bp, sun, far, t_min):
    judged = np.abs(bp - sun) > far
    return judged & (np.sign(t) == np.sign(bp - sun)) & (np.abs(t) > t_min), judged


def report_card(
    t, bp_rp, *, white, nn=None, sun=SUN_BP_RP, far=FAR, t_min=T_MIN, bins=BP_RP_BINS
) -> Card:
    """Score star colours against Gaia BP-RP.

    Parameters
    ----------
    t : array
        Measured colour per star, ln(B/R) of its total flux.
    bp_rp : array
        Gaia BP-RP of the same stars. NaN where Gaia has none.
    white : float
        The t that is white in this image (from `rawsky.starcolour.sun_white`); the card scores ``t - white``.
    nn : array, optional
        Distance to the nearest comparable neighbour, px, for the crowding breakdown.
    sun, far, t_min : float
        The wrong-side rule: stars more than `far` from `sun` in BP-RP, with ``|t - white| > t_min``.
    bins : tuple of (lo, hi)
        BP-RP bins for the per-bin medians.

    Example
    -------
    >>> card = report_card(t, gaia["bp_rp"], white=w, nn=nn)
    >>> print(f"{100 * card.wrong:.1f} % on the wrong side, Spearman {card.spearman:.2f}")
    """
    t, bp = np.asarray(t, float), np.asarray(bp_rp, float)
    if t.shape != bp.shape:
        raise ValueError(f"t has {t.size} stars, bp_rp {bp.size}")
    ok = np.isfinite(t) & np.isfinite(bp)
    t, bp = t[ok] - white, bp[ok]
    w, judged = _wrong(t, bp, sun, far, t_min)
    # where the colour crosses white: a line fitted near the Sun, clipped at 3 sigma (outliers are the wrong-side stars)
    near = np.abs(bp - sun) < 0.6
    p = np.polyfit(bp[near], t[near], 1)
    for _ in range(4):
        e = t[near] - np.polyval(p, bp[near])
        k = np.abs(e) < 3 * mad_std(e)
        p = np.polyfit(bp[near][k], t[near][k], 1)
    q = np.polyfit(bp, t, 2)
    crowd = {}
    if nn is not None:
        nn = np.asarray(nn, float)[ok]
        for lo, hi, label in CROWD_BINS:
            s = judged & (nn >= lo) & (nn < hi)
            crowd[label] = Crowd(int(s.sum()), float(w[s].sum() / max(s.sum(), 1)))
    med = {}
    for a, b in bins:
        s = (bp >= a) & (bp < b)
        med[f"{a}-{b}"] = float(np.median(t[s])) if s.sum() > 5 else np.nan
    return Card(
        n=int(ok.sum()),
        n_no_colour=int((~ok).sum()),
        wrong=float(w.sum() / max(judged.sum(), 1)),
        n_wrong=int(w.sum()),
        spearman=float(spearmanr(t, bp)[0]),
        scatter=float(mad_std(t - np.polyval(q, bp))),
        white_bp=float(-p[1] / p[0]),
        bins=med,
        crowd=crowd,
    )


def gaia_blended(stars, *, pixel_scale) -> np.ndarray:
    """Flag Gaia stars whose BP-RP is itself mixed: excess flux in BP+RP beyond 3 sigma of the corrected C*
    (Riello et al. 2021, eq. 6 and 18), or a neighbour within Gaia's BP/RP window that is bright enough to matter.

    Parameters
    ----------
    stars : table
        Columns ``x``, ``y`` (px), ``g``, ``bp_rp`` and ``excess`` (``phot_bp_rp_excess_factor``), as
        `rawsky.starcolour.gaia_stars` returns them.
    pixel_scale : float
        Image scale, arcsec/px.

    Example
    -------
    >>> keep = ~gaia_blended(stars, pixel_scale=1.9)
    """
    x, g = np.asarray(stars["bp_rp"], float), np.asarray(stars["g"], float)
    expected = np.select(
        [x < hi for hi, _ in C_STAR_PIECES], [polyval(x, c) for _, c in C_STAR_PIECES], np.nan
    )
    c_star = np.asarray(stars["excess"], float) - expected
    a, b, c = C_STAR_SIGMA
    sigma = a + b * g**c
    out = np.abs(c_star) > BLEND_SIGMA * sigma
    xy = np.c_[np.asarray(stars["x"], float), np.asarray(stars["y"], float)]
    for i, js in enumerate(
        cKDTree(xy).query_ball_point(xy, BLEND_WINDOW_ARCSEC / pixel_scale)
    ):
        out[i] |= any(j != i and g[j] < g[i] + BLEND_DMAG for j in js)
    return out


def glow(
    img, stars_xy, *, sky=(0.0, 0.0, 0.0), floor=0.0, others=None, mask_r=8, rings=GLOW_RINGS
) -> np.ndarray:
    """Colour spread round each star's halo: the largest difference of t = ln(B/R) between sectors, over the rings.

    A patch shows as a spread above `GLOW_FLAG`; count flags with ``np.sum(glow(...) > GLOW_FLAG)``.

    Parameters
    ----------
    img : (H, W, 3) array
        The coloured image to check (linear, before the stretch).
    stars_xy : (n, 2) array
        Bright stars to check, px.
    sky : 3 floats
        Sky level per channel, subtracted first.
    floor : float
        A sector counts only where its median R and B are above this (after the sky): below it the "colour" is sky
        noise. Pass `GLOW_FLOOR_SIGMA` x the sky noise per pixel, as Phase A did; 0 counts every sector.
    others : (m, 2) array, optional
        Every catalogue star; pixels within `mask_r` px of another star are left out (its own colour is not a patch).
    rings : tuple of (r_in, r_out)
        Halo rings, px.

    Returns
    -------
    array, one spread per star; NaN when the star is too near the edge or its halo too faint.

    Example
    -------
    >>> flags = glow(rgb, bright_xy, sky=sky, floor=GLOW_FLOOR_SIGMA * noise.max(), others=all_xy) > GLOW_FLAG
    """
    R = int(max(r for _, r in rings))
    yy, xx = np.mgrid[-R : R + 1, -R : R + 1]
    rr = np.hypot(yy, xx)
    sec = ((np.arctan2(yy, xx) + np.pi) / (2 * np.pi) * GLOW_SECTORS).astype(
        int
    ) % GLOW_SECTORS
    H, W = img.shape[:2]
    tree = cKDTree(others) if others is not None else None
    out = np.full(len(stars_xy), np.nan)
    for i, (x, y) in enumerate(np.rint(np.asarray(stars_xy)).astype(int)):
        if min(x, y, W - x - 1, H - y - 1) < R:
            continue
        q = img[y - R : y + R + 1, x - R : x + R + 1].astype(np.float64) - np.asarray(
            sky
        )
        free = np.ones(rr.shape, bool)
        if tree is not None:
            for j in tree.query_ball_point([x, y], R + mask_r):
                ox, oy = others[j][0] - x, others[j][1] - y
                if ox * ox + oy * oy > 4:
                    free &= np.hypot(yy - oy, xx - ox) > mask_r
        for r0, r1 in rings:
            t = np.full(GLOW_SECTORS, np.nan)
            for s in range(GLOW_SECTORS):
                m = (rr >= r0) & (rr < r1) & (sec == s) & free
                if m.sum() >= GLOW_MIN_PIXELS:
                    v = np.median(q[m], 0)
                    if v[0] > floor and v[2] > floor:
                        t[s] = np.log(v[2] / v[0])
            if np.isfinite(t).sum() > GLOW_SECTORS // 2:
                out[i] = np.nanmax([out[i], np.nanmax(t) - np.nanmin(t)])
    return out
