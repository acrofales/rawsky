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

**Gaia's own colours** are mixed for blended stars (two stars inside Gaia's BP/RP window).
`rawsky.stars.gaia.blended` flags them so a crowded cluster core is not judged against Gaia colours that are themselves wrong.

**Glow check.** A bright star's halo should have one colour all round. A patch of another colour (a faint
neighbour's colour painted into the halo) shows up as a large spread of t between sectors round the star.

Where it fails: the card assumes the image's colour scale is already balanced to the Sun (pass the white you
used); it says nothing about how saturated the colours are, only about their order and side. The glow check
needs a halo brighter than the sky noise in more than half of its sectors (five of eight).

Measured on synthetic twins of real fields (each rebuilt from its Gaia positions and magnitudes with its own
measured PSF, colour, noise and saturation), where every star's true colour is known.
"""

from dataclasses import dataclass, field

import numpy as np
from astropy.stats import mad_std
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from rawsky.stars.gaia import SUN_BP_RP

FAR = 0.25
"""Stars closer than this to the Sun in BP-RP are not judged: their true t is within the noise of 0."""
T_MIN = 0.12
"""A star on the wrong side counts only when |t| is above this (about twice a bright star's scatter, 0.03-0.06,
on the test fields of `rawsky.stars.colour`): smaller is noise about white, not a colour."""
BP_RP_BINS = ((-1, 0.5), (0.5, 0.57), (1.07, 1.5), (1.5, 2.0), (2.0, 5))
"""BP-RP bins for the per-bin medians: blue, blue-white, the two sides of the Sun past FAR, red, very red."""
CROWD_BINS = ((0, 10, "<10 px"), (10, 20, "10-20 px"), (20, np.inf, ">20 px"))
"""Nearest-neighbour bins, px: inside a star's core, inside its inner halo, isolated."""
BIN_MIN_STARS = 6
"""A BP-RP bin with fewer stars than this has no median (NaN): a median of a handful of stars is noise."""
WHITE_WINDOW = 0.6
"""Stars within this of the Sun's BP-RP enter the line that finds where the colour curve crosses white. Wide enough for
a few hundred stars on the test fields, narrow enough that the curve is close to straight."""
CLIP_SIGMA = 3.0
"""That line is refitted without stars more than this many robust sigmas off it (the wrong-side stars). 3 worked on
every test field; lower it if a field has many outliers, raise it to keep more stars."""
CLIP_ITERATIONS = 4
"""Refits of that line; on the test fields the kept set stopped changing after 2-3."""

GLOW_FLAG = 0.5
"""Sector spread of t in a halo that counts as a patch: x1.65 in B/R. A clean painted halo stays under 0.1 on the
twins; the blue speckles round Double Cluster core stars measured 0.6-1.2."""
GLOW_RINGS = ((12, 20), (20, 30), (30, 40))
"""Halo rings, px from the star: outside the core (which is the star's own colour) and inside the halo."""
GLOW_FLOOR_SIGMA = 3.0
"""Sectors fainter than this many sky sigmas are left out of `glow` (3 x the noisiest channel)."""
GLOW_SECTORS = 8
"""Sectors round each star: 45 degrees each, small enough that a faint neighbour's patch fills most of one."""
GLOW_MIN_PIXELS = 10
"""Fewer free pixels in a sector than this: that sector is not measured."""
GLOW_MASK_PX = 8
"""Pixels within this many px of another catalogue star are left out of `glow`: about 3x the HFR of the test fields'
faint stars, so their cores (their own colour, not a patch in the halo) are out."""
GLOW_SELF_PX = 2.0
"""A catalogue star within this many px of the checked star is that star itself, and is not masked."""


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
    )  # median t per BP_RP_BINS bin (NaN with fewer than BIN_MIN_STARS stars)
    crowd: dict = field(
        default_factory=dict
    )  # Crowd per CROWD_BINS label, when nn was given


def _wrong(t, bp, sun, far, t_min):
    judged = np.abs(bp - sun) > far
    return judged & (np.sign(t) == np.sign(bp - sun)) & (np.abs(t) > t_min), judged


def report_card(
    t: np.ndarray,
    bp_rp: np.ndarray,
    *,
    white: float,
    nn: np.ndarray | None = None,
    sun: float = SUN_BP_RP,
    far: float = FAR,
    t_min: float = T_MIN,
    bins: tuple = BP_RP_BINS,
    bin_min_stars: int = BIN_MIN_STARS,
    white_window: float = WHITE_WINDOW,
    clip_sigma: float = CLIP_SIGMA,
) -> Card:
    """Score star colours against Gaia BP-RP.

    Parameters
    ----------
    t : array
        Measured colour per star, ln(B/R) of its total flux.
    bp_rp : array
        Gaia BP-RP of the same stars. NaN where Gaia has none.
    white : float
        The t that is white in this image (from `rawsky.stars.colour.sun_white`); the card scores ``t - white``.
    nn : array, optional
        Distance to the nearest comparable neighbour, px, for the crowding breakdown.
    sun, far, t_min : float
        The wrong-side rule: stars more than `far` from `sun` in BP-RP, with ``|t - white| > t_min``.
    bins : tuple of (lo, hi)
        BP-RP bins for the per-bin medians.
    bin_min_stars : int
        Fewer stars than this in a bin: its median is NaN.
    white_window, clip_sigma : float
        Where the colour crosses white (``Card.white_bp``): a line through the stars within `white_window` of `sun`,
        refitted `CLIP_ITERATIONS` times without the stars more than `clip_sigma` robust sigmas off it.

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
    near = np.abs(bp - sun) < white_window
    p = np.polyfit(bp[near], t[near], 1)
    for _ in range(CLIP_ITERATIONS):
        e = t[near] - np.polyval(p, bp[near])
        k = np.abs(e) < clip_sigma * mad_std(e)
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
        med[f"{a}-{b}"] = float(np.median(t[s])) if s.sum() >= bin_min_stars else np.nan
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


def glow(
    img: np.ndarray,
    stars_xy: np.ndarray,
    *,
    sky=(0.0, 0.0, 0.0),
    floor: float = 0.0,
    others: np.ndarray | None = None,
    mask_r: float = GLOW_MASK_PX,
    rings: tuple = GLOW_RINGS,
) -> np.ndarray:
    """Colour spread round each star's halo: the largest difference of t = ln(B/R) between sectors, over the rings.

    A patch shows as a spread above `GLOW_FLAG`; count flags with ``np.sum(glow(...) > GLOW_FLAG)``.

    How: each ring round the star is cut into `GLOW_SECTORS` sectors, and each sector's colour is t of its median
    pixel. A halo painted in one colour gives the same t in every sector, whatever its brightness, so the spread
    (largest t minus smallest) is about 0. A faint neighbour's colour painted into the halo fills one or two sectors
    and shows as a large spread. The median, not the mean, so a few stray pixels do not move a sector. A ring counts
    only when more than half its sectors are measured (bright enough, enough free pixels): a spread over two or three
    sectors says little about the halo all round. The star's result is the largest spread over its rings.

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
        noise. Pass `GLOW_FLOOR_SIGMA` x the sky noise per pixel; 0 counts every sector.
    others : (m, 2) array, optional
        Every catalogue star; pixels within `mask_r` px of another star are left out (its own colour is not a patch).
        Stars within `GLOW_SELF_PX` of the checked star are that star, and are not masked.
    mask_r : float
        Radius left out round each of `others`, px.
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
                if np.hypot(ox, oy) > GLOW_SELF_PX:
                    free &= np.hypot(yy - oy, xx - ox) > mask_r
        for r0, r1 in rings:
            t = np.full(GLOW_SECTORS, np.nan)
            for s in range(GLOW_SECTORS):
                m = (rr >= r0) & (rr < r1) & (sec == s) & free
                if m.sum() >= GLOW_MIN_PIXELS:
                    v = np.median(q[m], 0)
                    if v[0] > floor and v[2] > floor:
                        t[s] = np.log(v[2] / v[0])
            if np.isfinite(t).sum() > GLOW_SECTORS // 2:  # more than half the sectors measured
                out[i] = np.nanmax([out[i], np.nanmax(t) - np.nanmin(t)])
    return out
