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
needs a halo brighter than the sky noise in more than half of its sectors (five of the default eight).

Usage
-----
>>> result = colour.colour_stars(img, stars, score_g_max=14)
>>> card = report_card(result.t, stars["bp_rp"][result.fluxes.index], white=0.0, nn=result.fluxes.nn)
>>> print(f"{100 * card.wrong:.1f} % on the wrong side, Spearman {card.spearman:.2f}")

Measured on synthetic twins of real fields (each rebuilt from its Gaia positions and magnitudes with its own
measured PSF, colour, noise and saturation), where every star's true colour is known.
"""

from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
from astropy.stats import mad_std
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from rawsky import _check
from rawsky.stars.gaia import SUN_BP_RP


class ColourBin(NamedTuple):
    """A BP-RP range, ``lo <= bp_rp < hi``."""

    lo: float
    hi: float


class CrowdBin(NamedTuple):
    """A nearest-neighbour distance range, px, ``lo <= nn < hi``, and its name in `Card.crowd`."""

    lo: float
    hi: float
    label: str


class Ring(NamedTuple):
    """A ring round a star, px from its centre, ``r_in <= r < r_out``."""

    r_in: float
    r_out: float


@dataclass(frozen=True)
class CardSettings:
    """The rules of `report_card`. The defaults were set on synthetic twins of the test fields."""

    sun: float = SUN_BP_RP
    """BP-RP of a white star: the Sun's."""
    far: float = 0.25
    """Stars closer than this to `sun` in BP-RP are not judged: their true t is within the noise of 0."""
    t_min: float = 0.12
    """A star on the wrong side counts only when ``|t|`` is above this (about twice a bright star's scatter, 0.03-0.06,
    on the test fields of `rawsky.stars.colour`): smaller is noise about white, not a colour."""
    colour_bins: tuple[ColourBin, ...] = (
        ColourBin(-1, 0.5),
        ColourBin(0.5, 0.57),
        ColourBin(1.07, 1.5),
        ColourBin(1.5, 2.0),
        ColourBin(2.0, 5),
    )
    """BP-RP ranges for the per-bin medians in `Card.bins`: blue, blue-white, the two sides of the Sun just past
    `far`, red, very red."""
    crowd_bins: tuple[CrowdBin, ...] = (
        CrowdBin(0, 10, "<10 px"),
        CrowdBin(10, 20, "10-20 px"),
        CrowdBin(20, np.inf, ">20 px"),
    )
    """Nearest-neighbour ranges for `Card.crowd`: inside a star's core, inside its inner halo, isolated."""
    bin_min_stars: int = 6
    """A colour bin with fewer stars than this has no median (NaN): a median of a handful of stars is noise."""
    white_window: float = 0.6
    """Stars within this of `sun` in BP-RP enter the line that finds where the colour curve crosses white. Wide
    enough for a few hundred stars on the test fields, narrow enough that the curve is close to straight."""
    clip_sigma: float = 3.0
    """That line is refitted without the stars more than this many robust sigmas off it (the wrong-side stars). 3
    worked on every test field; lower it if a field has many outliers, raise it to keep more stars."""
    clip_iterations: int = 4
    """Refits of that line; on the test fields the kept set stopped changing after 2-3."""

    def __post_init__(self):
        for b in (*self.colour_bins, *self.crowd_bins):
            if not b.lo < b.hi:
                raise ValueError(f"bin {b}: lo must be below hi")


@dataclass(frozen=True)
class GlowSettings:
    """The geometry of `glow`. The defaults were set on synthetic twins of the test fields."""

    rings: tuple[Ring, ...] = (Ring(12, 20), Ring(20, 30), Ring(30, 40))
    """Halo rings: outside the core (which is the star's own colour) and inside the halo."""
    sectors: int = 8
    """Sectors per ring: 45 degrees each, small enough that a faint neighbour's patch fills most of one."""
    min_pixels: int = 10
    """Fewer free pixels in a sector than this: that sector is not measured."""
    mask_px: float = 8
    """Pixels within this many px of another catalogue star are left out: about 3x the HFR of the test fields'
    faint stars, so their cores (their own colour, not a patch in the halo) are out."""
    self_px: float = 2.0
    """A catalogue star within this many px of the checked star is that star itself, and is not masked."""

    def __post_init__(self):
        if not self.rings or any(not 0 <= r.r_in < r.r_out for r in self.rings):
            raise ValueError(f"rings {self.rings}: need at least one, each with 0 <= r_in < r_out")
        if self.sectors < 2:
            raise ValueError(f"sectors {self.sectors}: need at least 2")


GLOW_FLAG = 0.5
"""Sector spread of t in a halo that counts as a patch: x1.65 in B/R. A clean painted halo stays under 0.1 on the
twins; the blue speckles round Double Cluster core stars measured 0.6-1.2."""
GLOW_FLOOR_SIGMA = 3.0
"""Pass ``floor = GLOW_FLOOR_SIGMA * sky noise`` (the noisiest channel) to `glow`: fainter sectors are sky noise."""


@dataclass(frozen=True)
class Crowd:
    """The wrong-side count for the stars in one crowding bin."""

    n: int
    """Stars in this bin that are judged (far from the Sun's colour)."""
    wrong: float
    """Share of them on the wrong side of white."""


@dataclass(frozen=True)
class Card:
    """The report card of one image's star colours."""

    n: int
    """Stars scored (with a measured t and a Gaia BP-RP)."""
    n_no_colour: int
    """Stars left out: t or BP-RP missing."""
    wrong: float
    """Share of the judged stars on the wrong side of white."""
    n_wrong: int
    """Number of them."""
    spearman: float
    """Rank correlation of t with BP-RP (a perfect order is -1)."""
    scatter: float
    """Robust scatter of t about a quadratic in BP-RP."""
    white_bp: float
    """BP-RP where the colour curve crosses white (the Sun's is 0.82)."""
    bins: dict = field(default_factory=dict)
    """Median t per `CardSettings.colour_bins` bin, keyed "lo-hi" (NaN with fewer than `bin_min_stars` stars)."""
    crowd: dict = field(default_factory=dict)
    """`Crowd` per `CardSettings.crowd_bins` label, when nn was given."""


def _wrong(t, bp, sun, far, t_min):
    judged = np.abs(bp - sun) > far
    return judged & (np.sign(t) == np.sign(bp - sun)) & (np.abs(t) > t_min), judged


_MIN_LINE_STARS = 3  # the white line through the Sun-like stars: 2 points fix a line, a third leaves one to clip


def report_card(
    t: np.ndarray,
    bp_rp: np.ndarray,
    *,
    white: float,
    nn: np.ndarray | None = None,
    settings: CardSettings | None = None,
) -> Card:
    """Score star colours against Gaia BP-RP.

    Stars more than `CardSettings.far` from the Sun's BP-RP are judged; one counts as wrong when ``t - white`` is
    on the wrong side of 0 by more than `CardSettings.t_min`. Where the colour crosses white (`Card.white_bp`) is a
    line through the stars within `CardSettings.white_window` of the Sun, refitted `CardSettings.clip_iterations`
    times without the stars more than `CardSettings.clip_sigma` robust sigmas off it (the wrong-side stars).

    Parameters
    ----------
    t : array
        Measured colour per star, ln(B/R) of its total flux.
    bp_rp : array
        Gaia BP-RP of the same stars. NaN where Gaia has none.
    white : float
        The t that is white in this image (from `rawsky.stars.colour.sun_white`); the card scores ``t - white``.
    nn : array, optional
        Distance to the nearest comparable neighbour, px, for the crowding breakdown (`Card.crowd`).
    settings : CardSettings, optional
        The rules; the defaults when omitted.

    Example
    -------
    >>> card = report_card(t, gaia["bp_rp"], white=w, nn=nn)
    >>> print(f"{100 * card.wrong:.1f} % on the wrong side, Spearman {card.spearman:.2f}")
    """
    if nn is not None:
        _check.one_length(t=t, nn=nn)
    cs = settings or CardSettings()
    t, bp = np.asarray(t, float), np.asarray(bp_rp, float)
    if t.shape != bp.shape:
        raise ValueError(f"t has {t.size} stars, bp_rp {bp.size}")
    ok = np.isfinite(t) & np.isfinite(bp)
    t, bp = t[ok] - white, bp[ok]
    w, judged = _wrong(t, bp, cs.sun, cs.far, cs.t_min)
    near = np.abs(bp - cs.sun) < cs.white_window
    if near.sum() < _MIN_LINE_STARS:
        raise ValueError(f"only {near.sum()} Sun-like stars (BP-RP within {cs.white_window} of {cs.sun}) with a colour:"
                         " measure fainter stars (a deeper g_max) or widen CardSettings.white_window")
    p = np.polyfit(bp[near], t[near], 1)
    for _ in range(cs.clip_iterations):
        e = t[near] - np.polyval(p, bp[near])
        k = np.abs(e) < cs.clip_sigma * mad_std(e)
        p = np.polyfit(bp[near][k], t[near][k], 1)
    q = np.polyfit(bp, t, 2)
    crowd = {}
    if nn is not None:
        nn = np.asarray(nn, float)[ok]
        for b in cs.crowd_bins:
            s = judged & (nn >= b.lo) & (nn < b.hi)
            crowd[b.label] = Crowd(int(s.sum()), float(w[s].sum() / max(s.sum(), 1)))
    med = {}
    for b in cs.colour_bins:
        s = (bp >= b.lo) & (bp < b.hi)
        med[f"{b.lo}-{b.hi}"] = float(np.median(t[s])) if s.sum() >= cs.bin_min_stars else np.nan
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
    settings: GlowSettings | None = None,
) -> np.ndarray:
    """Colour spread round each star's halo: the largest difference of t = ln(B/R) between sectors, over the rings.

    A patch shows as a spread above `GLOW_FLAG`; count flags with ``np.sum(glow(...) > GLOW_FLAG)``.

    How: each ring round the star (`GlowSettings.rings`) is cut into `GlowSettings.sectors` sectors, and each sector's colour is t of its median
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
        Every catalogue star; pixels within `GlowSettings.mask_px` of another star are left out (its own colour is not
        a patch). Stars within `GlowSettings.self_px` of the checked star are that star, and are not masked.
    settings : GlowSettings, optional
        Rings, sectors and masking; the defaults when omitted.

    Returns
    -------
    array, one spread per star; NaN when the star is too near the edge or its halo too faint.

    Example
    -------
    >>> flags = glow(rgb, bright_xy, sky=sky, floor=GLOW_FLOOR_SIGMA * noise.max(), others=all_xy) > GLOW_FLAG
    """
    _check.rgb("img", img)
    _check.points("stars_xy", stars_xy)
    gs = settings or GlowSettings()
    R = int(np.ceil(max(r.r_out for r in gs.rings)))
    yy, xx = np.mgrid[-R : R + 1, -R : R + 1]
    rr = np.hypot(yy, xx)
    sec = ((np.arctan2(yy, xx) + np.pi) / (2 * np.pi) * gs.sectors).astype(int) % gs.sectors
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
            for j in tree.query_ball_point([x, y], R + gs.mask_px):
                ox, oy = others[j][0] - x, others[j][1] - y
                if np.hypot(ox, oy) > gs.self_px:
                    free &= np.hypot(yy - oy, xx - ox) > gs.mask_px
        for ring in gs.rings:
            t = np.full(gs.sectors, np.nan)
            for s in range(gs.sectors):
                m = (rr >= ring.r_in) & (rr < ring.r_out) & (sec == s) & free
                if m.sum() >= gs.min_pixels:
                    v = np.median(q[m], 0)
                    if v[0] > floor and v[2] > floor:
                        t[s] = np.log(v[2] / v[0])
            if np.isfinite(t).sum() > gs.sectors // 2:  # more than half the sectors measured
                out[i] = np.nanmax([out[i], np.nanmax(t) - np.nanmin(t)])
    return out
