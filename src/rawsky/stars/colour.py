# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Star colour measured from the stack: each star's total light per channel, a white point from Sun-like stars,
and the colour painted back onto the star layer.

Why this is needed: a refractor brings blue to a slightly different focus, so a star's blue light is spread into a
wide halo while red and green stay in the core. The colour of the core alone is too red, and the halo is too
blue. The star's true colour is the ratio of its *total* light in each channel, core and halo together. In a
crowded field the halos overlap, so each star's light has to be separated from its neighbours'.

Usage: `colour_stars` runs the whole method and returns everything it measured:

>>> stars = gaia.stars(header, img.shape, g_max=16, epoch=2026.95, cache="gaia.ecsv")
>>> result = colour_stars(img, stars, score_g_max=14, star_layer=starnet_stars)
>>> result.image          # the star layer in the stars' measured colours
>>> result.psf.hfr, result.white, result.t

Method, and the step that does each part (each can be run on its own):

1. `rawsky.stars.gaia.stars`: catalogue positions on the image (Gaia DR3, moved to the date of the image).
2. `rawsky.stars.psf.Psf.measure`: the PSF per channel, measured on isolated stars, varying across the field, with
   the far halo measured on the bright stars.
3. `rawsky.stars.photometry.StarFit`: every catalogue star fitted at once at its known position (so neighbours'
   light is assigned to them), then each star's fitted flux plus its own leftover light inside a small circle (so a
   star whose shape differs a little from the average PSF is still measured correctly).
4. `colour_t`, `sun_white` and `shrink`: colour t = ln(B/R); white is the median colour of isolated Sun-like stars;
   faint, noisy stars are pulled toward white by their own noise. `sun_gains` gives the same white as R, G, B gains,
   for the starless layer.
5. `Painter`: `colour_map` gives each pixel the colour of the star whose light is strongest there (a much brighter
   star paints over the faint stars inside its halo); `apply` writes that colour onto a star layer, luminance
   unchanged.

Gaia is used to place the stars and to choose the Sun-like reference stars. It never sets a star's colour.

Tested against Gaia BP-RP on five fields: stacks of the Hyades (Lumix G80 + Olympus M.Zuiko 75-300mm II at 75 mm),
the Double Cluster and the Pleiades (Lumix G9 + Evolux 62ED refractor, 1.9"/px), and M33 and M31; and on a synthetic
twin of each, the field rebuilt from its Gaia positions and magnitudes with its own measured PSF, colour, noise and
saturation, so that every star's true colour is known. "Wrong side" and "scatter" below are the scores of
`rawsky.stars.checks.report_card`.

Tried on those stacks and their twins, and discarded:

- averaging the colours of close pairs, and repairing the pairs one by one: the joint fit separates pairs instead;
  averaging greyed out real colour differences.
- a white from the 200 brightest stars, then a per-image white shift: replaced by `sun_white`, which needs no
  tuning per image.
- clamping t to a percentile range: it hid measurement errors rather than fixing them.
- the clipped-core wing ring: the fit leaves clipped pixels out and uses the wings directly.
- capping blue at max(R, G) in star halos: it removed real colour. The hottest stars kept
  79 % of their blue, and after re-whitening red stars were shifted +0.07 in t.

Where it fails: catalogue positions off by more than ~1 px (a bad plate solve; `StarFit` warns); stars fully
clipped out to their wings (NaN); very crowded cores (the Double Cluster h core still scatters ~0.07 in t after the
far halo `Psf.measure` measures, against 0.13 without it); close Gaia doubles (0.2-0.7 px apart) and stars inside a
much brighter star's glow, which take that star's colour by design (`PaintSettings.paint_over`).
"""

import dataclasses
from dataclasses import dataclass

import numpy as np
from astropy.stats import mad_std
from astropy.table import Table

from rawsky import _check
from rawsky.stars.gaia import SUN_BP_RP
from rawsky.stars.photometry import FitSettings, Fluxes, StarFit, _disc
from rawsky.stars.psf import Psf, PsfSettings, sky

SUN_RANGE = (round(SUN_BP_RP - 0.10, 2), round(SUN_BP_RP + 0.10, 2))
"""Gaia BP-RP of "Sun-like" for the white point: the Sun's colour (`rawsky.stars.gaia.SUN_BP_RP`) +- 0.10."""
WHITE_ISOLATION_PX = 40.0
"""White-point stars have no comparable neighbour within this many px: a blend's colour is mixed."""
WHITE_MIN_STARS = 20
"""Fewer white-point stars than this raises. The median of 20 stars with the test fields' ~0.03-0.08 per-star scatter
is good to about 0.01-0.02 in t, well inside the 0.12 that the report card calls a colour."""

SHRINK_N_REF = 200
"""Brightest stars that set the natural spread of colours in `shrink`."""


@dataclass(frozen=True)
class WhiteSettings:
    """Which stars set the white (`sun_white`, `sun_gains`); `colour_stars` takes them as `white_settings`."""

    sun_range: tuple = SUN_RANGE
    """Gaia BP-RP counted as Sun-like."""
    isolation_px: float = WHITE_ISOLATION_PX
    """No comparable neighbour within this many px."""
    min_stars: int = WHITE_MIN_STARS
    """Fewer such stars than this raises."""

    def __post_init__(self):
        lo, hi = self.sun_range
        if not (lo < hi and self.isolation_px >= 0 and self.min_stars >= 1):
            raise ValueError(f"need sun_range lo < hi, isolation_px >= 0 and min_stars >= 1, got {self}")


def colour_t(flux: np.ndarray) -> np.ndarray:
    """Star colour t = ln(B/R) from total fluxes (n, 3); 0 is the camera's grey. NaN where B or R is not positive.

    Example
    -------
    >>> t = colour_t(fluxes.flux)
    """
    _check.points("flux", flux, 3)
    flux = np.asarray(flux, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        ok = (flux[:, 0] > 0) & (flux[:, 2] > 0)
        return np.where(ok, np.log(np.where(ok, flux[:, 2], 1.0) / np.where(ok, flux[:, 0], 1.0)), np.nan)


def sun_white(
    t: np.ndarray,
    bp_rp: np.ndarray,
    nn: np.ndarray,
    *,
    sun_range: tuple = SUN_RANGE,
    isolation_px: float = WHITE_ISOLATION_PX,
    min_stars: int = WHITE_MIN_STARS,
) -> float:
    """The t of white: the median colour of isolated stars with the Sun's colour (Gaia BP-RP in `sun_range`).

    Gaia only chooses which stars are Sun-like; their colour comes from the image. One white per image: white is flat
    across the field to 0.007 in t on four of the test fields, 0.028 on the Double Cluster.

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
    >>> white = sun_white(colour_t(fluxes.flux), stars["bp_rp"][fluxes.index], fluxes.nn)
    """
    _check.one_length(t=t, bp_rp=bp_rp, nn=nn)
    t, bp, nn = (np.asarray(a, float) for a in (t, bp_rp, nn))
    k = np.isfinite(t) & (bp >= sun_range[0]) & (bp <= sun_range[1]) & (nn > isolation_px)
    if k.sum() < min_stars:
        raise ValueError(
            f"{k.sum()} isolated Sun-like stars (BP-RP {sun_range[0]}-{sun_range[1]}, no neighbour within {isolation_px} px),"
            f" need {min_stars}: widen sun_range, lower isolation_px or min_stars (`WhiteSettings` in colour_stars),"
            " or set the white yourself"
        )
    return float(np.median(t[k]))


def sun_gains(
    flux: np.ndarray,
    bp_rp: np.ndarray,
    nn: np.ndarray,
    *,
    sun_range: tuple = SUN_RANGE,
    isolation_px: float = WHITE_ISOLATION_PX,
    min_stars: int = WHITE_MIN_STARS,
) -> np.ndarray:
    """White balance for the rest of the image: gains (R, G, B) that make the isolated Sun-like stars' median colour
    R = G = B, scaled so such a pixel keeps its luminance (mean of R, G, B). That is the white `Painter` gives a star of
    t 0, and the luminance it keeps, so a starless layer multiplied by these gains shares its painted stars' white and
    brightness scale.

    The same stars as `sun_white` (same parameters), and the same B/R; the green gain comes from their median
    green index ln(G^2 / (R B)). A star with R or B at or below 0 is left out of both; one with only G at or below
    0 is left out of the green median only, so B/R stays exactly `sun_white`'s (and the green median can raise for
    too few stars where `sun_white` did not).

    Example
    -------
    >>> gains = sun_gains(fluxes.flux, stars["bp_rp"][fluxes.index], fluxes.nn)
    >>> final = starless * gains + painted_stars
    """
    _check.one_length(flux=flux, bp_rp=bp_rp, nn=nn)
    f = np.asarray(flux, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        lr, lg, lb = (np.log(np.where(f[:, c] > 0, f[:, c], np.nan)) for c in range(3))
    kw = {"sun_range": sun_range, "isolation_px": isolation_px, "min_stars": min_stars}
    white = sun_white(lb - lr, bp_rp, nn, **kw)  # median ln(B/R)
    green = sun_white(2 * lg - lr - lb, bp_rp, nn, **kw)  # median ln(G^2 / (R B))
    g = np.exp([(green + white) / 2, 0.0, (green - white) / 2])
    return g * np.mean(1 / g)  # a Sun-like pixel, colour 1 / g, keeps its mean


def shrink(t: np.ndarray, flux: np.ndarray, r: np.ndarray, noise: np.ndarray, *, n_ref: int = SHRINK_N_REF) -> np.ndarray:
    """Pull each star's colour toward white by its own measurement noise: t x tau^2 / (tau^2 + sigma_t^2).

    sigma_t is the star's colour noise from the sky noise in its circle (B and R); tau is the spread of colours of the
    `n_ref` brightest stars (robust). A bright star keeps its colour; a star whose colour is mostly noise goes to
    white instead of to a random tint. Pass t relative to white (``colour_t(...) - white``).

    On the Double Cluster twin, leaving it out raised the wrong-side share from 4.9 to 6.8 %. The noise is taken over
    each star's own circle (`StarFit` circles differ per star).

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
    >>> t = shrink(colour_t(fluxes.flux) - white, fluxes.flux, fluxes.r, fluxes.noise)
    """
    _check.one_length(t=t, flux=flux, r=r)
    t, flux = np.asarray(t, float), np.asarray(flux, float)
    area = np.array([len(_disc(ri)[0]) for ri in np.asarray(r, float)])
    with np.errstate(invalid="ignore", divide="ignore"):
        var_t = area * ((noise[0] / flux[:, 0]) ** 2 + (noise[2] / flux[:, 2]) ** 2)
    ok = np.isfinite(t)
    bright = np.argsort(np.where(ok, np.nansum(flux, 1), -np.inf))[-n_ref:]
    bright = bright[ok[bright]]
    tau2 = mad_std(t[bright]) ** 2
    return t * tau2 / (tau2 + var_t)


@dataclass(frozen=True)
class PaintSettings:
    """Where each star's colour is painted (`Painter`)."""

    paint_over: float = 30.0
    """Flux ratio (3.7 mag) above which a bright star paints over the fainter stars inside its halo; stars closer in
    brightness keep their own colour. The author's call (23 Dec 2026) from sheets at 10/20/30/50/100x of the Double
    Cluster h core, the Trapezium and the Pleiades with the measured halo: 30x keeps faint stars of a visibly
    different colour distinct; 100x shows small stars that belong to a bright star's halo. Gaia agrees (stars freed
    going from 10x, own colour vs the colour they would be painted with): Pleiades own colour closer for 90 % at 30x
    (median error 0.08 vs 0.51 in t), Double Cluster a tie (52-54 % up to 50x, the freed stars there as blue as the
    giants). An earlier pass without the measured halo chose 10x: at 100x and up faint stars inside bright glows
    showed as blue specks, the halo light the PSF model then missed."""
    halo_sigma: float = 1.0
    """A star's light is painted where it is above this many sky sigmas: below the noise the glow is not visible."""

    def __post_init__(self):
        if self.paint_over < 1 or self.halo_sigma <= 0:
            raise ValueError(f"need paint_over >= 1 and halo_sigma > 0 (got {self.paint_over}, {self.halo_sigma})")


class Painter:
    """Paint measured star colours onto an image: which star's colour each pixel takes (`colour_map`), then that
    colour written onto a star layer with its luminance kept (`apply`); `paint` does both.

    Parameters
    ----------
    psf : Psf
        The PSF (green, with its far halo) and the sky noise, which set how far each star's light is visible.
    settings : PaintSettings

    Example
    -------
    >>> painter = Painter(psf)
    >>> coloured = painter.paint(star_layer, xy[fluxes.index], fluxes.flux, t)
    """

    def __init__(self, psf: Psf, settings: PaintSettings = PaintSettings()):
        self.psf = psf
        self.settings = settings

    def colour_map(self, shape: tuple, xy: np.ndarray, flux: np.ndarray, t: np.ndarray) -> np.ndarray:
        """Which colour each pixel gets: a map of t (NaN where no star is visible).

        Each pixel takes the colour of the star whose modelled light there is strongest (green PSF x the star's green
        flux), counted only where that light is above `halo_sigma` x the sky noise: the star's visible extent, set by
        its own flux and the measured PSF. A star at least `paint_over` times fainter than a star whose halo it sits
        in loses its pixels to the bright star, so a bright star's glow is one colour instead of a mottle of its faint
        neighbours' colours; this reaches the PSF radius, beyond which a faint star outshines the far halo and keeps
        its own colour. Stars closer in brightness keep their own colour (the Trapezium stays four stars). Stars
        without a measured colour (NaN t: clipped out to their wings) are painted white.

        Parameters
        ----------
        shape : (H, W, ...)
            Image shape.
        xy : (n, 2) array
            Star positions, px.
        flux : (n, 3) array
            Total fluxes (``Fluxes.flux``); the green flux sets each star's light.
        t : array
            Colour to paint per star, relative to white (after `shrink`).
        """
        psf, s = self.psf, self.settings
        H, W = shape[:2]
        xy = np.asarray(xy, float)
        fg = np.asarray(flux, float)[:, 1]
        t = np.where(np.isfinite(t), np.asarray(t, float), 0.0)
        floor = s.halo_sigma * float(psf.noise[1])
        light_at = psf.light_at(shape)
        best = np.zeros((H, W))  # strongest visible light so far
        owner = np.full((H, W), -1)
        top = np.zeros((H, W))  # flux of the brightest star whose halo covers the pixel
        top_id = np.full((H, W), -1)
        R = psf.reach
        for i in np.argsort(-np.nan_to_num(fg, nan=-1.0)):  # brightest first
            if not fg[i] > 0:
                continue
            x, y = xy[i]
            X, Y = int(np.rint(x)), int(np.rint(y))
            y0, y1, x0, x1 = max(Y - R, 0), min(Y + R + 1, H), max(X - R, 0), min(X + R + 1, W)
            if y0 >= y1 or x0 >= x1:
                continue
            gy, gx = np.mgrid[y0:y1, x0:x1].astype(float)
            d = np.hypot(gx - x, gy - y)
            light = fg[i] * light_at(d)
            seen = light > floor
            b, o = best[y0:y1, x0:x1], owner[y0:y1, x0:x1]
            win = seen & (light > b)
            b[win], o[win] = light[win], i
            tp, ti = top[y0:y1, x0:x1], top_id[y0:y1, x0:x1]
            # brightest first: the first halo to reach a pixel is its brightest. Painting over only within the PSF
            # radius, where paint_over was chosen: further out a much fainter star still outshines the thin far halo
            # (seen on M33)
            first = seen & (ti < 0) & (d <= psf.radius)
            tp[first], ti[first] = fg[i], i
        over = (owner >= 0) & (top_id >= 0) & (fg[np.maximum(owner, 0)] * s.paint_over <= top)
        owner = np.where(over, top_id, owner)
        return np.where(owner >= 0, t[np.maximum(owner, 0)], np.nan)

    @staticmethod
    def apply(star_layer: np.ndarray, t_map: np.ndarray, *, sky=0.0) -> np.ndarray:
        """Colour a star layer: in each painted pixel the light above `sky` keeps its luminance (mean of R, G, B) and
        takes the colour t of its star on the orange-white-blue line (B/R = e^t, G the geometric mean); the sky under
        it keeps its own colour. Pixels with NaN t are left as they are.

        `sky`: what is not starlight, per channel (a scalar, (3,) or an (H, W, 3) background map). 0 for a StarNet
        star layer; for a whole stack, its background (e.g. ``rawsky.stars.psf.sky(img, xy)[0]``). Without it a
        pedestal or sky glow under a star's faint halo turns the star's colour (on the Double Cluster: a blue haze
        between the core's blue stars).
        """
        _check.rgb("star_layer", star_layer)
        _check.one_shape(star_layer=star_layer, t_map=t_map)
        rgb = np.asarray(star_layer, np.float32)
        bg = np.broadcast_to(np.asarray(sky, np.float32), rgb.shape)
        L = np.clip(rgb - bg, 0, None).mean(2)
        tm = np.nan_to_num(t_map, nan=0.0)
        col = np.stack([np.exp(-tm / 2), np.ones_like(tm), np.exp(tm / 2)], -1)
        col = col / col.mean(-1, keepdims=True)
        return np.where(np.isfinite(t_map)[..., None], bg + L[..., None] * col, rgb).astype(np.float32)

    def paint(self, star_layer: np.ndarray, xy: np.ndarray, flux: np.ndarray, t: np.ndarray, *, sky=0.0) -> np.ndarray:
        """`colour_map` and `apply` in one: the star layer in the stars' colours."""
        return self.apply(star_layer, self.colour_map(np.shape(star_layer), xy, flux, t), sky=sky)


@dataclass(frozen=True, eq=False)  # == is identity: the dataclass default raises on array fields
class StarColour:
    """What `colour_stars` measured, step by step."""

    psf: Psf
    fluxes: Fluxes
    """Per scored star; ``fluxes.index`` gives its row in the stars passed in."""
    white: float
    """The t of white in this image (`sun_white`)."""
    t: np.ndarray
    """Colour per scored star, relative to white, after `shrink`."""
    t_map: np.ndarray
    """(H, W) colour per pixel (`Painter.colour_map`)."""
    image: np.ndarray
    """The star layer (or the stack) in the stars' measured colours."""
    gains: np.ndarray
    """(R, G, B) white balance with the same white (`sun_gains`): multiply the starless layer by it."""


def colour_stars(
    img: np.ndarray,
    stars: Table,
    *,
    score_g_max: float,
    star_layer: np.ndarray | None = None,
    psf_settings: PsfSettings | None = None,
    fit_settings: FitSettings | None = None,
    paint_settings: PaintSettings | None = None,
    white_settings: WhiteSettings | None = None,
    sat=None,
    mask_zeros=True,
) -> StarColour:
    """Measure every star's colour on the linear stack and paint it back: the whole method in one call.

    The PSF is measured on the stars down to `score_g_max`; all of `stars` (fetched to ``score_g_max +
    fit_settings.fit_depth``) enter the fit; white is the median of the isolated Sun-like stars (needs a ``bp_rp``
    column).

    Parameters
    ----------
    img : (H, W, 3) array
        Linear stack, before star removal.
    stars : table
        ``x``, ``y``, ``g``, ``bp_rp``, as `rawsky.stars.gaia.stars` returns them.
    score_g_max : float
        Faintest G magnitude whose colour is measured and painted.
    star_layer : (H, W, 3) array, optional
        The layer to colour (a StarNet star layer: no sky). Default: the stack itself, its sky kept.
    psf_settings, fit_settings, paint_settings, white_settings
        Each step's settings (`rawsky.stars.psf.PsfSettings`, `rawsky.stars.photometry.FitSettings`, `PaintSettings`,
        `WhiteSettings`); None: that step's defaults.
    sat : 3 floats, optional
        Saturation level per channel (see `rawsky.stars.psf.Psf.measure`).
    mask_zeros : bool, default True
        Pixels exactly 0 in every channel are Siril's no data, left out of every step's sky and of the fit. False for
        a frame clipped at 0, where a dark sky has real zeros (see `rawsky.stars.photometry.StarFit.measure`).

    Raises ValueError (from `sun_white` or `sun_gains`) when too few isolated Sun-like stars give a white.

    Example
    -------
    >>> result = colour_stars(img, stars, score_g_max=14, star_layer=starnet_stars)
    >>> final = starnet_starless * result.gains + result.image  # one white for both layers
    """
    _check.rgb("img", img)
    _check.columns(stars, ["x", "y", "g", "bp_rp"])
    g = np.asarray(stars["g"], float)
    psf = Psf.measure(img, stars[g <= score_g_max], psf_settings or PsfSettings(), sat=sat, mask_zeros=mask_zeros)
    fluxes = StarFit(psf, fit_settings or FitSettings()).measure(img, stars, score_g_max=score_g_max, mask_zeros=mask_zeros)
    t0 = colour_t(fluxes.flux)
    bp = np.asarray(stars["bp_rp"], float)[fluxes.index]
    ws = dataclasses.asdict(white_settings or WhiteSettings())
    white = sun_white(t0, bp, fluxes.nn, **ws)
    gains = sun_gains(fluxes.flux, bp, fluxes.nn, **ws)
    t = shrink(t0 - white, fluxes.flux, fluxes.r, fluxes.noise)
    xy_all = np.c_[np.asarray(stars["x"], float), np.asarray(stars["y"], float)]
    painter = Painter(psf, paint_settings or PaintSettings())
    t_map = painter.colour_map(np.shape(img), xy_all[fluxes.index], fluxes.flux, t)
    if star_layer is None:
        image = painter.apply(img, t_map, sky=sky(img, xy_all, missing=None if mask_zeros else np.zeros(np.shape(img)[:2], bool))[0])
    else:
        image = painter.apply(star_layer, t_map)
    return StarColour(psf, fluxes, white, t, t_map, image, gains)
