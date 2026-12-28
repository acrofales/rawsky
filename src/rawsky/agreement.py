# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Which colour in a stack is real? Measure it from two independent stacks, and keep only that much.

Colour noise and real colour look alike in one stack. Two stacks of the same target with independent noise tell
them apart: real colour structure is in both, noise is not. The stacks can be two nights, or the odd and even subs of
one night. Two nights test more, because they also differ in sky, flats and colour balance; odd/even halves share
those, so they only separate real colour from random noise.

Method (first done by hand on M31, two and three nights, Lumix G9 + Evolux 62ED):

1. Both stacks are averaged in `bin` x `bin` blocks, their sky level is taken off per channel, and each channel is
   blurred at the scales `scales_px` (Gaussian sigmas; masked pixels count as missing, not as zeros).
2. At each scale, two colour indices: t = ln(B/R), warm to blue, and e = 2 ln G - ln(RB), pink to green. A band is
   the colour that changes between two neighbouring scales: index(scale_i) - index(scale_i+1).
3. Pixels are grouped by brightness (by default 2x-wide bins from 4 sky-noise sigmas up to the target's brightest
   pixel): faint parts are noisier, so the same band can be real in a core and noise in the outskirts. For each index, level and band, the correlation r between the
   two stacks is the share of the band's variance that both share. In their average, the real share is
   2r / (1 + r) (Spearman-Brown).
4. `weighted_colour` rebuilds an image's colour from the base scale plus each band times its real share at that
   pixel's brightness. Brightness is kept, and colour is only ever removed, never added.

Small features (H II regions, knots, clusters) hold too few patches for a cell of their own. `at_positions` tests
them where a catalogue says they are: each feature's colour against the ring around it, in both stacks, pooled over
the features, with random positions as the null. The catalogue gives positions only, never colour. On M33 (Relano
et al. 2013, 64 of 119 bright H II regions measurable, two whole-night groups of 202 and 169 x 30 s): pinker than the disk by
e -0.016 +- 0.009 and -0.023 +- 0.008, random positions +0.022 +- 0.013 and +0.008 +- 0.011 (the regions stand
2.4 and 2.3 sigma from the null, but the first null is itself 1.7 sigma from 0, so the errors are probably too small:
a hint, not a detection); region by region the 35 uncrowded regions' e
excess repeats only weakly (r 0.32, scatter 0.18). On M31 (Azimlu et al. 2011, its brightest 10 %: 378 regions,
nights of 10 and 12 Dec): pinker than the disk by e -0.029 +- 0.007 and -0.042 +- 0.005 and bluer by t +0.042 and
+0.037, the 103 uncrowded regions' colour repeating (r 0.62 in t, 0.31 in e, scatter 0.10); null e within 2.0
sigma.

The blurs are OpenCV's: astropy's ``convolve_fft`` with the same missing-pixel rule gives the same result (median
relative difference 2.5e-7 on an M31 stack) at 13x the time for the largest scale (checked 23 Dec 2026).

Checked against the hand-made M31 measurement (10 vs 12 Dec): every one of its 20 region and scale cells agrees
within 0.022, and the default bands reproduce the weights its final image was made with within 0.03.

What it assumes: the two stacks are registered on one grid, independent (no shared subs), and colour-balanced the
same way; a sky plane per channel is taken off, but a curved gradient must go first. The faintest `sky_quantile`
of the frame must be empty sky: a crop inside the target has none. `weighted_colour` wants
a starless image: stars' colour was never measured (mask them in `measure`).

Where it fails:

- Anything both stacks share counts as real: a flat-field error, a gradient left in both, or a satellite trail
  present in both. Two nights catch more of this than odd/even halves, which also share the noise of their
  calibration masters (on M31 odd/even halves, faint sky pixels still correlated by r ~ 0.1).
- Star halos outside the star mask are the same in both stacks, so their colour counts as real: mask stars
  generously (on M31, a 7 px mask left r 0.28 in the faint sky; 20 px more cut it to 0.11).
- Pearson's r weights pixels by their scatter: in a wide level bin, a few very faint pixels (a sky edge, a masked
  border) can outweigh the rest and leave r uncertain. The default bins are 2-2.5x wide for that reason.
- The colour at the largest scale (the base) is kept in full and never tested: an overall tint from the colour
  balance passes through untouched. On M31 the two nights' green zero points differed by about 0.02 in e.
- Colour finer than the smallest scale is never measured; `fine_share` decides how much of it to keep (none by
  default).
- A cell with fewer than `min_patches` independent patches at its band's scale has no correlation (NaN): a few
  patches give a meaningless r (on M31's core, -0.79 next to 0.99). `weighted_colour` gives such brightnesses the
  share of the nearest measured level, which is a guess, not a measurement; `Agreement.patches` shows where.
- Brightness below the faintest bin (4 sigma) also takes the faintest measured share.
- Clipped (saturated) pixels have no colour to measure and correlate at random: give `saturation`. M42's clipped
  core (12-bit raws at the white level) left out, no cell read r below -0.2.
- A stack clipped at black (its sky piled up at one value) is refused: the sky noise, the unit of every level,
  would be wrong. Subs clipped at black one by one and then stacked cannot be seen in the stack: faint parts
  come out brighter and their colour pulled, the same way in both stacks, so it counts as real. Signs: sky noise
  lower than the depth suggests, faint colour too smooth. The cure is in the stacking (keep negative values).
- Where a channel sits at the log floor (`floor_sigma`) at any scale, or the pixel's blurred brightness does
  (empty sky), `weighted_colour` leaves the pixel as it is: its colour was not measurable. A pixel that is faint
  only by its own noise (common at full resolution below ~4 sigma) is rebuilt like the rest, its colour scaled to
  its own brightness, and grey where that is at or below zero; judged pixel by pixel instead, half the pixels at
  1-4 sigma were left with their input colour, a patchwork next to the rebuilt ones.
- `weighted_colour` looks up each pixel's level from its own image's luminance blurred at `reference_px`, not from
  a `reference` given to `measure`. With a reference much smoother or sharper than that blur, shares near steep
  brightness gradients (a galaxy core) are applied at somewhat shifted levels.
- `at_positions` is only as good as the positions: a catalogue of faint, few-pixel regions (M33, Hodge et al. 1999:
  aperture 4 px, 2 % above the disk) measures continuum and noise, not the regions. Choose catalogues of features
  that show in broadband. It reports, it does not recolour: there is no weighting from it.
- Catalogued features close together are measured against each other's light, not the disk (`crowded`); a fully
  crowded catalogue gets no null. On M33, 29 of the 64 bright regions and 527 of the 679 faint ones are crowded.
- At apertures of a few px the null leans green: faint stars the mask misses skew a small aperture's median more
  than its ring's. On M31 (Azimlu et al. 2011, nearly all apertures 4 px) random positions read e +0.005 to +0.014
  in every run, 2.0-2.4 sigma off zero over 2009 null positions of 3012 regions. It leans away from pink, so it
  hides pink rather than inventing it; but with thousands of regions the errors shrink below it, so read `excess`
  against `null_excess`, not against zero, and mask faint stars deeper where apertures are small.
- Positions need the stacks' own plate solution; a catalogue shifted by a few px reads less contrast (M33: down to
  half at 3 px, gone at 6 px). Check the solution on Gaia stars first.

Usage
-----
>>> from rawsky import agreement, pattern
>>> stars_on = pattern.bad_mask(night1[..., 1], lev=np.inf, star_band_px=(1.5, 8.0), star_sigma=5, grow_px=55)
>>> mask = (stars_on == 0) & (night1 != 0).all(2) & (night2 != 0).all(2)  # stars off (grown 27 px), both covered
>>> ag = agreement.measure(night1, night2, mask)  # (H, W, 3) each, registered
>>> for row in ag.table():
...     print(f"{row.index} {row.level_lo:g}-{row.level_hi:g} sigma, {row.scale_lo:g}-{row.scale_hi:g} px: "
...           f"real {row.share:.2f}")
>>> clean = agreement.weighted_colour(starless, ag)  # starless: on the nights' flux scale, e.g. their average
>>> p = agreement.at_positions(night1, night2, x, y, radius_px, mask)  # x, y: catalogue features, pixels
>>> p.excess[:, 1], p.sigma[:, 1], p.null_excess[:, 1]  # pink-green excess per stack, its error, the null
>>> p.correlate(~p.crowded[p.used])  # do isolated features' own colours repeat between the stacks?

Odd and even halves of one night (e.g. two Siril stacks of the odd and even subs) are used the same way.
"""

import itertools
from dataclasses import dataclass, field

import cv2
import numpy as np
from astropy.modeling import fitting, models
from astropy.nddata import block_reduce
from astropy.stats import mad_std, sigma_clip

INDICES = ("t", "e")
"""The two colour indices: t = ln(B/R), warm (negative) to blue (positive); e = 2 ln G - ln(RB), pink (negative)
to green (positive). Together with brightness they fix the colour; neither depends on the image's flux scale."""
_ROUNDING = 1024 * float(np.finfo(np.float32).eps)
"""Sky noise below this share of the sky level is float32 rounding in the blurs, not noise: a noise-free flat sky
measured ~66 eps of its level. Real sky noise is percent of the sky level, far above."""

LEVEL_FLOOR_SIGMA = 4.0
"""Faintest default level edge, sky-noise sigmas above the sky. On M33 (two nights, Lumix G9 + Evolux 62ED) colour
started to repeat between nights from ~8 sigma; the 4-8 sigma bin measures the faint disc, where it mostly does not."""

LEVEL_STEP = 2.0
"""Width of each default level bin (upper edge / lower edge). The M31 measurement's hand-made bins were 2-2.5x wide
(narrow enough that a cell's pixels have similar noise); 2x bins from 4 sigma reproduce its shares within 0.04 and
fill on M33, whose light ends at ~45 sigma where M31's reaches ~700."""

MAX_R_SCATTER = 0.2
"""Largest scatter allowed in a measured correlation: a convention, not a perceptual limit (like 3 sigma). A true r
of 0.33 (share 0.5) then reads 0.13-0.53 (share 0.24-0.69). Patches needed go as 1 / scatter^2: 0.05 needs 403, 0.1
needs 103, 0.2 needs 28, 0.29 needs 15. What it does to the picture is the share's error x the band's `amplitude` x
the stretch applied later, so it matters only where colour is strong and patches few. On M31 (10 vs 12 Dec, t
stretched 1.75x) each cell's own scatter moves the colour by at most 0.004 in t (0.061 if every cell sat at 0.2),
against an arm-bulge difference of 0.15; on M33 the arms at 64-160 px (15 patches) are left out at 28."""

MIN_PATCHES = 3 + 1 / MAX_R_SCATTER**2
"""A cell needs this many independent patches (its area over pi x the band's finer scale squared) for a correlation:
r over n independent samples scatters by about 1 / sqrt(n - 3) (Fisher), and on two stacks sharing nothing the
scatter is 0.6-1.3x that with patches taken as n. With 10 patches (scatter 0.38), M31 (10 vs 12 Dec, nucleus not
saturated) read r -0.22 to -0.47 in four cells of 12-19 patches next to cells of 0.8-0.99; with 28, none."""

BLACK_PILEUP = 0.001
"""A stack with this share of its valid pixels at one channel's minimum value was clipped at black: float stacks have
essentially no repeated values, and unclipped noise puts only its far tail at the minimum."""

NOISE_RATIO_RANGE = (0.1, 10.0)
"""Accepted sky noise of `weighted_colour`'s image over the stacks' sky noise. Images of one target on one flux scale
differ by depth: the average of the two stacks is 1/sqrt(2), a stack 100x deeper 0.1. A flux-scale mistake is orders
of magnitude off (16-bit ADU vs 0-1: 65535x; 8-bit: 256x), and would otherwise put every pixel in the wrong level."""


@dataclass(frozen=True)
class AgreementSettings:
    """How `measure` splits colour into scale bands and brightness levels, and how `weighted_colour` rebuilds it."""

    scales_px: tuple[float, ...] = (8.0, 16.0, 32.0, 64.0, 160.0)
    """Gaussian sigmas, px of the full image. Each consecutive pair is one band (colour that changes between those
    scales); the last scale is the base, kept whole by `weighted_colour`. The M31 three-night final used these."""
    bin: int = 4
    """Pixels are averaged in `bin` x `bin` blocks before blurring: faster, and fine for scales of 8 px and more."""
    level_edges: tuple[float, ...] | None = None
    """Brightness level edges, in sky-noise sigmas above the sky. Agreement is measured per level because faint
    parts are noisier: the same band can be real in a galaxy core and noise in its outskirts. None (default): bins
    `LEVEL_STEP` x wide from `LEVEL_FLOOR_SIGMA` up to the brightest pixel of the target; how bright a target gets
    in sky sigmas depends on the target and on the stack's depth, so no fixed set fits all."""
    floor_sigma: float = 0.3
    """Channels are floored at this many sky-noise sigmas before taking logs (the M31 measurement's floor)."""
    stride: int = 3
    """Every `stride`-th selected pixel goes into a correlation: blurred neighbours are not independent anyway."""
    min_patches: float = MIN_PATCHES
    """Cells with fewer independent patches at the band's finer scale get no correlation (NaN). `weighted_colour`
    gives them the share of the nearest measured level; a band measured at no level gets share 0 (its colour counts
    as not shown to be real). The default keeps every measured r within ~0.2 (`MAX_R_SCATTER`). Patches count the
    target's area at each level, so small or faint targets have few: two nights of M33 (~75 x 30 s each, 0.6 degree
    galaxy, 1.9"/px) hold 15-23 at 64-160 px, M31 and M42 well over 28. Lower it for such a target and read
    `Agreement.scatter` for what each cell then carries (19 patches: ~0.25; 10: ~0.38). Below ~10 a single cell can
    read anything (M31: 5 and 8 patches read -0.79 and +0.29 next to 0.96-0.99)."""
    min_weight: float = 0.4
    """A pixel is used where the blurred mask (at the smallest scale) is above this: enough valid neighbours."""
    sky_quantile: float = 0.25
    """The sky is measured on the faintest `sky_quantile` of the valid pixels."""
    reference_px: float = 32.0
    """Without a `reference` map, a pixel's level is set by the mean luminance of the two stacks blurred at this
    sigma, px."""
    fine_share: float = 0.0
    """`weighted_colour`: how much colour finer than the smallest scale to keep. 0 (default) replaces it with the
    colour at the smallest scale; 1 keeps it untouched. Nothing measures it, so the default leaves it out."""

    def __post_init__(self):
        s = self.scales_px
        if len(s) < 2 or min(s) <= 0 or any(b <= a for a, b in itertools.pairwise(s)):
            raise ValueError(f"scales_px must be at least two increasing positive sigmas, got {s}")
        if not isinstance(self.bin, (int, np.integer)) or self.bin < 1:
            raise ValueError(f"bin must be a positive integer, got {self.bin!r}")
        e = (1.0, 2.0) if self.level_edges is None else self.level_edges
        if len(e) < 2 or e[0] <= 0 or any(b <= a for a, b in itertools.pairwise(e)):
            raise ValueError(f"level_edges must be at least two increasing values above 0, got {e}")
        if self.floor_sigma < 0 or self.reference_px <= 0:
            raise ValueError("reference_px must be > 0, floor_sigma >= 0")
        if not isinstance(self.stride, (int, np.integer)) or self.stride < 1 or not self.min_patches > 0:
            raise ValueError(f"stride must be an integer >= 1, min_patches > 0, got {self.stride!r}, {self.min_patches}")
        if not 0 <= self.min_weight < 1 or not 0 < self.sky_quantile < 1 or not 0 <= self.fine_share <= 1:
            raise ValueError("min_weight must be in [0, 1), sky_quantile in (0, 1), fine_share in [0, 1]")


@dataclass(frozen=True)
class AgreementRow:
    """One cell of `Agreement.table`."""

    index: str
    """"t" (warm-blue) or "e" (green-pink)."""
    level_lo: float
    """Lower brightness edge, sky sigmas."""
    level_hi: float
    """Upper brightness edge, sky sigmas."""
    scale_lo: float
    """Finer scale of the band, px."""
    scale_hi: float
    """Coarser scale of the band, px."""
    r: float
    """Correlation of the band between the two stacks (NaN: fewer than `min_patches` independent patches, however
    many pixels `n`)."""
    share: float
    """Share of the band that is real in the average of the two stacks."""
    amplitude: float
    """Standard deviation of the band in the first stack (index units)."""
    n: int
    """Pixels in the correlation."""


@dataclass(frozen=True, eq=False)  # == is identity: the dataclass default raises on array fields
class Agreement:
    """What `measure` found: per colour index, brightness level and band. Arrays are (index, level, band)."""

    r: np.ndarray
    """Correlation between the two stacks; NaN where a cell has fewer than `settings.min_patches` patches."""
    amplitude: np.ndarray
    """Standard deviation of the band in the first stack; NaN where `r` is NaN (the cell was not measured)."""
    n: np.ndarray
    """Pixels used per cell (every `stride`-th)."""
    patches: np.ndarray
    """Independent patches per (level, band): the level's area in full-image pixels over pi x the band's finer
    scale squared."""
    level_edges_flux: np.ndarray
    """The level edges used, in the stacks' own flux units above the sky (sky sigmas x `sky_noise`)."""
    sky: np.ndarray
    """Sky level per channel: the mean of each stack's sky plane, averaged over the two stacks, flux units."""
    sky_noise: float
    """Noise of the binned luminance in the sky, mean of the two stacks, flux units: the unit of the level edges."""
    settings: AgreementSettings = field(default_factory=AgreementSettings)
    """The settings it was measured with."""
    saturated: float = 0.0
    """Share of the frame left out as saturated."""

    def real_share(self) -> np.ndarray:
        """Share of each band that is real in the average of the two stacks: 2r / (1 + r) (Spearman-Brown for two
        halves), clipped to 0..1; 0 where r is NaN."""
        r = np.nan_to_num(self.r, nan=0.0)
        return np.clip(2 * r / (1 + np.maximum(r, 0)), 0, 1)

    @property
    def scatter(self) -> np.ndarray:
        """Expected scatter of each (level, band) cell's r, 1 / sqrt(patches - 3) (Fisher; on two stacks sharing
        nothing, 0.6-1.3x the measured scatter); inf at 3 patches or fewer.

        >>> ag.scatter[ag.patches < ag.settings.min_patches]  # what a lower min_patches would let in
        """
        with np.errstate(divide="ignore"):
            return np.where(self.patches > 3, 1 / np.sqrt(np.maximum(self.patches - 3, 0)), np.inf)

    def table(self) -> list[AgreementRow]:
        """One row per index, level and band."""
        share, e, sc = self.real_share(), self.level_edges_flux / self.sky_noise, self.settings.scales_px
        return [
            AgreementRow(INDICES[i], float(e[j]), float(e[j + 1]), sc[k], sc[k + 1], float(self.r[i, j, k]), float(share[i, j, k]),
                         float(self.amplitude[i, j, k]), int(self.n[i, j, k]))
            for i in range(len(INDICES)) for j in range(len(e) - 1) for k in range(len(sc) - 1)
        ]


def _valid(img, mask):
    ok = np.isfinite(img).all(2) & (img != 0).any(2)  # (0, 0, 0): no data (Siril's convention, uncovered canvas)
    if mask is None:
        return ok
    mask = np.asarray(mask, bool)
    if mask.shape != ok.shape:
        raise ValueError(f"mask must be (H, W) = {ok.shape}, got {mask.shape}")
    return ok & mask


def _saturated(img, ok, level, grow_px):
    """Saturated pixels: any channel at or above `level`, grown by `grow_px` (the edge of a clipped area is clipped
    in some subs). None: none."""
    if level is None:
        return np.zeros(ok.shape, bool)
    hit = (np.where(ok[..., None], img, -np.inf) >= np.asarray(level, np.float32)).any(2)
    r = int(np.ceil(grow_px))
    return cv2.dilate(hit.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)) > 0


def _refuse_black_clipping(img, ok, name, why="its sky noise, the unit of the levels, cannot be measured"):
    v = img[ok]
    share = (v == v.min(0)).mean(0).max() if v.size else 0.0
    if share >= BLACK_PILEUP:
        raise ValueError(f"{name} looks clipped at black ({share:.1%} of its pixels at one channel's minimum): {why}")


def _binned(img, ok, b):
    """Mask-weighted `b` x `b` block means (trailing rows and columns dropped), and the share of valid pixels."""
    mb = block_reduce(ok.astype(np.float32), b, np.mean)  # astropy trims the trailing rows and columns
    xb = block_reduce(np.where(ok[..., None], img, 0).astype(np.float32), (b, b, 1), np.mean)
    return xb / np.maximum(mb, 1e-6)[..., None], mb


def _blur(x, m, sigma):
    """Mask-normalised Gaussian blur: off-frame and masked pixels count as missing, not as zeros."""
    g = lambda v: cv2.GaussianBlur(v, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)
    wm = g(m)
    if x.ndim == 3:
        return np.dstack([g(x[..., c] * m) for c in range(x.shape[2])]) / np.maximum(wm, 1e-6)[..., None], wm
    return g(x * m) / np.maximum(wm, 1e-6), wm


def _indices(c, floor):
    lc = np.log(np.maximum(c, floor))
    return np.stack([lc[..., 2] - lc[..., 0], 2 * lc[..., 1] - lc[..., 0] - lc[..., 2]])


def _sky(xb, mb, s):
    """Per-channel sky plane and the sky noise of the luminance, from the faintest valid binned pixels.

    A plane, not a constant: a colour gradient left in both stacks would otherwise correlate between them and read
    as real colour (a 5 ADU red-to-blue ramp under noise of 1 made pure noise 96-100 % "real"). The slope is a
    least-squares fit with 3-sigma outliers clipped (faint stars); the level is the median of what is left, so the
    faint end of the target and recoloured noise move it less than they move a mean."""
    lum = xb.mean(2)
    use = mb > 0.5
    ref, _ = _blur(lum, use.astype(np.float32), s.reference_px / s.bin)
    faint = use & (ref <= np.quantile(ref[use], s.sky_quantile))
    yy, xx = np.nonzero(faint)
    fit = fitting.FittingWithOutlierRemoval(fitting.LinearLSQFitter(), sigma_clip, niter=3, sigma=3.0)
    planes = []
    for c in range(xb.shape[2]):
        v = xb[..., c][faint]
        p = fit(models.Polynomial2D(1), xx, yy, v)[0]
        p.c0_0 = p.c0_0.value + float(np.median(v - p(xx, yy)))
        planes.append(p)
    flat, _ = _blur(lum, use.astype(np.float32), s.scales_px[-1] / s.bin)
    return planes, float(mad_std((lum - flat)[faint]))


def _plane(planes, h, w, b=1):
    """The sky planes on an (h, w) grid whose pixels are 1/`b` of the binned grid they were fitted on."""
    y = ((np.arange(h, dtype=np.float32) - (b - 1) / 2) / b)[:, None]
    x = ((np.arange(w, dtype=np.float32) - (b - 1) / 2) / b)[None, :]
    return np.dstack([np.float32(p.c0_0.value) + np.float32(p.c1_0.value) * x + np.float32(p.c0_1.value) * y
                      for p in planes])


def _auto_edges(levels, s):
    """Level edges `LEVEL_STEP` x apart from `LEVEL_FLOOR_SIGMA` up to the brightest of `levels` (sky sigmas, one
    per binned pixel). Bins at the bright end are merged until the top one has `s.min_patches` at the finest band:
    a few pixels far brighter than the rest would otherwise get bins nothing can measure."""
    top = float(np.max(levels, initial=LEVEL_FLOOR_SIGMA))
    bins = int(np.floor(np.log(top / LEVEL_FLOOR_SIGMA) / np.log(LEVEL_STEP))) + 1  # the last bin holds `top`
    edges = LEVEL_FLOOR_SIGMA * LEVEL_STEP ** np.arange(max(bins, 1) + 1)
    area = np.histogram(levels, edges)[0].astype(float) * s.bin**2
    need = s.min_patches * np.pi * s.scales_px[0] ** 2
    while len(area) > 1 and area[-1] < need:
        area[-2] += area[-1]
        area, edges = area[:-1], np.delete(edges, -2)
    return edges


def measure(a, b, mask=None, *, reference=None, saturation=None,
            settings: AgreementSettings = AgreementSettings()) -> Agreement:
    """Agreement of two independent stacks of one target, per colour index, brightness level and scale band.

    a, b: (H, W, 3) linear RGB on the same grid (registered), colour-balanced the same way. Each stack's sky (a
    plane per channel, from its faintest pixels) is measured and taken off; NaN pixels are treated as masked.
    mask: (H, W) bool, True = use (stars off, both stacks covered). None: every finite pixel.
    reference: (H, W) brightness above the sky, in the stacks' flux units, that sets each pixel's level, used as
    given (binned to the measuring grid). A starless stack, smoothed, is the best choice: no star holes, less
    noise. None: the two stacks' mean luminance blurred at `settings.reference_px`.
    saturation: the clip level in the stacks' units (one value or one per channel); pixels with a channel at or above
    it in either stack are left out, grown by the smallest scale. Clipped colour is flat and correlates at random.
    Take about 90 % of the sensor's white level in the stacks' units: flat-field division spreads a clipped area
    over several percent below it (M42, 12-bit Lumix G9: the clipped core spans 90-100 % of the maximum, and no
    two pixels share the maximum, so a stack alone does not show where it clipped). None: nothing is left out.
    Pixels that are (0, 0, 0) count as missing. Raises ValueError if a stack looks clipped at black.

    Every pixel counts, however strongly coloured: rare strong colour (star clouds, a dust lane) is signal, and a
    robust cut on the colour itself would throw it away (measured on M31: the bulge's 24 px band fell from 0.93 to
    0.80). Mask stars and bad pixels instead.

    >>> ag = measure(night1, night2, mask)
    >>> ag.real_share()[0]  # warm-blue: (level, band) shares
    """
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    if a.shape != b.shape or a.ndim != 3 or a.shape[2] != 3:
        raise ValueError(f"a and b must both be (H, W, 3) on one grid, got {a.shape} and {b.shape}")
    s = settings
    ok = _valid(a, mask) & _valid(b, None)
    _refuse_black_clipping(a, ok, "a")
    _refuse_black_clipping(b, ok, "b")
    allv = _valid(a, None) & _valid(b, None)  # a clipped core under the mask still grows into what is kept
    sat = _saturated(a, allv, saturation, s.scales_px[0]) | _saturated(b, allv, saturation, s.scales_px[0])
    saturated = float((sat & ok).mean())
    ok &= ~sat
    ab, mb = _binned(a, ok, s.bin)
    bb, _ = _binned(b, ok, s.bin)
    planes_a, noise = _sky(ab, mb, s)
    planes_b, noise_b = _sky(bb, mb, s)
    sky_a, sky_b = _plane(planes_a, *mb.shape), _plane(planes_b, *mb.shape)
    noise, sky = (noise + noise_b) / 2, (sky_a.mean((0, 1)) + sky_b.mean((0, 1))) / 2
    if not noise > _ROUNDING * max(float(np.abs(sky).max()), 1e-30):
        raise ValueError("no sky noise in the faintest pixels: levels are in sky-noise units, so the stacks need sky")
    ab, bb = ab - sky_a, bb - sky_b
    m = (mb > 0.5).astype(np.float32)
    if reference is None:
        ref, _ = _blur((ab + bb).mean(2) / 2, m, s.reference_px / s.bin)
    else:
        reference = np.asarray(reference, np.float32)
        if reference.shape != a.shape[:2]:
            raise ValueError(f"reference must be {a.shape[:2]}, got {reference.shape}")
        ref = _binned(reference[..., None], np.isfinite(reference), s.bin)[0][..., 0]
    floor = s.floor_sigma * noise
    idx = []
    for x in (ab, bb):
        per_scale = [_indices(_blur(x, m, q / s.bin)[0], floor) for q in s.scales_px]
        idx.append(np.stack([per_scale[k] - per_scale[k + 1] for k in range(len(per_scale) - 1)], 1))
    use = (m > 0) & (_blur(m, m, s.scales_px[0] / s.bin)[1] > s.min_weight)
    edges = np.asarray(s.level_edges if s.level_edges is not None else _auto_edges(ref[use] / noise, s), float) * noise
    shape = (len(INDICES), len(edges) - 1, len(s.scales_px) - 1)
    r, amp, n = np.full(shape, np.nan), np.full(shape, np.nan), np.zeros(shape, int)
    patches = np.zeros(shape[1:])
    for j in range(len(edges) - 1):
        cell = use & (ref >= edges[j]) & (ref < edges[j + 1])
        patches[j] = cell.sum() * s.bin**2 / (np.pi * np.asarray(s.scales_px[:-1]) ** 2)
        for i in range(len(INDICES)):
            for k in range(shape[2]):
                u, v = idx[0][i, k][cell][:: s.stride], idx[1][i, k][cell][:: s.stride]
                n[i, j, k] = u.size
                if patches[j, k] >= s.min_patches and u.size > 2 and u.std() > 0 and v.std() > 0:
                    r[i, j, k] = np.corrcoef(u, v)[0, 1]
                    amp[i, j, k] = u.std()
    return Agreement(r, amp, n, patches, edges, sky, noise, s, saturated)


def _rgb_from(lum, t, e):
    """Channels with mean `lum` and colour indices t, e (ln R = -t/2 - e/6, ln G = e/3, ln B = t/2 - e/6)."""
    c = np.stack([np.exp(-t / 2 - e / 6), np.exp(e / 3), np.exp(t / 2 - e / 6)], -1)
    return lum[..., None] * c / c.mean(-1, keepdims=True)


def weighted_colour(image, agreement: Agreement, mask=None) -> np.ndarray:
    """`image` with its colour rebuilt from the share of each band that `agreement` found real.

    For each index (t and e) the colour at the base scale is kept whole; each band is added back times its real
    share at that pixel's brightness (interpolated in log brightness between the level bins' centres); colour finer
    than the smallest scale is added times `settings.fine_share`. Brightness (the channel mean) is unchanged.

    image: (H, W, 3) linear, starless (stars' colour was never measured), on the same flux scale as the two stacks
    `agreement` was measured on, e.g. their average or a deeper stack put in the same units, and at the same pixel
    scale. Its own sky plane is measured and kept. Raises ValueError if its sky noise is not within
    `NOISE_RATIO_RANGE` of the stacks' (a different flux scale). mask: (H, W) bool, True = use; masked and NaN
    pixels are left out of the blurs and keep their input values. Pixels whose colour was not measurable (a channel
    at the floor at some scale, or the brightness blurred at the smallest scale at the floor: empty sky) keep their
    input. Every other pixel gets the rebuilt colour scaled to its own brightness; one at or below zero brightness
    (noise) has no colour to carry and comes out grey at that brightness. Levels are looked up from this image's
    luminance blurred at `settings.reference_px`, also when `measure` was given a `reference`. Returns a new
    float32 array.

    >>> clean = weighted_colour((night1_starless + night2_starless) / 2, measure(night1, night2, mask))
    """
    img = np.asarray(image, np.float32)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"image must be (H, W, 3), got {img.shape}")
    s = agreement.settings
    ok = _valid(img, mask)
    xb, mb = _binned(img, ok, s.bin)
    planes, own_noise = _sky(xb, mb, s)
    ratio = own_noise / agreement.sky_noise
    if not NOISE_RATIO_RANGE[0] <= ratio <= NOISE_RATIO_RANGE[1]:
        raise ValueError(f"image sky noise is {ratio:.3g}x the stacks': not on their flux scale (accepted "
                         f"{NOISE_RATIO_RANGE[0]:g}-{NOISE_RATIO_RANGE[1]:g}x)")
    xb = xb - _plane(planes, *mb.shape)
    m = (mb > 0.5).astype(np.float32)
    floor = s.floor_sigma * agreement.sky_noise
    blurred = [_blur(xb, m, q / s.bin)[0] for q in s.scales_px]
    per_scale = [_indices(c, floor) for c in blurred]
    floored = np.any([(c <= floor).any(2) for c in blurred], 0)  # colour not measurable: leave the pixel alone
    ref, _ = _blur(xb.mean(2), m, s.reference_px / s.bin)
    e = agreement.level_edges_flux
    centres = np.log(np.sqrt(e[:-1] * e[1:]))
    lr = np.log(np.maximum(ref, e[0] * 1e-6))
    share = agreement.real_share()
    rebuilt = per_scale[-1].copy()
    measured = np.isfinite(agreement.r)
    for k in range(len(per_scale) - 1):
        for i in range(len(INDICES)):
            got = measured[i, :, k]
            if not got.any():
                continue  # nothing measured this band at any level: share 0
            w = np.interp(lr, centres[got], share[i, got, k]).astype(np.float32)
            rebuilt[i] += w * (per_scale[k][i] - per_scale[k + 1][i])
    h, w = xb.shape[0] * s.bin, xb.shape[1] * s.bin
    up = lambda x: cv2.resize(x.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    full = np.pad(np.stack([up(rebuilt[i]) for i in range(2)], -1), ((0, img.shape[0] - h), (0, img.shape[1] - w), (0, 0)),
                  mode="edge")
    sky = _plane(planes, *img.shape[:2], s.bin)
    x = np.where(ok[..., None], img, 0) - sky
    if s.fine_share:
        finest = np.pad(np.stack([up(per_scale[0][i]) for i in range(2)], -1),
                        ((0, img.shape[0] - h), (0, img.shape[1] - w), (0, 0)), mode="edge")
        full += s.fine_share * (np.moveaxis(_indices(x, floor), 0, -1) - finest)
    lum = x.mean(2)
    floored_full = np.pad(cv2.resize(floored.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST),
                          ((0, img.shape[0] - h), (0, img.shape[1] - w)), mode="edge") > 0
    smooth = np.pad(up(blurred[0].mean(2)), ((0, img.shape[0] - h), (0, img.shape[1] - w)), mode="edge")
    change = ok & (smooth > floor) & ~floored_full  # colour measured at the pixel's blurred brightness
    out = img.copy()
    lc = lum[change]  # the colour scales with the pixel's own brightness; at or below zero it has none: grey
    out[change] = (_rgb_from(np.maximum(lc, 0), full[change][:, 0], full[change][:, 1]) + np.minimum(lc, 0)[:, None]
                   + sky[change])
    return out


MIN_REGIONS = 10
"""`at_positions` needs at least this many measurable regions, and as many null positions: the bootstrap and the
correlation over fewer say little (a correlation over 10 regions scatters by ~0.38, `MIN_PATCHES`' reasoning), and
a null from one position has a bootstrap error of exactly 0."""

NULL_LEVELS = (10.0, 90.0)
"""Null positions are kept where their ring level (luminance of both stacks' mean, per pixel) is within these
percentiles of the regions' rings: random positions elsewhere would sample fainter or brighter disk, with other
noise and colour. Only this band is matched, not the regions' distribution of levels nor their levels and radii
together. A convention: on M33 (Relano et al. 2013, two whole-night stacks) 0-100 %, 10-90 % and 25-75 % read
the null within 1.3 sigma of zero alike. Luminance of both, not one channel of one stack: selecting on stack a's green picked positions whose green
noise was high and read stack a's null 10 sigma off (a crowded field whose rings sit above the plain disk). Fixed,
not a setting, as `NULL_TRIES` is: neither changes the M33 result beyond its noise."""

NULL_TRIES = 100
"""Random candidates drawn per region when looking for null positions. On M33 (119 Relano regions, 64 measurable)
the 64 null positions took 4417 measured candidates, 69 per null. Wider rings or a catalogue covering most of
the free disk run out first (M33 with 16 px ring widths: 46 null positions for 61 regions; its 1272 Hodge regions:
302 for 679), which costs only some precision of the null."""

MIN_BOOT = 100
"""Fewest bootstrap resamplings allowed: the standard deviation of n resamplings is itself uncertain by about
1 / sqrt(2 n), 7 % at 100."""


@dataclass(frozen=True)
class PositionSettings:
    """Apertures, rings, errors and sky of `at_positions`. Ring defaults from M33's H II regions (Relano et al. 2013
    catalogue, apertures 12-36 px at 1.9"/px, two whole-night stacks). The result hardly depends on them there: ring gap 1-6 px, width 4-16 px and scale
    0.25-1 moved the pooled e excess between -0.013 and -0.024 (errors 0.007-0.010), the null staying within 1.8
    sigma on e and 2.1 on t."""

    ring_gap_px: float = 3.0
    """The ring starts this many px outside the aperture: the knot's own light fades past its radius."""
    ring_width_px: float = 8.0
    """Smallest ring width, px."""
    ring_scale: float = 0.5
    """The ring is at least this times the aperture radius wide: large regions need a ring that samples their
    surroundings, not their own edge."""
    max_masked: float = 0.5
    """A region with more than this share of its aperture, or of its ring, masked (stars, saturation, off the stacks'
    cover; for the ring also neighbours' apertures) is left out: the ring's median enters the net flux once per
    aperture pixel, so a ring measured on a sliver is as bad as a masked aperture. Masked pixels never count. On M33
    counting neighbours' apertures leaves out 2 of 66 bright regions and 74 of 753 faint ones; in M33's disk a 25 px aperture nearly always holds over 10 % star-mask pixels (stars grown
    7 px), so a strict limit drops most bright regions (119 to 18 at 10 %)."""
    saturation_grow_px: float = 8.0
    """Saturated areas are grown by this many px before any aperture or ring is judged: the edge of a clipped area is
    clipped in some subs (`measure` grows by its smallest scale, 8 px by default)."""
    n_boot: int = 2000
    """Bootstrap resamplings of the regions for the errors."""
    seed: int = 0
    """Seed of the bootstrap and of the null positions."""
    sky: AgreementSettings = field(default_factory=AgreementSettings)
    """How each stack's sky plane is measured (`bin`, `sky_quantile`, `reference_px`), as in `measure`: a target that
    fills most of the frame needs a smaller `sky_quantile`."""

    def __post_init__(self):
        sizes = (self.ring_gap_px, self.ring_width_px, self.ring_scale, self.saturation_grow_px)
        if not np.isfinite(sizes).all() or min(sizes) < 0 or self.ring_width_px == 0:
            raise ValueError(f"ring_gap_px, ring_scale and saturation_grow_px must be finite and >= 0, ring_width_px "
                             f"finite and > 0; got {sizes}")
        if not 0 <= self.max_masked < 1:
            raise ValueError(f"max_masked must be in [0, 1), got {self.max_masked}")
        if not isinstance(self.n_boot, (int, np.integer)) or self.n_boot < MIN_BOOT:
            raise ValueError(f"n_boot must be an integer of at least {MIN_BOOT}, got {self.n_boot!r}")

    def ring_outer(self, radius):
        """Outer radius of the ring around an aperture of `radius` px."""
        return radius + self.ring_gap_px + np.maximum(self.ring_width_px, self.ring_scale * radius)


def _correlate(region, select):
    """(2,) correlation of the selected regions' excess between the stacks, and the pairs in each."""
    r, n = np.full(2, np.nan), np.zeros(2, int)
    for i in range(2):
        u, v = region[0, i, select], region[1, i, select]
        fin = np.isfinite(u) & np.isfinite(v)
        n[i] = fin.sum()
        if n[i] > 3 and u[fin].std() > 0 and v[fin].std() > 0:
            r[i] = np.corrcoef(u[fin], v[fin])[0, 1]
    return r, n


@dataclass(frozen=True, eq=False)  # == is identity: the dataclass default raises on array fields
class PositionAgreement:
    """What `at_positions` found. Stack axis first (a, b), then index (t, e)."""

    used: np.ndarray
    """(N,) bool, per input position: measured. Not measured: position not finite, off the frame or too close to its
    edge for a ring, aperture holding no pixel (a radius under a pixel), aperture or ring over `max_masked` masked, or
    any aperture pixel saturated (grown)."""
    crowded: np.ndarray
    """(N,) bool, per input position: another catalogued aperture reaches into this one's ring. Its neighbours'
    apertures are left out of the ring, but their outer light is not: such a region is measured against other
    features, not against the disk, and its excess is diluted (a 14 px grid of identical knots reads 80 % of the
    isolated excess, 38 % before the neighbours' apertures were left out). Leave them out of `select` in `correlate`, or
    out of the catalogue, to measure isolated features only; overlapping regions also share pixels, which the
    bootstrap takes as independent."""
    excess: np.ndarray
    """(2, 2) pooled colour excess of the regions over their rings: colour of (ring + net) minus colour of the ring,
    with net and ring flux summed over the regions. e < 0: pinker than the surroundings; t > 0: bluer."""
    sigma: np.ndarray
    """(2, 2) bootstrap standard deviation of `excess` over the regions. Resamples whose pooled flux is not above the
    sky have no colour and are left out, so where the pooled flux is near the sky this understates the error."""
    null_excess: np.ndarray
    """(2, 2) the same at random positions whose ring is clear of every catalogued aperture and that share no pixel
    with each other (radii drawn from the
    regions', ring level within `NULL_LEVELS` of the regions'): what the method reads where nothing is. Near zero
    within `null_sigma`, or the excess is not to be trusted. NaN with fewer than `MIN_REGIONS` null positions."""
    null_sigma: np.ndarray
    """(2, 2) bootstrap standard deviation of `null_excess`."""
    n_null: int
    """Null positions found (up to one per region)."""
    contrast: np.ndarray
    """(2,) pooled net green flux over ring green flux: how much the regions stand out at all."""
    region_excess: np.ndarray
    """(2, 2, n) each used region's excess; NaN where a channel of its ring or aperture is not above the sky."""
    region_contrast: np.ndarray
    """(2, n) each used region's net green over ring green: select bright regions for `correlate` with it."""
    r: np.ndarray
    """(2,) correlation of all used regions' excess between the two stacks, per index (NaN below 4 pairs)."""
    n_pairs: np.ndarray
    """(2,) regions in each correlation."""

    @property
    def n(self) -> int:
        """Regions measured."""
        return int(self.used.sum())

    @property
    def scatter(self) -> np.ndarray:
        """(2,) expected scatter of `r`, 1 / sqrt(n_pairs - 3) (Fisher)."""
        with np.errstate(divide="ignore"):
            return np.where(self.n_pairs > 3, 1 / np.sqrt(np.maximum(self.n_pairs - 3, 0)), np.inf)

    def real_share(self) -> np.ndarray:
        """(2,) share of the region-to-region colour that is real in the two stacks' average: 2r / (1 + r), 0..1."""
        r = np.nan_to_num(self.r, nan=0.0)
        return np.clip(2 * r / (1 + np.maximum(r, 0)), 0, 1)

    def correlate(self, select) -> tuple[np.ndarray, np.ndarray]:
        """(2,) correlation of a subset of the used regions' excess between the stacks, and the pairs in each: faint
        regions only add noise, so select by `region_contrast` (or leave out `crowded` ones) without measuring again.

        >>> r, n = p.correlate((p.region_contrast > 0.05).all(0) & ~p.crowded[p.used])
        """
        select = np.asarray(select, bool)
        if select.shape != (self.n,):
            raise ValueError(f"select must be one bool per used region, ({self.n},), got {select.shape}")
        return _correlate(self.region_excess, select)


def _region(shape, px, xi, yi, ri, s):
    """Aperture and ring footprints of one region on its ring's bounding box, or None when the ring is partly off the
    frame. `_measurable` then judges them."""
    from photutils.aperture import CircularAnnulus, CircularAperture

    ring = CircularAnnulus((xi, yi), ri + s.ring_gap_px, s.ring_outer(ri))
    rm = ring.to_mask(method="center")
    big, small = rm.get_overlap_slices(shape)
    if big is None or rm.data[small].shape != rm.data.shape:
        return None  # partly off the frame
    am = CircularAperture((xi, yi), ri).to_mask(method="center")
    ap = np.zeros(rm.data.shape, bool)
    oy, ox = am.bbox.iymin - rm.bbox.iymin, am.bbox.ixmin - rm.bbox.ixmin
    ap[oy:oy + am.data.shape[0], ox:ox + am.data.shape[1]] = am.data > 0
    return big, ap, rm.data > 0


class _Pixels:
    """Which pixels apertures (`ap`) and rings (`ring`) may use, and which are saturated (grown)."""

    def __init__(self, ok, sat, taken):
        self.ap, self.ring, self.sat = ok, ok & ~taken, sat


def _measurable(cut, px, s):
    """The region's usable aperture and ring pixels and its aperture area, or None (see `PositionAgreement.used`)."""
    big, ap, ring = cut
    ok, rg = px.ap[big], ring & px.ring[big]
    if (not ap.any() or not ring.any() or (~ok[ap]).mean() > s.max_masked or 1 - rg.sum() / ring.sum() > s.max_masked
            or px.sat[big][ap].any()):
        return None
    return big, ap & ok, rg, int(ap.sum())


def _fluxes(imgs, cut):
    """Net flux (aperture area x (aperture median - ring median)) and ring flux (area x ring median) per image."""
    big, ap, rg, n = cut
    out = []
    for im in imgs:
        c = im[big]
        bg = np.median(c[rg], 0).astype(np.float64)
        out.append((n * (np.median(c[ap], 0) - bg), n * bg))
    return out


def _colour_of(f):
    with np.errstate(invalid="ignore", divide="ignore"):
        lf = np.log(np.where(f > 0, f, np.nan))
    return np.stack([lf[..., 2] - lf[..., 0], 2 * lf[..., 1] - lf[..., 0] - lf[..., 2]], -1)


def _pooled(net, ring, rng, n_boot):
    """Pooled excess (stack, index) and its bootstrap sigma; net, ring: (stack, region, channel)."""
    stat = lambda i: _colour_of(ring[:, i].sum(1) + net[:, i].sum(1)) - _colour_of(ring[:, i].sum(1))
    m = net.shape[1]
    boot = np.array([stat(rng.integers(0, m, m)) for _ in range(n_boot)])
    value = stat(np.arange(m))
    # resamples whose pooled flux is not above the sky have no colour and are left out of sigma, which then
    # understates the error; it happens only where the pooled flux itself is near the sky
    some = np.isfinite(value) & (np.isfinite(boot).sum(0) > 1)  # pooled flux not above the sky: no colour, no error
    sigma = np.full(value.shape, np.nan)
    sigma[some] = np.nanstd(boot[:, some], 0)
    return value, sigma


def at_positions(a, b, x, y, radius, mask=None, *, saturation=None,
                 settings: PositionSettings = PositionSettings()) -> PositionAgreement:
    """Is the colour of known features (H II regions, nebulae, clusters) in both stacks? Pooled at given positions.

    `measure` needs `min_patches` independent patches per cell, so small features cannot be confirmed one cell at
    a time. Here a catalogue says where the features are, independently of the image, and the stacks' pixels say
    what colour they are; pooling many features beats the per-feature noise. Only positions come from the
    catalogue, never colour.

    Per region, per stack: net flux = aperture area x (median of the aperture - median of the ring around it), ring
    flux = area x ring median, per channel. Every catalogued aperture is left out of every ring. The excess is the
    colour of (ring + net) minus the colour of the ring: how much pinker (e) or bluer (t) the feature is than what
    it sits on, which is what the eye sees. Pooled over regions (fluxes summed: bright and large regions weigh more, by
    area x level), with
    bootstrap errors over regions; per region too, and the regions' excess correlated between the stacks. The same
    at random positions whose rings are clear of every catalogued aperture is the null.

    a, b: (H, W, 3) linear, registered, independent stacks (as for `measure`); each one's sky plane is taken off
    (`settings.sky`). x, y: (N,) 0-based pixel positions on the stacks' grid, e.g. `rawsky.siril.world_to_pixel`
    with the stacks' plate solution; non-finite ones are left out. radius: px, one value or (N,), finite and > 0 wherever the
    position is finite:
    the aperture, e.g. the catalogue's radius over the pixel scale, a few px more for seeing. mask: (H, W) bool,
    True = use (stars off, both stacks covered); masked pixels are left out of apertures and rings. saturation: the
    clip level, as for `measure`; saturated areas are grown by `settings.saturation_grow_px`, and a region with
    any saturated aperture pixel is left out (its brightest part would be missing, and the rest is not its colour).

    Medians, not means: a mean aperture against a median ring read random M33 disk positions 2 % brighter and
    greener than their rings (faint star halos beyond the star mask), e +0.029 at 3 sigma. The colour of the net
    flux alone is not used: broadband knots add only a few percent to the disk (M33's bright H II regions 2-6 %),
    and the log of a near-zero net flux in noisy red and blue channels has no useful error. The medians are taken on
    photutils' aperture masks with numpy: photutils' ApertureStats gives the same medians (within 5e-7 on M33's
    regions) at 6.5x the time (7.9 s against 1.2 s), one call per channel and region.

    Reading it: trust `excess` when `null_excess` is within ~2 `null_sigma` of zero in all four numbers (stack and
    index), and look closer between 2 and 3 (one of four past 2 sigma happens by chance about one time in six; the
    tests allow 3); the feature's colour is in
    both stacks when both `excess` agree within their errors and are clear of zero. `r` says whether region-to-region
    differences repeat; `correlate` a subset of bright, uncrowded regions for it, faint ones only add noise.

    Cost: one aperture and ring per region, plus up to `NULL_TRIES` random candidates per region for the null. On a
    3640 x 3987 M33 stack: 10 s for 119 regions, 28 s for 1272 (most of it the
    null search).

    Raises ValueError for stacks of different shapes, x, y or radius of different lengths, a radius not finite and
    above 0, a stack clipped at black, or fewer than `MIN_REGIONS` measurable regions.

    >>> from astropy.coordinates import SkyCoord
    >>> from rawsky import siril
    >>> night1, hdr = siril.read_fits("night1.fit")
    >>> from astroquery.vizier import Vizier  # pip install rawsky[gaia]
    >>> cat = Vizier(columns=["RAJ2000", "DEJ2000", "Rad"], row_limit=-1).get_catalogs("J/A+A/552/A140")[0]
    >>> c = SkyCoord(cat["RAJ2000"], cat["DEJ2000"], unit=("hourangle", "deg"))  # this catalogue: h:m:s, d:m:s
    >>> x, y = siril.world_to_pixel(hdr, c, night1.shape[0])  # hdr: a stack's header from siril.read_fits
    >>> p = at_positions(night1, night2, x, y, cat["Rad"] / pixel_scale_arcsec, mask)  # Rad: arcsec
    >>> p.excess[:, 1], p.sigma[:, 1], p.null_excess[:, 1]  # e (pink-green) in each stack, error, null
    """
    from scipy.spatial import cKDTree

    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    if a.shape != b.shape or a.ndim != 3 or a.shape[2] != 3:
        raise ValueError(f"a and b must both be (H, W, 3) on one grid, got {a.shape} and {b.shape}")
    x, y = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))
    rad = np.broadcast_to(np.asarray(radius, float), x.shape) if np.ndim(radius) == 0 else np.asarray(radius, float)
    if x.ndim != 1 or x.shape != y.shape or rad.shape != x.shape:
        raise ValueError(f"x, y and radius must have one length, got {x.shape}, {y.shape} and {rad.shape}")
    fin = np.isfinite(x) & np.isfinite(y)
    if not (np.isfinite(rad) & (rad > 0))[fin].all():
        bad = np.flatnonzero(fin & ~(np.isfinite(rad) & (rad > 0)))
        raise ValueError(f"radius must be finite and > 0 px; not at {len(bad)} positions, e.g. index {bad[0]}: "
                         f"{rad[bad[0]]}")
    s = settings
    h, w = a.shape[:2]
    ok = _valid(a, mask) & _valid(b, None)
    why = "its faint channels' medians, in apertures and rings alike, would be biased upwards"
    _refuse_black_clipping(a, ok, "a", why)
    _refuse_black_clipping(b, ok, "b", why)
    allv = _valid(a, None) & _valid(b, None)  # a clipped core under the mask still grows into what is kept
    sat = (_saturated(a, allv, saturation, s.saturation_grow_px)
           | _saturated(b, allv, saturation, s.saturation_grow_px))
    ok &= ~sat
    imgs = []
    for im in (a, b):
        xb, mb = _binned(im, ok, s.sky.bin)
        imgs.append(im - _plane(_sky(xb, mb, s.sky)[0], h, w, s.sky.bin))

    from photutils.aperture import CircularAperture

    taken = np.zeros((h, w), bool)
    for xi, yi, ri in zip(x[fin], y[fin], rad[fin]):
        m = CircularAperture((xi, yi), ri).to_mask(method="center")
        big, small = m.get_overlap_slices((h, w))
        if big is not None:
            taken[big] |= m.data[small] > 0
    px = _Pixels(ok, sat, taken)
    xf, yf, r_fin, pos = x[fin], y[fin], rad[fin], np.flatnonzero(fin)
    tree = cKDTree(np.c_[xf, yf])
    crowded = np.zeros(len(x), bool)
    for k, (xi, yi, ri) in enumerate(zip(xf, yf, r_fin)):
        near = [j for j in tree.query_ball_point((xi, yi), s.ring_outer(ri) + r_fin.max()) if j != k]
        d = np.hypot(xf[near] - xi, yf[near] - yi)
        crowded[pos[k]] = bool(np.any((d - r_fin[near] < s.ring_outer(ri)) & (d + r_fin[near] > ri + s.ring_gap_px)))

    cuts = [None] * len(x)
    for k in pos:
        c = _region((h, w), px, x[k], y[k], rad[k], s)
        cuts[k] = None if c is None else _measurable(c, px, s)
    used = np.array([c is not None for c in cuts], bool)
    if used.sum() < MIN_REGIONS:
        raise ValueError(f"only {used.sum()} of {len(x)} regions can be measured (need {MIN_REGIONS}): off the frame, "
                         "masked, saturated, not finite, or too close to its edge for a ring")
    f = [_fluxes(imgs, c) for c in cuts if c is not None]
    net = np.array([[g[k][0] for g in f] for k in range(2)], float)  # (stack, region, channel)
    ring = np.array([[g[k][1] for g in f] for k in range(2)], float)

    rng = np.random.default_rng(s.seed)
    r_used = rad[used]
    level = lambda rg, n: rg.mean(-1).mean(0) / n  # ring luminance per pixel, both stacks' mean
    levels = level(ring, np.array([c[3] for c in cuts if c is not None]))
    lo, hi = np.percentile(levels, NULL_LEVELS)
    null = []
    placed = np.empty((len(r_used), 3))  # x, y, radius of the null positions kept
    for _ in range(int(NULL_TRIES * len(r_used))):
        if len(null) == len(r_used):
            break
        xc, yc, rc = rng.uniform(0, w), rng.uniform(0, h), rng.choice(r_used)
        reach = s.ring_outer(rc)
        if any(np.hypot(xf[j] - xc, yf[j] - yc) < reach + r_fin[j]
               for j in tree.query_ball_point((xc, yc), reach + r_fin.max())):
            continue  # its ring would hold a catalogued feature
        q = placed[:len(null)]
        if np.any(np.hypot(q[:, 0] - xc, q[:, 1] - yc) < reach + s.ring_outer(q[:, 2])):
            continue  # it would share pixels with a null position already kept, which the bootstrap takes as independent
        c = _region((h, w), px, xc, yc, rc, s)
        c = None if c is None else _measurable(c, px, s)
        if c is None:
            continue
        g = _fluxes(imgs, c)
        if lo <= level(np.array([g[0][1], g[1][1]]), c[3]) <= hi:
            placed[len(null)] = xc, yc, rc
            null.append(g)

    excess, sigma = _pooled(net, ring, rng, s.n_boot)
    if len(null) >= MIN_REGIONS:
        nnet = np.array([[g[k][0] for g in null] for k in range(2)], float)
        nring = np.array([[g[k][1] for g in null] for k in range(2)], float)
        null_excess, null_sigma = _pooled(nnet, nring, rng, s.n_boot)
    else:
        null_excess = null_sigma = np.full((2, 2), np.nan)
    region = np.moveaxis(_colour_of(ring + net) - _colour_of(ring), -1, 1)  # (stack, index, region)
    r, n_pairs = _correlate(region, np.ones(region.shape[2], bool))
    with np.errstate(invalid="ignore", divide="ignore"):
        contrast = net[..., 1].sum(1) / ring[..., 1].sum(1)
        region_contrast = net[..., 1] / ring[..., 1]
    return PositionAgreement(used, crowded, excess, sigma, null_excess, null_sigma, len(null), contrast, region,
                             region_contrast, r, n_pairs)
