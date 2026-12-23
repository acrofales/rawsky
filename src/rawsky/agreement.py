# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Which colour in a stack is real? Measure it from two independent stacks, and keep only that much.

Usage section and method notes: see the end of this docstring (written with the method's checks).
"""

import itertools
from dataclasses import dataclass, field

import cv2
import numpy as np
from astropy.stats import mad_std, sigma_clipped_stats

INDICES = ("t", "e")
"""The two colour indices: t = ln(B/R), warm (negative) to blue (positive); e = 2 ln G - ln(RB), pink (negative)
to green (positive). Together with brightness they fix the colour; neither depends on the image's flux scale."""
_ROUNDING = 64 * float(np.finfo(np.float32).eps)
"""Sky noise below this share of the sky level is float32 rounding in the blurs, not noise."""
LEVEL_EDGES_SIGMA = (7.0, 14.0, 35.0, 87.0, 700.0)
"""Default brightness level edges, in sky-noise sigmas above the sky: the outer disc, arms, inner disc and bulge
regions of M31 (Lumix G9 + Evolux 62ED, two nights at 20 and 30 s) in which this measurement was first made,
converted from ADU to sky sigmas of the default brightness reference. Each bin is 2-2.5x wide (the bulge's 8x), so
a cell's pixels have similar noise."""


@dataclass(frozen=True)
class AgreementSettings:
    """How `measure` splits colour into scale bands and brightness levels, and how `weighted_colour` rebuilds it."""

    scales_px: tuple[float, ...] = (8.0, 16.0, 32.0, 64.0, 160.0)
    """Gaussian sigmas, px of the full image. Each consecutive pair is one band (colour that changes between those
    scales); the last scale is the base, kept whole by `weighted_colour`. The M31 three-night final used these."""
    bin: int = 4
    """Pixels are averaged in `bin` x `bin` blocks before blurring: faster, and fine for scales of 8 px and more."""
    level_edges: tuple[float, ...] = LEVEL_EDGES_SIGMA
    """Brightness level edges, in sky-noise sigmas above the sky. Agreement is measured per level because faint
    parts are noisier: the same band can be real in a galaxy core and noise in its outskirts."""
    floor_sigma: float = 0.3
    """Channels are floored at this many sky-noise sigmas before taking logs (the M31 measurement's floor)."""
    stride: int = 3
    """Every `stride`-th selected pixel goes into a correlation: blurred neighbours are not independent anyway."""
    min_pixels: int = 200
    """Cells with fewer pixels get no correlation (NaN, share 0)."""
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
        if int(self.bin) != self.bin or self.bin < 1:
            raise ValueError(f"bin must be a positive integer, got {self.bin}")
        e = self.level_edges
        if len(e) < 2 or e[0] <= 0 or any(b <= a for a, b in itertools.pairwise(e)):
            raise ValueError(f"level_edges must be at least two increasing values above 0, got {e}")
        if self.floor_sigma < 0 or self.reference_px <= 0:
            raise ValueError("reference_px must be > 0, floor_sigma >= 0")
        if self.stride < 1 or self.min_pixels < 1:
            raise ValueError("stride and min_pixels must be >= 1")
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
    """Correlation of the band between the two stacks (NaN: too few pixels)."""
    share: float
    """Share of the band that is real in the average of the two stacks."""
    amplitude: float
    """Standard deviation of the band in the first stack (index units)."""
    n: int
    """Pixels in the correlation."""


@dataclass(frozen=True)
class Agreement:
    """What `measure` found: per colour index, brightness level and band. Arrays are (index, level, band)."""

    r: np.ndarray
    """Correlation between the two stacks; NaN where a cell has fewer than `settings.min_pixels`."""
    amplitude: np.ndarray
    """Standard deviation of the band in the first stack."""
    n: np.ndarray
    """Pixels used per cell."""
    level_edges_flux: np.ndarray
    """The level edges in the stacks' own flux units above the sky (`settings.level_edges` x `sky_noise`)."""
    sky: np.ndarray
    """Sky level per channel, mean of the two stacks' (each stack's own sky is taken off it), flux units."""
    sky_noise: float
    """Noise of the binned luminance in the sky, mean of the two stacks, flux units: the unit of the level edges."""
    settings: AgreementSettings = field(default_factory=AgreementSettings)
    """The settings it was measured with."""

    def real_share(self) -> np.ndarray:
        """Share of each band that is real in the average of the two stacks: 2r / (1 + r) (Spearman-Brown for two
        halves), clipped to 0..1; 0 where r is NaN."""
        r = np.nan_to_num(self.r, nan=0.0)
        return np.clip(2 * r / (1 + np.maximum(r, 0)), 0, 1)

    def table(self) -> list[AgreementRow]:
        """One row per index, level and band."""
        s, share, e, sc = self.settings, self.real_share(), self.settings.level_edges, self.settings.scales_px
        return [
            AgreementRow(INDICES[i], e[j], e[j + 1], sc[k], sc[k + 1], float(self.r[i, j, k]), float(share[i, j, k]),
                         float(self.amplitude[i, j, k]), int(self.n[i, j, k]))
            for i in range(len(INDICES)) for j in range(len(e) - 1) for k in range(len(s.scales_px) - 1)
        ]


def _valid(img, mask):
    ok = np.isfinite(img).all(2)
    return ok if mask is None else ok & mask


def _binned(img, ok, b):
    """Mask-weighted `b` x `b` block means (trailing rows and columns dropped), and the share of valid pixels."""
    h, w = (img.shape[0] // b) * b, (img.shape[1] // b) * b
    m = ok[:h, :w].astype(np.float32)
    x = np.where(ok[..., None], img, 0)[:h, :w].astype(np.float32)
    mb = m.reshape(h // b, b, w // b, b).mean((1, 3))
    xb = (x * m[..., None]).reshape(h // b, b, w // b, b, -1).mean((1, 3)) / np.maximum(mb, 1e-6)[..., None]
    return xb, mb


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
    """Per-channel sky level and the sky noise of the luminance, from the faintest valid binned pixels."""
    lum = xb.mean(2)
    use = mb > 0.5
    ref, _ = _blur(lum, use.astype(np.float32), s.reference_px / s.bin)
    faint = use & (ref <= np.quantile(ref[use], s.sky_quantile))
    sky = np.array([sigma_clipped_stats(xb[..., c][faint])[1] for c in range(xb.shape[2])])
    flat, _ = _blur(lum, use.astype(np.float32), s.scales_px[-1] / s.bin)
    return sky, float(mad_std((lum - flat)[faint]))


def measure(a, b, mask=None, *, reference=None, settings: AgreementSettings = AgreementSettings()) -> Agreement:
    """Agreement of two independent stacks of one target, per colour index, brightness level and scale band.

    a, b: (H, W, 3) linear RGB on the same grid (registered), colour-balanced the same way. Any per-channel sky
    pedestal is measured and taken off; NaN pixels are treated as masked.
    mask: (H, W) bool, True = use (stars off, both stacks covered). None: every finite pixel.
    reference: (H, W) brightness above the sky, in the stacks' flux units, that sets each pixel's level, used as
    given (binned to the measuring grid). A starless stack, smoothed, is the best choice: no star holes, less
    noise. None: the two stacks' mean luminance blurred at `settings.reference_px`.

    Every pixel counts, however strongly coloured: rare strong colour (star clouds, a dust lane) is signal, and a
    robust cut on the colour itself would throw it away (measured on M31: the bulge's 24 px band fell from 0.93 to
    0.80). Mask stars and bad pixels instead.
    """
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    if a.shape != b.shape or a.ndim != 3 or a.shape[2] != 3:
        raise ValueError(f"a and b must both be (H, W, 3) on one grid, got {a.shape} and {b.shape}")
    s = settings
    ok = _valid(a, mask) & _valid(b, None)
    ab, mb = _binned(a, ok, s.bin)
    bb, _ = _binned(b, ok, s.bin)
    sky_a, noise = _sky(ab, mb, s)
    sky_b, noise_b = _sky(bb, mb, s)
    noise, sky = (noise + noise_b) / 2, (sky_a + sky_b) / 2
    if not noise > _ROUNDING * max(float(np.abs(sky).max()), 1e-30):
        raise ValueError("no sky noise in the faintest pixels: levels are in sky-noise units, so the stacks need sky")
    ab, bb = ab - sky_a.astype(np.float32), bb - sky_b.astype(np.float32)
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
    edges = np.asarray(s.level_edges, float) * noise
    shape = (len(INDICES), len(edges) - 1, len(s.scales_px) - 1)
    r, amp, n = np.full(shape, np.nan), np.full(shape, np.nan), np.zeros(shape, int)
    for j in range(len(edges) - 1):
        cell = use & (ref >= edges[j]) & (ref < edges[j + 1])
        for i in range(len(INDICES)):
            for k in range(shape[2]):
                u, v = idx[0][i, k][cell][:: s.stride], idx[1][i, k][cell][:: s.stride]
                n[i, j, k] = u.size
                if u.size >= s.min_pixels:
                    r[i, j, k] = np.corrcoef(u, v)[0, 1]
                    amp[i, j, k] = u.std()
    return Agreement(r, amp, n, edges, sky, noise, s)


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
    `agreement` was measured on, e.g. their average or a deeper stack put in the same units. Its own sky pedestal
    is measured and kept. mask: (H, W) bool, True = use; masked and NaN pixels are left out of the blurs and keep
    their input values. Returns a new float32 array.
    """
    img = np.asarray(image, np.float32)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"image must be (H, W, 3), got {img.shape}")
    s = agreement.settings
    ok = _valid(img, mask)
    xb, mb = _binned(img, ok, s.bin)
    sky, _ = _sky(xb, mb, s)
    xb = xb - sky.astype(np.float32)
    m = (mb > 0.5).astype(np.float32)
    floor = s.floor_sigma * agreement.sky_noise
    per_scale = [_indices(_blur(xb, m, q / s.bin)[0], floor) for q in s.scales_px]
    ref, _ = _blur(xb.mean(2), m, s.reference_px / s.bin)
    e = agreement.level_edges_flux
    centres = np.log(np.sqrt(e[:-1] * e[1:]))
    lr = np.log(np.maximum(ref, e[0] * 1e-6))
    share = agreement.real_share()
    rebuilt = per_scale[-1].copy()
    for k in range(len(per_scale) - 1):
        for i in range(len(INDICES)):
            w = np.interp(lr, centres, share[i, :, k]).astype(np.float32)
            rebuilt[i] += w * (per_scale[k][i] - per_scale[k + 1][i])
    h, w = xb.shape[0] * s.bin, xb.shape[1] * s.bin
    up = lambda x: cv2.resize(x.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    full = np.pad(np.stack([up(rebuilt[i]) for i in range(2)], -1), ((0, img.shape[0] - h), (0, img.shape[1] - w), (0, 0)),
                  mode="edge")
    x = np.where(ok[..., None], img, 0) - sky.astype(np.float32)
    if s.fine_share:
        finest = np.pad(np.stack([up(per_scale[0][i]) for i in range(2)], -1),
                        ((0, img.shape[0] - h), (0, img.shape[1] - w), (0, 0)), mode="edge")
        full += s.fine_share * (np.moveaxis(_indices(x, floor), 0, -1) - finest)
    lum = x.mean(2)
    change = ok & (lum > floor)
    out = img.copy()
    out[change] = _rgb_from(lum[change], full[change][:, 0], full[change][:, 1]) + sky.astype(np.float32)
    return out
