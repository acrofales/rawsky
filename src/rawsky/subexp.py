# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Is the sky swamping read noise? Pick a sub length from two lights and two darks.

Shoot two lights and two darks at the same ISO and exposure. Differences of same-setting pairs remove the fixed
pattern; a robust sigma shrugs off stars. Measured on green sites of an empty sky patch (move it off any nebula
or galaxy). Inputs are CFA frames as Siril converts them (`siril.read_fits`), not camera raws.

Usage: one call measures, its result answers "what if I shot other sub lengths":

>>> r = sky_read(light1, light2, dark1, dark2, "RGGB", exposure=30)
>>> r.ratio                 # sky variance / read variance at 30 s
>>> for row in r.table():   # 60, 30, 20, 15, 10 s
...     print(f"{row.sub:4.0f} s  noise x{row.noise:.3f}  {100 * row.time_lost:+.0f} % of the night")

`penalty` is the formula behind it: in a fixed total time, shorter subs add one more read noise per sub, so the
noise grows by sqrt(1 + 1 / (ratio x t / t0)) / sqrt(1 + 1 / ratio); "time lost" is 1 - 1 / penalty**2, the share of
the exposure time that the shorter subs lose to read noise (the longer subs reach the same noise in that much less
time).

Our rule of thumb: the sky swamps read noise once sky variance is about 5x read variance (SkyRead.ratio >= 5). From
there, halving the sub costs only ~14 % of exposure time, and `SkyRead.table` shows the cost at other lengths. The
module reports the numbers and leaves the choice of sub length to you.

Where it fails: a patch on nebula or galaxy counts their light as sky; darks at another ISO or exposure than the
lights misstate the read noise; lights no noisier than the darks, or the same dark passed twice, raise.
"""

from dataclasses import dataclass

import numpy as np
from astropy.stats import mad_std

from . import _check
from .debayer import BayerPattern

PATCH = (slice(100, 700), slice(100, 700))
"""Default sky patch in CFA pixels: near the top-left corner, clear of most centred targets."""
SUB_FACTORS = (2, 1, 2 / 3, 1 / 2, 1 / 3)
"""Sub lengths `SkyRead.table` shows by default, as multiples of the measured one: double, the same, and the usual
shorter steps (30 s -> 60, 30, 20, 15, 10 s)."""


@dataclass(frozen=True)
class SubCost:
    """One row of `SkyRead.table`."""

    sub: float
    """Sub length, s."""
    noise: float
    """Noise in the same total time, relative to subs of the measured length."""
    time_lost: float
    """Share of exposure time these subs lose to read noise against the measured length; negative = gained."""


@dataclass(frozen=True)
class SkyRead:
    """What `sky_read` measured, and what it means for other sub lengths."""

    sky_adu: float
    """Sky above the dark, median, ADU per sub."""
    total: float
    """Noise of one light, ADU."""
    read: float
    """Noise of one dark, ADU."""
    ratio: float
    """Sky variance / read variance."""
    patch: tuple
    """Where it was measured (CFA pixels)."""
    exposure: float
    """Sub length of the lights, s."""

    def penalty(self, t: float) -> float:
        """Noise with subs of `t` s against the measured length, in the same total time (`penalty`)."""
        return penalty(self.ratio, t, self.exposure)

    def table(self, factors: tuple = SUB_FACTORS) -> list[SubCost]:
        """The cost of each sub length ``exposure * factor``."""
        rows = []
        for f in factors:
            p = self.penalty(self.exposure * f)
            rows.append(SubCost(self.exposure * f, p, 1 - 1 / p**2))
        return rows


def green_sites(cfa, pattern: BayerPattern | str, patch=PATCH) -> np.ndarray:
    """The patch's pixels on one green site of the Bayer grid (sites counted from the frame's top left)."""
    _check.plane("cfa", cfa)
    try:
        pattern = BayerPattern(pattern)
    except ValueError:
        raise ValueError(
            f"pattern must be one of {', '.join(BayerPattern)}, got {pattern!r}"
        ) from None
    ys, xs = patch
    y0, x0 = ys.start or 0, xs.start or 0
    y1 = cfa.shape[0] if ys.stop is None else ys.stop  # an open end runs to the frame's edge
    x1 = cfa.shape[1] if xs.stop is None else xs.stop
    if y1 > cfa.shape[0] or x1 > cfa.shape[1] or y0 < 0 or x0 < 0 or y1 - y0 < 4 or x1 - x0 < 4:
        raise ValueError(f"patch {patch} does not fit in a {cfa.shape} frame: pass patch=(slice(...), slice(...)) on "
                         "empty sky inside it (the default suits frames of at least 700 x 700 px)")
    i = pattern.index("G")  # first green site, row by row
    gy, gx = divmod(i, 2)
    return cfa[ys, xs][(gy - y0) % 2 :: 2, (gx - x0) % 2 :: 2]


def pair_noise(a, b) -> float:
    """Noise of one frame from a same-setting pair: robust sigma of the difference / sqrt(2).
    Centred (mad_std), not zero-centred: two lights differ by a small sky offset."""
    _check.one_shape(a=a, b=b)
    return float(mad_std(np.asarray(a, np.float64) - b) / np.sqrt(2))


def sky_read(
    light1: np.ndarray,
    light2: np.ndarray,
    dark1: np.ndarray,
    dark2: np.ndarray,
    pattern: BayerPattern | str,
    *,
    exposure: float,
    patch: tuple = PATCH,
) -> SkyRead:
    """Sky level, light and read noise, and their variance ratio, on green sites of `patch`.

    Parameters
    ----------
    light1, light2, dark1, dark2 : (H, W) arrays
        CFA frames, all at the same ISO and exposure.
    pattern : BayerPattern or str
        The sensor's Bayer pattern.
    exposure : float
        Their sub length, s: `SkyRead.table` and `SkyRead.penalty` compare other lengths to it.
    patch : (slice, slice)
        Empty sky, CFA pixels.
    """
    if exposure <= 0:
        raise ValueError(f"exposure must be positive, got {exposure}")
    if not light1.shape == light2.shape == dark1.shape == dark2.shape:
        raise ValueError("lights and darks must have the same shape")
    L1, L2, D1, D2 = (
        green_sites(f, pattern, patch) for f in (light1, light2, dark1, dark2)
    )
    read, total = pair_noise(D1, D2), pair_noise(L1, L2)
    if read == 0:
        if np.array_equal(D1, D2):
            raise ValueError("the two darks do not differ (the same frame twice?): pass two separate darks")
        raise ValueError("the darks' read noise is below 1 ADU: most pixels are equal in both, so their MAD is 0")
    ratio = (total**2 - read**2) / read**2
    if ratio <= 0:
        raise ValueError(f"the lights are no noisier than the darks ({total:.3g} against {read:.3g}): the sky noise is "
                         "not measurable above the read noise. Longer subs (or a higher ISO) lift it; check too that "
                         "the darks match the lights' ISO and exposure and that the patch is sky")
    return SkyRead(
        float(np.median(L1) - np.median(D1)), total, read, float(ratio), patch, float(exposure)
    )


def penalty(ratio: float, t: float, t0: float) -> float:
    """Noise in a fixed total time with subs of t s against subs of t0 s, given the sky/read ratio at t0."""
    if ratio <= 0 or t <= 0 or t0 <= 0:
        raise ValueError("ratio, t and t0 must be positive")
    return float(np.sqrt(1 + 1 / (ratio * t / t0)) / np.sqrt(1 + 1 / ratio))
