# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Is the sky swamping read noise? Pick a sub length from two lights and two darks.

Shoot two lights and two darks at the same ISO and exposure. Differences of same-setting pairs remove the fixed
pattern; a robust sigma shrugs off stars. Measured on green sites of an empty sky patch (move it off any nebula
or galaxy). Inputs are CFA frames as Siril converts them (`siril.read_fits`), not camera raws.

Our rule of thumb: the sky swamps read noise once sky variance is about 5x read variance (SkyRead.ratio >= 5). From
there, halving the sub costs only ~14 % of exposure time, and `table` shows the cost at other lengths. The module
reports the numbers and leaves the choice of sub length to you.
"""

from dataclasses import dataclass

import numpy as np
from astropy.stats import mad_std

from .debayer import BayerPattern

PATCH = (slice(100, 700), slice(100, 700))
"""Default sky patch in CFA pixels: near the top-left corner, clear of most centred targets."""


@dataclass(frozen=True)
class SkyRead:
    sky_adu: float  # sky above the dark, median, ADU per sub
    total: float  # noise of one light, ADU
    read: float  # noise of one dark, ADU
    ratio: float  # sky variance / read variance
    patch: tuple  # where it was measured (CFA pixels)


def green_sites(cfa, pattern: BayerPattern | str, patch=PATCH) -> np.ndarray:
    """The patch's pixels on one green site of the Bayer grid (sites counted from the frame's top left)."""
    try:
        pattern = BayerPattern(pattern)
    except ValueError:
        raise ValueError(
            f"pattern must be one of {', '.join(BayerPattern)}, got {pattern!r}"
        ) from None
    ys, xs = patch
    y0, x0 = ys.start or 0, xs.start or 0
    if (
        ys.stop > cfa.shape[0]
        or xs.stop > cfa.shape[1]
        or y0 < 0
        or x0 < 0
        or ys.stop - y0 < 4
        or xs.stop - x0 < 4
    ):
        raise ValueError(f"patch {patch} does not fit in a {cfa.shape} frame")
    i = pattern.index("G")  # first green site, row by row
    gy, gx = divmod(i, 2)
    return cfa[ys, xs][(gy - y0) % 2 :: 2, (gx - x0) % 2 :: 2]


def pair_noise(a, b) -> float:
    """Noise of one frame from a same-setting pair: robust sigma of the difference / sqrt(2).
    Centred (mad_std), not zero-centred: two lights differ by a small sky offset."""
    return float(mad_std(np.asarray(a, np.float64) - b) / np.sqrt(2))


def sky_read(
    light1, light2, dark1, dark2, pattern: BayerPattern | str, *, patch=PATCH
) -> SkyRead:
    """Sky level, light and read noise, and their variance ratio, on green sites of `patch`."""
    if not light1.shape == light2.shape == dark1.shape == dark2.shape:
        raise ValueError("lights and darks must have the same shape")
    L1, L2, D1, D2 = (
        green_sites(f, pattern, patch) for f in (light1, light2, dark1, dark2)
    )
    read, total = pair_noise(D1, D2), pair_noise(L1, L2)
    ratio = (total**2 - read**2) / read**2
    return SkyRead(
        float(np.median(L1) - np.median(D1)), total, read, float(ratio), patch
    )


def penalty(ratio, t, t0) -> float:
    """Noise in a fixed total time with subs of t s against subs of t0 s, given the sky/read ratio at t0."""
    if ratio <= 0 or t <= 0 or t0 <= 0:
        raise ValueError("ratio, t and t0 must be positive")
    return float(np.sqrt(1 + 1 / (ratio * t / t0)) / np.sqrt(1 + 1 / ratio))


def table(
    ratio, t0, factors=(2, 1, 2 / 3, 1 / 2, 1 / 3)
) -> list[tuple[float, float, float]]:
    """(sub length, noise factor, exposure time lost as a fraction) for sub lengths t0 * factors.
    A negative fraction is time gained (longer subs)."""
    rows = []
    for f in factors:
        p = penalty(ratio, t0 * f, t0)
        rows.append((t0 * f, p, 1 - 1 / p**2))
    return rows
