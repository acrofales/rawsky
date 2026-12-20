# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Debayering that keeps the colour of stars in data that is not white-balanced."""

import cv2
import numpy as np

_RB = np.float32([[1, 2, 1], [2, 4, 2], [1, 2, 1]]) / 4
_G = np.float32([[0, 1, 0], [1, 4, 1], [0, 1, 0]]) / 4
_PATTERNS = ("RGGB", "BGGR", "GRBG", "GBRG")


def bilinear(cfa, pattern: str) -> np.ndarray:
    """Calibrated CFA frame (H, W) -> float32 RGB (H, W, 3): missing values are the mean of their neighbours
    of the same colour.

    Each channel uses its own pixels only, so a star keeps its flux in every channel. Siril 1.4.5
    (`-debayer`) copies fine green detail into red and blue, which suits white-balanced data. In raw
    data red is often about half of green, and stars come out too red (16 % on a test star).
    The price is a little sharpness: stars about 4 % larger than with Siril's RCD.

    pattern: the header's BAYERPAT, for a frame from `siril.read_fits` that Siril converted from raw.
    Mask streaks after this step: a zero in the CFA frame would be averaged into its neighbours."""
    cfa = np.asarray(cfa)
    if cfa.ndim != 2:
        raise ValueError(f"cfa must be 2-D (not debayered yet), got shape {cfa.shape}")
    if cfa.dtype.kind != "f":
        raise TypeError(f"calibrated float data only, got {cfa.dtype}")
    if pattern not in _PATTERNS:
        raise ValueError(f"pattern must be one of {_PATTERNS}, got {pattern!r}")
    out = np.empty((*cfa.shape, 3), np.float32)
    for c, name in enumerate("RGB"):
        own = np.zeros(cfa.shape, np.float32)
        for i, site in enumerate(pattern):
            if site == name:
                own[i // 2 :: 2, i % 2 :: 2] = cfa[i // 2 :: 2, i % 2 :: 2]
        out[..., c] = cv2.filter2D(own, -1, _G if name == "G" else _RB, borderType=cv2.BORDER_REFLECT_101)
    return out
