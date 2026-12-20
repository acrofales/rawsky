# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Satellite-streak sidecars, masks and the matched-filter finder."""

import os

import cv2
import numpy as np


def read_sidecar(path) -> np.ndarray:
    """Rows x0 y0 x1 y1 half_width (sensor px, top-down); (0, 5) if missing or empty."""
    if not os.path.exists(path) or not os.path.getsize(path):
        return np.zeros((0, 5))
    return np.loadtxt(path, ndmin=2)


def write_sidecar(path, lines) -> None:
    np.savetxt(path, np.asarray(lines).reshape(-1, 5), fmt="%.1f")


def mask(shape, lines, offset=(0, 0)) -> np.ndarray:
    """True under the streaks. Lines are x0 y0 x1 y1 half_width; offset (x0, y0) is subtracted from the endpoints."""
    m = np.zeros(shape, np.uint8)
    ox, oy = offset
    for x0, y0, x1, y1, hw in np.asarray(lines).reshape(-1, 5):
        cv2.line(m, (round(x0 - ox), round(y0 - oy)), (round(x1 - ox), round(y1 - oy)), 1, 2 * round(hw) + 1)
    return m.astype(bool)


def apply_zero(img, lines, offset=(0, 0)) -> np.ndarray:
    """Copy of img with the streak pixels set to 0."""
    out = np.array(img)
    out[mask(out.shape[:2], lines, offset)] = 0
    return out
