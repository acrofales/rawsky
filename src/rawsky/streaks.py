# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Satellite-streak sidecars, masks and the matched-filter finder."""

import os

import numpy as np


def read_sidecar(path) -> np.ndarray:
    """Rows x0 y0 x1 y1 half_width (sensor px, top-down); (0, 5) if missing or empty."""
    if not os.path.exists(path) or not os.path.getsize(path):
        return np.zeros((0, 5))
    return np.loadtxt(path, ndmin=2)


def write_sidecar(path, lines) -> None:
    np.savetxt(path, np.asarray(lines).reshape(-1, 5), fmt="%.1f")
