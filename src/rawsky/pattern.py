# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Residual sensor pattern of a drifting (undithered) run ("walking noise") -> corrected master dark.

Per sub: calibrated CFA - (stack warped back onto the sensor) = noise + fixed pattern; the real sky cancels.
Mean over the subs, high-passed, and shrunk by how well the odd and even subs agree. Stars, streaks and
bright nebula are never used: no data -> no correction there."""

import cv2
import numpy as np


def stack_to_sensor(img, h_sensor_to_stack, shape, border=0.0) -> np.ndarray:
    """The stack (H, W) or (H, W, 3) resampled (linear) onto the sensor grid of one sub, `shape` = (h, w).

    h_sensor_to_stack: 3x3, sensor px -> stack px, top-down, as `siril.read_registration` returns it."""
    h, w = shape
    return cv2.warpPerspective(
        img, np.float64(h_sensor_to_stack), (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=(border,) * 4
    )
