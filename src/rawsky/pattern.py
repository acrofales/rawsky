# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Residual sensor pattern of a drifting (undithered) run ("walking noise") -> corrected master dark.

Per sub: calibrated CFA - (stack warped back onto the sensor) = noise + fixed pattern; the real sky cancels.
Mean over the subs, high-passed, and shrunk by how well the odd and even subs agree. Stars, streaks and
bright nebula are never used: no data -> no correction there."""

import cv2
import numpy as np

from . import streaks


def stack_to_sensor(img, h_sensor_to_stack, shape, border=0.0) -> np.ndarray:
    """The stack (H, W) or (H, W, 3) resampled (linear) onto the sensor grid of one sub, `shape` = (h, w).

    h_sensor_to_stack: 3x3, sensor px -> stack px, top-down, as `siril.read_registration` returns it."""
    h, w = shape
    return cv2.warpPerspective(
        img, np.float64(h_sensor_to_stack), (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=(border,) * 4
    )


def _blur(a, sigma):
    return cv2.GaussianBlur(a, (0, 0), sigma)


def _mad0(x):
    """Robust sigma, uncentred, as frozen."""
    return 1.4826 * np.median(np.abs(x))


def bad_mask(stack_g, lev) -> np.ndarray:
    """1 on stars and on nebula brighter than `lev`, dilated by 7 px; 0 elsewhere (float32).

    stack_g: sky-subtracted green stack; `lev` is above the sky, in the units of the stack."""
    g = np.asarray(stack_g, np.float32)
    hp = _blur(g, 1.5) - _blur(g, 12)
    bad = (hp > 4 * _mad0(hp)) | (_blur(g, 8) > lev)
    return cv2.dilate(bad.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(np.float32)


def ok_mask(bad, h, shape, lines=None, offset=(0, 0)) -> np.ndarray:
    """True where a sub may be used: inside the stack, not under `bad` (stack grid) and not under a streak.

    h: 3x3, sensor px -> stack px; shape: the sensor's (h, w); lines, offset: see `streaks.mask`."""
    # float: an integer mask would round the interpolated edges
    ok = stack_to_sensor(np.asarray(bad, np.float32), h, shape, border=1.0) < 0.01
    if lines is not None:
        ok &= ~streaks.mask(shape, lines, offset)
    return ok
