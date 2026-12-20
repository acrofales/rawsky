# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Exposure-HDR merge: fit each short stack to the long one, then fill clipped areas with soft ramps."""

import cv2
import numpy as np


def valid_ramp(img, sat, lo=0.55, hi=0.75):
    """1 where every channel is safely below saturation, 0 where any is near it; eroded and softened.

    `sat` is a scalar, or per channel (shape (3,)): then `img / sat` is taken first."""
    if np.ndim(sat):
        img, sat = img / np.float32(sat), 1.0
    m = img.max(2)
    w = np.clip((hi * sat - m) / ((hi - lo) * sat), 0, 1).astype(np.float32)
    # round margin: 3 px partial-clip halo + 5 px (>3 sigma of the blur) so the blur can't leak clipped data back in.
    # Kept tight: everything inside comes from a noisier short stack (a 25 px square left visible blue boxes on stars).
    w = cv2.erode(w, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    return cv2.GaussianBlur(w, (0, 0), 1.5)


def cascade(layers):
    """layers: list of (image_in_ref_units, weight) from shortest to longest. Longer layers win where valid."""
    out = layers[0][0].copy()
    for img, w in layers[1:]:
        out += w[..., None] * (img - out)
    return out
