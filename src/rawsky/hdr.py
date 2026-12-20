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


def _mad0(x):
    """Robust sigma, uncentred, as frozen."""
    return 1.4826 * np.median(np.abs(x))


def fit_scale(x, ref, wx, wr):
    """ref ≈ a*x + b on green, using pixels unclipped in both with real signal (nebula), robust to stars."""
    g, r = x[..., 1], ref[..., 1]
    ok = (wx > 0.99) & (wr > 0.99)
    lo = np.percentile(g[ok], 90)  # bright-ish but unclipped: the nebula
    sel = ok & (g > lo)
    gs, rs = g[sel][::7], r[sel][::7]
    for _ in range(5):  # iterative 3-sigma clip (stars, seeing differences)
        a, b = np.polyfit(gs, rs, 1)
        res = rs - (a * gs + b)
        k = np.abs(res) < 3 * _mad0(res)
        gs, rs = gs[k], rs[k]
    return a, b, len(gs)


def window(cover):
    """Rectangle fully inside `cover` (a rotated layer leaves uncovered wedges): (rows, columns) slices."""
    h = cover.shape[0]
    xs = np.nonzero(cover[h // 4 : 3 * h // 4].all(0))[0]
    ys = np.nonzero(cover[:, xs].all(1))[0]
    win = (slice(int(ys.min()), int(ys.max()) + 1), slice(int(xs.min()), int(xs.max()) + 1))
    assert cover[win].all()
    return win
