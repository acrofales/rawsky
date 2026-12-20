# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Exposure-HDR merge: fit each short stack to the long one, then fill clipped areas with soft ramps."""

import cv2
import numpy as np

from ._stats import mad0

# valid_ramp: round margin = 3 px partial-clip halo + 5 px (> 3 sigma of the blur), so the blur cannot leak clipped
# data back in. Kept tight: everything inside comes from a noisier short stack (a 25 px square left visible blue boxes on stars).
_MARGIN_PX = 17  # diameter of the round erosion
_SOFTEN_PX = 1.5  # Gaussian sigma of the edge
# fit_scale
_NEBULA_PERCENTILE = 90  # fit on pixels brighter than this percentile of the unclipped ones: the nebula
_CLIP_ROUNDS, _CLIP_SIGMA = 5, 3  # iterative clip of stars and seeing differences


def valid_ramp(img, sat, lo=0.55, hi=0.75):
    """1 where every channel is safely below saturation, 0 where any is near it; eroded and softened.

    `sat` is a scalar, or per channel (shape (3,)): then `img / sat` is taken first."""
    if np.ndim(sat):
        img, sat = img / np.float32(sat), 1.0
    m = img.max(2)
    w = np.clip((hi * sat - m) / ((hi - lo) * sat), 0, 1).astype(np.float32)
    w = cv2.erode(w, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_MARGIN_PX, _MARGIN_PX)))
    return cv2.GaussianBlur(w, (0, 0), _SOFTEN_PX)


def cascade(layers):
    """layers: list of (image_in_ref_units, weight) from shortest to longest. Longer layers win where valid."""
    out = layers[0][0].copy()
    for img, w in layers[1:]:
        out += w[..., None] * (img - out)
    return out


def fit_scale(x, ref, wx, wr):
    """ref ≈ a*x + b on green, using pixels unclipped in both with real signal (nebula), robust to stars."""
    g, r = x[..., 1], ref[..., 1]
    ok = (wx > 0.99) & (wr > 0.99)
    lo = np.percentile(g[ok], _NEBULA_PERCENTILE)
    sel = ok & (g > lo)
    gs, rs = g[sel][::7], r[sel][::7]
    for _ in range(_CLIP_ROUNDS):
        a, b = np.polyfit(gs, rs, 1)
        res = rs - (a * gs + b)
        k = np.abs(res) < _CLIP_SIGMA * mad0(res)
        gs, rs = gs[k], rs[k]
    return a, b, len(gs)


def window(cover):
    """Rectangle fully inside `cover` (a rotated layer leaves uncovered wedges): (rows, columns) slices."""
    h = cover.shape[0]
    xs = np.nonzero(cover[h // 4 : 3 * h // 4].all(0))[0]
    ys = np.nonzero(cover[:, xs].all(1))[0]
    win = (slice(int(ys.min()), int(ys.max()) + 1), slice(int(xs.min()), int(xs.max()) + 1))
    if not cover[win].all():
        raise ValueError("no rectangle of full cover: the cover has holes")
    return win


def merge(layers, sat, cover=None, long_s=20):
    """Merge exposure layers into one HDR frame, in units of the longest-integrated layer.

    layers: [(registered linear RGB, exposure s, minutes)], shortest first. Layers of `long_s` seconds or more
    are fitted to the one with most minutes and averaged (minute-weighted); shorter ones fill its clipped areas
    through `cascade`. cover: True where all layers have data (default: non-zero in every channel in every layer).
    Returns the full-frame hdr, the source map (index of the layer; len(shorts) = long) and fits[exp] = (a, b, n)
    with ref ≈ a*layer + b. Crop with `window(cover)`."""
    # Python floats, as frozen: np.float64 scalars would promote the float32 weights to double
    secs = [float(e) for _, e, _ in layers]
    if len(set(secs)) < len(secs):
        raise ValueError(f"two layers have the same exposure ({secs}): stack them together first")
    T = [float(m) for _, _, m in layers]
    sat = float(sat) if np.ndim(sat) == 0 else sat
    imgs = [im for im, _, _ in layers]
    if cover is None:
        cover = np.logical_and.reduce([(im != 0).all(2) for im in imgs])
    longs = [i for i in range(len(imgs)) if secs[i] >= long_s]
    shorts = sorted((i for i in range(len(imgs)) if secs[i] < long_s), key=secs.__getitem__)
    for what, group in (("long", longs), ("short", shorts)):
        if not group:
            raise ValueError(f"no {what} layer: exposures {secs} with long_s={long_s}")
    ref = max(longs, key=T.__getitem__)
    order = shorts + longs
    ramps = {i: valid_ramp(imgs[i], sat) * cover for i in order}
    scaled, fits = {}, {}
    for i in order:
        if i == ref:
            a, b, n = 1.0, 0.0, 0
        else:
            a, b, n = fit_scale(imgs[i], imgs[ref], ramps[i], ramps[ref])
        fits[secs[i]] = (float(a), float(b), n)
        scaled[i] = (imgs[i] * a + b).astype(np.float32)
    wts = {i: ramps[i] * T[i] for i in longs}
    long = sum(scaled[i] * wts[i][..., None] for i in longs) / np.maximum(sum(wts.values()), 1e-6)[..., None]
    wl = np.max([ramps[i] for i in longs], 0)
    out = cascade([(scaled[shorts[0]], None)] + [(scaled[i], ramps[i]) for i in shorts[1:]] + [(long, wl)])
    src = np.select(
        [wl > 0.5] + [ramps[i] > 0.5 for i in shorts[:0:-1]], list(range(len(shorts), 0, -1)), 0
    )  # len(shorts) = long
    return out, src, fits
