# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Exposure-HDR merge: fit each short stack to the long one, then fill clipped areas with soft ramps.

Inputs are registered, linear, calibrated stacks of the same field at different exposures (any target: nebula, galaxy,
star field). Checked on synthetic brackets cut from real stacks of M42, M31, the Double Cluster and the Hyades, with
known truth: the fitted scale is within 2 % of the truth on all four, at up to
20x the long layer's noise in the short one.

Failure cases: layers that are not registered to each other (`window` finds no common area); mono stacks (RGB
only); a short layer with too few unclipped, well-exposed pixels to fit (`fit_scale` raises).

Usage
-----
Register every stack to one reference (Siril ``register`` + ``seqapplyreg``), then:

>>> layers = [(siril.read_fits(f)[0], exp_s, minutes) for f, exp_s, minutes in
...           (("stack_2s.fit", 2.5, 20), ("stack_10s.fit", 10, 40), ("stack_30s.fit", 30, 120))]
>>> img, source, fits = hdr.merge(layers, sat=0.95)  # sat: the long stack's clipping level, its units
>>> img = img[hdr.window(np.logical_and.reduce([(im != 0).all(2) for im, _, _ in layers]))]
"""

import cv2
import numpy as np

from . import _check
from ._stats import mad0

# Defaults of the keyword parameters below; see each function.
RAMP_LO, RAMP_HI = 0.55, 0.75
MARGIN_PX = 17
SOFTEN_PX = 1.5
FIT_PERCENTILE = 90
CLIP_ROUNDS, CLIP_SIGMA = 5, 3
_FULL_WEIGHT = 0.99
"""`fit_scale` uses only pixels where both layers' valid ramps (wx, wr) exceed this: off their feathered edges, where
a layer is partly missing. Taken from the original code; not measured."""
_FIT_STRIDE = 7
"""`fit_scale` fits every 7th selected pixel, for speed (as in the original code): for independent pixels its
statistical error is sqrt(7) times that of a fit to every pixel (less for a stack's correlated ones); the brackets' fits are still within 2 % of the truth."""
_WINDOW_ROWS = (0.25, 0.75)
"""`window` picks its columns on this band of rows (the middle half): a turned layer's uncovered wedges sit in the
corners. A judgment; `window` raises when the band finds no covered column."""
MIN_FIT_PIXELS = 100
"""`fit_scale` raises with fewer pixels to fit: three once gave a scale of 4.0 for 2.0. A judgment, below the 364
pixels or more of the test brackets' fits, which are all within 2 % of the truth. Checked on the usable pixels and
again after the percentile cut and the stride (at the defaults about 1 in 70 of them is left) and each clip."""


def valid_ramp(img, sat, lo=RAMP_LO, hi=RAMP_HI, *, margin_px=MARGIN_PX, soften_px=SOFTEN_PX):
    """1 where every channel is safely below saturation, 0 where any is near it; eroded and softened.

    `sat` is a scalar, or per channel (shape (3,)): then `img / sat` is taken first.

    Parameters
    ----------
    lo, hi
        the weight falls from 1 at lo * sat to 0 at hi * sat (brightest channel). A stack is not linear up to
        `sat`: some of its subs clipped there (seeing, drift). Measured on the M42 30 s stack (G9): linear within
        0.3 % up to 0.75 sat, 1.4 % low at 0.8, 3 % at 0.85, 9 % at 0.9. Re-measure for another camera.
    margin_px
        diameter of the round erosion: the ~3 px halo of partly clipped subs around a clipped star, plus
        more than 3 soften_px, so the blur cannot leak clipped data back in. Scale with the star size. Larger is
        not safer: everything inside comes from the noisier short stack (25 px left visible blue boxes on stars).
    soften_px
        Gaussian sigma of the edge; 0 = a hard edge.
    """
    _check.rgb("img", img)
    if not (0 < lo < hi <= 1 and int(margin_px) == margin_px and margin_px >= 1 and margin_px % 2 and soften_px >= 0):
        raise ValueError(
            f"need 0 < lo < hi <= 1, an odd margin_px >= 1 and soften_px >= 0; got {lo}, {hi}, {margin_px}, {soften_px}"
        )
    if np.ndim(sat):
        img, sat = img / np.float32(sat), 1.0
    m = img.max(2)
    w = np.clip((hi * sat - m) / ((hi - lo) * sat), 0, 1).astype(np.float32)
    w = cv2.erode(w, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(margin_px),) * 2))
    return cv2.GaussianBlur(w, (0, 0), soften_px) if soften_px > 0 else w


def cascade(layers):
    """layers: list of (image_in_ref_units, weight) from shortest to longest. Longer layers win where valid."""
    out = layers[0][0].copy()
    for img, w in layers[1:]:
        out += w[..., None] * (img - out)
    return out


def fit_scale(x, ref, wx, wr, *, percentile=FIT_PERCENTILE, clip_rounds=CLIP_ROUNDS, clip_sigma=CLIP_SIGMA):
    """ref ≈ a*x + b on green: x is the short (noisier) stack, ref the long one; wx, wr their valid ramps.

    Uses pixels unclipped in both (ramp > 0.99) and brighter in `ref` than its `percentile`: nebula, galaxy or star
    wings, wherever the signal has range. The noisy layer is the dependent variable (x = c*ref + d, then a = 1/c):
    regressing the other way, or choosing pixels by x, biases the scale by its noise (M42: 13.23 instead of 12.77;
    sparse star fields: off by 10x). Returns (a, b, pixels used).
    Raises ValueError with fewer than `MIN_FIT_PIXELS` pixels to fit.
    Limit: `ref` must be the cleaner layer, its noise small next to its signal range over the fitted pixels
    (a deeper stack). A long layer as noisy as its own signal biases the scale high (Hyades test: 23 for 12).

    Parameters
    ----------
    percentile
        0-100; lower uses more pixels (more sky, less range), the result barely changes (50-99 tested).
    clip_rounds, clip_sigma
        iterative clip of what the layers do not share: stars only the long layer shows,
        seeing differences, hot pixels. 0 rounds = a plain least-squares fit. One sigma for all levels although
        noise grows with signal (M42: 0.47 ADU on sky, 2.4 at 800-3000 ADU): a clip per level moved the scale
        < 0.5 % on four scenes, so it is kept simple.
    """
    _check.one_shape(x=x, ref=ref, wx=wx, wr=wr)
    if not (0 <= percentile < 100 and clip_rounds >= 0 and clip_sigma > 0):
        raise ValueError(f"need 0 <= percentile < 100, clip_rounds >= 0 and clip_sigma > 0; got {percentile}, {clip_rounds}, {clip_sigma}")
    g, r = x[..., 1], ref[..., 1]
    ok = (wx > _FULL_WEIGHT) & (wr > _FULL_WEIGHT)
    if ok.sum() < MIN_FIT_PIXELS:
        raise ValueError(f"too few pixels unclipped in both layers to fit the scale ({ok.sum()}, need {MIN_FIT_PIXELS})")
    sel = ok & (r > np.percentile(r[ok], percentile))
    gs, rs = g[sel][::_FIT_STRIDE], r[sel][::_FIT_STRIDE]
    for i in range(int(clip_rounds) + 1):
        if len(gs) < MIN_FIT_PIXELS:
            raise ValueError(
                f"too few pixels left to fit the scale ({len(gs)} after the percentile cut, the stride and {i} clipping "
                f"rounds, need {MIN_FIT_PIXELS}): lower `percentile` (`fit_percentile` in `merge`), or the short layer "
                "has too little unclipped signal"
            )
        if i == int(clip_rounds):
            break
        c, d = np.polyfit(rs, gs, 1)
        res = gs - (c * rs + d)
        k = np.abs(res) < clip_sigma * mad0(res)
        gs, rs = gs[k], rs[k]
    c, d = np.polyfit(rs, gs, 1)
    return 1 / c, -d / c, len(gs)


def window(cover):
    """Rectangle fully inside `cover` (a rotated layer leaves uncovered wedges): (rows, columns) slices."""
    h = cover.shape[0]
    lo, hi = (int(h * f) for f in _WINDOW_ROWS)
    xs = np.nonzero(cover[lo:hi].all(0))[0]
    ys = np.nonzero(cover[:, xs].all(1))[0] if len(xs) else xs
    if not len(ys):
        raise ValueError("no column is covered through the middle half of the rows: the layers do not overlap enough "
                         "(check their registration)")
    win = (slice(int(ys.min()), int(ys.max()) + 1), slice(int(xs.min()), int(xs.max()) + 1))
    if not cover[win].all():
        raise ValueError("no rectangle of full cover: the cover has holes")
    return win


def merge(
    layers,
    sat,
    cover=None,
    long_s=None,
    *,
    lo=RAMP_LO,
    hi=RAMP_HI,
    margin_px=MARGIN_PX,
    soften_px=SOFTEN_PX,
    fit_percentile=FIT_PERCENTILE,
    clip_rounds=CLIP_ROUNDS,
    clip_sigma=CLIP_SIGMA,
):
    """Merge exposure layers into one HDR frame, in units of the longest-integrated layer.

    layers: [(registered linear RGB, exposure s, minutes)], shortest first. sat: the long stack's saturation, in
    its units (scalar or per channel). Layers of `long_s` seconds or more (default: the longest exposure only) are
    fitted to the one with most minutes and averaged (minute-weighted); shorter ones fill its clipped areas
    through `cascade`. cover: True where all layers have data (default: non-zero in every channel in every layer;
    stricter than `rawsky.agreement` and `rawsky.stars.psf.sky`, where a pixel is no data only when all three are 0).
    lo, hi, margin_px, soften_px: see `valid_ramp`; fit_percentile, clip_rounds, clip_sigma: see `fit_scale`.
    Returns the full-frame hdr, the source map (index of the layer; len(shorts) = long) and fits[exp] = (a, b, n)
    with ref ≈ a*layer + b. Crop with `window(cover)`."""
    # Python floats, as in the original code: np.float64 scalars would promote the float32 weights to double
    if not all(isinstance(la, (tuple, list)) and len(la) == 3 for la in layers):
        raise ValueError("layers must be a list of (image, exposure s, minutes), shortest first")
    _check.one_shape(**{f"layers[{i}]": la[0] for i, la in enumerate(layers)})
    secs = [float(e) for _, e, _ in layers]
    if len(set(secs)) < len(secs):
        raise ValueError(f"two layers have the same exposure ({secs}): stack them together first")
    T = [float(m) for _, _, m in layers]
    sat = float(sat) if np.ndim(sat) == 0 else sat
    imgs = [im for im, _, _ in layers]
    if any(np.ndim(im) != 3 or np.shape(im)[2] != 3 for im in imgs):
        raise ValueError(f"layers must be RGB (H, W, 3) stacks, got shapes {[np.shape(im) for im in imgs]}")
    if cover is None:
        cover = np.logical_and.reduce([(im != 0).all(2) for im in imgs])
    long_s = max(secs) if long_s is None else long_s
    longs = [i for i in range(len(imgs)) if secs[i] >= long_s]
    shorts = sorted((i for i in range(len(imgs)) if secs[i] < long_s), key=secs.__getitem__)
    for what, group in (("long", longs), ("short", shorts)):
        if not group:
            raise ValueError(f"no {what} layer: exposures {secs} with long_s={long_s}")
    ref = max(longs, key=T.__getitem__)
    order = shorts + longs
    ramps = {i: valid_ramp(imgs[i], sat, lo, hi, margin_px=margin_px, soften_px=soften_px) * cover for i in order}
    scaled, fits = {}, {}
    for i in order:
        if i == ref:
            a, b, n = 1.0, 0.0, 0
        else:
            a, b, n = fit_scale(
                imgs[i], imgs[ref], ramps[i], ramps[ref], percentile=fit_percentile, clip_rounds=clip_rounds, clip_sigma=clip_sigma
            )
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
