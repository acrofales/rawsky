# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Residual sensor pattern of a drifting (undithered) run ("walking noise") -> corrected master dark.

Per sub: calibrated CFA - (stack warped back onto the sensor) = noise + fixed pattern; the real sky cancels.
Mean over the subs, high-passed, and shrunk by how well the odd and even subs agree. Stars, streaks and
bright nebula are never used: no data -> no correction there."""

import cv2
import numpy as np
from astropy.stats import mad_std

from . import streaks
from ._stats import mad0

# bad_mask: what never takes part
_STAR_BAND_PX = (1.5, 12)  # stars = this band-pass (Gaussian sigmas) above _STAR_SIGMA
_STAR_SIGMA = 4
_NEBULA_BLUR_PX = 8  # nebula = the stack smoothed by this, above `lev`
_BAD_GROW_PX = 15  # stars and nebula are grown by this square (7 px each side)
# sub_residual, measure, combine
_OUTLIER_SIGMA = 4  # a residual pixel beyond this is dropped (cosmic ray, star wing, satellite)
_MIN_SUBS = 15  # a pixel needs more subs than this in a half to be measured
_MIN_SUBS_STRENGTH = 60  # ... and more than this in both halves to vote on the strength k
_SHRINK_SUBS = 30  # each pixel is shrunk by n / (n + this): few subs, less trust


def stack_to_sensor(img, h_sensor_to_stack, shape, border=0.0) -> np.ndarray:
    """The stack (H, W) or (H, W, 3) resampled (linear) onto the sensor grid of one sub, `shape` = (h, w).

    h_sensor_to_stack: 3x3, sensor px -> stack px, top-down, as `siril.read_registration` returns it."""
    h, w = shape
    return cv2.warpPerspective(
        img, np.float64(h_sensor_to_stack), (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=(border,) * 4
    )


def _blur(a, sigma):
    return cv2.GaussianBlur(a, (0, 0), sigma)


def bad_mask(stack_g, lev) -> np.ndarray:
    """1 on stars and on nebula brighter than `lev`, dilated by 7 px; 0 elsewhere (float32).

    stack_g: sky-subtracted green stack; `lev` is above the sky, in the units of the stack."""
    g = np.asarray(stack_g, np.float32)
    hp = _blur(g, _STAR_BAND_PX[0]) - _blur(g, _STAR_BAND_PX[1])
    bad = (hp > _STAR_SIGMA * mad0(hp)) | (_blur(g, _NEBULA_BLUR_PX) > lev)
    return cv2.dilate(bad.astype(np.uint8), np.ones((_BAD_GROW_PX, _BAD_GROW_PX), np.uint8)).astype(np.float32)


def ok_mask(bad, h, shape, lines=None, offset=(0, 0)) -> np.ndarray:
    """True where a sub may be used: inside the stack, not under `bad` (stack grid) and not under a streak.

    h: 3x3, sensor px -> stack px; shape: the sensor's (h, w); lines, offset: see `streaks.mask`."""
    # float: an integer mask would round the interpolated edges
    ok = stack_to_sensor(np.asarray(bad, np.float32), h, shape, border=1.0) < 0.01
    if lines is not None:
        ok &= ~streaks.mask(shape, lines, offset)
    return ok


def sub_residual(cfa, bayer, stack_back, ok) -> tuple[np.ndarray, float]:
    """One calibrated sub minus the stack: (residual float32, noise). 0 = not used (not `ok`, or a 4 sigma outlier).

    cfa: (h, w); bayer: 2x2 channel of each site, 0 = R, 1 = G (both), 2 = B; stack_back: (h, w, 3), the stack
    from `stack_to_sensor`, at the scale of this sub (undo any transparency scaling). Each Bayer site is centred on its own median; noise is the mean of the four sigmas
    (NaN, with a warning, if a site has no usable pixel; the residual there is 0)."""
    r, ok, noise = np.array(cfa, np.float32), np.array(ok, bool), []
    for y in range(2):
        for x in range(2):
            q, k = r[y::2, x::2], ok[y::2, x::2]  # views: changed in place
            q -= stack_back[y::2, x::2, bayer[y][x]]
            q -= np.median(q[k][::5])
            e = mad_std(q[k][::5])  # centred first, as frozen
            k &= np.abs(q) < _OUTLIER_SIGMA * e
            q[~k] = 0
            noise.append(e)
    return r, float(np.mean(noise))


def accumulate(residuals) -> tuple[np.ndarray, np.ndarray]:
    """Sums N and counts D, float32 (2, h, w), over the even [0] and odd [1] subs.

    residuals: iterable of (index, residual), residual 0 = not used; a generator keeps one sub in memory.
    index: the sub's position in time order (0, 1, 2, ...), so that both halves are filled alike."""
    N = D = None
    for i, r in residuals:
        if N is None:
            N, D = np.zeros((2, *r.shape), np.float32), np.zeros((2, *r.shape), np.float32)
        N[i % 2] += r
        D[i % 2] += r != 0
    if N is None:
        raise ValueError("no residuals")
    return N, D


def measure(N, D, hp=12.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Mean residual of the even (A) and odd (B) subs, high-passed, and their counts na, nb.

    hp: sigma of the high-pass in same-colour pixels (12 = 24 sensor px). 0 where 15 subs or fewer contribute."""
    P = []
    for n, d in zip(N, D):
        p = np.where(d > 0, n / np.maximum(d, 1), 0).astype(np.float32)
        for y in range(2):
            for x in range(2):
                a, w = p[y::2, x::2], (d[y::2, x::2] > _MIN_SUBS).astype(np.float32)
                p[y::2, x::2] = np.where(w > 0, a - _blur(a * w, hp) / np.maximum(_blur(w, hp), 0.05), 0)
        P.append(p)
    return P[0], P[1], np.array(D[0], np.float32), np.array(D[1], np.float32)


def combine(A, B, na, nb) -> tuple[np.ndarray, float]:
    """Pattern to add to the dark, and its strength k: the part of the mean that the odd and even subs share.

    k comes from the pixels with more than 60 subs in both halves; each pixel is also shrunk by n / (n + 30).
    Without such pixels, or with nothing measured, the pattern is 0 and k = 0.
    k near 0 or negative means the halves share no pattern: do not apply the result."""
    ok = (na > _MIN_SUBS_STRENGTH) & (nb > _MIN_SUBS_STRENGTH)
    tot = (A * na + B * nb) / np.maximum(na + nb, 1)
    if not tot[ok].any():
        return np.zeros_like(tot), 0.0
    k = np.mean(A[ok] * B[ok]) / np.mean(tot[ok] ** 2)
    return tot * k * ((na + nb) / (na + nb + _SHRINK_SUBS)), float(k)


def corrected_dark(dark, pattern, flat=None) -> np.ndarray:
    """Master dark (float32) that also takes out `pattern`, as measured on subs divided by `flat`.

    flat: normalised as Siril applies it: divided by the mean of its centre third, per Bayer site with
    -equalize_cfa (a raw master flat would scale the pattern by its mean). dark and pattern must be in the same units. Without `flat`, the pattern is added as it
    is: for subs that were not flat-fielded."""
    return (dark + (pattern if flat is None else pattern * flat)).astype(np.float32)
