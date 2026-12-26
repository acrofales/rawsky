# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Residual sensor pattern of a drifting (undithered) run ("walking noise") -> corrected master dark.

Per sub: calibrated CFA - (stack warped back onto the sensor) = noise + fixed pattern; the real sky cancels.
Mean over the subs, high-passed, and shrunk by how well the odd and even subs agree. Stars, streaks and
bright nebula are never used: no data -> no correction there.

Where it fails: too few subs per half (`MIN_SUBS`) leaves a pixel uncorrected; when the odd and even subs share no
pattern, `combine`'s k is near 0 or negative and the result should not be applied. Under stars, streaks and bright
nebula nothing is measured, so nothing is corrected there.

Masks: `bad_mask` is float, 1 = left out (stars, nebula), on the stack's grid; `ok_mask` is bool, True = used, on
the sensor's grid. Streak lines are in sensor px (`rawsky.streaks`).

Usage
-----
The steps in order, with Siril's registration (sensor px -> stack px) and the stack's green sky-subtracted:

>>> H = siril.read_registration("db_pp_light_.seq", rebase=True)  # the debayered subs' registration: sensor px
>>> bad = pattern.bad_mask(stack[..., 1] - sky, lev=0.02)
>>> bayer = siril.read_fits(f"pp_{names[0]}.fit")[1]["BAYERPAT"]  # name: "light_00001"; calibrated CFA, same pixels
>>> def residuals():
...     for i, name in enumerate(names):  # time order
...         cfa = siril.read_fits(f"pp_{name}.fit")[0]
...         back = pattern.stack_to_sensor(stack, H[i], cfa.shape)
...         ok = pattern.ok_mask(bad, H[i], cfa.shape, streaks.read_sidecar(f"{name}.streaks.txt"))
...         yield i, pattern.sub_residual(cfa, bayer, back, ok)[0]
>>> A, B, na, nb = pattern.measure(*pattern.accumulate(residuals()))
>>> fix, k = pattern.combine(A, B, na, nb)  # k near 0 or below: no shared pattern, do not apply
>>> siril.write_fits("master_dark_fixed.fit", pattern.corrected_dark(dark, fix, flat), bayer=bayer)

Then calibrate the lights again with the corrected dark and stack.
"""

import cv2
import numpy as np
from astropy.stats import mad_std

from . import _check, streaks
from ._stats import mad0
from .debayer import BayerPattern

# Defaults of the keyword parameters below (the values the M42 finals were made with); see each function.
STAR_BAND_PX = (1.5, 12.0)
STAR_SIGMA = 4.0
NEBULA_BLUR_PX = 8.0
GROW_PX = 15
OUTLIER_SIGMA = 4.0
HP_PX = 12.0
MIN_SUBS = 15
MIN_SUBS_STRENGTH = 15  # the original code used 60; see combine
SHRINK_SUBS = 30
_NOT_BAD = 0.01
"""`ok_mask`: a sensor pixel is used where the bad mask, resampled from the stack, is below this: a pixel with 1 % or
more of a bad stack pixel in it is left out. Taken from the original code; not measured."""
_STRIDE = 5
"""`sub_residual` measures a plane's median and noise on every 5th usable pixel, for speed (as in the original code).
A Bayer plane of a 24 Mpx sensor still gives ~1.2 M samples: sampling error near 0.1 % (about 1 / sqrt(n))."""
_MIN_BLUR_WEIGHT = 0.05
"""`measure`'s high-pass divides by the blurred weight, floored here so it stays finite at the edge of the counted
area. Taken from the original code; not measured (`agreement` floors its own at 1e-6, see `measure`)."""


def stack_to_sensor(img, h_sensor_to_stack, shape, border=0.0) -> np.ndarray:
    """The stack (H, W) or (H, W, 3) resampled (linear) onto the sensor grid of one sub, `shape` = (h, w).

    h_sensor_to_stack: 3x3, sensor px -> stack px, top-down, as `siril.read_registration` returns it."""
    _check.matrix3("h_sensor_to_stack", h_sensor_to_stack)
    h, w = shape
    return cv2.warpPerspective(
        img, np.float64(h_sensor_to_stack), (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=(border,) * 4
    )


def _blur(a, sigma):
    return cv2.GaussianBlur(a, (0, 0), sigma)


def bad_mask(
    stack_g, lev, *, star_band_px=STAR_BAND_PX, star_sigma=STAR_SIGMA, nebula_blur_px=NEBULA_BLUR_PX, grow_px=GROW_PX
) -> np.ndarray:
    """1 where the stack has stars or nebula brighter than `lev`, grown by grow_px; 0 elsewhere (float32).

    Those areas never cancel exactly between a sub and the stack (seeing, focus, transparency), so they are left
    out of the measurement. The pattern is not corrected there; the stars and nebula hide it anyway.

    Parameters
    ----------
    stack_g
        sky-subtracted green stack.
    lev
        nebula level above the sky, in the units of the stack.
    star_band_px
        (fine, coarse) Gaussian sigmas of the band-pass that finds stars; fine ~ a star's sigma
        (HFR 2-3 px), coarse removes nebula and gradients. Scale both with the star size.
    star_sigma
        a star is band-passed light above this many times the band-pass's noise (robust, around 0).
    nebula_blur_px
        Gaussian sigma of the smoothing before comparing with `lev` (noise must not cross it).
    grow_px
        side of the square the masked areas are grown by (odd; 15 = 7 px each side): star wings and seeing.
    """
    _check.plane("stack_g", stack_g)
    lo, hi = star_band_px
    if not (0 < lo < hi and star_sigma > 0 and nebula_blur_px > 0 and int(grow_px) == grow_px and grow_px >= 1 and grow_px % 2):
        raise ValueError(
            f"need 0 < star_band_px[0] < star_band_px[1], star_sigma > 0, nebula_blur_px > 0 and an odd grow_px >= 1; "
            f"got {star_band_px}, {star_sigma}, {nebula_blur_px}, {grow_px}"
        )
    g = np.asarray(stack_g, np.float32)
    hp = _blur(g, lo) - _blur(g, hi)
    bad = (hp > star_sigma * mad0(hp)) | (_blur(g, nebula_blur_px) > lev)
    return cv2.dilate(bad.astype(np.uint8), np.ones((int(grow_px),) * 2, np.uint8)).astype(np.float32)


def ok_mask(bad, h, shape, lines=None, offset=(0, 0)) -> np.ndarray:
    """True where a sub may be used: inside the stack, not under `bad` (stack grid) and not under a streak.

    Parameters
    ----------
    h
        3x3, sensor px -> stack px.
    shape
        The sensor's (h, w).
    lines, offset
        See `streaks.mask`.
    """
    # float: an integer mask would round the interpolated edges
    _check.plane("bad", bad)
    ok = stack_to_sensor(np.asarray(bad, np.float32), h, shape, border=1.0) < _NOT_BAD
    if lines is not None:
        ok &= ~streaks.mask(shape, lines, offset)
    return ok


def sub_residual(cfa, bayer, stack_back, ok, *, outlier_sigma=OUTLIER_SIGMA) -> tuple[np.ndarray, float]:
    """One calibrated sub minus the stack: (residual float32, noise). 0 = not used (not `ok`, or an outlier).

    outlier_sigma: a pixel further than this many sigma from its site's median is dropped: cosmic rays, hot pixels
    the dark missed, satellites the streak masks missed. The pattern is a fraction of the noise, so it never gets there.

    cfa: (h, w); bayer: a `rawsky.debayer.BayerPattern` (or the header's BAYERPAT), or the 2x2 channel of each
    site, 0 = R, 1 = G (both), 2 = B; stack_back: (h, w, 3), the stack
    from `stack_to_sensor`, at the scale of this sub (undo any transparency scaling). Each Bayer site is centred on its own median; noise is the mean of the four sigmas
    (NaN, with a warning, if a site has no usable pixel; the residual there is 0)."""
    _check.plane("cfa", cfa)
    _check.one_shape(cfa=cfa, stack_back=stack_back, ok=ok)
    if not outlier_sigma > 0:
        raise ValueError(f"outlier_sigma must be > 0, got {outlier_sigma}")
    if isinstance(bayer, str):
        p = BayerPattern(bayer)
        bayer = [["RGB".index(c) for c in p[:2]], ["RGB".index(c) for c in p[2:]]]
    r, ok, noise = np.array(cfa, np.float32), np.array(ok, bool), []
    for y in range(2):
        for x in range(2):
            q, k = r[y::2, x::2], ok[y::2, x::2]  # views: changed in place
            q -= stack_back[y::2, x::2, bayer[y][x]]
            q -= np.median(q[k][::_STRIDE])
            e = mad_std(q[k][::_STRIDE])  # centred first, as in the original code
            k &= np.abs(q) < outlier_sigma * e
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


def measure(N, D, hp=HP_PX, *, min_subs=MIN_SUBS) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Mean residual of the even (A) and odd (B) subs, high-passed, and their counts na, nb.


    The high-pass is a weighted blur, blur(a w) / blur(w), as in `rawsky.agreement`, but not the same one: here the
    image edge is reflected (OpenCV's default) where agreement counts off-frame pixels as missing, and the weight is
    floored at 0.05 where agreement uses 1e-6. On N(0, 1) noise with 70 % of the weight 1 and sigma 12 they agree to
    1e-4 from 40 px in and differ by more than 0.01 near the edge (tested), so this one is kept as it is.

    Parameters
    ----------
    hp
        Gaussian sigma of the high-pass, in same-colour pixels (12 = 24 sensor px). Walking noise is fine grain;
        what is larger (gradients, flat errors, amp glow left by the dark) is not this module's to correct.
    min_subs
        a pixel with this many subs or fewer in a half is 0 (not measured): its mean is mostly noise.
    """
    if not (hp > 0 and min_subs >= 0):
        raise ValueError(f"need hp > 0 and min_subs >= 0, got hp={hp}, min_subs={min_subs}")
    P = []
    for n, d in zip(N, D):
        p = np.where(d > 0, n / np.maximum(d, 1), 0).astype(np.float32)
        for y in range(2):
            for x in range(2):
                a, w = p[y::2, x::2], (d[y::2, x::2] > min_subs).astype(np.float32)
                p[y::2, x::2] = np.where(w > 0, a - _blur(a * w, hp) / np.maximum(_blur(w, hp), _MIN_BLUR_WEIGHT), 0)
        P.append(p)
    return P[0], P[1], np.array(D[0], np.float32), np.array(D[1], np.float32)


def combine(A, B, na, nb, *, min_subs_strength=MIN_SUBS_STRENGTH, shrink_subs=SHRINK_SUBS) -> tuple[np.ndarray, float]:
    """Pattern to add to the dark, and its strength k: the part of the mean that the odd and even subs share.

    k = mean(A * B) / mean(mean ** 2): the noise of the two halves is independent and drops out of A * B, so k is
    the share of the measured mean that is real pattern (1 = all of it). Each pixel is then also shrunk by
    n / (n + shrink_subs), n = its subs in both halves: fewer subs, noisier mean, less trust.
    k near 0 or negative means the halves share no pattern: do not apply the result.

    Parameters
    ----------
    min_subs_strength
        k is measured on pixels with more than this many subs in each half. Without such pixels,
        or with nothing measured, the pattern is 0 and k = 0. k is one number averaged over the whole sensor, so it
        needs few subs per pixel: 15 recovers a pattern from 40-80 subs where the original 60 returned nothing (a run
        needed over 120 subs), adds almost nothing where there is no pattern (k comes out <= 0), and moved k on the
        192-sub M42 run by 1 % (0.863 -> 0.853), in simulation.
    shrink_subs
        0 = no shrink per pixel.
    """
    _check.one_shape(A=A, B=B, na=na, nb=nb)
    if not (min_subs_strength >= 0 and shrink_subs >= 0):
        raise ValueError(f"need min_subs_strength >= 0 and shrink_subs >= 0, got {min_subs_strength}, {shrink_subs}")
    ok = (na > min_subs_strength) & (nb > min_subs_strength)
    tot = (A * na + B * nb) / np.maximum(na + nb, 1)
    if not tot[ok].any():
        return np.zeros_like(tot), 0.0
    k = np.mean(A[ok] * B[ok]) / np.mean(tot[ok] ** 2)
    n = na + nb
    return tot * k * (n / np.maximum(n + shrink_subs, 1)), float(k)  # n = 0: tot is 0 there


def corrected_dark(dark, pattern, flat=None) -> np.ndarray:
    """Master dark (float32) that also takes out `pattern`, as measured on subs divided by `flat`.

    dark and pattern must be in the same units. Without `flat`, the pattern is added as it is: for subs that were
    not flat-fielded.

    Parameters
    ----------
    flat
        normalised as Siril applies it: divided by the mean of its centre third, per Bayer site with
        -equalize_cfa (a raw master flat would scale the pattern by its mean).
    """
    _check.plane("dark", dark)
    _check.one_shape(dark=dark, pattern=pattern, **({} if flat is None else {"flat": flat}))
    return (dark + (pattern if flat is None else pattern * flat)).astype(np.float32)
