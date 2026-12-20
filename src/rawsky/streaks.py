# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Satellite-streak sidecars, masks and the matched-filter finder."""

import os

import cv2
import numpy as np
from astropy.stats import mad_std


def read_sidecar(path) -> np.ndarray:
    """Rows x0 y0 x1 y1 half_width (sensor px, top-down); (0, 5) if missing or empty."""
    if not os.path.exists(path) or not os.path.getsize(path):
        return np.zeros((0, 5))
    return np.loadtxt(path, ndmin=2)


def _rows(lines):
    """(n, 5) rows from sidecar lines or from `find`, whose 6th column (SNR) is dropped."""
    a = np.asarray(lines, np.float64)
    if a.size == 0:
        return np.zeros((0, 5))
    if a.ndim != 2 or a.shape[1] not in (5, 6):
        raise ValueError(f"lines must be rows of x0 y0 x1 y1 half_width [snr], got shape {a.shape}")
    return a[:, :5]


def write_sidecar(path, lines) -> None:
    """Write rows x0 y0 x1 y1 half_width, 0.1 px; the output of `find` can be passed as it is."""
    np.savetxt(path, _rows(lines), fmt="%.1f")


def mask(shape, lines, offset=(0, 0)) -> np.ndarray:
    """True under the streaks. Lines are x0 y0 x1 y1 half_width (or rows of `find`); offset (x0, y0) is subtracted from the endpoints."""
    m = np.zeros(shape, np.uint8)
    ox, oy = offset
    for x0, y0, x1, y1, hw in _rows(lines):
        cv2.line(m, (round(x0 - ox), round(y0 - oy)), (round(x1 - ox), round(y1 - oy)), 1, 2 * round(hw) + 1)
    return m.astype(bool)


def apply_zero(img, lines, offset=(0, 0)) -> np.ndarray:
    """Copy of img with the streak pixels set to 0."""
    out = np.array(img)
    out[mask(out.shape[:2], lines, offset)] = 0
    return out


_FAN = np.arange(-9, 9.1, 1.5)  # deg off east-west: inclined geosynchronous orbits cross at a slant


def _mad0(x, axis=None):
    """Robust sigma from the median of |x|, uncentred, as frozen."""
    return 1.4826 * np.median(np.abs(x), axis)


def _find_once(r, ew_deg, length_px, z, fan, width):
    """r: residual image (0 = ignore). Returns rows x0 y0 x1 y1 half_width snr in r's pixels. Works at half resolution."""
    q = cv2.resize(r, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    h, w = q.shape
    half = length_px / 2
    q = cv2.GaussianBlur(q, (0, 0), width / 2.355 / 2) - cv2.GaussianBlur(q, (0, 0), 6)
    D = int(np.hypot(w, h)) + 2
    cand = []
    for a in ew_deg + fan:
        A = cv2.getRotationMatrix2D((w / 2, h / 2), -a, 1)
        A[:, 2] += [D / 2 - w / 2, D / 2 - h / 2]
        k = int(half) | 1
        t = cv2.blur(cv2.warpAffine(q, A, (D, D)), (k, 1))
        s = _mad0(t[t != 0])
        t /= s
        Ai = cv2.invertAffineTransform(A)
        ys, xs = np.nonzero((t == cv2.dilate(t, np.ones((5, 41), np.uint8))) & (t > z))
        u = np.radians(a)
        d = np.array([np.cos(u), -np.sin(u)]) * half  # image-frame direction of this angle (y down)
        for y, x in zip(ys, xs):
            c = Ai @ [x, y, 1]
            cand.append((t[y, x], *c, *d))
    out = []
    for s, x, y, dx, dy in sorted(cand, reverse=True):  # strongest first; drop others lying along an accepted streak
        n = np.hypot(dx, dy)
        if any(
            abs((x - X) * DY - (y - Y) * DX) / n < 25 and abs((x - X) * DX + (y - Y) * DY) / n < 1.1 * half
            for X, Y, DX, DY, _ in out
        ):
            continue
        out.append((x, y, dx, dy, s))
    f = 0.5 + 12 / length_px  # half length + 12 px each end
    return np.array(
        [[2 * (x - f * dx), 2 * (y - f * dy), 2 * (x + f * dx), 2 * (y + f * dy), min(6 + s / 15, 14), s] for x, y, dx, dy, s in out]
    ).reshape(-1, 6)


def find(residual, ew_deg, length_px, z=6.0, fan=_FAN, width=4.5, rounds=6) -> np.ndarray:
    """Matched-filter streak finder; rows x0 y0 x1 y1 half_width snr in residual's pixels.

    Strongest streaks first, then mask them and look again: a bright streak's filter wings must not become detections.
    """
    r, out = residual.copy(), []
    for _ in range(rounds):
        S = _find_once(r, ew_deg, length_px, z, fan, width)
        if not len(S):
            break
        for x0, y0, x1, y1, hw, _ in S:
            cv2.line(r, (round(x0), round(y0)), (round(x1), round(y1)), 0, 2 * round(hw) + 1)
        out.append(S)
    return np.vstack(out) if out else np.zeros((0, 6))


def residual(sub_g, ref_g, bright) -> np.ndarray:
    """(sub - reference) in units of local noise, clipped to +-4; 0 where either image is 0 (dilated) or `bright`."""
    d = sub_g - ref_g
    bad = (ref_g == 0) | (sub_g == 0)
    d -= np.median(d[~bad][::7])
    d /= mad_std(d[~bad][::7])  # centred first, as frozen
    B = 16  # local noise: photon noise of the nebula is above the sky's
    h, w = d.shape[0] // B, d.shape[1] // B
    blocks = d[: h * B, : w * B].reshape(h, B, w, B).swapaxes(1, 2).reshape(h, w, -1)
    n = _mad0(blocks, -1).astype(np.float32)
    d = np.clip(d / np.maximum(cv2.resize(cv2.medianBlur(n, 5), d.shape[::-1]), 1), -4, 4)
    d[bright | cv2.dilate(bad.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)] = 0
    return d.astype(np.float32)


def ew_angle(wcs, shape) -> float:
    """East-west direction in degrees, in top-down pixels, from the solved (FITS, bottom-up) WCS; shape = (H, W)."""
    H, W = shape
    c = wcs.pixel_to_world_values(W / 2, H / 2)
    e = np.array(wcs.all_world2pix([[c[0] - 0.5, c[1]], [c[0] + 0.5, c[1]]], 0))
    e[:, 1] = H - 1 - e[:, 1]
    d = e[0] - e[1]
    return float(np.degrees(np.arctan2(-d[1], d[0])))
