# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Find faint geostationary-satellite streaks in tracked subs, save them as sidecars, and mask them for Siril.

Which streaks: satellites in geostationary or geosynchronous orbit stand still above the Earth, so in a sub that
tracks the stars they drift east-west at the sidereal rate. Every such streak in a sub has nearly the same
direction and the same length (`geo_length_px`). Near the celestial equator (M42, the Clarke belt at dec ~ -6
from mid-northern latitudes) a 20 s sub holds a dozen of them, most too faint to see in the sub and too faint for
the stacker's sigma clip, yet they add up to visible lines in a deep stack.

How: `residual` subtracts the stack from the registered sub and scales it to local noise, so the sky cancels and
only what changes between subs is left. `find` is a matched filter on that residual: it averages along lines of
the known length, at angles within `tilt_deg` of east-west, and keeps the peaks above `z` sigma. Knowing direction
and length is what makes it sensitive: on 24 M42 subs, at the default z 6, it found fake streaks of 0.7x the pixel
noise 65 % of the time and all of those at 1x (88 % at 0.7x with z 5.5).

What it is not for: trails that cross the frame at any angle (low-orbit satellites, aircraft). Bright ones are
removed by Siril's rejection; for faint ones use acstools.findsat_mrt (Median Radon Transform, STScI). The two
are complementary: on the same 24 subs findsat_mrt found none of the 123 short streaks this module found, and it
needs a trail of about half the frame width before it sees one.

Where it fails: a wrong `length_px` (pixel scale or exposure) or `ew_deg` (a large registration rotation left out,
below) makes the filter miss the streaks; trails at other angles are not looked for (above).

Sidecars are plain text, one streak per row: x0 y0 x1 y1 half_width, in the sub's sensor pixels (top-down, as
`rawsky.siril.read_fits` gives the calibrated sub): the frame `apply_zero` masks before Siril registers, and the frame
`rawsky.pattern.ok_mask` takes. Find them there: `residual` of the sub against the stack warped back onto it
(`rawsky.pattern.stack_to_sensor`). To draw them on the stack, map both ends with the sub's registration matrix
(``siril.read_registration``, sensor px -> stack px); the half width stays.

Usage
-----
>>> back = pattern.stack_to_sensor(stack[..., 1], h, sub.shape[:2])  # h: siril.read_registration, sensor -> stack
>>> lines = streaks.find(streaks.residual(sub[..., 1], back, back > 0.1),
...                      ew_deg=streaks.ew_angle(stack_header, stack.shape[:2]),
...                      length_px=streaks.geo_length_px(20, 1.9, -5.4))
>>> streaks.write_sidecar("light_00001.streaks.txt", lines)
>>> siril.write_fits("m_db_pp_light_00001.fit", streaks.apply_zero(sub, lines), header, expect_zeros=True)

`ew_angle` is east-west on the stack; on a sub Siril registered with a large rotation (other than a meridian
flip's 180 degrees, which leaves east-west a line), add that rotation.
"""

import os

import astropy.units as u
import cv2
import numpy as np
from astropy.stats import mad_std

from . import _check
from ._stats import mad0

# residual
_NOISE_BLOCK_PX = 16  # local noise is measured in blocks this size: a nebula's photon noise is above the sky's
_CLIP_SIGMA = 4  # the residual is clipped here, so a leftover star cannot pass as a streak
_STRIDE = 7  # residual's median and noise from every 7th pixel, for speed (as in the original code): ~3 M samples of
# a 24 Mpx frame, sampling error near 0.05 % (about 1 / sqrt(n))
_NOISE_SMOOTH_BLOCKS = 5  # the block noise map is median-smoothed over this many blocks (odd, as cv2.medianBlur needs)
_NO_DATA_GROW_PX = 9  # no-data areas (zeros in the sub or the stack) are grown by this square: their edges are unreliable
# find (half-resolution pixels, where noted)
_PEAK_ACROSS_PX, _PEAK_ALONG_PX = 5, 41  # a filter peak must be the highest in this window (half resolution)
_SAME_LINE_PX, _SAME_LINE_LENGTH = 25, 1.1  # a weaker peak this close to an accepted streak's line (half resolution),
#                                             within its length x this, is the same streak
_EDGE_TOLERANCE_PX = 0.5  # a filter line counts as lying on data with at most this much of it (px) on no data:
#                            a judgement call (half a pixel, below one sample), not a measured value
_HALF_WIDTH_SNR_STEP = 15  # the mask half width grows by 1 px per this much snr, from half_width_px[0]. Checked on
# the 1031 masks of a 192-sub M42 night: of 683 clear streak pieces one is half outside its mask, 0.05 % of all
# streak light is left unmasked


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


def geo_length_px(exposure_s, pixel_scale_arcsec, dec_deg) -> float:
    """Length in pixels of a geostationary satellite's streak in a tracked sub: sidereal rate x cos(dec) x time / scale.

    dec_deg is the declination of the field (geostationary satellites seen from mid-northern latitudes sit near
    dec -6, so fields there are where they show). M42 at 1.896 "/px: 7.9 px/s, as measured on its streaks.
    """
    sidereal = (360 * u.deg / u.sday).to_value(u.arcsec / u.s)  # 15.041 "/s, how fast the sky turns
    return sidereal * np.cos(np.radians(dec_deg)) * exposure_s / pixel_scale_arcsec


def _find_once(r, ew_deg, length_px, z, angles, width_px, background_px, pad_px, half_width_px):
    """One pass of `find` (same arguments; angles in degrees off east-west). Works at half resolution, for speed."""
    q = cv2.resize(r, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    h, w = q.shape
    half = length_px / 2
    data = (q != 0).astype(np.float32)
    q = cv2.GaussianBlur(q, (0, 0), width_px / 2.355 / 2) - cv2.GaussianBlur(q, (0, 0), background_px / 2)  # band-pass; /2: half resolution
    D = int(np.hypot(w, h)) + 2
    cand = []
    for a in ew_deg + angles:
        A = cv2.getRotationMatrix2D((w / 2, h / 2), -a, 1)
        A[:, 2] += [D / 2 - w / 2, D / 2 - h / 2]
        k = int(half) | 1
        t = cv2.blur(cv2.warpAffine(q, A, (D, D)), (k, 1))
        # noise from pixels whose filter line lies on data: where it runs off the frame or into a no-data area, the
        # filter averages in zeros and reads low, which shrinks the noise and turns noise into "streaks"
        full = cv2.blur(cv2.warpAffine(data, A, (D, D)), (k, 1)) > 1 - _EDGE_TOLERANCE_PX / k
        # no line wholly on data (a frame mostly masked): the older estimate, which reads the noise low, so more false streaks
        s = mad0(t[full]) if full.any() else mad0(t[t != 0])
        t /= s
        Ai = cv2.invertAffineTransform(A)
        ys, xs = np.nonzero((t == cv2.dilate(t, np.ones((_PEAK_ACROSS_PX, _PEAK_ALONG_PX), np.uint8))) & (t > z))
        u = np.radians(a)
        d = np.array([np.cos(u), -np.sin(u)]) * half  # image-frame direction of this angle (y down)
        for y, x in zip(ys, xs):
            c = Ai @ [x, y, 1]
            cand.append((t[y, x], *c, *d))
    out = []
    # strongest first; drop weaker peaks lying on an accepted streak: one streak peaks at several neighbouring angles
    for s, x, y, dx, dy in sorted(cand, reverse=True):
        n = np.hypot(dx, dy)
        if any(
            abs((x - X) * DY - (y - Y) * DX) / n < _SAME_LINE_PX and abs((x - X) * DX + (y - Y) * DY) / n < _SAME_LINE_LENGTH * half
            for X, Y, DX, DY, _ in out
        ):
            continue
        out.append((x, y, dx, dy, s))
    f = 0.5 + pad_px / length_px  # half length + pad_px each end
    lo, hi = half_width_px
    return np.array(
        [[2 * (x - f * dx), 2 * (y - f * dy), 2 * (x + f * dx), 2 * (y + f * dy), min(lo + s / _HALF_WIDTH_SNR_STEP, hi), s] for x, y, dx, dy, s in out]
    ).reshape(-1, 6)


def find(
    residual,
    ew_deg,
    length_px,
    z=6.0,
    *,
    tilt_deg=9.0,
    tilt_step_deg=1.5,
    width_px=4.5,
    background_px=12.0,
    rounds=6,
    pad_px=12.0,
    half_width_px=(6.0, 14.0),
) -> np.ndarray:
    """Find streaks of a known length near east-west; rows x0 y0 x1 y1 half_width snr, in residual's pixels.

    The rows go straight into `write_sidecar`, `mask` and `apply_zero`. Strongest streaks first; each round masks
    what it found and looks again, so a bright streak's filter wings do not become detections.

    The defaults were set on the M42 subs (G9, 62 mm f/6 refractor, 1.896 "/px); z is chosen below.

    Parameters
    ----------
    residual
        `residual` of a registered sub (noise units; 0 = no data).
    ew_deg
        direction of east-west in residual's pixels, degrees counter-clockwise from +x (`ew_angle`).
    length_px
        streak length, `geo_length_px` (the filter length; a wrong value costs sensitivity).
    z
        detection threshold in sigma of the filtered image. On 24 M42 subs (10 Dec 2026, 20 s), searching where no
        geostationary streak runs gave false streaks per sub of 7.0 at z 5, 2.1 at 5.5, 0.50 at 6, 0.29 at 6.5 and
        0.17 at 7 (1.1 and 0.42 at z 6 and 7 with tilt_deg 18); fake streaks of 0.7x the pixel noise were found 98,
        88 and 65 % of the time at z 5, 5.5 and 6, those of 1x always. A false streak only blanks ~0.004 % of a sub;
        a missed one leaves a line in the stack. An earlier noise estimate, which also counted filter lines running
        off the frame or into no-data areas, read snr 3-4 % high on a full G9 frame (12-17 % on a 1200 px crop, and
        about 45 false streaks a sub with a third of a crop masked): z 6 then behaved as z 5.5 does now.
        z stays 6 (the author's choice, Dec 2026): a quarter of z 5.5's false streaks, for finding 65 instead of
        88 % of the faintest (0.7x) ones. Lower it for a deep stack near the celestial equator, where those add up.
    tilt_deg, tilt_step_deg
        angles searched, ew_deg +- tilt_deg in steps of tilt_step_deg. A geosynchronous
        satellite in an inclined orbit also drifts north-south and crosses at about its inclination in degrees;
        9 covers most. Measured on the full-frame M42 runs (10 and 12 Dec 2026): streaks within one sub, which share
        its rotation, sit up to 7.5 deg from that sub's median (90th percentile), while the subs' rotation drifted
        by under 1.5 deg over each night, so the range is used by the satellites, not by registration rotation. The filter still catches a streak a few degrees past the range (on the self-test image:
        12 deg off found whole at tilt_deg 9, 14 deg in pieces, 17 deg missed). The step must stay well inside that
        reach; 1.5 is safe for streaks over ~100 px. Widening the range adds false detections (see z).
    width_px
        full width at half maximum of a streak (about the stars' FWHM).
    background_px
        scale subtracted before filtering (Gaussian sigma, px): removes nebula and gradients left in
        the residual. Keep it a few times width_px.
    rounds
        maximum find-and-mask passes.
    pad_px
        added to each end of a streak's mask line (endpoints of a faint streak are uncertain).
    half_width_px
        (min, max) mask half width; it grows from min by snr / 15 (_HALF_WIDTH_SNR_STEP), because bright streaks have wider wings.
    """
    _check.plane("residual", residual)
    lo, hi = half_width_px
    if not (tilt_deg >= 0 and tilt_step_deg > 0 and width_px > 0 and background_px > width_px and rounds >= 1 and length_px > 0 and 0 < lo <= hi):
        raise ValueError(
            "need tilt_deg >= 0, tilt_step_deg > 0, width_px > 0, background_px > width_px, rounds >= 1, length_px > 0, "
            f"0 < half_width_px[0] <= half_width_px[1]; got tilt_deg={tilt_deg}, tilt_step_deg={tilt_step_deg}, width_px={width_px}, "
            f"background_px={background_px}, rounds={rounds}, length_px={length_px}, half_width_px={half_width_px}"
        )
    n = int(np.floor(tilt_deg / tilt_step_deg + 1e-9))
    angles = np.arange(-n, n + 1) * tilt_step_deg
    r, out = residual.copy(), []
    for _ in range(rounds):
        S = _find_once(r, ew_deg, length_px, z, angles, width_px, background_px, pad_px, half_width_px)
        if not len(S):
            break
        for x0, y0, x1, y1, hw, _ in S:
            cv2.line(r, (round(x0), round(y0)), (round(x1), round(y1)), 0, 2 * round(hw) + 1)
        out.append(S)
    return np.vstack(out) if out else np.zeros((0, 6))


def residual(sub_g, ref_g, bright) -> np.ndarray:
    """(sub - reference) in units of local noise, clipped to +-4; 0 where either image is 0 (dilated) or `bright`.

    sub_g, ref_g: one channel (green) of the registered sub and of the stack, same frame. bright: True on stars and
    bright nebula, which never cancel exactly. Local noise is measured in 16 x 16 px blocks and smoothed, because
    a nebula's photon noise is higher than the sky's. Clipping keeps a residual star from passing as a streak.
    """
    _check.one_shape(sub_g=sub_g, ref_g=ref_g, bright=bright)
    d = sub_g - ref_g
    bad = (ref_g == 0) | (sub_g == 0)
    d -= np.median(d[~bad][::_STRIDE])
    d /= mad_std(d[~bad][::_STRIDE])  # centred first, as in the original code
    B = _NOISE_BLOCK_PX
    h, w = d.shape[0] // B, d.shape[1] // B
    blocks = d[: h * B, : w * B].reshape(h, B, w, B).swapaxes(1, 2).reshape(h, w, -1)
    n = mad0(blocks, -1).astype(np.float32)
    d = np.clip(d / np.maximum(cv2.resize(cv2.medianBlur(n, _NOISE_SMOOTH_BLOCKS), d.shape[::-1]), 1), -_CLIP_SIGMA, _CLIP_SIGMA)
    d[bright | cv2.dilate(bad.astype(np.uint8), np.ones((_NO_DATA_GROW_PX, _NO_DATA_GROW_PX), np.uint8)).astype(bool)] = 0
    return d.astype(np.float32)


def ew_angle(header, shape) -> float:
    """East-west direction in degrees, in the pixels of the `read_fits` array, from the plate solution in its header
    (`rawsky.siril.read_fits`); shape = (H, W). Rows are turned over as `read_fits` turned them."""
    from .siril import flipped, plate_solution

    H, W = shape
    wcs = plate_solution(header)
    c = wcs.pixel_to_world_values(W / 2, H / 2)
    e = np.array(wcs.all_world2pix([[c[0] - 0.5, c[1]], [c[0] + 0.5, c[1]]], 0))
    if flipped(header):
        e[:, 1] = H - 1 - e[:, 1]
    d = e[0] - e[1]
    return float(np.degrees(np.arctan2(-d[1], d[0])))
