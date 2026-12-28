# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import numpy as np
import pytest

from rawsky import streaks

# x0 y0 x1 y1 half_width
TOY_LINES = np.array(
    [[10.4, 12.6, 60.2, 20.5, 6.4], [-5.3, 50.2, 30.7, 41.1, 2.5], [40.0, 30.0, 79.0, 59.0, 3.0]]
)


def test_sidecar_roundtrip(tmp_path):
    p = tmp_path / "a.streaks.txt"
    streaks.write_sidecar(p, TOY_LINES)
    assert p.read_text().splitlines()[0] == "10.4 12.6 60.2 20.5 6.4"
    np.testing.assert_array_equal(streaks.read_sidecar(p), TOY_LINES)
    streaks.write_sidecar(p, TOY_LINES[:1])
    assert streaks.read_sidecar(p).shape == (1, 5)


def test_empty_sidecar(tmp_path):
    assert streaks.read_sidecar(tmp_path / "none.streaks.txt").shape == (0, 5)
    p = tmp_path / "empty.streaks.txt"
    p.write_text("")
    assert streaks.read_sidecar(p).shape == (0, 5)


# Literals below come from the original streak mask on TOY_LINES (60x80).
MASK_EACH = [908, 244, 418]
MASK_ALL = 1570
MASK_ROWS = [0, 0, 0, 0, 0, 0, 5, 15, 23, 31, 39, 46, 53, 59, 60, 61, 62, 62, 61, 60, 59, 53, 46, 39, 31, 23, 16, 10, 8, 9, 11, 12, 13, 14, 14, 14, 14, 14, 17, 23, 27, 32, 35, 39, 42, 43, 40, 36, 32, 28, 24, 20, 16, 14, 14, 13, 12, 10, 9, 7]  # fmt: skip
MASK_PX = {(0, 0): False, (0, 79): False, (59, 0): False, (59, 79): True, (13, 10): True, (45, 10): True, (30, 40): True, (57, 79): True}  # fmt: skip
# offset (7, 3), shape 50x70: not a cut of the full mask (round is half-to-even)
MASK_OFFSET_ALL = 1412
MASK_OFFSET_ROWS = [0, 0, 0, 4, 13, 20, 26, 32, 38, 45, 51, 55, 57, 58, 59, 60, 60, 58, 55, 48, 41, 35, 28, 22, 18, 12, 9, 11, 12, 13, 14, 14, 14, 14, 14, 17, 22, 26, 31, 33, 37, 39, 37, 33, 30, 26, 23, 19, 15, 14]  # fmt: skip
APPLY_ZERO_SUM = 7945471.0


def test_mask():
    m = streaks.mask((60, 80), TOY_LINES)
    assert m.dtype == bool
    assert [int(streaks.mask((60, 80), ln[None]).sum()) for ln in TOY_LINES] == MASK_EACH
    assert m.sum() == MASK_ALL
    assert m.sum(1).tolist() == MASK_ROWS
    assert {k: bool(m[k]) for k in MASK_PX} == MASK_PX


def test_mask_offset():
    m = streaks.mask((50, 70), TOY_LINES, offset=(7, 3))
    assert m.sum() == MASK_OFFSET_ALL
    assert m.sum(1).tolist() == MASK_OFFSET_ROWS
    assert not (m == streaks.mask((60, 80), TOY_LINES)[3:53, 7:77]).all()


def test_mask_empty():
    assert not streaks.mask((60, 80), np.zeros((0, 5))).any()


def test_apply_zero():
    img = np.arange(1, 4801, dtype=np.float32).reshape(60, 80)
    out = streaks.apply_zero(img, TOY_LINES)
    assert out.dtype == np.float32 and out is not img
    assert out.sum(dtype=np.float64) == APPLY_ZERO_SUM
    assert img[30, 40] == 30 * 80 + 41 and out[30, 40] == 0
    np.testing.assert_array_equal(streaks.apply_zero(img, np.zeros((0, 5))), img)


def test_find_selftest():
    # the original finder's own test, with detect renamed to find
    import cv2

    r = np.random.default_rng(0)
    im = cv2.GaussianBlur(r.normal(0, 1, (1600, 2000)).astype(np.float32), (0, 0), 0.7)
    im /= im.std()
    t = np.zeros_like(im)
    for x, y, a, amp in ((500, 400, 20, 1), (1300, 420, 20, 1), (900, 1000, 24.5, 1), (1500, 1300, 12, 3)):
        d = np.array([np.cos(np.radians(a)), -np.sin(np.radians(a))]) * 118
        k = np.zeros_like(im)
        cv2.line(k, (round(x - d[0]), round(y - d[1])), (round(x + d[0]), round(y + d[1])), 1, 1, cv2.LINE_AA)
        k = cv2.GaussianBlur(k, (0, 0), 1.9)
        t += k / k.max() * amp
    S = streaks.find(np.clip(im + t, -4, 4), 20, 236)
    m = np.zeros_like(im)
    for x0, y0, x1, y1, hw, _ in S:
        cv2.line(m, (round(x0), round(y0)), (round(x1), round(y1)), 1, 2 * round(hw) + 1)
    assert (t * m).sum() > 0.98 * t.sum() and m.mean() < 0.01
    # the original finder's streaks, rounded to 0.1 by the original test. Endpoints unchanged; snr (and the half width
    # that grows with it) lower, because the noise is now measured only where the filter line lies on the frame: the
    # original also counted lines running off the edge, which read low and made the snr 13-16 % high on this image
    # (original: 36.7, 13.3, 11.0, 11.0; half widths 8.4, 6.9, 6.7, 6.7)
    np.testing.assert_allclose(
        np.round(S, 1),
        [
            [1371.1, 1328.2, 1625.0, 1271.9, 8.1, 32.0],
            [772.3, 1057.6, 1008.9, 949.8, 6.8, 11.5],
            [1175.6, 463.7, 1419.9, 374.7, 6.6, 9.5],
            [382.2, 441.7, 626.5, 352.8, 6.6, 9.4],
        ],
        atol=1e-6,
    )
    assert len(streaks.find(im, 20, 236)) == 0


def test_find_noise_only():
    r = np.random.default_rng(1)
    out = streaks.find(np.clip(r.normal(0, 1, (400, 500)), -4, 4).astype(np.float32), 20, 100)
    assert out.shape == (0, 6)



def test_find_noise_with_a_large_masked_area():
    # a third of the frame without data (a bright nebula masked out) must not shrink the noise estimate: the filtered
    # image is nearly, not exactly, 0 there, and counting it made every bit of noise a "streak" (M42 crop, 45 a sub)
    r = np.random.default_rng(1)
    img = np.clip(r.normal(0, 1, (600, 600)), -4, 4).astype(np.float32)
    img[100:450, 50:350] = 0
    assert streaks.find(img, 20, 100).shape == (0, 6)


def test_find_noise_when_no_filter_line_lies_wholly_on_data():
    # dead columns closer than a filter line is long: no line is all data, so the noise comes from every non-zero
    # filtered pixel instead, and must still not turn noise into streaks
    r = np.random.default_rng(2)
    img = np.clip(r.normal(0, 1, (600, 600)), -4, 4).astype(np.float32)
    img[:, ::30] = img[:, 1::30] = 0  # 2 px, from an even column: still dead at find's half resolution
    assert streaks.find(img, 0, 100, tilt_deg=3).shape == (0, 6)


def toy_residual():
    """96x128: gradient + noise, 4x noisier quadrant, zero block in the sub, zero block in the reference, spikes that clip, bright blob."""
    r = np.random.default_rng(0)
    y, x = np.mgrid[:96, :128].astype(np.float32)
    ref = 50 + 0.2 * x + 0.1 * y
    n = r.normal(0, 3, (96, 128)).astype(np.float32)
    n[48:, 64:] *= 4
    g = ref + n + 7
    blob = 400 * np.exp(-((x - 30) ** 2 + (y - 25) ** 2) / 50)
    g += blob
    ref += blob
    bright = blob > 15
    g[40:56, 60:80] = 0
    ref[:4, 100:110] = 0
    g[70, 20] += 500
    g[80, 100] -= 500
    return g, ref, bright


# Literals from the original finder's residual on toy_residual().
RESIDUAL_SUM = -354.11580308849807
RESIDUAL_ABS_SUM = 7585.969248911046
RESIDUAL_PX = {(0, 0): 0.04954266548156738, (0, 99): 0.0, (2, 105): 0.0, (25, 30): 0.0, (10, 70): -1.6807411909103394, (36, 60): 0.0, (35, 60): -0.5594599843025208, (48, 70): 0.0, (60, 10): -0.8398075699806213, (70, 20): 4.0, (80, 100): -4.0, (60, 100): 0.048678573220968246, (90, 120): 0.9530119299888611, (95, 127): 0.678715705871582}  # fmt: skip


def test_residual_values():
    d = streaks.residual(*toy_residual())
    assert d.dtype == np.float32 and d.shape == (96, 128)
    np.testing.assert_allclose(d.sum(dtype=np.float64), RESIDUAL_SUM, rtol=2e-6)
    np.testing.assert_allclose(np.abs(d).sum(dtype=np.float64), RESIDUAL_ABS_SUM, rtol=2e-6)
    for k, v in RESIDUAL_PX.items():
        np.testing.assert_allclose(d[k], v, rtol=2e-6, atol=1e-5, err_msg=str(k))


def test_residual_bad_zero_and_clip():
    d = streaks.residual(*toy_residual())
    assert (d == 0).sum() == 1333  # bright blob and the dilated zero blocks
    assert (d == 4).sum() == 4 and (d == -4).sum() == 6  # clipped at +-4
    assert np.abs(d).max() == 4
    assert d[36, 60] == 0 and d[2, 105] == 0 and d[25, 30] == 0


def toy_wcs(rot):
    """TAN, north up and east left in FITS (bottom-up) pixels, PC turned by rot degrees."""
    from astropy.wcs import WCS

    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = (83.8, -5.4)
    w.wcs.crpix = [400.5, 300.5]
    w.wcs.cdelt = [-10 / 3600, 10 / 3600]
    c, s = np.cos(np.radians(rot)), np.sin(np.radians(rot))
    w.wcs.pc = [[c, -s], [s, c]]
    w.pixel_shape = (800, 600)
    w.wcs.set()
    return w


# Original ew_angle formula (M = identity) on toy_wcs(rot), shape (600, 800).
EW = {0.0: -0.00013125963965075264, 30.0: -30.000048039811592, -45.0: 44.999814322797135}


def test_ew_angle():
    for rot, want in EW.items():
        assert abs(streaks.ew_angle(toy_wcs(rot).to_header(), (600, 800)) - want) <= 1e-9


def test_ew_angle_of_a_top_down_file_is_not_mirrored():
    """A file stored top-down (ROWORDER = TOP-DOWN) is read as it is: its plate solution is already in the array's
    rows, so east-west turns the other way from the same solution on a bottom-up file."""
    for rot, want in EW.items():
        h = toy_wcs(rot).to_header()
        h["ROWORDER"] = "TOP-DOWN"
        assert abs(streaks.ew_angle(h, (600, 800)) + want) <= 1e-9


def test_find_rows_go_straight_into_sidecar_and_mask(tmp_path):
    """find returns 6 columns (last = SNR); 5 rows of 6 must not be read as 6 rows of 5."""
    five = np.array([[5.0 + 10 * i, 4.0, 5.0 + 10 * i, 40.0, 1.0] for i in range(5)])
    found = np.c_[five, [9.0, 8.0, 7.0, 6.5, 6.1]]
    streaks.write_sidecar(tmp_path / "a.txt", found)
    np.testing.assert_array_equal(streaks.read_sidecar(tmp_path / "a.txt"), five)
    m = streaks.mask((60, 80), found)
    assert m[20, [5, 15, 25, 35, 45]].all() and not m[20, [10, 20, 30, 40, 60]].any()
    np.testing.assert_array_equal(m, streaks.mask((60, 80), five))


@pytest.mark.parametrize("bad", [np.ones((5, 4)), np.ones((5, 7)), np.ones(10)])
def test_lines_of_wrong_width_are_refused(tmp_path, bad):
    with pytest.raises(ValueError, match="x0 y0 x1 y1 half_width"):
        streaks.mask((60, 80), bad)
    with pytest.raises(ValueError, match="x0 y0 x1 y1 half_width"):
        streaks.write_sidecar(tmp_path / "b.txt", bad)


@pytest.fixture
def one_streak():
    """make(angle, amp, shape, length, seed) -> a noisy frame with one straight streak."""

    def make(angle, amp=1.5, shape=(800, 1000), length=236, seed=3):
        import cv2

        r = np.random.default_rng(seed)
        im = cv2.GaussianBlur(r.normal(0, 1, shape).astype(np.float32), (0, 0), 0.7)
        im /= im.std()
        k = np.zeros_like(im)
        d = np.array([np.cos(np.radians(angle)), -np.sin(np.radians(angle))]) * length / 2
        c = np.array(shape[::-1]) / 2
        cv2.line(k, tuple(np.round(c - d).astype(int)), tuple(np.round(c + d).astype(int)), 1, 1, cv2.LINE_AA)
        k = cv2.GaussianBlur(k, (0, 0), 1.9)
        return np.clip(im + k / k.max() * amp, -4, 4)

    return make


def test_find_tilt_range(one_streak):
    # 17 deg off east-west: outside the default +-9 deg and its ~4 deg of reach; found when the range is widened
    im = one_streak(20 + 17)
    u = np.radians(37)
    on = streaks.mask(im.shape, [[500 - 118 * np.cos(u), 400 + 118 * np.sin(u), 500 + 118 * np.cos(u), 400 - 118 * np.sin(u), 0.5]])
    assert not streaks.mask(im.shape, streaks.find(im, 20, 236))[on].any()
    assert streaks.mask(im.shape, streaks.find(im, 20, 236, tilt_deg=18))[on].all()


def test_find_mask_size_parameters(one_streak):
    im = one_streak(20, amp=3)
    (d,) = streaks.find(im, 20, 236)
    (p,) = streaks.find(im, 20, 236, pad_px=0, half_width_px=(3.0, 5.0))
    length = lambda r: np.hypot(r[2] - r[0], r[3] - r[1])
    assert abs(length(d) - length(p) - 24) < 0.2  # 12 px less at each end
    assert d[4] == pytest.approx(min(6 + d[5] / 15, 14)) and p[4] == pytest.approx(min(3 + p[5] / 15, 5))


def test_find_default_parameters_are_the_original_ones(one_streak):
    im = one_streak(20, amp=3)
    np.testing.assert_array_equal(
        streaks.find(im, 20, 236),
        streaks.find(im, 20, 236, z=6.0, tilt_deg=9.0, tilt_step_deg=1.5, width_px=4.5, background_px=12.0,
                     rounds=6, pad_px=12.0, half_width_px=(6.0, 14.0)),
    )  # fmt: skip


@pytest.mark.parametrize(
    "kw", [{"tilt_deg": -1}, {"tilt_step_deg": 0}, {"width_px": 0}, {"background_px": 1}, {"rounds": 0}, {"half_width_px": (5, 4)}, {"length_px": 0}]
)  # fmt: skip
def test_find_refuses_bad_parameters(kw):
    args = {"length_px": 236, **kw}
    with pytest.raises(ValueError):
        streaks.find(np.zeros((100, 100), np.float32), 20, **args)


def test_geo_length_px():
    # M42 subs: 1.896 "/px, dec -5.4: the original finder used 7.87 px/s, measured 7.9
    assert abs(streaks.geo_length_px(20, 1.896, -5.4) / 20 - 7.9) < 0.05
    assert streaks.geo_length_px(30, 1.896, 60) == pytest.approx(streaks.geo_length_px(30, 1.896, 0) / 2, rel=1e-3)
