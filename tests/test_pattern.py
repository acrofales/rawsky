# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import cv2
import numpy as np
import pytest

from rawsky import pattern


def _h(m):
    """3x3 from a 2x3 affine matrix."""
    return np.vstack([np.float64(m), [0, 0, 1]])


def test_stack_to_sensor_identity():
    img = np.random.default_rng(0).normal(0, 5, (40, 60)).astype(np.float32)
    rgb = np.dstack([img, img + 1, img * 2])
    for a in (img, rgb):
        np.testing.assert_array_equal(pattern.stack_to_sensor(a, np.eye(3), (40, 60)), a)


def test_stack_to_sensor_shift_matches_warpaffine():
    img = np.random.default_rng(0).normal(0, 5, (80, 90)).astype(np.float32)
    m = np.float32([[1, 0, 7.25], [0, 1, -5.5]])  # sensor -> stack
    ref = cv2.warpAffine(img, m, (60, 40), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    got = pattern.stack_to_sensor(img, _h(m), (40, 60))
    assert got.shape == (40, 60) and got.dtype == np.float32
    np.testing.assert_allclose(got, ref, atol=1e-4)


def test_stack_to_sensor_direction():
    """The matrix goes sensor -> stack: sensor (x, y) shows stack (x + 7, y - 5)."""
    img = np.arange(1, 80 * 90 + 1, dtype=np.float32).reshape(80, 90)
    got = pattern.stack_to_sensor(img, _h([[1, 0, 7], [0, 1, -5]]), (40, 60))
    np.testing.assert_allclose(got[5:], img[:35, 7:67], rtol=1e-6)
    assert (got[:5] == 0).all()


def test_stack_to_sensor_border():
    h = _h([[1, 0, 20], [0, 1, 0]])
    for img in (np.zeros((40, 60), np.float32), np.zeros((40, 60, 3), np.float32)):
        got = pattern.stack_to_sensor(img, h, (50, 60), border=1)
        assert (got[:, 40:] == 1).all() and (got[40:] == 1).all()  # in every channel
        assert (got[:39, :39] == 0).all()


def toy_bad():
    """128x160 sky (sigma 1) with a star at (x 40, y 30) and a 40 ADU blob at (x 110, y 80)."""
    r = np.random.default_rng(0)
    y, x = np.mgrid[:128, :160].astype(np.float32)
    star = 200 * np.exp(-((x - 40) ** 2 + (y - 30) ** 2) / 4.5)
    blob = 40 * np.exp(-((x - 110) ** 2 + (y - 80) ** 2) / 450)
    return (r.normal(0, 1, (128, 160)) + star + blob).astype(np.float32)


# fmt: off
BAD_ROWS = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 15, 21, 22, 23, 23, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 24, 23, 23, 21, 15, 0, 0, 0, 0, 0, 0, 0, 24, 31, 35, 39, 41, 45, 47, 49, 51, 51, 53, 55, 55, 57, 57, 59, 59, 59, 59, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 61, 59, 59, 59, 59, 57, 57, 55, 55, 53, 51, 51, 49, 47, 45, 41, 39, 35, 31, 24, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
# fmt: on


def test_bad_mask_toy():
    g = toy_bad()
    before = g.copy()
    bad = pattern.bad_mask(g, 12.0)
    assert bad.dtype == np.float32 and set(np.unique(bad)) == {0, 1}
    assert bad.sum() == 3840
    assert bad.sum(1).astype(int).tolist() == BAD_ROWS
    assert {k: bad[k] for k in [(0, 0), (30, 40), (30, 60), (80, 110), (80, 60)]} == {
        (0, 0): 0, (30, 40): 1, (30, 60): 0, (80, 110): 1, (80, 60): 0}
    np.testing.assert_array_equal(g, before)


def test_bad_mask_lev_is_a_level():
    """A flat area has no structure to find: it is masked only when it is brighter than `lev`."""
    flat = np.full((60, 60), 20, np.float32)
    assert not pattern.bad_mask(flat, 25.0).any()
    assert pattern.bad_mask(flat, 12.0).all()


# sensor -> stack
TOY_M = {
    "shift": np.float32([[1, 0, 7], [0, 1, -5]]),
    "turn": np.float32([[np.cos(0.05), -np.sin(0.05), 12], [np.sin(0.05), np.cos(0.05), 3]]),
}
OK_PX = [(35, 33), (75, 45), (70, 100), (50, 20), (109, 149), (2, 60)]
# fmt: off
OK = {  # count, rows, OK_PX
    "shift": (11572, [0, 0, 0, 0, 0, 150, 150, 150, 150, 150, 150, 150, 150, 150, 150, 150, 150, 150, 150, 150, 150, 150, 150, 135, 129, 128, 127, 127, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 125, 126, 127, 127, 129, 135, 150, 150, 150, 150, 150, 150, 150, 126, 118, 109, 102, 99, 92, 89, 86, 83, 82, 80, 78, 78, 76, 76, 74, 74, 74, 74, 72, 72, 72, 72, 72, 72, 72, 72, 72, 72, 72, 72, 72, 73, 75, 76, 78, 80, 81, 83, 88, 89, 89, 91, 91, 91, 91, 93, 93, 95, 95, 97, 99, 99, 101, 103],
              [False, False, False, True, True, False]),
    "turn": (11882, [148, 148, 148, 148, 148, 148, 148, 148, 148, 148, 148, 148, 148, 132, 129, 126, 124, 124, 124, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 124, 125, 126, 127, 133, 150, 150, 138, 122, 116, 112, 108, 106, 104, 101, 100, 98, 96, 96, 94, 93, 92, 90, 84, 81, 79, 76, 75, 73, 72, 71, 71, 71, 71, 71, 71, 71, 71, 71, 71, 71, 71, 71, 70, 70, 71, 71, 71, 71, 72, 72, 72, 73, 75, 77, 79, 81, 84, 87, 90, 97, 100, 101, 104, 106, 108, 112, 116, 121, 139, 150, 150, 150, 150, 150, 150],
             [False, False, False, True, True, True]),
}
# fmt: on


@pytest.mark.parametrize("name", list(TOY_M))
def test_ok_mask_toy(name):
    bad = pattern.bad_mask(toy_bad(), 12.0)
    before = bad.copy()
    ok = pattern.ok_mask(bad, _h(TOY_M[name]), (110, 150), [[20, 60, 70, 90, 3]])
    count, rows, px = OK[name]
    assert ok.dtype == bool and ok.sum() == count
    assert ok.sum(1).tolist() == rows
    assert [bool(ok[p]) for p in OK_PX] == px
    np.testing.assert_array_equal(bad, before)


def test_ok_mask_lines_offset_and_mask_dtype():
    bad, h = pattern.bad_mask(toy_bad(), 12.0), _h(TOY_M["turn"])
    plain = pattern.ok_mask(bad, h, (110, 150))
    assert plain[75, 45]  # only the streak covers this pixel
    np.testing.assert_array_equal(pattern.ok_mask(bad, h, (110, 150), np.zeros((0, 5))), plain)
    cut = pattern.ok_mask(bad, h, (110, 150), [[27, 64, 77, 94, 3]], offset=(7, 4))
    np.testing.assert_array_equal(cut, pattern.ok_mask(bad, h, (110, 150), [[20, 60, 70, 90, 3]]))
    # an integer mask would lose the interpolated edge (0.01 rounds to 0)
    for dtype in (np.uint8, bool):
        np.testing.assert_array_equal(pattern.ok_mask(bad.astype(dtype), h, (110, 150)), plain)


def toy_sub():
    """64x64 RGGB sub = sky stack + fixed pattern + noise + 2 outliers; returns cfa, bayer, stack_back, ok, pattern."""
    r = np.random.default_rng(0)
    ch = np.array([[0, 1], [1, 2]])
    y, x = np.mgrid[:64, :64].astype(np.float32)
    back = np.stack([20 + 0.1 * x, 30 + 0.2 * y, 10 + 0.1 * (x + y)], -1).astype(np.float32)
    pat = r.normal(0, 2, (64, 64)).astype(np.float32)
    cfa = pat + r.normal(0, 0.2, (64, 64)).astype(np.float32) + 5
    for i in range(2):
        for j in range(2):
            cfa[i::2, j::2] += back[i::2, j::2, ch[i, j]]
    ok = np.ones((64, 64), bool)
    ok[10:20, 30:45] = False
    cfa[50, 50] += 400
    cfa[12, 40] += 1000
    return cfa.astype(np.float32), ch, back, ok, pat


def test_sub_residual_toy():
    cfa, ch, back, ok, pat = toy_sub()
    before = [a.copy() for a in (cfa, ch, back, ok)]
    r, noise = pattern.sub_residual(cfa, ch, back, ok)
    for a, b in zip((cfa, ch, back, ok), before):
        np.testing.assert_array_equal(a, b)  # the original loop changed `ok`
    assert r.dtype == np.float32
    assert noise == pytest.approx(1.8739488124847412, rel=2e-6)
    assert (r == 0).sum() == 154
    assert (r[~ok] == 0).all() and r[50, 50] == 0  # masked, and the 4 sigma outlier
    assert r.sum(dtype=np.float64) == pytest.approx(406.1888551712036, rel=2e-6)
    px = {(0, 0): -0.4192485809326172, (0, 1): 0.00222015380859375, (1, 0): 0.8094978332519531, (1, 1): 0.13361167907714844,
          (12, 40): 0.0, (50, 50): 0.0, (30, 30): 1.2358589172363281, (63, 63): -1.420933723449707}
    for k, v in px.items():
        assert r[k] == pytest.approx(v, rel=2e-6, abs=1e-6), k
    used = r != 0
    assert np.corrcoef(r[used], pat[used])[0, 1] > 0.98


def test_sub_residual_rejects_a_second_green_index():
    """Raw decoders may number the second green 3: that must fail, not leave the site uncorrected."""
    cfa, _, back, ok, _ = toy_sub()
    with pytest.raises(IndexError):
        pattern.sub_residual(cfa, np.array([[0, 1], [3, 2]]), back, ok)


def toy_measure():
    """40 residuals of 64x64: fixed pattern + linear ramp + noise; zeros at [8:16, 8:24] in the first 10 subs,
    at [40:48, 40:48] in the first 34."""
    r = np.random.default_rng(0)
    y, x = np.mgrid[:64, :64].astype(np.float32)
    pat = r.normal(0, 1, (64, 64)).astype(np.float32)
    subs = []
    for i in range(40):
        s = pat + 0.05 * x - 0.03 * y + r.normal(0, 2, (64, 64)).astype(np.float32)
        if i < 10:
            s[8:16, 8:24] = 0
        if i < 34:
            s[40:48, 40:48] = 0
        subs.append(s.astype(np.float32))
    return subs


PTS = [(0, 0), (0, 1), (10, 10), (30, 30), (44, 44), (47, 48), (63, 63)]


def _check_px(a, values, **tol):
    np.testing.assert_allclose([a[p] for p in PTS], values, **tol)


def test_accumulate_toy():
    subs = toy_measure()
    before = [s.copy() for s in subs]
    N, D = pattern.accumulate(enumerate(subs))
    assert N.shape == D.shape == (2, 64, 64) and N.dtype == D.dtype == np.float32
    _check_px(N[0], [7.409381866455078, -1.433883547782898, -8.5298490524292, 20.334259033203125, 9.874595642089844,
                     12.233993530273438, 8.481492042541504], rtol=1e-6)
    _check_px(N[1], [19.149564743041992, 3.0897672176361084, -3.649448871612549, 29.070158004760742, -0.7450746297836304,
                     29.192039489746094, 20.894874572753906], rtol=1e-6)
    assert N[0].sum(dtype=np.float64) == pytest.approx(49807.92007318139, rel=1e-6)
    assert N[1].sum(dtype=np.float64) == pytest.approx(48148.2613209486, rel=1e-6)
    for d in D:
        _check_px(d, [20, 20, 15, 20, 3, 20, 20], rtol=0)
        assert d.sum() == 80192
    for a, b in zip(subs, before):
        np.testing.assert_array_equal(a, b)


def test_accumulate_one_parity_and_none():
    N, D = pattern.accumulate([(4, np.ones((4, 4), np.float32))])
    assert (N[0] == 1).all() and (D[0] == 1).all() and not N[1].any() and not D[1].any()
    with pytest.raises(ValueError, match="no residuals"):
        pattern.accumulate([])


def test_measure_toy():
    N, D = pattern.accumulate(enumerate(toy_measure()))
    before = N.copy(), D.copy()
    A, B, na, nb = pattern.measure(N, D)
    np.testing.assert_array_equal(N, before[0])
    np.testing.assert_array_equal(D, before[1])
    assert {a.dtype for a in (A, B, na, nb)} == {np.dtype("float32")}
    _check_px(A, [0.026473194360733032, -0.5036660432815552, 0, 0.39181679487228394, 0, -0.16985905170440674,
                  -0.4068756699562073], rtol=1e-6, atol=1e-6)
    _check_px(B, [0.6306408643722534, -0.2873431146144867, 0, 0.8447026014328003, 0, 0.7362395524978638,
                  0.24324381351470947], rtol=1e-6, atol=1e-6)
    assert A.sum(dtype=np.float64) == pytest.approx(-8.16803439706564, abs=1e-3)
    assert B.sum(dtype=np.float64) == pytest.approx(-7.240590885281563, abs=1e-3)
    np.testing.assert_array_equal(na, D[0])
    np.testing.assert_array_equal(nb, D[1])
    for p, d in ((A, D[0]), (B, D[1])):
        used = d > 15
        assert p[used].any() and not p[~used].any()  # 15 contributors or fewer: no correction


def test_measure_removes_a_ramp():
    """Away from the edges (3 sigma = 72 sensor px) a linear ramp is gone and a pixel-scale pattern stays."""
    y, x = np.mgrid[:256, :256].astype(np.float32)
    ramp = 5 + 0.05 * x - 0.03 * y
    pat = np.random.default_rng(0).normal(0, 1, ramp.shape).astype(np.float32)
    D = np.full((2, 256, 256), 20, np.float32)
    A, B, _, _ = pattern.measure(np.stack([ramp, ramp + pat]) * 20, D)
    inner = np.s_[100:156, 100:156]
    assert np.abs(A[inner]).max() < 1e-3
    assert np.corrcoef(B[inner].ravel(), pat[inner].ravel())[0, 1] > 0.99


@pytest.mark.filterwarnings("error")
def test_measure_without_data():
    Z = np.zeros((2, 64, 64), np.float32)
    for a in pattern.measure(Z, Z):
        assert not a.any()  # 0 everywhere, so no NaN either


def test_combine_toy():
    A, B, na, nb = pattern.measure(*pattern.accumulate(enumerate(toy_measure())))
    args = A, B, na * 4, nb * 4  # counts x4 so that some pass 60
    before = [a.copy() for a in args]
    use, k = pattern.combine(*args, min_subs_strength=60)  # the original threshold
    for a, b in zip(args, before):
        np.testing.assert_array_equal(a, b)
    assert use.dtype == np.float32
    assert k == pytest.approx(0.9292422533035278, rel=1e-6)
    _check_px(use, [0.2571024000644684, -0.3094901442527771, 0, 0.4838005006313324, 0, 0.22160199284553528,
                    -0.06402257829904556], rtol=2e-6, atol=1e-6)
    assert np.abs(use).sum(dtype=np.float64) == pytest.approx(2933.8558425049705, rel=2e-6)


@pytest.mark.filterwarnings("error")
def test_combine_without_data():
    Z, few, many = (np.full((8, 8), v, np.float32) for v in (0, 15, 16))
    one = np.ones((8, 8), np.float32)
    # no subs; too few in either half; nothing measured
    for args in ((Z, Z, Z, Z), (one, one, few, many), (one, one, many, few), (Z, Z, many, many)):
        use, k = pattern.combine(*args)
        assert k == 0 and not use.any() and use.dtype == np.float32


@pytest.fixture
def filaments():
    """Faint 'nebula': random structure on 3-20 px scales, rms 0.5."""

    def make(shape):
        r = np.random.default_rng(5)
        f = 0
        for s in (3, 8, 20):
            n = cv2.GaussianBlur(r.normal(0, 1, shape).astype(np.float32), (0, 0), s)
            f = f + n / n.std()
        return (f / f.std() * 0.5).astype(np.float32)

    return make


@pytest.fixture
def drift_run():
    """130 subs of 64x64 drifting over `sky`, stacked and measured through the whole module."""

    def make(pat, sky):
        r = np.random.default_rng(1)
        bayer = np.array([[0, 1], [1, 2]])
        shape, canvas = (64, 64), sky.shape
        hs = [_h([[1, 0, 10.3 + 0.31 * i], [0, 1, 12.6 + 0.17 * i]]) for i in range(130)]
        subs = [pattern.stack_to_sensor(sky, h, shape) + pat + r.normal(0, 2, shape).astype(np.float32) for h in hs]
        # the stack: mean of the subs on the canvas
        S = sum(pattern.stack_to_sensor(s, np.linalg.inv(h), canvas) for s, h in zip(subs, hs))
        W = sum(pattern.stack_to_sensor(np.ones(shape, np.float32), np.linalg.inv(h), canvas) for h in hs)
        rgb = np.dstack([S / np.maximum(W, 1e-3)] * 3)
        ok = np.ones(shape, bool)
        N, D = pattern.accumulate(
            (i, pattern.sub_residual(s, bayer, pattern.stack_to_sensor(rgb, h, shape), ok)[0]) for i, (s, h) in enumerate(zip(subs, hs))
        )
        assert np.median(D) > 60  # odd and even subs each
        return pattern.combine(*pattern.measure(N, D))

    return make


def test_inject_leak(filaments, drift_run):
    """The pattern is found, and real faint nebulosity does not leak into it."""
    pat = np.random.default_rng(0).normal(0, 1, (64, 64)).astype(np.float32)
    sky = np.zeros((110, 130), np.float32)
    use, k = drift_run(pat, sky)
    leak = drift_run(pat, filaments(sky.shape))[0] - use
    corr = np.corrcoef(use.ravel(), pat.ravel())[0, 1]
    print(f"k {k:.3f}, correlation {corr:.3f}, leak rms / pattern rms {leak.std() / pat.std():.4f}")
    assert 0.8 < k <= 1.01
    assert corr > 0.9
    assert leak.std() < 0.1 * pat.std()


@pytest.mark.filterwarnings("error")
def test_no_pattern(drift_run):
    use, k = drift_run(np.zeros((64, 64), np.float32), np.zeros((110, 130), np.float32))
    print(f"k {k:.4f}, rms {use.std():.5f}")
    assert np.isfinite(k) and k < 0.2
    assert np.isfinite(use).all() and use.std() < 0.05


def test_corrected_dark():
    dark = np.float32([[100, 101], [102, 103]])
    pat = np.float32([[1, -2], [0, 4]])
    flat = np.float32([[0.5, 1], [2, 0.25]])
    before = [a.copy() for a in (dark, pat, flat)]
    with_flat, plain = pattern.corrected_dark(dark, pat, flat), pattern.corrected_dark(dark, pat)
    assert with_flat.dtype == plain.dtype == np.float32
    assert with_flat.tolist() == [[100.5, 99], [102, 104]]
    assert plain.tolist() == [[101, 99], [102, 107]]
    for a, b in zip((dark, pat, flat), before):
        np.testing.assert_array_equal(a, b)


# keyword parameters: each overrides its default; the defaults are the original values (tests above)


def test_bad_mask_parameters():
    g, lev = toy_bad(), 12.0
    base = pattern.bad_mask(g, lev)
    assert pattern.bad_mask(g, lev, grow_px=1).sum() < base.sum()
    assert pattern.bad_mask(g, lev, grow_px=31).sum() > base.sum()
    assert pattern.bad_mask(g, lev, star_sigma=1e9).sum() < base.sum()  # stars no longer flagged, nebula still
    assert pattern.bad_mask(g, lev, nebula_blur_px=1.0).sum() != base.sum()
    assert pattern.bad_mask(g, lev, star_band_px=(1.5, 3.0)).sum() != base.sum()


def test_sub_residual_outlier_sigma():
    cfa, bayer, back, ok, _ = toy_sub()
    r4, _ = pattern.sub_residual(cfa, bayer, back, ok)
    r_all, _ = pattern.sub_residual(cfa, bayer, back, ok, outlier_sigma=1e9)
    r_tight, _ = pattern.sub_residual(cfa, bayer, back, ok, outlier_sigma=1.0)
    assert (r_tight == 0).sum() > (r4 == 0).sum() > (r_all == 0).sum()


def test_measure_min_subs():
    N, D = pattern.accumulate(enumerate(toy_measure()))
    A0 = pattern.measure(N, D)[0]
    A1 = pattern.measure(N, D, min_subs=0)[0]
    assert (A1 != 0).sum() >= (A0 != 0).sum()
    assert (pattern.measure(N, D, min_subs=1e9)[0] == 0).all()


def test_combine_parameters():
    one, two = np.ones((8, 8), np.float32), np.full((8, 8), 2, np.float32)
    n50 = np.full((8, 8), 50, np.float32)
    assert pattern.combine(one, one, n50, n50, min_subs_strength=60)[1] == 0
    use, k = pattern.combine(one, one, n50, n50)  # default: more than 15 subs in each half
    assert k == pytest.approx(1) and use[0, 0] == pytest.approx(100 / 130)
    use, k = pattern.combine(one, two, n50, n50, min_subs_strength=40, shrink_subs=0)
    assert k == pytest.approx(2 / 2.25) and use[0, 0] == pytest.approx(1.5 * 2 / 2.25)


@pytest.mark.parametrize(
    "call",
    [
        lambda g: pattern.bad_mask(g, 1.0, grow_px=0),
        lambda g: pattern.bad_mask(g, 1.0, grow_px=4),
        lambda g: pattern.bad_mask(g, 1.0, star_band_px=(3.0, 2.0)),
        lambda g: pattern.bad_mask(g, 1.0, star_sigma=0),
        lambda g: pattern.bad_mask(g, 1.0, nebula_blur_px=0),
        lambda g: pattern.measure(np.zeros((2, 8, 8), np.float32), np.zeros((2, 8, 8), np.float32), hp=0),
        lambda g: pattern.measure(np.zeros((2, 8, 8), np.float32), np.zeros((2, 8, 8), np.float32), min_subs=-1),
        lambda g: pattern.combine(g, g, g, g, min_subs_strength=-1),
        lambda g: pattern.combine(g, g, g, g, shrink_subs=-1),
    ],
)
def test_pattern_refuses_bad_parameters(call):
    with pytest.raises(ValueError):
        call(np.zeros((8, 8), np.float32))


def test_sub_residual_refuses_bad_outlier_sigma():
    cfa, bayer, back, ok, _ = toy_sub()
    with pytest.raises(ValueError):
        pattern.sub_residual(cfa, bayer, back, ok, outlier_sigma=0)


@pytest.mark.filterwarnings("error")
def test_combine_no_shrink_with_empty_pixels():
    one, n = np.ones((8, 8), np.float32), np.full((8, 8), 80, np.float32)
    n[:2] = 0  # not covered by any sub
    use, _ = pattern.combine(one, one, n, n, shrink_subs=0)
    assert np.isfinite(use).all() and (use[:2] == 0).all() and use[4, 4] == pytest.approx(1)


def test_sub_residual_takes_a_bayer_pattern_as_well_as_the_site_array():
    rng = np.random.default_rng(2)
    cfa = rng.normal(100, 3, (64, 64)).astype(np.float32)
    back = np.dstack([np.full((64, 64), v, np.float32) for v in (10.0, 20.0, 30.0)])
    ok = np.ones((64, 64), bool)
    from rawsky.debayer import BayerPattern

    want = pattern.sub_residual(cfa, [[2, 1], [1, 0]], back, ok)
    for p in (BayerPattern.BGGR, "BGGR"):
        got = pattern.sub_residual(cfa, p, back, ok)
        np.testing.assert_array_equal(got[0], want[0])
        assert got[1] == want[1]


def test_the_high_pass_blur_is_agreements_inside_the_frame_and_not_at_its_edge():
    """As pattern.measure documents: on N(0, 1) noise with 70 % of the weight 1, sigma 12, the two weighted blurs agree
    to 1e-4 inside the frame (40 px in) and differ by more than 0.01 near its edge."""
    from rawsky import agreement

    rng = np.random.default_rng(1)
    a = rng.normal(0, 1, (300, 300)).astype(np.float32)
    w = (rng.uniform(size=(300, 300)) > 0.3).astype(np.float32)
    ours = pattern._blur(a * w, 12.0) / np.maximum(pattern._blur(w, 12.0), pattern._MIN_BLUR_WEIGHT)
    d = np.abs(ours - agreement._blur(a, w, 12.0)[0])
    assert d[40:-40, 40:-40].max() < 1e-4 and d.max() > 0.01
