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
        np.testing.assert_array_equal(a, b)  # the frozen loop changed `ok`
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
