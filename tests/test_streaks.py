# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import numpy as np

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


# Literals below come from the frozen stack.streak_mask on TOY_LINES (60x80).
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
