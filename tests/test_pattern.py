# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import cv2
import numpy as np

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
