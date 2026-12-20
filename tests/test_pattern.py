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
