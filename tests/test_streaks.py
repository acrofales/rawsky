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
