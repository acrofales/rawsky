# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Real-Siril tests (measured 19 Dec 2026): zeros are masks, registration is top-down."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from rawsky.siril import read_fits, read_registration, run, stack_command, write_fits

pytestmark = pytest.mark.siril


def _sample_module():
    p = Path(__file__).parent / "data" / "make_sample_seq.py"
    spec = importlib.util.spec_from_file_location("make_sample_seq", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_zeros_ignored(tmp_path):
    rng = np.random.default_rng(1)
    sigma = 0.01
    for i in range(1, 13):
        img = (0.1 + sigma * rng.standard_normal((200, 200))).astype(np.float32)
        if i <= 4:
            img[80:120] = 0
        write_fits(tmp_path / f"f_{i:05d}.fit", img, expect_zeros=True)
    run("convert f\n" + stack_command("f_", "out"), tmp_path)
    out, _ = read_fits(tmp_path / "out.fit")
    band, rest = out[80:120], np.r_[out[:80], out[120:]]
    assert abs(band.mean() - rest.mean()) < 0.1 * rest.std()


def test_registration_convention(tmp_path):
    m = _sample_module()
    shifts = [(0, 0), (7, 3), (7, 3), (7, 3), None]
    for i, s in enumerate(shifts, 1):
        img = np.zeros((200, 200), np.float32) if s is None else m.frame(*s)
        write_fits(tmp_path / f"f_{i:05d}.fit", img, expect_zeros=True)
    run("convert f\nregister f_\n", tmp_path)
    mats = read_registration(tmp_path / "f_.seq", 200)
    assert mats[4] is None
    for k in (1, 2, 3):
        assert mats[k][0, 2] == pytest.approx(-7, abs=0.1)
        assert mats[k][1, 2] == pytest.approx(-3, abs=0.1)


def test_run_raises_on_ignored_weights(tmp_path):
    from rawsky.siril import SirilError

    for i in range(1, 4):
        write_fits(tmp_path / f"f_{i:05d}.fit", np.full((50, 50), 0.1, np.float32))
    with pytest.raises(SirilError):
        run("convert f\nstack f_ rej w 3 3 -nonorm -weight=noise -32b -out=o\n", tmp_path)
