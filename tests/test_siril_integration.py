# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Real-Siril tests (measured 19 Dec 2026): zeros are masks, registration is top-down."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from rawsky.siril import read_fits, read_registration, run, stack_command, write_fits

pytestmark = pytest.mark.siril


@pytest.fixture
def sample_module():
    """The data/make_sample_seq.py script, imported as a module."""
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


def test_registration_convention(sample_module, tmp_path):
    m = sample_module
    shifts = [(0, 0), (7, 3), (7, 3), (7, 3), None]
    for i, s in enumerate(shifts, 1):
        img = np.zeros((200, 200), np.float32) if s is None else m.frame(*s)
        write_fits(tmp_path / f"f_{i:05d}.fit", img, expect_zeros=True)
    run("convert f\nsetref f_ 1\nregister f_\n", tmp_path)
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


def test_registration_colour_setref_warp(sample_module, tmp_path):
    import cv2

    m = sample_module
    shifts = [(0, 0), (7, 3), (7, 3), (7, 3), None]
    gain = np.array([1.0, 0.8, 0.6], np.float32)
    for i, s in enumerate(shifts, 1):
        mono = np.zeros((200, 200), np.float32) if s is None else m.frame(*s)
        write_fits(tmp_path / f"f_{i:05d}.fit", mono[..., None] * gain, expect_zeros=True)
    run("convert f\nsetref f_ 1\nregister f_\n", tmp_path)
    mats = read_registration(tmp_path / "f_.seq", 200)
    assert mats[4] is None
    for k in (1, 2, 3):
        assert mats[k][0, 2] == pytest.approx(-7, abs=0.1)
        assert mats[k][1, 2] == pytest.approx(-3, abs=0.1)
    frame2, _ = read_fits(tmp_path / "f_00002.fit")
    siril_out, _ = read_fits(tmp_path / "r_f_00002.fit")
    warped = cv2.warpAffine(frame2, mats[1][:2], (200, 200))
    np.testing.assert_allclose(warped[20:-20, 20:-20], siril_out[20:-20, 20:-20], atol=0.01)
    assert np.abs(frame2 - siril_out)[20:-20, 20:-20].max() > 0.1  # the warp is not a no-op


@pytest.mark.parametrize("order", ["BOTTOM-UP", "TOP-DOWN"])
def test_registration_matches_siril_for_both_row_orders(sample_module, tmp_path, order):
    """Frames from other software can be TOP-DOWN: warping read_fits arrays must still match Siril's output."""
    import cv2
    from astropy.io import fits

    m = sample_module
    for i, s in enumerate([(0, 0), (7, 3), (-4, 9)], 1):
        img = m.frame(*s)
        hdr = fits.Header({"ROWORDER": order})
        fits.writeto(tmp_path / f"f_{i:05d}.fit", (img if order == "TOP-DOWN" else img[::-1]).copy(), hdr)
    run("convert f\nsetref f_ 1\nregister f_\n", tmp_path)
    mats = read_registration(tmp_path / "f_.seq", 200, top_down_files=order == "TOP-DOWN")
    for k, (dx, dy) in ((1, (7, 3)), (2, (-4, 9))):
        np.testing.assert_allclose(mats[k][:2, 2], (-dx, -dy), atol=0.1)
        frame, _ = read_fits(tmp_path / f"f_{k + 1:05d}.fit")
        siril_out, _ = read_fits(tmp_path / f"r_f_{k + 1:05d}.fit")
        warped = cv2.warpAffine(frame, mats[k][:2], (200, 200))
        np.testing.assert_allclose(warped[20:-20, 20:-20], siril_out[20:-20, 20:-20], atol=0.01)


@pytest.mark.parametrize("roworder", ["BOTTOM-UP", "TOP-DOWN"])
@pytest.mark.parametrize("height", [64, 63])
def test_siril_reads_bayerpat_for_the_top_down_image(tmp_path, height, roworder):
    """Siril's debayer of a frame written by `write_fits` (bottom-up on disk, BAYERPAT of the top-down array) puts the
    red sites in red: BAYERPAT describes the top-down image, as `write_fits` and `debayer.bilinear` assume. Only the
    even height tells the two readings apart (turning an odd number of rows over keeps each row's parity); the odd
    one checks that nothing else shifts. Siril's default debayer settings."""
    cfa = np.full((height, 64), 0.1, np.float32)
    cfa[0::2, 0::2] = 0.8  # the red sites of an RGGB sensor, top-down
    write_fits(tmp_path / "cfa.fit", cfa, fits.Header({"ROWORDER": roworder}), bayer="RGGB")
    run("convert db -debayer -out=out\n", tmp_path)
    rgb, _ = read_fits(next((tmp_path / "out").glob("db_*.fit*")))
    r, g, b = (rgb[4:-4, 4:-4, c].mean() for c in range(3))
    assert r == pytest.approx(0.8, abs=0.01) and g == pytest.approx(0.1, abs=0.01) and b == pytest.approx(0.1, abs=0.01)


@pytest.mark.parametrize("norm", ["add", "addscale", "mul", "mulscale"])
def test_siril_stacks_with_each_normalisation(tmp_path, norm):
    from rawsky import siril

    rng = np.random.default_rng(0)
    for i in range(5):
        write_fits(tmp_path / f"s{i + 1:05d}.fit", (0.2 + 0.01 * rng.standard_normal((64, 64, 3))).astype(np.float32))
    siril.run("link s -out=.\n" + siril.stack_command("s_", "o", normalisation=norm) + "\n", tmp_path, retries=0)
    assert (tmp_path / "o.fit").is_file()


@pytest.mark.parametrize("colour", [False, True])
def test_siril_weighs_registered_subs_by_write_fits_weight(tmp_path, colour):
    """Each sub alone carries a bright square, so the stack shows the weight Siril gave it. The subs are equally noisy
    and shifted by part-pixels: Siril's own noise weights, read after registration, are then far from equal."""
    from rawsky import siril

    rng = np.random.default_rng(1)
    h, w = 300, 700
    want = np.array([1.0, 0.17, 0.65, 0.059, 0.333])
    shifts = [(0, 0), (0.5, 0.5), (3.25, -2.5), (-4.5, 1.1), (7.5, 6.5)]
    px, py = 100 + 120 * np.arange(5), 150
    stars = np.c_[rng.uniform(20, w - 20, 120), rng.uniform(20, h - 20, 120), 10 ** rng.uniform(-1.3, -0.3, 120)]
    stars = stars[np.hypot(stars[:, :1] - px, stars[:, 1:2] - py).min(1) > 45]
    y, x = np.mgrid[:h, :w]
    for i, (dx, dy) in enumerate(shifts):
        img = 0.02 + rng.normal(0, 0.001, (h, w))
        for sx, sy, f in stars:
            img += f * np.exp(-((x - sx - dx) ** 2 + (y - sy - dy) ** 2) / (2 * 1.6**2))
        img[(abs(x - px[i] - dx) < 20) & (abs(y - py - dy) < 20)] += 0.05
        img = (np.stack([img] * 3, -1) if colour else img).astype(np.float32)
        write_fits(tmp_path / f"s_{i + 1:05d}.fit", img, weight=want[i])
    siril.run("register s_ -2pass\nsetref s_ 1\nseqapplyreg s_ -prefix=r_ -framing=current\n"
              + stack_command("r_s_", "given", weight="nbstack", rejection="n") + "\n"
              + stack_command("r_s_", "noise", rejection="n") + "\n", tmp_path)

    def weights(name):
        out = read_fits(tmp_path / f"{name}.fit")[0]
        out = out[..., 1] if colour else out
        v = np.array([np.median(out[py - 8 : py + 9, c - 8 : c + 9]) for c in px]) - np.median(out)
        return v / v.sum()

    np.testing.assert_allclose(weights("given"), want / want.sum(), atol=0.005)
    noise = weights("noise")
    assert noise.max() / noise.min() > 2  # equal subs: if Siril reads the noise before registration one day, use it
