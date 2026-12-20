# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import warnings

import numpy as np
import pytest
from astropy.io import fits

from rawsky.siril import find_siril, read_fits, stack_command, write_fits


def test_find_siril_env(tmp_path, monkeypatch):
    exe = tmp_path / "siril-cli.exe"
    exe.write_bytes(b"")
    monkeypatch.setenv("RAWSKY_SIRIL", str(exe))
    assert find_siril() == exe


def test_find_siril_env_missing(tmp_path, monkeypatch):
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "siril-cli.exe").write_bytes(b"")
    (fake / "siril-cli").write_bytes(b"")
    monkeypatch.setenv("PATH", str(fake))
    monkeypatch.setenv("RAWSKY_SIRIL", str(tmp_path / "nope.exe"))
    with pytest.raises(FileNotFoundError):
        find_siril()


def test_find_siril_nothing(monkeypatch):
    monkeypatch.delenv("RAWSKY_SIRIL", raising=False)
    monkeypatch.setenv("PATH", "")
    with pytest.raises(FileNotFoundError):
        find_siril()


def test_fits_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    img = rng.random((6, 8, 3), dtype=np.float32) + 1
    write_fits(tmp_path / "a.fit", img, header=fits.Header({"EXPTIME": 30.0}), bayer="RGGB")
    with fits.open(tmp_path / "a.fit") as h:
        raw, hdr = h[0].data, h[0].header
    assert raw.shape == (3, 6, 8)
    np.testing.assert_array_equal(raw[1], img[::-1, :, 1])  # rows reversed on disk
    assert hdr["ROWORDER"] == "BOTTOM-UP"
    assert hdr["BAYERPAT"] == "RGGB"
    back, bh = read_fits(tmp_path / "a.fit")
    assert back.dtype == np.float32
    np.testing.assert_array_equal(back, img)
    assert bh["EXPTIME"] == 30.0
    mono = img[..., 0]
    write_fits(tmp_path / "m.fit", mono)
    np.testing.assert_array_equal(read_fits(tmp_path / "m.fit")[0], mono)


def test_read_fits_row_order(tmp_path):
    a = np.arange(6, dtype=np.float32).reshape(2, 3) + 1
    for order, expect in (("TOP-DOWN", a), ("BOTTOM-UP", a[::-1]), (None, a[::-1])):
        hdr = fits.Header()
        if order:
            hdr["ROWORDER"] = order
        fits.writeto(tmp_path / "r.fit", a, hdr, overwrite=True)
        np.testing.assert_array_equal(read_fits(tmp_path / "r.fit")[0], expect)


def test_write_refuses_uint16(tmp_path):
    with pytest.raises(TypeError):
        write_fits(tmp_path / "u.fit", np.ones((4, 4), np.uint16))


def test_write_warns_on_zeros(tmp_path):
    img = np.ones((100, 100), np.float32)
    img[:2] = 0  # 2 % zeros
    with pytest.warns(UserWarning, match="zeros"):
        write_fits(tmp_path / "z.fit", img)


def test_write_expect_zeros_silent(tmp_path):
    img = np.ones((100, 100), np.float32)
    img[:2] = 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        write_fits(tmp_path / "z.fit", img, expect_zeros=True)


def test_stack_command():
    assert stack_command("f_", "out") == (
        "stack f_ rej w 3 3 -norm=add -weight=noise -32b -out=out"
    )
    assert stack_command("f_", "out", weight="nbstack") == (
        "stack f_ rej w 3 3 -norm=add -weight=nbstack -32b -out=out"
    )


def test_stack_command_bad_weight():
    with pytest.raises(ValueError):
        stack_command("f_", "out", weight="wfwhm")
