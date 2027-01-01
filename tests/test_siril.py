# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import shutil
import subprocess
import warnings
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from rawsky.siril import (
    SirilError,
    disk_guard,
    find_siril,
    read_fits,
    read_registration,
    run,
    stack_command,
    write_fits,
    wrong_matches,
)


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
    write_fits(tmp_path / "a.fit", img, header=fits.Header({"EXPTIME": 30.0}))
    with fits.open(tmp_path / "a.fit") as h:
        raw, hdr = h[0].data, h[0].header
    assert raw.shape == (3, 6, 8)
    np.testing.assert_array_equal(raw[1], img[::-1, :, 1])  # rows reversed on disk
    assert hdr["ROWORDER"] == "BOTTOM-UP"
    back, bh = read_fits(tmp_path / "a.fit")
    assert back.dtype == np.float32
    np.testing.assert_array_equal(back, img)
    assert bh["EXPTIME"] == 30.0
    mono = img[..., 0]
    write_fits(tmp_path / "m.fit", mono, bayer="RGGB")
    back, bh = read_fits(tmp_path / "m.fit")
    np.testing.assert_array_equal(back, mono)
    assert bh["BAYERPAT"] == "RGGB"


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


@pytest.fixture
def fake_run(monkeypatch):
    """make(log, code, seen) -> subprocess.run replaced: Siril "prints" `log` and exits with `code`; `seen` gets the args and script."""

    def make(log, code=0, seen=None):
        def fake(args, **kw):
            assert isinstance(args, list) and "shell" not in kw
            if seen is not None:
                seen["args"] = args
                seen["script"] = Path(args[args.index("-s") + 1]).read_text()
            return subprocess.CompletedProcess(args, code, stdout=log, stderr="")

        monkeypatch.setattr(subprocess, "run", fake)

    return make


def test_run_prepends_header(fake_run, tmp_path, monkeypatch):
    seen = {}
    fake_run("log: all good\n", seen=seen)
    out = run("convert f\n", tmp_path, siril=tmp_path / "siril-cli.exe")
    assert seen["script"] == "requires 1.4.0\nset32bits\nconvert f\n"
    assert seen["args"][0] == str(tmp_path / "siril-cli.exe")
    assert str(tmp_path) in seen["args"]
    assert "all good" in out


@pytest.mark.parametrize("phrase", ["ignoring weights", "allowed only with"])
def test_run_raises_on_phrase(fake_run, tmp_path, monkeypatch, phrase):
    fake_run(f"log: Warning: {phrase} here\n")
    with pytest.raises(SirilError, match=phrase):
        run("x\n", tmp_path, siril="siril")


def test_run_allow(fake_run, tmp_path, monkeypatch):
    fake_run("log: -weight allowed only with rejection\n")
    assert run("x\n", tmp_path, siril="siril", allow=("with rejection",))


def test_run_raises_on_exit(fake_run, tmp_path, monkeypatch):
    fake_run("log: boom\n", code=1)
    with pytest.raises(SirilError, match="boom"):
        run("x\n", tmp_path, siril="siril")


def test_read_registration_sample():
    mats = read_registration(Path(__file__).parent / "data" / "sample.seq", 200)
    assert len(mats) == 5
    assert all(m.dtype == np.float64 and m.shape == (3, 3) for m in mats[:4])
    np.testing.assert_array_equal(mats[0], np.eye(3))
    shifted = np.array([[1, 0, -7], [0, 1, -3], [0, 0, 1]], float)
    for k in (1, 2, 3):
        np.testing.assert_allclose(mats[k], shifted, atol=1e-6)
    assert mats[4] is None


@pytest.fixture
def fake_disk(monkeypatch):
    """make(free_gb) -> shutil.disk_usage replaced: the disk has `free_gb` GB free."""

    def make(free_gb):
        monkeypatch.setattr(
            shutil, "disk_usage", lambda p: (10**12, 0, int(free_gb * 1e9))
        )

    return make


def test_disk_guard(fake_disk, tmp_path, monkeypatch):
    fake_disk(5.9)
    with pytest.raises(OSError):
        disk_guard(tmp_path)
    fake_disk(6.1)
    disk_guard(tmp_path)


_ID = "1 0 0 0 1 0 0 0 1"
_SH = "1 0 -7 0 1 -3 0 0 1"


@pytest.fixture
def seq_file(tmp_path):
    """make(s_line, rlines) -> a Siril .seq file with that S line and registration lines, in tmp_path."""

    def make(s_line, rlines):
        p = tmp_path / "x.seq"
        p.write_text(s_line + "\nL 1\n" + "\n".join(rlines) + "\n")
        return p

    return make


def test_read_registration_colour_layer(seq_file, tmp_path):
    p = seq_file("S 'my seq' 1 3 3 5 0 6 0 0 0",
        [f"R1 4 4 0.9 0 0.003 20 H {_ID}", f"R1 4 4 0.9 0 0.003 20 H {_SH}", "R1 0 0 0 0 0 0 H 0 0 0 0 0 0 0 0 0"],
    )
    mats = read_registration(p, 200)
    np.testing.assert_array_equal(mats[0], np.eye(3))
    np.testing.assert_allclose(mats[1], [[1, 0, -7], [0, 1, -3], [0, 0, 1]])
    assert mats[2] is None


def test_read_registration_first_registered_layer(seq_file, tmp_path):
    p = seq_file("S 'f_' 1 2 2 5 0 6 0 0 0",
        ["R0 0 0 0 0 0 0 H 0 0 0 0 0 0 0 0 0", "R0 0 0 0 0 0 0 H 0 0 0 0 0 0 0 0 0"]
        + [f"R1 4 4 0.9 0 0.003 20 H {_ID}", f"R1 4 4 0.9 0 0.003 20 H {_SH}"],
    )
    mats = read_registration(p, 200)  # R1, not R0 and not a concatenation
    assert len(mats) == 2 and mats[1][0, 2] == -7


def test_read_registration_ambiguous_reference(seq_file, tmp_path):
    p = seq_file("S 'f_' 1 4 4 5 3 6 0 0 0",
        [f"R1 4 4 0.9 0 0.003 20 H {_ID}"] + [f"R1 4 4 0.9 0 0.003 20 H {_SH}"] * 3,
    )
    with pytest.raises(ValueError, match="setref"):
        read_registration(p, 200)


def test_read_registration_none(seq_file, tmp_path):
    with pytest.raises(ValueError, match="registration"):
        read_registration(seq_file("S 'f_' 1 1 1 5 0 6 0 0 0", ["I 1 1"]), 200)


_R = [f"R1 4 4 0.9 0 0.003 20 H {_ID}", f"R1 4 4 0.9 0 0.003 20 H {_SH}"]


@pytest.mark.parametrize("ref", [-1, 2])
def test_read_registration_reference_out_of_range(seq_file, tmp_path, ref):
    with pytest.raises(ValueError, match="reference"):
        read_registration(seq_file(f"S 'f_' 1 2 2 5 {ref} 6 0 0 0", _R[::-1]), 200)


def test_read_registration_truncated(seq_file, tmp_path):
    with pytest.raises(ValueError, match="3 images"):
        read_registration(seq_file("S 'f_' 1 3 3 5 0 6 0 0 0", _R), 200)


def test_read_registration_no_s_line(tmp_path):
    p = tmp_path / "x.seq"
    p.write_text("\n".join(_R) + "\n")
    with pytest.raises(ValueError, match="S line"):
        read_registration(p, 200)


def test_read_registration_unregistered_reference(seq_file, tmp_path):
    rows = ["R1 0 0 0 0 0 0 H 0 0 0 0 0 0 0 0 0", *_R]
    with pytest.raises(ValueError, match="not registered"):
        read_registration(seq_file("S 'f_' 1 3 3 5 0 6 0 0 0", rows), 200)


def test_write_refuses_nan(tmp_path):
    img = np.ones((4, 4), np.float32)
    img[1, 1] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        write_fits(tmp_path / "n.fit", img)


def test_read_registration_top_down_files(seq_file, tmp_path):
    """Frames stored TOP-DOWN: Siril's H is in flipped rows, ours is F @ H @ F with F: y -> 199 - y."""
    seq = seq_file("S 'f_' 1 2 2 5 0 6 0 0 0", [f"R0 4 4 0.9 0 0.003 20 H {_ID}", "R0 4 4 0.9 0 0.003 20 H 1 0.5 -7 0.25 1 3 0 0 1"])
    np.testing.assert_allclose(
        read_registration(seq, 200, top_down_files=True)[1], [[1, -0.5, 92.5], [-0.25, 1, -3], [0, 0, 1]]
    )


def test_run_relative_workdir(fake_run, tmp_path, monkeypatch):
    """Siril changes directory first, so both paths must be absolute."""
    seen = {}
    fake_run("ok\n", seen=seen)
    (tmp_path / "rel").mkdir()
    monkeypatch.chdir(tmp_path)
    run("x\n", "rel", siril="siril")
    args = [str(a) for a in seen["args"]]
    assert str(tmp_path / "rel") in args and str(tmp_path / "rel" / "rawsky.ssf") in args


def test_write_refuses_inf(tmp_path):
    with pytest.raises(ValueError, match="NaN or inf"):
        write_fits(tmp_path / "i.fit", np.full((4, 4), np.inf, np.float32))


def test_read_fits_compressed(tmp_path):
    """Siril's `setcompress 1` puts the image in HDU 1; masks (exact zeros) must survive."""
    img = np.random.default_rng(0).normal(0.02, 1e-3, (64, 80, 3)).astype(np.float32)
    img[10:20] = 0
    write_fits(tmp_path / "a.fit", img, expect_zeros=True)
    with fits.open(tmp_path / "a.fit") as h:
        fits.CompImageHDU(h[0].data, h[0].header, compression_type="RICE_1", quantize_level=16, quantize_method=2).writeto(
            tmp_path / "a.fit.fz"
        )
    back, hdr = read_fits(tmp_path / "a.fit.fz")
    assert back.shape == img.shape and hdr["ROWORDER"] == "BOTTOM-UP"
    np.testing.assert_array_equal(back == 0, img == 0)
    np.testing.assert_allclose(back, img, atol=1e-4)


@pytest.fixture
def fake_exit_codes(monkeypatch):
    """make(codes) -> subprocess.run replaced: one call per exit code in `codes`; returns the list of calls made."""

    def make(codes):
        calls = []

        def fake(args, **kw):
            calls.append(args)
            return subprocess.CompletedProcess(args, codes[len(calls) - 1], stdout="log: x\n", stderr="")

        monkeypatch.setattr(subprocess, "run", fake)
        return calls

    return make


def test_run_retries_access_violation(fake_exit_codes, tmp_path, monkeypatch):
    """Siril 1.4.5 rarely dies with 0xC0000005 while it computes weights; the same script then works."""
    calls = fake_exit_codes([3221225477, 3221225477, 0])
    with pytest.warns(UserWarning, match="crashed"):
        run("x\n", tmp_path, siril="siril")
    assert len(calls) == 3


def test_run_gives_up_after_retries(fake_exit_codes, tmp_path, monkeypatch):
    calls = fake_exit_codes([3221225477] * 5)
    with pytest.warns(UserWarning), pytest.raises(SirilError, match="3221225477"):
        run("x\n", tmp_path, siril="siril")
    assert len(calls) == 3


def test_run_does_not_retry_real_errors(fake_exit_codes, tmp_path, monkeypatch):
    calls = fake_exit_codes([1, 0])
    with pytest.raises(SirilError):
        run("x\n", tmp_path, siril="siril")
    assert len(calls) == 1


def test_read_registration_rebase(seq_file, tmp_path):
    """After `register -2pass`, `setref` renames the reference but the matrices stay relative to Siril's own choice."""
    turned = "-1 0 101 0 -1 51 0 0 1"
    p = seq_file("S 'f_' 1 4 4 5 1 6 0 0 0",
        [f"R1 4 4 0.9 0 0.003 20 H {h}" for h in (_ID, turned, _SH)] + ["R1 0 0 0 0 0 0 H 0 0 0 0 0 0 0 0 0"],
    )
    with pytest.raises(ValueError, match="rebase"):
        read_registration(p, 200)
    a, b, c, d = read_registration(p, 200, rebase=True)
    np.testing.assert_allclose(b, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(a @ [10, 20, 1], [91, 31, 1])  # old reference -> new one: the same half turn
    np.testing.assert_allclose(c @ [10, 20, 1], [98, 34, 1])
    assert d is None


def test_run_retry_starts_from_a_clean_folder(tmp_path, monkeypatch):
    """`convert` takes every image in the folder: what a crashed run left behind must not become input of the retry."""
    (tmp_path / "light.raw").write_text("raw")
    (tmp_path / "old").mkdir()
    seen = []

    def siril(cmd, **kw):
        seen.append(sorted(p.name for p in tmp_path.iterdir() if p.suffix != ".ssf"))
        (tmp_path / "b_00001.fit").write_text("half")
        (tmp_path / "old" / "s_00001.fit").write_text("half")
        (tmp_path / "made").mkdir(exist_ok=True)  # a folder the crashed run made: not input to convert, left alone
        return subprocess.CompletedProcess(cmd, 3221225477 if len(seen) == 1 else 0, "", "")

    monkeypatch.setattr(subprocess, "run", siril)
    with pytest.warns(UserWarning, match="crashed"):
        run("convert b\n", tmp_path, siril="siril")
    assert seen == [["light.raw", "old"], ["light.raw", "made", "old"]]
    assert (tmp_path / "b_00001.fit").exists() and (tmp_path / "light.raw").exists()


def _similarity(scale, deg, shift=(0.0, 0.0), centre=(2604, 1952)):
    c, s = scale * np.cos(np.radians(deg)), scale * np.sin(np.radians(deg))
    a = np.array([[c, -s], [s, c]])
    return np.vstack([np.c_[a, np.array(centre) - a @ centre + shift], [0, 0, 1]])


def test_wrong_matches_finds_fits_no_camera_can_make():
    """A fit that shrinks every star onto one point 'matches' them all: a star count cannot see it."""
    good = [np.eye(3), _similarity(1.001, 180, (40, -60)), _similarity(1.0, 25, (2000, 300)), None]
    collapsed = _similarity(1e-4, 12)
    mirrored = np.array([[-1, 0, 5207], [0, 1, 0], [0, 0, 1.0]])
    squashed = np.diag([1.0, 0.7, 1.0])
    tilted = np.array([[1, 0, 0], [0, 1, 0], [2e-4, 0, 1.0]])  # right in one corner only
    mats = good + [collapsed, mirrored, squashed, tilted, _similarity(1.1, 0), np.full((3, 3), np.nan)]
    assert wrong_matches(mats, (3904, 5208)) == [4, 5, 6, 7, 8, 9]
    assert wrong_matches([_similarity(1.1, 0)], (3904, 5208), tol=0.2) == []


def test_wrong_matches_accepts_a_wide_field_that_drifted():
    """75 mm lens, untracked: 2000 px of drift tilts the sky plane by 0.1 rad, a real change of scale."""
    f, a = 20000.0, 0.1
    k = np.array([[f, 0, 2304], [0, f, 1732], [0, 0, 1.0]])
    turn = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    h = k @ turn @ np.linalg.inv(k)
    assert wrong_matches([h / h[2, 2]], (3464, 4608)) == []


def test_find_siril_on_path(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in ("siril-cli.exe", "siril-cli"):
        (bin_dir / name).write_bytes(b"")
        (bin_dir / name).chmod(0o755)
    monkeypatch.delenv("RAWSKY_SIRIL", raising=False)
    monkeypatch.setenv("PATH", str(bin_dir))
    assert find_siril().parent == bin_dir


def test_run_rejects_negative_retries(tmp_path, monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("Siril must not run"))
    with pytest.raises(ValueError, match="retries"):
        run("x\n", tmp_path, siril="siril", retries=-1)


def test_write_fits_refuses_a_bayer_pattern_that_is_not_one(tmp_path):
    from rawsky import siril

    with pytest.raises(ValueError, match="RGB"):
        siril.write_fits(tmp_path / "x.fit", np.ones((4, 4), np.float32), bayer="RGBG")


def test_read_fits_on_a_file_with_no_image_says_so(tmp_path):
    from astropy.io import fits

    from rawsky import siril

    fits.PrimaryHDU().writeto(tmp_path / "empty.fit")
    with pytest.raises(ValueError, match="no image"):
        siril.read_fits(tmp_path / "empty.fit")


def test_read_registration_needs_the_height_only_for_top_down_files(tmp_path):
    from rawsky import siril

    seq = tmp_path / "r_.seq"
    seq.write_text("S 'r_' 1 2 2 0 0 1 0 0\nL 1\nI 1 1\nR1 1 0 0 0 0 H 1 0 0 0 1 0 0 0 1\nI 2 1\n"
                   "R1 1 0 0 0 0 H 1 0 5 0 1 3 0 0 1\n")
    assert siril.read_registration(seq)[1][0, 2] == 5
    with pytest.raises(ValueError, match="height"):
        siril.read_registration(seq, top_down_files=True)


def test_stack_command_takes_siril_rejection_and_its_two_parameters():
    """Checked on Siril 1.4.5: every method but none needs its two numbers (`rej m` alone fails); percentile and
    generalized ESD take fractions; none takes nothing."""
    from rawsky import siril

    assert siril.stack_command("r_", "out") == "stack r_ rej w 3 3 -norm=add -weight=noise -32b -out=out"
    assert " rej s 2.5 4 " in siril.stack_command("r_", "out", rejection="s", rej_params=(2.5, 4))
    assert " rej p 0.2 0.1 " in siril.stack_command("r_", "out", rejection="p", rej_params=(0.2, 0.1))
    assert " rej n -norm" in siril.stack_command("r_", "out", rejection="n")
    assert siril.stack_command("r_", "o", rejection=siril.Rejection.LINEAR) == siril.stack_command("r_", "o", rejection="l")
    with pytest.raises(ValueError, match="rejection"):
        siril.stack_command("r_", "out", rejection="x")
    with pytest.raises(ValueError, match="rej_params"):
        siril.stack_command("r_", "out", rej_params=(0, 3))
    with pytest.raises(ValueError, match="rej_params"):
        siril.stack_command("r_", "out", rej_params=(5,))
    # Siril's own defaults where 3 3 is out of range (its message: "between 0 and 1, default is 0.2 and 0.1")
    assert " rej p 0.2 0.1 " in siril.stack_command("r_", "out", rejection="p")
    assert " rej g 0.3 0.05 " in siril.stack_command("r_", "out", rejection="g")
    with pytest.raises(ValueError, match="between 0 and 1"):
        siril.stack_command("r_", "out", rejection="g", rej_params=(3, 3))


@pytest.mark.parametrize("call", ["gaia", "ew", "w2p"])
def test_a_wcs_or_a_header_without_plate_solution_is_refused_clearly(call, tmp_path):
    from astropy.coordinates import SkyCoord
    from astropy.wcs import WCS

    from rawsky import siril, streaks
    from rawsky.stars import gaia

    f = {"gaia": lambda h: gaia.stars(h, (100, 100), g_max=12, epoch=2016.0, cache=tmp_path / "c.ecsv"),
         "ew": lambda h: streaks.ew_angle(h, (100, 100)),
         "w2p": lambda h: siril.world_to_pixel(h, SkyCoord(0, 0, unit="deg"), 100)}[call]
    with pytest.raises(TypeError, match="header"):
        f(WCS(naxis=2))
    with pytest.raises(ValueError, match="plate solution"):
        f(fits.Header({"EXPTIME": 30.0}))


def test_write_fits_drops_the_bayer_pattern_from_rgb(tmp_path):
    """An RGB frame written with its CFA's header must not say it is still a Bayer mosaic."""
    from astropy.io import fits

    from rawsky import siril

    hdr = fits.Header({"BAYERPAT": "RGGB", "XBAYROFF": 0, "YBAYROFF": 0, "EXPTIME": 30.0})
    siril.write_fits(tmp_path / "rgb.fit", np.ones((4, 4, 3), np.float32), hdr)
    _, back = siril.read_fits(tmp_path / "rgb.fit")
    assert "BAYERPAT" not in back and "XBAYROFF" not in back and back["EXPTIME"] == 30.0
    with pytest.raises(ValueError, match="RGB"):
        siril.write_fits(tmp_path / "x.fit", np.ones((4, 4, 3), np.float32), bayer="RGGB")


def test_write_fits_keeps_a_top_down_files_row_order_and_plate_solution(tmp_path):
    """Read, process, write: a file stored top-down stays top-down, so its plate solution still fits its rows."""
    from astropy.wcs import WCS

    from rawsky import siril

    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [60.0, 20.0]
    w.wcs.crpix = [100.5, 100.5]
    w.wcs.cdelt = [-2 / 3600, 2 / 3600]
    h = w.to_header()
    h["ROWORDER"] = "TOP-DOWN"
    img = np.full((200, 200), 0.1, np.float32)
    img[30, 60] = 0.9
    fits.PrimaryHDU(img, h).writeto(tmp_path / "td.fit")
    data, hdr = siril.read_fits(tmp_path / "td.fit")
    sky = WCS(hdr).pixel_to_world(60, 30)
    siril.write_fits(tmp_path / "again.fit", data, hdr)
    data2, hdr2 = siril.read_fits(tmp_path / "again.fit")
    assert data2[30, 60] == np.float32(0.9)
    x, y = siril.world_to_pixel(hdr2, sky, data2.shape[0])
    assert x == pytest.approx(60) and y == pytest.approx(30)


def test_world_to_pixel_wants_the_header_not_a_wcs():
    from astropy.coordinates import SkyCoord
    from astropy.wcs import WCS

    from rawsky import siril

    with pytest.raises(TypeError, match="header"):
        siril.world_to_pixel(WCS(naxis=2), SkyCoord(0, 0, unit="deg"), 100)


def test_stack_command_takes_sirils_normalisation():
    from rawsky import siril

    assert " -norm=add " in siril.stack_command("r_", "out")
    for n in siril.Normalisation:
        assert f" -norm={n.value} " in siril.stack_command("r_", "out", normalisation=n)
    assert " -norm=mulscale " in siril.stack_command("r_", "out", normalisation="mulscale")
    with pytest.raises(ValueError, match="normalisation must be one of"):
        siril.stack_command("r_", "out", normalisation="bogus")  # Siril itself would stack without normalising


def test_stack_command_takes_the_normalisations_name_in_any_case():
    from rawsky import siril

    assert " -norm=mulscale " in siril.stack_command("r_", "out", normalisation="MULSCALE")


def test_write_fits_weight_is_the_image_count_siril_weighs_by(tmp_path):
    from rawsky import siril

    img = np.full((8, 8), 0.1, np.float32)
    siril.write_fits(tmp_path / "a.fit", img, weight=0.25)
    data, header = siril.read_fits(tmp_path / "a.fit")
    assert header["STACKCNT"] == 2500
    siril.write_fits(tmp_path / "b.fit", data, header)  # rewritten with its header (a masked sub): the weight stays
    assert siril.read_fits(tmp_path / "b.fit")[1]["STACKCNT"] == 2500
    siril.write_fits(tmp_path / "c.fit", data, header, weight=1)
    assert siril.read_fits(tmp_path / "c.fit")[1]["STACKCNT"] == 10000
    assert header["STACKCNT"] == 2500  # the caller's header is not changed


@pytest.mark.parametrize("weight", [0, -1, float("nan"), float("inf"), 0.00001, 1e6])
def test_write_fits_refuses_a_weight_siril_cannot_hold(tmp_path, weight):
    from rawsky import siril

    with pytest.raises(ValueError, match="weight"):
        siril.write_fits(tmp_path / "a.fit", np.full((8, 8), 0.1, np.float32), weight=weight)
    assert not (tmp_path / "a.fit").exists()
