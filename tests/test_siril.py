# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import pytest

from rawsky.siril import find_siril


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
