# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""fetch downloads a dataset once from a local server, checks its sha256, unpacks it and reads its manifest."""

import functools
import hashlib
import http.server
import json
import sys
import threading
import zipfile
from pathlib import Path

import pytest

from rawsky import datasets

MANIFEST = {"name": "tiny", "object": "test field", "camera": "G9", "lens": "62 mm", "site": "near Barcelona",
            "home": True, "notes": "two lights, a dark, a stack", "clock_note": "camera clock approximate",
            "files": [{"path": "lights/l1.fit", "kind": "light", "sha256": "0"},
                      {"path": "lights/l2.fit", "kind": "light", "sha256": "0"},
                      {"path": "darks/d1.fit", "kind": "dark", "sha256": "0"},
                      {"path": "stacks/s.fit", "kind": "stack", "sha256": "0"},
                      {"path": "masks/m.fit", "kind": "mask", "sha256": "0"}]}


def build_zip(folder, manifest=MANIFEST, extra=b""):
    z = folder / f"{manifest['name']}.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr(f"{manifest['name']}/manifest.json", json.dumps(manifest))
        for f in manifest["files"]:
            zf.writestr(f"{manifest['name']}/{f['path']}", b"data" + extra)
    return z


@pytest.fixture
def server(tmp_path, monkeypatch):
    """Serves tmp_path/served over HTTP; registry and cache point at tmp_path. Yields the list of requested paths."""
    served = tmp_path / "served"
    served.mkdir()
    z = build_zip(served)
    registry = tmp_path / "registry.txt"
    registry.write_text(f"# name sha256\n{z.name} {hashlib.sha256(z.read_bytes()).hexdigest()}\n", encoding="utf-8")
    requests = []

    class Handler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a):
            requests.append(self.path)

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=str(served)))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    monkeypatch.setenv("RAWSKY_DATA_URL", f"http://127.0.0.1:{httpd.server_port}/")
    monkeypatch.setenv("RAWSKY_DATA_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(datasets, "REGISTRY_FILE", registry)
    yield requests
    httpd.shutdown()
    httpd.server_close()


def test_fetch_returns_the_manifests_files_by_kind(server):
    d = datasets.fetch("tiny")
    assert [p.name for p in d.lights] == ["l1.fit", "l2.fit"]
    assert [p.name for p in d.darks] == ["d1.fit"] and [p.name for p in d.stacks] == ["s.fit"]
    assert d.flats == d.biases == d.catalogues == d.gaia == ()
    assert [p.name for p in d.masks] == ["m.fit"]
    assert all(p.read_bytes() == b"data" for p in d.lights + d.darks + d.stacks)
    assert (d.name, d.site, d.notes, d.clock_note) == ("tiny", "near Barcelona", MANIFEST["notes"], MANIFEST["clock_note"])


def test_a_second_fetch_does_not_download(server):
    datasets.fetch("tiny")
    datasets.fetch("tiny")
    assert len(server) == 1


@pytest.mark.parametrize("lost", ["manifest.json", "lights/l2.fit"])
def test_an_interrupted_unzip_is_redone_from_the_kept_zip(server, lost):
    d = datasets.fetch("tiny")
    (d.root / lost).unlink()  # what an unzip cut off part way leaves behind
    d = datasets.fetch("tiny")
    assert all(p.read_bytes() == b"data" for p in d.lights + d.darks + d.stacks + d.masks)
    assert len(server) == 1  # the zip was kept: no second download


def test_a_changed_zip_raises_naming_the_dataset_and_keeps_nothing(server, tmp_path):
    build_zip(tmp_path / "served", extra=b"changed")
    with pytest.raises(ValueError, match=r"'tiny'.*sha256") as e:
        datasets.fetch("tiny")
    assert str(tmp_path / "cache") in str(e.value)
    assert not (tmp_path / "cache" / "tiny.zip").exists()


def test_an_unknown_name_lists_the_known_ones(server):
    with pytest.raises(ValueError, match=r"'nope'.*\('tiny',\)"):
        datasets.fetch("nope")
    assert datasets.names() == ("tiny",)


def test_a_cache_path_with_a_space_and_an_accent_works(server, tmp_path, monkeypatch):
    monkeypatch.setenv("RAWSKY_DATA_DIR", str(tmp_path / "mis datos ñ"))
    d = datasets.fetch("tiny")
    assert "mis datos ñ" in str(d.root) and d.lights[0].read_bytes() == b"data"


def test_an_unknown_kind_in_the_manifest_raises(server, tmp_path):
    bad = dict(MANIFEST, files=[{"path": "x/y.fit", "kind": "flatdark", "sha256": "0"}])
    z = build_zip(tmp_path / "served", bad)
    datasets.REGISTRY_FILE.write_text(f"{z.name} {hashlib.sha256(z.read_bytes()).hexdigest()}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="flatdark"):
        datasets.fetch("tiny")


def test_without_pooch_the_error_says_what_to_install(server, monkeypatch):
    monkeypatch.setitem(sys.modules, "pooch", None)
    with pytest.raises(ImportError, match=r"pip install \"pooch>=1.9\""):
        datasets.fetch("tiny")


def test_a_url_pooch_cannot_use_is_not_called_a_hash_mismatch(server, monkeypatch, tmp_path):
    monkeypatch.setenv("RAWSKY_DATA_URL", f"{tmp_path / 'served'}/")  # a folder, not a URL
    with pytest.raises(ValueError) as e:
        datasets.fetch("tiny")
    assert "sha256" not in str(e.value) and "protocol" in str(e.value)


def test_the_shipped_registry_names_the_eight_datasets():
    assert datasets.names() == ("m42", "m42_30s", "m42_2s5", "horsehead", "horsehead_raw", "double_cluster", "pleiades",
                                "m33")
    assert Path(datasets.REGISTRY_FILE).parent == Path(datasets.__file__).parent
