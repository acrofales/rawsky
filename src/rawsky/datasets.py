# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Small real datasets for the examples: raw subs or stacks from one to a few nights, fetched once and kept.

Each dataset is one zip, a rawsky GitHub release asset, named in ``datasets_registry.txt`` with its sha256.
`fetch` downloads it with pooch, checks the hash, unpacks it next to the zip and reads its ``manifest.json``, which
lists every file by kind (light, dark, flat, bias, stack, catalogue, gaia, mask) and says where and how it was shot.
A second `fetch` finds the files in the cache and downloads nothing. The cache keeps each zip and its unpacked files
(about 1.7 GB for all eight): an unzip cut off part way is redone from the kept zip.

Assumes the release assets and the registry agree. Where it fails: a download cut off, or an asset changed after
the registry was written, does not match the sha256 and raises, keeping nothing; with no network only datasets
already in the cache can be fetched. Needs pooch 1.9 or later (the ``examples`` extra: ``pip install -e ".[examples]"``
from a checkout).

Usage:

>>> from rawsky import datasets
>>> datasets.names()
>>> d = datasets.fetch("m42")
>>> d.lights[:2], d.darks[:1], d.notes

``RAWSKY_DATA_DIR`` moves the cache (default: the system's cache folder, under ``rawsky``); zips already copied into
it are checked and used, not downloaded. ``RAWSKY_DATA_URL`` downloads from another web server (a URL pooch can download
from, ending in ``/``), such as ``python -m http.server`` run in a folder of the zips.
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path

DATA_URL = "https://github.com/andrew-koster/rawsky/releases/download/data-v1/"
"""Where the zips are: the rawsky release that holds the example data."""
# One line per dataset, ``<name>.zip <sha256>``; ``#`` starts a comment. A comment, not a docstring: autodoc would
# print the installed path on the docs site.
REGISTRY_FILE = Path(__file__).with_name("datasets_registry.txt")
_KIND_FIELD = {"light": "lights", "dark": "darks", "flat": "flats", "bias": "biases", "stack": "stacks",
               "catalogue": "catalogues", "gaia": "gaia", "mask": "masks"}


@dataclass(frozen=True)
class Dataset:
    """A fetched dataset: its files by kind (empty tuples where it has none) and its notes."""

    name: str
    root: Path
    """The unpacked folder, holding ``manifest.json``."""
    lights: tuple = ()
    darks: tuple = ()
    flats: tuple = ()
    biases: tuple = ()
    stacks: tuple = ()
    catalogues: tuple = ()
    gaia: tuple = ()
    masks: tuple = ()
    """Pixels to use (1) and leave out (0), as the measurement the dataset reproduces made them."""
    site: str = ""
    """Where it was shot: a dark site's name, or "near Barcelona" for home sessions (location stripped)."""
    notes: str = ""
    clock_note: str = ""
    """How far to trust the frames' times (camera clocks are set by hand)."""


def _registry():
    rows = (ln.split("#")[0].split() for ln in REGISTRY_FILE.read_text(encoding="utf-8").splitlines())
    return {r[0].removesuffix(".zip"): r[1] for r in rows if r}


def names() -> tuple[str, ...]:
    """The datasets `fetch` knows, in registry order."""
    return tuple(_registry())


def fetch(name: str) -> Dataset:
    """Download (once), check and unpack dataset `name`; return its files and notes.

    Parameters
    ----------
    name : str
        One of `names`.

    Raises ValueError for an unknown name, a download that does not match its sha256 (nothing is kept), or a
    manifest with an unknown kind of file; ImportError without pooch; FileNotFoundError or KeyError for a zip that is
    not a rawsky dataset (no ``manifest.json``, or one without ``files`` and ``kind``).

    >>> d = fetch("horsehead")
    >>> len(d.lights), d.site
    """
    reg = _registry()
    if name not in reg:
        raise ValueError(f"no dataset {name!r}; known: {tuple(reg)}")
    try:
        import pooch
    except ImportError:
        raise ImportError('rawsky.datasets needs pooch 1.9 or later: pip install "pooch>=1.9"') from None
    cache = Path(os.environ.get("RAWSKY_DATA_DIR") or pooch.os_cache("rawsky"))
    url = os.environ.get("RAWSKY_DATA_URL") or DATA_URL
    try:
        pooch.retrieve(f"{url}{name}.zip", f"sha256:{reg[name]}", fname=f"{name}.zip", path=cache,
                       processor=pooch.Unzip(), progressbar=False)
    except ValueError as e:
        if "does not match the known hash" not in str(e):  # pooch's own words; anything else is not a hash problem
            raise ValueError(f"dataset {name!r} from {url!r}: {e}") from None
        raise ValueError(f"dataset {name!r}: the download does not match its sha256 (cut off, or the file changed); "
                         f"nothing was kept in {cache}. Fetch again; if it persists, update rawsky. ({e})") from None
    root = cache / f"{name}.zip.unzip" / name
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    files = {f: [] for f in _KIND_FIELD.values()}
    for f in manifest["files"]:
        if f["kind"] not in _KIND_FIELD:
            raise ValueError(f"dataset {name!r}: unknown kind {f['kind']!r} in its manifest; known: {tuple(_KIND_FIELD)}")
        files[_KIND_FIELD[f["kind"]]].append(root / f["path"])
    return Dataset(name, root, **{k: tuple(v) for k, v in files.items()}, site=manifest.get("site", ""),
                   notes=manifest.get("notes", ""), clock_note=manifest.get("clock_note", ""))
