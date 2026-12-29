# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import tomllib
from pathlib import Path

import rawsky

ROOT = Path(__file__).resolve().parents[1]


def test_version():
    assert rawsky.__version__ == "0.1.0"


def test_version_matches_pyproject_and_citation():
    """bump-my-version edits all three; a file it misses would ship the wrong version."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    citation = next(line.split(":", 1)[1].strip() for line in (ROOT / "CITATION.cff").read_text(encoding="utf-8").splitlines()
                    if line.startswith("version:"))
    assert rawsky.__version__ == project == citation
