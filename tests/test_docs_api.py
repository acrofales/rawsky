# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The API pages list every public module, so autodoc cannot skip one quietly."""

import pkgutil
import re
from pathlib import Path

import rawsky

API = Path(__file__).parents[1] / "docs" / "api.rst"


def public_modules():
    for m in pkgutil.walk_packages(rawsky.__path__, "rawsky."):
        if not any(part.startswith("_") for part in m.name.split(".")):
            yield m.name


def test_every_public_module_has_an_api_page():
    documented = set(re.findall(r"^\.\. automodule:: (\S+)", API.read_text(encoding="utf-8"), re.MULTILINE))
    missing = sorted(set(public_modules()) - documented)
    assert not missing, f"no automodule in docs/api.rst for: {missing}"
