# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Siril bridge: FITS in/out, registration, stack command, script runner."""

import os
import shutil
from pathlib import Path


def find_siril() -> Path:
    """Siril CLI from RAWSKY_SIRIL, else siril-cli on PATH."""
    env = os.environ.get("RAWSKY_SIRIL")
    if env:
        p = Path(env)
        if not p.is_file():
            raise FileNotFoundError(f"RAWSKY_SIRIL points at a missing file: {p}")
        return p
    found = shutil.which("siril-cli")
    if found is None:
        raise FileNotFoundError("siril-cli not found: set RAWSKY_SIRIL or add it to PATH")
    return Path(found)
