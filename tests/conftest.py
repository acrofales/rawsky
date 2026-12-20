# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import pytest


def pytest_collection_modifyitems(items):
    marked = [i for i in items if "siril" in i.keywords]
    if not marked:
        return
    from rawsky.siril import find_siril

    try:
        find_siril()
    except FileNotFoundError as e:
        skip = pytest.mark.skip(reason=f"Siril not found: {e}")
        for i in marked:
            i.add_marker(skip)
