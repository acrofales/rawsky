# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Sphinx configuration. Build: sphinx-build -W --keep-going -b html -d docs/_build/doctrees docs docs/_build/html"""

import os
import sys

import pooch
from sphinx.ext.napoleon.docstring import NumpyDocstring

from rawsky.siril import find_siril

sys.path.insert(0, os.path.dirname(__file__))  # for _gallery: docs/ is not a package

project = "rawsky"
author = "Andrew Koster"
copyright = "2026, rawsky contributors"
pooch.get_logger().setLevel("WARNING")  # the examples' download messages name local folders

extensions = ["sphinx.ext.autodoc", "sphinx.ext.napoleon", "sphinx.ext.viewcode", "sphinx_gallery.gen_gallery"]
_SIRIL_EXAMPLES = ("plot_m42", "plot_m42_hdr", "plot_horsehead")  # start from raw subs: they need Siril
sphinx_gallery_conf = {
    "examples_dirs": "../examples",
    "gallery_dirs": "auto_examples",
    "image_scrapers": ("_gallery.tight_scraper",),  # by name: Sphinx caches only picklable config
    "capture_repr": (),  # printed output only, not the repr of a block's last value (matplotlib objects)
}
try:  # Siril as rawsky.siril finds it: RAWSKY_SIRIL, else siril-cli on PATH
    find_siril()
except FileNotFoundError as e:
    print(f"{e}: skipping the examples that need Siril ({', '.join(_SIRIL_EXAMPLES)})")
    _SIRIL = False
else:
    _SIRIL = True
# executed: every plot_ example, or without Siril all but those (listed with their code, no figures);
# matched against the path: either separator, for Windows. -D plot_gallery=0 runs none.
sphinx_gallery_conf["filename_pattern"] = r"[\\/]plot_" if _SIRIL else rf"[\\/](?!{'|'.join(_SIRIL_EXAMPLES)})plot_"
napoleon_google_docstring = False
# napoleon reads an attribute docstring's first line as "type: description", splitting at its first colon; ours are
# prose (the types are in the code), so read them whole. ponytail: private napoleon API (Sphinx 9.2); if a Sphinx
# release renames it, the build fails here rather than garbling 70-odd entries.
assert hasattr(NumpyDocstring, "_parse_attribute_docstring"), "napoleon changed: see the comment above"
NumpyDocstring._parse_attribute_docstring = lambda self: NumpyDocstring(self._consume_to_end(), self._config).lines()
napoleon_use_param = False  # types such as "(n,) array" read as text, not as links to some field called n
napoleon_use_rtype = False
autodoc_member_order = "bysource"
autodoc_typehints = "none"  # the docstrings' Parameters sections give types and units
default_role = "code"  # `name` in a docstring is code (a parameter, field or call), shown as such

exclude_patterns = ["_build", "_gallery.py", "superpowers", "auto_examples/*.ipynb", "auto_examples/*.py", "auto_examples/*.zip"]
html_theme = "pydata_sphinx_theme"
html_theme_options = {
    "github_url": "https://github.com/andrew-koster/rawsky",
    "logo": {"image_light": "_static/logo-light.png", "image_dark": "_static/logo-dark.png"},
}
html_static_path = ["_static"]
html_favicon = "_static/favicon.png"
