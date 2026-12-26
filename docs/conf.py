# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Sphinx configuration. Build: sphinx-build -W --keep-going -b html docs docs/_build/html"""

project = "rawsky"
author = "Andrew (acrofales)"
copyright = "2026, rawsky contributors"

extensions = ["sphinx.ext.autodoc", "sphinx.ext.napoleon", "sphinx.ext.viewcode"]
napoleon_google_docstring = False
napoleon_use_param = False  # types such as "(n,) array" read as text, not as links to some field called n
napoleon_use_rtype = False
autodoc_member_order = "bysource"
autodoc_typehints = "none"  # the docstrings' Parameters sections give types and units
default_role = "code"  # `name` in a docstring is code (a parameter, field or call), shown as such

exclude_patterns = ["_build", "superpowers"]
html_theme = "pydata_sphinx_theme"
html_theme_options = {"github_url": "https://github.com/acrofales/rawsky"}
