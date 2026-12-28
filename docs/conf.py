# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Sphinx configuration. Build: sphinx-build -W --keep-going -b html -d docs/_build/doctrees docs docs/_build/html"""

import os

import pooch
from sphinx_gallery.scrapers import matplotlib_scraper

project = "rawsky"
author = "acrofales"
copyright = "2026, rawsky contributors"
pooch.get_logger().setLevel("WARNING")  # the examples' download messages name local folders



class _TightScraper:
    """sphinx-gallery's matplotlib scraper, saving with bbox_inches="tight": with square images, both tight and
    constrained layout can leave a title a pixel or two above the figure's top edge."""

    def __repr__(self):  # sphinx-gallery keys its cache on the config's repr
        return "_TightScraper"

    def __call__(self, *args, **kwargs):
        return matplotlib_scraper(*args, bbox_inches="tight", **kwargs)


extensions = ["sphinx.ext.autodoc", "sphinx.ext.napoleon", "sphinx.ext.viewcode", "sphinx_gallery.gen_gallery"]
_SIRIL_EXAMPLES = ("plot_m42", "plot_m42_hdr", "plot_horsehead")  # start from raw subs: they need Siril
sphinx_gallery_conf = {
    "examples_dirs": "../examples",
    "gallery_dirs": "auto_examples",
    "image_scrapers": (_TightScraper(),),
    # executed: every plot_ example, or without Siril all but those (listed with their code, no figures)
    # matched against the path: either separator, for Windows
    "filename_pattern": r"[\\/]plot_" if os.environ.get("RAWSKY_SIRIL") else rf"[\\/](?!{'|'.join(_SIRIL_EXAMPLES)})plot_",
}
if not os.environ.get("RAWSKY_SIRIL"):
    print(f"RAWSKY_SIRIL is not set: skipping the examples that need Siril ({', '.join(_SIRIL_EXAMPLES)})")
napoleon_google_docstring = False
napoleon_use_param = False  # types such as "(n,) array" read as text, not as links to some field called n
napoleon_use_rtype = False
autodoc_member_order = "bysource"
autodoc_typehints = "none"  # the docstrings' Parameters sections give types and units
default_role = "code"  # `name` in a docstring is code (a parameter, field or call), shown as such

exclude_patterns = ["_build", "superpowers", "auto_examples/*.ipynb", "auto_examples/*.py", "auto_examples/*.zip"]
html_theme = "pydata_sphinx_theme"
html_theme_options = {"github_url": "https://github.com/acrofales/rawsky"}
