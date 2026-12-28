# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The gallery's figure saver, in its own module so Sphinx can pickle its configuration."""

from sphinx_gallery.scrapers import matplotlib_scraper


def tight_scraper(*args, **kwargs):
    """sphinx-gallery's matplotlib scraper, saving with bbox_inches="tight": with square images, both tight and
    constrained layout can leave a title a pixel or two above the figure's top edge."""
    return matplotlib_scraper(*args, bbox_inches="tight", **kwargs)
