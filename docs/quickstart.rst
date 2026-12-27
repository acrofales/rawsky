Quickstart
==========

Install
-------

rawsky is not on PyPI yet. Install it from a clone, with the extras you need:

.. code-block:: text

   git clone https://github.com/acrofales/rawsky
   cd rawsky
   python -m venv .venv
   .venv\Scripts\pip install -e ".[examples]"      (Linux/macOS: .venv/bin/pip)

Extras: ``examples`` (pooch and matplotlib: the datasets and the gallery), ``gaia`` (astroquery, to query the Gaia
archive when you have no cache file), ``docs`` (to build these pages), ``dev`` (tests and linting).

On Windows, folder names with spaces or non-ASCII characters are fine: the gallery is built with its data cache and
temporary files in such a folder.

**Siril.** The examples that start from raw subs, and ``rawsky.siril.run``, call Siril 1.4's command-line program.
Install `Siril <https://siril.org>`_ and point ``RAWSKY_SIRIL`` at it. On Windows, in PowerShell:

.. code-block:: text

   $env:RAWSKY_SIRIL = "C:\Program Files\Siril\bin\siril-cli.exe"      (this window only)
   setx RAWSKY_SIRIL "C:\Program Files\Siril\bin\siril-cli.exe"        (new windows from now on)

Those examples write 1 to 5 GB of temporary files, removed when they finish.

**StarNet** is not needed: rawsky never runs it. Functions that take a star layer (``star_layer`` in
:func:`rawsky.stars.colour.colour_stars`) take one you made yourself, with StarNet or anything else.

**Data.** :func:`rawsky.datasets.fetch` downloads each example dataset once (a zip of a few tens to a few hundred MB),
checks its hash and keeps it. The datasets are not published yet: until they are, ``fetch`` fails with a download
error. ``RAWSKY_DATA_DIR`` moves the cache; ``RAWSKY_DATA_URL`` fetches from elsewhere, such as
a local copy of the zips.

A first measurement
-------------------

Are the star colours in a stack right? Measure each star's colour on the stack, at the positions Gaia gives, and
score the colours against Gaia's BP-RP (about two minutes):

.. code-block:: python

   from astropy.time import Time
   from rawsky import datasets
   from rawsky.siril import read_fits
   from rawsky.stars import checks, colour, gaia

   d = datasets.fetch("double_cluster")
   img, header = read_fits(d.stacks[0])
   stars = gaia.stars(header, img.shape, g_max=15, epoch=Time(header["DATE-OBS"]), cache=d.gaia[0])
   result = colour.colour_stars(img, stars, score_g_max=13)
   card = checks.report_card(result.t, stars["bp_rp"][result.fluxes.index], white=0.0, nn=result.fluxes.nn)
   print(f"{card.n} stars, {100 * card.wrong:.1f} % on the wrong side of white, Spearman {card.spearman:.2f}")

The :doc:`gallery <auto_examples/index>` shows this and the other corrections with their figures, and the
:doc:`guides` say which one fixes which problem.

Building these pages
--------------------

.. code-block:: text

   pip install -e ".[docs,examples]"
   sphinx-build -W --keep-going -b html docs docs/_build/html

Without ``RAWSKY_SIRIL`` the examples that need Siril are listed but not run.
