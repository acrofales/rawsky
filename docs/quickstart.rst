Quickstart
==========

Install
-------

rawsky is not on PyPI yet. Install it from a clone, with the extras you need:

Linux and macOS:

.. code-block:: bash

   git clone https://github.com/acrofales/rawsky
   cd rawsky
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -e ".[examples]"

Windows (PowerShell):

.. code-block:: powershell

   git clone https://github.com/acrofales/rawsky
   cd rawsky
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -e ".[examples]"

Extras: ``examples`` (pooch and matplotlib: the datasets and the gallery), ``gaia`` (astroquery, to query the Gaia
archive when you have no cache file), ``docs`` (to build these pages), ``dev`` (tests and linting).

Folder names with spaces or non-ASCII characters are fine: the gallery is built on Windows with its data cache and
temporary files in such a folder.

**Siril.** The examples that start from raw subs, and ``rawsky.siril.run``, call Siril 1.4's command-line program.
Install `Siril <https://siril.org>`_ and point ``RAWSKY_SIRIL`` at its ``siril-cli``, or put it on your ``PATH``.

Linux (add the line to your shell's startup file, such as ``~/.bashrc``, to keep it; skip it if ``siril-cli`` is
already on your ``PATH``, as a package install puts it):

.. code-block:: bash

   export RAWSKY_SIRIL=/path/to/siril-cli   # for example from an AppImage or a build of your own

macOS (Siril's command-line program is inside the app; add the line to ``~/.zshrc`` to keep it):

.. code-block:: bash

   export RAWSKY_SIRIL=/Applications/Siril.app/Contents/MacOS/siril-cli

Windows (PowerShell):

.. code-block:: powershell

   $env:RAWSKY_SIRIL = "C:\Program Files\Siril\bin\siril-cli.exe"   # this window only
   setx RAWSKY_SIRIL "C:\Program Files\Siril\bin\siril-cli.exe"     # new windows from now on

Those examples write 1 to 5 GB of temporary files, removed when they finish (after a failure, when Python exits), and refuse to start with less
than 6 GB free on that drive.

**StarNet.** rawsky doesn't depend on StarNet and never runs it, but a star layer and a starless layer from
StarNet (or any star remover) are strongly recommended: stars and nebula are then coloured on their own and put back
together with one white. The functions that take them:

- :func:`rawsky.stars.colour.colour_stars` (``star_layer``) and :meth:`rawsky.stars.colour.Painter.apply` /
  :meth:`~rawsky.stars.colour.Painter.paint` (``star_layer``) paint the stars' measured colours onto the star layer.
- :func:`rawsky.stars.colour.sun_gains` (and ``colour_stars``' ``result.gains``) gives the white balance to multiply
  the starless layer by, so ``starless * result.gains + result.image`` puts the two back together.
- :func:`rawsky.agreement.weighted_colour` takes a starless image. :func:`rawsky.agreement.measure` takes, as its
  ``reference``, the starless stack's brightness above the sky: an (H, W) array, such as its channels' mean,
  smoothed, minus the sky.

The star and starless layers are what StarNet gives when run on the linear stack: (H, W, 3) float arrays, linear (not stretched),
on the same pixel grid and in the same flux units as the stack. The star layer is stars only, its sky 0 (the
stack minus the starless layer); the starless layer keeps the sky. The star colours themselves are measured on the
stack before star removal (``img``), never on the star layer: StarNet redraws stars, and on M33 its star layer
doubled the measurement's scatter.

**Data.** :func:`rawsky.datasets.fetch` downloads each example dataset once (a zip of a few tens to a few hundred MB),
checks its hash and keeps it with its unpacked files (about 1.7 GB for all eight). ``RAWSKY_DATA_DIR`` moves the
cache; zips copied into it are checked and used instead of downloaded. ``RAWSKY_DATA_URL`` downloads from another web
server (a URL ending in ``/``).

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

   pip install -e ".[docs]"
   sphinx-build -W --keep-going -b html -d docs/_build/doctrees docs docs/_build/html

The examples that need Siril run when the build finds it (``RAWSKY_SIRIL``, else ``siril-cli`` on your ``PATH``);
without it they show their code but no figures. They take about 15 minutes and up to 5 GB of temporary files. To
build the pages quickly, without running any example, add ``-D plot_gallery=0``.
