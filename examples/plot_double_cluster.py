# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
Star colour against Gaia: the Double Cluster
============================================

A camera without white balance records each star's colour, but stretching, debayering and star removal bend it.
`rawsky.stars.colour.colour_stars` measures every star's colour on the linear stack, at the star's Gaia position,
and paints it back. Gaia only says where the stars are and which ones are Sun-like; the colour is the image's own.

The Double Cluster holds blue giants and red supergiants side by side, so the whole BP-RP range is on one frame.
"""

import matplotlib.pyplot as plt
import numpy as np
from astropy.time import Time

from rawsky import datasets
from rawsky.siril import read_fits
from rawsky.stars import checks, colour, gaia

d = datasets.fetch("double_cluster")
img, header = read_fits(d.stacks[0])
print(d.notes)

# %%
# Gaia positions on the image: the stack carries a plate solution, and the dataset a cache of the stars to G 15, so
# nothing is queried. Stars are measured to G 13; the fit also takes the stars two magnitudes fainter, which
# overlap them.

score_g = 13.0
stars = gaia.stars(header, img.shape, g_max=score_g + 2, epoch=Time(header["DATE-OBS"]), cache=d.gaia[0])
result = colour.colour_stars(img, stars, score_g_max=score_g)
card = checks.report_card(result.t, stars["bp_rp"][result.fluxes.index], white=0.0, nn=result.fluxes.nn)
print(f"{card.n} stars scored: {100 * card.wrong:.1f} % on the wrong side of white, Spearman {card.spearman:.2f}")

# %%
# Each star's measured colour ``t`` = ln(B/R) relative to white (bluer above 0, redder below) against its Gaia
# BP-RP, where larger is redder: the falling line is the right way round. ``card.spearman`` measures how well the
# order holds; the scatter is the measurement's own.

scored = stars[result.fluxes.index]
fig, ax = plt.subplots(figsize=(6, 4))
ax.scatter(scored["bp_rp"], result.t, s=4, alpha=0.5)
ax.axhline(0, color="0.5", lw=0.8)
ax.set(xlabel="Gaia BP-RP (mag)", ylabel="measured colour t", title="Double Cluster: colour on the image vs Gaia")
fig.tight_layout()

# %%
# Before and after on the cluster core: the linear stack with the white from the Sun-like stars, and the stars
# painted in their measured colours. Most of the deep blue round the bright stars in the stack is the refractor's
# blue halo (it brings blue to a slightly different focus), not their colour: measured as each star's total light,
# the hot stars come out pale blue, and the red giants stay orange.


def stretch(rgb, gains=(1, 1, 1)):
    x = np.asarray(rgb, np.float32) * np.asarray(gains, np.float32)
    sky = np.median(x[::8, ::8], axis=(0, 1))
    x = np.arcsinh(np.clip(x - sky, 0, None) / (20 * x[::8, ::8, 1].std() / 100))
    return np.clip(x / np.percentile(x, 99.5), 0, 1)


box = np.s_[350:850, 650:1150]
fig, axes = plt.subplots(1, 2, figsize=(9, 4.6))
panels = ((img, result.gains, "stack, Sun-like stars white"),
          (result.image, (1, 1, 1), "stars painted in their measured colour"))  # result.image is on that white already
for ax, (im, gains, title) in zip(axes, panels):
    ax.imshow(stretch(im[box], gains))
    ax.set(title=title, xticks=[], yticks=[])
fig.tight_layout()
