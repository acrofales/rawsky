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
from rawsky.stars.photometry import FitSettings

CACHE_G = 15.0  # the dataset's Gaia cache holds stars to this G magnitude (gaia.stars refuses to go deeper)
FIT_DEPTH = FitSettings().fit_depth  # the fit also takes stars this much fainter than the scored ones (library default)
# The figures below (crop box, stretch, which single stars are shown, stamp size) only decide what the pictures
# show, not the measurement; they were chosen to make the colours visible on this frame and were not measured.

d = datasets.fetch("double_cluster")
img, header = read_fits(d.stacks[0])
print(d.notes)

# %%
# Gaia positions on the image: the stack carries a plate solution, and the dataset a cache of the stars to G 15, so
# nothing is queried. Stars are measured to G 13; the fit also takes the stars two magnitudes fainter, which
# overlap them.

score_g = CACHE_G - FIT_DEPTH  # G 13: the deepest score this cache allows (the author's own runs scored to G 14
#                                with a deeper cache)
stars = gaia.stars(header, img.shape, g_max=score_g + FIT_DEPTH, epoch=Time(header["DATE-OBS"]), cache=d.gaia[0])
result = colour.colour_stars(img, stars, score_g_max=score_g)
card = checks.report_card(result.t, stars["bp_rp"][result.fluxes.index], white=0.0, nn=result.fluxes.nn)
print(f"{card.n} stars scored: {100 * card.wrong:.1f} % on the wrong side of white, Spearman {card.spearman:.2f}")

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
fig, axes = plt.subplots(1, 2, figsize=(9, 4.6), layout="constrained")
panels = ((img, result.gains, "stack, Sun-like stars white"),
          (result.image, (1, 1, 1), "stars painted in their measured colour"))  # result.image is on that white already
for ax, (im, gains, title) in zip(axes, panels):
    ax.imshow(stretch(im[box], gains))
    ax.set(title=title, xticks=[], yticks=[])

# %%
# Single stars from blue to red, as Gaia orders them (BP-RP under each). In the stack the hot stars sit in a blue halo
# and every core reads warm; painted, each star has one colour, and the order runs from blue through white to orange.
# ``card.spearman`` above says how well that order holds over all the scored stars.

scored = stars[result.fluxes.index]
h, w = img.shape[:2]
ok = ((scored["g"] < 10) & (result.fluxes.nn > 25) & np.isfinite(scored["bp_rp"])
      & (scored["x"] > 30) & (scored["y"] > 30) & (scored["x"] < w - 30) & (scored["y"] < h - 30))
cand = np.flatnonzero(ok)
pick = []
for target in (0.0, 0.3, 0.6, 0.82, 1.2, 1.8, 2.6):  # blue to red; 0.82 is the Sun
    k = cand[np.argmin(np.abs(scored["bp_rp"][cand] - target))]
    if k not in pick:
        pick.append(k)


def stamp(im, gains, x, y):
    x = np.asarray(im[int(y) - 20:int(y) + 21, int(x) - 20:int(x) + 21], np.float32) * np.asarray(gains, np.float32)
    x = np.clip(x - np.median(np.r_[x[0], x[-1], x[:, 0], x[:, -1]], axis=0), 0, None)
    return np.sqrt(np.clip(x / x.max(), 0, 1))  # each star to its own peak: its colour, not its brightness


fig, axes = plt.subplots(2, len(pick), figsize=(1.6 * len(pick), 3.6), layout="constrained")
for k, i in enumerate(pick):
    s = scored[i]
    axes[0, k].imshow(stamp(img, result.gains, s["x"], s["y"]))
    axes[1, k].imshow(stamp(result.image, (1, 1, 1), s["x"], s["y"]))
    axes[1, k].set_xlabel(f"BP-RP {s['bp_rp']:.2f}")
axes[0, 0].set_ylabel("stack")
axes[1, 0].set_ylabel("painted")
for ax in axes.flat:
    ax.set(xticks=[], yticks=[])
