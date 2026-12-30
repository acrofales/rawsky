# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
Rays round bright stars: the Pleiades
=====================================

Long exposures through a small refractor throw thin straight rays out of every bright star: they come from the
optics, not the sky. The Merope nebula's striations look much like them, so a blur or a star mask that hides the
rays hides the nebula too. `rawsky.stars.rays` unwraps the image round each star, takes out only what is thin in
angle and long in radius, and leaves the nebula, field stars and trails.
"""

import matplotlib.pyplot as plt
import numpy as np
from astropy.time import Time

from rawsky import datasets
from rawsky.siril import read_fits
from rawsky.stars import colour, gaia, rays
from rawsky.stars.photometry import FitSettings, StarFit
from rawsky.stars.psf import Psf, PsfSettings

d = datasets.fetch("pleiades")
img, header = read_fits(d.stacks[0])
print(d.notes)

# %%
# Which stars have rays, and how far they reach: the saturation level and sky noise come from the PSF measurement,
# as `rays.find_ray_stars` expects.
#
# The defaults are a light touch: they take out only rays well above the noise, near the brightest stars, because
# every pixel changed is a pixel that can go wrong. To show the method clearly this example is bolder: rays are
# followed down to 0.3 sky sigma instead of 1 and out to 400 px from the star instead of 250, stars whose clipped
# core reaches 3 px from their centre are treated instead of 6, every positive ray is taken out (``ray_sigma=0``),
# and the median over angle is wider (10 px of arc instead of 6). Wider still, and the median over angle starts
# taking the nebula's striations with the rays.

stars = gaia.stars(header, img.shape, g_max=15, epoch=Time(header["DATE-OBS"]), cache=d.gaia[0])
model = Psf.measure(img, stars[stars["g"] <= 13], PsfSettings())
find = rays.RayFindSettings(extent_sigma=0.3, min_clip_px=3.0, max_r=400)
todo = rays.find_ray_stars(img, stars, sat=model.sat, noise=model.noise.mean(), settings=find)
print(f"{len(todo)} stars with rays; brightest G {todo['g'][0]:.1f}, rays out to {todo['r_out'][0]:.0f} px")
clean = rays.derays_stars(img, todo, stars, settings=rays.DeraySettings(ray_sigma=0.0, arc_px=10.0))

# %%
# Before and after round the four brightest treated stars, and what was taken out. The nebula stays.


# The white comes from the image's own Sun-like stars (Gaia BP-RP near the Sun's), as in the Double Cluster example.
fluxes = StarFit(model, FitSettings()).measure(img, stars, score_g_max=13)
gains = colour.sun_gains(fluxes.flux, stars["bp_rp"][fluxes.index], fluxes.nn)
sky = np.median(img[::8, ::8], axis=(0, 1))
scale = 0.01 * (np.percentile(img[::8, ::8, 1], 99.9) - sky[1]) * gains[1]  # bright: the rays are faint
cap = ((model.sat - sky) * gains).min()  # clipped in every channel: white after the white balance, not pink


def stretch(rgb):
    x = np.clip((rgb - sky) * gains, 0, cap) / scale
    return np.clip(np.arcsinh(x * 30) / np.arcsinh(30), 0, 1)


fig, axes = plt.subplots(4, 3, figsize=(9, 12), layout="constrained")
for row, s in zip(axes, todo[:4]):
    r = int(min(s["r_out"], 250))
    y0, x0 = int(s["y"]), int(s["x"])
    box = np.s_[max(y0 - r, 0):y0 + r, max(x0 - r, 0):x0 + r]
    removed = (img - clean)[box].mean(2)
    row[0].imshow(stretch(img[box]))
    row[1].imshow(stretch(clean[box]))
    row[2].imshow(removed, cmap="gray", vmin=0, vmax=np.percentile(removed, 99.5) or 1)
    row[0].set_ylabel(f"G {s['g']:.1f}")
for ax, t in zip(axes[0], ("stack", "rays removed", "what was taken out")):
    ax.set_title(t)
for ax in axes.flat:
    ax.set(xticks=[], yticks=[])
