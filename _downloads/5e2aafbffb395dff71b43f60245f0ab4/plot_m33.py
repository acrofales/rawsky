# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
Which colour is real? Two nights of M33
=======================================

Faint colour in a stack is part signal, part noise, and a saturation boost cannot tell them apart. Two stacks of
the same target from independent subs (two nights, or odd and even subs) can: colour that both show is real,
colour only one shows is noise. `rawsky.agreement.measure` scores this per scale and brightness, and
`weighted_colour` keeps only the share both agree on. `at_positions` tests small features (H II regions) at the
positions a catalogue gives, against the disk around them.
"""

import re

import matplotlib.pyplot as plt
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.wcs.utils import proj_plane_pixel_scales

from rawsky import agreement, datasets
from rawsky.siril import plate_solution, read_fits, world_to_pixel

d = datasets.fetch("m33")
(a, ha), (b, _) = (read_fits(p) for p in d.stacks)  # 7+8 Dec and 9 Dec, registered on one grid
mask = read_fits(d.masks[0])[0] > 0  # both stacks cover the pixel, stars left out
print(d.notes)

# %%
# Agreement per brightness band (in sky sigma) and scale band (px). M33's arms are small in this frame, so a cell
# is accepted with 14 independent patches instead of the default 28 (its r then scatters by about 0.29).

ag = agreement.measure(a, b, mask, settings=agreement.AgreementSettings(min_patches=14))
for row in ag.table():
    share = "n/a (too few patches)" if np.isnan(row.r) else f"{row.share:.2f}"
    print(f"{row.index}  {row.level_lo:5g}-{row.level_hi:<5g} sigma  {row.scale_lo:4g}-{row.scale_hi:<4g} px  real share {share}")

# %%
# The two nights' average, and its colour rebuilt from only what both nights agree on: brightness kept, colour
# only ever removed.

mean = (a + b) / 2
clean = agreement.weighted_colour(mean, ag)


def stretch(rgb, ref):
    sky = np.median(ref[::8, ::8], axis=(0, 1))
    s = ref[::8, ::8, 1].std()
    x = np.arcsinh(np.clip(rgb - sky, 0, None) / s)
    return np.clip(x / np.percentile(np.arcsinh(np.clip(ref - sky, 0, None) / s), 99.5), 0, 1)


def boost(rgb, k=2.5):  # a strong saturation boost, which shows noise colour as plainly as real colour
    lum = rgb.mean(2, keepdims=True)
    return np.clip(lum + k * (rgb - lum), 0, 1)


disk = np.s_[515:1115, 600:1400]  # the inner disk and arms
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
for ax, im, t in zip(axes, (mean, clean), ("average of both nights", "colour both nights agree on")):
    ax.imshow(boost(stretch(im[disk], mean)))
    ax.set(title=t + ", saturation x2.5", xticks=[], yticks=[])

# %%
# H II regions at Relano et al. (2013) positions: each region against the ring of disk round it, pooled, in both
# nights, with random positions as the null. Aperture radii are the catalogue's own (Rad, arcsec).

rows = [ln.split("\t") for ln in d.catalogues[0].read_text(encoding="latin1").splitlines()]
rows = [r for r in rows if len(r) > 8 and re.match(r"\s*\d+$", r[0])]
sky = SkyCoord([r[2] for r in rows], [r[3] for r in rows], unit=("hourangle", "deg"))
x, y = world_to_pixel(ha, sky, a.shape[0])
arcsec_per_px = proj_plane_pixel_scales(plate_solution(ha)).mean() * 3600
radius = np.array([float(r[4]) for r in rows]) / arcsec_per_px
p = agreement.at_positions(a, b, x, y, radius, mask)
for i, night in enumerate(("7+8 Dec", "9 Dec")):
    print(f"{night}: e excess {p.excess[i, 1]:+.3f} +- {p.sigma[i, 1]:.3f} (null {p.null_excess[i, 1]:+.3f} +- "
          f"{p.null_sigma[i, 1]:.3f}), {p.used.sum()} of {len(rows)} regions measured")

fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
ax.imshow(stretch(mean, mean)[..., 1], cmap="gray")
for xi, yi, ri, u in zip(x, y, radius, p.used):
    ax.add_patch(plt.Circle((xi, yi), ri, fill=False, color="tab:red" if u else "tab:gray", lw=0.8))
ax.set(title="Relano 2013 H II regions (red: measured)", xticks=[], yticks=[])
