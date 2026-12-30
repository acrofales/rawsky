# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
A core that clips: HDR from 2.5 s and 30 s subs of M42
======================================================

30 s subs bring out the Orion Nebula's faint outer wings but burn out its core, the Trapezium region. 2.5 s subs
keep the core. `rawsky.hdr.merge` fits the short stack's scale to the long one where both are valid, and fills the
long stack's clipped areas from the short one through soft ramps, so no seam shows.

This example starts from raw subs and needs Siril 1.4 (``RAWSKY_SIRIL``, or ``siril-cli`` on ``PATH``). It writes about 1.5 GB of temporary
files, removed at the end (or, if a step fails, when Python exits).
"""

import atexit
import shutil
import tempfile
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from astropy.stats import mad_std

from rawsky import datasets, hdr, siril
from rawsky.debayer import bilinear
from rawsky.stars.psf import PsfSettings

# The camera's daylight white (R, G, B), normalised to green: LibRaw's colour data for the Panasonic G9, as rawpy
# reports it (``daylight_whitebalance`` of the G9's RW2 files: 2.359, 0.939, 1.562). The stacks are raw camera
# colour, in which green is much the most sensitive: without this they come out green.
DAYLIGHT = np.array([2.359, 0.939, 1.562]) / 0.939

work = Path(tempfile.mkdtemp(prefix="rawsky_m42_hdr_"))
atexit.register(shutil.rmtree, work, ignore_errors=True)  # also when a step fails
siril.disk_guard(work)


def stack(name):
    """Calibrate (Siril), debayer (rawsky), register and stack (Siril) one dataset's subs."""
    d = datasets.fetch(name)
    w = work / name
    (w / "lights").mkdir(parents=True)
    for p in d.lights:
        shutil.copy(p, w / "lights")
    for p in (*d.darks, *d.flats):
        shutil.copy(p, w)
    siril.run("convert light\ncalibrate light_ -dark=../master_dark -flat=../master_flat -cfa -equalize_cfa\n", w / "lights")
    (w / "s").mkdir()
    for i in range(len(d.lights)):
        img, h = siril.read_fits(w / "lights" / f"pp_light_{i + 1:05d}.fit")
        # 2.5 s subs have dark sky that calibrates to 0 in places; Siril leaves those pixels out of the stack, which
        # lifts the faintest sky a little. The merge takes the sky from the 30 s stack, so it does not matter here.
        siril.write_fits(w / "s" / f"s_{i + 1:05d}.fit", bilinear(img, h.pop("BAYERPAT")), header=h, expect_zeros=True)
    shutil.rmtree(w / "lights")
    siril.run("register s_ -2pass\nseqapplyreg s_ -prefix=r_ -framing=current\n" + siril.stack_command("r_s_", f"../../{name}"), w / "s")
    shutil.rmtree(w)
    return len(d.lights), float(siril.read_fits(d.lights[0])[1]["EXPTIME"])


n_short, t_short = stack("m42_2s5")
n_long, t_long = stack("m42_30s")
print(f"{n_short} x {t_short} s and {n_long} x {t_long} s stacked")

# %%
# The two stacks are aligned to each other (the long one is the reference), then merged.

pair = work / "pair"
pair.mkdir()
shutil.move(work / "m42_30s.fit", pair / "h_00001.fit")
shutil.move(work / "m42_2s5.fit", pair / "h_00002.fit")
siril.run("setref h_ 1\nregister h_\nseqapplyreg h_ -prefix=r_ -framing=current\n", pair)
long_, short = (siril.read_fits(pair / f"r_h_{i:05d}.fit")[0] for i in (1, 2))
shutil.rmtree(work)

s = PsfSettings()
sat = np.array([np.percentile(long_[..., c], s.sat_percentile) for c in range(3)]) * s.sat_fraction  # the plateau
sat_short = np.array([np.percentile(short[..., c], s.sat_percentile) for c in range(3)]) * s.sat_fraction
cover = (short != 0).all(2) & (long_ != 0).all(2)
img, source, fits = hdr.merge([(short, t_short, n_short * t_short / 60), (long_, t_long, n_long * t_long / 60)], sat,
                              cover=cover)
scale = fits[t_short][0]
from_short = ((source == 0) & cover).mean()
both_clip = int(((source == 0) & cover & (short > 0.75 * sat_short).any(2)).sum())  # brightest stars, clipped even at 2.5 s
print(f"2.5 s stack x {scale:.3f} matches the 30 s one ({t_long / t_short:.0f}x the exposure); "
      f"{100 * from_short:.2f} % of the frame taken mostly from it; {both_clip} pixels clipped in both")

# %%
# The whole frame. Only the core comes from the 2.5 s stack (white in the last panel): everywhere else the merge is the
# 30 s stack, whose 16 minutes of exposure against the short stack's one keep the nebula's faint wings smooth where
# the 2.5 s stack alone is grainy. The core close-up below shows the other half of the trade.

glow = cv2.GaussianBlur(np.where(cover, long_[..., 1], 0), (0, 0), 25)  # the brightest nebula, not one star
core = np.unravel_index(np.argmax(glow), cover.shape)
box = np.s_[max(core[0] - 150, 0):core[0] + 150, max(core[1] - 150, 0):core[1] + 150]
sky = np.array([np.percentile(img[..., c][cover], 1) for c in range(3)])  # the faintest glow: light pollution


def show(ax, im, title, clip_level):
    """Each panel stretched to its own clip level, as each stack would be on its own: the 30 s stack's halo then
    rises into its clipped core, and the merge has room above it. The top is the lowest channel's clip level after
    white balance, so a pixel clipped in every channel shows white, not pink."""
    top = ((clip_level - sky) * DAYLIGHT).min()
    x = np.clip((im - sky) * DAYLIGHT, 0, top) / top
    ax.imshow(np.clip(np.arcsinh(x * 1000) / np.arcsinh(1000), 0, 1))
    ax.set(title=title, xticks=[], yticks=[])


fig, axes = plt.subplots(1, 4, figsize=(16, 4.4), layout="constrained")
show(axes[0], long_, "30 s stack", sat)
show(axes[1], short * scale, "2.5 s stack, scaled", sat_short * scale)
show(axes[2], img, "merged", sat_short * scale)
axes[3].imshow(np.where(cover, (source == 0).astype(float), 0.5), cmap="gray", vmin=0, vmax=1)
axes[3].set(title="taken from the 2.5 s stack (white)", xticks=[], yticks=[])

# %%
# A faint patch of the wings, both panels with one stretch set for that faint level: the 2.5 s stack scaled up to the
# 30 s one brings its noise along, and the merge, here the 30 s stack itself, is far smoother.

# centres whose 201 px patch lies inside the frame, all on data, and 98 % from the 30 s stack (a bright star or
# two from the 2.5 s stack may fall in it)
whole = cv2.erode(cover.astype(np.uint8), np.ones((201, 201), np.uint8), borderType=cv2.BORDER_CONSTANT,
                  borderValue=0).astype(bool)
whole &= cv2.blur((source == 1).astype(np.float32), (201, 201)) >= 0.98
whole &= np.hypot(*(np.indices(cover.shape) - np.array(core)[:, None, None])) > 200  # clear of the core
if not whole.any():
    raise RuntimeError("no faint-wing patch on 30 s data, 200 px from the core and inside the frame")
level = np.percentile(glow[whole], 40)  # the fainter wings of what is left, not the empty sky
ys, xs = np.nonzero(whole)
pick = np.argmin(np.abs(glow[ys, xs] - level))
cy, cx = int(ys[pick]), int(xs[pick])
patch = np.s_[cy - 100:cy + 101, cx - 100:cx + 101]
fine = lambda a: a[..., 1] - cv2.GaussianBlur(a[..., 1], (0, 0), 3)  # pixel-scale grain, green
print(f"faint wing at ({cx}, {cy}): pixel noise of the merge {mad_std(fine(img[patch])) / mad_std(fine(short[patch] * scale)):.2f}x the 2.5 s stack's")
lo, hi = np.percentile(img[patch][..., 1], (1, 99.5))
fig, axes = plt.subplots(1, 2, figsize=(8, 4.3), layout="constrained")
for ax, im, t in zip(axes, (short[patch] * scale, img[patch]), ("2.5 s stack, scaled", "merged (the 30 s stack here)")):
    x = np.clip((im - sky) * DAYLIGHT / ((hi - sky[1]) * DAYLIGHT[1]), 0, 1)
    ax.imshow(np.arcsinh(x * 5) / np.arcsinh(5))
    ax.set(title=t, xticks=[], yticks=[])

# %%
# The core, each stack stretched to its own clip level: the long stack clips, the merge keeps the Trapezium's stars and
# the bright nebula round them.

fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), layout="constrained")
show(axes[0], long_[box], "30 s stack (core clipped)", sat)
show(axes[1], short[box] * scale, "2.5 s stack, scaled", sat_short * scale)
show(axes[2], img[box], "merged", sat_short * scale)
