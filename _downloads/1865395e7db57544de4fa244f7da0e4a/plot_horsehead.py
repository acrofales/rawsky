# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
Sub length and noise: the Horsehead from a city sky
===================================================

Two questions for a night's subs, on 105 x 15 s of the Horsehead and Flame nebulae from a home sky:

1. Is the sub long enough that the sky's noise swamps the camera's read noise (`rawsky.subexp`), at ISO 800 and
   ISO 1600?
2. Does the noise fall as it should as subs go in? Two stacks of alternate subs share the sky but not the noise,
   so their difference is noise alone.

Transparency (`rawsky.transparency`) is shown on M42 instead: this small field holds only 7 to 9 stars bright enough to
measure in a 15 s sub, which tells one sub's haze to 3-4 %, no better than the change it looks for.

This example starts from camera raws and needs Siril 1.4 (``RAWSKY_SIRIL``, or ``siril-cli`` on ``PATH``). It writes about 4.7 GB of temporary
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

from rawsky import datasets, siril, subexp
from rawsky.debayer import bilinear

work = Path(tempfile.mkdtemp(prefix="rawsky_horsehead_"))
atexit.register(shutil.rmtree, work, ignore_errors=True)  # also when a step fails
siril.disk_guard(work)

# %%
# Sky against read noise
# ----------------------
# Two lights and two darks at each ISO, straight from the card. Siril converts the raws to CFA FITS; the
# differences of same-setting pairs remove the fixed pattern, so what is left is sky noise plus read noise.

raw = datasets.fetch("horsehead_raw")
conv = work / "raw"
conv.mkdir()
frames = [*raw.lights, *raw.darks]  # lights: 2 at ISO 800, 2 at ISO 1600; darks the same
for i, p in enumerate(frames):
    shutil.copy(p, conv / f"f{i}{p.suffix}")  # Siril converts in name order
siril.run("setcompress 0\nconvert c\n", conv)
cfa = [siril.read_fits(conv / f"c_{i + 1:05d}.fit") for i in range(len(frames))]
shutil.rmtree(conv)

reads = {}
for iso, (l1, l2, d1, d2) in {800: (0, 1, 4, 5), 1600: (2, 3, 6, 7)}.items():
    assert {cfa[i][1]["ISOSPEED"] for i in (l1, l2, d1, d2)} == {iso}
    reads[iso] = subexp.sky_read(cfa[l1][0], cfa[l2][0], cfa[d1][0], cfa[d2][0], cfa[l1][1]["BAYERPAT"], exposure=15)
    r = reads[iso]
    print(f"ISO {iso}: sky {r.sky_adu:.0f} ADU, sky variance / read variance {r.ratio:.1f}")

fig, ax = plt.subplots(figsize=(6, 3.6), layout="constrained")
for iso, r in reads.items():
    rows = r.table()
    ax.plot([row.sub for row in rows], [100 * row.time_lost for row in rows], "o-", label=f"ISO {iso} (ratio {r.ratio:.1f})")
ax.set(xlabel="sub length (s)", ylabel="exposure time lost to read noise (%)", title="Shorter subs pay in read noise")
ax.legend()

# %%
# Calibrate, debayer, register
# ----------------------------
# The run's lights are crops of the sensor, with the masters made from the night's darks, flats and flat-darks.
# Siril calibrates; rawsky debayers (bilinear, so star colours stay true); Siril registers.

d = datasets.fetch("horsehead")
names = [p.name.split(".")[0] for p in d.lights]
lights = work / "lights"
lights.mkdir()
for p in d.lights:
    shutil.copy(p, lights)
for p in (*d.darks, *d.flats):
    shutil.copy(p, work)
siril.run("convert light\ncalibrate light_ -dark=../master_dark -flat=../master_flat -cfa -equalize_cfa\n", lights)
seq = work / "s"
seq.mkdir()
for i in range(len(names)):
    img, h = siril.read_fits(lights / f"pp_light_{i + 1:05d}.fit")
    siril.write_fits(seq / f"s_{i + 1:05d}.fit", bilinear(img, h.pop("BAYERPAT")), header=h)
shutil.rmtree(lights)
siril.run("register s_ -2pass\n", seq)
H = siril.read_registration(seq / "s_.seq")
ref = next(i for i, h in enumerate(H) if h is not None and np.allclose(h, np.eye(3)))
print(f"{sum(h is not None for h in H)} of {len(H)} subs registered; reference {names[ref]}")

# %%
# Half stacks
# -----------
# The registered subs, dealt alternately into halves A and B (the reference first). The noise of an
# n-sub stack is the spread of A - B over sqrt(2): the nebula cancels, so it can be measured anywhere on the frame.

siril.run("seqapplyreg s_ -prefix=r_ -framing=current\n", seq)
for f in seq.glob("s_0*.fit"):
    f.unlink()
order = [ref] + [i for i in range(len(names)) if i != ref and H[i] is not None]
half = {"A": order[0::2], "B": order[1::2]}
sums = {k: 0.0 for k in half}
cover = None
checkpoints, noise = [], []
for k in half:
    (work / k).mkdir()
for n in range(len(half["B"])):
    for k in half:
        i = half[k][n]
        img, h = siril.read_fits(seq / f"r_s_{i + 1:05d}.fit")
        siril.write_fits(work / k / f"{k.lower()}_{n + 1:05d}.fit", img, header=h, expect_zeros=True)
        (seq / f"r_s_{i + 1:05d}.fit").unlink()
        sums[k] = sums[k] + img[..., 1]
        if i == ref:
            one = img.copy()
        cover = (img > 0).all(2) if cover is None else cover & (img > 0).all(2)
    if n + 1 in (1, 2, 3, 5, 8, 13, 20, 32, len(half["B"])):
        checkpoints.append(n + 1)
        noise.append(mad_std(((sums["A"] - sums["B"]) / (n + 1))[cover]) / np.sqrt(2))
for i in half["A"][len(half["B"]):]:  # A has one sub more
    img, h = siril.read_fits(seq / f"r_s_{i + 1:05d}.fit")
    siril.write_fits(work / "A" / f"a_{len(half['A']):05d}.fit", img, header=h, expect_zeros=True)
shutil.rmtree(seq)

stack = {}
for k in half:
    siril.run(siril.stack_command(f"{k.lower()}_", f"../stack_{k}"), work / k)
    shutil.rmtree(work / k)
    stack[k] = siril.read_fits(work / f"stack_{k}.fit")[0]


def hp_noise(img):  # robust spread of the fine detail: channel mean minus its Gaussian blur (sigma 3 px)
    m = img.mean(2)
    return mad_std((m - cv2.GaussianBlur(m, (0, 0), 3))[cover])


ba = hp_noise(stack["B"]) / hp_noise(stack["A"])
print(f"half stacks: A {len(half['A'])} subs, B {len(half['B'])}; noise B / A {ba:.3f}")

fig, ax = plt.subplots(figsize=(5.5, 3.8), layout="constrained")
n = np.array(checkpoints)
ax.loglog(n, noise, "o", label="measured (A - B)")
ax.loglog(n, noise[0] / np.sqrt(n), "-", color="0.5", label="1 / sqrt(n)")
ax.set(xlabel="subs per half", ylabel="noise per pixel (green, 0-1 scale)", title="Noise falls as subs go in")
ax.legend()

# %%
# One sub against the stack of all 105, with the same stretch: Alnitak, the Flame below it, and at the upper right
# the Horsehead, barely there against the faint glow of IC 434 from a city sky.

# The camera's daylight white (R, G, B), normalised to green: LibRaw's colour data for the Panasonic G9, as rawpy
# reports it (``daylight_whitebalance`` of the G9's RW2 files: 2.359, 0.939, 1.562). The subs are raw camera colour,
# in which green is much the most sensitive: without this they come out green.
DAYLIGHT = np.array([2.359, 0.939, 1.562]) / 0.939

full = (stack["A"] + stack["B"]) / 2
sky = np.median(full[cover], axis=0)  # per channel: the city sky's glow goes to black
spread = mad_std(full[cover][:, 1]) * DAYLIGHT[1]  # one scale for all channels: the green sky noise
fig, axes = plt.subplots(1, 2, figsize=(10, 5), layout="constrained")
for ax, im, t in zip(axes, (one, full), (f"one 15 s sub ({names[ref]})", f"all {len(order)} subs")):
    top = np.array([np.percentile(im[..., c][cover], 99.999) for c in range(3)])  # Alnitak clips
    cap = ((0.98 * top - sky) * DAYLIGHT).min()  # clipped in every channel: white after the white balance, not pink
    x = np.clip((im - sky) * DAYLIGHT, 0, cap) / spread
    ax.imshow(np.clip(np.arcsinh(x / 2) / np.arcsinh(400), 0, 1))
    ax.set(title=t, xticks=[], yticks=[])
shutil.rmtree(work)
