# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
Satellites, haze and walking noise: 192 subs of M42
===================================================

One run of 192 x 20 s subs of the Orion Nebula's core, from calibration to a clean stack:

1. debayer the calibrated subs (`rawsky.debayer`);
2. measure each sub's transparency against a reference sub (`rawsky.transparency`);
3. find the faint geostationary-satellite streaks in every sub and mask them (`rawsky.streaks`);
4. measure the sensor pattern that an undithered, drifting run smears into "walking noise" (`rawsky.pattern`).

This example starts from raw subs and needs Siril 1.4 (``RAWSKY_SIRIL``, or ``siril-cli`` on ``PATH``). It writes about 4 GB of temporary files,
removed at the end (or, if a step fails, when Python exits).
"""

import atexit
import shutil
import tempfile
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from astropy.stats import mad_std
from photutils.detection import DAOStarFinder

from rawsky import datasets, pattern, siril, streaks, transparency
from rawsky.debayer import bilinear

ADU = 65535  # Siril's 32-bit files hold 0-1, its 16-bit files ADU
EXPOSURE_S = 20.0
PIXEL_SCALE = 1.896  # arcsec per pixel, from the full frame's plate solution
DEC_DEG = -5.4  # M42
EW_DEG = 84.8  # east-west on the sensor that night, degrees from +x: the full frame's plate solution (streaks.ew_angle)

# Settings of this example's own steps (rawsky's defaults are documented in each module). Where a value has no
# measurement behind it, the comment says so: it was a choice that worked on this run, not a tested optimum.
# Transparency: which stars measure each sub's haze.
NEBULA_BLUR_PX = 10.0  # Gaussian sigma of the smooth nebula taken off before finding stars. A choice; not measured.
STAR_FWHM_PX = 4.0  # DAOStarFinder's star size; as in the `rawsky.transparency` usage example
DETECT_SIGMA = 5.0  # a dot is a star when this many times the sky noise. A choice; not measured
#                     (the transparency usage example uses 10; SNR_MIN below decides which stars are kept)
SAT_FRACTION = 0.5  # stars peaking above this share of the sub's maximum are treated as clipped; as in that example
SNR_MIN = 20.0  # reference stars need this aperture signal-to-noise: one test on the Horsehead crop gave a sub-to-sub
#                 scatter of 0.029 at SNR >= 20 against 0.038 at >= 10 (27 Dec 2026), not tested on M42
# Streaks: what the residual leaves out, because stars and sharp nebula never cancel exactly between sub and stack.
# From the author's original M42 streak finder (12 Dec 2026), which the M42 finals were made with; the values were
# kept because the result looked right, not measured one by one (an earlier version used 60 ADU).
BRIGHT_BLUR_PX = 30.0  # Gaussian sigma of the smooth part taken off the stack
BRIGHT_ADU = 15.0  # fine detail brighter than this (ADU above the smooth part) counts as star or nebula
BRIGHT_GROW_PX = 15  # side of the square that area is grown by: star wings and seeing
# Walking noise: nebula level above the sky (ADU, green) left out of the pattern measurement. From the author's
# original M42 pattern script (12 Dec 2026); an injected fake nebula leaked 0.02 % into the pattern at this level,
# and that result was kept. The level itself was not varied.
NEBULA_LEV_ADU = 12.0
# The figures (crops, blurs, stretches, margins below) only decide what the pictures show, not any result; they were
# chosen to make each effect visible on this run.

work = Path(tempfile.mkdtemp(prefix="rawsky_m42_"))
atexit.register(shutil.rmtree, work, ignore_errors=True)  # also when a step fails
siril.disk_guard(work)
d = datasets.fetch("m42")
names = [p.name.split(".")[0] for p in d.lights]
lights = work / "lights"
lights.mkdir()
for p in d.lights:
    shutil.copy(p, lights)
for p in (*d.darks, *d.flats):
    shutil.copy(p, work)
CALIBRATE = "convert light\ncalibrate light_ -dark=../master_dark -flat=../master_flat -cfa -equalize_cfa\n"
siril.run(CALIBRATE, lights)
for f in lights.glob("light_0*.fit"):
    f.unlink()

# %%
# Debayer
# -------
# Siril calibrates; rawsky debayers. Each pixel of the sensor sees one colour through its filter; bilinear
# interpolation fills in the other two from the neighbours, without the sharpening that turns star edges red.

cfa, h = siril.read_fits(lights / "pp_light_00001.fit")
bayer = h["BAYERPAT"]
rgb = bilinear(cfa, bayer)
blur = cv2.GaussianBlur(cfa, (0, 0), 2) - cv2.GaussianBlur(cfa, (0, 0), 10)  # stars stand out of the nebula
peak = blur == cv2.dilate(blur, np.ones((9, 9), np.uint8))
near_clipped = cv2.dilate((cfa > SAT_FRACTION * cfa.max()).astype(np.uint8), np.ones((41, 41), np.uint8)) > 0
y, x = np.unravel_index(np.argmax(np.where(peak & ~near_clipped, blur, 0)), blur.shape)  # brightest star clear of clipping
zoom = np.s_[max(y - 20, 0):y + 20, max(x - 20, 0):x + 20]
sky = np.median(rgb[zoom], axis=(0, 1))  # the nebula round the star
fig, axes = plt.subplots(1, 2, figsize=(8, 4), layout="constrained")
axes[0].imshow(cfa[zoom], cmap="gray")
star = (rgb[zoom] - sky) / sky  # channels balanced on the sky round the star
axes[1].imshow(np.clip(star / star.max(), 0, 1))
for ax, t in zip(axes, (f"calibrated sub, one colour per pixel ({bayer})", "debayered")):
    ax.set(title=t, xticks=[], yticks=[])

# Siril registers the subs on their green channel (a third of the disk space full-colour subs would take) and gives each sub's
# transformation onto the reference sub.

grn = work / "g"
grn.mkdir()
for i in range(len(names)):
    img, h = siril.read_fits(lights / f"pp_light_{i + 1:05d}.fit")
    siril.write_fits(grn / f"g_{i + 1:05d}.fit", bilinear(img, h.pop("BAYERPAT"))[..., 1], header=h)
siril.run("register g_ -2pass\n", grn)
H = siril.read_registration(grn / "g_.seq")
ref = next(i for i, m in enumerate(H) if m is not None and np.allclose(m, np.eye(3)))
used = [i for i, m in enumerate(H) if m is not None]
print(f"{len(used)} of {len(names)} subs registered; reference {names[ref]}")

# %%
# Transparency
# ------------
# Stars bright enough to measure well (aperture signal-to-noise 20 or more) are found on the reference sub's green
# channel and measured in every sub where Siril's registration puts them. The factor puts each sub back on the
# reference's flux; Siril's noise weights then weigh the hazy subs down.

g = siril.read_fits(grn / f"g_{ref + 1:05d}.fit")[0]
bg = cv2.GaussianBlur(g, (0, 0), NEBULA_BLUR_PX)  # the nebula, so that its structure is not taken for stars or noise
sky_noise = mad_std(g - bg)
found = DAOStarFinder(fwhm=STAR_FWHM_PX, threshold=DETECT_SIGMA * sky_noise)(g - bg)
xcol, ycol = ("x_centroid", "y_centroid") if "x_centroid" in found.colnames else ("xcentroid", "ycentroid")
xy = np.c_[found[xcol], found[ycol]]
sat = SAT_FRACTION * g.max()
flux = transparency.star_flux(g, xy, sat=sat)
keep = flux / (sky_noise * np.sqrt(np.pi * transparency.R_AP**2)) >= SNR_MIN
ref_xy, ref_flux = xy[keep], flux[keep]
res = {names[i]: transparency.measure(siril.read_fits(grn / f"g_{i + 1:05d}.fit")[0], ref_xy, ref_flux, H[i], sat=sat)
       for i in used}
shutil.rmtree(grn)
factors, left_out = transparency.scales(res, dict.fromkeys(names, EXPOSURE_S), reference=names[ref])
for n in left_out:
    factors[n] = 1.0  # too few stars: left as it is, Siril's noise weights still apply
print(f"{len(ref_xy)} reference stars; factors {min(factors.values()):.3f} to {max(factors.values()):.3f}; "
      f"left at 1: {left_out or 'none'}")

fig, ax = plt.subplots(figsize=(7, 3.2), layout="constrained")
ax.plot([factors.get(n, np.nan) for n in names], ".-")  # gaps: subs Siril could not register
ax.set(xlabel="sub (time order)", ylabel="scale factor", title="Transparency over the run (1 = as clear as the reference)")

# %%
# Satellite streaks
# -----------------
# Each sub is aligned onto the reference (OpenCV, with Siril's transformation) and Siril stacks them. Geostationary satellites hang above
# the equator, so at M42's declination a 20 s sub holds several, each a short east-west line of a known length.
# Most are too faint to see in a sub and too faint for the stacker's rejection, yet they add up in the stack. Each
# registered sub minus the stack leaves only what changed; a filter matched to that length and direction finds them.

seq = work / "r"
seq.mkdir()
shape = cfa.shape  # (rows, columns) of every sub
for k, i in enumerate(used):  # each sub debayered, aligned onto the reference and scaled by its factor
    f = lights / f"pp_light_{i + 1:05d}.fit"
    img, h = siril.read_fits(f)
    rgb = cv2.warpPerspective(bilinear(img, h.pop("BAYERPAT")), H[i], shape[::-1], flags=cv2.INTER_LANCZOS4)
    siril.write_fits(seq / f"r_{k + 1:05d}.fit", rgb * factors[names[i]], header=h, expect_zeros=True)
    f.unlink()
siril.run(siril.stack_command("r_", "../stack_plain"), seq)
plain = siril.read_fits(work / "stack_plain.fit")[0]
cover = (plain > 0).all(2)
gs = plain[..., 1]
fine = gs - cv2.GaussianBlur(gs, (0, 0), BRIGHT_BLUR_PX)  # stars and sharp nebula never cancel exactly: left out
bright = cv2.dilate((fine > BRIGHT_ADU / ADU).astype(np.uint8), np.ones((BRIGHT_GROW_PX,) * 2, np.uint8)) > 0
length = streaks.geo_length_px(EXPOSURE_S, PIXEL_SCALE, DEC_DEG)
lines, residuals = {}, {}
for k, i in enumerate(used):
    f = seq / f"r_{k + 1:05d}.fit"
    sub, h = siril.read_fits(f)
    r = streaks.residual(sub[..., 1], gs, bright)
    lines[names[i]] = streaks.find(r, EW_DEG, length)
    if len(lines[names[i]]):
        residuals[names[i]] = r  # kept for the figure
        siril.write_fits(f, streaks.apply_zero(sub, lines[names[i]]), header=h, expect_zeros=True)
(seq / "r_.seq").unlink()  # Siril measures the masked frames afresh
siril.run(siril.stack_command("r_", "../stack_clean"), seq)
shutil.rmtree(seq)
clean = siril.read_fits(work / "stack_clean.fit")[0]
n_lines = sum(len(v) for v in lines.values())
print(f"{n_lines} streaks in {sum(len(v) > 0 for v in lines.values())} of {len(used)} subs ({length:.0f} px long)")


def hp(img):  # fine detail of the green channel: what streaks and walking noise live in
    x = img[..., 1]
    return x - cv2.GaussianBlur(x, (0, 0), 4)


# %%
# In one sub: the residual (sub minus stack, in units of local noise, stars left out), smoothed a little, with the
# streak the finder reported marked on either side. The strongest streak of the run is plain to see; the faintest
# found is barely there to the eye, which is why a filter that knows the direction and length is needed.

found = [(n, row) for n, v in lines.items() for row in v]
found.sort(key=lambda nr: nr[1][5])
inner = [(n, r) for n, r in found if 150 < (r[0] + r[2]) / 2 < shape[1] - 150 and 150 < (r[1] + r[3]) / 2 < shape[0] - 150]
fig, axes = plt.subplots(1, 2, figsize=(9, 4.8), layout="constrained")
for ax, (n, (xa, ya, xb, yb, hw, snr)) in zip(axes, (found[-1], inner[0])):
    cx, cy = (xa + xb) / 2, (ya + yb) / 2
    y1, x1 = int(np.clip(cy - 150, 0, shape[0] - 300)), int(np.clip(cx - 150, 0, shape[1] - 300))
    ax.imshow(cv2.GaussianBlur(residuals[n], (0, 0), 1.5)[y1:y1 + 300, x1:x1 + 300], cmap="gray", vmin=-1, vmax=1.5)
    ax.autoscale(False)  # the guide lines stop at the crop's edge
    u = np.array([yb - ya, -(xb - xa)]) / np.hypot(xb - xa, yb - ya) * (hw + 8)  # across the streak, clear of it
    for side in (-1, 1):
        ax.plot([xa - x1 + side * u[0], xb - x1 + side * u[0]], [ya - y1 + side * u[1], yb - y1 + side * u[1]], "r-", lw=0.8)
    ax.set(title=f"sub {n}: signal-to-noise {snr:.0f}", xticks=[], yticks=[])

# %%
# In the stack: every streak found, drawn on the stack, and what masking them changed. Each streak is in one sub of
# 192, so it moves the stack by about 1/192 of its brightness, and the stacker's rejection already takes out the
# brightest. In this crop masking touches about a tenth of the pixels, typically by a hundredth of the stack's
# noise; only where the brightest streaks crossed (about 0.01 % of the pixels) by more than the noise. The deeper a
# stack, the lower its noise, and the same faint streaks then stand out as lines.

diff = (plain - clean)[..., 1]
diff -= np.median(diff[cover])  # Siril normalises the two stacks a hair differently
noise = mad_std(hp(clean)[cover])
moved = np.abs(diff[cover]) > 1e-3 / ADU
print(f"masking changed {100 * moved.mean():.1f} % of the pixels; of those, the median change is "
      f"{ADU * np.median(np.abs(diff[cover][moved])):.3f} ADU and the largest {ADU * np.abs(diff[cover]).max():.2f} ADU "
      f"(stack's fine detail and noise {ADU * noise:.2f} ADU; {100 * (np.abs(diff[cover]) > noise).mean():.2f} % of "
      f"pixels changed by more than that)")
lim = 3 * mad_std(hp(plain)[cover])
lim_diff = np.percentile(np.abs(diff[cover][moved]), 90) if moved.any() else lim  # the changed pixels
fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), layout="constrained")
axes[0].imshow(hp(plain), cmap="gray", vmin=-lim, vmax=lim)
axes[0].autoscale(False)  # streaks that run off the frame are cut at its edge, not widening the panel
for n, (xa, ya, xb, yb, *_) in found:
    axes[0].plot([xa, xb], [ya, yb], "r-", lw=0.8)
axes[0].set_title(f"stack, fine detail, with the {len(found)} streaks found")
axes[1].imshow(diff, cmap="gray", vmin=-lim_diff, vmax=lim_diff)
axes[1].set_title(f"what the masks changed, {lim / lim_diff:.0f}x brighter")
for ax in axes:
    ax.set(xticks=[], yticks=[])

# %%
# Walking noise
# -------------
# The mount drifted slowly through the run and the subs were not dithered, so the sensor's faint fixed pattern
# lands on the sky a little further along in each sub and the stack shows it as fine diagonal streaking. Each
# calibrated sub minus the stack (warped back onto the sensor) is noise plus that pattern; averaged over the subs,
# the noise falls away. ``k`` is the share of the average that the odd and even subs agree on: the real pattern.

for f in lights.glob("*.seq"):
    f.unlink()
siril.run(CALIBRATE, lights)
S = clean * ADU
S -= np.median(S[cover], axis=0)
bad = pattern.bad_mask(np.where(cover, S[..., 1], 0), NEBULA_LEV_ADU)
bad[~cover] = 1


def to_sensor(rows, m):  # streak rows found on the stack, carried back to the sub's own pixels
    rows = np.array(rows, float).reshape(-1, 6)[:, :5]
    for a in (0, 2):
        p = np.c_[rows[:, a:a + 2], np.ones(len(rows))] @ np.linalg.inv(m).T
        rows[:, a:a + 2] = p[:, :2] / p[:, 2:]
    return rows


def residuals():
    for i in used:
        cfa = siril.read_fits(lights / f"pp_light_{i + 1:05d}.fit")[0] * ADU
        ok = pattern.ok_mask(bad, H[i], cfa.shape, to_sensor(lines[names[i]], H[i]))
        back = pattern.stack_to_sensor(S / factors[names[i]], H[i], cfa.shape)  # at this sub's own scale
        yield i, pattern.sub_residual(cfa, bayer, back, ok)[0]


A, B, na, nb = pattern.measure(*pattern.accumulate(residuals()))
fix, k = pattern.combine(A, B, na, nb)
shutil.rmtree(lights)
print(f"pattern strength k {k:.3f}; pattern {mad_std(fix[fix != 0]):.3f} ADU rms where measured")

# %%
# Recalibrating with a dark that also holds this pattern (`pattern.corrected_dark`) takes it out of every sub. The
# same correction, carried onto the stack along each sub's own registration, is the walking noise itself:

model = np.zeros_like(clean)
for i in used:
    model += factors[names[i]] * cv2.warpPerspective(bilinear(fix, bayer), H[i], clean.shape[1::-1])
model /= len(used) * ADU


def smooth(img):  # walking noise is fine diagonal streaking a few pixels wide: smoothed a little, it stands out
    return cv2.GaussianBlur(hp(img), (0, 0), 1.5)


box = np.s_[100:700, 600:1200]
lim = 3 * mad_std(smooth(clean)[cover])
lim_model = 3 * mad_std(smooth(model)[cover])
print(f"walking noise in the stack: {ADU * mad_std(model[cover]):.3f} ADU rms, "
      f"against {ADU * mad_std(hp(clean)[cover]):.3f} ADU of fine detail and noise")
fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), layout="constrained")
panels = ((clean, lim, "stack"), (model, lim_model, f"walking noise, {lim / lim_model:.0f}x brighter"),
          (clean - model, lim, "stack minus walking noise"))
for ax, (im, v, t) in zip(axes, panels):
    ax.imshow(smooth(im)[box], cmap="gray", vmin=-v, vmax=v)
    ax.set(title=t, xticks=[], yticks=[])
shutil.rmtree(work)
