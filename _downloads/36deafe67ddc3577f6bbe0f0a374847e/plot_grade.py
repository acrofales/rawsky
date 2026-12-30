# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
Which subs to keep: grading a night of M42
==========================================

A run of 20 s subs of the Orion Nebula's core (10 Dec 2026, a crop of the frame with 61 to 77 stars a sub), graded
sub by sub with `rawsky.grade`; its cut factors below are a starting set for your own:

1. measure each sub's stars: their size (half-flux radius, HFR), how many there are, how elongated they are;
2. judge each sub against the night's best subs: keep it, or reject it and say why;
3. look at what the verdicts mean on the stars themselves.

The subs are the camera's files as Siril converted them, uncalibrated: grading needs only the dark subtracted, not
the flat, so this example needs no Siril. Measuring takes about 3 s a sub, so it grades every third of the run's 192
subs (64, about 3 minutes).
"""

from datetime import datetime

import cv2
import matplotlib.pyplot as plt
import numpy as np

from rawsky import datasets, grade, siril
from rawsky.debayer import bilinear

EVERY = 3  # grade every third sub: the example's running time, not a property of the method
# HFR is the median over each sub's brightest unclipped stars, with no detection threshold (as in the sorting
# scripts): over the default 60 here, the faintest are noise, and the HFR reads about twice what it is (6.2-8.2 px
# against 3.1-4.1). This crop has 61-77 stars a sub; 20, under half of that, keeps the median on real stars.
SETTINGS = grade.MeasureSettings(hfr_stars=20)
SAT_ADU = 148 + grade.SAT_FRACTION * (4095 - 148)  # clipped: 0.95 of the G9's raw range above black (148 to 4095)

# The cut factors have no defaults (they depend on the optics, the seeing and how many subs you can spare). These
# are the values the author's own nights were graded with (see `rawsky.grade.GradeRules`), with the looser of the
# two measured softness cuts.
RULES = grade.GradeRules(soft=1.30, defocused=1.6, cloud_hfr=3.0, cloud_stars=0.05, thin_stars=0.35,
                         thin_stars_defocused=0.1, elong_max=1.3, frac_elong_max=0.5, elong_margin=0.10,
                         frac_elong_margin=0.15)

# %%
# Measure
# -------
# Each sub's green channel, the master dark subtracted, filled to full resolution as a raw file's would be
# (`rawsky.debayer.bilinear`). Pixels at the clip level mark stars too bright to measure.

d = datasets.fetch("m42")
dark = siril.read_fits(next(p for p in d.darks if str(p).endswith("master_dark.fit")))[0]
files = d.lights[::EVERY]
stats, times = [], []
for f in files:
    cfa, hdr = siril.read_fits(f)
    stats.append(grade.measure(bilinear(cfa - dark, hdr["BAYERPAT"])[..., 1], saturated=cfa >= SAT_ADU, settings=SETTINGS))
    times.append(datetime.fromisoformat(hdr["DATE-OBS"]))
minutes = np.array([(t - times[0]).total_seconds() / 60 for t in times])
hfr = np.array([s.hfr for s in stats])
nstars = np.array([s.nstars for s in stats])
elong = np.array([s.elong for s in stats])
frac = np.array([s.frac_elong for s in stats])
print(f"{len(stats)} subs over {minutes[-1]:.0f} minutes: HFR {hfr.min():.2f} to {hfr.max():.2f} px, "
      f"{nstars.min()} to {nstars.max()} stars, median elongation {np.median(elong):.3f}")

# %%
# Judge
# -----
# The night's best HFR is the median of its 10 sharpest subs; a sub whose HFR is more than `soft` times that is soft.
# Its stars are trailed when they are more elongated than `elong_max` (or more of them than `frac_elong_max`), each
# raised to the sharpest subs' own plus a margin when theirs is higher (the optics' share).

verdicts = grade.judge(hfr, nstars, elong, frac, RULES)
keep = np.array([v.keep for v in verdicts])
why = [v.why for v in verdicts]
best = np.median(np.sort(hfr)[: RULES.n_best])
print(f"best HFR {best:.2f} px; kept {keep.sum()} of {len(keep)}")
for reason in sorted(set(why) - {""}):
    print(f"  {reason}: {why.count(reason)}")

# %%
# The night, sub by sub
# ---------------------
# Star size, star count and elongation through the run. Rejected subs are marked by their reason; the dashed line is
# the softness limit.

COLOURS = {"soft": "tab:orange", "trailed": "tab:red", "soft+trailed": "tab:purple"}
fig, axes = plt.subplots(3, 1, figsize=(9, 7.5), sharex=True, layout="constrained")
for ax, values, label in zip(axes, (hfr, nstars, frac), ("HFR (px)", "stars measured", "share of elongated stars")):
    ax.plot(minutes, values, color="0.7", lw=1, zorder=1)
    ax.scatter(minutes[keep], values[keep], s=14, color="tab:blue", label="kept", zorder=2)
    for reason in sorted(set(why) - {""}):
        r = np.array(why) == reason
        ax.scatter(minutes[r], values[r], s=24, color=COLOURS.get(reason, "k"), label=reason, zorder=3)
    ax.set_ylabel(label)
axes[0].axhline(RULES.soft * best, ls="--", color="tab:orange", lw=1)
axes[0].legend(loc="upper left", ncol=4, fontsize=8)
axes[-1].set_xlabel("minutes from the first sub")
fig.suptitle("M42, 20 s subs: what grade measured and decided")
plt.show()

# %%
# What the verdicts look like
# ---------------------------
# The same star, on dark sky away from the nebula, in the sharpest sub, the softest sub kept and the most trailed
# reject, each stretched alike. The field drifts a little through the run: each sub is shifted by the offset of
# the whole frame from the sharpest sub (phase correlation).

R = 16  # half-size of each cut-out, px
sharp = int(np.argmin(hfr))
softest_kept = int(np.flatnonzero(keep)[np.argmax(hfr[keep])])
picks = [(sharp, "sharpest"), (softest_kept, "softest kept")]
trailed = [i for i, w in enumerate(why) if "trailed" in w]
if trailed:
    picks.append((trailed[int(np.argmax(frac[trailed]))], "most trailed (rejected)"))


def green(i):
    cfa, hdr = siril.read_fits(files[i])
    return bilinear(cfa - dark, hdr["BAYERPAT"])[..., 1]


def shift(g):
    """Offset of sub g from the sharpest sub, by phase correlation of the whole frames (OpenCV)."""
    (dx, dy), _ = cv2.phaseCorrelate(g0.astype(np.float64), g.astype(np.float64))
    return np.array([dx, dy])


ref, g0 = stats[sharp], green(sharp)
h, w = g0.shape
inside = np.all((ref.xy > R + 30) & (ref.xy < np.array([w, h]) - R - 30), axis=1)  # room for the cut-out and drift
cand = ref.xy[inside]
glow = np.array([np.median(g0[int(y) - R : int(y) + R, int(x) - R : int(x) + R]) for x, y in cand])  # local sky
dark_sky = glow <= np.percentile(glow, 30)
star = cand[dark_sky][np.argsort(ref.flux[inside][dark_sky])[-2]]  # bright, on the darkest third of the sky

fig, axes = plt.subplots(1, len(picks), figsize=(3.2 * len(picks), 3.8), layout="constrained")
for ax, (i, label) in zip(axes, picks):
    g = g0 if i == sharp else green(i)
    x, y = np.rint(star + shift(g)).astype(int)
    cut = g[y - R : y + R + 1, x - R : x + R + 1]
    cut = cut - np.median(cut)
    ax.imshow(np.arcsinh(cut / (3 * stats[i].sigma)), cmap="gray", origin="lower", vmin=0,
              vmax=np.arcsinh(cut.max() / (3 * stats[i].sigma)))
    ax.set_title(f"{label}\nHFR {hfr[i]:.2f} px, elongated {frac[i]:.0%}", fontsize=9, pad=4)
    ax.set_xticks([])
    ax.set_yticks([])
plt.show()

# %%
# Where it fails
# --------------
# Each sub's HFR is the median over its brightest unclipped stars (``MeasureSettings.hfr_stars``, 60 by default),
# with no detection threshold. On a crop or a short sub with few stars that number has to come down, as above, to
# at most half the stars (`measure` warns otherwise). With very few, no setting is reliable: the ``horsehead``
# dataset's 15 s subs (a 1300 px crop, about 17 stars) read a median HFR of 14.6 px at the default, 5.4 px at 12
# and 4.6 px at 8, still falling. A full frame has hundreds of stars, and the default suits it.
#
# And the verdicts are relative to this night's best: on a night with no good subs, the least bad are kept, unless
# ``reference_hfr`` from a good night of the same target is given to `judge`.
