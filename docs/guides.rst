Guides
======

One problem per section: what you see, why it happens, the example that shows it before and after, and where the
method fails. Each module's own page in the :doc:`api` gives the method, assumptions and every parameter. Numbers
from the examples are what the gallery run prints; each other number names the module docstring that records it.
The examples run on small crops of the author's data; how their results compare with the full runs on the same subs
is said in each section.

Faint lines in a deep stack (satellite streaks)
-----------------------------------------------

**Symptom.** Thin parallel lines, all at one angle, in a deep stack near the celestial equator. They are not in any
single sub you look at.

**Why.** Geostationary satellites stand still above the Earth, so in a tracked sub they drift east-west at the
sidereal rate: every one has the same direction and the same length. Most are too faint to see in one sub, or for the
stacker's sigma clip to reject, but they add up in the stack.

**Fix.** :mod:`rawsky.streaks` subtracts the stack from each sub and looks for lines of the known length and direction in
what is left. Knowing both is what makes it sensitive: on 24 M42 subs it found streaks at 0.7x the pixel noise 88 %
of the time (:mod:`rawsky.streaks` docstring). The masked pixels become exact zeros, which Siril treats as no data.

**Example.** :ref:`sphx_glr_auto_examples_plot_m42.py` finds them in 192 subs and stacks with them masked. On this
crop it finds 18 of the 31 trails the author's full-frame run found in the same subs; 12 of the missed ones were
detections just above the threshold (signal-to-noise 6.0-6.5) in that run, which fall either side of it from one
pipeline to the next.

**Where it fails.** A wrong sub length, pixel scale or east-west angle makes the filter miss the streaks. Trails at
other angles (low satellites, aircraft) are not looked for: use ``acstools.findsat_mrt`` for those.

Diagonal streaking in an undithered stack (walking noise)
---------------------------------------------------------

**Symptom.** Fine streaks or "rain" across the whole stack, all in the direction the field drifted during the night.

**Why.** Each sub carries the same faint sensor pattern. Without dithering the stars drift slowly across the sensor,
so registration smears that fixed pattern into lines along the drift.

**Fix.** :mod:`rawsky.pattern` subtracts the stack (warped back onto the sensor) from every calibrated sub, which leaves
noise plus the sensor pattern, averages that over the subs, and keeps only the part the odd and even subs agree on
(``k``). That pattern goes into the master dark, and the lights are calibrated again.

**Example.** :ref:`sphx_glr_auto_examples_plot_m42.py` measures the pattern; its last figure shows the stack, the
walking noise rebuilt from the pattern (brightened to be seen), and the two subtracted. In this crop the walking noise
is small, 0.024 ADU against 0.43 ADU of fine detail and noise, so the subtraction barely shows. The example stops at
the measurement: it does not write the corrected dark. Its pattern has the same shape as the full run's on the same
subs (correlation 0.85) but about 0.79 of its size.

**Where it fails.** Under stars, streaks and bright nebula nothing is measured, so nothing is corrected there. When
the halves share no pattern, ``k`` is near 0 or negative, and the result should not be applied.

How long should each sub be? And which subs were hazy? (subexp, transparency)
-----------------------------------------------------------------------------

**Symptom.** You are not sure whether longer subs would help, or some subs look dimmer than others.

**Why.** Each sub adds one dose of read noise. Once the sky's own noise is much larger, longer subs gain little.
Haze or thin cloud dims a sub's stars and sky together, and a dimmer sub stacked at full weight adds noise.

**Fix.** :mod:`rawsky.subexp` measures sky variance against read variance from two lights and two darks, and tabulates
what other sub lengths would cost. Our rule of thumb: from a ratio of about 5 the sky swamps read noise, and halving
the sub then costs about 14 % of the exposure time (:mod:`rawsky.subexp` docstring). :mod:`rawsky.transparency` measures each sub's stars against a
reference sub and gives each sub the scale that puts it on one flux scale, so Siril's noise weights weigh hazy subs
down.

**Examples.** :ref:`sphx_glr_auto_examples_plot_horsehead.py` measures the ratio at ISO 800 and 1600 (8.0 and 12.4
from a home sky). :ref:`sphx_glr_auto_examples_plot_m42.py` measures transparency on 192 subs (scales 1.000 to
1.088).

**Where it fails.** A sky patch on nebula or galaxy counts its light as sky; darks at another ISO or exposure
misstate the read noise. Patchy cloud dims stars unevenly (``Transparency.scatter`` above about 0.1). Too few stars
give no measurement: the Horsehead crop's 7 to 9 measurable stars per sub were not enough.

A clipped core (HDR)
--------------------

**Symptom.** The core of a bright nebula or galaxy, or the brightest stars, are flat white in the long stack.

**Why.** The long subs saturate there. A stack of short subs of the same field keeps the core, but on its own is too
noisy everywhere else.

**Fix.** :mod:`rawsky.hdr` fits each short stack's scale to the long one where both are well exposed, then fills the long
stack's clipped areas from the short one with soft ramps. On synthetic brackets cut from real stacks of four targets,
the fitted scale was within 2 % of the truth (:mod:`rawsky.hdr` docstring).

**Example.** :ref:`sphx_glr_auto_examples_plot_m42_hdr.py` merges 2.5 s and 30 s stacks of M42: the Trapezium's
stars come back. Compared with the author's full run on the same subs, its scale is 3.5 % lower (12.75 against
13.22), and it finds 116 pixels clipped even in the short stack where the full run found 577. That difference is not
explained yet.

**Where it fails.** The stacks must be registered to each other and in colour. A short stack with too few unclipped,
well-exposed pixels cannot be fitted (it raises).

Stars too red after debayering
------------------------------

**Symptom.** In data without white balance, stars come out redder (or paler) than they should.

**Why.** Siril's debayer methods shift star colours (3-13 % too red), and white-balancing before them still pulls
coloured stars 4-19 % towards white (:func:`rawsky.debayer.bilinear` docstring).

**Fix.** :func:`rawsky.debayer.bilinear` on the calibrated CFA subs, before Siril registers and stacks the RGB frames. It
keeps each star's flux in every channel.

**Example.** :ref:`sphx_glr_auto_examples_plot_m42.py`, first figure: one calibrated sub, one colour per pixel, and
debayered.

**Where it fails.** A wrong Bayer pattern puts the colours on the wrong pixels without an error: pass the header's
``BAYERPAT``. Bilinear interpolation softens detail at the pixel scale.

Star colours: measured, not guessed
-----------------------------------

**Symptom.** Bright stars are white, or their colours look arbitrary; blue stars have a blue halo round a reddish
core.

**Why.** A refractor brings blue to a slightly different focus, so a star's blue light spreads into a wide halo. The
core alone reads too red, the halo too blue. The true colour is the ratio of the star's total light in each channel.

**Fix.** :func:`rawsky.stars.colour.colour_stars` measures each star's total light per channel at its Gaia position,
separates neighbours in crowded fields, sets white from Sun-like stars, and paints the colour back.
:func:`rawsky.stars.checks.report_card` scores the result against Gaia's BP-RP. Gaia only says where the stars are and
which are Sun-like: each colour is measured on the image.

**Example.** :ref:`sphx_glr_auto_examples_plot_double_cluster.py`: 729 stars scored, 0.9 % on the wrong side of
white, Spearman -0.93.

**Where it fails.** Catalogue positions off by more than about 1 px (a bad plate solve), stars clipped out to their
wings, very crowded cores, close Gaia doubles. The report card assumes the colour scale is already balanced to the
Sun, and says nothing about how saturated the colours are, only their order and side. Gaia's own colours are wrong
for blended stars (:func:`rawsky.stars.gaia.blended` flags them).

Rays round bright stars
-----------------------

**Symptom.** Thin straight rays out of every bright star, fixed to the optics, not the sky.

**Why.** An objective's edges, or anything in the light path, scatter light into rays. Nearby nebula striations look
much like them, so a blur or a star mask that hides the rays hides those too.

**Fix.** :mod:`rawsky.stars.rays` unwraps the image round each star into angle and radius, where a ray is thin in angle
and long in radius, and removes only that. `find_ray_stars` picks the stars and how far their rays reach.

**Example.** :ref:`sphx_glr_auto_examples_plot_pleiades.py`: the stack, the rays removed, and what was taken out.
The defaults are a light touch, because every changed pixel can go wrong; the example uses bolder settings, which
it names, so the effect shows.

**Where it fails.** A real filament that points straight at the star is removed with the rays. Rays inside the
clipped core are left. A star inside bright nebula gets a reach well past its rays. With the defaults, stars whose clipped
core is under about 6 px are not picked: in the example's crop, two of the nine stars the author de-rayed by hand
(Celaeno, Asterope) are left alone.

Which colour is real? (agreement, at_positions)
-----------------------------------------------

**Symptom.** A galaxy or nebula shows colour mottling, and you cannot tell real colour from colour noise.

**Why.** In one stack they look alike. Two stacks with independent noise (two nights, or odd and even subs) tell them
apart: real colour is in both, noise is not.

**Fix.** :func:`rawsky.agreement.measure` compares the two stacks' colour at each scale and brightness and finds the share
both agree on; `weighted_colour` rebuilds the colour keeping only that share. Colour is only ever removed, never
added. Features too small for that, such as H II regions, are tested where a catalogue puts them
(`agreement.at_positions`), against random positions as a null.

**Example.** :ref:`sphx_glr_auto_examples_plot_m33.py`: two nights of M33. The colour index e is 2 ln G - ln(R B):
negative is pinker, positive greener. The H II regions read e -0.016 +- 0.009 and -0.023 +- 0.008 against the disk
round them (the two nights); the same measurement at random positions reads +0.022 +- 0.013 and +0.008 +- 0.011. On
this crop the random positions read as large as the regions on the first night, so that night alone shows nothing;
the second night's regions are 2.9 of their own sigma pinker than the disk, and 2.3 sigma from the random positions.

**Where it fails.** Anything both stacks share counts as real: a flat-field error, a gradient left in both, star
halos outside the star mask. Two nights catch more of this than odd and even halves of one night, which share sky,
flats and calibration masters. The colour at the largest scale is kept untested, so an overall tint passes through.
Brightness levels with too few independent patches get no measurement.
