Guides
======

One problem per section: what you see in your images, why it happens, what rawsky does about it, the gallery
example that shows it, and when the method does not work. Words in *italics* are explained in the :doc:`glossary`.
Each module's page in the :doc:`api` gives the full method, its assumptions and every parameter.

A few words used throughout. A *sub* is one exposure; a *stack* is many subs aligned and averaged into one image,
which is how faint objects are photographed. Stacking is done with `Siril <https://siril.org>`_, a free astronomy
image processor; rawsky works on the files it reads and writes. Images are *linear* unless said otherwise.

Faint lines in a deep stack (satellite streaks)
-----------------------------------------------

**Symptom.** Thin parallel lines, all at the same angle and of the same length, in a stack of a target near the
celestial equator. You cannot see them in any single sub.

**Why.** Geostationary satellites hang still above the Earth's equator, so while the camera tracks the stars they
drift slowly east to west: during one sub, each of them draws a short line of the same direction and length. Most
are too faint to see in one sub, and too faint for the stacker's *sigma clipping* to reject, but they fall on
different pixels in every sub and add up in the stack.

**Fix.** :mod:`rawsky.streaks` subtracts the stack from each aligned sub, which leaves only what changed between subs,
and searches what is left for lines of the expected length and direction. Because both are known in advance, it finds
streaks fainter than a single pixel's noise: in the module's tests on 24 real subs it found 139 short streaks, none
of which a general-purpose trail finder (``acstools.findsat_mrt``) found. The streak pixels are set to exactly 0,
which Siril treats as missing data, and the subs are stacked again.

**Example.** :ref:`sphx_glr_auto_examples_plot_m42.py` (the Orion Nebula, 192 subs of 20 s) finds the streaks, shows
the strongest and the faintest in their own subs, and the stack before and after masking them.

**Where it fails.** The expected length comes from the sub length, the pixel scale and the target's declination: if
any of them is wrong, the search looks for the wrong line and misses the streaks. Only near-east-west lines are
searched for; trails at other angles (satellites in low orbit, aircraft) need a general trail finder such as
``acstools.findsat_mrt``.

Fine diagonal streaks across the whole stack (walking noise)
------------------------------------------------------------

**Symptom.** Fine streaks or "rain" covering the whole stack, all in one direction: the direction the field drifted
across the sensor during the night.

**Why.** Every sub carries the same faint fixed pattern from the sensor. If the camera was not moved slightly between
subs (*dithering*), the stars drift slowly across the sensor during the night, and aligning the subs on the stars
smears that fixed pattern into lines along the drift.

**Fix.** :mod:`rawsky.pattern` subtracts the stack (shifted back to where each sub sat on the sensor) from every
calibrated sub, which leaves noise plus the sensor pattern, and averages that over all the subs. Only the part that
the odd-numbered and the even-numbered subs agree on is kept (*k* says how well they agree): that is the pattern, not
noise. It is added to the master dark, and the subs are calibrated again with it.

**Example.** :ref:`sphx_glr_auto_examples_plot_m42.py` measures the pattern on 192 subs. Its last figure shows the
stack, the walking noise rebuilt from the pattern (brightened to be seen), and the stack with it subtracted. In that
data the walking noise is weak, about a twentieth of the stack's own noise, so the subtraction barely shows. The
example stops at the measurement and does not write the corrected dark.

**Where it fails.** Nothing is measured under stars, streaks and bright nebula, so nothing is corrected there. If the
odd and even subs share no pattern, *k* is near 0 or negative, and the result should not be used.

How long should each sub be? Which subs were hazy? (subexp, transparency)
-------------------------------------------------------------------------

**Symptom.** You are not sure whether longer subs would give a better stack, or some subs look dimmer than others.

**Why.** Every sub adds the same dose of the camera's read noise, however long it is. Once the sky's own noise is
much larger than that (the sub is *sky-limited*), longer subs gain little, and lose more to wind, satellites and
tracking errors. Haze or thin cloud dims a sub's stars and sky together; stacked at full weight, a dim sub adds noise.

**Fix.** :mod:`rawsky.subexp` measures the sky noise against the read noise from two lights and two darks of the same
length and ISO, and tabulates what other sub lengths would cost. As a rule of thumb, once the sky's variance is about
5 times the read variance, halving the sub costs only about 17 % more total exposure time for the same result
(14 % of the time is lost to the extra read noise).
:mod:`rawsky.transparency` measures each sub's stars against a reference sub and gives each sub the scale factor that
puts it on one brightness scale, so that Siril's noise weighting weighs hazy subs down.

**Examples.** :ref:`sphx_glr_auto_examples_plot_horsehead.py` measures, under a light-polluted sky, a sky variance
8.0 times the read variance at ISO 800 and 12.4 times at ISO 1600: both sky-limited. :ref:`sphx_glr_auto_examples_plot_m42.py` measures the
transparency of 192 subs.

**Where it fails.** The sky noise must be measured on empty sky: a patch on nebula or galaxy counts their light as
sky. Darks at a different ISO or exposure from the lights give the wrong read noise. For transparency, patchy cloud
dims stars unevenly, which shows as ``Transparency.scatter`` above about 0.1; and a sub needs at least 20 usable stars
(``MIN_STARS``), so a small field, or a sparse one, gets no measurement.

A clipped core (HDR)
--------------------

**Symptom.** The bright centre of a nebula or galaxy, or the brightest stars, are flat white in the stack, with no
detail.

**Why.** The long subs saturate there: the sensor's pixels filled up. A stack of short subs of the same field keeps
that detail, but is too noisy everywhere else to use alone.

**Fix.** :mod:`rawsky.hdr` measures how much brighter the long stack is than the short one, on pixels where both are
well exposed, then fills the long stack's clipped areas from the short stack scaled by that factor, with smooth
transitions. Tested on artificial pairs cut from real stacks of four targets, where the right answer is known, the
measured factor was within 2 % of it.

**Example.** :ref:`sphx_glr_auto_examples_plot_m42_hdr.py` merges stacks of 30 s and 2.5 s subs of the Orion
Nebula's core: the four bright stars at its centre (the Trapezium), lost in the long stack, come back.

**Where it fails.** The two stacks must be aligned to each other and processed the same way (no separate colour
balance or stretch). If the short stack has too few pixels that are both well exposed and unclipped, there is nothing
to measure the factor on, and it raises an error.

Stars too red after debayering
------------------------------

**Symptom.** With a colour camera, stars come out redder, or paler, than they should, even after colour calibration.

**Why.** A colour sensor records one colour per pixel (the *CFA*), and debayering fills in the other two. Siril's
debayering methods shift star colours (3-13 % too red), and white-balancing before them still pulls coloured stars
4-19 % towards white (as measured for :func:`rawsky.debayer.bilinear`).

**Fix.** :func:`rawsky.debayer.bilinear` debayers the calibrated subs, before Siril aligns and stacks them. It keeps
each star's total light in every channel, so its colour is preserved.

**Example.** :ref:`sphx_glr_auto_examples_plot_m42.py`, first figure: one calibrated sub, one colour per pixel, and
the same sub debayered.

**Where it fails.** A wrong colour order (*BAYERPAT*) puts the colours on the wrong pixels without any error: take it
from the file's header. Bilinear interpolation slightly softens detail at the scale of single pixels.

Star colours: measured, not guessed
-----------------------------------

**Symptom.** Bright stars are all white, or their colours look arbitrary; blue stars show a blue halo round a reddish
core.

**Why.** A lens or refractor does not bring all colours to exactly the same focus: blue light spreads into a wider
halo. A star's core alone then reads too red and its halo too blue. A star's true colour is the ratio of its total
light in each colour, core and halo together, and in a crowded field neighbouring stars' halos overlap.

**Fix.** :func:`rawsky.stars.colour.colour_stars` measures each star's total light per colour at the position the
Gaia star catalogue gives, separating neighbours in crowded fields, takes white from the stars with the Sun's colour,
and paints each star in its measured colour. :func:`rawsky.stars.checks.report_card` scores the result against
Gaia's own colours (*Gaia BP-RP*). Gaia only says where the stars are and which are Sun-like: every colour is
measured on your image.

**Example.** :ref:`sphx_glr_auto_examples_plot_double_cluster.py` (a pair of star clusters in Perseus) scores 729
stars: 0.9 % come out on the wrong side of white, and the measured and Gaia colours rank the stars almost the same
way (Spearman correlation -0.93; negative because the two scales run in opposite directions). Its last figure shows
single stars from blue to red, in the stack and painted.

**Where it fails.** The image needs a *plate solution* accurate to about a pixel, or stars are measured in the wrong
place. Stars clipped out into their wings, very crowded cluster cores and close pairs of stars are not measured well.
The report card assumes white is already set from Sun-like stars, and checks only the order of the colours and which
side of white each star falls, not how strong the colours are. Gaia's own colours are wrong for blended stars
(:func:`rawsky.stars.gaia.blended` flags them).

Rays round bright stars
-----------------------

**Symptom.** Thin straight rays out of every bright star. They come from the telescope, not the sky.

**Why.** The edges of the lens, or anything in the light path, scatter light into rays. Faint nebula streaks near
bright stars can look much like them, so blurring, or a star mask that hides the rays, hides those too.

**Fix.** :mod:`rawsky.stars.rays` unwraps the image round each star into angle and distance, where a ray is thin in
angle and long in distance, and removes only that. :func:`rawsky.stars.rays.find_ray_stars` picks the stars that
have rays and how far they reach.

**Example.** :ref:`sphx_glr_auto_examples_plot_pleiades.py` (the Pleiades star cluster and the reflection nebula
round it) shows the stack, the rays removed, and what was taken out. The defaults are a light touch, because every
changed pixel can go wrong; the example uses bolder settings, which it names, so the effect shows clearly.

**Where it fails.** A real nebula filament that points straight at a star is removed along with the rays. Rays
inside a star's clipped core are left. A star inside bright nebula is given a reach well past its actual rays. By
default only stars whose clipped core is at least 6 px across are picked (``RayFindSettings.min_clip_px``): rays on
fainter stars are left unless you lower it.

Which colour is real? (agreement, at_positions)
-----------------------------------------------

**Symptom.** A galaxy or nebula shows colour mottling, and you cannot tell real colour from colour noise.

**Why.** In one stack they look alike. Two stacks with independent noise (two nights, or the odd and even subs of one
night) tell them apart: real colour is in both, noise is not.

**Fix.** :func:`rawsky.agreement.measure` compares the two stacks' colour at each scale and brightness and finds the
share both agree on (the *real share*); :func:`rawsky.agreement.weighted_colour` rebuilds the colour keeping only
that share. Colour is only ever reduced, never added. Features too small for that, such as star-forming regions in a
galaxy, are tested where a catalogue puts them (:func:`rawsky.agreement.at_positions`), with the same measurement at
random positions as a *null test*.

**Example.** :ref:`sphx_glr_auto_examples_plot_m33.py` uses two independent stacks of the Triangulum Galaxy, one from two nights
and one from a third. It measures the
colour index *e* (below 0 pinker, above 0 greener) of the galaxy's star-forming regions, which glow pink in hydrogen
light, against the galaxy's disk round them. In the first stack the random positions read as far from 0 as the
regions do, so that stack alone shows nothing. In the second the regions are 2.9 times their own uncertainty
pinker than the disk, and 2.3 times from the random positions: a hint, not a firm detection.

**Where it fails.** Anything both stacks share counts as real: a flat-field error, a gradient left in both, star
halos outside the star mask. Two nights catch more of this than odd and even subs of one night, which share the sky,
the flats and the calibration frames. The colour at the largest scale is not tested, so an overall colour cast
passes through. Brightness levels with too few independent patches get no measurement.
