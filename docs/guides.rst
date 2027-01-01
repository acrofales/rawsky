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
streaks fainter than a single pixel's noise: on 24 real full-frame subs it found 123 short streaks, none of which a
general-purpose trail finder (``acstools.findsat_mrt``) found (the example below runs on a crop, so it finds fewer). The streak pixels are set to exactly 0,
which Siril treats as missing data, and the subs are stacked again.

*How.* The difference between sub and stack is divided by the local noise (measured in 16 px blocks, so bright nebula
with more noise does not read as signal). The expected streak length is the satellites' drift during one sub: the
sky turns 15 arcseconds per second, shortened by the cosine of the target's declination, divided by the pixel scale.
The search is a *matched filter*: the image is averaged along lines of exactly that length, at each angle near
east-west, which adds up a streak's faint light along its length while the noise averages down. Any
place where that average stands more than 6 times its own noise above zero is a streak (``z``). Angles up to 9
degrees off east-west are searched (``tilt_deg``): satellites in slightly tilted orbits also drift north-south,
so their streaks lean by up to about their tilt (on the M42 subs, streaks in one sub spread up to 7.5 degrees). Each streak is masked
as a band a few pixels wide, wider for brighter streaks.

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
noise. It is added to the master dark (the median of the night's dark frames, which records the sensor's own
signal for the exposure and temperature), and the subs are calibrated again with it.

*How.* Siril's registration says where each sub sat on the sensor, so the stack can be shifted and rotated back onto
the sensor's pixels and subtracted; the sky cancels and noise plus pattern remain. Stars, streaks and bright nebula
are masked first, because they never cancel exactly. The residuals are averaged separately over the odd-numbered and
the even-numbered subs. Their noise is independent, so it averages out of their product: *k* is the mean of that
product over the mean square of the combined average, the share of the average that is real pattern. The pattern is
the average times *k*, and each pixel is trusted less the fewer subs measured it.

**Example.** :ref:`sphx_glr_auto_examples_plot_m42.py` measures the pattern on 192 subs. Its last figure shows the
stack, the walking noise rebuilt from the pattern (brightened to be seen), and the stack with it subtracted. In that
data the walking noise is weak, about 1/18 of the stack's fine detail and noise, so the subtraction barely shows. The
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
Siril reads that noise after aligning the subs, which changes it a little from sub to sub; to set the weights
yourself, write each sub with its :func:`rawsky.grade.weigh` weight (:func:`rawsky.siril.write_fits`, ``weight=``)
and stack with ``stack_command(..., weight="nbstack")``.

*How.* Subtracting two lights of the same length removes everything they share (sky glow, stars, the sensor's fixed
pattern) and leaves the noise of both, sqrt(2) times one light's; two darks give the read noise the same way. The noise is a robust
spread (the median absolute deviation), so stars barely move it. The sky's share is the light's noise squared minus
the dark's. Shorter subs in the same total time add one more read noise each: the noise grows by
sqrt(1 + 1 / (ratio x t / t0)) / sqrt(1 + 1 / ratio), with *ratio* the sky variance over the read variance at the
measured length t0. For transparency, each star's light is the sum inside a circle minus the sky round it (aperture
photometry, from photutils); a sub's transparency is the median, over the stars, of its flux over the reference
sub's flux for the same star.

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

*How.* The factor is a straight-line fit between the two stacks' green pixels that are unclipped in both and bright
in the long stack. The noisier short stack is the variable being fitted, and the pixels are chosen by the long
stack's brightness: fitted the other way round, the short stack's noise biases the factor (on M42, 13.23 instead of
12.77). The long stack's weight then falls smoothly from 1 to 0 as its pixels approach clipping, and where it falls
the scaled short stack takes over, so no seam shows; elsewhere the long stack is used as it is.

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

*How.* Each missing colour at a pixel is the average of the nearest pixels that recorded it (bilinear interpolation,
the standard kernels; Losson et al. 2010). Averaging is linear and does not depend on the other colours, so a star's
total light in each channel comes out the same as the light that channel's pixels recorded. Every Siril debayer,
including the one it calls bilinear, rebuilds red and blue from the green detail and assumes colour changes slowly
across a few pixels; a star is only 2-3 pixels across, so its colour is pulled towards the sky's.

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

*How.* Star positions come from Gaia DR3 (Gaia Collaboration, Vallenari et al. 2023), moved to the date of the image.
Each channel's *PSF*, the shape every star has in that colour, is measured on the image: its core from faint isolated
stars stacked together at each point of a grid (the shape changes across the field), its far halo from the brightest
stars. Then all stars are fitted at once at their known positions with those shapes, one linear least-squares solve
per channel, so each pixel's light is shared out between the stars that sent it. Each star's light is its fitted
amount plus whatever the fit left over close to it, which holds what the average shape got wrong about that star.
White is set so that stars with the Sun's colour come out neutral. Stars whose Gaia colours are themselves blended are
flagged with Gaia's own test (Riello et al. 2021).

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

*How.* In the unwrapped image (rows are angle, columns distance from the star) the star's smooth halo is the same at
every angle, so subtracting the median over a few degrees of angle at each distance removes it and leaves the rays.
Taking the median of that along distance then keeps what runs straight out from the star and drops field stars and
trails that cross it. Rays fainter than a few times their own noise are dropped, no pixel loses more than its own
light, and the rays are mapped back onto the image and subtracted. The same unwrap-and-median idea finds diffraction
spikes in survey images (Diego et al. 2024).

**Example.** :ref:`sphx_glr_auto_examples_plot_pleiades.py` (the Pleiades star cluster and the reflection nebula
round it) shows the stack, the rays removed, and what was taken out. The defaults are a light touch, because every
changed pixel can go wrong; the example uses bolder settings, which it names, so the effect shows clearly.

**Where it fails.** A real nebula filament that points straight at a star is removed along with the rays. Rays
inside a star's clipped core are left. A star inside bright nebula is given a reach well past its actual rays. By
default only stars whose clipped core reaches at least 6 px from the star's centre are picked
(``RayFindSettings.min_clip_px``): rays on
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

*How.* Both stacks are blurred at a series of scales, and at each scale two colour indices are taken: blue against
red, and green against pink. The colour that appears between two neighbouring scales is one *band*. Pixels are
grouped by brightness, because faint parts are noisier. In each band and brightness group, the correlation r between
the two stacks is the share of the band that both contain; in their average the real share is 2r / (1 + r), the
Spearman-Brown formula (Spearman 1910; Brown 1910). For catalogue positions, each region's colour inside a small
circle is compared with a ring of the galaxy round it, and the same is done at random positions in the galaxy to see
how far from zero chance alone reads.

**Example.** :ref:`sphx_glr_auto_examples_plot_m33.py` uses two independent stacks of the Triangulum Galaxy, one from two nights
and one from a third. It measures the
colour index *e* (below 0 pinker, above 0 greener) of the galaxy's star-forming regions, which glow pink in hydrogen
light, against the galaxy's disk round them. In both stacks the regions read pinker than the random positions, by 2.4 and 2.3
times the combined uncertainty. But the random positions should read 0, and in the first stack they read 1.7 times
their uncertainty away from it, so the uncertainties are probably too small: a hint in both, not a firm detection.

**Where it fails.** Anything both stacks share counts as real: a flat-field error, a gradient left in both, star
halos outside the star mask. Two nights catch more of this than odd and even subs of one night, which share the sky,
the flats and the calibration frames. The colour at the largest scale is not tested, so an overall colour cast
passes through. Brightness levels with too few independent patches get no measurement.

Which subs to keep? (grade)
---------------------------

**Symptom.** A night's subs are not all equally good: some were taken through passing cloud, some while the focus
drifted or the seeing was poor, some while the mount trailed. Stacking them all makes the stack softer or noisier
than stacking only the good ones; finding them by eye in hundreds of subs takes hours.

**Why.** Each of these leaves a mark you can measure on the stars. Cloud dims them, so fewer are detected and each
is fainter. Poor focus and poor seeing make them bigger. Trailing stretches them in one direction.

**Fix.** :mod:`rawsky.grade` measures every sub's stars and keeps or rejects it against the night's own best subs.
:func:`~rawsky.grade.measure` gives a sub's numbers: its :term:`HFR` (star size), how many stars it has, and how
:term:`elongated <elongated, elongation>` they are. :func:`~rawsky.grade.judge` compares each sub with the night's best and gives each rejected sub
its reasons: ``cloud``, ``defocused``, ``soft``, ``thin cloud`` or ``trailed`` (``defocused`` means much larger
stars than the best, from poor focus or from bad seeing alike: check whether the focus really moved before
refocusing). How far from the best a sub may be
is yours to set (:class:`~rawsky.grade.GradeRules`): there are no defaults, because it depends on your optics, your seeing and how many
subs you can spare. On one night of M42 (19 Nov 2026, 3.2 s subs), allowing stars 15 % larger than the best (``soft=1.15``) kept 75 subs; allowing
30 % kept 134, and their median star size was only 5 % larger. It works on the camera's raw files straight off the
card (:func:`~rawsky.grade.read_raw_green`, at the field, with ``pip install "rawsky[raw]"``; subtract a master
dark made the same way, the median of ``read_raw_green`` over the night's dark frames), or on Siril's calibrated FITS
files (on four subs calibrated with a dark and no flat, both gave HFR to within 0.001 px, measured outside the
test suite; after a flat, take the clipped pixels from the raw file). :func:`~rawsky.grade.measure_transparency` measures how much light each sub lost
to cloud by comparing its stars' brightness with a reference sub's, and :func:`~rawsky.grade.write_csv` writes one row per sub.
:func:`~rawsky.grade.weigh` turns the transparency and sky noise into each sub's worth to the stack, counted in
reference subs, so nights compare before stacking. It is the weight Siril's noise weighting means to give subs scaled
by :func:`rawsky.transparency.scales`, with the default additive normalisation (``-norm=add``): on one hazy M31 night
the two agreed to 1.8 % before registration. Siril measures the noise after registration, which lowers it unevenly,
so its own weights may cost the stack depth.

**Example.** :ref:`sphx_glr_auto_examples_plot_grade.py` grades another night of M42 (10 Dec 2026, 20 s subs): each sub's star size, star
count and elongation through the night, which subs are rejected and why, and one star in the sharpest, the softest
kept and the most trailed sub.

*How.* The sky is fitted and subtracted (photutils' ``Background2D``), stars are found as local peaks, and a 2D
Gaussian fitted to each isolated, unclipped star gives its width and elongation. Star size is the HFR rather than
the Gaussian's width: the HFR is the radius holding half the star's light, so it includes the wings that poor
focus and seeing spread light into, which a Gaussian fit ignores. Measured outside the test suite, on a night with
a defocused stretch (M31
at a dark site, Nov 2026: 35 subs in focus, 122 defocused, the worst already thrown out), the defocused subs' HFR
was 2.2 times the best and none overlapped the focused ones; their Gaussian FWHM was 1.24 times the best, and 52 of
the 122 fell within the focused subs' range. It is measured on the brightest unclipped stars
(photutils' ``CurveOfGrowth``). The night's best HFR is the median of its 10 sharpest subs, and the clear-sky star
count the median of its highest counts. For cloud, lost light is a better measure than lost stars: on a night of bad
seeing, faint stars blur below the detection limit without any light being lost, and a star count reads that as
thin cloud. So given each sub's transparency, ``judge`` uses that instead.

Checked, outside the test suite, against the author's earlier sorting scripts on 118 subs of M33 (8 Dec 2026): star size agreed within about 1 %,
star counts within 1.4 %, and 5 of 118 verdicts changed, all within 0.02 px of the softness limit. Transparency,
measured on the raw subs, agreed with the scripts' own (measured on registered, calibrated subs) within 0.8 % on 137
subs of a clear night; on 35 subs of a cloudy one (0.28 to 1.00) the robust spread was 0.36 %, with one sub 8.8 %
high.

**Where it fails.** It grades a night against its own best subs, so on a night with no good subs the least bad are
kept; pass ``reference_hfr`` from a good night of the same target to grade against that instead. HFR reads a few
percent larger under a brighter or hazier sky at the same focus, because the sky's noise adds to the star's light:
measured outside the test suite, a dark night's sharpest subs given a moonlit night's sky read 2 to 13 % larger,
while their Gaussian FWHM did not change. So when grading against another night, also compare the :term:`FWHM`
(``FrameStats.fwhm``): if it grew as much as the HFR, the stars really are larger; if only the HFR grew, it is the
sky. Within one night the sky changes little, and in a stack the effect averages away (the fine detail of the
nebula is noisier, not softer). Star size is
comparable only within one target and framing: it is measured on the brightest unclipped stars, which are bright in
a cluster and faint in a galaxy field, and a fainter star's HFR reads larger (on synthetic stars of one size, 1.91 px,
and 2.28 px with the stars four times fainter; on one night, measured outside the test suite, the best HFR was
2.08 px on the Pleiades and 2.80 px on M33, part of it seeing or focus, which those numbers cannot separate). Grade each group of subs (target, exposure, ISO) on its own. A large galaxy's
core or a nebula filling the frame reads as huge stars unless masked out (``exclude``).
Star size is the median over each sub's 60 brightest unclipped stars, with no detection threshold: a crop or a
short sub with fewer real stars than that fills the 60 with noise and reads far too large. Set
``MeasureSettings.hfr_stars`` to at most half the fewest stars a sub has (``measure`` warns otherwise): the example
above uses 20 for subs of 61 to 77 stars. With very few stars no setting is reliable: on the 15 s subs of the
``horsehead`` dataset (a 1300 px crop, about 17 stars a sub; measured outside the test suite) the median HFR was
14.6 px at the default, 5.4 px at 12 and 4.6 px at 8, still falling. Grade such subs on a larger crop or the full
frame.

References
----------

- Brown, W. 1910, Some experimental results in the correlation of mental abilities, British Journal of Psychology 3,
  296.
- Diego, J. M., et al. 2024, arXiv:2401.16473.
- Gaia Collaboration, Vallenari, A., et al. 2023, Gaia Data Release 3: Summary of the content and survey properties,
  A&A 674, A1.
- Losson, O., Macaire, L., & Yang, Y. 2010, Comparison of color demosaicing methods, Advances in Imaging and Electron
  Physics 162, 173.
- Relaño, M., et al. 2013, A&A 552, A140 (the H II regions of M33 used in the example).
- Riello, M., et al. 2021, Gaia Early Data Release 3: Photometric content and validation, A&A 649, A3.
- Spearman, C. 1910, Correlation calculated from faulty data, British Journal of Psychology 3, 271.
