Glossary
========

.. glossary::

   sub, stack
      A sub is one exposure. A stack is many subs of the same field, aligned on the stars and averaged: the noise
      falls as the square root of the number of subs, so faint objects appear that no single sub shows.

   sigma clipping
      How a stacker rejects outliers: at each pixel, values far (some number of sigma) from the others are left out
      of the average. Bright satellite and aircraft trails are removed this way; faint ones are not.

   dithering
      Moving the telescope by a few pixels between subs, so that a fixed pattern on the sensor lands on different
      parts of the sky in every sub and averages away in the stack.

   plate solution
      The mapping from pixel positions to sky coordinates, written into the image's header by a plate solver
      (Siril, ASTAP, astrometry.net). rawsky uses it to find where catalogue stars fall on the image.

   matched filter
      Searching for a shape you know in advance by averaging the image over exactly that shape at every position:
      the shape's light adds up while the noise averages down, so it is found far below the noise of one pixel.
      :mod:`rawsky.streaks` averages along lines of the expected streak length.

   HFR
      Half-flux radius: the radius of the circle round a star that holds half its light, in pixels. A measure of
      star size that, unlike a Gaussian's width, includes the faint wings that poor focus and seeing spread light
      into. Smaller is sharper.

   FWHM
      Full width at half maximum: how wide a star is at half its peak brightness, in pixels, here from a 2D
      Gaussian fitted to the star. It follows the star's core, so it ignores the faint wings that HFR counts, and,
      unlike HFR, it does not grow with the sky's noise.

   elongated, elongation
      How stretched a star is: the ratio of its long axis to its short one (1 is round). Stars elongated all in one
      direction mean the mount trailed during the sub.

   PSF
      Point spread function: the shape a point of light, such as a star, takes in the image, set by the optics,
      focus and seeing. Every star in one area of an image has the same PSF, only brighter or fainter.

   band
      In :mod:`rawsky.agreement`, the colour that appears between two neighbouring blur scales: the colour detail of
      roughly one size, measured separately from the others.

   sky sigma
      How much the empty sky's brightness jumps from pixel to pixel: its noise, measured robustly so stars do not
      count. "5 sigma" means five times that noise above the sky, which is how bright something has to be before
      it is unlikely to be noise.

   Gaia BP-RP
      A star's colour as the Gaia satellite measured it: its brightness through a blue filter (BP) minus through a red
      one (RP), in magnitudes. Larger is redder. The Sun is about 0.82. rawsky uses it only to check colours measured
      on your image, and to pick Sun-like stars for white.

   Spearman-Brown
      If two stacks agree with correlation r, their average agrees with the truth more than either does: the share
      of it that is real is 2r / (1 + r). :mod:`rawsky.agreement` uses this to turn the agreement between two stacks into
      how much of their average's colour to keep.

   null test
      The same measurement made where there should be nothing to find, for example at random positions instead of
      catalogue ones. If the null reads as large as the real result, the result is not trustworthy.

   linear vs stretched
      A linear image's pixel values are proportional to the light that fell on them: a stack straight from Siril,
      which looks almost black. Stretching brightens the faint parts much more than the bright ones so the eye can
      see them, and ruins that proportionality. rawsky measures on linear data only; stretching is left to you.

   CFA, BAYERPAT
      A colour camera's sensor sees one colour per pixel through a grid of red, green and blue filters (the colour
      filter array). BAYERPAT names the grid's top-left 2x2 order, for example RGGB. Debayering fills in the two
      missing colours at each pixel.

   sky-limited
      A sub whose sky noise is well above the camera's read noise (`rawsky.subexp`'s ratio of about 5 or more):
      longer subs then gain little.

   t and e
      The two colour indices rawsky measures. t = ln(B/R): above 0 bluer, below 0 warmer. e = 2 ln G - ln(R B):
      below 0 pinker, above 0 greener. 0 is white for t after the white point is set.

   real share
      The part of a colour band's variation that two independent stacks agree on, from :term:`Spearman-Brown`: 1 is
      all real, 0 all noise. `rawsky.agreement` keeps that share of each band.

   k (walking noise)
      How far the pattern measured on the odd subs agrees with the one on the even subs: near 1 a strong shared
      pattern, near 0 or below none, and then the correction should not be applied.
