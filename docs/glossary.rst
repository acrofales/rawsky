Glossary
========

.. glossary::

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
