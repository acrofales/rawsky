# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Small numerics shared across modules: robust noise around zero, the aperture edge rule."""

import numpy as np

MAD_TO_SIGMA = 1.4826
"""sigma / MAD for a normal distribution, 1 / Phi^-1(3/4) = 1.4826 (astropy.stats.mad_std uses the same factor,
to more digits)."""

ON_CIRCLE = 1e-9
"""Radii are widened by this: photutils leaves out a pixel whose centre lies exactly on a circle, the validated runs
counted it (12 pixels at r = 10)."""


def mad0(x, axis=None):
    """Robust sigma of values that should be 0 (residuals, high-passed images): 1.4826 * median(|x|).

    Its callers test |x| < k * sigma or x > k * sigma around 0, so sigma is measured around 0 as well.
    astropy.stats.mad_std measures around the data's median, and astropy has no zero-centred variant
    (median_absolute_deviation uses one `func` for both the centre and the outer median).
    The 1.4826 assumes the core is normal: true for stack residuals (M42 HDR fit: 1-99 % quantiles within
    0.05 sigma of a Gaussian); stars and hot pixels make heavy tails, which is why a median is used.
    """
    return MAD_TO_SIGMA * np.median(np.abs(x), axis)
