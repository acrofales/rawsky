# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Robust noise around zero."""

import numpy as np


def mad0(x, axis=None):
    """Robust sigma of values that should be 0 (residuals, high-passed images): 1.4826 * median(|x|).

    Unlike astropy.stats.mad_std, it does not subtract the data's own median first, so an offset counts as
    error instead of being hidden. With mad_std, hdr.fit_scale finds an offset of -5.1 where the truth is -7.5.
    """
    return 1.4826 * np.median(np.abs(x), axis)
