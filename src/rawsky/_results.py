# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Equality for result dataclasses that hold arrays: the dataclass default compares tuples of fields, and an array
field then raises ("truth value of an array is ambiguous")."""

import dataclasses

import numpy as np


def _same(a, b) -> bool:
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        return a.shape == b.shape and bool(np.array_equal(a, b, equal_nan=a.dtype.kind in "fc" and b.dtype.kind in "fc"))
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if hasattr(a, "grid_xypos") and hasattr(b, "grid_xypos"):  # photutils GriddedPSFModel: == is identity
        return all(_same(getattr(a, k), getattr(b, k)) for k in ("data", "grid_xypos", "oversampling"))
    if isinstance(a, (float, np.floating)) and isinstance(b, (float, np.floating)) and np.isnan(a) and np.isnan(b):
        return True
    return bool(a == b)


def array_eq(self, other) -> bool:
    """Field by field; arrays by content (NaN equal to NaN), PSF models by their data, grid and oversampling."""
    if type(other) is not type(self):
        return NotImplemented
    return all(_same(getattr(self, f.name), getattr(other, f.name)) for f in dataclasses.fields(self))
