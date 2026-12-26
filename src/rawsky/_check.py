# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Input checks for the public functions: a wrong input raises a ValueError naming the argument and what it should
be, before numpy fails deeper down with a broadcast or axis error."""

import numpy as np


def rgb(name, a):
    if np.ndim(a) != 3 or np.shape(a)[2] != 3:
        raise ValueError(f"{name} must be (H, W, 3), RGB, got shape {np.shape(a)}")


def plane(name, a):
    if np.ndim(a) != 2:
        raise ValueError(f"{name} must be (H, W), one channel, got shape {np.shape(a)}")


def points(name, a, cols=2):
    if np.ndim(a) != 2 or np.shape(a)[1] != cols:
        raise ValueError(f"{name} must be (N, {cols}), got shape {np.shape(a)}")


def matrix3(name, h):
    if np.shape(h) != (3, 3):
        raise ValueError(f"{name} must be a 3x3 matrix, got shape {np.shape(h)}")


def one_shape(**arrays):
    """Arrays on one grid: their first two axes (H, W) agree."""
    shapes = {k: np.shape(v) for k, v in arrays.items()}
    if len({s[:2] for s in shapes.values()}) > 1:
        raise ValueError(f"{', '.join(shapes)} must have one shape (H, W), got {', '.join(map(str, shapes.values()))}")


def one_length(**arrays):
    lens = {k: len(v) for k, v in arrays.items()}
    if len(set(lens.values())) > 1:
        raise ValueError(f"{', '.join(lens)} must have one length, got {', '.join(map(str, lens.values()))}")


def columns(table, names, name="stars"):
    has = getattr(table, "colnames", None) or getattr(getattr(table, "dtype", None), "names", None)
    has = list(has or table.keys())  # a Table, a structured array, or a dict of columns
    missing = [c for c in names if c not in has]
    if missing:
        raise ValueError(f"{name} needs columns {missing} (has {has})")
