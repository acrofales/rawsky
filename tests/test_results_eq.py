# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Results that hold arrays compare by content: two runs on the same data are ==, a changed value is not."""

import dataclasses

import numpy as np
import pytest
from astropy.nddata import NDData
from photutils.psf import GriddedPSFModel

from rawsky import agreement as A
from rawsky.stars import colour as C
from rawsky.stars import photometry as P
from rawsky.stars import psf as PS


def _model(v=1.0):
    return GriddedPSFModel(NDData(np.full((1, 5, 5), v), meta={"grid_xypos": [(0, 0)], "oversampling": 1}))


def _value(f):
    t = str(f.type)
    if "ndarray" in t:
        return np.array([1.0, np.nan, 3.0])  # a NaN: still equal to itself here
    if t.endswith("AgreementSettings'>"):
        return A.AgreementSettings()
    if t.endswith("Psf'>"):
        return _make(PS.Psf)
    if t.endswith("Fluxes'>"):
        return _make(P.Fluxes)
    if f.name == "channels":
        return (_model(), _model(), _model())
    if "tuple" in t:
        return (np.array([0, 1]), np.array([2]))
    return 1 if "int" in t else 1.0


def _make(cls):
    return cls(**{f.name: _value(f) for f in dataclasses.fields(cls)})


@pytest.mark.parametrize("cls", [A.Agreement, A.PositionAgreement, C.StarColour, P.Fluxes, PS.Psf])
def test_results_with_arrays_compare_by_content(cls):
    a, b = _make(cls), _make(cls)
    assert a == b
    first = dataclasses.fields(cls)[0]
    changed = dataclasses.replace(b, **{first.name: _changed(getattr(b, first.name))})
    assert a != changed


def _changed(v):
    if isinstance(v, np.ndarray):
        return v + 1
    if isinstance(v, tuple):  # PSF models
        return (_model(2.0),) + v[1:]
    f = dataclasses.fields(v)[1]  # a nested result: change its second field, an array
    return dataclasses.replace(v, **{f.name: _changed(getattr(v, f.name))})


def test_a_nan_score_equals_itself_and_another_type_is_not_equal():
    a = dataclasses.replace(_make(C.StarColour), white=np.nan)
    assert a == dataclasses.replace(_make(C.StarColour), white=np.nan)
    assert a != "a StarColour" and a != _make(P.Fluxes)


def test_float32_nan_and_transparency_nan_compare_equal():
    from rawsky import transparency as T

    a = dataclasses.replace(_make(C.StarColour), white=np.float32("nan"))
    assert a == dataclasses.replace(_make(C.StarColour), white=np.float32("nan"))
    assert T.Transparency(np.nan, np.nan, 3) == T.Transparency(np.nan, np.nan, 3)
    assert T.Transparency(1.0, 0.1, 3) != T.Transparency(1.0, 0.1, 4)
