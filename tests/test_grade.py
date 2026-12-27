# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

from rawsky import grade

DATA = Path(__file__).parent / "data" / "grade"

# The rules the frozen sorting script used on every night in tests/data/grade (m42/assess.py).
FROZEN = grade.GradeRules(soft=1.30, defocused=1.6, cloud_hfr=3.0, cloud_stars=0.05, thin_stars=0.35,
                          thin_stars_defocused=0.1, elong_max=1.3, frac_elong_max=0.5,
                          elong_margin=0.10, frac_elong_margin=0.15)


def groups(name):
    out = defaultdict(list)
    with open(DATA / name, newline="") as f:
        for r in csv.DictReader(f):
            out[r["group"]].append(r)
    return out


def arrays(rows):
    return (np.array([float(r[k]) for r in rows]) for k in ("hfr", "nstars", "elong_all", "frac_elong"))


@pytest.mark.parametrize("name", sorted(p.name for p in DATA.glob("*.csv")))
def test_judge_matches_the_frozen_verdicts(name):
    for rows in groups(name).values():
        verdicts = grade.judge(*arrays(rows), FROZEN)
        assert [("keep" if v.keep else "reject", v.why) for v in verdicts] == [(r["verdict"], r["why"]) for r in rows]


def frames(n=40, hfr=2.0):
    rng = np.random.default_rng(1)
    return (hfr + 0.05 * rng.standard_normal(n), np.full(n, 800.0), np.full(n, 1.1), np.full(n, 0.05))


def test_transparency_replaces_the_star_count_for_cloud():
    """A turbulent frame loses stars but not light: the star count calls it thin cloud, transparency keeps it."""
    hfr, nstars, elong, frac = frames()
    nstars[0] = 200  # soft seeing: faint stars fall under the detection threshold
    t = np.ones(len(hfr))
    t[1], t[2] = 0.75, 0.2  # haze, cloud
    rules = grade.GradeRules(**{**FROZEN.__dict__, "cloud_transparency": 0.3, "thin_transparency": 0.85})
    by_count = grade.judge(hfr, nstars, elong, frac, FROZEN)
    assert by_count[0].reasons == (grade.Reason.THIN_CLOUD,)
    v = grade.judge(hfr, nstars, elong, frac, rules, transparency=t)
    assert v[0].keep
    assert v[1].reasons == (grade.Reason.THIN_CLOUD,) and v[2].reasons == (grade.Reason.CLOUD,)


def test_transparency_is_relative_to_the_nights_best():
    hfr, nstars, elong, frac = frames()
    rules = grade.GradeRules(**{**FROZEN.__dict__, "cloud_transparency": 0.3, "thin_transparency": 0.85})
    t = np.full(len(hfr), 0.5)  # every sub at half the reference's flux: an exposure ratio, not cloud
    assert all(v.keep for v in grade.judge(hfr, nstars, elong, frac, rules, transparency=t))


def test_unmeasured_transparency_counts_as_cloud():
    hfr, nstars, elong, frac = frames()
    rules = grade.GradeRules(**{**FROZEN.__dict__, "cloud_transparency": 0.3, "thin_transparency": 0.85})
    t = np.ones(len(hfr))
    t[3] = np.nan  # too few stars matched the reference
    assert grade.judge(hfr, nstars, elong, frac, rules, transparency=t)[3].reasons == (grade.Reason.CLOUD,)


def test_transparency_needs_its_thresholds():
    with pytest.raises(ValueError, match="cloud_transparency"):
        grade.judge(*frames(), FROZEN, transparency=np.ones(40))


def test_reference_hfr_grades_against_another_night():
    """A night of soft frames graded on its own keeps its best; against a sharper night's best, all are soft."""
    hfr, nstars, elong, frac = frames(hfr=4.5)
    assert sum(v.keep for v in grade.judge(hfr, nstars, elong, frac, FROZEN)) > 30
    v = grade.judge(hfr, nstars, elong, frac, FROZEN, reference_hfr=3.3)  # 4.5 / 3.3 = 1.36: soft, not defocused
    assert all(not x.keep and grade.Reason.SOFT in x.reasons for x in v)
    assert not any(grade.Reason.THIN_CLOUD in x.reasons for x in v)  # clear-sky star count still from this night


def test_trailing_without_margins_is_absolute():
    hfr, nstars, elong, frac = frames()
    elong[:] = 1.35  # optics' baseline elongation: relative limits allow it, absolute ones do not
    rules = grade.GradeRules(**{**FROZEN.__dict__, "elong_margin": None, "frac_elong_margin": None})
    assert all(v.keep for v in grade.judge(hfr, nstars, elong, frac, FROZEN))
    assert all(v.reasons == (grade.Reason.TRAILED,) for v in grade.judge(hfr, nstars, elong, frac, rules))


def test_judge_rejects_mismatched_lengths():
    hfr, nstars, elong, frac = frames()
    with pytest.raises(ValueError):
        grade.judge(hfr[:-1], nstars, elong, frac, FROZEN)
