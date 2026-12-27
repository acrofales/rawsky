# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Keep or reject each sub of a night, judged against that night's best subs.

Method: `judge` takes each sub's star size (half-flux radius, HFR), star count and elongation, and compares them
with the night's sharpest subs (the median of the `n_best` lowest HFRs is the night's best HFR):

- ``cloud``: HFR above `cloud_hfr` x best, or (by star count) fewer than `cloud_stars` x the clear-sky count;
- ``defocused``: HFR above `defocused` x best; ``soft``: HFR above `soft` x best (only the first of these three);
- ``thin cloud``: fewer than `thin_stars` x the clear-sky count (`thin_stars_defocused` x for a defocused sub);
- ``trailed``: elongation above `elong_max`, or share of elongated stars above `frac_elong_max`, each raised to the
  sharpest subs' median plus a margin when one is given (sharp stars show the optics' own elongation).

The clear-sky star count is the median of the `n_clear` highest counts among subs that are not soft. A sub with any
reason is rejected. Given each sub's transparency, cloud and thin cloud come from it instead of the star count: a
turbulent night loses faint stars under the detection threshold without losing any light, and the star count reads
that as thin cloud.

Assumptions: one group of subs of one target, exposure and ISO (grade each group on its own); most of the night clear
and in focus, so that its best subs are a fair reference (otherwise pass `reference_hfr` from a good night).

Where it fails: a night with no good subs grades its least bad as keepers, unless `reference_hfr` is given.

Usage
-----
>>> rules = GradeRules(soft=1.30, defocused=1.6, cloud_hfr=3.0, cloud_stars=0.05, thin_stars=0.35,
...                    thin_stars_defocused=0.1, elong_max=1.3, frac_elong_max=0.5, elong_margin=0.10,
...                    frac_elong_margin=0.15)
>>> verdicts = judge(hfr, nstars, elong, frac_elong, rules)
>>> [v.why for v in verdicts if not v.keep]

The cut factors have no defaults: they depend on the optics, the seeing and how many subs you can spare. Measured
values: on 19 Nov 2026 (M42, 3.2 s subs) `soft` 1.15 kept 75 subs and 1.30 kept 134, with the keepers' median HFR
only 5 % higher; an earlier night (M31, 30 s subs, dark site) used 1.15. The other values above are the ones every
night in ``tests/data/grade`` was graded with, which `judge` reproduces exactly.
"""

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from rawsky import _check


class Reason(StrEnum):
    """Why a sub is rejected."""

    CLOUD = "cloud"
    DEFOCUSED = "defocused"
    SOFT = "soft"
    THIN_CLOUD = "thin cloud"
    TRAILED = "trailed"


@dataclass(frozen=True)
class GradeRules:
    """The cuts `judge` applies. Factors multiply the night's best HFR or clear-sky star count; see the module
    docstring for what each cut means and the values measured so far.

    elong_margin, frac_elong_margin: None makes `elong_max` / `frac_elong_max` absolute limits; a number raises each
    to the sharpest subs' median plus it. cloud_transparency, thin_transparency: fractions of the night's best
    transparency, needed only when `judge` is given transparency. n_best: subs that set the best HFR and the
    trailing baseline. n_clear: subs that set the clear-sky star count and the best transparency.
    """

    soft: float
    defocused: float
    cloud_hfr: float
    cloud_stars: float
    thin_stars: float
    thin_stars_defocused: float
    elong_max: float
    frac_elong_max: float
    elong_margin: float | None = None
    frac_elong_margin: float | None = None
    cloud_transparency: float | None = None
    thin_transparency: float | None = None
    n_best: int = 10  # the frozen scripts' value: enough subs for a stable median on a night of 30 or more
    n_clear: int = 20  # likewise


@dataclass(frozen=True)
class Verdict:
    keep: bool
    reasons: tuple[Reason, ...]

    @property
    def why(self) -> str:
        """The reasons joined with '+', as the sorting scripts wrote them ('' for a keeper)."""
        return "+".join(self.reasons)


def _limit(floor, sharp, margin):
    return floor if margin is None else max(floor, float(np.median(sharp)) + margin)


def judge(hfr, nstars, elong, frac_elong, rules: GradeRules, *, transparency=None, reference_hfr=None) -> list[Verdict]:
    """Keep or reject each sub of one group (one target, exposure and ISO).

    hfr: each sub's median half-flux radius, px. nstars: stars detected. elong: median elongation (long / short axis).
    frac_elong: share of stars more elongated than 1.3. transparency: optional, each sub's star flux against a
    reference sub (`measure_transparency`); NaN (not measured) counts as cloud. reference_hfr: optional best HFR to
    judge against, px, instead of this night's (to grade a poor night against a good one).

    >>> v = judge(hfr, nstars, elong, frac_elong, rules, transparency=t)
    """
    hfr, nstars, elong, frac_elong = (np.asarray(a, float) for a in (hfr, nstars, elong, frac_elong))
    _check.one_length(hfr=hfr, nstars=nstars, elong=elong, frac_elong=frac_elong)
    r = rules
    if transparency is not None:
        if r.cloud_transparency is None or r.thin_transparency is None:
            raise ValueError("judging by transparency needs rules.cloud_transparency and rules.thin_transparency")
        transparency = np.asarray(transparency, float)
        _check.one_length(hfr=hfr, transparency=transparency)
    sharp = np.argsort(hfr, kind="stable")[:r.n_best]
    best = float(np.median(hfr[sharp])) if reference_hfr is None else float(reference_hfr)
    elim = _limit(r.elong_max, elong[sharp], r.elong_margin)
    flim = _limit(r.frac_elong_max, frac_elong[sharp], r.frac_elong_margin)
    clear = hfr < r.soft * best
    counts = nstars[clear] if clear.any() else nstars  # no sub sharp enough: the clear-sky count from all of them
    nclear = float(np.median(np.sort(counts)[-r.n_clear:]))
    if transparency is not None:
        measured = transparency[np.isfinite(transparency)]
        tbest = float(np.median(np.sort(measured)[-r.n_clear:])) if len(measured) else np.nan
        rel = transparency / tbest
    out = []
    for i in range(len(hfr)):
        why = []
        if transparency is None:
            cloud = nstars[i] < r.cloud_stars * nclear
            thin = nstars[i] < (r.thin_stars if hfr[i] < r.defocused * best else r.thin_stars_defocused) * nclear
        else:
            cloud = not rel[i] >= r.cloud_transparency  # NaN: not measured, counts as cloud
            thin = rel[i] < r.thin_transparency
        if hfr[i] > r.cloud_hfr * best or cloud:
            why.append(Reason.CLOUD)
        elif hfr[i] > r.defocused * best:
            why.append(Reason.DEFOCUSED)
        elif hfr[i] > r.soft * best:
            why.append(Reason.SOFT)
        if Reason.CLOUD not in why and thin:
            why.append(Reason.THIN_CLOUD)
        if elong[i] > elim or frac_elong[i] > flim:
            why.append(Reason.TRAILED)
        out.append(Verdict(not why, tuple(why)))
    return out
