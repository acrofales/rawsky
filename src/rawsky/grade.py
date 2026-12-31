# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Keep or reject each sub of a night, judged against that night's best subs.

The frozen sorting scripts named below are the author's earlier per-night scripts (not published), kept unchanged
as the reference this module was ported from and checked against; their verdicts on four nights are in
``tests/data/grade``, which the tests reproduce.

Method: `judge` takes each sub's star size (half-flux radius, HFR), star count and elongation, and compares them
with the night's sharpest subs (the median of the `n_best` lowest HFRs is the night's best HFR):

- ``cloud``: HFR above `cloud_hfr` x best (with transparency given too: so large an HFR comes from noise peaks, as
  on a clouded-out sub), or (by star count) fewer than `cloud_stars` x the clear-sky count;
- ``defocused``: HFR above `defocused` x best; ``soft``: HFR above `soft` x best (only the first of these three).
  ``defocused`` names the frozen scripts' cut, and means much larger stars, from poor focus or from bad seeing
  alike (telling the two apart is rawsky issue 17 on GitHub);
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
HFR reads larger when the stars are faint against the sky noise, even at the same focus and seeing: the curve of
growth sums the sky's noise left above zero in its cutout along with the star's light (the tests pin this on
synthetic stars). Measured outside the test suite, the sharpest subs of two dark nights given a moonlit night's
noise (2.4 and 1.6 times theirs) and star brightness read 2 to 13 % larger in HFR, on the scale of the `soft` cut,
while their Gaussian FWHM, which the noise does not bias, did not change; in a stack of 16 the effect fell to 0.5-2 %, and the
nebula's fine detail was unchanged at every scale (only noisier). Within one night the sky changes little. Against
another night's `reference_hfr`, check the FWHM: if it grew as much as the HFR, the stars are larger; if only the
HFR grew, under a brighter sky, it is the sky (the frozen scripts measure HFR the same way).
HFR is comparable between subs of one target, not between targets: it is measured on the brightest unclipped stars,
which are bright in a cluster and faint in a galaxy field, and a faint star's HFR reads larger. Measured outside
the test suite, on one night (9 Dec 2026, same optics) the best HFR was 2.08 px on the Pleiades and 2.80 px on M33
(Gaussian FWHM 3.11 and 4.51 px, so
part of that was seeing or focus, which these numbers cannot separate). So pass `reference_hfr` only from another
night of the same target and framing.
Seeing and focus look alike to HFR: M33 on 26 Dec 2026 (bright moon, turbulent seeing) keeps 51 of its 79 subs
graded on its own, and none against 8 Dec's best HFR (2.13 px against 3.57), 76 of them as ``defocused``.

`measure` gives the numbers, on one channel of a sub (the green of a raw file, `read_raw_green`, or of a
Siril-calibrated CFA FITS, `rawsky.debayer.bilinear`, which fills the green the same way): the sky with
photutils' `Background2D`, stars with photutils' `find_peaks`, a 2D Gaussian fitted to each isolated unclipped star
(FWHM, elongation, direction), and the half-flux radius of the brightest stars with photutils' `CurveOfGrowth`.
Measured outside the test suite, on raw files not in the repository (the tests check the method on synthetic stars
and `judge` on the frozen verdicts): against the frozen sorting scripts on the 118 subs of M33 (8 Dec 2026) still on
disk, about 1000 stars each: HFR
1.0 % higher (median; -1.3 to +4.2 %: the curve of growth against the scripts' pixel-by-pixel sum), star count the
same (median; within 1.4 %), elongation within 0.4 %, share of elongated stars within 0.016. Judged with the same
rules, 5 of 118 verdicts changed, all at the softness cut: 3 soft+trailed became trailed (still rejected), 2 soft
became keepers, their HFR within 0.02 px of the limit either way. About 15 s per 20 Mpx sub on one core, as the
scripts took; run subs in parallel for a night's worth. Star size is HFR, not the Gaussian FWHM, because HFR counts the
light a defocused or blurred star spreads into its wings: on the Ager M31 night (7 Nov 2026; 35 subs in focus, 122
of a defocused stretch, its worst already removed) HFR put the defocused subs at 2.24x the best, none within the
focused range (2.94-3.31 px against 6.53-6.88 px); FWHM at 1.24x, 52 of 122 within the focused range. Raw or
FITS gave the same numbers on the four full-frame
raws of the ``horsehead_raw`` dataset (ISO 800 and 1600), calibrated with the same two darks either way, HFR agreed
to 0.001 px, star counts within one star of ~300, elongation within 0.001, share of elongated stars within 0.003,
with the raw file's saturation mask or the FITS's own (0.95 of its maximum: right for a frame calibrated without a
flat, whose clip level is the same everywhere; after a flat it varies with the vignetting, so use the raw's).

`measure_transparency` compares each sub's star fluxes with a reference sub's, matching the stars by the rotation and
shift between the two subs, so cloud can be judged by lost light rather than lost stars, at the field, before any
registration. Measured outside the test suite, against the frozen per-sub transparency (measured on registered,
calibrated subs) of two M31 sets: 137
subs of a clear night (10 Dec 2026, 0.87 to 1.00), the ratio of the two within 0.8 % (robust spread 0.26 %); 35 subs
of a cloudy one (Ager, Nov 2026, 0.28 to 1.00), correlation 0.9997, robust spread 0.36 %, one sub 8.8 % high. The one
sub the frozen measure left out matched nothing here either (NaN).

`weigh` turns transparency and sky noise into each sub's worth to a stack, counted in reference subs: (transparency x
reference sigma / sigma)^2, the inverse variance of the sub once scaled to the reference sub's light. Their sum is a
stack's ideal depth (a noise-weighted mean without rejection; real stacks are shallower), so a night, or the subs a
grading keeps, can be valued before stacking, and nights of another ISO or exposure compare as long as one reference sub
serves them all (untested on real data). It assumes sky-limited faint detail and does not weigh sharpness, though seeing
can lower an aperture's transparency a little. Measured outside the test suite on M31 and M42 stacks made with these
weights: they reach 0.95-1.01 of the predicted depth, and three M42 nights' shares match their stacks' to within 0.012
(details in `weigh`).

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

import csv
import inspect
import warnings
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from rawsky import _check, transparency

# Saturation in a raw file: this share of the range above black. The frozen scripts cut at 3900 raw ADU on the
# Panasonic G9 (white level 4095, black 148): 0.95 of its range.
SAT_FRACTION = 0.95
MATCH_PX = 2.0  # a star matches when within this of the moved reference star, px: well inside `isolation_px`
N_MATCH = 50  # the brightest this many stars of each sub find the rotation and shift between them
SCAN_PX = 8.0  # the rotation search bins star offsets this coarsely, px; its angle step moves the outermost star by half

# How `measure` finds and fits stars: the frozen sorting scripts' values (stars.py, hfr.py), which graded every night
# in ``tests/data/grade``; none was tuned here. They suit stars of HFR about 2-4 px (the author's 1.9"/px); the two
# that most depend on the sampling, the HFR stars' band and clipped-pixel box, are `MeasureSettings`.
DETECT_SMOOTH_PX = 1.0  # stars are found on the sky-subtracted sub smoothed by a Gaussian of this sigma
FIT_SAT_BOX_PX = 3  # a fitted star is left out with a clipped pixel within this many px of its peak
FIT_SIGMA0_PX = 1.5  # the Gaussian fit starts at this sigma on both axes
FIT_SHIFT_PX = 3.0  # the fitted centre stays within this many px of the peak
FIT_SIGMA_RANGE_PX = (0.4, 8.0)  # and its sigmas within this range
HFR_BORDER_PX = 5  # and lie at least `hfr_radius` plus this from the frame's edge
HFR_RING_PX = 4  # the cutout's outer ring this wide sets its sky; the curve of growth stops inside it
HFR_STEP_PX = 0.25  # the curve of growth's radius step, from HFR_START_PX
HFR_START_PX = 0.5  # the frozen scripts' first radius
SKY_SIGMA_STEP = 3  # the sky sigma is the MAD of every third pixel: the frozen scripts' value, for speed
MIN_ANGLE_STARS = 6  # a trail direction needs this many elongated stars: the frozen scripts' value
FEW_STARS = 2  # `measure` warns when it fits fewer than this many times `hfr_stars`: a judgement, not a measured
#                line. On the M42 example's crop (61-77 stars a sub) HFR over 60 stars read twice its value over 20.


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
    n_best: int = 10  # the frozen scripts' value (a judgement there, not measured)
    n_clear: int = 20  # likewise

    def __post_init__(self):
        if self.n_best < 1 or self.n_clear < 1:
            raise ValueError(f"n_best and n_clear must be >= 1 (got {self.n_best}, {self.n_clear})")
        if not (self.cloud_stars <= self.thin_stars and self.thin_stars_defocused <= self.thin_stars):
            raise ValueError("need cloud_stars <= thin_stars and thin_stars_defocused <= thin_stars")
        if None not in (self.cloud_transparency, self.thin_transparency) and \
                self.cloud_transparency > self.thin_transparency:
            raise ValueError("need cloud_transparency <= thin_transparency")
        if not 1 <= self.soft <= self.defocused <= self.cloud_hfr:
            raise ValueError(f"need 1 <= soft <= defocused <= cloud_hfr (got {self.soft}, {self.defocused}, "
                             f"{self.cloud_hfr})")


@dataclass(frozen=True)
class Verdict:
    """One sub's verdict from `judge`: keep it or not, and why not (the `Reason` values, in the order judged)."""

    keep: bool
    reasons: tuple[Reason, ...]

    @property
    def why(self) -> str:
        """The reasons joined with '+', as the sorting scripts wrote them ('' for a keeper)."""
        return "+".join(self.reasons)


def _limit(floor, sharp, margin):
    """The trailing limit: `floor`, raised to the sharpest subs' median plus `margin` (subs not measured left out)."""
    sharp = np.asarray(sharp, float)
    sharp = sharp[np.isfinite(sharp)]
    return floor if margin is None or not len(sharp) else max(floor, float(np.median(sharp)) + margin)


def judge(hfr, nstars, elong, frac_elong, rules: GradeRules, *, transparency=None, reference_hfr=None) -> list[Verdict]:
    """Keep or reject each sub of one group (one target, exposure and ISO).

    hfr: each sub's median half-flux radius, px. nstars: stars detected. elong: median elongation (long / short axis).
    frac_elong: share of stars more elongated than `MeasureSettings.elongated`. hfr NaN (no star measured) counts as
    cloud. transparency: optional, each sub's star flux against a
    reference sub (`measure_transparency`); NaN (not measured) counts as cloud. reference_hfr: optional best HFR to
    judge against, px, instead of this night's (to grade a poor night against a good one).

    >>> v = judge(hfr, nstars, elong, frac_elong, rules, transparency=t)
    """
    hfr, nstars, elong, frac_elong = (np.asarray(a, float) for a in (hfr, nstars, elong, frac_elong))
    _check.one_length(hfr=hfr, nstars=nstars, elong=elong, frac_elong=frac_elong)
    if not len(hfr):
        return []
    r = rules
    if transparency is not None:
        if r.cloud_transparency is None or r.thin_transparency is None:
            raise ValueError("judging by transparency needs rules.cloud_transparency and rules.thin_transparency")
        transparency = np.asarray(transparency, float)
        _check.one_length(hfr=hfr, transparency=transparency)
    finite = np.flatnonzero(np.isfinite(hfr))  # a sub without HFR (NaN) never sets the best
    sharp = finite[np.argsort(hfr[finite], kind="stable")][:r.n_best]
    best = (float(np.median(hfr[sharp])) if len(sharp) else np.nan) if reference_hfr is None else float(reference_hfr)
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
        if not hfr[i] <= r.cloud_hfr * best or cloud:  # NaN: no star measured, counts as cloud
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


# --- Measuring each sub -------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class MeasureSettings:
    """How `measure` finds and measures stars. Defaults are the frozen sorting scripts' values (stars.py, hfr.py),
    which graded every night in ``tests/data/grade``.

    background_box, background_filter: sky map from medians of box x box px tiles, median-filtered over filter tiles.
    detect_sigma: stars peak at least this many sky sigma above the sky (after a 1 px Gaussian smooth); peak_box: a
    peak is the maximum of its box. isolation_px: a star with a neighbour closer than this is left out. stamp_px:
    half-size of the cutout a 2D Gaussian is fitted to. min_sigma_px: fits narrower than this on either axis are hot
    pixels or cosmic rays. elongated: a star more elongated than this counts in `frac_elong`; angle_elong: stars
    more elongated than this set the trail angle. hfr_radius: half-size of the cutout HFR is measured in; hfr_stars:
    the brightest this many unclipped stars give the median HFR: keep it at most half the stars a sub has (crops and
    short subs have few), or the median takes in peaks that are not stars (`measure` warns). hfr_band_px: HFR stars
    are peaks of the difference of Gaussians of these two sigmas, which passes stars and not nebula or noise;
    hfr_sat_box_px: an HFR star with a clipped pixel this close is left out (its halo reaches that far). Scale both
    with the star size if yours are much larger than HFR 2-4 px.
    """

    background_box: int = 16
    background_filter: int = 9
    detect_sigma: float = 15.0
    peak_box: int = 11
    isolation_px: float = 16.0
    stamp_px: int = 8
    min_sigma_px: float = 0.6
    elongated: float = 1.3
    angle_elong: float = 1.15
    hfr_radius: int = 30
    hfr_stars: int = 60
    hfr_band_px: tuple[float, float] = (3.0, 20.0)
    hfr_sat_box_px: int = 15

    def __post_init__(self):
        if self.stamp_px < FIT_SAT_BOX_PX or self.hfr_radius <= HFR_RING_PX + 2 or self.hfr_stars < 1:
            raise ValueError(f"need stamp_px >= {FIT_SAT_BOX_PX}, hfr_radius > {HFR_RING_PX + 2} and hfr_stars >= 1 "
                             f"(got {self.stamp_px}, {self.hfr_radius}, {self.hfr_stars})")


@dataclass(frozen=True, eq=False)
class FrameStats:
    """One sub's numbers. Arrays are per measured star (fitted, unclipped, isolated).

    hfr (px) and n_hfr: median half-flux radius of the brightest unclipped stars and how many gave it. fwhm (px),
    elong: median 2D Gaussian FWHM and elongation. frac_elong: share of stars more elongated than
    `MeasureSettings.elongated`. HFR has no detection threshold, as in the frozen scripts: on a clouded-out sub the
    brightest peaks are noise and its HFR comes out huge, which `judge` calls cloud. angle: trail direction, deg (0
    along rows, 90 along columns), NaN with fewer than `MIN_ANGLE_STARS` stars more elongated than
    `MeasureSettings.angle_elong`. nstars: stars fitted. sky, sigma: median sky level and sky noise (same units as the image).
    xy, flux: the fitted stars' positions and aperture fluxes, which `transparency` matches between subs.
    """

    hfr: float
    n_hfr: int
    fwhm: float
    elong: float
    frac_elong: float
    angle: float
    nstars: int
    sky: float
    sigma: float
    xy: np.ndarray
    flux: np.ndarray


def read_raw_green(path, *, sat_fraction: float = SAT_FRACTION):
    """The green channel of a raw file (rawpy), in ADU above black, with the red and blue sites filled from their four
    green neighbours, and the mask of saturated pixels (any channel at or above `sat_fraction` of the range above
    black). Needs the ``raw`` extra (``pip install "rawsky[raw]"``). Only 2x2 Bayer raws (not X-Trans, mono or
    Foveon: ValueError). `SAT_FRACTION` was measured on the Panasonic G9 only: if your camera clips below rawpy's
    white level, check a clipped star's peak and set `sat_fraction` to match.

    >>> green, saturated = read_raw_green("P1066292.RW2")
    """
    try:
        import rawpy
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError('read_raw_green needs rawpy: pip install "rawsky[raw]"') from e
    from scipy import ndimage as ndi

    with rawpy.imread(str(path)) as r:
        try:
            pattern = r.raw_pattern
        except NotImplementedError:  # rawpy, for a colour layout it cannot describe
            pattern = None
        if pattern is None or np.shape(pattern) != (2, 2):
            raise ValueError(f"read_raw_green needs a 2x2 Bayer raw; {path} has colour pattern "
                             f"{None if pattern is None else np.shape(pattern)}")
        black = float(np.mean(r.black_level_per_channel))
        v = r.raw_image_visible.astype(np.float32) - black
        sat = sat_fraction * (r.white_level - black)
        # each visible pixel's colour (raw_pattern is laid out on the full sensor, margins included)
        green_sites = np.isin(r.raw_colors_visible, [k for k, c in enumerate(r.color_desc) if c == ord("G")])
    cross = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], np.float32) / 4  # the four green neighbours of a red/blue site
    filled = ndi.convolve(np.where(green_sites, v, 0), cross, mode="mirror")  # at the border, greens across it
    return np.where(green_sites, v, filled), v >= sat


def _fit_star(stamp, half):
    """2D Gaussian plus a constant on one cutout: amplitude, offset x, y, sigma x, y, theta; None if it fails.

    astropy's `Gaussian2D.evaluate` with scipy's least squares called directly: on 118 subs of M33 (about 1000 stars
    each) astropy's TRFLSQFitter, which wraps the same solver, gave the same fits but took 1.4x as long, its model
    bookkeeping repeated on every star and every iteration.
    """
    from astropy.modeling.models import Gaussian2D
    from scipy.optimize import least_squares

    yy, xx = np.mgrid[-half:half + 1, -half:half + 1].astype(float)
    (s0, s1), d = FIT_SIGMA_RANGE_PX, FIT_SHIFT_PX
    p0 = [stamp[half, half], 0, 0, FIT_SIGMA0_PX, FIT_SIGMA0_PX, 0, 0]
    lo, hi = [0, -d, -d, s0, s0, -np.pi, -np.inf], [np.inf, d, d, s1, s1, np.pi, np.inf]
    try:
        f = least_squares(lambda p: (Gaussian2D.evaluate(xx, yy, *p[:6]) + p[6] - stamp).ravel(), p0, bounds=(lo, hi))
    except ValueError:  # pragma: no cover - a non-finite cutout
        return None
    return tuple(f.x[:6]) if f.success else None


def _hfr_of(stamp, half):
    """Half-flux radius of one star, px: photutils' curve of growth round the light's centroid, after the cutout's
    edge (its median beyond half - `HFR_RING_PX`) is taken off and negative pixels set to 0."""
    from photutils.centroids import centroid_com
    from photutils.profiles import CurveOfGrowth

    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    rr = np.hypot(yy, xx)
    inner = half - HFR_RING_PX
    c = stamp - np.median(stamp[rr > inner])
    c = np.where(rr <= inner, np.clip(c, 0, None), 0)
    if c.sum() <= 0:
        return np.nan
    cg = CurveOfGrowth(c, centroid_com(c), np.arange(HFR_START_PX, inner, HFR_STEP_PX))
    cg.normalize()
    return float(cg.calc_radius_at_ee(0.5))


def measure(image, *, saturated=None, dark=None, exclude=None, settings: MeasureSettings = MeasureSettings()) -> FrameStats:
    """Star size, elongation and count of one sub, for `judge`.

    image: (H, W) one channel, linear (the green channel of a raw file, `read_raw_green`, or of a calibrated CFA FITS,
    ``rawsky.debayer.bilinear(cfa, header["BAYERPAT"])[..., 1]``).
    saturated: (H, W) bool, True where a pixel is clipped; stars touching it are left out. dark: (H, W) master dark
    of the same exposure and ISO, subtracted first (none for a calibrated frame). exclude: (H, W) bool, True where no
    star is used for HFR (a galaxy's core reads as one huge star). For a raw file the master dark is the median of
    `read_raw_green` over the dark raws (same form: black removed, red and blue sites filled).

    >>> green, saturated = read_raw_green("P1066292.RW2")
    >>> stats = measure(green, saturated=saturated, dark=master_dark)
    >>> stats.hfr, stats.nstars
    >>> cfa, hdr = siril.read_fits("pp_light_00001.fit")  # calibrated by Siril (dark, no flat), still CFA
    >>> stats = measure(debayer.bilinear(cfa, hdr["BAYERPAT"])[..., 1], saturated=cfa >= 0.95 * cfa.max())

    The last mask assumes the frame has clipped stars; on one without, it marks the brightest real stars, which HFR
    then leaves out: take the camera's clip level instead (for the G9's raw files, 3900 ADU before calibration).
    """
    from astropy.stats import mad_std
    from photutils.background import Background2D, MedianBackground
    from photutils.detection import find_peaks
    from photutils.utils.exceptions import NoDetectionsWarning
    from scipy import ndimage as ndi
    from scipy.spatial import cKDTree

    _check.plane("image", image)
    st = settings
    g = np.asarray(image, np.float32)
    if dark is not None:
        _check.one_shape(image=image, dark=dark)
        g = g - np.asarray(dark, np.float32)
    _check.one_shape(image=image, **{k: v for k, v in (("saturated", saturated), ("exclude", exclude)) if v is not None})
    sat = np.zeros(g.shape, bool) if saturated is None else np.asarray(saturated, bool)
    bg = Background2D(g, st.background_box, filter_size=st.background_filter, bkg_estimator=MedianBackground()).background
    s = g - bg
    sigma = float(mad_std(s[::SKY_SIGMA_STEP, ::SKY_SIGMA_STEP]))
    half = st.stamp_px
    # photutils 3.2 renamed border_width to border (the old name warns, and goes in 4.0); >= 2.3 is supported
    border = "border" if "border" in inspect.signature(find_peaks).parameters else "border_width"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NoDetectionsWarning)  # a frame without stars: nstars 0, not a warning
        peaks = find_peaks(ndi.gaussian_filter(s, DETECT_SMOOTH_PX), st.detect_sigma * sigma, box_size=st.peak_box,
                           **{border: half + 1})
    xs = np.asarray(peaks["x_peak"]) if peaks is not None else np.zeros(0, int)
    ys = np.asarray(peaks["y_peak"]) if peaks is not None else np.zeros(0, int)
    if len(xs) > 1:
        d, _ = cKDTree(np.c_[xs, ys]).query(np.c_[xs, ys], k=2)
        xs, ys = xs[d[:, 1] > st.isolation_px], ys[d[:, 1] > st.isolation_px]
    stars = []
    for x, y in zip(xs, ys):
        if sat[y - FIT_SAT_BOX_PX:y + FIT_SAT_BOX_PX + 1, x - FIT_SAT_BOX_PX:x + FIT_SAT_BOX_PX + 1].any():
            continue
        f = _fit_star(s[y - half:y + half + 1, x - half:x + half + 1], half)
        if f is None:
            continue
        a, dx, dy, sx, sy, th = f
        if a < st.detect_sigma * sigma or min(sx, sy) < st.min_sigma_px:  # too faint, or a hot pixel or cosmic ray
            continue
        long_axis = th if sx >= sy else th + np.pi / 2
        stars.append((x + dx, y + dy, 2 * np.sqrt(2 * np.log(2)) * np.sqrt(sx * sy), max(sx, sy) / min(sx, sy),
                      np.degrees(long_axis) % 180))
    a = np.array(stars, float).reshape(-1, 5)
    e = a[:, 3]
    trail = a[e > st.angle_elong, 4]
    angle = float(np.degrees(np.angle(np.mean(np.exp(2j * np.radians(trail))))) / 2 % 180) if len(trail) >= MIN_ANGLE_STARS else np.nan

    hfrs = _hfrs(g, sat, exclude, st)
    if len(a) < FEW_STARS * st.hfr_stars:  # shown once per calling line by default
        warnings.warn("fewer stars fitted than twice MeasureSettings.hfr_stars: HFR may take in peaks that are not "
                      "stars (expected on a clouded-out sub, which judge calls cloud; on a crop or a short sub, lower "
                      "hfr_stars; a heuristic: on a crowded field few stars are isolated enough to fit, and the "
                      "warning can be ignored)", UserWarning, stacklevel=2)
    flux = transparency.star_flux(g, a[:, :2], sat=None, mask_zeros=False) if len(a) else np.zeros(0)
    return FrameStats(
        hfr=float(np.median(hfrs)) if hfrs else np.nan, n_hfr=len(hfrs),
        fwhm=float(np.median(a[:, 2])) if len(a) else np.nan, elong=float(np.median(e)) if len(a) else np.nan,
        frac_elong=float((e > st.elongated).mean()) if len(a) else np.nan, angle=angle, nstars=len(a),
        sky=float(np.median(bg)), sigma=sigma, xy=a[:, :2], flux=flux)


def _hfrs(g, sat, exclude, st):
    """HFRs of the brightest isolated unclipped stars, found on a difference of Gaussians (`hfr_band_px`)."""
    from scipy import ndimage as ndi

    R = st.hfr_radius
    sm = ndi.gaussian_filter(g, st.hfr_band_px[0]) - ndi.gaussian_filter(g, st.hfr_band_px[1])
    pk = sm == ndi.maximum_filter(sm, 2 * R + 1)
    edge = R + HFR_BORDER_PX
    pk[:edge] = pk[-edge:] = False
    pk[:, :edge] = pk[:, -edge:] = False
    if exclude is not None:
        pk &= ~np.asarray(exclude, bool)
    ys, xs = np.nonzero(pk)
    out = []
    for i in np.argsort(sm[ys, xs])[::-1]:
        y, x = ys[i], xs[i]
        b = st.hfr_sat_box_px
        if sat[max(y - b, 0):y + b + 1, max(x - b, 0):x + b + 1].any():  # near the edge: the box stops at it
            continue
        h = _hfr_of(g[y - R:y + R + 1, x - R:x + R + 1], R)
        if np.isfinite(h):
            out.append(h)
        if len(out) >= st.hfr_stars:
            break
    return out


def measure_transparency(reference: FrameStats, frame: FrameStats, *, match_px: float = MATCH_PX,
                         n_match: int = N_MATCH, min_stars: int = transparency.MIN_STARS) -> float:
    """The sub's star flux against the reference sub's, the same stars in both: the median flux ratio. NaN with
    fewer than `min_stars` stars matched.

    The two subs differ by a rotation and a shift (field rotation over a night, a meridian flip, dithering). Every
    rotation is tried on the brightest `n_match` stars of each, keeping the one where most star offsets agree; a
    least-squares fit to the stars that then match refines it, and each reference star matches the sub's star within
    `match_px` of where the fit puts it. No registration and no Siril: subs straight off the card can be compared at
    the field. On M31 (10 Dec 2026) two subs 40 min apart differed by 0.5 deg and (52, 40) px, which moves a star at
    the frame's edge by about 23 px: a shift alone matched nothing.

    >>> t = [measure_transparency(stats[ref], s) for s in stats]
    """
    from scipy.spatial import cKDTree

    def usable(st):
        k = np.isfinite(st.flux) & (st.flux > 0)
        return st.xy[k], st.flux[k]

    (xa, fa), (xb, fb) = usable(reference), usable(frame)
    if len(xa) < min_stars or len(xb) < min_stars:
        return np.nan
    a, b = xa[np.argsort(fa)[::-1][:n_match]], xb[np.argsort(fb)[::-1][:n_match]]
    c0 = a.mean(0)
    step = np.degrees(SCAN_PX / 2 / max(np.hypot(*(a - c0).T).max(), SCAN_PX))
    best = (0, 0.0, None)
    for ang in np.radians(np.arange(-180, 180, step)):
        r = (a - c0) @ _rotation(ang).T + c0
        keys = np.round((b[None] - r[:, None]).reshape(-1, 2) / SCAN_PX).astype(np.int64)
        cells, counts = np.unique(keys[:, 0] * 1_000_003 + keys[:, 1], return_counts=True)
        if counts.max() > best[0]:
            best = (counts.max(), ang, cells[np.argmax(counts)])
    _, ang, key = best
    shift = np.array([np.round(key / 1_000_003), key - np.round(key / 1_000_003) * 1_000_003]) * SCAN_PX
    rot, off = _rotation(ang), c0 + shift - c0 @ _rotation(ang).T
    tree = cKDTree(xb)
    for tol in (SCAN_PX, match_px):  # coarse match, fit, then the fine match
        d, j = tree.query(xa @ rot.T + off, distance_upper_bound=tol)
        hit = np.isfinite(d)
        if hit.sum() < min_stars:
            return np.nan
        rot, off = _fit_rotation(xa[hit], xb[j[hit]])
    d, j = tree.query(xa @ rot.T + off, distance_upper_bound=match_px)
    hit = np.isfinite(d)
    return float(np.median(fb[j[hit]] / fa[hit])) if hit.sum() >= min_stars else np.nan


def weigh(transparency, sigma, *, reference_sigma: float) -> np.ndarray:
    """Each sub's worth to a stack in reference-sub equivalents: (transparency x reference_sigma / sigma)^2.

    `transparency` is the sub's starlight against a reference sub's (`measure_transparency`), `sigma` its sky noise and
    `reference_sigma` the reference's (`FrameStats.sigma`, same units). Give one number each for one sub, or one per sub
    for both. A sub scaled to the reference's light has noise sigma / transparency, so its inverse variance, against the
    reference's, is the weight: half the starlight or twice the noise makes a quarter of a reference sub, and a
    clouded-out sub (transparency 0) weighs nothing.

    Measure every sub's transparency and sigma against one reference sub, the same one for every night to be compared.
    Within one stack the choice cancels (it scales every weight alike); it sets the unit, which makes nights comparable.

    Other ISO or exposure: the weight has no units, so subs of another ISO compare directly, and that ISO's read noise
    shows up through their measured sigma. A longer exposure gathers more light (flux x t, sky noise x sqrt(t)), and its
    weight grows as t, which is its real worth. Against a reference of another exposure, though, `transparency` is no
    longer the light lost to cloud (it can exceed 1), so do not pass those values to `judge`. Weighing across ISO or
    exposure is not tested on real data.

    The sum of a stack's weights is its ideal depth, the number of reference subs it is worth, for a mean of the subs
    scaled to the reference's light, weighted by these weights, without rejection: its noise would be the reference
    sub's over sqrt(sum). Measured stacks reach 0.95-1.01 of it (below). A night's share of a merge is its sum over the
    total. An equally weighted stack, or one with sigma clipping, is shallower; so is one whose noise is partly a fixed
    pattern that does not average down (`measure`'s `dark` keeps sigma to the sky's noise). Measured against the same
    reference sub, nights compare before any stacking. An unmeasured transparency or sigma (NaN) gives a NaN weight;
    `np.nansum` leaves it out. A sigma of 0 counts as unmeasured too (`measure` gives 0 when its noise estimate fails,
    on a flat or clipped frame), even with a transparency of 0, so one bad frame never stops a night. The depth then
    counts only the measured subs, silently: report how many were NaN (``np.isnan(w).sum()``). `measure_transparency`
    gives NaN when too few stars match the reference, so a night framed differently from the reference's night (another
    framing, a meridian flip) may come out mostly NaN, and its nansum of 0 then means unmeasured, not worthless. A
    negative or infinite transparency, a negative or infinite sigma, input that is not one value per sub, or a
    reference_sigma that is not one positive number raises ValueError.

    In principle it is proportional to the weight Siril's ``-weight=noise`` gives subs already scaled by
    `transparency.scales` (1 / sigma^2 of the scaled sub), the stacking path the guide recommends, as long as Siril's
    noise estimate (on calibrated, registered data) is a fixed multiple of this sigma (raw green) for every sub; not yet
    checked against a Siril stack. Use the same reference sub for both. This holds with `siril.stack_command`'s default
    additive normalisation (``-norm=add``); ``-norm=addscale`` rescales each sub by its own spread, and the noise
    weights are then no longer these. `measure_transparency` matches stars between unregistered subs from `measure`;
    `transparency.measure(...).rel` does the same on subs Siril has registered, so either can supply `transparency`.

    Assumes sky-limited faint detail, where the noise in the stack is the subs' sky noise. `measure`'s sigma is the
    noise of the whole frame after its background is removed, so a bright target's own light and structure enter it; on
    M42 and M31 it read 2-5 % below the noise of empty corners, and changed no night's share by more than 4 %. It does
    not weigh sharpness (`judge` and `layer` choose which subs go in), but seeing can lower the transparency read from a
    fixed aperture (`transparency.R_AP`, 10 px) as a blurred star spreads light past it. On three M42 night stacks,
    apertures of 10 to 30 px changed the poor-seeing night's transparency by 2 % (flat from 20 px), so its weight by
    about 4 %; the clear nights' by under 0.5 %.

    Measured outside the test suite on stacks made the way the depth assumes (each sub moved by whole pixels so its
    noise stays white, divided by its transparency, weighted by `weigh`, no rejection), with the noise that averages
    down read from the difference of two interleaved half-stacks on empty corners. M31, Ager 7 Nov 2026, 35 subs of 30 s
    under haze (transparency 0.28-1.00 against the sharpest): depth 16.8 reference subs predicted, noise 6 % above
    prediction; on all the corner noise, which also holds what is fixed on the sky (faint stars,
    gradients), these weights gave 12.0 against 5.7 for equal weights. M42, every sub of three nights' stacks against
    one 12 Dec sub (192 of 10 Dec 2026, 246 of 12 Dec, 41 of 26 Dec under a bright moon): shares 0.301, 0.685 and
    0.0139; each night's own stack had 8.5, 5.2 and 5.4 % more noise than predicted, which puts the shares at 0.289,
    0.697 and 0.0136. Most of that excess is the measurement: `read_raw_green` fills the red and blue sites from four
    green neighbours, so a sub's pixels mix two noise levels and a 3-sigma clipped std reads them 6.8 % low, while a
    stack of many subs is Gaussian again. Pure white noise through the same steps shows +5.6 % (simulated), so the
    stacks reach about 0.99 (M31), 0.95, 1.01 and 1.00 (M42) of the predicted depth. Removing 10 Dec's walking-noise
    pattern (an undithered drift) lowered its noise 2 % but not its excess.

    An earlier check against a merge of the recipes' own night stacks (unscaled subs weighted by 1 / (FWHM^2 x sigma^2),
    3-sigma clipped) read 0.30, 0.69 and 0.011 against weigh's 0.32, 0.67 and 0.014. The clear nights' gap came from
    weighing every 4th-5th sub only. On 26 Dec, the only night whose transparency varied much (0.59-0.97), those
    unscaled weights reach 0.946 of weigh's depth, so weigh predicts 0.013 for that stack; the rest was how the stacks'
    noise was read. The same three stacks give 26 Dec 0.011 by that merge's estimate and 0.017 by `measure`'s sigma,
    which on a deep stack is mostly nebula; read on the emptiest sky every sub covers, they give 0.31, 0.67 and 0.015.
    Scaling 26 Dec's stack by a fit to the
    nebula's brightness instead of its stars read its light 2.3x too bright.

    >>> t = [measure_transparency(stats[ref], s) for s in stats]
    >>> w = weigh(t, [s.sigma for s in stats], reference_sigma=stats[ref].sigma)
    >>> night = np.array(night_of_each_sub) == "26 Dec"
    >>> depth, share = np.nansum(w), np.nansum(w[night]) / np.nansum(w)
    """
    t, sigma = (np.atleast_1d(np.asarray(a, float)) for a in (transparency, sigma))
    if t.ndim > 1 or sigma.ndim > 1:
        raise ValueError(f"need one value per sub, got shapes {t.shape} and {sigma.shape}")
    _check.one_length(transparency=t, sigma=sigma)
    ref = np.asarray(reference_sigma, float)
    if ref.ndim or not (np.isfinite(ref) and ref > 0):
        raise ValueError(f"reference_sigma must be one positive noise, got {reference_sigma}")
    checks = (("transparency", t, np.isfinite(t) & (t >= 0)), ("sigma", sigma, np.isfinite(sigma) & (sigma >= 0)))
    for name, v, ok in checks:
        bad = ~np.isnan(v) & ~ok
        if bad.any():
            i = np.flatnonzero(bad)[0]
            raise ValueError(f"sub {i}: {name} {v[i]} is not allowed (NaN marks an unmeasured sub)")
    sigma = np.where(sigma == 0, np.nan, sigma)  # measure's noise estimate failed: unmeasured
    return (t * float(ref) / sigma) ** 2


def _rotation(ang):
    return np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])


def _fit_rotation(p, q):
    """Least-squares rotation and shift taking points p onto q (2D Procrustes without scale)."""
    pc, qc = p - p.mean(0), q - q.mean(0)
    rot = _rotation(np.arctan2(np.sum(pc[:, 0] * qc[:, 1] - pc[:, 1] * qc[:, 0]), np.sum(pc * qc)))
    return rot, q.mean(0) - p.mean(0) @ rot.T


def smear(fwhm, elong, hfr=None, *, baseline=None, n_best: int = 10) -> tuple[np.ndarray, float]:
    """Each sub's trail length beyond the optics' own, px, and that baseline.

    The apparent trail is sqrt(major^2 - minor^2) of the stars' median Gaussian (minor = fwhm / sqrt(elong), major =
    minor x elong); the baseline is the median trail of the `n_best` subs with the lowest HFR (sharp stars still show
    the optics' elongation), or `baseline` from another night of the same framing. The extra smear is
    sqrt(trail^2 - baseline^2), 0 below the baseline.

    >>> extra, base = smear(fwhm, elong, hfr)
    """
    fwhm, elong = (np.asarray(a, float) for a in (fwhm, elong))
    _check.one_length(fwhm=fwhm, elong=elong)
    trail = fwhm / np.sqrt(elong) * np.sqrt(np.maximum(elong ** 2 - 1, 0))
    if baseline is None:
        if hfr is None:
            raise ValueError("smear needs hfr (to find the sharpest subs) or a baseline")
        hfr = np.asarray(hfr, float)
        _check.one_length(fwhm=fwhm, hfr=hfr)
        ok = np.flatnonzero(np.isfinite(hfr) & np.isfinite(trail))  # subs measured: a NaN never sets the baseline
        baseline = float(np.median(trail[ok[np.argsort(hfr[ok], kind="stable")][:n_best]])) if len(ok) else np.nan
    return np.sqrt(np.maximum(trail ** 2 - baseline ** 2, 0)), float(baseline)


def layer(hfr, extra_smear, nstars, *, max_hfr: float, max_smear: float, min_stars: float) -> np.ndarray:
    """Which subs go into a stack with absolute cuts, True = in: HFR at most `max_hfr` px, extra smear (`smear`) at
    most `max_smear` px, more than `min_stars` stars.

    One night can feed several stacks: a sharp stack for fine detail and, for a target with faint extended light, a
    looser deep stack for its exposure. The cuts are per target and framing (HFR is not comparable between targets;
    see the module docstring). For M33 on 8 Dec 2026 the sharp layer was max_hfr 2.8, max_smear 3, min_stars 400 (69 of
    168 subs) and the deep layer max_hfr 3.4, max_smear 4, min_stars 400.

    >>> extra, _ = smear(fwhm, elong, hfr)
    >>> sharp = layer(hfr, extra, nstars, max_hfr=2.8, max_smear=3, min_stars=400)
    """
    hfr, extra_smear, nstars = (np.asarray(a, float) for a in (hfr, extra_smear, nstars))
    _check.one_length(hfr=hfr, extra_smear=extra_smear, nstars=nstars)
    return (hfr <= max_hfr) & (extra_smear <= max_smear) & (nstars > min_stars)


CSV_COLUMNS = ("file", "time", "exp", "iso", "group", "nstars", "sigma", "fwhm_all", "elong_all", "frac_elong", "angle",
               "n_hfr", "hfr", "verdict", "why")  # the sorting scripts' assess.csv, so their readers keep working
_META = ("time", "exp", "iso", "group")


def write_csv(path, files, stats, verdicts=None, *, meta=None, transparency=None) -> None:
    """Write one row per sub with the sorting scripts' columns (`CSV_COLUMNS`) and rounding, plus a `transparency`
    column when given.

    `stats` are `measure` results, `verdicts` `judge` results (blank verdict and why without them), `meta` one dict per
    sub with any of time, exp, iso and group (blank when missing; the time is written as given).

    >>> write_csv("assess.csv", names, stats, judge(...), meta=[{"exp": 30, "iso": 1600, "group": "m42"}] * len(names))
    """
    n = len(files)
    verdicts = [None] * n if verdicts is None else verdicts
    meta = [{}] * n if meta is None else meta
    extra = {} if transparency is None else {"transparency": transparency}
    _check.one_length(files=files, stats=stats, verdicts=verdicts, meta=meta, **extra)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([*CSV_COLUMNS, *extra])
        for i, (f, s, v, m) in enumerate(zip(files, stats, verdicts, meta, strict=True)):
            w.writerow([f, *(m.get(k, "") for k in _META), s.nstars, round(s.sigma, 2), round(s.fwhm, 2),
                        round(s.elong, 3), round(s.frac_elong, 3), round(s.angle, 1), s.n_hfr, round(s.hfr, 2),
                        "" if v is None else ("keep" if v.keep else "reject"), "" if v is None else v.why,
                        *(round(float(t[i]), 3) for t in extra.values())])
