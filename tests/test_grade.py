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
FEW_STARS_WARNING = "ignore:fewer stars fitted"  # the synthetic fields hold 64 stars or fewer, against hfr_stars 60
pytestmark = pytest.mark.filterwarnings(FEW_STARS_WARNING)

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


def test_a_moonlit_turbulent_night_against_a_good_one():
    """M33 on 26 Dec 2026 (bright moon, turbulent seeing) graded on its own keeps 51 of 79 subs; against 8 Dec's best
    HFR (2.13 px, its own 3.57) it keeps none, and most read defocused: HFR cannot tell seeing from focus."""
    night = [np.asarray(x) for x in arrays(groups("m33_2026-12-26.csv")["m33"])]
    good = np.asarray(next(arrays(groups("m33_2026-12-08.csv")["m33"])))
    best = float(np.median(np.sort(good)[:10]))
    assert round(best, 2) == 2.13 and round(float(np.median(np.sort(night[0])[:10])), 2) == 3.57
    assert sum(v.keep for v in grade.judge(*night, FROZEN)) == 51
    v = grade.judge(*night, FROZEN, reference_hfr=best)
    assert not any(x.keep for x in v)
    assert sum(grade.Reason.DEFOCUSED in x.reasons for x in v) == 76


def test_the_softness_cut_on_a_home_night():
    """M42 on 19 Nov 2026, 3.2 s subs: soft 1.15 keeps 75 subs and 1.30 keeps 134, their median HFR 5 % higher (the
    values the module docstring quotes)."""
    rows = groups("orion_2026-11-19.csv")["3.2s"]
    hfr, nstars, elong, frac = (np.asarray(x) for x in arrays(rows))
    kept = {}
    for soft in (1.15, 1.30):
        rules = grade.GradeRules(**{**FROZEN.__dict__, "soft": soft})
        kept[soft] = np.array([v.keep for v in grade.judge(hfr, nstars, elong, frac, rules)])
    assert (kept[1.15].sum(), kept[1.30].sum()) == (75, 134)
    assert np.median(hfr[kept[1.30]]) / np.median(hfr[kept[1.15]]) == pytest.approx(1.05, abs=0.005)


def test_a_sub_without_hfr_is_cloud():
    """A sub where no star could be measured (HFR NaN) is rejected as cloud, not kept."""
    hfr, nstars, elong, frac = frames()
    hfr[5] = np.nan
    v = grade.judge(hfr, nstars, elong, frac, FROZEN)[5]
    assert not v.keep and v.reasons == (grade.Reason.CLOUD,)


def test_a_sub_without_hfr_does_not_set_the_best():
    """In a group of n_best subs or fewer, a NaN HFR is not taken for the best: the others are judged as usual."""
    hfr, nstars, elong, frac = frames(n=10)
    hfr[3] = np.nan
    v = grade.judge(hfr, nstars, elong, frac, FROZEN)
    assert not v[3].keep and v[3].reasons == (grade.Reason.CLOUD,)
    assert all(x.keep for i, x in enumerate(v) if i != 3)
    assert all(x.reasons == (grade.Reason.CLOUD,) for x in grade.judge(np.full(4, np.nan), *(a[:4] for a in (nstars, elong, frac)), FROZEN))


def test_a_sub_without_elongation_does_not_set_the_trailing_limit():
    """A sharp sub whose stars could not be fitted (elongation NaN) is left out of the sharpest subs' baseline: the
    others' elongation of 1.35 stays within it, rather than the limit falling back to the absolute 1.3."""
    hfr, nstars, _, _ = frames()
    elong, frac = np.full(40, 1.35), np.full(40, 0.6)
    assert all(v.keep for v in grade.judge(hfr, nstars, elong, frac, FROZEN))
    i = int(np.argmin(hfr))
    elong[i] = frac[i] = np.nan
    v = grade.judge(hfr, nstars, elong, frac, FROZEN)
    assert all(x.keep for j, x in enumerate(v) if j != i)


def test_smear_baseline_skips_unmeasured_subs():
    fwhm, elong, hfr = np.full(12, 4.0), np.full(12, 1.2), np.linspace(2, 3, 12)
    fwhm[0] = np.nan  # the sharpest sub, not measured
    extra, base = grade.smear(fwhm, elong, hfr)
    assert np.isfinite(base) and extra[1:] == pytest.approx(0)


@pytest.mark.parametrize("kw", [{"n_best": 0}, {"n_clear": 0}, {"soft": 2.0}, {"cloud_stars": 0.9},
                                {"thin_stars_defocused": 0.9},
                                {"cloud_transparency": 0.9, "thin_transparency": 0.5}])
def test_grade_rules_are_validated(kw):
    with pytest.raises(ValueError):
        grade.GradeRules(**{**FROZEN.__dict__, **kw})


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


# --- measure, read_raw_green, measure_transparency ----------------------------------------------------------------

def star_field(sx=1.5, sy=1.5, theta=0.0, amp=2000.0, n=8, size=600, seed=2, noise=3.0):
    """Sky 100 with noise `noise` (3), an n x n grid of 2D Gaussian stars 60 px apart (isolated, clear of the edges)."""
    rng = np.random.default_rng(seed)
    img = 100 + noise * rng.standard_normal((size, size))
    yy, xx = np.mgrid[:size, :size]
    xy = []
    for gy in range(n):
        for gx in range(n):
            x0, y0 = 90 + 60 * gx + rng.uniform(-0.5, 0.5), 90 + 60 * gy + rng.uniform(-0.5, 0.5)
            c, s = np.cos(theta), np.sin(theta)
            u, w = (xx - x0) * c + (yy - y0) * s, -(xx - x0) * s + (yy - y0) * c
            box = (np.abs(xx - x0) < 15) & (np.abs(yy - y0) < 15)
            img[box] += amp * np.exp(-0.5 * (u[box] ** 2 / sx ** 2 + w[box] ** 2 / sy ** 2))
            xy.append((x0, y0))
    return img.astype(np.float32), np.array(xy)


@pytest.mark.slow
def test_measure_round_stars():
    img, xy = star_field()
    st = grade.measure(img)
    assert st.nstars == len(xy)
    # a Gaussian's half-flux radius is 1.177 sigma; sampled on pixels, with the noise clipped at 0 in the cutout, it
    # measures about 8 % more
    assert st.hfr / (1.5 * np.sqrt(2 * np.log(2))) == pytest.approx(1.08, abs=0.02)
    assert grade.measure(star_field(sx=3.0, sy=3.0)[0]).hfr / st.hfr == pytest.approx(2, rel=0.1)  # scales with size
    assert st.fwhm == pytest.approx(1.5 * 2 * np.sqrt(2 * np.log(2)), rel=0.05)
    assert st.elong < 1.1 and st.frac_elong == 0 and np.isnan(st.angle)  # too few elongated stars for an angle
    assert st.sky == pytest.approx(100, abs=1) and st.sigma == pytest.approx(3, rel=0.1)
    assert np.all(np.isfinite(st.flux)) and len(st.flux) == st.nstars


@pytest.mark.slow
def test_measure_trailed_stars():
    img, _ = star_field(sx=2.5, sy=1.5, theta=np.radians(30))
    st = grade.measure(img)
    assert st.elong == pytest.approx(2.5 / 1.5, rel=0.05) and st.frac_elong > 0.95
    assert st.angle == pytest.approx(30, abs=2)


@pytest.mark.slow
def test_measure_leaves_out_saturated_and_excluded_stars():
    img, xy = star_field()
    sat = np.zeros(img.shape, bool)
    sat[int(xy[-1, 1]), int(xy[-1, 0])] = True  # the last star, in the bottom row
    exclude = np.zeros(img.shape, bool)
    exclude[:300] = True  # top half: no HFR stars there
    st = grade.measure(img, saturated=sat, exclude=exclude)
    assert st.nstars == len(xy) - 1
    assert st.n_hfr == 31  # the 32 stars of the 4 rows below row 300, less the saturated one


@pytest.mark.slow
def test_measure_leaves_out_hot_pixels_and_saturated_hfr_stars():
    img, xy = star_field()
    img[45, 45] += 3000  # a hot pixel, isolated: fits narrower than min_sigma_px
    sat = np.zeros(img.shape, bool)
    x, y = np.round(xy[-1]).astype(int)
    sat[y + 10, x + 10] = True  # inside the HFR cutout's saturation check, outside the fit's
    many = grade.MeasureSettings(hfr_stars=1000)  # every candidate counts, noise peaks too
    st = grade.measure(img, saturated=sat, settings=many)
    assert st.nstars == len(xy) and st.n_hfr == 64  # the 64 stars and the hot pixel are HFR candidates, less the clipped star


def test_measure_when_fits_and_hfr_fail(monkeypatch):
    img, _ = star_field()
    assert np.isnan(grade._hfr_of(-np.ones((61, 61)), 30))  # nothing above the edge: no radius
    monkeypatch.setattr(grade, "_fit_star", lambda stamp, half: None)
    monkeypatch.setattr(grade, "_hfr_of", lambda stamp, half: np.nan)
    st = grade.measure(img)
    assert st.nstars == 0 and st.n_hfr == 0 and np.isnan(st.hfr)


@pytest.mark.slow
def test_measure_subtracts_the_dark():
    img, xy = star_field()
    dark = np.zeros(img.shape, np.float32)
    dark[::7, ::5] = 5000  # hot pixels the dark removes
    assert grade.measure(img + dark, dark=dark).nstars == len(xy)
    with pytest.raises(ValueError):
        grade.measure(img, dark=dark[:-1])


@pytest.mark.slow
@pytest.mark.filterwarnings("error:fewer stars fitted")
def test_measure_warns_when_hfr_stars_is_too_many_for_the_field():
    """64 stars against the default hfr_stars of 60: the median would take in peaks that are not stars."""
    img, _ = star_field()
    with pytest.warns(UserWarning, match="fewer stars fitted than twice"):
        grade.measure(img)
    grade.measure(img, settings=grade.MeasureSettings(hfr_stars=20))  # at most half the stars: no warning


@pytest.mark.parametrize("kw", [{"stamp_px": 2}, {"hfr_radius": 6}, {"hfr_stars": 0}])
def test_measure_settings_are_validated(kw):
    with pytest.raises(ValueError, match="hfr_radius"):
        grade.MeasureSettings(**kw)


def test_a_clipped_star_near_the_edge_is_left_out_of_hfr():
    """With hfr_radius 8 a star may peak 14 px from the edge, inside the 15 px clipped-pixel box: the box stops at the
    edge (a slice from -1 would be empty and let the clipped star through), so the star is left out of HFR."""
    rng = np.random.default_rng(0)
    img = (100 + 3 * rng.standard_normal((200, 200))).astype(np.float32)
    yy, xx = np.mgrid[:200, :200]
    img += 2000 * np.exp(-((xx - 100) ** 2 + (yy - 14) ** 2) / (2 * 1.5**2))
    sat = np.zeros(img.shape, bool)
    sat[14, 100] = True
    one = grade.MeasureSettings(hfr_radius=8, hfr_stars=1)
    star = grade.measure(img, settings=one).hfr
    assert star == pytest.approx(1.5 * np.sqrt(2 * np.log(2)), rel=0.15)  # a Gaussian's HFR: sigma sqrt(2 ln 2)
    assert abs(grade.measure(img, saturated=sat, settings=one).hfr - star) > 0.3  # the next peak is noise, not it


@pytest.mark.parametrize("name", ["saturated", "exclude"])
def test_measure_refuses_masks_of_another_shape(name):
    img, _ = star_field(n=1, size=200)
    with pytest.raises(ValueError, match=name):
        grade.measure(img, **{name: np.zeros((200, 199), bool)})


def test_hfr_band_and_clipped_box_are_settings():
    """A clipped-pixel box too small to reach the clipped pixel keeps the star in HFR; the default box leaves it out."""
    img, xy = star_field(n=1, size=200)
    sat = np.zeros(img.shape, bool)
    x, y = np.rint(xy[0]).astype(int)
    sat[y, x + 10] = True  # 10 px from the star: inside the default 15 px box
    one = grade.MeasureSettings(hfr_stars=1)
    small_box = grade.MeasureSettings(hfr_stars=1, hfr_sat_box_px=5)
    assert grade.measure(img, saturated=sat, settings=small_box).hfr == pytest.approx(1.91, abs=0.01)  # the star
    assert grade.measure(img, saturated=sat, settings=one).hfr > 10  # the star left out: a noise peak instead
    yy, xx = np.mgrid[:200, :200]
    img = img + 300 * np.exp(-0.5 * ((xx - 150) ** 2 + (yy - 150) ** 2) / 6.0 ** 2)  # a faint nebula knot, sigma 6
    assert grade.measure(img, settings=one).hfr == pytest.approx(1.91, abs=0.01)  # the default band picks the star
    wide = grade.MeasureSettings(hfr_stars=1, hfr_band_px=(6.0, 30.0))
    assert grade.measure(img, settings=wide).hfr == pytest.approx(7.14, abs=0.05)  # a wider band picks the knot


@pytest.mark.slow
def test_hfr_reads_larger_on_fainter_stars_and_a_noisier_sky():
    """The curve of growth sums the sky's noise above zero with the star's light: the same stars read larger."""
    twenty = grade.MeasureSettings(hfr_stars=20)
    hfr = [grade.measure(star_field(**kw)[0], settings=twenty).hfr for kw in ({}, {"amp": 500.0}, {"noise": 10.0})]
    assert hfr == pytest.approx([1.91, 2.28, 2.19], abs=0.02)  # true HFR 1.77 px


def test_measure_empty_frame():
    st = grade.measure(np.full((300, 300), 100, np.float32) + np.random.default_rng(0).normal(0, 3, (300, 300)))
    assert st.nstars == 0 and np.isnan(st.elong) and np.isnan(st.angle)
    assert st.hfr > 5  # no stars: the brightest peaks are noise, a huge HFR, which judge calls cloud


def stats(xy, flux):
    return grade.FrameStats(hfr=2.0, n_hfr=60, fwhm=4.0, elong=1.1, frac_elong=0.0, angle=np.nan, nstars=len(xy),
                            sky=100.0, sigma=3.0, xy=np.asarray(xy, float), flux=np.asarray(flux, float))


def test_transparency_matches_shifted_stars():
    rng = np.random.default_rng(3)
    xy = rng.uniform(0, 5000, (300, 2))
    flux = rng.uniform(1e3, 1e5, 300)
    ref = stats(xy, flux)
    keep = rng.random(300) > 0.2  # some stars lost in the other sub, some new ones
    xy2 = np.vstack([xy[keep] + (137.4, -61.2) + rng.normal(0, 0.2, (keep.sum(), 2)), rng.uniform(0, 5000, (40, 2))])
    flux2 = np.r_[0.8 * flux[keep], rng.uniform(1e3, 1e5, 40)]
    assert grade.measure_transparency(ref, stats(xy2, flux2)) == pytest.approx(0.8)


@pytest.mark.parametrize("degrees", [0.5, -3.0, 180.0])  # field rotation over a night; a meridian flip
def test_transparency_matches_rotated_stars(degrees):
    """M31, 10 Dec 2026: 40 min apart, two subs differed by 0.5 deg and (52, 40) px, which moves a star at the frame's
    edge by about 23 px: a shift alone matched nothing."""
    rng = np.random.default_rng(5)
    xy = rng.uniform(0, (5200, 3900), (300, 2))
    flux = rng.uniform(1e3, 1e5, 300)
    a = np.radians(degrees)
    rot = (xy - (1000, 3000)) @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) + (1052, 3040)
    rot += rng.normal(0, 0.2, rot.shape)
    assert grade.measure_transparency(stats(xy, flux), stats(rot, 0.7 * flux)) == pytest.approx(0.7)


def test_transparency_skips_unmeasured_fluxes():
    rng = np.random.default_rng(6)
    xy = rng.uniform(0, 5000, (300, 2))
    flux = rng.uniform(1e3, 1e5, 300)
    junk = rng.uniform(0, 5000, (60, 2))  # detections with no flux (clipped, at the edge): NaN must not sort as brightest
    frame = stats(np.vstack([xy + (3.3, -8.1), junk]), np.r_[0.9 * flux, np.full(60, np.nan)])
    assert grade.measure_transparency(stats(xy, flux), frame) == pytest.approx(0.9)


def test_transparency_needs_enough_matched_stars():
    rng = np.random.default_rng(4)
    xy = rng.uniform(0, 5000, (300, 2))
    ref = stats(xy, np.ones(300))
    assert np.isnan(grade.measure_transparency(ref, stats(rng.uniform(0, 5000, (300, 2)), np.ones(300))))  # other field
    assert np.isnan(grade.measure_transparency(ref, stats(xy[:10], np.ones(10))))


class FakeRaw:
    """What read_raw_green reads from rawpy: an RGBG pattern, black 100, white 4095."""

    def __init__(self, raw):
        self.raw_image_visible = raw
        self.black_level_per_channel = [100, 100, 100, 100]
        self.white_level = 4095
        self.raw_pattern = np.array([[0, 1], [3, 2]])
        self.color_desc = b"RGBG"
        self.raw_colors_visible = np.tile(np.array([[0, 1], [3, 2]]), (raw.shape[0] // 2, raw.shape[1] // 2))

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.mark.parametrize("pattern", [None, np.zeros((6, 6), int)])
def test_read_raw_green_refuses_other_than_bayer(monkeypatch, pattern):
    pytest.importorskip("scipy")
    import sys
    import types

    raw = FakeRaw(np.zeros((12, 12), np.uint16))
    raw.raw_pattern = pattern  # mono or Foveon (None), X-Trans (6 x 6)
    monkeypatch.setitem(sys.modules, "rawpy", types.SimpleNamespace(imread=lambda p: raw))
    with pytest.raises(ValueError, match="2x2 Bayer"):
        grade.read_raw_green("x.RAF")


def test_judge_an_empty_group():
    assert grade.judge([], [], [], [], FROZEN) == []


@pytest.mark.slow
def test_measure_feeds_measure_transparency():
    """The documented chain: measure two subs, then the second's transparency against the first."""
    a = grade.measure(star_field()[0])
    b = grade.measure(np.roll(star_field(amp=1600.0)[0], (7, -11), axis=(0, 1)))
    assert grade.measure_transparency(a, b) == pytest.approx(0.8, abs=0.005)


def test_read_raw_green(monkeypatch, tmp_path):
    import sys
    import types

    raw = np.full((6, 6), 600, np.uint16)
    raw[0::2, 0::2] = 100  # red sites: black, so their filled value must come from the green neighbours
    raw[2, 3] = 4095  # a clipped green pixel
    monkeypatch.setitem(sys.modules, "rawpy", types.SimpleNamespace(imread=lambda p: FakeRaw(raw)))
    green, sat = grade.read_raw_green(tmp_path / "x.RW2")
    assert green[2, 2] == pytest.approx((500 + 500 + 500 + 3995) / 4)  # red site: mean of its four greens
    assert green[1, 1] == pytest.approx(500)  # blue site (pattern index 2 at [1, 1]) filled from greens alike
    assert green[0, 1] == 500 and sat[2, 3] and sat.sum() == 1


def test_read_raw_green_takes_the_colours_of_the_visible_area(monkeypatch, tmp_path):
    """raw_pattern is laid out on the full sensor; with an odd margin the visible area starts one site over, so the
    green sites come from raw_colors_visible, not from raw_pattern tiled over the visible image."""
    import sys
    import types

    raw = np.full((6, 6), 100, np.uint16)
    fake = FakeRaw(raw)
    fake.raw_colors_visible = np.roll(fake.raw_colors_visible, 1, axis=1)  # one-column margin: G R / B G
    raw[fake.raw_colors_visible % 2 == 1] = 600  # the greens (indices 1 and 3) at 500 above black
    monkeypatch.setitem(sys.modules, "rawpy", types.SimpleNamespace(imread=lambda p: fake))
    green, _ = grade.read_raw_green(tmp_path / "x.RW2")
    assert green == pytest.approx(np.full((6, 6), 500.0))  # every site green or filled from its greens


def test_read_raw_green_refuses_an_unknown_pattern(monkeypatch, tmp_path):
    import sys
    import types

    class Odd(FakeRaw):
        @property
        def raw_pattern(self):
            raise NotImplementedError  # what rawpy raises for a pattern it cannot describe

        @raw_pattern.setter
        def raw_pattern(self, v):
            pass

    monkeypatch.setitem(sys.modules, "rawpy", types.SimpleNamespace(imread=lambda p: Odd(np.zeros((6, 6), np.uint16))))
    with pytest.raises(ValueError, match="2x2 Bayer"):
        grade.read_raw_green(tmp_path / "x.RW2")


def test_layer_rebuilds_the_m33_sharp_layer():
    rows = groups("m33_2026-12-08.csv")["m33"]
    hfr, nstars, elong, _ = arrays(rows)
    fwhm = np.array([float(r["fwhm_all"]) for r in rows])
    extra, base = grade.smear(fwhm, elong, hfr)
    assert base == pytest.approx(1.83, abs=0.005)  # the baseline the layer files record
    want = [int(x) for x in (DATA / "m33_2026-12-08_sharp.txt").read_text().split("\n")[1:] if x]
    assert np.flatnonzero(grade.layer(hfr, extra, nstars, max_hfr=2.8, max_smear=3, min_stars=400)).tolist() == want


def test_smear_with_another_nights_baseline():
    extra, base = grade.smear([4.0, 4.0], [1.0, 1.5], baseline=1.0)
    trail = 4.0 / np.sqrt(1.5) * np.sqrt(1.5 ** 2 - 1)
    assert base == 1.0 and extra[0] == 0 and extra[1] == pytest.approx(np.sqrt(trail ** 2 - 1))
    with pytest.raises(ValueError, match="baseline"):
        grade.smear([4.0], [1.2])


def test_write_csv_has_the_sorting_scripts_columns(tmp_path):
    st = [stats(np.zeros((2, 2)), np.ones(2)), stats(np.zeros((3, 2)), np.ones(3))]
    v = [grade.Verdict(True, ()), grade.Verdict(False, (grade.Reason.SOFT, grade.Reason.TRAILED))]
    meta = [{"time": "2026:12:08 19:15:01", "exp": 30, "iso": 1600, "group": "m33"}, {"group": "m33"}]
    p = tmp_path / "assess.csv"
    grade.write_csv(p, ["a.RW2", "b.RW2"], st, v, meta=meta, transparency=[1.0, 0.8123])
    with open(p, newline="") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == [*grade.CSV_COLUMNS, "transparency"]
    assert rows[0]["file"] == "a.RW2" and rows[0]["time"] == "2026:12:08 19:15:01" and rows[0]["verdict"] == "keep"
    assert rows[1]["exp"] == "" and rows[1]["verdict"] == "reject" and rows[1]["why"] == "soft+trailed"
    assert rows[1]["nstars"] == "3" and rows[1]["hfr"] == "2.0" and rows[1]["elong_all"] == "1.1"
    assert rows[1]["transparency"] == "0.812"


def test_write_csv_without_verdicts(tmp_path):
    p = tmp_path / "stats.csv"
    grade.write_csv(p, ["a.RW2"], [stats(np.zeros((2, 2)), np.ones(2))])
    with open(p, newline="") as f:
        row = next(csv.DictReader(f))
    assert row["verdict"] == "" and row["why"] == "" and "transparency" not in row
    with pytest.raises(ValueError):
        grade.write_csv(p, ["a.RW2", "b.RW2"], [stats(np.zeros((2, 2)), np.ones(2))])


@pytest.mark.parametrize("name", ["border", "border_width"])
def test_measure_passes_the_border_under_either_photutils_name(monkeypatch, name):
    """photutils 3.2 renamed find_peaks' border_width to border (the old name warns, and goes in 4.0); >= 2.3 is
    supported, so measure passes whichever name the installed photutils takes: stamp_px + 1 (8 + 1)."""
    pytest.importorskip("photutils")
    import photutils.detection as det

    got = {}

    def new(data, threshold, box_size=3, border=None):
        got["border"] = border

    def old(data, threshold, box_size=3, border_width=None):
        got["border_width"] = border_width

    monkeypatch.setattr(det, "find_peaks", new if name == "border" else old)
    grade.measure(star_field()[0])  # no peaks from the fake: a frame without stars, no warning
    assert got == {name: 9}


# --- weigh ------------------------------------------------------------------------------------------------------------


def test_weigh_in_reference_sub_equivalents():
    """Half the starlight is a quarter of the weight; twice the sky noise is a quarter too."""
    w = grade.weigh([1.0, 0.5, 1.0, 0.5], [2.0, 2.0, 4.0, 1.0], reference_sigma=2.0)
    np.testing.assert_allclose(w, [1.0, 0.25, 0.25, 1.0])


def test_weigh_is_the_same_in_any_units():
    """The weight has no units: rescaling both noises (another unit, or a gain) leaves it alone."""
    np.testing.assert_allclose(grade.weigh([0.8], [3.0], reference_sigma=1.5), [0.16])
    np.testing.assert_allclose(grade.weigh([0.8], [6.0], reference_sigma=3.0), [0.16])


def test_weigh_leaves_an_unmeasured_sub_unknown():
    w = grade.weigh([1.0, np.nan], [2.0, 2.0], reference_sigma=2.0)
    assert w[0] == 1.0 and np.isnan(w[1])


def test_weighted_mean_reaches_the_predicted_noise():
    """The weights are inverse variances: a mean of subs scaled to the reference's light, weighted by them, has the
    reference sub's noise over sqrt(sum of weights)."""
    rng = np.random.default_rng(3)
    t, sigma = np.array([1.0, 0.5, 0.8]), np.array([1.0, 1.0, 2.0])
    w = grade.weigh(t, sigma, reference_sigma=1.0)
    subs = 100.0 * t[:, None] + sigma[:, None] * rng.standard_normal((3, 400_000))
    mean = np.sum(w[:, None] * subs / t[:, None], 0) / w.sum()
    assert w.sum() == pytest.approx(1.41)
    assert mean.std() == pytest.approx(1 / np.sqrt(1.41), rel=0.01)


@pytest.mark.parametrize("ref", [0.0, -1.0, np.nan, np.inf])
def test_weigh_needs_a_reference_noise(ref):
    with pytest.raises(ValueError, match="reference_sigma"):
        grade.weigh([1.0], [1.0], reference_sigma=ref)


def test_weigh_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="transparency, sigma"):
        grade.weigh([1.0, 1.0], [1.0], reference_sigma=1.0)


@pytest.mark.parametrize("sigma", [-2.0, np.inf])
def test_weigh_needs_each_sub_noise_positive(sigma):
    """A negative sky noise would pass as positive once squared; an infinite one is no measurement."""
    with pytest.raises(ValueError, match="sigma"):
        grade.weigh([1.0, 1.0], [2.0, sigma], reference_sigma=2.0)


def test_weigh_leaves_a_sub_without_noise_unknown():
    w = grade.weigh([1.0, 1.0], [2.0, np.nan], reference_sigma=2.0)
    assert w[0] == 1.0 and np.isnan(w[1])


@pytest.mark.parametrize("t", [-0.5, np.inf])
def test_weigh_needs_each_transparency_finite_and_not_negative(t):
    """A negative transparency would pass as positive once squared; an infinite one would swamp np.nansum."""
    with pytest.raises(ValueError, match="transparency"):
        grade.weigh([1.0, t], [2.0, 2.0], reference_sigma=2.0)


def test_weigh_gives_a_clouded_out_sub_no_weight():
    np.testing.assert_array_equal(grade.weigh([0.0], [2.0], reference_sigma=2.0), [0.0])


def test_weigh_takes_one_sub_as_numbers():
    np.testing.assert_allclose(grade.weigh(0.5, 2.0, reference_sigma=2.0), [0.25])


def test_weigh_needs_one_reference_noise():
    with pytest.raises(ValueError, match="reference_sigma"):
        grade.weigh([1.0], [1.0], reference_sigma=np.array([1.0, 2.0]))


@pytest.mark.parametrize("sigma", [-2.0, np.inf])
def test_weigh_refuses_a_bad_noise_even_without_transparency(sigma):
    """A negative or infinite sigma is a caller's bug whether or not the sub's transparency was measured."""
    with pytest.raises(ValueError, match="sigma"):
        grade.weigh([1.0, np.nan], [2.0, sigma], reference_sigma=2.0)


def test_weigh_grows_with_exposure():
    """Twice the exposure: twice the starlight, sqrt(2) the sky noise, so twice the weight."""
    np.testing.assert_allclose(grade.weigh([2.0], [np.sqrt(2.0)], reference_sigma=1.0), [2.0])


def test_weigh_counts_a_zero_noise_as_unmeasured():
    """measure gives sigma 0 when its noise estimate fails (a flat or clipped frame): that sub is unknown, not an error."""
    w = grade.weigh([1.0, 0.9], [2.0, 0.0], reference_sigma=2.0)
    assert w[0] == 1.0 and np.isnan(w[1])


def test_weigh_needs_one_value_per_sub():
    with pytest.raises(ValueError, match="one value per sub"):
        grade.weigh([[1.0, 0.5]], [[2.0, 2.0]], reference_sigma=2.0)


def test_weigh_counts_a_failed_noise_as_unmeasured_even_when_clouded_out():
    w = grade.weigh([0.0], [0.0], reference_sigma=2.0)
    assert np.isnan(w[0])
