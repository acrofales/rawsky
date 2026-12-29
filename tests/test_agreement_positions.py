# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import numpy as np
import pytest

from rawsky import agreement
from rawsky.agreement import AgreementSettings, PositionSettings

SHAPE = (768, 768)
DISK = 50.0
"""Disk brightness in noise sigmas; the left third of the field is empty sky, where the sky is measured."""
KNOT_PEAK, KNOT_SIGMA, RADIUS = 10.0, 3.0, 6.0
"""Knots add up to 20 % of the disk, as M33's bright H II regions do in broadband (2-6 %) and more."""


def _colour(t=0.0, e=0.0):
    """RGB weights with mean 1 and colour indices t = ln(B/R), e = 2 ln G - ln(RB)."""
    c = np.array([np.exp(-t / 2 - e / 6), np.exp(e / 3), np.exp(t / 2 - e / 6)])
    return c / c.mean()


def _positions(n):
    """Up to 150 grid positions 48 px apart, all on the disk."""
    yy, xx = np.mgrid[40:728:48, 300:740:48]
    return xx.ravel()[:n].astype(float), yy.ravel()[:n].astype(float)


STAR_PEAK, STAR_SIGMA, STAR_MASK = 40.0, 4.0, 8.0
"""Green stars, masked out to where their halo has faded to ~10 % of the disk (M33: StarNet stars grown 7 px)."""
CUT_SIGMA = 6.0
"""Knots and stars are drawn out to this many sigma (exp(-18): 1.5e-8 of the peak, far under the noise), not over the
whole frame, which was most of these tests' time."""


def _gauss(xi, yi, sigma, shape):
    """Unit Gaussian at (xi, yi) inside a box of +-CUT_SIGMA sigma: the box's slices, and its values."""
    r = int(np.ceil(CUT_SIGMA * sigma))
    y0, x0 = (min(max(int(c) - r, 0), n) for c, n in ((yi, shape[0]), (xi, shape[1])))
    y1, x1 = (max(min(int(c) + r + 2, n), lo) for c, n, lo in ((yi, shape[0], y0), (xi, shape[1], x0)))  # empty off frame
    yy, xx = np.mgrid[y0:y1, x0:x1]
    d2 = (xx - xi) ** 2 + (yy - yi) ** 2
    return (slice(y0, y1), slice(x0, x1)), d2, np.exp(-d2 / (2 * sigma**2))


def _field(x=(), y=(), knot_e=(), seed=0, sky=(0.0, 0.0, 0.0), stars=0, peak=KNOT_PEAK, disk_from=1 / 3):
    """Two independent noisy stacks: grey disk from `disk_from` of the width on (empty sky left of it), Gaussian knots
    at (x, y) with colour e = `knot_e` and height `peak` (one value or one each), `stars` green stars whose halos
    reach beyond their mask. Returns a, b, mask."""
    rng = np.random.default_rng(seed)
    h, w = SHAPE
    clean = np.zeros((h, w, 3))
    clean[:, int(w * disk_from):] = DISK
    for xi, yi, ei, pk in zip(x, y, knot_e, np.broadcast_to(peak, np.shape(knot_e))):
        box, _, g = _gauss(xi, yi, KNOT_SIGMA, SHAPE)
        clean[box] += pk * g[..., None] * _colour(e=ei)
    mask = np.ones(SHAPE, bool)
    for _ in range(stars):
        sx, sy = rng.uniform(w // 3 + 20, w - 20), rng.uniform(20, h - 20)
        box, d2, g = _gauss(sx, sy, STAR_SIGMA, SHAPE)
        clean[box] += STAR_PEAK * g[..., None] * _colour(e=1.0)
        mask[box] &= d2 > STAR_MASK**2
    clean += np.asarray(sky)
    a = clean + rng.normal(0, 1, clean.shape)
    b = clean + rng.normal(0, 1, clean.shape)
    return a.astype(np.float32), b.astype(np.float32), mask


def _within(value, sigma, n=3.0):
    return np.all(np.abs(value) <= n * sigma)


def test_pink_knots_are_pinker_than_their_surroundings_in_both_stacks():
    x, y = _positions(60)
    a, b, mask = _field(x, y, knot_e=np.full(60, -1.0))
    p = agreement.at_positions(a, b, x, y, RADIUS, mask)
    assert p.n == 60
    e, se = p.excess[:, 1], p.sigma[:, 1]
    assert np.all(e < -3 * se)  # pink in both stacks
    assert _within(p.excess[:, 0], p.sigma[:, 0])  # no warm-blue was put in
    assert np.all(p.contrast > 0.02)
    assert p.sigma.dtype == p.excess.dtype == np.float64


def test_knots_as_faint_as_m33s_are_found():
    """M33's bright H II regions stand 2-6 % above the disk in broadband: knots that faint are still found."""
    x, y = _positions(150)
    a, b, mask = _field(x, y, knot_e=np.full(150, -1.0), peak=3.0)
    p = agreement.at_positions(a, b, x, y, RADIUS, mask)
    assert np.all((p.contrast > 0.01) & (p.contrast < 0.06))
    assert np.all(p.excess[:, 1] < -3 * p.sigma[:, 1])


def _grid(step, x0=300, x1=700, y0=40, y1=440):
    yy, xx = np.mgrid[y0:y1:step, x0:x1:step]
    return xx.ravel().astype(float), yy.ravel().astype(float)


def _crowd_and_isolated(step):
    """A grid of knots `step` px apart in the upper disk, and isolated knots (60 px clear of it) below."""
    x, y = _grid(step, y1=300)
    xs, ys = _positions(150)
    far = np.hypot(xs[:, None] - x, ys[:, None] - y).min(1) > 60
    return np.r_[x, xs[far]], np.r_[y, ys[far]], len(x)


@pytest.mark.slow
def test_crowded_catalogues_keep_the_null_clean():
    """Beside a crowded grid of pink knots, null positions are still found on the free disk and read near zero."""
    x, y, _ = _crowd_and_isolated(20)
    a, b, mask = _field(x, y, knot_e=np.full(len(x), -1.0))
    p = agreement.at_positions(a, b, x, y, RADIUS, mask)
    assert p.n_null >= agreement.MIN_REGIONS
    assert _within(p.null_excess, p.null_sigma)


@pytest.mark.slow
def test_a_fully_crowded_catalogue_gives_no_null_rather_than_a_false_one():
    """Every free position's ring would hold catalogued knots: no clean null exists, so none is reported. (Without
    the clear-ring rule, null rings over the pink knots report a null well off zero.)"""
    x, y = _grid(20)
    a, b, mask = _field(x, y, knot_e=np.full(len(x), -1.0))
    p = agreement.at_positions(a, b, x, y, RADIUS, mask)
    assert p.crowded[p.used].all()
    assert p.n_null < agreement.MIN_REGIONS and np.isnan(p.null_excess).all()


@pytest.mark.slow
def test_crowded_regions_are_flagged():
    """A region with a catalogued neighbour reaching into its ring is measured against other features, not against
    the disk: it is flagged, and its neighbours' apertures are left out of its ring."""
    x, y, n_dense = _crowd_and_isolated(16)
    a, b, mask = _field(x, y, knot_e=np.full(len(x), -1.0))
    p = agreement.at_positions(a, b, x, y, RADIUS, mask)
    dense = np.arange(len(x)) < n_dense
    assert p.crowded.shape == (len(x),)
    assert p.crowded[dense & p.used].mean() > 0.9 and not p.crowded[~dense].any()
    e = p.region_excess[:, 1]
    d = dense[p.used]
    ratio = np.nanmedian(e[:, d], 1) / np.nanmedian(e[:, ~d], 1)
    assert np.all(ratio > 0.86)  # 0.9 with neighbours' apertures out of the rings, 0.8 with them in


@pytest.mark.slow
def test_regions_whose_rings_are_mostly_neighbours_are_left_out():
    """On a 14 px grid neighbours' apertures cover over half of every ring: what is left is too little surroundings
    to measure against, so those regions are left out (`max_masked` counts neighbours' apertures too)."""
    x, y, n_dense = _crowd_and_isolated(14)
    a, b, mask = _field(x, y, knot_e=np.full(len(x), -1.0))
    p = agreement.at_positions(a, b, x, y, RADIUS, mask)
    inner = np.zeros(len(x), bool)
    gx, gy = x[:n_dense], y[:n_dense]
    inner[:n_dense] = (gx > gx.min()) & (gx < gx.max()) & (gy > gy.min()) & (gy < gy.max())
    assert not p.used[inner].any() and p.used[n_dense:].all()


def test_regions_whose_position_is_not_finite_are_left_out():
    x, y = _positions(40)
    x, y = np.r_[x, np.nan, 500.0], np.r_[y, 100.0, np.inf]
    a, b, mask = _field()
    p = agreement.at_positions(a, b, x, y, RADIUS, mask)
    assert p.used[:40].all() and not p.used[40:].any()


def test_rings_mostly_masked_leave_their_region_out():
    """A ring with most of its pixels masked measures the surroundings on a sliver: the region is left out, as an
    aperture over `max_masked` is."""
    x, y = _positions(40)
    a, b, mask = _field(x, y, knot_e=np.full(40, -1.0))
    yy, xx = np.mgrid[:SHAPE[0], :SHAPE[1]]
    d = np.hypot(xx - x[5], yy - y[5])
    mask &= ~((d > RADIUS + 1) & (d < RADIUS + 20) & (xx < x[5] + 10))  # all but a ~60 px arc of its ring
    p = agreement.at_positions(a, b, x, y, RADIUS, mask)
    assert not p.used[5] and p.used[np.arange(40) != 5].all()


def test_a_region_nested_inside_a_larger_one_is_left_out():
    """Catalogues list small regions inside large ones: a ring lying wholly inside a neighbour's aperture has no
    surroundings to measure against, so that region is left out."""
    x, y = _positions(40)
    x, y = np.r_[x, x[0]], np.r_[y, y[0]]
    r = np.r_[np.full(40, RADIUS), 2.0]
    r[0] = 16.0  # region 0's aperture holds all of the small region's ring (5-13 px)
    a, b, mask = _field(x[:40], y[:40], knot_e=np.full(40, -1.0))
    p = agreement.at_positions(a, b, x, y, r, mask)
    assert not p.used[40] and p.used[1:40].all()
    assert not p.crowded[0]  # the small region lies inside region 0's aperture, not in its ring
    r[0] = 12.6  # now a 0.4 px sliver of the small region's ring is left: still too little
    assert not agreement.at_positions(a, b, x, y, r, mask).used[40]


def test_an_aperture_holding_no_pixel_leaves_its_region_out():
    """A radius under half a pixel, centred between pixels, holds no pixel: that region is left out, not the whole
    result made NaN."""
    x, y = _positions(40)
    x[3], y[3] = x[3] + 0.5, y[3] + 0.5
    r = np.full(40, RADIUS)
    r[3] = 0.3
    a, b, mask = _field(x, y, knot_e=np.full(40, -1.0))
    p = agreement.at_positions(a, b, x, y, r, mask)
    assert not p.used[3] and p.n == 39
    assert np.isfinite(p.excess).all()


@pytest.mark.slow
def test_null_rings_do_not_overlap_each_other(monkeypatch):
    """A free strip of disk 300 px long: nulls kept a full ring diameter (34 px) apart fit 9 times, too few for a
    null; nulls whose rings overlap would fit 13 times and share their rings' pixels."""
    monkeypatch.setattr(agreement, "NULL_TRIES", 500)
    x, y = _positions(60)
    a, b, _ = _field(x, y, knot_e=np.full(60, -1.0))
    yy, xx = np.mgrid[:SHAPE[0], :SHAPE[1]]
    mask = xx < SHAPE[1] // 3
    for xi, yi in zip(x, y):
        mask |= (np.abs(xx - xi) <= 18) & (np.abs(yy - yi) <= 18)
    mask |= (xx >= 360) & (xx < 660) & (yy >= 560) & (yy < 596)
    p = agreement.at_positions(a, b, x, y, RADIUS, mask)
    assert p.n == 60
    assert p.n_null < agreement.MIN_REGIONS and np.isnan(p.null_excess).all()


@pytest.mark.slow
def test_null_positions_do_not_overlap_each_other(monkeypatch):
    """Room on the free disk for only a couple of null positions: overlapping ones would count the same pixels as
    independent, so too few are found and no null is reported."""
    monkeypatch.setattr(agreement, "NULL_TRIES", 500)  # enough candidates to land in the small free patch
    x, y = _positions(60)
    a, b, _ = _field(x, y, knot_e=np.full(60, -1.0))
    yy, xx = np.mgrid[:SHAPE[0], :SHAPE[1]]
    mask = xx < SHAPE[1] // 3  # the empty sky, for the sky fit
    for xi, yi in zip(x, y):
        mask |= (np.abs(xx - xi) <= 18) & (np.abs(yy - yi) <= 18)
    mask |= (np.abs(xx - 500) <= 20) & (np.abs(yy - 600) <= 20)  # one free patch of disk
    p = agreement.at_positions(a, b, x, y, RADIUS, mask)
    assert p.n == 60
    assert p.n_null < agreement.MIN_REGIONS and np.isnan(p.null_excess).all()


def test_a_bad_radius_on_a_row_left_out_anyway_is_not_refused():
    """A catalogue row with no position is left out; its radius (often missing too, read as 0) does not matter."""
    x, y = _positions(40)
    x, y, r = np.r_[x, np.nan], np.r_[y, np.nan], np.r_[np.full(40, RADIUS), 0.0]
    a, b, mask = _field()
    p = agreement.at_positions(a, b, x, y, r, mask)
    assert p.used[:40].all() and not p.used[40]


@pytest.mark.parametrize("bad", [0.0, -2.0, np.nan, np.inf])
def test_a_radius_that_is_not_positive_and_finite_is_refused(bad):
    x, y = _positions(40)
    a, b, _ = _field()
    r = np.full(40, RADIUS)
    r[7] = bad
    with pytest.raises(ValueError, match="radius"):
        agreement.at_positions(a, b, x, y, r)


def test_too_few_null_positions_give_no_null(monkeypatch):
    """A null from a handful of positions has a meaningless error (one position: sigma 0): fewer than MIN_REGIONS
    give none, as no room at all does."""
    monkeypatch.setattr(agreement, "NULL_TRIES", 0.05)  # 3 candidates for 60 regions
    x, y = _positions(60)
    a, b, mask = _field()
    p = agreement.at_positions(a, b, x, y, RADIUS, mask)
    assert p.n_null < agreement.MIN_REGIONS
    assert np.isnan(p.null_excess).all() and np.isnan(p.null_sigma).all()


def test_saturated_areas_are_grown_before_regions_are_judged():
    """The edge of a clipped area is clipped in some subs: a clipped core just outside an aperture still leaves the
    region out (grown by saturation_grow_px), as measure grows it."""
    x, y = _positions(40)
    a, b, mask = _field(x, y, knot_e=np.full(40, -1.0))
    a[int(y[5]) - 1:int(y[5]) + 2, int(x[5]) + 10:int(x[5]) + 13] = 900.0  # 4 px outside region 5's aperture
    p = agreement.at_positions(a, b, x, y, RADIUS, mask, saturation=500.0)
    assert not p.used[5] and p.used[np.arange(40) != 5].all()
    q = agreement.at_positions(a, b, x, y, RADIUS, mask, saturation=500.0,
                               settings=PositionSettings(saturation_grow_px=0.0))
    assert q.used[5]
    mask[int(y[5]) - 1:int(y[5]) + 2, int(x[5]) + 10:int(x[5]) + 13] = False  # the core masked out, as stars are
    m = agreement.at_positions(a, b, x, y, RADIUS, mask, saturation=500.0)
    assert not m.used[5]  # still grown from: masking a clipped core does not unclip its edge


def test_the_sky_settings_reach_the_sky_fit():
    """A target filling most of the frame needs a smaller sky_quantile: given through `sky`, it is used."""
    x, y = _positions(60)
    knots = np.full(60, -1.0)
    small = PositionSettings(sky=AgreementSettings(sky_quantile=0.1))
    a, b, _ = _field(x, y, knot_e=knots, sky=(20.0, 5.0, 12.0), disk_from=0.15)
    ref = agreement.at_positions(*_field(x, y, knot_e=knots, disk_from=0.15)[:2], x, y, RADIUS, settings=small)
    fit = agreement.at_positions(a, b, x, y, RADIUS, settings=small)
    off = agreement.at_positions(a, b, x, y, RADIUS)
    tol = 0.25 * ref.sigma.max()
    assert np.allclose(fit.excess, ref.excess, atol=tol)
    assert not np.allclose(off.excess, ref.excess, atol=tol)


def test_a_subset_of_regions_can_be_correlated_without_measuring_again():
    x, y = _positions(80)
    first = np.arange(80) < 40
    e = np.where(first, np.random.default_rng(5).normal(0, 1, 80), 0.0)
    a, b, mask = _field(x, y, knot_e=e, peak=np.where(first, 10.0, 1.0))
    p = agreement.at_positions(a, b, x, y, RADIUS, mask)
    r, n = p.correlate(np.ones(p.n, bool))
    assert np.array_equal(r, p.r, equal_nan=True) and np.array_equal(n, p.n_pairs)
    bright = (p.region_contrast > 0.05).all(0)
    rb, nb = p.correlate(bright)
    assert nb[1] == bright.sum() and rb[1] > p.r[1]
    with pytest.raises(ValueError, match="select"):
        p.correlate(np.ones(p.n + 1, bool))


def test_random_positions_away_from_the_knots_read_no_excess():
    x, y = _positions(60)
    a, b, mask = _field(x, y, knot_e=np.full(60, -1.0))
    p = agreement.at_positions(a, b, x, y, RADIUS, mask)
    assert p.n_null >= 30
    assert _within(p.null_excess, p.null_sigma)


def test_a_plain_disk_reads_no_excess():
    x, y = _positions(60)
    a, b, mask = _field()
    p = agreement.at_positions(a, b, x, y, RADIUS, mask)
    assert _within(p.excess, p.sigma)


def test_star_halos_beyond_the_mask_do_not_read_as_colour():
    """Faint green halos outside the star mask fall in some apertures and rings; medians ignore a few such pixels, a
    mean aperture against a median ring read them as a green excess (M33: e +0.029 at random positions, 3 sigma)."""
    x, y = _positions(150)
    a, b, mask = _field(stars=150)
    p = agreement.at_positions(a, b, x, y, RADIUS, mask)
    assert p.n > 100
    assert _within(p.excess, p.sigma)
    assert _within(p.null_excess, p.null_sigma)


def test_knot_colour_that_repeats_correlates_between_the_stacks():
    x, y = _positions(80)
    e = np.random.default_rng(5).normal(0, 1, 80)
    a, b, mask = _field(x, y, knot_e=e)
    p = agreement.at_positions(a, b, x, y, RADIUS, mask)
    assert p.r[1] > 0.8 and p.real_share()[1] > 0.85
    assert p.region_excess.shape == (2, 2, 80)
    assert np.corrcoef(p.region_excess[0, 1], e)[0, 1] > 0.8  # each region's own colour, not just agreement
    assert p.scatter[1] == pytest.approx(1 / np.sqrt(80 - 3))


def test_knot_noise_alone_does_not_correlate():
    x, y = _positions(80)
    a, b, mask = _field(x, y, knot_e=np.zeros(80))
    p = agreement.at_positions(a, b, x, y, RADIUS, mask)
    assert abs(p.r[1]) < 3 * p.scatter[1]


@pytest.mark.slow
def test_without_room_for_random_positions_the_null_is_missing_not_zero():
    yy, xx = np.mgrid[12:768:24, 12:768:24]  # regions everywhere: no free position for the null
    a, b, _ = _field()
    p = agreement.at_positions(a, b, xx.ravel(), yy.ravel(), 10.0)
    assert p.n_null == 0 and np.isnan(p.null_excess).all() and np.isnan(p.null_sigma).all()


def test_regions_on_empty_sky_have_no_colour_to_correlate():
    yy, xx = np.mgrid[40:728:48, 40:200:48]  # all in the empty third
    a, b, _ = _field()
    p = agreement.at_positions(a, b, xx.ravel(), yy.ravel(), RADIUS)
    assert np.isnan(p.r).all() and (p.real_share() == 0).all() and np.isinf(p.scatter).all()
    assert np.isnan(p.excess).any() and np.array_equal(np.isnan(p.sigma), np.isnan(p.excess))


def test_a_sky_level_does_not_change_the_excess():
    x, y = _positions(60)
    knots = np.full(60, -1.0)
    plain = agreement.at_positions(*_field(x, y, knot_e=knots)[:2], x, y, RADIUS)
    a, b, _ = _field(x, y, knot_e=knots, sky=(20.0, 5.0, 12.0))
    p = agreement.at_positions(a, b, x, y, RADIUS)
    assert np.allclose(p.excess, plain.excess, atol=0.25 * plain.sigma.max())


def test_regions_off_the_frame_masked_or_saturated_are_left_out():
    x, y = _positions(40)
    x = np.r_[x, -3.0, 765.0, 500.0, 420.0, -400.0]
    y = np.r_[y, 100.0, 100.0, 60.0, 380.0, 100.0]  # the last one far off the frame
    a, b, mask = _field(x, y, knot_e=np.full(45, -1.0))
    mask[50:70, 490:510] = False  # all of the third extra position
    a[378:383, 418:423] = 900.0  # a clipped core in the fourth
    p = agreement.at_positions(a, b, x, y, RADIUS, mask, saturation=500.0)
    assert p.used.shape == (45,)
    assert p.used[:40].all() and not p.used[40:].any()
    assert p.n == 40 and p.region_excess.shape == (2, 2, 40)


def test_radius_per_region():
    x, y = _positions(60)
    a, b, mask = _field(x, y, knot_e=np.full(60, -1.0))
    one = agreement.at_positions(a, b, x, y, RADIUS, mask)
    each = agreement.at_positions(a, b, x, y, np.full(60, RADIUS), mask)
    assert np.array_equal(one.excess, each.excess)


def test_stacks_clipped_at_black_are_refused():
    x, y = _positions(60)
    a, b, _ = _field()
    a = np.maximum(a, 0.5)
    with pytest.raises(ValueError, match="clipped at black.*median"):
        agreement.at_positions(a, b, x, y, RADIUS)


@pytest.mark.parametrize("bad", ["shape", "radius", "few", "xy"])
def test_bad_inputs_are_refused(bad):
    x, y = _positions(60)
    a, b, _ = _field()
    r = RADIUS
    if bad == "shape":
        b = b[:-1]
    elif bad == "radius":
        r = np.full(59, RADIUS)
    elif bad == "few":
        x, y = x[:5], y[:5]
    else:
        y = y[:-1]
    with pytest.raises(ValueError):
        agreement.at_positions(a, b, x, y, r)


@pytest.mark.parametrize("kw", [{"ring_gap_px": -1}, {"ring_width_px": 0}, {"ring_scale": -0.1},
                                {"max_masked": 1.0}, {"n_boot": 10}, {"saturation_grow_px": -1.0},
                                {"n_boot": 150.5}, {"ring_gap_px": np.nan}, {"ring_width_px": np.nan},
                                {"ring_scale": np.nan}, {"saturation_grow_px": np.nan}, {"max_masked": np.nan}])
def test_position_settings_are_validated(kw):
    with pytest.raises(ValueError):
        PositionSettings(**kw)
