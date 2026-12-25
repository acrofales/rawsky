# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import numpy as np
import pytest

from rawsky import agreement
from rawsky.agreement import PositionSettings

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


def _field(x=(), y=(), knot_e=(), seed=0, sky=(0.0, 0.0, 0.0), stars=0):
    """Two independent noisy stacks: grey disk, Gaussian knots at (x, y) with colour e = `knot_e` (one value each),
    `stars` green stars whose halos reach beyond their mask. Returns a, b, mask."""
    rng = np.random.default_rng(seed)
    h, w = SHAPE
    yy, xx = np.mgrid[:h, :w]
    clean = np.zeros((h, w, 3))
    clean[:, w // 3:] = DISK
    for xi, yi, ei in zip(x, y, knot_e):
        g = np.exp(-((xx - xi) ** 2 + (yy - yi) ** 2) / (2 * KNOT_SIGMA**2))
        clean += KNOT_PEAK * g[..., None] * _colour(e=ei)
    mask = np.ones(SHAPE, bool)
    for _ in range(stars):
        sx, sy = rng.uniform(w // 3 + 20, w - 20), rng.uniform(20, h - 20)
        d2 = (xx - sx) ** 2 + (yy - sy) ** 2
        clean += STAR_PEAK * np.exp(-d2 / (2 * STAR_SIGMA**2))[..., None] * _colour(e=1.0)
        mask &= d2 > STAR_MASK**2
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
    x = np.r_[x, -3.0, 765.0, 500.0, 420.0]
    y = np.r_[y, 100.0, 100.0, 60.0, 380.0]
    a, b, mask = _field(x, y, knot_e=np.full(44, -1.0))
    mask[50:70, 490:510] = False  # all of the third extra position
    a[378:383, 418:423] = 900.0  # a clipped core in the fourth
    p = agreement.at_positions(a, b, x, y, RADIUS, mask, saturation=500.0)
    assert p.used.shape == (44,)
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
    with pytest.raises(ValueError, match="clipped at black"):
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
                                {"max_masked": 1.0}, {"n_boot": 10}])
def test_position_settings_are_validated(kw):
    with pytest.raises(ValueError):
        PositionSettings(**kw)
