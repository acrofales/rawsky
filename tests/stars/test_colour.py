# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import warnings

import numpy as np
import pytest
from astropy.table import Table

from rawsky.stars import colour as SC
from rawsky.stars import psf as PS
from rawsky.stars.photometry import FitSettings, StarFit
from rawsky.stars.psf import Psf, PsfSettings

SHAPE = (1800, 2400)
RINGS = ((0, 3), (3, 8), (8, 20), (20, 45))
NO_CLIP = (1e9, 1e9, 1e9)  # the synthetic fields are not clipped: give the true level, as with a known camera


def _psf(img, stars, sat=None, **settings):
    return Psf.measure(img, stars, PsfSettings(**settings), sat=sat)


def _fluxes(img, stars, psf, *, score_g_max, **settings):
    return StarFit(psf, FitSettings(**settings)).measure(img, stars, score_g_max=score_g_max)


def _stars(xy, flux):
    return Table({"x": xy[:, 0], "y": xy[:, 1], "g": 25 - 2.5 * np.log10(flux)})


@pytest.fixture(scope="module")
def lattice_field(synth):
    xy = synth.lattice(SHAPE)
    flux = 10 ** np.random.default_rng(2).uniform(4.3, 5.0, len(xy))
    return synth.render(xy, flux, SHAPE), _stars(xy, flux)


@pytest.fixture(scope="module")
def grid_psf(lattice_field):
    """The 3x3-grid PSF of the lattice field, measured once for the tests that read it (each measure takes ~20 s).
    Its cost shows as the setup of the first test that asks for it, not as a call: only tests marked slow use it."""
    img, stars = lattice_field
    return _psf(img, stars, grid=3, sat=NO_CLIP)


SMALL_SHAPE = (1000, 1400)
"""For the tests of colour_stars' plumbing (the steps run in order, each gets its settings): a fifth of the area,
stars 100 px apart (at least 80 with the lattice's jitter, so a neighbour's halo reaches a stamp's local-sky ring at
radius 45, the same on both sides of each comparison), 117 of them, so a third Sun-like is over the 20 a white point needs even with a
third of the frame blanked."""
PLUMBING_STARS = 20  # the PSF stacks this many stars, not 100 (each costs a stamp shift); it also lowers the PSF's
# minimum of usable stars to 20, so these tests do not cover the default minimum


@pytest.fixture(scope="module")
def small_field(synth):
    xy = synth.lattice(SMALL_SHAPE, spacing=100)
    flux = 10 ** np.random.default_rng(2).uniform(4.3, 5.0, len(xy))
    return synth.render(xy, flux, SMALL_SHAPE), _stars(xy, flux)


def _rings(p):
    R = p.shape[0] // 2
    yy, xx = np.mgrid[-R : R + 1, -R : R + 1]
    rr = np.hypot(yy, xx)
    p = p / p.sum()
    return np.array([p[(rr >= a) & (rr < b)].sum() for a, b in RINGS])


def _true_mean(synth, xy, idx, yy, xx):
    """Mean true PSF of the stars `idx`, minus its stamp-edge level (which no stamp can hold)."""
    p = np.mean([synth.psf(0, 0, synth.field_radius(x, y, SHAPE)) for x, y in xy[idx]], 0)
    return p - np.median(p[np.hypot(yy, xx) > synth.stamp_radius - PsfSettings().edge_ring], 0)


@pytest.mark.slow
def test_psf_measure_recovers_each_grid_points_psf(lattice_field, grid_psf, synth):
    """Each grid point's ePSF is the mean PSF of the stars nearest it; its rings match within 2 %."""
    stars = lattice_field[1]
    m = grid_psf
    R = synth.stamp_radius
    yy, xx = np.mgrid[-R : R + 1, -R : R + 1].astype(float)
    xy = np.c_[stars["x"], stars["y"]]
    H, W = SHAPE
    for p, (x0, y0) in ((4, (W / 2, H / 2)), (0, (W / 6, H / 6)), (5, (5 * W / 6, H / 2)), (8, (5 * W / 6, 5 * H / 6))):
        true = _true_mean(synth, xy, m.used[p], yy, xx)  # grid points are row by row: index = row * grid + column
        for c in range(3):
            got = _rings(m.channels[c].evaluate(xx + x0, yy + y0, 1.0, x0, y0))
            want = _rings(true[..., c])
            big = want >= 0.05
            assert np.all(np.abs(got - want)[big] <= 0.02 * want[big]), (x0, y0, c, got, want)
            assert np.all(np.abs(got - want)[~big] <= 0.002), (x0, y0, c, got, want)


@pytest.mark.slow
def test_psf_measure_follows_the_halo_across_the_field(lattice_field, grid_psf, synth):
    """Blue halo (8-45 px) stronger at the centre than in the corner, by at least half the true difference."""
    stars = lattice_field[1]
    m = grid_psf
    R = synth.stamp_radius
    yy, xx = np.mgrid[-R : R + 1, -R : R + 1].astype(float)
    xy = np.c_[stars["x"], stars["y"]]
    H, W = SHAPE

    def halo(p):
        return _rings(p)[2:].sum()

    got = [halo(m.channels[2].evaluate(xx + x, yy + y, 1.0, x, y)) for x, y in ((W / 2, H / 2), (W / 6, H / 6))]
    want = [halo(_true_mean(synth, xy, m.used[p], yy, xx)[..., 2]) for p in (4, 0)]
    assert got[0] - got[1] > 0.5 * (want[0] - want[1]) > 0


@pytest.mark.slow
def test_psf_measure_measures_noise_and_saturation(lattice_field):
    img, stars = lattice_field
    m = _psf(img, stars, grid=1, sat=NO_CLIP)
    assert np.allclose(m.noise, 1.0, rtol=0.05)
    assert m.sat.shape == (3,)
    assert _psf(img, stars, grid=1, sat=(1e4, 1e4, 1e4)).sat.tolist() == [1e4, 1e4, 1e4]


@pytest.mark.slow
def test_hfr_of_a_gaussian(synth):
    xy = synth.lattice(SHAPE)
    flux = 10 ** np.random.default_rng(2).uniform(4.3, 5.0, len(xy))
    img = synth.render(xy, flux, SHAPE, fwhm=4.0, halo=False)
    m = _psf(img, _stars(xy, flux), grid=1, sat=NO_CLIP)
    assert abs(m.hfr - 2.0) < 0.04


def test_psf_measure_raises_with_too_few_isolated_stars(lattice_field):
    img, stars = lattice_field
    with pytest.raises(ValueError, match=r"\d+ usable stars for the PSF, need 30"):
        _psf(img, stars[:20], grid=3, stars_per_cell=30)


def test_psf_measure_rejects_bad_grid(synth, pair_case):
    with pytest.raises(ValueError):
        PsfSettings(grid=0)


# --- StarFit ---------------------------------------------------------------------------------------------------------

PAIR_SHAPE = (300, 400)


@pytest.fixture
def pair_case(synth):
    """Two stars, `sep` px apart, the second `ratio` times fainter; bluish. -> image, stars, true flux (2, 3)."""

    def make(ratio, sep, fwhm=3.5, halo=True, seed=0):
        xy = np.array([[180.3, 150.6], [180.3 + sep, 150.6 + 0.4]])
        flux = np.array([[2e5, 2e5, 2e5], [2e5 / ratio] * 3]) * np.array([1.0, 1.0, 1.3])  # bluish
        img = synth.render(xy, flux, PAIR_SHAPE, fwhm=fwhm, halo=halo, fixed_rad=0.0, seed=seed)
        return img, _stars(xy, flux[:, 1]), flux

    return make


@pytest.mark.parametrize("ratio", [1, 10, 100])
@pytest.mark.parametrize("sep", [3, 6, 10, 15])
def test_starfit_separates_blended_pairs(ratio, sep, exact_psf, pair_case):
    img, stars, flux = pair_case(ratio, sep)
    f = _fluxes(img, stars, exact_psf, score_g_max=30)
    assert f.index.tolist() == [0, 1]
    assert np.all(np.abs(f.flux / flux - 1) < 0.02), (f.flux, flux)


@pytest.mark.parametrize("sep", [3, 6, 10])
def test_starfit_tight_psf_without_halo(sep, synth, exact_psf, pair_case):
    img, stars, flux = pair_case(10, sep, fwhm=2.0, halo=False)
    m = synth.exact_psf(fwhm=2.0, halo=False)
    f = _fluxes(img, stars, m, score_g_max=30)
    assert np.all(np.abs(f.flux / flux - 1) < 0.02), (f.flux, flux)
    assert np.all(f.r >= FitSettings().r_min)


def test_starfit_clipped_core_uses_the_wings(synth, exact_psf):
    xy = np.array([[200.2, 150.7]])
    flux = np.array([1e6])
    peak = 1e6 * synth.psf(0.2, 0.7, 0.0)[synth.stamp_radius, synth.stamp_radius, 1]
    img = synth.render(xy, flux, PAIR_SHAPE, fixed_rad=0.0, clip=100 + 0.3 * peak)
    m = synth.exact_psf(sat=100 + 0.3 * peak)
    f = _fluxes(img, _stars(xy, flux), m, score_g_max=30, clip_grow=0)  # one frame: no stack smear
    assert f.clipped[0]
    assert np.all(np.abs(f.flux[0] / 1e6 - 1) < 0.02), f.flux


def test_starfit_star_clipped_out_to_its_wings_is_nan(synth, exact_psf):
    xy = np.array([[200.2, 150.7]])
    img = synth.render(xy, np.array([1e9]), PAIR_SHAPE, fixed_rad=0.0, clip=150.0)
    f = _fluxes(img, _stars(xy, np.array([1e9])), synth.exact_psf(sat=150.0), score_g_max=30)
    assert f.clipped[0] and np.all(np.isnan(f.flux[0]))


def test_starfit_needs_the_faint_stars_in_the_fit(synth, exact_psf):
    """A star 2.5 mag fainter, 6 px away and below the scored depth: fitted (not scored) it leaves the bright star's
    flux right; left out of the fit (fit_depth=0) its light lands in the bright star's circle."""
    xy = np.array([[200.0, 150.0], [206.0, 150.0]])
    flux = np.array([1e5, 1e4])
    img = synth.render(xy, flux, PAIR_SHAPE, fixed_rad=0.0)
    stars = _stars(xy, flux)
    g_bright = stars["g"][0]
    deep = _fluxes(img, stars, exact_psf, score_g_max=g_bright + 0.5, fit_depth=2.0)
    assert deep.index.tolist() == [0]
    assert np.all(np.abs(deep.flux[0] / 1e5 - 1) < 0.02)
    shallow = _fluxes(img, stars, exact_psf, score_g_max=g_bright + 0.5, fit_depth=0.0)
    assert np.any(np.abs(shallow.flux[0] / 1e5 - 1) > 0.02)


def test_starfit_edge_stars(synth, exact_psf):
    xy = np.array([[-5.0, 150.0], [3.0, 100.0], [200.0, 150.0]])
    flux = np.array([1e5, 1e5, 1e5])
    img = synth.render(xy, flux, PAIR_SHAPE, fixed_rad=0.0)
    f = _fluxes(img, _stars(xy, flux), exact_psf, score_g_max=30)
    assert f.index.tolist() == [1, 2]  # the star centred off the frame is fitted but not returned
    assert abs(f.flux[1, 1] / 1e5 - 1) < 0.02


def test_starfit_warns_when_the_catalogue_is_off(synth, exact_psf):
    xy = synth.lattice(PAIR_SHAPE, spacing=60, margin=30)
    flux = np.full(len(xy), 1e5)
    img = synth.render(xy, flux, PAIR_SHAPE, fixed_rad=0.0)
    with pytest.warns(UserWarning, match="px off"):
        _fluxes(img, _stars(xy + [1.5, 0.0], flux), exact_psf, score_g_max=30)


def test_starfit_circle_rule(synth, exact_psf):
    xy = np.array([[100.0, 150.0], [112.0, 150.0], [300.0, 150.0], [300.0, 154.0]])
    flux = np.array([1e5, 1e5, 1e5, 1e3])  # the last is 5 mag fainter: not a neighbour for the circle
    img = synth.render(xy, flux, PAIR_SHAPE, fixed_rad=0.0)
    m = exact_psf
    f = _fluxes(img, _stars(xy, flux), m, score_g_max=30, r_cap=9.0)
    assert f.r[:2].tolist() == [6.0, 6.0]  # half of 12 px
    assert f.r[2] == 9.0  # the 4 px neighbour is 5 mag fainter: capped
    assert _fluxes(img, _stars(xy, flux), m, score_g_max=30).r[2] > FitSettings().r_min  # no fixed cap: its own light sets it


def test_starfit_position_check_skips_stars_at_the_edge(synth, exact_psf):
    xy = np.array([[2.0, 150.0], [397.5, 100.0], [200.0, 150.0], [100.0, 60.0], [300.0, 240.0], [60.0, 240.0], [340.0, 60.0]])
    flux = np.full(len(xy), 1e5)
    img = synth.render(xy, flux, PAIR_SHAPE, fixed_rad=0.0)
    f = _fluxes(img, _stars(xy, flux), exact_psf, score_g_max=30)
    assert len(f.index) == 7


@pytest.mark.slow
def test_psf_measure_sparse_field_stacks_the_stars_it_has(lattice_field):
    img, stars = lattice_field
    m = _psf(img, stars[:60], grid=1, sat=NO_CLIP)  # fewer than STARS_PER_CELL, more than MIN_PSF_STARS
    assert 30 <= len(m.used[0]) <= 60


# --- colour_t, sun_white, shrink ----------------------------------------------------------------------------------


def test_colour_t_is_ln_b_over_r_and_nan_without_light():
    t = SC.colour_t(np.array([[100.0, 1.0, 100.0 * np.e], [0.0, 1.0, 5.0], [np.nan, 1.0, 2.0]]))
    assert t[0] == pytest.approx(1.0)
    assert np.isnan(t[1]) and np.isnan(t[2])


def test_sun_white_is_the_median_of_isolated_sun_like_stars():
    rng = np.random.default_rng(0)
    bp = np.r_[np.full(50, 0.82), rng.uniform(0.0, 0.6, 200), np.full(30, 0.8)]
    t = np.r_[0.10 + rng.normal(0, 0.01, 50), rng.uniform(0.2, 0.6, 200), np.full(30, 0.5)]
    nn = np.r_[np.full(250, 100.0), np.full(30, 8.0)]  # the last 30 Sun-like stars are crowded (blended colours)
    assert SC.sun_white(t, bp, nn) == pytest.approx(0.10, abs=0.005)


def test_sun_white_raises_with_too_few_stars():
    with pytest.raises(ValueError, match="19 isolated Sun-like stars"):
        SC.sun_white(np.zeros(19), np.full(19, 0.82), np.full(19, 100.0))


def test_sun_gains_make_sun_like_stars_grey_with_the_same_white_as_sun_white():
    """Gains (R, G, B) that turn the isolated Sun-like stars' median colour to R = G = B: the white the
    Painter gives stars of t 0, so a starless layer multiplied by them matches its painted stars."""
    rng = np.random.default_rng(1)
    n = 60
    sun = np.c_[np.full(n, 2.0), np.ones(n), np.full(n, 0.5)] * rng.uniform(50, 500, (n, 1))  # R 2x, B 0.5x green
    other = rng.uniform(1, 100, (40, 3))
    flux = np.r_[sun * np.exp(rng.normal(0, 0.01, (n, 3))), other]
    bp = np.r_[np.full(n, 0.82), np.full(40, 2.0)]
    nn = np.full(n + 40, 100.0)
    g = SC.sun_gains(flux, bp, nn)
    assert g.shape == (3,)
    np.testing.assert_allclose(g / g[1], [0.5, 1.0, 2.0], rtol=0.01)  # ratios; the scale keeps luminance
    balanced = SC.colour_t(flux * g)
    assert SC.sun_white(balanced, bp, nn) == pytest.approx(0.0, abs=1e-12)  # B/R exactly as sun_white sees it


def test_sun_gains_keep_the_luminance_painted_stars_keep():
    """Painter keeps each star pixel's luminance (mean of R, G, B); the gains keep a Sun-like pixel's, so stars and
    the starless layer stay on one brightness scale as well as one white."""
    rng = np.random.default_rng(1)
    n = 60
    sun = np.c_[np.full(n, 0.5), np.ones(n), np.full(n, 0.6)] * rng.uniform(50, 500, (n, 1))
    g = SC.sun_gains(sun, np.full(n, 0.82), np.full(n, 100.0))
    pixel = np.array([0.5, 1.0, 0.6])
    balanced = pixel * g
    np.testing.assert_allclose(balanced, balanced.mean(), rtol=1e-9)  # grey
    assert balanced.mean() == pytest.approx(pixel.mean(), rel=1e-9)  # same luminance


def test_sun_gains_raise_with_too_few_stars():
    with pytest.raises(ValueError, match="Sun-like"):
        SC.sun_gains(np.ones((5, 3)), np.full(5, 0.82), np.full(5, 100.0))


def test_shrink_matches_the_original_formula():
    """The original star-colour code's shrink (shrink='noise'), with its fixed 10 px aperture (317 pixels)."""
    rng = np.random.default_rng(1)
    tot = 10 ** rng.uniform(2, 5, (300, 3))
    t = np.log(tot[:, 2] / tot[:, 0])
    noise = np.array([2.0, 1.5, 3.0])
    bright = np.argsort(tot.sum(1))[-200:]
    tau2 = (1.4826 * np.median(np.abs(t[bright] - np.median(t[bright])))) ** 2
    var_t = 317 * ((noise[0] / tot[:, 0]) ** 2 + (noise[2] / tot[:, 2]) ** 2)
    want = t * tau2 / (tau2 + var_t)
    got = SC.shrink(t, tot, np.full(300, 10.0), noise)
    assert np.allclose(got, want, rtol=1e-6, atol=1e-12)


def test_shrink_leaves_bright_stars_and_pulls_noisy_ones_to_white():
    rng = np.random.default_rng(2)
    n = 400
    tot = np.c_[np.full(n, 1e6), np.full(n, 1e6), np.full(n, 1e6)]
    t = rng.normal(0, 0.2, n)
    tot[-1] = [30.0, 30.0, 30.0]  # very faint: sigma_t >> the spread of colours
    out = SC.shrink(t, tot, np.full(n, 6.0), np.ones(3))
    assert np.allclose(out[:-1], t[:-1], atol=1e-3)
    assert abs(out[-1]) < 0.5 * abs(t[-1])


def test_shrink_keeps_nan(exact_psf, colour_map):
    t = np.array([0.1, np.nan, 0.2] * 100)
    out = SC.shrink(t, np.full((300, 3), 1e5), np.full(300, 6.0), np.ones(3))
    assert np.isnan(out[1]) and np.isfinite(out[0])


# --- Painter ---------------------------------------------------------------------------------------------------------

PAINT_SHAPE = (200, 200)


@pytest.fixture
def colour_map(exact_psf):
    """Painter(exact_psf).colour_map on a 200 x 200 field, stars given by green flux. -> the t map."""

    def make(xy, gflux, t, **settings):
        flux = np.c_[gflux, gflux, gflux].astype(float)
        painter = SC.Painter(exact_psf, SC.PaintSettings(**settings))
        return painter.colour_map(PAINT_SHAPE, np.asarray(xy, float), flux, np.asarray(t, float))

    return make


def test_colour_map_bright_star_paints_over_a_much_fainter_one_in_its_halo(colour_map):
    tm = colour_map([[100, 100], [112, 100]], [1e5, 500], [0.3, -0.4])  # 200x fainter, 12 px out, inside the halo
    owned = np.isfinite(tm)
    assert owned[100, 112]  # the faint star's pixel is painted ...
    assert np.all(tm[owned] == 0.3)  # ... with the bright star's colour: one colour, no patch


def test_colour_map_keeps_the_faint_star_with_paint_over_higher(colour_map):
    tm = colour_map([[100, 100], [112, 100]], [1e5, 500], [0.3, -0.4], paint_over=1000.0)
    assert tm[100, 112] == -0.4


def test_colour_map_stars_of_comparable_brightness_keep_their_own_colour(colour_map):
    xy = [[100, 100], [108, 100], [100, 107], [106, 109]]  # a Trapezium: within 1.5 mag, 6-10 px apart
    t = [0.3, -0.2, 0.1, -0.5]
    tm = colour_map(xy, [1e5, 5e4, 3e4, 2.5e4], t)
    assert [tm[y, x] for x, y in xy] == t


def test_colour_map_pair_at_ratio_3_has_two_colours(colour_map):
    tm = colour_map([[90, 100], [104, 100]], [3e4, 1e4], [0.4, -0.4])
    assert tm[100, 90] == 0.4 and tm[100, 104] == -0.4


def test_colour_map_no_star_no_paint_and_nan_colour_paints_white(colour_map):
    tm = colour_map([[50, 50], [150, 150]], [1e5, 1e5], [0.2, np.nan])
    assert np.isnan(tm[100, 10])  # far from every star
    assert tm[150, 150] == 0.0  # a star without a measured colour is painted white


def test_colour_map_rejects_bad_paint_over(colour_map):
    with pytest.raises(ValueError):
        colour_map([[50, 50]], [1e5], [0.1], paint_over=0.5)


def test_painter_apply_keeps_luminance_and_t_zero_is_grey():
    rng = np.random.default_rng(3)
    rgb = rng.uniform(0, 1, (20, 20, 3)).astype(np.float32)
    tm = np.full((20, 20), np.nan)
    tm[5:15, 5:15] = 0.5
    tm[0:3, 0:3] = 0.0
    out = SC.Painter.apply(rgb, tm)
    assert np.allclose(out.mean(2)[5:15, 5:15], rgb.mean(2)[5:15, 5:15], rtol=1e-6)
    assert np.allclose(out[0:3, 0:3, 0], out[0:3, 0:3, 2]) and np.allclose(out[0:3, 0:3, 0], out[0:3, 0:3, 1])
    assert np.array_equal(out[18:, 18:], rgb[18:, 18:])  # unpainted pixels unchanged
    b_over_r = out[10, 10, 2] / out[10, 10, 0]
    assert b_over_r == pytest.approx(np.exp(0.5), rel=1e-6)


def test_colour_map_bright_star_owns_its_far_halo_when_the_psf_tail_is_unmeasured(exact_psf, colour_map):
    """Real PSFs come from faint stars: past ~5 HFR their halo is below the noise and the stamp-edge sky makes it
    negative (seen on the Double Cluster). The bright star must still own its glow there, not its faint neighbours or nobody."""
    import dataclasses

    from astropy.nddata import NDData
    from photutils.psf import GriddedPSFModel

    m = exact_psf
    d = np.array(m.channels[1].data)
    n = d.shape[-1]
    yy, xx = np.mgrid[:n, :n]
    rr = np.hypot(yy - n // 2, xx - n // 2) / m.channels[1].oversampling[0]
    d = d - d[0][(rr > 19.5) & (rr < 20.5)].mean()  # an over-subtracted sky: the halo is negative beyond 20 px
    g = GriddedPSFModel(NDData(d, meta={"grid_xypos": [(0.0, 0.0)], "oversampling": m.channels[1].oversampling[0]}))
    m = dataclasses.replace(m, channels=(m.channels[0], g, m.channels[2]))
    flux = np.c_[[1e6, 3e4]] * np.ones(3)
    painter = SC.Painter(m, SC.PaintSettings(halo_sigma=1e-9, paint_over=100.0))
    tm = painter.colour_map(PAINT_SHAPE, np.array([[100.0, 100.0], [130.0, 100.0]]), flux, np.array([0.3, -0.4]))
    assert tm[100, 70] == 0.3  # 30 px out on the far side: the bright star's glow
    assert tm[100, 130] == -0.4  # the neighbour (30x fainter) keeps its own core


def test_starfit_circle_follows_the_star_own_light(synth, exact_psf):
    """Default circle: as far out as the star's own modelled light stays above CIRCLE_SIGMA x sky noise (within
    rounding of the best fixed circle on five real fields)."""
    xy = np.array([[70.0, 150.0], [200.0, 150.0], [330.0, 150.0]])
    flux = np.array([3e1, 1e5, 1e7])
    img = synth.render(xy, flux, PAIR_SHAPE, fixed_rad=0.0)
    m = synth.exact_psf(noise=1.0)
    r = _fluxes(img, _stars(xy, flux), m, score_g_max=30).r
    assert r[0] == FitSettings().r_min  # too faint to be seen beyond the smallest circle
    assert FitSettings().r_min < r[1] < r[2] <= m.radius
    loose = _fluxes(img, _stars(xy, flux), m, score_g_max=30, circle_sigma=1.0).r
    assert loose[1] > r[1]  # a lower threshold reaches further out


def test_colour_map_default_paints_over_stars_more_than_3_7_mag_fainter(colour_map):
    tm = colour_map([[100, 100], [110, 100]], [1e5, 2e3], [0.3, -0.4])  # 50x fainter (4.2 mag), 10 px out
    assert tm[100, 110] == 0.3
    tm = colour_map([[100, 100], [110, 100]], [1e5, 5e3], [0.3, -0.4])  # 20x fainter (3.3 mag): keeps its own
    assert tm[100, 110] == -0.4


def test_starfit_leaves_out_the_smeared_ring_round_clipped_pixels(synth, exact_psf, halo_field):
    """In a stack, pixels bordering a clipped core were clipped in some subs and are read low (G9 stacks:
    clipped stars 0.1-0.5 mag faint vs Gaia while unclipped stars to 0.95 of the plateau were linear). clip_grow
    leaves that ring out of the fit."""
    from scipy import ndimage as ndi

    xy = np.array([[200.2, 150.7]])
    flux = np.array([1e6])
    sat = 100 + 0.6 * 1e6 * synth.psf(0.2, 0.7, 0.0)[synth.stamp_radius, synth.stamp_radius, 1]
    img = synth.render(xy, flux, PAIR_SHAPE, fixed_rad=0.0, clip=sat)
    clipped = (img >= sat).any(2)
    ring = ndi.binary_dilation(clipped, iterations=1) & ~clipped
    img[ring] *= 0.8  # the smeared ring reads low
    m = synth.exact_psf(sat=sat)
    kept = _fluxes(img, _stars(xy, flux), m, score_g_max=30, clip_grow=0).flux[0]
    grown = _fluxes(img, _stars(xy, flux), m, score_g_max=30, clip_grow=1).flux[0]
    assert np.all(kept / 1e6 < 0.97)  # the ring pulls the flux down
    assert np.all(np.abs(grown / 1e6 - 1) < 0.02), grown


# --- far halo measured on the bright stars ----------------------------------------------------------------------------

HALO_SHAPE = (700, 900)


@pytest.fixture(scope="module")
def halo_field(synth):
    """Faint PSF stars on a lattice plus 9 very bright stars, clipped, isolated, all with the centre PSF."""
    seed = 5
    rng = np.random.default_rng(seed)
    faint = synth.lattice(HALO_SHAPE, spacing=70, margin=60, seed=seed)
    bright = np.array([[x, y] for y in (170, 350, 530) for x in (180, 450, 720)], float) + rng.uniform(-3, 3, (9, 2))
    faint = faint[np.min(np.hypot(*(faint[:, None] - bright[None]).transpose(2, 0, 1)), 1) > 60]
    fl = np.r_[rng.uniform(2e4, 6e4, len(faint)), np.full(9, 3e7)]
    xy = np.r_[faint, bright]
    sat = 100 + 0.4 * 6e4 * synth.psf(0, 0, 0)[synth.stamp_radius, synth.stamp_radius, 1] * 50  # clips the bright cores only
    img = synth.render(xy, fl, HALO_SHAPE, fixed_rad=0.0, clip=sat, seed=seed)
    return img, _stars(xy, fl), sat


def _ring_means(p, R):
    """Mean of a (2k+1, 2k+1, 3) stamp in 1 px rings, the first R."""
    k = p.shape[0] // 2
    yy, xx = np.mgrid[-k : k + 1, -k : k + 1]
    rr = np.hypot(yy, xx)
    return np.array([[p[(rr >= r) & (rr < r + 1), c].mean() for c in range(3)] for r in range(R)])


def test_psf_measure_measures_the_far_halo_on_the_bright_stars(synth, halo_field):
    img, stars, sat = halo_field
    m = _psf(img, stars, grid=1, sat=np.full(3, sat), halo_radius=60)  # sky ring beyond the 45 px stars
    truth = _ring_means(synth.psf(0, 0, 0), 46)
    for r in (15, 20, 25, 30):
        assert np.allclose(m.halo[r], truth[r], rtol=0.10), (r, m.halo[r], truth[r])


def test_psf_render_uses_the_halo_beyond_halo_from(synth, exact_psf):
    m = exact_psf
    out = m.render(np.array([[100.0, 100.0]]), np.array([[1e6, 1e6, 1e6]]), (200, 200))
    truth = _ring_means(synth.psf(0, 0, 0), 46)
    yy, xx = np.mgrid[:200, :200]
    rr = np.hypot(yy - 100, xx - 100)
    ring = (rr >= 30) & (rr < 31)
    assert np.allclose(out[ring].mean(0) / 1e6, truth[30], rtol=0.05)
    assert m.halo_from == FitSettings().fit_radius


@pytest.mark.slow
def test_starfit_faint_star_in_a_bright_glow_keeps_its_colour(synth, halo_field):
    """A star 600x fainter, 25 px from a clipped bright star, against the same star far from it, both measured with the
    PSF and halo Psf.measure builds from the field: R, G, B agree within 2 % (on the Double Cluster, stars inside bright
    glows were 19.9 % wrong side without the measured halo). Compared star to star: what the PSF estimate gets wrong for every star, white removes."""
    img, stars, sat = halo_field
    bx, by = np.asarray(stars["x"])[-1], np.asarray(stars["y"])[-1]
    xy = np.r_[np.c_[stars["x"], stars["y"]], [[bx + 25.0, by], [bx + 25.0, by + 135.0]]]
    fl = np.r_[10 ** ((25 - np.asarray(stars["g"])) / 2.5), 5e4, 5e4]
    img = synth.render(xy, fl, HALO_SHAPE, fixed_rad=0.0, clip=sat, seed=5)
    st = _stars(xy, fl)
    m = _psf(img, st, grid=1, sat=np.full(3, sat), halo_radius=60)
    f = _fluxes(img, st, m, score_g_max=30, clip_grow=0)  # one frame: no stack smear
    near, far = (list(f.index).index(len(xy) - k) for k in (2, 1))
    assert np.all(np.abs(f.flux[near] / f.flux[far] - 1) < 0.02), f.flux[near] / f.flux[far]


def test_colour_map_reaches_as_far_as_the_halo_round_not_square(exact_psf, colour_map):
    """The measured halo reaches past the PSF stamp: a bright star's painted area follows it, a disc, not the stamp's
    square (on the Double Cluster: a visible square round the brightest core star)."""
    from dataclasses import replace

    r = np.arange(121) + 0.5
    halo = np.repeat((1e-2 * np.maximum(r, 1) ** -3.0)[:, None], 3, 1)
    m = replace(exact_psf, halo=halo, halo_from=8.0)
    tm = SC.Painter(m).colour_map((300, 300), np.array([[150.0, 150.0]]), np.array([[1e9, 1e9, 1e9]]), np.array([0.4]))
    assert np.isfinite(tm[150, 150 + 60])  # 60 px out along the axis: past the 45 px stamp
    assert np.isfinite(tm[150 + 43, 150 + 43])  # 61 px out on the diagonal: as far as on the axis
    assert np.isnan(tm[150, 150 + 149])  # past the halo's end (120 px)


def test_painter_apply_recolours_only_the_light_above_the_sky():
    """Sky left in the image (a pedestal, a background) keeps its own colour under a star's glow; only the star's light
    takes the star's colour, and luminance is kept."""
    sky = np.array([100.0, 90.0, 80.0], np.float32)
    img = np.tile(sky, (4, 4, 1)).astype(np.float32)
    img[1, 1] += 30.0  # a star pixel
    tm = np.full((4, 4), 0.5)
    out = SC.Painter.apply(img, tm, sky=sky)
    assert np.allclose(out[0, 0], sky)  # no star light: the sky is untouched
    assert np.isclose(out[1, 1].mean(), img[1, 1].mean())
    star = out[1, 1] - sky
    assert star[2] > star[0]  # the star's part is blue (t > 0)


def test_colour_map_over_reaches_only_the_psf_radius_where_paint_over_was_chosen(exact_psf, colour_map):
    """A star 50x fainter keeps its own colour beyond the PSF stamp radius, even inside the bright star's far halo
    (on M33: red stars 60-80 px from a blue giant were painted blue once paint followed the halo out)."""
    from dataclasses import replace

    r = np.arange(121) + 0.5
    halo = np.repeat((1e-2 * np.maximum(r, 1) ** -3.0)[:, None], 3, 1)
    m = replace(exact_psf, halo=halo, halo_from=8.0)
    xy = np.array([[150.0, 150.0], [150.0 + 80, 150.0], [150.0 + 20, 150.0]])
    F = np.array([[1e9] * 3, [2e7] * 3, [2e7] * 3])
    tm = SC.Painter(m).colour_map((300, 300), xy, F, np.array([0.5, -0.6, -0.6]))
    assert np.isclose(tm[150, 230], -0.6)  # 80 px out, past the 45 px radius: its own colour
    assert np.isclose(tm[150, 170], 0.5)  # 20 px out: inside the bright star's glow, painted over


def test_psf_with_a_halo_needs_halo_from(exact_psf):
    m = exact_psf
    with pytest.raises(ValueError, match="halo_from"):
        Psf(m.channels, m.sat, m.noise, m.hfr, m.radius, (), m.halo)


def test_painter_paint_is_colour_map_then_apply(exact_psf, colour_map):
    rng = np.random.default_rng(4)
    layer = rng.uniform(0, 50, (*PAINT_SHAPE, 3)).astype(np.float32)
    xy, flux, t = np.array([[60.0, 60.0], [140.0, 120.0]]), np.full((2, 3), 1e5), np.array([0.3, -0.4])
    p = SC.Painter(exact_psf)
    want = SC.Painter.apply(layer, p.colour_map(layer.shape, xy, flux, t), sky=5.0)
    assert np.array_equal(p.paint(layer, xy, flux, t, sky=5.0), want)


# --- colour_stars -------------------------------------------------------------------------------------------------------


@pytest.mark.slow
def test_colour_stars_runs_the_steps_in_order(small_field):
    """The one-call method gives what the steps give one by one."""
    img, stars = small_field
    stars = stars.copy()
    stars["bp_rp"] = np.where(np.arange(len(stars)) % 3 == 0, 0.82, 1.5)  # a third Sun-like: the white point
    res = SC.colour_stars(img, stars, score_g_max=30, psf_settings=PsfSettings(grid=1, stars_per_cell=PLUMBING_STARS), sat=NO_CLIP)
    psf = _psf(img, stars, sat=NO_CLIP, grid=1, stars_per_cell=PLUMBING_STARS)
    f = _fluxes(img, stars, psf, score_g_max=30)
    t0 = SC.colour_t(f.flux)
    white = SC.sun_white(t0, np.asarray(stars["bp_rp"])[f.index], f.nn)
    assert res.white == white
    np.testing.assert_array_equal(res.gains, SC.sun_gains(f.flux, np.asarray(stars["bp_rp"])[f.index], f.nn))
    assert np.array_equal(res.t, SC.shrink(t0 - white, f.flux, f.r, f.noise), equal_nan=True)
    x, y = np.rint(np.asarray(stars["x"])[f.index[0]]).astype(int), np.rint(np.asarray(stars["y"])[f.index[0]]).astype(int)
    assert res.t_map[y, x] == res.t[0]  # a star's own pixel has its colour
    assert res.image.shape == img.shape and np.all(np.isfinite(res.image))
    layer = np.clip(img - 100.0, 0, None)  # a star layer without sky
    on_layer = SC.colour_stars(img, stars, score_g_max=30, star_layer=layer, psf_settings=PsfSettings(grid=1, stars_per_cell=PLUMBING_STARS), sat=NO_CLIP)
    assert np.array_equal(on_layer.image, SC.Painter.apply(layer, res.t_map))


@pytest.mark.slow
def test_colour_stars_takes_the_white_star_settings_its_error_names(small_field):
    """No star Sun-like by the default range: the error says what to change, and changing it through colour_stars works,
    giving the white and gains sun_white and sun_gains give with the same settings."""
    img, stars = small_field
    stars = stars.copy()
    stars["bp_rp"] = np.full(len(stars), 1.0)  # redder than SUN_RANGE
    kw = {"psf_settings": PsfSettings(grid=1, stars_per_cell=PLUMBING_STARS), "sat": NO_CLIP}
    with pytest.raises(ValueError, match="WhiteSettings"):
        SC.colour_stars(img, stars, score_g_max=30, **kw)
    ws = SC.WhiteSettings(sun_range=(0.9, 1.1), isolation_px=10.0, min_stars=5)
    res = SC.colour_stars(img, stars, score_g_max=30, white_settings=ws, **kw)
    f = res.fluxes
    bp = np.asarray(stars["bp_rp"])[f.index]
    args = {"sun_range": (0.9, 1.1), "isolation_px": 10.0, "min_stars": 5}
    assert res.white == SC.sun_white(SC.colour_t(f.flux), bp, f.nn, **args)
    np.testing.assert_array_equal(res.gains, SC.sun_gains(f.flux, bp, f.nn, **args))


@pytest.mark.slow
def test_psf_sky_ignores_stars_off_the_image(lattice_field):
    img, stars = lattice_field
    xy = np.c_[stars["x"], stars["y"]]
    with_off = np.r_[xy, [[-500.0, -500.0], [1e4, 50.0]]]
    for a, b in zip(PS.sky(img, xy), PS.sky(img, with_off)):
        np.testing.assert_array_equal(a, b)


def test_psf_render_lights_the_frame_with_the_halo_of_a_star_just_off_it(exact_psf):
    """A star 50 px off the edge: its core stamp misses the frame, its halo reaches in; a channel with no flux stays
    dark, and a star past its halo's reach adds nothing."""
    from dataclasses import replace

    r = np.arange(121) + 0.5
    halo = np.repeat((1e-2 * np.maximum(r, 1) ** -3.0)[:, None], 3, 1)
    m = replace(exact_psf, halo=halo, halo_from=8.0)
    shape = (200, 200)
    off = m.render(np.array([[-50.0, 100.0]]), np.array([[1e8, 1e8, 0.0]]), shape)
    assert (off[100, :60, 1] > 0).all()  # out to 110 px from the star
    assert (off[100, 75:, 1] == 0).all()  # past the halo's 120 px
    assert (off[..., 2] == 0).all()
    far = m.render(np.array([[-50.0, 100.0], [-500.0, 100.0]]), np.array([[1e8, 1e8, 0.0], [1e9, 1e9, 1e9]]), shape)
    np.testing.assert_array_equal(off, far)


def test_starfit_does_not_score_a_star_off_the_image_and_leaves_the_others(synth, exact_psf):
    """Only stars centred on the frame are scored; one wholly off it is fitted with no pixels and disturbs nothing."""
    xy = np.array([[200.0, 150.0], [-80.0, 150.0]])
    flux = np.array([1e5, 1e5])
    img = synth.render(xy, flux, PAIR_SHAPE, fixed_rad=0.0)
    f = _fluxes(img, _stars(xy, flux), exact_psf, score_g_max=30)
    assert list(f.index) == [0]
    np.testing.assert_allclose(f.flux[0], 1e5, rtol=0.02)


def test_fit_settings_reject_r_cap_below_r_min():
    with pytest.raises(ValueError, match="r_cap"):
        FitSettings(r_min=6, r_cap=4)


def test_colour_map_stars_without_light_or_out_of_reach_paint_nothing(colour_map):
    alone = colour_map([[100, 100]], [1e5], [0.3])
    crowd = colour_map([[100, 100], [50, 50], [150, 150], [-900, 100]], [1e5, np.nan, 0.0, 1e9], [0.3, -0.4, -0.4, -0.4])
    np.testing.assert_array_equal(alone, crowd)


def test_psf_sky_leaves_out_sirils_no_data_pixels():
    """A registered stack's rotation wedge is exactly 0 (no data): the sky next to it stays the real sky."""
    rng = np.random.default_rng(0)
    img = (100 + rng.standard_normal((512, 512, 3))).astype(np.float32)
    yy, xx = np.mgrid[:512, :512]
    wedge = xx + yy < 200
    img[wedge] = 0
    bg, noise = PS.sky(img, np.zeros((0, 2)))
    assert np.all(np.abs(bg[~wedge] / 100 - 1) < 0.01), bg[~wedge].min()
    assert np.all(bg[wedge] == 0)
    assert np.all(np.abs(noise - 1) < 0.05), noise


def test_starfit_star_next_to_a_no_data_wedge(synth, exact_psf):
    """A star 15 px from Siril's no-data zeros: neither its sky nor its fit counts them."""
    xy = np.array([[60.0, 150.0]])
    flux = np.array([1e5])
    img = synth.render(xy, flux, PAIR_SHAPE, fixed_rad=0.0)
    img[:, :45] = 0
    f = _fluxes(img, _stars(xy, flux), exact_psf, score_g_max=30)
    assert np.all(np.abs(f.flux[0] / 1e5 - 1) < 0.02), f.flux


def test_sky_and_the_fit_can_keep_real_zeros(synth, exact_psf):
    """A dark sky clipped at 0 has real zeros: told so (missing= for sky, mask_zeros=False for the fit), an exact 0 is
    a value like any other, as if it were 1e-30."""
    rng = np.random.default_rng(0)
    img = np.clip(0.005 + 0.01 * rng.standard_normal((256, 256, 3)), 0, None).astype(np.float32)
    zero = (img == 0).all(2)
    assert zero.sum() > 1000
    bg_default, _ = PS.sky(img, np.zeros((0, 2)))
    assert np.all(bg_default[zero] == 0)  # the default: no data
    bg, _ = PS.sky(img, np.zeros((0, 2)), missing=np.zeros(zero.shape, bool))
    assert np.median(bg_default[~zero]) / np.median(bg[~zero]) - 1 > 0.07  # the default biases this sky high (8 %)
    tiny = np.where(img == 0, np.float32(1e-30), img)
    np.testing.assert_allclose(bg, PS.sky(tiny, np.zeros((0, 2)))[0], atol=1e-6)
    xy = np.array([[200.0, 150.0]])
    star = synth.render(xy, np.array([1e3]), PAIR_SHAPE, fixed_rad=0.0) * 0
    star[:, :200] = 0  # a clipped-at-0 half
    star[:, 200:] = 0.01
    star += synth.render(xy, np.array([1e3]), PAIR_SHAPE, fixed_rad=0.0)
    f_kept = StarFit(exact_psf, FitSettings()).measure(star, _stars(xy, np.array([1e3])), score_g_max=30, mask_zeros=False)
    tiny = np.where(star == 0, np.float32(1e-30), star)
    f_tiny = _fluxes(tiny, _stars(xy, np.array([1e3])), exact_psf, score_g_max=30)
    np.testing.assert_allclose(f_kept.flux, f_tiny.flux, rtol=1e-5)
    with pytest.raises(ValueError, match=r"missing must be \(H, W\)"):
        PS.sky(img, np.zeros((0, 2)), missing=np.zeros((10, 10), bool))


def test_white_settings_refuse_impossible_values():
    for bad in ({"sun_range": (0.9, 0.7)}, {"min_stars": 0}, {"isolation_px": -1.0}):
        with pytest.raises(ValueError):
            SC.WhiteSettings(**bad)


def test_disc_counts_the_circle_for_any_float_radius():
    from rawsky.stars.photometry import _disc

    for r in (2.0, 5.0, 12):
        assert len(_disc(np.float32(r))[0]) == len(_disc(float(r))[0]) == np.sum(np.hypot(*np.mgrid[-13:14, -13:14]) <= r)


def test_fit_settings_refuse_a_radius_that_is_not_positive():
    for bad in (0.0, -1.0):
        with pytest.raises(ValueError, match="fit_radius"):
            FitSettings(fit_radius=bad)


@pytest.mark.slow
def test_colour_stars_keeps_real_zeros_in_every_step(small_field):
    """mask_zeros=False reaches the PSF's sky too: an exact 0 then counts as the value it is, as 1e-30 would."""
    img, stars = small_field
    stars = stars.copy()
    stars["bp_rp"] = np.where(np.arange(len(stars)) % 3 == 0, 0.82, 1.5)
    img = img.copy()
    img[:, : img.shape[1] // 3] = 0  # a third of the frame clipped to 0 in every channel
    tiny = np.where(img == 0, np.float32(1e-30), img)
    kw = {"psf_settings": PsfSettings(grid=1, stars_per_cell=PLUMBING_STARS), "sat": NO_CLIP, "score_g_max": 30}
    kept = SC.colour_stars(img, stars, mask_zeros=False, **kw)
    ref = SC.colour_stars(tiny, stars, **kw)
    np.testing.assert_allclose(kept.psf.noise, ref.psf.noise, rtol=1e-5)
    np.testing.assert_allclose(kept.fluxes.flux, ref.fluxes.flux, rtol=1e-5)
    assert not np.allclose(SC.colour_stars(img, stars, **kw).psf.noise, ref.psf.noise, rtol=1e-5)  # the default differs


def test_position_check_is_quiet_when_a_centroid_box_peaks_at_its_edge():
    """A brighter neighbour at the edge of a star's centroid box makes photutils warn (with its own file path) and
    return the peak; the median of the offsets is the check, so that one star's warning is noise."""
    from rawsky.stars.photometry import _CHECK_BOX

    yy, xx = np.mgrid[:200, :200]
    xy = np.array([[40.0 + 25 * i, 100.0] for i in range(6)])
    img = sum(np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / 4.0) for x, y in xy)
    img = img + 5 * np.exp(-((xx - xy[0, 0] - _CHECK_BOX // 2) ** 2 + (yy - 100) ** 2) / 4.0)  # edge of star 0's box
    fit = StarFit(None, FitSettings())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fit._check_positions(img, xy, np.ones((6, 3)) * 1e6, np.ones(3), np.ones(6, bool))
