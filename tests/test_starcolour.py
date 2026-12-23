import numpy as np
import pytest
import starfield as S
from astropy.table import Table
from astropy.wcs import WCS

from rawsky import starcolour as SC

SHAPE = (1800, 2400)
RINGS = ((0, 3), (3, 8), (8, 20), (20, 45))
NO_CLIP = (1e9, 1e9, 1e9)  # the synthetic fields are not clipped: give the true level, as with a known camera


def _stars(xy, flux):
    return Table({"x": xy[:, 0], "y": xy[:, 1], "g": 25 - 2.5 * np.log10(flux)})


@pytest.fixture(scope="module")
def lattice_field():
    xy = S.lattice(SHAPE)
    flux = 10 ** np.random.default_rng(2).uniform(4.3, 5.0, len(xy))
    return S.render(xy, flux, SHAPE), _stars(xy, flux)


def _rings(p):
    R = p.shape[0] // 2
    yy, xx = np.mgrid[-R : R + 1, -R : R + 1]
    rr = np.hypot(yy, xx)
    p = p / p.sum()
    return np.array([p[(rr >= a) & (rr < b)].sum() for a, b in RINGS])


def _true_mean(xy, idx, yy, xx):
    """Mean true PSF of the stars `idx`, minus its stamp-edge level (which no stamp can hold)."""
    p = np.mean([S.psf(0, 0, S.field_radius(x, y, SHAPE)) for x, y in xy[idx]], 0)
    return p - np.median(p[np.hypot(yy, xx) > S.R_STAMP - SC.EDGE_RING], 0)


def test_psf_model_recovers_each_grid_points_psf(lattice_field):
    """Each grid point's ePSF is the mean PSF of the stars nearest it; its rings match within 2 %."""
    img, stars = lattice_field
    m = SC.psf_model(img, stars, grid=3, sat=NO_CLIP)
    R = S.R_STAMP
    yy, xx = np.mgrid[-R : R + 1, -R : R + 1].astype(float)
    xy = np.c_[stars["x"], stars["y"]]
    H, W = SHAPE
    for p, (x0, y0) in ((4, (W / 2, H / 2)), (0, (W / 6, H / 6)), (5, (5 * W / 6, H / 2)), (8, (5 * W / 6, 5 * H / 6))):
        true = _true_mean(xy, m.used[p], yy, xx)  # grid points are row by row: index = row * grid + column
        for c in range(3):
            got = _rings(m.psf[c].evaluate(xx + x0, yy + y0, 1.0, x0, y0))
            want = _rings(true[..., c])
            big = want >= 0.05
            assert np.all(np.abs(got - want)[big] <= 0.02 * want[big]), (x0, y0, c, got, want)
            assert np.all(np.abs(got - want)[~big] <= 0.002), (x0, y0, c, got, want)


def test_psf_model_follows_the_halo_across_the_field(lattice_field):
    """Blue halo (8-45 px) stronger at the centre than in the corner, by at least half the true difference."""
    img, stars = lattice_field
    m = SC.psf_model(img, stars, grid=3, sat=NO_CLIP)
    R = S.R_STAMP
    yy, xx = np.mgrid[-R : R + 1, -R : R + 1].astype(float)
    xy = np.c_[stars["x"], stars["y"]]
    H, W = SHAPE

    def halo(p):
        return _rings(p)[2:].sum()

    got = [halo(m.psf[2].evaluate(xx + x, yy + y, 1.0, x, y)) for x, y in ((W / 2, H / 2), (W / 6, H / 6))]
    want = [halo(_true_mean(xy, m.used[p], yy, xx)[..., 2]) for p in (4, 0)]
    assert got[0] - got[1] > 0.5 * (want[0] - want[1]) > 0


def test_psf_model_measures_noise_and_saturation(lattice_field):
    img, stars = lattice_field
    m = SC.psf_model(img, stars, grid=1, sat=NO_CLIP)
    assert np.allclose(m.noise, 1.0, rtol=0.05)
    assert m.sat.shape == (3,)
    assert SC.psf_model(img, stars, grid=1, sat=(1e4, 1e4, 1e4)).sat.tolist() == [1e4, 1e4, 1e4]


def test_hfr_of_a_gaussian():
    xy = S.lattice(SHAPE)
    flux = 10 ** np.random.default_rng(2).uniform(4.3, 5.0, len(xy))
    img = S.render(xy, flux, SHAPE, fwhm=4.0, halo=False)
    m = SC.psf_model(img, _stars(xy, flux), grid=1, sat=NO_CLIP)
    assert abs(m.hfr - 2.0) < 0.04


def test_psf_model_raises_with_too_few_isolated_stars(lattice_field):
    img, stars = lattice_field
    with pytest.raises(ValueError, match=r"\d+ usable stars for the PSF, need 30"):
        SC.psf_model(img, stars[:20], grid=3, stars_per_cell=30)


def test_psf_model_rejects_bad_grid(lattice_field):
    img, stars = lattice_field
    with pytest.raises(ValueError):
        SC.psf_model(img, stars, grid=0)


def _wcs(shape=(1000, 1000), scale=2.0, ra=60.0, dec=20.0):
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [ra, dec]
    w.wcs.crpix = [shape[1] / 2 + 0.5, shape[0] / 2 + 0.5]
    w.wcs.cdelt = [-scale / 3600, scale / 3600]
    return w


def test_gaia_stars_applies_proper_motion_from_the_cache(tmp_path):
    cache = tmp_path / "gaia.ecsv"
    Table(
        {
            "ra": [60.0, 60.0, 60.1, 75.0],
            "dec": [20.0, 20.01, 20.0, 20.0],
            "pmra": [0.0, 0.0, 0.0, 0.0],
            "pmdec": [0.0, 100.0, np.nan, 0.0],  # mas/yr; NaN = no proper motion in Gaia (2-parameter solution)
            "phot_g_mean_mag": [10.0, 11.0, 12.0, 9.0],
            "bp_rp": [0.8, 1.2, np.nan, 0.5],
            "phot_bp_rp_excess_factor": [1.2, 1.25, np.nan, 1.2],
        }
    ).write(cache)
    w = _wcs()
    s16 = SC.gaia_stars(w, (1000, 1000), g_max=13, epoch=2016.0, cache=cache)
    s26 = SC.gaia_stars(w, (1000, 1000), g_max=13, epoch=2026.0, cache=cache)
    assert len(s26) == 3  # the star 15 degrees away is off the frame
    assert set(s26.colnames) >= {"x", "y", "g", "bp_rp", "excess"}
    dy = s26["y"][1] - s16["y"][1]
    assert abs(dy - 0.5) < 0.01  # 100 mas/yr x 10 yr = 1 arcsec = 0.5 px north (+y here)
    assert abs(s26["x"][1] - s16["x"][1]) < 0.01
    assert abs(s26["y"][2] - s16["y"][2]) < 1e-6  # no proper motion: does not move
    assert abs(s26["x"][0] - 499.5) < 1e-6 and abs(s26["y"][0] - 499.5) < 1e-6


def test_gaia_stars_keeps_stars_just_off_the_edge_for_the_fit(tmp_path):
    cache = tmp_path / "gaia.ecsv"
    dec_edge = 20.0 + (500 + 20) * 2.0 / 3600  # 20 px beyond the top edge
    Table(
        {
            "ra": [60.0],
            "dec": [dec_edge],
            "pmra": [0.0],
            "pmdec": [0.0],
            "phot_g_mean_mag": [10.0],
            "bp_rp": [0.8],
            "phot_bp_rp_excess_factor": [1.2],
        }
    ).write(cache)
    s = SC.gaia_stars(_wcs(), (1000, 1000), g_max=13, epoch=2016.0, cache=cache)
    assert len(s) == 1 and s["y"][0] > 1000



def test_gaia_stars_refuses_a_cache_shallower_than_asked(tmp_path):
    """A cache fetched to G 12 cannot serve g_max 13: the fit would silently miss its faint stars."""
    cache = tmp_path / "gaia.ecsv"
    t = Table({"ra": [60.0], "dec": [20.0], "pmra": [0.0], "pmdec": [0.0], "phot_g_mean_mag": [10.0], "bp_rp": [0.8], "phot_bp_rp_excess_factor": [1.2]})
    t.meta["g_max"] = 12.0
    t.write(cache)
    assert len(SC.gaia_stars(_wcs(), (1000, 1000), g_max=12, epoch=2016.0, cache=cache)) == 1
    with pytest.raises(ValueError, match="G <= 12"):
        SC.gaia_stars(_wcs(), (1000, 1000), g_max=13, epoch=2016.0, cache=cache)


# --- star_fluxes -------------------------------------------------------------------------------------------------

PAIR_SHAPE = (300, 400)


def _pair_case(ratio, sep, fwhm=3.5, halo=True, seed=0):
    xy = np.array([[180.3, 150.6], [180.3 + sep, 150.6 + 0.4]])
    flux = np.array([[2e5, 2e5, 2e5], [2e5 / ratio] * 3]) * np.array([1.0, 1.0, 1.3])  # bluish
    img = S.render(xy, flux, PAIR_SHAPE, fwhm=fwhm, halo=halo, fixed_rad=0.0, seed=seed)
    return img, _stars(xy, flux[:, 1]), flux


@pytest.mark.parametrize("ratio", [1, 10, 100])
@pytest.mark.parametrize("sep", [3, 6, 10, 15])
def test_star_fluxes_separates_blended_pairs(ratio, sep):
    img, stars, flux = _pair_case(ratio, sep)
    f = SC.star_fluxes(img, stars, S.exact_model(), score_g_max=30)
    assert f.index.tolist() == [0, 1]
    assert np.all(np.abs(f.flux / flux - 1) < 0.02), (f.flux, flux)


@pytest.mark.parametrize("sep", [3, 6, 10])
def test_star_fluxes_tight_psf_without_halo(sep):
    img, stars, flux = _pair_case(10, sep, fwhm=2.0, halo=False)
    m = S.exact_model(fwhm=2.0, halo=False)
    f = SC.star_fluxes(img, stars, m, score_g_max=30)
    assert np.all(np.abs(f.flux / flux - 1) < 0.02), (f.flux, flux)
    assert np.all(f.r >= SC.R_MIN)


def test_star_fluxes_clipped_core_uses_the_wings():
    xy = np.array([[200.2, 150.7]])
    flux = np.array([1e6])
    peak = 1e6 * S.psf(0.2, 0.7, 0.0)[S.R_STAMP, S.R_STAMP, 1]
    img = S.render(xy, flux, PAIR_SHAPE, fixed_rad=0.0, clip=100 + 0.3 * peak)
    m = S.exact_model(sat=100 + 0.3 * peak)
    f = SC.star_fluxes(img, _stars(xy, flux), m, score_g_max=30, clip_grow=0)  # one frame: no stack smear
    assert f.clipped[0]
    assert np.all(np.abs(f.flux[0] / 1e6 - 1) < 0.02), f.flux


def test_star_fluxes_star_clipped_out_to_its_wings_is_nan():
    xy = np.array([[200.2, 150.7]])
    img = S.render(xy, np.array([1e9]), PAIR_SHAPE, fixed_rad=0.0, clip=150.0)
    f = SC.star_fluxes(img, _stars(xy, np.array([1e9])), S.exact_model(sat=150.0), score_g_max=30)
    assert f.clipped[0] and np.all(np.isnan(f.flux[0]))


def test_star_fluxes_needs_the_faint_stars_in_the_fit():
    """A star 2.5 mag fainter, 6 px away and below the scored depth: fitted (not scored) it leaves the bright star's
    flux right; left out of the fit (fit_depth=0) its light lands in the bright star's circle."""
    xy = np.array([[200.0, 150.0], [206.0, 150.0]])
    flux = np.array([1e5, 1e4])
    img = S.render(xy, flux, PAIR_SHAPE, fixed_rad=0.0)
    stars = _stars(xy, flux)
    g_bright = stars["g"][0]
    deep = SC.star_fluxes(img, stars, S.exact_model(), score_g_max=g_bright + 0.5, fit_depth=2.0)
    assert deep.index.tolist() == [0]
    assert np.all(np.abs(deep.flux[0] / 1e5 - 1) < 0.02)
    shallow = SC.star_fluxes(img, stars, S.exact_model(), score_g_max=g_bright + 0.5, fit_depth=0.0)
    assert np.any(np.abs(shallow.flux[0] / 1e5 - 1) > 0.02)


def test_star_fluxes_edge_stars():
    xy = np.array([[-5.0, 150.0], [3.0, 100.0], [200.0, 150.0]])
    flux = np.array([1e5, 1e5, 1e5])
    img = S.render(xy, flux, PAIR_SHAPE, fixed_rad=0.0)
    f = SC.star_fluxes(img, _stars(xy, flux), S.exact_model(), score_g_max=30)
    assert f.index.tolist() == [1, 2]  # the star centred off the frame is fitted but not returned
    assert abs(f.flux[1, 1] / 1e5 - 1) < 0.02


def test_star_fluxes_warns_when_the_catalogue_is_off():
    xy = S.lattice(PAIR_SHAPE, spacing=60, margin=30)
    flux = np.full(len(xy), 1e5)
    img = S.render(xy, flux, PAIR_SHAPE, fixed_rad=0.0)
    with pytest.warns(UserWarning, match="px off"):
        SC.star_fluxes(img, _stars(xy + [1.5, 0.0], flux), S.exact_model(), score_g_max=30)


def test_star_fluxes_circle_rule():
    xy = np.array([[100.0, 150.0], [112.0, 150.0], [300.0, 150.0], [300.0, 154.0]])
    flux = np.array([1e5, 1e5, 1e5, 1e3])  # the last is 5 mag fainter: not a neighbour for the circle
    img = S.render(xy, flux, PAIR_SHAPE, fixed_rad=0.0)
    m = S.exact_model()
    f = SC.star_fluxes(img, _stars(xy, flux), m, score_g_max=30, r_cap=9.0)
    assert f.r[:2].tolist() == [6.0, 6.0]  # half of 12 px
    assert f.r[2] == 9.0  # the 4 px neighbour is 5 mag fainter: capped
    assert SC.star_fluxes(img, _stars(xy, flux), m, score_g_max=30).r[2] > SC.R_MIN  # no fixed cap: its own light sets it


def test_star_fluxes_position_check_skips_stars_at_the_edge():
    xy = np.array([[2.0, 150.0], [397.5, 100.0], [200.0, 150.0], [100.0, 60.0], [300.0, 240.0], [60.0, 240.0], [340.0, 60.0]])
    flux = np.full(len(xy), 1e5)
    img = S.render(xy, flux, PAIR_SHAPE, fixed_rad=0.0)
    f = SC.star_fluxes(img, _stars(xy, flux), S.exact_model(), score_g_max=30)
    assert len(f.index) == 7


def test_psf_model_sparse_field_stacks_the_stars_it_has(lattice_field):
    img, stars = lattice_field
    m = SC.psf_model(img, stars[:60], grid=1, sat=NO_CLIP)  # fewer than STARS_PER_CELL, more than MIN_PSF_STARS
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


def test_shrink_matches_the_frozen_formula():
    """recipes m31_keeper/process.py:star_total_colour, shrink='noise', fixed 10 px aperture (317 pixels)."""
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


def test_shrink_keeps_nan():
    t = np.array([0.1, np.nan, 0.2] * 100)
    out = SC.shrink(t, np.full((300, 3), 1e5), np.full(300, 6.0), np.ones(3))
    assert np.isnan(out[1]) and np.isfinite(out[0])


# --- paint, apply ---------------------------------------------------------------------------------------------------

PAINT_SHAPE = (200, 200)


def _paint(xy, gflux, t, **kw):
    flux = np.c_[gflux, gflux, gflux].astype(float)
    return SC.paint(PAINT_SHAPE, np.asarray(xy, float), flux, np.asarray(t, float), S.exact_model(), **kw)


def test_paint_bright_star_paints_over_a_much_fainter_one_in_its_halo():
    tm = _paint([[100, 100], [112, 100]], [1e5, 500], [0.3, -0.4])  # 200x fainter, 12 px out, inside the halo
    owned = np.isfinite(tm)
    assert owned[100, 112]  # the faint star's pixel is painted ...
    assert np.all(tm[owned] == 0.3)  # ... with the bright star's colour: one colour, no patch


def test_paint_keeps_the_faint_star_with_paint_over_higher():
    tm = _paint([[100, 100], [112, 100]], [1e5, 500], [0.3, -0.4], paint_over=1000.0)
    assert tm[100, 112] == -0.4


def test_paint_stars_of_comparable_brightness_keep_their_own_colour():
    xy = [[100, 100], [108, 100], [100, 107], [106, 109]]  # a Trapezium: within 1.5 mag, 6-10 px apart
    t = [0.3, -0.2, 0.1, -0.5]
    tm = _paint(xy, [1e5, 5e4, 3e4, 2.5e4], t)
    assert [tm[y, x] for x, y in xy] == t


def test_paint_pair_at_ratio_3_has_two_colours():
    tm = _paint([[90, 100], [104, 100]], [3e4, 1e4], [0.4, -0.4])
    assert tm[100, 90] == 0.4 and tm[100, 104] == -0.4


def test_paint_no_star_no_paint_and_nan_colour_paints_white():
    tm = _paint([[50, 50], [150, 150]], [1e5, 1e5], [0.2, np.nan])
    assert np.isnan(tm[100, 10])  # far from every star
    assert tm[150, 150] == 0.0  # a star without a measured colour is painted white


def test_paint_rejects_bad_paint_over():
    with pytest.raises(ValueError):
        _paint([[50, 50]], [1e5], [0.1], paint_over=0.5)


def test_apply_keeps_luminance_and_t_zero_is_grey():
    rng = np.random.default_rng(3)
    rgb = rng.uniform(0, 1, (20, 20, 3)).astype(np.float32)
    tm = np.full((20, 20), np.nan)
    tm[5:15, 5:15] = 0.5
    tm[0:3, 0:3] = 0.0
    out = SC.apply(rgb, tm)
    assert np.allclose(out.mean(2)[5:15, 5:15], rgb.mean(2)[5:15, 5:15], rtol=1e-6)
    assert np.allclose(out[0:3, 0:3, 0], out[0:3, 0:3, 2]) and np.allclose(out[0:3, 0:3, 0], out[0:3, 0:3, 1])
    assert np.array_equal(out[18:, 18:], rgb[18:, 18:])  # unpainted pixels unchanged
    b_over_r = out[10, 10, 2] / out[10, 10, 0]
    assert b_over_r == pytest.approx(np.exp(0.5), rel=1e-6)


def test_paint_bright_star_owns_its_far_halo_when_the_psf_tail_is_unmeasured():
    """Real PSFs come from faint stars: past ~5 HFR their halo is below the noise and the stamp-edge sky makes it
    negative (DC, Phase B). The bright star must still own its glow there, not its faint neighbours or nobody."""
    import dataclasses

    from astropy.nddata import NDData
    from photutils.psf import GriddedPSFModel

    m = S.exact_model()
    d = np.array(m.psf[1].data)
    n = d.shape[-1]
    yy, xx = np.mgrid[:n, :n]
    rr = np.hypot(yy - n // 2, xx - n // 2) / m.psf[1].oversampling[0]
    d = d - d[0][(rr > 19.5) & (rr < 20.5)].mean()  # an over-subtracted sky: the halo is negative beyond 20 px
    g = GriddedPSFModel(NDData(d, meta={"grid_xypos": [(0.0, 0.0)], "oversampling": m.psf[1].oversampling[0]}))
    m = dataclasses.replace(m, psf=(m.psf[0], g, m.psf[2]))
    flux = np.c_[[1e6, 3e4]] * np.ones(3)
    tm = SC.paint(
        PAINT_SHAPE, np.array([[100.0, 100.0], [130.0, 100.0]]), flux, np.array([0.3, -0.4]), m, halo_sigma=1e-9, paint_over=100.0
    )
    assert tm[100, 70] == 0.3  # 30 px out on the far side: the bright star's glow
    assert tm[100, 130] == -0.4  # the neighbour (30x fainter) keeps its own core


def test_star_fluxes_circle_follows_the_star_own_light():
    """Default circle: as far out as the star's own modelled light stays above CIRCLE_SIGMA x sky noise (Phase B
    Task 4: beat or tied the best fixed circle on four of five fields)."""
    xy = np.array([[70.0, 150.0], [200.0, 150.0], [330.0, 150.0]])
    flux = np.array([3e1, 1e5, 1e7])
    img = S.render(xy, flux, PAIR_SHAPE, fixed_rad=0.0)
    m = S.exact_model(noise=1.0)
    r = SC.star_fluxes(img, _stars(xy, flux), m, score_g_max=30).r
    assert r[0] == SC.R_MIN  # too faint to be seen beyond the smallest circle
    assert SC.R_MIN < r[1] < r[2] <= m.radius
    loose = SC.star_fluxes(img, _stars(xy, flux), m, score_g_max=30, circle_sigma=1.0).r
    assert loose[1] > r[1]  # a lower threshold reaches further out


def test_paint_default_paints_over_stars_more_than_3_7_mag_fainter():
    tm = _paint([[100, 100], [110, 100]], [1e5, 2e3], [0.3, -0.4])  # 50x fainter (4.2 mag), 10 px out
    assert tm[100, 110] == 0.3
    tm = _paint([[100, 100], [110, 100]], [1e5, 5e3], [0.3, -0.4])  # 20x fainter (3.3 mag): keeps its own
    assert tm[100, 110] == -0.4


def test_star_fluxes_leaves_out_the_smeared_ring_round_clipped_pixels():
    """In a stack, pixels bordering a clipped core were clipped in some subs and are read low (Phase B: G9 stacks,
    clipped stars 0.1-0.5 mag faint vs Gaia while unclipped stars to 0.95 of the plateau were linear). clip_grow
    leaves that ring out of the fit."""
    from scipy import ndimage as ndi

    xy = np.array([[200.2, 150.7]])
    flux = np.array([1e6])
    sat = 100 + 0.6 * 1e6 * S.psf(0.2, 0.7, 0.0)[S.R_STAMP, S.R_STAMP, 1]
    img = S.render(xy, flux, PAIR_SHAPE, fixed_rad=0.0, clip=sat)
    clipped = (img >= sat).any(2)
    ring = ndi.binary_dilation(clipped, iterations=1) & ~clipped
    img[ring] *= 0.8  # the smeared ring reads low
    m = S.exact_model(sat=sat)
    kept = SC.star_fluxes(img, _stars(xy, flux), m, score_g_max=30, clip_grow=0).flux[0]
    grown = SC.star_fluxes(img, _stars(xy, flux), m, score_g_max=30, clip_grow=1).flux[0]
    assert np.all(kept / 1e6 < 0.97)  # the ring pulls the flux down
    assert np.all(np.abs(grown / 1e6 - 1) < 0.02), grown


# --- far halo measured on the bright stars ----------------------------------------------------------------------------

HALO_SHAPE = (700, 900)


def _halo_field(seed=5):
    """Faint PSF stars on a lattice plus 9 very bright stars, clipped, isolated, all with the centre PSF."""
    rng = np.random.default_rng(seed)
    faint = S.lattice(HALO_SHAPE, spacing=70, margin=60, seed=seed)
    bright = np.array([[x, y] for y in (170, 350, 530) for x in (180, 450, 720)], float) + rng.uniform(-3, 3, (9, 2))
    faint = faint[np.min(np.hypot(*(faint[:, None] - bright[None]).transpose(2, 0, 1)), 1) > 60]
    fl = np.r_[rng.uniform(2e4, 6e4, len(faint)), np.full(9, 3e7)]
    xy = np.r_[faint, bright]
    sat = 100 + 0.4 * 6e4 * S.psf(0, 0, 0)[S.R_STAMP, S.R_STAMP, 1] * 50  # clips the bright cores only
    img = S.render(xy, fl, HALO_SHAPE, fixed_rad=0.0, clip=sat, seed=seed)
    return img, _stars(xy, fl), sat


def _ring_means(p, R):
    yy, xx = np.mgrid[-S.R_STAMP : S.R_STAMP + 1, -S.R_STAMP : S.R_STAMP + 1]
    rr = np.hypot(yy, xx)
    return np.array([[p[(rr >= r) & (rr < r + 1), c].mean() for c in range(3)] for r in range(R)])


def test_psf_model_measures_the_far_halo_on_the_bright_stars():
    img, stars, sat = _halo_field()
    m = SC.psf_model(img, stars, grid=1, sat=np.full(3, sat), halo_radius=60)  # sky ring beyond the 45 px stars
    truth = _ring_means(S.psf(0, 0, 0), 46)
    for r in (15, 20, 25, 30):
        assert np.allclose(m.halo[r], truth[r], rtol=0.10), (r, m.halo[r], truth[r])


def test_render_uses_the_halo_beyond_halo_from():
    m = S.exact_model()
    out = SC._render(m, np.array([[100.0, 100.0]]), np.array([[1e6, 1e6, 1e6]]), (200, 200))
    truth = _ring_means(S.psf(0, 0, 0), 46)
    yy, xx = np.mgrid[:200, :200]
    rr = np.hypot(yy - 100, xx - 100)
    ring = (rr >= 30) & (rr < 31)
    assert np.allclose(out[ring].mean(0) / 1e6, truth[30], rtol=0.05)
    assert m.halo_from == SC.FIT_RADIUS


def test_star_fluxes_faint_star_in_a_bright_glow_keeps_its_colour():
    """A star 600x fainter, 25 px from a clipped bright star, against the same star far from it, both measured with the
    PSF and halo psf_model builds from the field: R, G, B agree within 2 % (Phase B: DC stars inside bright glows were
    19.9 % wrong side). Compared star to star: what the PSF estimate gets wrong for every star, white removes."""
    img, stars, sat = _halo_field()
    bx, by = np.asarray(stars["x"])[-1], np.asarray(stars["y"])[-1]
    xy = np.r_[np.c_[stars["x"], stars["y"]], [[bx + 25.0, by], [bx + 25.0, by + 135.0]]]
    fl = np.r_[10 ** ((25 - np.asarray(stars["g"])) / 2.5), 5e4, 5e4]
    img = S.render(xy, fl, HALO_SHAPE, fixed_rad=0.0, clip=sat, seed=5)
    st = _stars(xy, fl)
    m = SC.psf_model(img, st, grid=1, sat=np.full(3, sat), halo_radius=60)
    f = SC.star_fluxes(img, st, m, score_g_max=30, clip_grow=0)  # one frame: no stack smear
    near, far = (list(f.index).index(len(xy) - k) for k in (2, 1))
    assert np.all(np.abs(f.flux[near] / f.flux[far] - 1) < 0.02), f.flux[near] / f.flux[far]


def test_paint_reaches_as_far_as_the_halo_round_not_square():
    """The measured halo reaches past the PSF stamp: a bright star's painted area follows it, a disc, not the stamp's
    square (Task 7 DC sheet: a visible square round the brightest core star)."""
    from dataclasses import replace

    r = np.arange(121) + 0.5
    halo = np.repeat((1e-2 * np.maximum(r, 1) ** -3.0)[:, None], 3, 1)
    m = replace(S.exact_model(), halo=halo, halo_from=8.0)
    tm = SC.paint((300, 300), np.array([[150.0, 150.0]]), np.array([[1e9, 1e9, 1e9]]), np.array([0.4]), m)
    assert np.isfinite(tm[150, 150 + 60])  # 60 px out along the axis: past the 45 px stamp
    assert np.isfinite(tm[150 + 43, 150 + 43])  # 61 px out on the diagonal: as far as on the axis
    assert np.isnan(tm[150, 150 + 149])  # past the halo's end (120 px)


def test_apply_recolours_only_the_light_above_the_sky():
    """Sky left in the image (a pedestal, a background) keeps its own colour under a star's glow; only the star's light
    takes the star's colour, and luminance is kept."""
    sky = np.array([100.0, 90.0, 80.0], np.float32)
    img = np.tile(sky, (4, 4, 1)).astype(np.float32)
    img[1, 1] += 30.0  # a star pixel
    tm = np.full((4, 4), 0.5)
    out = SC.apply(img, tm, sky=sky)
    assert np.allclose(out[0, 0], sky)  # no star light: the sky is untouched
    assert np.isclose(out[1, 1].mean(), img[1, 1].mean())
    star = out[1, 1] - sky
    assert star[2] > star[0]  # the star's part is blue (t > 0)


def test_paint_over_reaches_only_the_psf_radius_where_paint_over_was_chosen():
    """A star 50x fainter keeps its own colour beyond the PSF stamp radius, even inside the bright star's far halo
    (Task 7, M33: red stars 60-80 px from a blue giant were painted blue once paint followed the halo out)."""
    from dataclasses import replace

    r = np.arange(121) + 0.5
    halo = np.repeat((1e-2 * np.maximum(r, 1) ** -3.0)[:, None], 3, 1)
    m = replace(S.exact_model(), halo=halo, halo_from=8.0)
    xy = np.array([[150.0, 150.0], [150.0 + 80, 150.0], [150.0 + 20, 150.0]])
    F = np.array([[1e9] * 3, [2e7] * 3, [2e7] * 3])
    tm = SC.paint((300, 300), xy, F, np.array([0.5, -0.6, -0.6]), m)
    assert np.isclose(tm[150, 230], -0.6)  # 80 px out, past the 45 px radius: its own colour
    assert np.isclose(tm[150, 170], 0.5)  # 20 px out: inside the bright star's glow, painted over
