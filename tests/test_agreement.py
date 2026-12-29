# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import cv2
import numpy as np
import pytest

from rawsky import agreement
from rawsky.agreement import Agreement, AgreementSettings

SMALL = {"scales_px": (4.0, 8.0, 16.0), "bin": 2, "reference_px": 8.0, "stride": 1}
"""Scales small enough for a test field to hold thousands of independent patches per band (a correlation from N
patches is uncertain by ~1/sqrt(N)); real stacks are 10x larger, which is what the default scales are for."""
ONE_LEVEL = AgreementSettings(level_edges=(1.0, 1e6), **SMALL)
"""Every pixel above the sky in one level bin: tests that are not about levels."""


def _rgb(lum, t, e=0.0):
    """Channels with mean `lum` and colour indices t = ln(B/R), e = 2 ln G - ln(RB)."""
    c = np.dstack([np.exp(-t / 2 - e / 6), np.exp(e / 3 + 0 * t), np.exp(t / 2 - e / 6)])
    return (lum[..., None] * c / c.mean(2, keepdims=True)).astype(np.float32)


@pytest.fixture
def stacks():
    """Two independent noisy copies of one coloured field, and the field without noise.

    level: brightness in noise sigmas (left third: empty sky); t_amp: amplitude of a random warm-blue pattern between `band` px
    (Gaussian sigmas); blob: brightness falls off from the centre (levels populated) instead of a flat field."""

    def make(shape=(768, 768), level=50.0, t_amp=0.0, band=(4.0, 8.0), noise=1.0, seed=0, blob=False):
        rng = np.random.default_rng(seed)
        h, w = shape
        if blob:
            yy, xx = np.mgrid[:h, :w]
            lum = level * np.exp(-((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / (2 * (min(h, w) / 5) ** 2))
        else:
            lum = np.full(shape, level)
            lum[:, : w // 3] = 0  # empty sky, where the sky level and noise are measured
        t = np.zeros(shape)
        if t_amp:
            white = rng.standard_normal(shape).astype(np.float32)
            p = cv2.GaussianBlur(white, (0, 0), band[0]) - cv2.GaussianBlur(white, (0, 0), band[1])
            t = t_amp * p / p.std()
        clean = _rgb(lum, t)
        a = clean + rng.normal(0, noise, clean.shape).astype(np.float32)
        b = clean + rng.normal(0, noise, clean.shape).astype(np.float32)
        return a, b, clean

    return make


def _field_mask(shape):
    """Masks the test field's sky edge. Its few faint pixels scatter 10-50x more than the field's, so in one wide
    level bin they outweigh it and leave a correlation of only ~100 independent patches (r +-0.3 by chance)."""
    m = np.ones(shape[:2], bool)
    m[:, shape[1] // 3 - 32: shape[1] // 3 + 64] = False
    return m


def _cells(ag):
    """Populated cells of both indices."""
    return np.isfinite(ag.r)


def test_identical_stacks_agree(stacks):
    a, _, _ = stacks(t_amp=0.2)
    ag = agreement.measure(a, a, settings=ONE_LEVEL)
    assert _cells(ag).any()
    assert np.allclose(ag.r[_cells(ag)], 1, atol=1e-6)


def test_independent_noise_disagrees(stacks):
    a, b, _ = stacks(level=30.0)
    ag = agreement.measure(a, b, _field_mask(a.shape), settings=ONE_LEVEL)
    assert _cells(ag).all()
    assert np.abs(ag.r).max() < 0.05


def test_share_matches_signal_over_signal_plus_noise(stacks):
    """r in each band = S^2 / (S^2 + N^2), with S the band's amplitude without noise and S^2 + N^2 with it.

    The sky edge is masked in both runs, so both judge the same pixels (the noise-free run's level edge sits lower)."""
    a, b, clean = stacks(level=20.0, t_amp=0.02)
    mask = _field_mask(a.shape)
    noisy = agreement.measure(a, b, mask, settings=ONE_LEVEL)
    trace = np.random.default_rng(9).normal(0, 1e-3, clean.shape).astype(np.float32)  # sky noise must exist
    signal = agreement.measure(clean + trace, clean + trace, mask, settings=ONE_LEVEL)
    expected = signal.amplitude[0] ** 2 / noisy.amplitude[0] ** 2
    assert np.abs(noisy.r[0] - expected).max() < 0.05
    assert np.nanmax(noisy.r[0]) > 0.3  # the test field has real signal in at least one band
    assert np.abs(noisy.r[1]).max() < 0.05  # no green-pink pattern was injected


def test_strong_sparse_colour_counts_in_full():
    """A few strongly coloured knots (star clouds, a dust lane) are the real signal, not outliers to drop: r stays
    S^2 / (S^2 + N^2) when the colour sits in rare, strong features."""
    rng = np.random.default_rng(4)
    h = w = 768
    lum = np.full((h, w), 20.0)
    lum[:, : w // 3] = 0
    t = np.zeros((h, w), np.float32)
    for y0, x0 in rng.integers((40, w // 3 + 40), (h - 40, w - 40), (60, 2)):
        cv2.circle(t, (int(x0), int(y0)), 6, 0.4, -1)
    t = cv2.GaussianBlur(t, (0, 0), 3)
    clean = _rgb(lum, t)
    a, b = (clean + rng.normal(0, 1, clean.shape).astype(np.float32) for _ in range(2))
    mask = _field_mask(a.shape)
    noisy = agreement.measure(a, b, mask, settings=ONE_LEVEL)
    trace = rng.normal(0, 1e-3, clean.shape).astype(np.float32)
    signal = agreement.measure(clean + trace, clean + trace, mask, settings=ONE_LEVEL)
    expected = signal.amplitude[0] ** 2 / noisy.amplitude[0] ** 2
    assert np.abs(noisy.r[0] - expected).max() < 0.05
    assert noisy.r[0].max() > 0.8


def test_reference_sets_the_levels(stacks):
    """A brightness map given as `reference` (e.g. a starless stack) decides each pixel's level."""
    a, b, _ = stacks(level=20.0, t_amp=0.02)
    s = AgreementSettings(level_edges=(1.0, 5.0, 1e6), **SMALL)
    ag = agreement.measure(a, b, settings=s)
    ref = np.full(a.shape[:2], 3.0 * ag.sky_noise, np.float32)  # every pixel in the first level
    one = agreement.measure(a, b, reference=ref, settings=s)
    assert np.isfinite(one.r[:, 0]).all() and np.isnan(one.r[:, 1]).all()
    with pytest.raises(ValueError):
        agreement.measure(a, b, reference=ref[:-2], settings=s)


def test_scale_and_balance_do_not_matter(stacks):
    """Another night 30 % dimmer and bluer (per-channel factors) measures the same agreement."""
    a, b, _ = stacks(level=20.0, t_amp=0.02)
    m = _field_mask(a.shape)
    base = agreement.measure(a, b, m, settings=ONE_LEVEL)
    other = agreement.measure(a, b * np.float32([0.7 * 0.9, 0.7, 0.7 * 1.1]), m, settings=ONE_LEVEL)
    assert np.abs(other.r - base.r).max() < 0.02


def test_pedestal_does_not_matter(stacks):
    """A sky pedestal per channel (Siril output) is measured and taken off."""
    a, b, _ = stacks(level=20.0, t_amp=0.02, blob=True)
    s = AgreementSettings(level_edges=(1.0, 5.0, 1e6), **SMALL)
    base = agreement.measure(a, b, settings=s)
    ped = agreement.measure(a + np.float32([3, 5, 4]), b + np.float32([6, 2, 1]), settings=s)
    ok = _cells(base) & _cells(ped)
    assert ok.sum() > 4
    assert np.abs(ped.r[ok] - base.r[ok]).max() < 0.03


def test_mask_holes_do_not_leak(stacks):
    """A frame with its right half masked measures what the left half alone does: no zeros pulled in."""
    a, b, _ = stacks(shape=(768, 1536), level=20.0, t_amp=0.02)
    mask = np.zeros(a.shape[:2], bool)
    mask[:, :768] = True
    half = agreement.measure(a, b, mask, settings=ONE_LEVEL)
    alone = agreement.measure(a[:, :768], b[:, :768], settings=ONE_LEVEL)
    assert np.abs(half.r - alone.r).max() < 0.02


def test_thin_cells_have_no_correlation(stacks):
    """A cell's independent patches = its area / (pi scale^2) at the band's finer scale; below `min_patches` it has
    no correlation, however many pixels it holds."""
    a, b, _ = stacks(level=20.0, blob=True)
    s = AgreementSettings(level_edges=(1.0, 5.0, 1e3, 1e6), min_patches=400, **SMALL)
    ag = agreement.measure(a, b, settings=s)
    sc = np.asarray(s.scales_px)
    assert np.allclose(ag.patches[0, 1:] / ag.patches[0, :-1], (sc[:-2] / sc[1:-1]) ** 2)
    thin = ag.patches < s.min_patches
    assert thin.any() and (~thin).any()
    assert np.isnan(ag.r[:, thin]).all() and np.isfinite(ag.r[:, ~thin]).all()
    assert (ag.real_share()[:, thin] == 0).all()


def test_default_bins_follow_the_target(stacks):
    """Without level_edges: bins 2x wide from 4 sky sigmas, up to the target's brightest pixels; a fainter target
    gets fewer bins."""
    bins = []
    for level in (20.0, 400.0):
        a, b, _ = stacks(level=level, blob=True)
        ag = agreement.measure(a, b, settings=AgreementSettings(**SMALL))
        e = ag.level_edges_flux / ag.sky_noise
        assert e[0] == pytest.approx(agreement.LEVEL_FLOOR_SIGMA)
        assert np.allclose(e[1:-1] / e[:-2], agreement.LEVEL_STEP)  # the top bin may be merged wider
        assert np.log(e[-1] / e[-2]) / np.log(agreement.LEVEL_STEP) == pytest.approx(round(np.log(e[-1] / e[-2]) / np.log(agreement.LEVEL_STEP)))
        assert ag.n[0, -1].max() > 0  # the top bin holds the brightest pixels
        bins.append(len(e) - 1)
    assert bins[0] < bins[1]


def test_dark_and_negative_channels_stay_finite(stacks):
    """Sky-subtracted pixels at or below zero are floored: no inf or NaN anywhere."""
    a, b, _ = stacks(level=3.0, blob=True)
    a[:100] -= 8.0  # well below zero, but noisy: negative, not clipped
    ag = agreement.measure(a, b, settings=AgreementSettings(level_edges=(0.5, 1e6), **SMALL))
    assert np.isfinite(ag.amplitude[_cells(ag)]).all()
    assert not np.isinf(ag.r).any()


def test_odd_shape_and_nan_pixels(stacks):
    a, b, _ = stacks(shape=(771, 769), level=20.0, t_amp=0.02)
    a[200:240, 300:340] = np.nan
    ag = agreement.measure(a, b, settings=ONE_LEVEL)
    assert _cells(ag).all() and np.isfinite(ag.r).all()


def test_share_is_spearman_brown_clipped():
    s = AgreementSettings(level_edges=(1.0, 2.0), scales_px=(8.0, 16.0))
    r = np.array([[[0.5]], [[-0.2]]])
    ag = Agreement(r=r, amplitude=np.ones_like(r), n=np.full(r.shape, 500), patches=np.full((1, 1), 1e3),
                   level_edges_flux=np.array([1.0, 2.0]),
                   sky=np.zeros(3), sky_noise=1.0, settings=s)
    assert ag.real_share()[0, 0, 0] == pytest.approx(2 * 0.5 / 1.5)
    assert ag.real_share()[1, 0, 0] == 0


def test_table_has_one_row_per_cell(stacks):
    a, b, _ = stacks(level=20.0, blob=True)
    s = AgreementSettings(level_edges=(1.0, 5.0, 1e6))
    ag = agreement.measure(a, b, settings=s)
    rows = ag.table()
    n_bands = len(s.scales_px) - 1
    assert len(rows) == 2 * 2 * n_bands
    first = rows[0]
    assert (first.index, first.level_lo, first.level_hi, first.scale_lo, first.scale_hi) == ("t", 1.0, 5.0, 8.0, 16.0)
    assert first.share == ag.real_share()[0, 0, 0]


@pytest.mark.parametrize(
    "bad",
    [
        {"scales_px": (8.0,)},
        {"scales_px": (16.0, 8.0)},
        {"scales_px": (0.0, 8.0)},
        {"bin": 0},
        {"bin": 4.0},
        {"stride": 1.5},
        {"level_edges": (5.0,)},
        {"level_edges": (5.0, 2.0)},
        {"level_edges": (0.0, 5.0)},
        {"floor_sigma": -1.0},
        {"stride": 0},
        {"min_patches": 0.0},
        {"min_weight": 1.5},
        {"sky_quantile": 0.0},
        {"reference_px": 0.0},
        {"fine_share": 1.5},
    ],
)
def test_impossible_settings_raise(bad):
    with pytest.raises(ValueError):
        AgreementSettings(**bad)


def test_noise_free_stacks_are_refused():
    """Levels are in sky-noise units: a stack without sky noise has no unit, and is refused, not measured as NaN."""
    flat = np.full((256, 256, 3), 5.0, np.float32)
    flat[:2, :2] = 4.0  # a few darker pixels: the minimum is not piled up, so this is not black clipping
    with pytest.raises(ValueError, match="no sky noise"):
        agreement.measure(flat, flat)


def test_stacks_must_match(stacks):
    a, b, _ = stacks()
    with pytest.raises(ValueError):
        agreement.measure(a, b[:-8])
    with pytest.raises(ValueError):
        agreement.measure(a[..., 0], b[..., 0])


# weighted_colour


def _agreement(share, settings, edges_flux, sky_noise=1.0):
    """An Agreement with the given real shares (index, level, band): r from share = 2r / (1 + r)."""
    share = np.asarray(share, float)
    r = share / (2 - share)
    return Agreement(r=r, amplitude=np.ones_like(r), n=np.full(r.shape, 10**6), patches=np.full(r.shape[1:], 1e6),
                     level_edges_flux=np.asarray(edges_flux),
                     sky=np.zeros(3), sky_noise=sky_noise, settings=settings)


def _t(img):
    return np.log(img[..., 2] / img[..., 0])


def test_luminance_is_kept(stacks):
    a, b, _ = stacks(level=20.0, t_amp=0.05)
    ag = agreement.measure(a, b, settings=ONE_LEVEL)
    out = agreement.weighted_colour(a, ag)
    assert out.shape == a.shape
    bright = a.mean(2) > 5
    assert np.allclose(out.mean(2)[bright], a.mean(2)[bright], rtol=1e-5)


def test_all_shares_one_with_fine_colour_returns_the_input(stacks):
    a, _, _ = stacks(level=20.0, t_amp=0.05)
    s = AgreementSettings(level_edges=(1.0, 1e6), fine_share=1.0, **SMALL)
    ag = _agreement(np.ones((2, 1, 2)), s, [1.0, 1e6])
    out = agreement.weighted_colour(a, ag)
    above = (a > 5).all(2)
    assert np.allclose(out[above], a[above], rtol=1e-4)


def test_colour_never_gains_structure(stacks):
    """Whatever the shares, no band of the output has more colour structure than the input's."""
    a, _, _ = stacks(level=20.0, t_amp=0.05, blob=True)
    s = AgreementSettings(level_edges=(1.0, 5.0, 1e6), **SMALL)
    ag = _agreement([[[0.9, 0.3], [0.5, 1.0]], [[0.0, 0.7], [1.0, 0.2]]], s, np.array([1.0, 5.0, 1e6]) * 0.3,
                    sky_noise=0.3)
    out = agreement.weighted_colour(a, ag)
    m = np.ones(a.shape[:2], bool)
    before = agreement.measure(a, a, m, settings=s).amplitude
    after = agreement.measure(out, out, m, settings=s).amplitude
    ok = np.isfinite(before)
    assert (after[ok] <= before[ok] * 1.01 + 1e-6).all()


def test_zero_shares_keep_only_the_base_colour(stacks):
    """Shares 0 and no fine colour: the output's colour is the input's colour at the base scale, nothing finer."""
    a, _, _ = stacks(level=20.0, t_amp=0.05)
    s = AgreementSettings(level_edges=(1.0, 1e6), **SMALL)
    out = agreement.weighted_colour(a, _agreement(np.zeros((2, 1, 2)), s, [1.0, 1e6]))
    h, w = (a.shape[0] // 2) * 2, (a.shape[1] // 2) * 2
    ab, mb = agreement._binned(a, np.ones(a.shape[:2], bool), 2)
    planes, _ = agreement._sky(ab, mb, s)
    base = agreement._indices(agreement._blur(ab - agreement._plane(planes, *mb.shape), np.ones(mb.shape, np.float32), 8.0)[0],
                              s.floor_sigma)
    up = cv2.resize(base[0].astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    above = (a[:h, :w] > 5).all(2)
    o = out[:h, :w][above]
    sky = agreement._plane(planes, h, w, 2)[above]
    out_t = np.log((o[:, 2] - sky[:, 2]) / (o[:, 0] - sky[:, 0]))
    assert np.median(np.abs(out_t - up[above])) < 1e-3


def test_masked_and_nan_pixels_keep_the_input(stacks):
    a, b, _ = stacks(shape=(771, 769), level=20.0, t_amp=0.05)
    a[100:120, 600:640] = np.nan
    mask = np.ones(a.shape[:2], bool)
    mask[400:450, 400:450] = False
    ag = agreement.measure(a, b, settings=ONE_LEVEL)
    out = agreement.weighted_colour(a, ag, mask)
    assert out.shape == a.shape
    assert np.isnan(out[100:120, 600:640]).all()
    assert np.array_equal(out[400:450, 400:450], a[400:450, 400:450])
    assert np.isfinite(out[~np.isnan(a).any(2)]).all()


@pytest.mark.slow
def test_frozen_rule(stacks):
    """The rule the M31 three-night final was made with: t = T(base) + sum_j w_j (T_j - T_j+1), weights interpolated
    in log brightness between level centres, here worked out independently with plain OpenCV on a noise-free galaxy."""
    lev = np.array([1.1, 2.5, 6.3, 25.0])
    real = np.array([[0.33, 0.53, 0.68, 0.84], [0.58, 0.78, 0.89, 0.95], [0.77, 0.93, 0.98, 0.99],
                     [0.80, 0.92, 0.96, 0.97]])
    yy, xx = np.mgrid[:2048, :2048]
    lum = 60 * np.exp(-((xx - 1024) ** 2 + (yy - 1024) ** 2) / (2 * 400.0**2))
    rng = np.random.default_rng(3)
    t = sum(0.1 * cv2.GaussianBlur(rng.standard_normal(lum.shape).astype(np.float32), (0, 0), q) * q
            for q in (6.0, 12.0, 24.0, 48.0))
    img = _rgb(lum, t)
    e1 = np.sqrt(lev[:-1] * lev[1:])
    edges = np.r_[lev[0] ** 2 / e1[0], e1, lev[-1] ** 2 / e1[-1]]  # bins whose geometric centres are lev
    s = AgreementSettings(level_edges=tuple(edges), reference_px=24.0, floor_sigma=1.0)
    share = np.stack([real, np.zeros_like(real)])
    out = agreement.weighted_colour(img, _agreement(share, s, edges, sky_noise=0.05))

    q = cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA)
    g = lambda x, sg: cv2.GaussianBlur(x, (0, 0), sg)
    big_t = [np.log(np.maximum(g(q, sg), 0.05)[..., 2] / np.maximum(g(q, sg), 0.05)[..., 0]) for sg in (2, 4, 8, 16, 40)]
    ll = np.log(np.maximum(g(q.mean(2), 6), 0.05))
    frozen = big_t[4].copy()
    for j in range(4):
        frozen += np.interp(ll, np.log(lev), real[:, j]) * (big_t[j] - big_t[j + 1])
    frozen = cv2.resize(frozen.astype(np.float32), (2048, 2048), interpolation=cv2.INTER_CUBIC)
    inner = (np.hypot(xx - 1024, yy - 1024) < 500) & (lum > 3)  # away from the frame edge (borders differ)
    assert np.median(np.abs(_t(out) - frozen)[inner]) < 0.01


def test_weighted_colour_needs_rgb(stacks):
    a, b, _ = stacks()
    with pytest.raises(ValueError):
        agreement.weighted_colour(a[..., 0], agreement.measure(a, b, settings=ONE_LEVEL))


def test_shared_sky_colour_gradient_is_not_real(stacks):
    """A colour gradient left in both stacks is sky, not target colour: independent noise must still disagree."""
    a, b, _ = stacks(level=30.0)
    ramp = np.linspace(0, 1, a.shape[1], dtype=np.float32)[None, :]
    for x in (a, b):
        x[..., 0] += 5 * ramp
        x[..., 2] += 5 * (1 - ramp)
    ag = agreement.measure(a, b, _field_mask(a.shape), settings=ONE_LEVEL)
    assert _cells(ag).all()
    assert np.abs(ag.r).max() < 0.05


def test_image_on_another_flux_scale_is_refused(stacks):
    a, b, _ = stacks(level=30.0, t_amp=0.1)
    ag = agreement.measure(a, b, settings=ONE_LEVEL)
    agreement.weighted_colour((a + b) / 2, ag)  # the stacks' own scale is fine
    with pytest.raises(ValueError, match="flux scale"):
        agreement.weighted_colour((a + b) / 2 / 1000, ag)  # e.g. a 0-1 export


def test_integer_mask_works_like_bool(stacks):
    a, b, _ = stacks(level=30.0, t_amp=0.1)
    mask = _field_mask(a.shape)
    ag = agreement.measure(a, b, mask.astype(np.uint8), settings=ONE_LEVEL)
    assert np.array_equal(ag.n, agreement.measure(a, b, mask, settings=ONE_LEVEL).n)
    img = (a + b) / 2
    assert np.array_equal(agreement.weighted_colour(img, ag, mask.astype(np.uint8)), agreement.weighted_colour(img, ag, mask))


def test_mask_must_match_the_image(stacks):
    a, b, _ = stacks(level=30.0)
    with pytest.raises(ValueError, match="mask"):
        agreement.measure(a, b, np.ones(a.shape[1], bool), settings=ONE_LEVEL)
    ag = agreement.measure(a, b, settings=ONE_LEVEL)
    with pytest.raises(ValueError, match="mask"):
        agreement.weighted_colour(a, ag, np.ones(a.shape[1], bool))


def test_unmeasured_cells_take_the_nearest_measured_share(stacks):
    """A cell without a correlation (too thin, or empty) borrows the share of the nearest measured level: it does
    not throw that band's colour away (share 0) at brightnesses no cell measured."""
    a, _, _ = stacks(level=20.0, t_amp=0.05, blob=True)
    s = AgreementSettings(level_edges=(1.0, 5.0, 1e6), **SMALL)
    edges = np.array([1.0, 5.0, 1e6]) * 0.3
    gap = _agreement([[[0.5, 0.5], [np.nan, np.nan]], [[0.5, 0.5], [np.nan, np.nan]]], s, edges, sky_noise=0.3)
    filled = _agreement(np.full((2, 2, 2), 0.5), s, edges, sky_noise=0.3)
    assert np.array_equal(agreement.weighted_colour(a, gap), agreement.weighted_colour(a, filled))


def test_band_measured_nowhere_counts_as_not_real(stacks):
    a, _, _ = stacks(level=20.0, t_amp=0.05)
    s = AgreementSettings(level_edges=(1.0, 1e6), **SMALL)
    none = _agreement(np.full((2, 1, 2), np.nan), s, [1.0, 1e6])
    zero = _agreement(np.zeros((2, 1, 2)), s, [1.0, 1e6])
    assert np.array_equal(agreement.weighted_colour(a, none), agreement.weighted_colour(a, zero))


def test_default_top_bin_is_measurable(stacks):
    """A few pixels far brighter than the rest do not get bins of their own that nothing can measure: the bright end
    is merged until the finest band of the top bin has enough patches, and the top bin still holds them."""
    a, b, clean = stacks(level=400.0, blob=True)
    for x in (a, b, clean):
        x[380:384, 380:384] += 20000.0
    ag = agreement.measure(a, b, reference=clean.mean(2), settings=AgreementSettings(**SMALL))  # levels known exactly
    assert ag.patches[-1, 0] >= ag.settings.min_patches
    assert np.isfinite(ag.r[:, -1, 0]).all()
    assert ag.level_edges_flux[-1] > clean.mean(2).max()


def _core(level=400.0):
    """A bright coloured blob whose core is clipped in both stacks at `clip` (flat, as a saturated stack is)."""
    rng = np.random.default_rng(3)
    h = w = 768
    yy, xx = np.mgrid[:h, :w]
    lum = level * np.exp(-((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / (2 * 120.0**2))
    white = rng.standard_normal((h, w)).astype(np.float32)
    t = 0.2 * (cv2.GaussianBlur(white, (0, 0), 4) - cv2.GaussianBlur(white, (0, 0), 8)) / 0.02
    clean = _rgb(lum, np.clip(t, -1, 1))
    a, b = (clean + rng.normal(0, 1, clean.shape).astype(np.float32) for _ in range(2))
    return a, b, 0.5 * level


def test_saturation_level_masks_the_clipped_core():
    """Pixels at or above the saturation level are left out: clipped or not, the result is the same."""
    a, b, clip = _core()
    s = AgreementSettings(**SMALL)
    raw = agreement.measure(a, b, saturation=clip, settings=s)
    clipped = agreement.measure(np.minimum(a, clip), np.minimum(b, clip), saturation=clip, settings=s)
    assert raw.saturated > 0.01
    assert np.allclose(clipped.r, raw.r, equal_nan=True, atol=1e-6)


def test_a_masked_clipped_core_is_still_grown():
    """Masking a clipped core (as star masks do) does not unclip its edge: the grown edge outside the mask is left
    out too."""
    a, b, clip = _core()
    mask = ~((a >= clip) | (b >= clip)).any(2)
    ag = agreement.measure(a, b, mask, saturation=clip, settings=AgreementSettings(**SMALL))
    assert ag.saturated > 0.001


def test_without_a_saturation_level_nothing_is_left_out():
    """A stack alone does not show where it clipped (flat-field division spreads the clip level), so nothing is
    guessed: without a level, no pixel is left out as saturated."""
    a, b, clip = _core()
    ag = agreement.measure(np.minimum(a, clip), np.minimum(b, clip), settings=AgreementSettings(**SMALL))
    assert ag.saturated == 0.0


def test_sky_clipped_at_black_is_refused(stacks):
    """A stack clipped at zero after its sky was taken off has no sky noise to measure levels in: refused."""
    a, b, _ = stacks(level=30.0)
    with pytest.raises(ValueError, match="black"):
        agreement.measure(np.maximum(a, 0), np.maximum(b, 0), settings=ONE_LEVEL)


def test_all_zero_pixels_are_missing(stacks):
    """(0, 0, 0) means no data (Siril, and stackers' uncovered canvas): a zero border changes nothing."""
    a, b, _ = stacks(level=30.0, t_amp=0.1)
    pad = lambda x: np.pad(x + 10.0, ((0, 0), (0, 96), (0, 0)))  # a pedestal, so no real pixel is (0, 0, 0)
    ag = agreement.measure(pad(a), pad(b), settings=ONE_LEVEL)
    assert np.allclose(ag.r, agreement.measure(a + 10.0, b + 10.0, settings=ONE_LEVEL).r, atol=0.02)


def test_floored_channels_keep_the_input(stacks):
    """Where a channel is at the log floor its colour was not measured: weighted_colour leaves the pixel alone."""
    a, b, _ = stacks(level=30.0, t_amp=0.1)
    ag = agreement.measure(a, b, settings=ONE_LEVEL)
    img = ((a + b) / 2).copy()
    img[300:400, 400:500, 2] = -5.0  # no blue left in this patch
    out = agreement.weighted_colour(img, ag)
    assert np.array_equal(out[320:380, 420:480], img[320:380, 420:480])



def test_faint_outskirts_are_rebuilt_not_left_noisy():
    """Faint pixels are noisy one by one (many at or below the floor at full resolution) but their colour is measured
    at their blurred brightness: they are rebuilt like the rest, not left as a patchwork of input colour."""
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[:768, :768]
    lum = 20 * np.exp(-((xx - 384) ** 2 + (yy - 384) ** 2) / (2 * 100**2))  # corners empty: the sky is measured there
    clean = np.dstack([lum * 0.8, lum, lum * 1.2]).astype(np.float32) + 5
    a = clean + rng.normal(0, 1, clean.shape).astype(np.float32)
    b = clean + rng.normal(0, 1, clean.shape).astype(np.float32)
    ag = agreement.measure(a, b, settings=AgreementSettings(**{**SMALL, "scales_px": (4.0, 8.0, 16.0)}))
    img = (a + b) / 2
    out = agreement.weighted_colour(img, ag)
    level = lum / ag.sky_noise
    for lo, hi in ((1, 4), (4, 8)):
        sel = (level >= lo) & (level < hi)
        assert (out[sel] == img[sel]).all(1).mean() < 0.05, (lo, hi)
        noise = lambda x, sel=sel: ((x[..., 2] - x[..., 0]) - (clean[..., 2] - clean[..., 0]))[sel].std()
        assert noise(out) < 0.7 * noise(img), (lo, hi)  # colour noise taken out


def test_dark_pixels_carry_no_more_colour_than_their_brightness(stacks):
    """A dark hole in a bright coloured field (a star removed, a noise dip): the rebuilt colour is scaled to each
    pixel's own brightness, so no channel swings further than that brightness, and pixels at or below zero are grey.
    Colour taken at the surroundings' brightness instead turned such pixels strongly blue in an M31 render."""
    a, b, _ = stacks(level=30.0, t_amp=0.3)
    ag = agreement.measure(a, b, settings=ONE_LEVEL)
    img = ((a + b) / 2).copy()
    rng = np.random.default_rng(3)
    img[300:310, 400:410] = rng.uniform(-1.0, 0.5, (10, 10, 1))  # grey dips, some below the sky
    out = agreement.weighted_colour(img, ag)
    sky = img[:, :200].mean((0, 1))  # the test field's sky (left third); weighted_colour's own plane is ~0.015 off
    hole = out[300:310, 400:410] - sky
    lum = hole.mean(2)
    spread = hole.max(2) - hole.min(2)
    assert np.allclose(lum, (img[300:310, 400:410] - sky).mean(2), atol=0.05)  # brightness kept
    assert np.all(spread[lum <= 0] < 0.05)  # the field's colour swings by ~9 here
    assert np.all(spread <= 3 * np.maximum(lum, 0) + 0.05)


def test_no_cell_measured_on_fewer_patches_than_the_scatter_allows(stacks):
    """A correlation over n independent patches scatters by ~1/sqrt(n - 3) (checked: on two stacks sharing nothing the
    scatter is 0.6-1.3x that, patches taken as n). A cell whose scatter would exceed MAX_R_SCATTER is not measured."""
    a, b, _ = stacks(shape=(192, 192), level=400.0, blob=True)
    ag = agreement.measure(a, b, settings=AgreementSettings(**SMALL))
    need = 1 / agreement.MAX_R_SCATTER**2 + 3
    assert ((ag.patches >= 10) & (ag.patches < need)).any()  # the field has cells the old limit of 10 measured
    assert (ag.patches[np.isfinite(ag.r).any(0)] >= need).all()


def test_scatter_shows_each_cells_uncertainty(stacks):
    """scatter = 1 / sqrt(patches - 3): what a user lowering min_patches for a small target accepts per cell."""
    a, b, _ = stacks(shape=(192, 192), level=400.0, blob=True)
    ag = agreement.measure(a, b, settings=AgreementSettings(**SMALL, min_patches=4))
    big = ag.patches > 3
    assert np.allclose(ag.scatter[big], 1 / np.sqrt(ag.patches[big] - 3))
    assert np.isinf(ag.scatter[~big]).all()
    assert (ag.scatter[np.isfinite(ag.r).any(0)] <= 1.0).all()
