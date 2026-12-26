# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import cv2
import numpy as np
import pytest

from rawsky import hdr


def toy_merge():
    """160x200, saturation 1000: long layer clipped in the core, short not; the short one has a zero border of 6 rows and 4 columns."""
    r = np.random.default_rng(0)
    y, x = np.mgrid[:160, :200].astype(np.float32)
    d2 = (x - 110) ** 2 + (y - 80) ** 2
    t = 6000 * np.exp(-d2 / (2 * 8**2)) + 400 * np.exp(-d2 / (2 * 40**2)) + 20
    t = t[..., None] * np.float32([0.8, 1, 0.6])
    long = np.minimum(t + r.normal(0, 1, t.shape), 1000).astype(np.float32)
    short = (t / 12 + 0.5 + r.normal(0, 0.05, t.shape)).astype(np.float32)
    short[:6] = 0
    short[:, :4] = 0
    return short, long


def toy_truth():
    y, x = np.mgrid[:160, :200].astype(np.float32)
    d2 = (x - 110) ** 2 + (y - 80) ** 2
    t = 6000 * np.exp(-d2 / (2 * 8**2)) + 400 * np.exp(-d2 / (2 * 40**2)) + 20
    return t[..., None] * np.float32([0.8, 1, 0.6])


def test_valid_ramp_selftest():
    sat = 1000.0
    truth = np.zeros((80, 80, 3), np.float32)
    truth[35:45, 35:45] = 5000  # bright core, 5x saturation in "long"
    long = np.minimum(truth, sat)
    wl = hdr.valid_ramp(long, sat)
    clipped = (long.max(2) >= sat).astype(np.uint8)
    halo = cv2.distanceTransform(1 - clipped, cv2.DIST_L2, 5) <= 3  # clipped + 3 px partial-clip halo (round)
    assert wl[halo].max() < 2e-3 and wl[2, 2] > 0.999


def test_valid_ramp_toy():
    _, long = toy_merge()
    r = hdr.valid_ramp(long, 1000.0)
    assert r.sum(dtype=np.float64) == pytest.approx(29555.07180409491, rel=1e-6)
    px = {(80, 60): 1.0, (80, 80): 0.8992757797241211, (80, 84): 0.12241140007972717, (80, 88): 0.0001349918165942654,
          (80, 92): 0.0, (80, 110): 0.0, (80, 135): 0.038069676607847214, (80, 140): 0.901901125907898}
    for k, v in px.items():
        assert r[k] == pytest.approx(v, rel=1e-5, abs=1e-9), k


def test_valid_ramp_per_channel():
    _, long = toy_merge()
    r = hdr.valid_ramp(long, np.float32([900, 1000, 500]))
    assert r.sum(dtype=np.float64) == pytest.approx(29289.970561473652, rel=1e-6)
    px = {(80, 60): 1.0, (80, 80): 0.6502265334129333, (80, 84): 0.02101322077214718, (80, 88): 6.8285177512450446e-09,
          (80, 92): 0.0, (80, 110): 0.0, (80, 135): 0.0037940875627100468, (80, 140): 0.6466498970985413}
    for k, v in px.items():
        assert r[k] == pytest.approx(v, rel=1e-5, abs=1e-9), k


def test_cascade_selftest():
    sat = 1000.0
    truth = np.zeros((80, 80, 3), np.float32)
    truth[35:45, 35:45] = 5000  # bright core, 5x saturation in "long"
    long = np.minimum(truth, sat)
    short = np.minimum(truth / 10, sat)  # short = 1/10 exposure, unclipped
    wl = hdr.valid_ramp(long, sat)
    out = hdr.cascade([(short * 10, None), (long, wl)])
    assert np.abs(out[35:45, 35:45, 1] - 5000).max() < 5 and abs(out[2, 2, 1]) < 1e-3


def toy_fit():
    """200x200: short = nebula + noise; long = 13.2 * short - 7.5 + noise + 60 stars that only the long layer has."""
    r = np.random.default_rng(0)
    y, x = np.mgrid[:200, :200].astype(np.float32)
    neb = 60 * np.exp(-((x - 100) ** 2 + (y - 90) ** 2) / (2 * 25**2)) + 2
    short = np.repeat(neb[..., None], 3, 2) + r.normal(0, 0.02, (200, 200, 3))
    long = 13.2 * short - 7.5 + r.normal(0, 1, (200, 200, 3))
    for sy, sx in r.integers(5, 195, (60, 2)):
        long[sy - 1 : sy + 2, sx - 1 : sx + 2] += 300
    return short.astype(np.float32), long.astype(np.float32), np.ones((200, 200), np.float32)


def test_fit_scale_toy():
    s, lg, w = toy_fit()
    a, b, n = hdr.fit_scale(s, lg, w, w)
    assert a == pytest.approx(13.2, rel=0.005) and b == pytest.approx(-7.5, abs=0.5)
    assert n > 300


def toy_sparse(noise=3.0):
    """400x400 star field, truth = sky 5 + 150 stars; long = truth + noise 1; short = truth / 12 + noise `noise` / 12.
    Few bright pixels and a noisy short layer: the case that biased the old fit (regressed on the noisy layer)."""
    r = np.random.default_rng(1)
    y, x = np.mgrid[:400, :400].astype(np.float32)
    t = np.full((400, 400), 5, np.float32)
    for sy, sx, f in zip(*r.integers(10, 390, (2, 150)), r.uniform(50, 800, 150)):
        t += f * np.exp(-((x - sx) ** 2 + (y - sy) ** 2) / (2 * 1.5**2))
    t = np.repeat(t[..., None], 3, 2)
    long = (t + r.normal(0, 1, t.shape)).astype(np.float32)
    short = ((t + r.normal(0, noise, t.shape)) / 12).astype(np.float32)
    return short, long, np.ones((400, 400), np.float32)


@pytest.mark.parametrize("noise", [1.0, 3.0, 10.0])
def test_fit_scale_is_unbiased_with_a_noisy_short_layer(noise):
    s, lg, w = toy_sparse(noise)
    a, b, _ = hdr.fit_scale(s, lg, w, w)
    # what the merge uses: the line over the range it fills (b ~ +1 comes from the long layer's own noise, which the
    # brightness cut selects on; it is 0.1 % of the fill range and makes up for a 0.3 % lower slope)
    v = np.float64([100, 1000, 5000]) / 12
    np.testing.assert_allclose(a * v + b, 12 * v, rtol=0.01)


def toy_cover():
    """80x100, L-shaped: one rectangle with its top-right corner missing."""
    c = np.zeros((80, 100), bool)
    c[5:75, 8:90] = True
    c[5:15, 70:90] = False
    return c


def test_window_l_shape():
    assert hdr.window(toy_cover()) == (slice(15, 75), slice(8, 90))


@pytest.fixture
def toy_layers():
    """The toy scene as two HDR layers, (image, exposure s, minimum): 2.5 s with minimum 2, 30 s with minimum 10."""
    s, lg = toy_merge()
    return [(s, 2.5, 2.0), (lg, 30.0, 10.0)]


def test_merge_toy(toy_layers):
    layers = toy_layers
    out, src, fits = hdr.merge(layers, 1000.0)
    assert out.shape == (160, 200, 3) and src.shape == (160, 200)
    # the zero border of the short layer makes the default cover False there
    cover = (layers[0][0] != 0).all(2) & (layers[1][0] != 0).all(2)
    assert cover.sum() == 30184
    assert hdr.window(cover) == (slice(6, 160), slice(4, 200))
    # long = 12 * short - 6 (the short layer has +0.5 sky)
    a, b, _ = fits[2.5]
    v = np.float64([100, 1000, 6000]) / 12 + 0.5
    np.testing.assert_allclose(a * v + b, 12 * v - 6, rtol=0.003)
    assert fits[2.5][2] > 300 and fits[30.0] == (1.0, 0.0, 0)
    assert (src == 1).sum() == 27755  # 1 = long, 0 = short
    assert list(np.flatnonzero(np.diff(src[80])) + 1) == [4, 83, 138]
    assert src[80, 110] == 0 and src[80, 60] == 1
    # against the truth: the clipped core comes back, the rest is the long layer
    t = toy_truth()
    win = hdr.window(cover)
    err, core = np.abs(out[win] - t[win]), t[win].max(2) > 1000
    assert err[~core].max() < 6  # noise: 1 in the long layer, 0.6 in the scaled short one
    assert (err[core] / t[win][core]).mean() < 0.002


def test_merge_explicit_cover_and_np_float64(toy_layers):
    layers = toy_layers
    cover = (layers[0][0] != 0).all(2)
    a = hdr.merge(layers, 1000.0, cover=cover)
    b = hdr.merge([(im, np.float64(e), np.float64(m)) for im, e, m in layers], np.float64(1000.0), cover=cover)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
    assert a[2] == b[2]


def test_merge_refuses_equal_exposures():
    img = np.full((8, 8, 3), 100.0, np.float32)
    with pytest.raises(ValueError, match="same exposure"):
        hdr.merge([(img, 30, 5), (img, 30, 8)], 4000.0)


@pytest.mark.parametrize(("secs", "what"), [((1, 10), "long"), ((20, 30), "short")])
def test_merge_needs_a_long_and_a_short_layer(secs, what):
    img = np.full((8, 8, 3), 100.0, np.float32)
    with pytest.raises(ValueError, match=f"no {what} layer.*long_s=20"):
        hdr.merge([(img, s, 5) for s in secs], 4000.0, long_s=20)


def test_merge_one_layer_has_no_short():
    img = np.full((8, 8, 3), 100.0, np.float32)
    with pytest.raises(ValueError, match="no short layer"):
        hdr.merge([(img, 30, 5)], 4000.0)


def test_merge_default_long_is_the_longest_exposure():
    s, lg = toy_merge()
    mid = (lg * 0.5).astype(np.float32)  # a 15 s layer: short by default, long with long_s=10
    layers = [(s, 2.5, 2.0), (mid, 15.0, 3.0), (lg, 30.0, 10.0)]
    _, src, fits = hdr.merge(layers, 1000.0)
    assert set(np.unique(src)) <= {0, 1, 2} and fits[15.0][0] == pytest.approx(2, rel=0.01)
    _, src10, _ = hdr.merge(layers, 1000.0, long_s=10)
    assert src10.max() == 1  # only one short layer left
    # no fixed threshold: a 1 s + 10 s bracket merges, 10 s is the long layer
    _, _, fits = hdr.merge([(s, 1.0, 2.0), (lg, 10.0, 10.0)], 1000.0)
    assert fits[10.0] == (1.0, 0.0, 0) and fits[1.0][0] == pytest.approx(12, rel=0.01)


def test_merge_parameters_reach_the_ramps_and_the_fit(toy_layers):
    layers = toy_layers
    _, src, _ = hdr.merge(layers, 1000.0)
    assert (hdr.merge(layers, 1000.0, margin_px=31)[1] == 1).sum() < (src == 1).sum()
    assert (hdr.merge(layers, 1000.0, lo=0.85, hi=0.95)[1] == 1).sum() > (src == 1).sum()
    assert hdr.merge(layers, 1000.0, fit_percentile=50)[2][2.5][2] > hdr.merge(layers, 1000.0)[2][2.5][2]


def test_valid_ramp_parameters():
    _, lg = toy_merge()
    base = hdr.valid_ramp(lg, 1000.0)
    assert hdr.valid_ramp(lg, 1000.0, margin_px=31).sum() < base.sum() < hdr.valid_ramp(lg, 1000.0, margin_px=1).sum()
    sharp = hdr.valid_ramp(lg, 1000.0, soften_px=0)
    assert set(np.unique(sharp)) - {0.0, 1.0} == set() or (sharp > 0).sum() > 0
    assert not np.array_equal(sharp, base)


def test_fit_scale_parameters():
    s, lg, w = toy_sparse()
    n90 = hdr.fit_scale(s, lg, w, w)[2]
    assert hdr.fit_scale(s, lg, w, w, percentile=50)[2] > n90
    assert hdr.fit_scale(s, lg, w, w, clip_rounds=0)[2] > n90


@pytest.mark.parametrize(
    "kw",
    [{"lo": 0.8, "hi": 0.7}, {"lo": 0, "hi": 0.7}, {"lo": 0.5, "hi": 1.2}, {"margin_px": 4}, {"margin_px": 0},
     {"soften_px": -1}],
)
def test_valid_ramp_refuses_bad_parameters(kw):
    with pytest.raises(ValueError):
        hdr.valid_ramp(np.zeros((8, 8, 3), np.float32), 1.0, **kw)


@pytest.mark.parametrize("kw", [{"percentile": 100}, {"percentile": -1}, {"clip_rounds": -1}, {"clip_sigma": 0}])
def test_fit_scale_refuses_bad_parameters(kw):
    s, lg, w = toy_sparse()
    with pytest.raises(ValueError):
        hdr.fit_scale(s, lg, w, w, **kw)


def test_window_refuses_a_cover_without_a_full_rectangle():
    cover = np.ones((40, 40), bool)
    cover[2, 5] = False
    cover[0:2] = True
    with pytest.raises(ValueError, match="rectangle"):
        hdr.window(cover)


def test_a_cover_with_no_common_column_says_the_layers_do_not_overlap():
    cover = np.ones((100, 100), bool)
    cover[:, ::2] = False
    cover[::2, :] = False
    with pytest.raises(ValueError, match="overlap"):
        hdr.window(cover)


def test_mono_layers_are_refused_with_a_clear_message():
    img = np.ones((50, 50), np.float32)
    with pytest.raises(ValueError, match="RGB"):
        hdr.merge([(img, 1.0, 1.0), (img, 10.0, 1.0)], sat=0.9)


def test_fit_scale_refuses_too_few_pixels_to_fit():
    """Three usable pixels once gave a scale of 4.0 for a true 2.0 with only numpy's warnings: too few to fit raises."""
    x = np.random.default_rng(0).normal(0.1, 0.01, (200, 200, 3)).astype(np.float32)
    full = np.ones((200, 200), np.float32)
    for n in (0, 3):
        wx = np.zeros((200, 200), np.float32)
        wx[0, :n] = 1
        with pytest.raises(ValueError, match="too few"):
            hdr.fit_scale(x, 2 * x, wx, full)


def test_fit_scale_refuses_a_percentile_cut_that_leaves_too_few():
    x = np.random.default_rng(0).normal(0.1, 0.01, (200, 200, 3)).astype(np.float32)
    full = np.ones((200, 200), np.float32)
    with pytest.raises(ValueError, match="after the percentile cut"):
        hdr.fit_scale(x, 2 * x, full, full, percentile=99.9)  # 40 pixels above it, 6 after the stride


def test_fit_scale_raises_its_own_error_when_clipping_leaves_nothing():
    """Noise-free layers: every residual is ~0, the clip once removed every point and numpy raised a TypeError."""
    x = np.random.default_rng(0).normal(0.1, 0.01, (200, 200, 3)).astype(np.float32)
    full = np.ones((200, 200), np.float32)
    wx = np.zeros((200, 200), np.float32)
    wx.flat[:6000] = 1
    with pytest.raises(ValueError, match="too few pixels left"):
        hdr.fit_scale(x, 2 * x, wx, full, clip_rounds=5)
