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
    assert abs(a - 13.2) < 0.05 and abs(b + 7.5) < 0.5
    np.testing.assert_allclose([a, b], [13.194006874326613, -7.274858461634991], rtol=1e-6)
    assert n == 559


def toy_cover():
    """80x100, L-shaped: one rectangle with its top-right corner missing."""
    c = np.zeros((80, 100), bool)
    c[5:75, 8:90] = True
    c[5:15, 70:90] = False
    return c


def test_window_l_shape():
    assert hdr.window(toy_cover()) == (slice(15, 75), slice(8, 90))


def _toy_layers(exps=(2.5, 30.0), mins=(2.0, 10.0)):
    s, lg = toy_merge()
    return [(s, exps[0], mins[0]), (lg, exps[1], mins[1])]


def test_merge_toy():
    layers = _toy_layers()
    out, src, fits = hdr.merge(layers, 1000.0)
    assert out.shape == (160, 200, 3) and src.shape == (160, 200)
    # the zero border of the short layer makes the default cover False there
    cover = (layers[0][0] != 0).all(2) & (layers[1][0] != 0).all(2)
    assert cover.sum() == 30184
    assert hdr.window(cover) == (slice(6, 160), slice(4, 200))
    np.testing.assert_allclose(fits[2.5][:2], (11.989657446282246, -5.861933424047915), rtol=1e-5)  # 2e-6 off without AVX2
    assert fits[2.5][2] == 380 and fits[30.0] == (1.0, 0.0, 0)
    assert (src == 1).sum() == 27755  # 1 = long, 0 = short
    assert list(np.flatnonzero(np.diff(src[80])) + 1) == [4, 83, 138]
    assert src[80, 110] == 0 and src[80, 60] == 1
    px = {(80, 110, 0): 5132.0419921875, (80, 110, 1): 6414.0673828125, (80, 110, 2): 3847.3583984375,
          (80, 125, 1): 1425.6337890625, (80, 130, 1): 636.1875610351562, (80, 135, 1): 393.68365478515625,
          (20, 30, 1): 36.75654983520508, (150, 190, 0): 25.78729820251465, (2, 100, 1): -5.86193323135376}
    for k, v in px.items():
        assert out[k] == pytest.approx(v, rel=1e-6), k
    assert out[..., 1].sum(dtype=np.float64) == pytest.approx(6741822.092264175, rel=1e-6)
    # long where unclipped, scaled short (about 12x) in the clipped core
    assert out[80, 110, 1] > 5 * 1000


def test_merge_explicit_cover_and_np_float64():
    layers = _toy_layers()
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
        hdr.merge([(img, s, 5) for s in secs], 4000.0)


def test_window_refuses_a_cover_without_a_full_rectangle():
    cover = np.ones((40, 40), bool)
    cover[2, 5] = False
    cover[0:2] = True
    with pytest.raises(ValueError, match="rectangle"):
        hdr.window(cover)
