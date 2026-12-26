# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import numpy as np
import pytest

from rawsky import transparency as T


@pytest.fixture
def star_field():
    """make(n, shape, seed) -> random star positions and fluxes, 60 px clear of the edge."""

    def make(n=150, shape=(600, 800), seed=3):
        rng = np.random.default_rng(seed)
        xy = np.c_[rng.uniform(60, shape[1] - 60, n), rng.uniform(60, shape[0] - 60, n)]
        flux = rng.uniform(2e3, 2e4, n)
        return xy, flux

    return make


@pytest.fixture
def render():
    """make(xy, flux, shape, ...) -> Gaussian stars on a flat sky with noise."""

    def make(xy, flux, shape, sky=100.0, noise=2.0, sigma=1.8, seed=4):
        yy, xx = np.mgrid[: shape[0], : shape[1]]
        img = np.full(shape, sky, np.float64)
        for (x, y), f in zip(xy, flux):
            x0, y0 = int(x), int(y)
            sl = (slice(y0 - 12, y0 + 13), slice(x0 - 12, x0 + 13))
            img[sl] += (
                f
                / (2 * np.pi * sigma**2)
                * np.exp(-((xx[sl] - x) ** 2 + (yy[sl] - y) ** 2) / (2 * sigma**2))
            )
        img += np.random.default_rng(seed).normal(0, noise, shape)
        return img.astype(np.float32)

    return make


def _sub_to_ref(dx=40.3, dy=-12.7, deg=0.4):
    a = np.radians(deg)
    return np.array(
        [[np.cos(a), -np.sin(a), dx], [np.sin(a), np.cos(a), dy], [0, 0, 1]]
    )


@pytest.fixture
def ref_and_sub(star_field, render):
    """make(scale) -> a reference frame and a shifted, rotated sub with its stars `scale` times as bright: ref, sub, xy, ref_flux, h."""

    def make(scale=0.7):
        shape = (600, 800)
        xy, flux = star_field(shape=shape)
        ref = render(xy, flux, shape)
        h = _sub_to_ref()
        sub_xy = (np.c_[xy, np.ones(len(xy))] @ np.linalg.inv(h).T)[:, :2]
        sub = render(sub_xy, flux * scale, shape, seed=5)
        keep = (sub_xy > 60).all(1) & (sub_xy[:, 0] < 740) & (sub_xy[:, 1] < 540)
        xy = xy[keep]
        ref_flux = T.star_flux(ref, xy, 10)
        return ref, sub, xy, ref_flux, h

    return make


def test_star_flux_recovers_known_flux(render):
    shape = (200, 200)
    xy = np.array([[100.0, 100.0]])
    img = render(xy, [1e4], shape, noise=0.0)
    assert T.star_flux(img, xy, 10)[0] == pytest.approx(1e4, rel=0.005)


def test_measure_recovers_the_transparency(ref_and_sub):
    _, sub, xy, ref_flux, h = ref_and_sub(0.7)
    r = T.measure(sub, xy, ref_flux, h)
    assert r.rel == pytest.approx(0.7, rel=0.01)
    assert r.n > 50 and r.scatter < 0.05


def test_matrix_the_wrong_way_round_fails(ref_and_sub):
    _, sub, xy, ref_flux, h = ref_and_sub(0.7)
    r = T.measure(sub, xy, ref_flux, np.linalg.inv(h), min_stars=1)
    assert not (abs(r.rel - 0.7) < 0.05)  # apertures land off the stars


def test_too_few_stars_give_nan_and_the_count(ref_and_sub):
    _, sub, xy, ref_flux, h = ref_and_sub(0.7)
    r = T.measure(sub, xy[:10], ref_flux[:10], h)
    assert np.isnan(r.rel) and r.n == 10


def test_saturated_and_masked_stars_are_left_out(render):
    shape = (200, 300)
    xy = np.array([[80.0, 100.0], [220.0, 100.0]])
    img = render(xy, [1e4, 1e4], shape, noise=0.0)
    sat = img.copy()
    sat[100, 80] = 6e4
    f = T.star_flux(sat, xy, 10, sat=5e4)
    assert np.isnan(f[0]) and np.isfinite(f[1])
    masked = img.copy()
    masked[95:98, 218:224] = (
        0  # a streak mask (exact zeros) in the second star's annulus
    )
    f = T.star_flux(masked, xy, 10)
    assert np.isfinite(f[0]) and np.isnan(f[1])


def test_zeros_count_as_data_when_asked(render):
    # a frame clipped at 0 (not Siril 32-bit) has real zeros in a dark sky
    xy = np.array([[100.0, 100.0]])
    img = render(xy, [1e4], (200, 200), sky=0.0, noise=0.0)
    img[88, 100] = 0.0
    assert np.isnan(T.star_flux(img, xy, 10)[0])
    assert T.star_flux(img, xy, 10, mask_zeros=False)[0] == pytest.approx(
        1e4, rel=0.005
    )
    r = T.measure(
        np.tile(img, (1, 1)), xy, [1e4], np.eye(3), min_stars=1, mask_zeros=False
    )
    assert r.rel == pytest.approx(1.0, rel=0.005)


def test_stars_near_the_edge_are_nan():
    img = np.ones((100, 100), np.float32)
    f = T.star_flux(img, np.array([[5.0, 50.0], [50.0, 50.0]]), 10)
    assert np.isnan(f[0]) and np.isfinite(f[1])


def test_scales_put_every_sub_on_the_longest_clear_exposure(ref_and_sub):
    """A clear 20 s sub against a 30 s reference measures 2/3 of its flux: x1.5 brings it to 30 s. A 30 s sub
    through thin cloud at 0.8: x1.25. Measured with `measure`, whose ratio already holds the exposure ratio."""
    ref, short, xy, ref_flux, h = ref_and_sub(20 / 30)
    _, hazy, _, _, _ = ref_and_sub(0.8)
    res = {"ref": T.measure(ref, xy, ref_flux, np.eye(3)), "short": T.measure(short, xy, ref_flux, h),
           "hazy": T.measure(hazy, xy, ref_flux, h), "lost": T.Transparency(np.nan, np.nan, 5)}
    s, out = T.scales(res, {"ref": 30, "short": 20, "hazy": 30, "lost": 30}, reference="ref")
    assert s["ref"] == pytest.approx(1.0, rel=1e-3)
    assert s["short"] == pytest.approx(1.5, rel=0.01)
    assert s["hazy"] == pytest.approx(1.25, rel=0.01)
    assert out == ["lost"] and "lost" not in s


def test_scales_need_the_reference_exposure():
    with pytest.raises(ValueError, match="reference"):
        T.scales({"a": T.Transparency(1.0, 0.0, 50)}, {"a": 30}, reference="b")


def test_bad_parameters_raise():
    img = np.ones((100, 100), np.float32)
    with pytest.raises(ValueError):
        T.star_flux(img, np.array([[50.0, 50.0]]), 0)
    with pytest.raises(ValueError):
        T.star_flux(img, np.array([[50.0, 50.0]]), 5, annulus=(6, 3))


def test_all_stars_near_the_edge_give_all_nan():
    f = T.star_flux(np.ones((100, 100), np.float32), np.array([[5.0, 50.0], [95.0, 3.0]]), 10)
    assert f.shape == (2,) and np.isnan(f).all()


def test_a_sub_siril_did_not_register_is_refused_clearly(ref_and_sub):
    _, sub, xy, ref_flux, _ = ref_and_sub(0.7)
    with pytest.raises(ValueError, match="registration"):
        T.measure(sub, xy, ref_flux, None)


def _pixel_rule(img, xy, r, annulus, sat=None):
    """The rule the validated transparency runs used: positions rounded to a pixel, aperture distance <= r, ring
    r + annulus[0] < distance <= r + annulus[1]; NaN when the ring leaves the frame or a pixel is 0 or >= sat."""
    out = []
    for x, y in np.round(xy).astype(int):
        k = int(np.ceil(r + annulus[1]))
        if not (k <= x < img.shape[1] - k and k <= y < img.shape[0] - k):
            out.append(np.nan)
            continue
        dy, dx = np.mgrid[-k : k + 1, -k : k + 1]
        d = np.hypot(dy, dx)
        win = img[y - k : y + k + 1, x - k : x + k + 1].astype(np.float64)
        a, b = win[d <= r], win[(d > r + annulus[0]) & (d <= r + annulus[1])]
        bad = (a == 0).any() or (b == 0).any() or (sat is not None and (a >= sat).any())
        out.append(np.nan if bad else a.sum() - a.size * b.mean())
    return np.array(out)


def test_a_nan_in_the_aperture_or_ring_gives_nan(render):
    img = render(np.array([[100.0, 100.0]]), [1e4], (200, 200))
    for y, x in ((100, 100), (100, 116)):  # the peak; the ring
        bad = img.copy()
        bad[y, x] = np.nan
        assert np.isnan(T.star_flux(bad, np.array([[100.0, 100.0]]))[0])


def test_star_flux_keeps_the_pixel_rule_of_the_validated_runs(star_field, render):
    """star_flux is photutils' aperture photometry (method "center") on the same pixels as the validated runs:
    fractional positions, a star at the edge, one touching a zero and one over `sat` all come out the same."""
    shape = (400, 500)
    xy, flux = star_field(n=60, shape=shape)
    img = render(xy, flux, shape)
    xy = np.r_[xy, [[10.0, 200.0]]]  # ring off the frame
    x3, y3 = np.rint(xy[3]).astype(int)
    img[y3, x3 + 15] = 0  # a zero in star 3's ring
    sat = float(np.sort(img.ravel())[-40])  # a few of the brightest pixels are "saturated"
    want = _pixel_rule(img, xy, T.R_AP, T.ANNULUS, sat)
    got = T.star_flux(img, xy, sat=sat)
    assert np.isnan(got[-1]) and np.isnan(got[3]) and np.isnan(want).sum() > 2
    np.testing.assert_allclose(got, want, rtol=1e-9, equal_nan=True)