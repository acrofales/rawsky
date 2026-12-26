# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import numpy as np
import pytest

from rawsky import subexp


def test_penalty_matches_the_original_selftest():
    assert np.isclose(subexp.penalty(1.8, 30, 30), 1)
    assert subexp.penalty(1.8, 15, 30) > 1.15
    assert subexp.penalty(100, 15, 30) < 1.01


def test_table_rows(frames):
    (l1, l2), (d1, d2) = frames()
    rows = subexp.sky_read(l1, l2, d1, d2, "RGGB", exposure=30).table()
    assert [r.sub for r in rows] == pytest.approx([30 * f for f in subexp.SUB_FACTORS])
    same = rows[subexp.SUB_FACTORS.index(1)]
    assert same.noise == pytest.approx(1) and same.time_lost == pytest.approx(0)
    half = rows[subexp.SUB_FACTORS.index(1 / 2)]
    assert half.noise > 1 and half.time_lost > 0  # shorter subs: more noise, like losing time


def test_sky_read_knows_its_sub_length(frames):
    """One call measures, the result answers "what if I shot t s subs": the ~14 % rule of thumb at ratio 5."""
    (l1, l2), (d1, d2) = frames()
    r = subexp.sky_read(l1, l2, d1, d2, "RGGB", exposure=30)
    assert r.exposure == 30
    assert r.penalty(15) == subexp.penalty(r.ratio, 15, 30)
    assert r.penalty(30) == pytest.approx(1)
    five = subexp.SkyRead(200.0, 1.0, 1.0, 5.0, subexp.PATCH, 30)
    assert five.table((1 / 2,))[0].time_lost == pytest.approx(0.143, abs=0.002)


@pytest.fixture
def frames():
    """make(read, sky_sigma, sky, shape, seed) -> two lights and two darks with known read and sky noise."""

    def make(read=3.0, sky_sigma=9.0, sky=200.0, shape=(800, 800), seed=1):
        rng = np.random.default_rng(seed)
        dark = [rng.normal(0, read, shape).astype(np.float32) for _ in range(2)]
        light = [
            (sky + rng.normal(0, np.hypot(read, sky_sigma), shape)).astype(np.float32)
            for _ in range(2)
        ]
        return light, dark

    return make


def test_ratio_of_known_noise(frames):
    (l1, l2), (d1, d2) = frames()
    r = subexp.sky_read(l1, l2, d1, d2, "RGGB", exposure=30)
    assert r.read == pytest.approx(3.0, rel=0.03)
    assert r.ratio == pytest.approx(9.0, rel=0.05)
    assert r.sky_adu == pytest.approx(200.0, abs=1)


def test_a_star_in_the_patch_barely_moves_the_ratio(frames):
    (l1, l2), (d1, d2) = frames()
    base = subexp.sky_read(l1, l2, d1, d2, "RGGB", exposure=30).ratio
    yy, xx = np.mgrid[:800, :800]
    star = (5000 * np.exp(-((yy - 400) ** 2 + (xx - 400) ** 2) / (2 * 2.0**2))).astype(
        np.float32
    )
    rng = np.random.default_rng(7)
    l1s = (
        l1 + star + rng.normal(0, 1, l1.shape) * np.sqrt(star)
    )  # the star's own shot noise differs per frame
    l2s = l2 + star + rng.normal(0, 1, l2.shape) * np.sqrt(star)
    assert subexp.sky_read(l1s, l2s, d1, d2, "RGGB", exposure=30).ratio == pytest.approx(
        base, rel=0.02
    )


def test_green_sites_follow_the_pattern_not_the_patch_start():
    g = np.zeros((40, 40), np.float32)
    g[0::2, 1::2] = 1  # RGGB: green at (0,1) and (1,0)
    g[1::2, 0::2] = 1
    for patch in [(slice(0, 20), slice(0, 20)), (slice(3, 21), slice(5, 25))]:
        assert (subexp.green_sites(g, "RGGB", patch) == 1).all()
    assert (subexp.green_sites(g, "BGGR", (slice(1, 21), slice(1, 21))) == 1).all()


def test_bad_inputs_raise(frames):
    (l1, l2), (d1, d2) = frames(shape=(100, 100))
    with pytest.raises(ValueError, match="patch"):
        subexp.sky_read(
            l1, l2, d1, d2, "RGGB", exposure=30
        )  # default patch 100:700 is outside a 100 px frame
    with pytest.raises(ValueError, match="pattern"):
        subexp.sky_read(l1, l2, d1, d2, "XYZW", exposure=30, patch=(slice(0, 50), slice(0, 50)))
    with pytest.raises(ValueError, match="same shape"):
        subexp.sky_read(l1, l2[:50], d1, d2, "RGGB", exposure=30, patch=(slice(0, 50), slice(0, 50)))


def test_sub_lengths_must_be_positive(frames):
    (l1, l2), (d1, d2) = frames(shape=(100, 100))
    with pytest.raises(ValueError, match="exposure"):
        subexp.sky_read(l1, l2, d1, d2, "RGGB", exposure=0, patch=(slice(0, 50), slice(0, 50)))
    for args in ((0, 15, 30), (5, 0, 30), (5, 15, -30)):
        with pytest.raises(ValueError, match="positive"):
            subexp.penalty(*args)


def test_a_frame_smaller_than_the_default_patch_says_to_pass_one():
    with pytest.raises(ValueError, match="patch="):
        subexp.green_sites(np.ones((400, 400), np.float32), "RGGB")


def test_lights_no_noisier_than_darks_say_the_sky_is_not_measurable():
    rng = np.random.default_rng(0)
    f = [rng.normal(100, sd, (800, 800)).astype(np.float32) for sd in (1.9, 1.9, 2.0, 2.0)]  # lights, darks
    with pytest.raises(ValueError, match="read noise"):
        subexp.sky_read(*f, "RGGB", exposure=30)


def test_sky_read_says_so_when_the_two_darks_are_one():
    d = np.random.default_rng(0).normal(100, 5, (64, 64))
    light = d + 50
    with pytest.raises(ValueError, match="same frame twice"):
        subexp.sky_read(light, light + np.random.default_rng(1).normal(0, 5, d.shape), d, d.copy(), "RGGB",
                        exposure=30, patch=(slice(0, 64), slice(0, 64)))


def test_green_sites_takes_an_open_ended_patch():
    cfa = np.arange(64 * 64, dtype=float).reshape(64, 64)
    np.testing.assert_array_equal(subexp.green_sites(cfa, "RGGB", patch=(slice(10, None), slice(None, 20))),
                                  subexp.green_sites(cfa, "RGGB", patch=(slice(10, 64), slice(0, 20))))


def test_sky_read_does_not_blame_the_darks_for_noise_below_one_adu():
    """Two separate integer darks quieter than 1 ADU are mostly equal pixel for pixel, so their MAD is 0."""
    rng = np.random.default_rng(0)
    d1, d2 = (np.round(rng.normal(512, 0.45, (64, 64))) for _ in range(2))
    l1, l2 = (np.round(rng.normal(600, 5, (64, 64))) for _ in range(2))
    with pytest.raises(ValueError, match="below 1 ADU"):
        subexp.sky_read(l1, l2, d1, d2, "RGGB", exposure=30, patch=(slice(0, 64), slice(0, 64)))
