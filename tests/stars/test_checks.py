# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import numpy as np
import pytest

from rawsky.stars import checks as K


@pytest.fixture(scope="session")
def catalogue():
    """make(n, wrong, white_t, seed) -> t, bp_rp, true wrong-side share."""

    def make(n=3000, wrong=0.05, white_t=0.0, seed=1):
        """Stars with t = -0.6 (bp - 0.82) + white_t + noise; a share `wrong` of the stars far from the Sun is
        planted on the wrong side of white (t sign flipped)."""
        rng = np.random.default_rng(seed)
        bp = rng.uniform(0.0, 2.5, n)
        t = -0.6 * (bp - 0.82) + rng.normal(0, 0.03, n)
        far = np.abs(bp - 0.82) > 0.25
        flip = far & (rng.random(n) < wrong) & (np.abs(t) > 0.15)
        t[flip] = -t[flip]
        return t + white_t, bp, flip.sum() / far.sum()

    return make


def test_card_counts_planted_wrong_side_stars(catalogue):
    t, bp, truth = catalogue()
    c = K.report_card(t, bp, white=0.0)
    assert abs(c.wrong - truth) < 0.01
    assert c.spearman < -0.8
    assert c.n == 3000 and c.n_no_colour == 0


def test_card_white_is_where_colour_crosses_white(catalogue):
    t, bp, _ = catalogue(
        wrong=0.0, white_t=0.06
    )  # white shifted by +0.06 in t -> BP-RP 0.82 + 0.1
    c = K.report_card(t, bp, white=0.0)
    assert abs(c.white_bp - 0.92) < 0.03
    c0 = K.report_card(
        t, bp, white=0.06
    )  # the same stars measured against their own white
    assert abs(c0.white_bp - 0.82) < 0.03


def test_card_scatter_about_the_colour_curve(catalogue):
    t, bp, _ = catalogue(wrong=0.0)
    assert abs(K.report_card(t, bp, white=0.0).scatter - 0.03) < 0.005


def test_card_counts_stars_without_colour_but_does_not_score_them(catalogue):
    t, bp, truth = catalogue()
    bp[:100] = np.nan
    t[100:150] = np.nan
    c = K.report_card(t, bp, white=0.0)
    assert c.n == 2850 and c.n_no_colour == 150
    assert abs(c.wrong - truth) < 0.01


def test_card_crowding_breakdown(catalogue):
    t, bp, _ = catalogue(wrong=0.0)
    nn = np.where(np.arange(len(t)) < 500, 5.0, 30.0)
    t[:500] = -t[:500]  # the crowded stars are all wrong
    c = K.report_card(t, bp, white=0.0, nn=nn)
    assert c.crowd["<10 px"].wrong > 0.9
    assert c.crowd[">20 px"].wrong == 0.0
    assert c.crowd["10-20 px"].n == 0


def test_card_bins_report_median_colour(catalogue):
    t, bp, _ = catalogue(wrong=0.0)
    c = K.report_card(t, bp, white=0.0)
    assert set(c.bins) == {f"{b.lo}-{b.hi}" for b in K.CardSettings().colour_bins}
    assert c.bins["2.0-5"] < -0.6  # red stars: t well below white


def test_card_rejects_mismatched_lengths(glow_image):
    with pytest.raises(ValueError):
        K.report_card(np.zeros(10), np.zeros(11), white=0.0)


@pytest.fixture(scope="session")
def glow_image():
    """make(patch) -> a bright star's halo, one colour all round, or with a blue patch on one side."""

    def make(patch=False):
        yy, xx = np.mgrid[:201, :201]
        r = np.hypot(yy - 100, xx - 100)
        halo = 1000.0 / (1 + (r / 5) ** 2)
        img = np.stack([halo, halo, halo * 1.2], -1)  # one colour all round
        if patch:
            sector = (xx > 100) & (abs(yy - 100) < 8) & (r > 12) & (r < 30)
            img[sector, 2] *= 3.0  # a blue patch on one side
        return img

    return make


def test_glow_spread_finds_a_patch_and_not_a_clean_halo(glow_image):
    xy = np.array([[100.0, 100.0]])
    clean = K.glow(glow_image(), xy)
    patched = K.glow(glow_image(patch=True), xy)
    assert clean[0] < 0.05
    assert patched[0] > K.GLOW_FLAG


def test_glow_is_nan_near_the_edge(glow_image):
    assert np.isnan(K.glow(glow_image(), np.array([[10.0, 100.0]]))[0])


def test_glow_skips_sectors_below_the_floor(glow_image):
    """Sky noise beyond the halo has random colour; below `floor` a sector does not count."""
    rng = np.random.default_rng(4)
    img = glow_image() + rng.normal(0, 60.0, (201, 201, 3))  # halo ~20 at r 35 = 0.3 sigma
    xy = np.array([[100.0, 100.0]])
    noisy = K.glow(img, xy)[0]
    floored = K.glow(img, xy, floor=K.GLOW_FLOOR_SIGMA * 60.0)[0]
    assert noisy > K.GLOW_FLAG
    assert not floored > K.GLOW_FLAG


def test_card_bin_needs_bin_min_stars(catalogue):
    t, bp, _ = catalogue(n=20, wrong=0.0)
    n_red = int(((bp >= 2.0) & (bp < 5)).sum())
    assert 2 <= n_red < K.CardSettings().bin_min_stars  # this sample: too few red stars for the default
    assert np.isnan(K.report_card(t, bp, white=0.0).bins["2.0-5"])
    assert np.isfinite(K.report_card(t, bp, white=0.0, settings=K.CardSettings(bin_min_stars=n_red)).bins["2.0-5"])


def test_card_white_fit_clip_sigma_is_a_parameter(catalogue):
    t, bp, _ = catalogue(wrong=0.0, white_t=0.06)
    near = np.abs(bp - 0.82) < 0.3
    t[np.nonzero(near)[0][:60]] += 0.5  # outliers near the Sun pull an unclipped line
    clipped = K.report_card(t, bp, white=0.0).white_bp
    loose = K.report_card(t, bp, white=0.0, settings=K.CardSettings(clip_sigma=1e6)).white_bp
    assert abs(clipped - 0.92) < 0.03
    assert abs(loose - 0.92) > abs(clipped - 0.92)


def test_glow_masks_other_stars_out_to_mask_r():
    img = np.full((101, 101, 3), 100.0)
    img[..., 2] = 120.0  # an even blue halo all round
    yy, xx = np.mgrid[:101, :101]
    img[np.hypot(yy - 65, xx - 44) <= 6] = (300.0, 100.0, 100.0)  # a red neighbour 16 px out, mid-sector
    xy, others = np.array([[50, 50]]), np.array([[50, 50], [44, 65]])
    assert K.glow(img, xy)[0] > K.GLOW_FLAG  # the neighbour's red reads as a patch
    assert K.glow(img, xy, others=others)[0] < 0.01  # masked at the default GLOW_MASK_PX
    assert K.glow(img, xy, others=others, settings=K.GlowSettings(mask_px=1))[0] > K.GLOW_FLAG  # too small a mask leaves it in


def test_settings_reject_empty_bins_and_rings():
    with pytest.raises(ValueError):
        K.CardSettings(colour_bins=(K.ColourBin(1.0, 0.5),))
    with pytest.raises(ValueError):
        K.GlowSettings(rings=(K.Ring(20, 12),))
    with pytest.raises(ValueError):
        K.GlowSettings(rings=())


def test_glow_rings_are_a_setting(glow_image):
    """A patch at r 12-30 px is not seen from rings beyond it."""
    xy = np.array([[100.0, 100.0]])
    assert K.glow(glow_image(patch=True), xy)[0] > K.GLOW_FLAG
    far_out = K.GlowSettings(rings=(K.Ring(32, 44),))
    assert K.glow(glow_image(patch=True), xy, settings=far_out)[0] < 0.05


def test_glow_settings_need_two_sectors():
    with pytest.raises(ValueError, match="sectors"):
        K.GlowSettings(sectors=1)


def test_a_report_card_without_sun_like_stars_says_what_is_missing():
    t, bp = np.array([0.5, 0.6, 0.7]), np.array([2.5, 2.6, 2.7])  # only red stars
    with pytest.raises(ValueError, match="Sun-like"):
        K.report_card(t, bp, white=0.0)
