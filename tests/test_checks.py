import numpy as np
import pytest
from astropy.table import Table
from numpy.polynomial.polynomial import polyval

from rawsky import checks as K


def _catalogue(n=3000, wrong=0.05, white_t=0.0, seed=1):
    """Stars with t = -0.6 (bp - 0.82) + white_t + noise; a share `wrong` of the stars far from the Sun is
    planted on the wrong side of white (t sign flipped)."""
    rng = np.random.default_rng(seed)
    bp = rng.uniform(0.0, 2.5, n)
    t = -0.6 * (bp - 0.82) + rng.normal(0, 0.03, n)
    far = np.abs(bp - 0.82) > 0.25
    flip = far & (rng.random(n) < wrong) & (np.abs(t) > 0.15)
    t[flip] = -t[flip]
    return t + white_t, bp, flip.sum() / far.sum()


def test_card_counts_planted_wrong_side_stars():
    t, bp, truth = _catalogue()
    c = K.report_card(t, bp, white=0.0)
    assert abs(c.wrong - truth) < 0.01
    assert c.spearman < -0.8
    assert c.n == 3000 and c.n_no_colour == 0


def test_card_white_is_where_colour_crosses_white():
    t, bp, _ = _catalogue(
        wrong=0.0, white_t=0.06
    )  # white shifted by +0.06 in t -> BP-RP 0.82 + 0.1
    c = K.report_card(t, bp, white=0.0)
    assert abs(c.white_bp - 0.92) < 0.03
    c0 = K.report_card(
        t, bp, white=0.06
    )  # the same stars measured against their own white
    assert abs(c0.white_bp - 0.82) < 0.03


def test_card_scatter_about_the_colour_curve():
    t, bp, _ = _catalogue(wrong=0.0)
    assert abs(K.report_card(t, bp, white=0.0).scatter - 0.03) < 0.005


def test_card_counts_stars_without_colour_but_does_not_score_them():
    t, bp, truth = _catalogue()
    bp[:100] = np.nan
    t[100:150] = np.nan
    c = K.report_card(t, bp, white=0.0)
    assert c.n == 2850 and c.n_no_colour == 150
    assert abs(c.wrong - truth) < 0.01


def test_card_crowding_breakdown():
    t, bp, _ = _catalogue(wrong=0.0)
    nn = np.where(np.arange(len(t)) < 500, 5.0, 30.0)
    t[:500] = -t[:500]  # the crowded stars are all wrong
    c = K.report_card(t, bp, white=0.0, nn=nn)
    assert c.crowd["<10 px"].wrong > 0.9
    assert c.crowd[">20 px"].wrong == 0.0
    assert c.crowd["10-20 px"].n == 0


def test_card_bins_report_median_colour():
    t, bp, _ = _catalogue(wrong=0.0)
    c = K.report_card(t, bp, white=0.0)
    assert set(c.bins) == {f"{a}-{b}" for a, b in K.BP_RP_BINS}
    assert c.bins["2.0-5"] < -0.6  # red stars: t well below white


def test_card_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        K.report_card(np.zeros(10), np.zeros(11), white=0.0)


def test_gaia_blended_flags_excess_and_close_bright_neighbours():
    bp = np.array([1.0, 1.0, 1.0, 1.0])
    f_ok = polyval(1.0, K.C_STAR_PIECES[1][1])  # expected excess of a clean star at BP-RP 1.0
    stars = Table(
        {
            "x": [100.0, 300.0, 500.0, 501.0],
            "y": [100.0, 300.0, 500.0, 500.0],
            "g": [12.0, 12.0, 13.0, 12.0],
            "bp_rp": bp,
            "excess": [f_ok, f_ok + 0.2, f_ok, f_ok],
        }
    )
    b = K.gaia_blended(stars, pixel_scale=1.9)
    # star 1: excess far beyond 3 sigma; star 2: a brighter star 1.9 arcsec away; star 3 is that brighter star
    # (its neighbour is 1 mag fainter: 40 % of its flux, so it is blended too)
    assert b.tolist() == [False, True, True, True]


def _glow_image(patch=False):
    yy, xx = np.mgrid[:201, :201]
    r = np.hypot(yy - 100, xx - 100)
    halo = 1000.0 / (1 + (r / 5) ** 2)
    img = np.stack([halo, halo, halo * 1.2], -1)  # one colour all round
    if patch:
        sector = (xx > 100) & (abs(yy - 100) < 8) & (r > 12) & (r < 30)
        img[sector, 2] *= 3.0  # a blue patch on one side
    return img


def test_glow_spread_finds_a_patch_and_not_a_clean_halo():
    xy = np.array([[100.0, 100.0]])
    clean = K.glow(_glow_image(), xy)
    patched = K.glow(_glow_image(patch=True), xy)
    assert clean[0] < 0.05
    assert patched[0] > K.GLOW_FLAG


def test_glow_is_nan_near_the_edge():
    assert np.isnan(K.glow(_glow_image(), np.array([[10.0, 100.0]]))[0])


def test_glow_skips_sectors_below_the_floor():
    """Sky noise beyond the halo has random colour; below `floor` a sector does not count (Phase A stick.glow)."""
    rng = np.random.default_rng(4)
    img = _glow_image() + rng.normal(0, 60.0, (201, 201, 3))  # halo ~20 at r 35 = 0.3 sigma
    xy = np.array([[100.0, 100.0]])
    noisy = K.glow(img, xy)[0]
    floored = K.glow(img, xy, floor=K.GLOW_FLOOR_SIGMA * 60.0)[0]
    assert noisy > K.GLOW_FLAG
    assert not floored > K.GLOW_FLAG
