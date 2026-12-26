# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import numpy as np
import pytest

from rawsky.stars import rays

H = W = 401
CX = CY = 200


@pytest.fixture
def ray_field():
    """make(cx, cy, seed, noise) -> the hand-tuned version's self-test field: a bright star with five rays, a compact
    field star at r ~94 and a straight streak that does not pass through the star (dict of its parts and "img")."""

    def make(cx=CX, cy=CY, seed=0, noise=0.0):
        yy, xx = np.mgrid[:H, :W].astype(np.float32)
        rr = np.hypot(xx - cx, yy - cy)
        th = np.arctan2(yy - cy, xx - cx)
        base = 1000 * np.exp(-rr / 25) + 5.0
        ray = sum(40 * np.exp(-rr / 80) * np.exp(-((np.angle(np.exp(1j * (th - a)))) * rr) ** 2 / 2) for a in np.radians([10, 47, 130, 200, 290]))
        star = 300 * np.exp(-((xx - (cx + 80)) ** 2 + (yy - (cy - 50)) ** 2) / (2 * 2.0**2))
        streak = 15 * np.exp(-((yy - cy) - 0.35 * (xx - cx) - 60) ** 2 / 2) * (np.abs(xx - cx) < 150)
        rng = np.random.default_rng(seed)
        n = rng.normal(0, noise, (H, W)) if noise else 0.0
        return {"base": base, "rays": ray, "star": star, "streak": streak, "rr": rr, "xx": xx, "yy": yy, "img": (base + ray + star + streak + n).astype(np.float32)}

    return make


def test_derays_removes_rays_and_keeps_a_field_star_and_a_streak(ray_field):
    """The hand-tuned version's self-test, with its limits."""
    f = ray_field()
    out = rays.derays(f["img"], CX, CY, 16, 170)
    ring = (f["rr"] > 30) & (f["rr"] < 140)
    left = np.abs(out - f["base"] - f["star"] - f["streak"])[ring].sum() / f["rays"][ring].sum()
    sw = (f["xx"] - 280) ** 2 + (f["yy"] - 150) ** 2 < 36
    keep_star = (out - f["base"])[sw].sum() / (f["star"] + f["rays"])[sw].sum()
    sm = (f["streak"] > 7) & ring & (f["rays"] < 1)
    keep_streak = (out - f["base"])[sm].mean() / f["streak"][sm].mean()
    assert left < 0.3 and keep_star > 0.9 and keep_streak > 0.8


def test_derays_takes_nothing_from_a_star_without_rays(ray_field):
    """Noise is not a ray: on a ray-free star the light removed is far below the noise."""
    f = ray_field(noise=2.0)
    img = (f["base"] + np.random.default_rng(1).normal(0, 2.0, (H, W))).astype(np.float32)
    out = rays.derays(img, CX, CY, 16, 170)
    ring = (f["rr"] > 30) & (f["rr"] < 140)
    assert (img - out)[ring].mean() < 0.01 * 2.0


def test_derays_with_ray_sigma_0_is_the_hand_tuned_version(ray_field):
    """ray_sigma=0 keeps every positive radial median, as the hand-tuned version did (capped at the pixel's own excess): noise then reads as a small ray."""
    f = ray_field()
    img = (f["base"] + np.random.default_rng(1).normal(0, 2.0, (H, W))).astype(np.float32)
    ring = (f["rr"] > 30) & (f["rr"] < 140)
    assert (img - rays.derays(img, CX, CY, 16, 170, settings=rays.DeraySettings(ray_sigma=0)))[ring].mean() > 0.02 * 2.0  # 0.04 sigma: the default stays under 0.01


def test_derays_keeps_a_protected_neighbour_on_a_ray(ray_field):
    f = ray_field()
    yy, xx = f["yy"], f["xx"]
    x2, y2 = CX + 100 * np.cos(np.radians(47)), CY + 100 * np.sin(np.radians(47))  # on the 47 deg ray
    nb = 200 * np.exp(-((xx - x2) ** 2 + (yy - y2) ** 2) / (2 * 2.5**2))
    img = f["img"] + nb
    protect = np.hypot(xx - x2, yy - y2) < 9
    out = rays.derays(img, CX, CY, 16, 170, protect=protect)
    near = np.hypot(xx - x2, yy - y2) < 6
    assert (out - f["base"] - f["rays"])[near].sum() / nb[near].sum() > 0.95


def test_derays_near_the_frame_edge_works_on_the_image_side_only(ray_field):
    f = ray_field(cx=12, cy=CY)
    out = rays.derays(f["img"], 12, CY, 16, 170)
    assert out.shape == f["img"].shape and np.isfinite(out).all()
    ring = (f["rr"] > 30) & (f["rr"] < 140)
    left = np.abs(out - f["base"] - f["star"] - f["streak"])[ring].sum() / f["rays"][ring].sum()
    assert left < 0.5
    far = f["rr"] > 170
    assert np.array_equal(out[far], f["img"][far])  # nothing written past r_out


def test_derays_leaves_nan_where_it_was_and_nowhere_else(ray_field):
    f = ray_field()
    img = f["img"].copy()
    img[250:256, 300:306] = np.nan
    out = rays.derays(img, CX, CY, 16, 170)
    assert np.array_equal(np.isnan(out), np.isnan(img))


def test_derays_colour_image_is_each_channel_on_its_own(ray_field):
    f = ray_field()
    rgb = np.stack([f["img"], 0.5 * f["img"], 2 * f["img"]], -1)
    out = rays.derays(rgb, CX, CY, 16, 170)
    assert np.allclose(out[..., 1], rays.derays(rgb[..., 1], CX, CY, 16, 170))


@pytest.mark.parametrize("r_in, r_out", [(20, 20), (-1, 100)])
def test_derays_refuses_an_empty_zone(r_in, r_out):
    with pytest.raises(ValueError):
        rays.derays(np.zeros((H, W), np.float32), CX, CY, r_in, r_out)


@pytest.mark.parametrize(
    "kw",
    [
        {"arc_px": 0},
        {"radial_px": 40},
        {"taper_px": -1},
        {"ray_sigma": -1},
        {"protect_radii": (rays.ProtectRadius(8.0, 20.0), rays.ProtectRadius(6.0, 32.0), rays.ProtectRadius(np.inf, 9.0))},
        {"protect_radii": (rays.ProtectRadius(6.0, 32.0),)},  # no radius for G >= 6
    ],
)
def test_deray_settings_refuse_impossible_values(kw):
    with pytest.raises(ValueError):
        rays.DeraySettings(**kw)


@pytest.fixture
def clipped_field():
    """Two saturated stars (one with a companion inside its clipped core), one bright unclipped star, sky 10, noise 1."""
    yy, xx = np.mgrid[:600, :600].astype(float)
    img = np.full((600, 600), 10.0) + np.random.default_rng(3).normal(0, 1.0, (600, 600))

    def star(x, y, a, s):
        r = np.hypot(xx - x, yy - y)
        return a * (np.exp(-(r**2) / (2 * s**2)) + 0.02 * (1 + r / s) ** -2.5)

    img += star(200, 200, 2e5, 4.0) + star(206, 203, 3e4, 2.0) + star(420, 380, 6e4, 3.0) + star(450, 120, 800, 2.0)
    sat = 1000.0
    img = np.minimum(img, sat)
    stars = {"x": np.array([200.0, 206.0, 420.0, 450.0, 300.0]), "y": np.array([200.0, 203.0, 380.0, 120.0, 300.0]), "g": np.array([3.0, 5.5, 4.5, 9.0, 12.0])}
    return np.repeat(img[..., None], 3, 2).astype(np.float32), stars, sat


def test_find_ray_stars_picks_the_clipped_stars_with_their_clip_and_halo_radii(clipped_field):
    img, stars, sat = clipped_field
    t = rays.find_ray_stars(img, stars, sat=[sat] * 3, noise=1.0)
    assert list(t["g"]) == [3.0, 4.5]  # the companion shares the bright star's clipped core; the unclipped star has no rays
    a = t[0]
    d = np.hypot(*(np.argwhere(img[..., 0] >= 0.95 * sat) - [200, 200]).T)
    r = d[d < 60].max()  # this star's clipped core only
    assert abs(a["r_in"] - r) <= 1.5
    assert a["r_out"] > t[1]["r_out"] > t[1]["r_in"]  # the brighter halo reaches further


def test_find_ray_stars_needs_min_clip_px(clipped_field):
    img, stars, sat = clipped_field
    assert len(rays.find_ray_stars(img, stars, sat=[sat] * 3, noise=1.0, settings=rays.RayFindSettings(min_clip_px=60))) == 0


def test_protect_mask_covers_the_other_catalogue_stars_by_magnitude_not_the_star_itself():
    stars = {"x": np.array([100.0, 150.0, 100.0, 160.0]), "y": np.array([100.0, 100.0, 150.0, 160.0]), "g": np.array([2.0, 5.0, 7.0, 10.0])}
    m = rays.protect_mask((300, 300), stars, 100, 100, 120)
    assert not m[100, 100]
    assert m[100, 150 + 31] and not m[100, 150 + 33]  # G < 6: 32 px
    assert m[150 + 19, 100] and not m[150 + 21, 100]  # G < 8: 20 px
    assert m[160, 160 + 8] and not m[160, 160 + 10]  # fainter: 9 px


def test_find_ray_stars_centres_on_the_clipped_core_when_the_catalogue_lacks_the_bright_star(clipped_field):
    """Gaia lacks some of the brightest stars: a faint catalogue star 4 px off inside the clipped core must not move
    the ray centre there (Hyades, 23 Dec: a G 11.9 entry took a bright star's core)."""
    img, stars, sat = clipped_field
    stars = {"x": np.array([204.0, 420.0]), "y": np.array([197.0, 380.0]), "g": np.array([11.9, 4.5])}  # no entry for (200, 200)
    t = rays.find_ray_stars(img, stars, sat=[sat] * 3, noise=1.0)
    a = t[t["g"] == 11.9][0]
    assert abs(a["x"] - 200) < 1.0 and abs(a["y"] - 200) < 1.0


@pytest.mark.parametrize("protected", [True, False])
def test_derays_digs_no_hole_between_stars_lined_up_on_a_radius(protected, ray_field):
    """A chain of small stars along one radius reads as a ray to the radial median; the sky between them must keep its
    light (Pleiades, 23 Dec: a dark blue dot among Alcyone's companions, 1 of 2.3 sky units taken)."""
    f = ray_field()
    yy, xx = f["yy"], f["xx"]
    a = np.radians(250)  # no ray here
    pts = [(CX + r * np.cos(a), CY + r * np.sin(a)) for r in (95, 107, 119, 131, 143)]
    chain = sum(150 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 2.0**2)) for x, y in pts)
    img = (f["img"] + chain).astype(np.float32)
    discs = np.zeros((H, W), bool)
    for x, y in pts:
        discs |= np.hypot(xx - x, yy - y) < 5
    out = rays.derays(img, CX, CY, 16, 170, protect=discs if protected else None)
    th = np.arctan2(yy - CY, xx - CX)
    gaps = (np.abs(np.angle(np.exp(1j * (th - a)))) * f["rr"] < 1.5) & (f["rr"] > 97) & (f["rr"] < 141) & ~discs
    assert (f["base"] - out)[gaps].max() < 0.05 * f["base"][gaps].min()  # nothing ends below the background


def test_derays_stars_clears_each_listed_star_and_keeps_the_catalogue_stars(ray_field):
    from astropy.table import Table

    f = ray_field()
    todo = Table({"x": [float(CX)], "y": [float(CY)], "g": [1.0], "r_in": [16.0], "r_out": [170]})
    stars = {"x": np.array([CX, CX + 80.0]), "y": np.array([CY, CY - 50.0]), "g": np.array([1.0, 9.0])}
    out = rays.derays_stars(f["img"], todo, stars)
    ring = (f["rr"] > 30) & (f["rr"] < 140)
    left = np.abs(out - f["base"] - f["star"] - f["streak"])[ring].sum() / f["rays"][ring].sum()
    sw = (f["xx"] - 280) ** 2 + (f["yy"] - 150) ** 2 < 36
    keep_star = (out - f["base"])[sw].sum() / (f["star"] + f["rays"])[sw].sum()
    assert left < 0.3 and keep_star > 0.95


def test_derays_stars_with_nothing_to_do_returns_a_copy(ray_field):
    from astropy.table import Table

    img = ray_field()["img"]
    none = Table(names=("x", "y", "g", "r_in", "r_out"), dtype=(float, float, float, float, int))
    out = rays.derays_stars(img, none, {"x": np.array([]), "y": np.array([]), "g": np.array([])})
    assert out.dtype == np.float32 and np.array_equal(out, img) and not np.shares_memory(out, img)


def test_derays_star_off_the_frame_changes_nothing(ray_field):
    img = ray_field()["img"]
    out = rays.derays(img, -500, -500, 16, 170)
    assert np.array_equal(out, img) and not np.shares_memory(out, img)


def test_derays_leaves_an_all_nan_channel_alone_and_derays_the_others(ray_field):
    img = ray_field()["img"]
    rgb = np.dstack([img, img, np.full(img.shape, np.nan, np.float32)])
    out = rays.derays(rgb, CX, CY, 16, 170)
    assert np.isnan(out[..., 2]).all()
    np.testing.assert_allclose(out[..., 0], rays.derays(img, CX, CY, 16, 170), rtol=1e-6)


def test_find_ray_stars_rejects_bad_parameters(clipped_field):
    img, stars, sat = clipped_field
    with pytest.raises(ValueError, match="noise"):
        rays.find_ray_stars(img, stars, sat=[sat] * 3, noise=0.0)
    for bad in ({"max_r": 0}, {"min_clip_px": 0}, {"extent_sigma": 0}, {"sky_ring_px": 0}, {"max_r": 5, "sky_ring_px": 10}):
        with pytest.raises(ValueError):
            rays.RayFindSettings(**bad)


def test_protect_mask_guards_the_stars_whose_disc_reaches_the_zone_and_not_the_ray_star():
    """A G 5 star 30 px outside the zone still reaches into it with its 32 px disc; a G 9 star there (9 px disc) does
    not; the ray star's own catalogue entry is never protected."""
    stars = {"x": np.array([200.0, 200.0 + 100 + 30, 200.0 - 100 - 30, 202.0]), "y": np.full(4, 200.0), "g": np.array([1.0, 5.0, 9.0, 1.0])}
    m = rays.protect_mask((401, 401), stars, 200.0, 200.0, 100)
    assert m[200, 330 - 25] and not m[200, 70 + 5]
    assert not m[200, 200] and not m[200, 202]
