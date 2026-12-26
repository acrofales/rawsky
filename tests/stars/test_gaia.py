# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import numpy as np
import pytest
from astropy.table import Table
from astropy.wcs import WCS
from numpy.polynomial.polynomial import polyval

from rawsky.stars import gaia as G


def _cached(t, cache, g_max=99.0):
    """Write a cache by hand: it says what it holds (here the whole sky to `g_max`), as one rawsky wrote would."""
    t.meta.update(g_max=g_max, ra=0.0, dec=0.0, radius=180.0)
    t.write(cache)


@pytest.fixture
def wcs():
    """A 1000 x 1000 px TAN plate solution at 2"/px, centred on RA 60, Dec 20."""
    shape, scale, ra, dec = (1000, 1000), 2.0, 60.0, 20.0
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [ra, dec]
    w.wcs.crpix = [shape[1] / 2 + 0.5, shape[0] / 2 + 0.5]
    w.wcs.cdelt = [-scale / 3600, scale / 3600]
    return w


def test_stars_applies_proper_motion_from_the_cache(tmp_path, wcs):
    cache = tmp_path / "gaia.ecsv"
    _cached(Table(
        {
            "ra": [60.0, 60.0, 60.1, 75.0],
            "dec": [20.0, 20.01, 20.0, 20.0],
            "pmra": [0.0, 0.0, 0.0, 0.0],
            "pmdec": [0.0, 100.0, np.nan, 0.0],  # mas/yr; NaN = no proper motion in Gaia (2-parameter solution)
            "phot_g_mean_mag": [10.0, 11.0, 12.0, 9.0],
            "bp_rp": [0.8, 1.2, np.nan, 0.5],
            "phot_bp_rp_excess_factor": [1.2, 1.25, np.nan, 1.2],
        }
    ), cache)
    w = wcs.to_header()
    s16 = G.stars(w, (1000, 1000), g_max=13, epoch=2016.0, cache=cache)
    s26 = G.stars(w, (1000, 1000), g_max=13, epoch=2026.0, cache=cache)
    assert len(s26) == 3  # the star 15 degrees away is off the frame
    assert set(s26.colnames) >= {"x", "y", "g", "bp_rp", "excess"}
    dy = s26["y"][1] - s16["y"][1]
    assert abs(dy + 0.5) < 0.01  # 100 mas/yr x 10 yr = 1 arcsec = 0.5 px north: up, -y in top-down pixels
    assert abs(s26["x"][1] - s16["x"][1]) < 0.01
    assert abs(s26["y"][2] - s16["y"][2]) < 1e-6  # no proper motion: does not move
    assert abs(s26["x"][0] - 499.5) < 1e-6 and abs(s26["y"][0] - 499.5) < 1e-6


def test_stars_land_on_the_stars_of_a_frame_read_with_read_fits(tmp_path, wcs):
    """Siril's FITS are stored bottom-up with a plate solution in those pixels; `read_fits` returns them top-down.
    The catalogue's x, y must be the top-down array's, or every star step measures empty sky."""
    from rawsky import siril

    img = np.full((1000, 1000), 10.0, np.float32)
    img[150, 300] = 1000.0  # a star near the top, in the top-down array
    siril.write_fits(tmp_path / "solved.fit", img, header=wcs.to_header())
    data, hdr = siril.read_fits(tmp_path / "solved.fit")
    sky = WCS(hdr).pixel_to_world(300, 1000 - 1 - 150)  # the star in the file's own (bottom-up) pixels
    cache = tmp_path / "gaia.ecsv"
    _cached(Table({"ra": [sky.ra.deg], "dec": [sky.dec.deg], "pmra": [0.0], "pmdec": [0.0], "phot_g_mean_mag": [10.0],
                   "bp_rp": [0.8], "phot_bp_rp_excess_factor": [1.2]}), cache)
    s = G.stars(hdr, data.shape, g_max=13, epoch=2016.0, cache=cache)
    row, col = np.unravel_index(np.argmax(data), data.shape)
    assert (row, col) == (150, 300)
    assert s["x"][0] == pytest.approx(col, abs=1e-6) and s["y"][0] == pytest.approx(row, abs=1e-6)


def test_world_to_pixel_gives_top_down_pixels(wcs):
    from astropy.coordinates import SkyCoord

    from rawsky import siril

    c = SkyCoord(*wcs.wcs_pix2world([[300.0, 849.0]], 0)[0], unit="deg")  # bottom-up row 849 = top-down row 150
    x, y = siril.world_to_pixel(wcs.to_header(), c, 1000)
    assert x == pytest.approx(300) and y == pytest.approx(150)


def test_world_to_pixel_leaves_a_top_down_file_as_it_is(tmp_path, wcs):
    """Some capture software writes ROWORDER = TOP-DOWN: read_fits does not turn those rows over, so the plate
    solution is already in the array's pixels."""
    from astropy.io import fits

    from rawsky import siril

    img = np.full((1000, 1000), 10.0, np.float32)
    img[150, 300] = 1000.0
    h = wcs.to_header()
    h["ROWORDER"] = "TOP-DOWN"
    fits.PrimaryHDU(img, h).writeto(tmp_path / "td.fit")  # stored as given: row 0 first
    data, hdr = siril.read_fits(tmp_path / "td.fit")
    assert data[150, 300] == 1000.0
    sky = WCS(hdr).pixel_to_world(300, 150)
    x, y = siril.world_to_pixel(hdr, sky, data.shape[0])
    assert x == pytest.approx(300) and y == pytest.approx(150)


def test_stars_keeps_stars_just_off_the_edge_for_the_fit(tmp_path, wcs):
    cache = tmp_path / "gaia.ecsv"
    dec_edge = 20.0 + (500 + 20) * 2.0 / 3600  # 20 px beyond the top edge
    _cached(Table(
        {
            "ra": [60.0],
            "dec": [dec_edge],
            "pmra": [0.0],
            "pmdec": [0.0],
            "phot_g_mean_mag": [10.0],
            "bp_rp": [0.8],
            "phot_bp_rp_excess_factor": [1.2],
        }
    ), cache)
    s = G.stars(wcs.to_header(), (1000, 1000), g_max=13, epoch=2016.0, cache=cache)
    assert len(s) == 1 and s["y"][0] < 0  # above the top row of the top-down array



def test_stars_refuses_a_cache_shallower_than_asked(tmp_path, wcs):
    """A cache fetched to G 12 cannot serve g_max 13: the fit would silently miss its faint stars."""
    cache = tmp_path / "gaia.ecsv"
    t = Table({"ra": [60.0], "dec": [20.0], "pmra": [0.0], "pmdec": [0.0], "phot_g_mean_mag": [10.0], "bp_rp": [0.8], "phot_bp_rp_excess_factor": [1.2]})
    _cached(t, cache, g_max=12.0)
    assert len(G.stars(wcs.to_header(), (1000, 1000), g_max=12, epoch=2016.0, cache=cache)) == 1
    with pytest.raises(ValueError, match="G <= 12"):
        G.stars(wcs.to_header(), (1000, 1000), g_max=13, epoch=2016.0, cache=cache)


def test_blended_flags_excess_and_close_bright_neighbours():
    bp = np.array([1.0, 1.0, 1.0, 1.0])
    f_ok = polyval(1.0, G._C_STAR_PIECES[1][1])  # expected excess of a clean star at BP-RP 1.0
    stars = Table(
        {
            "x": [100.0, 300.0, 500.0, 501.0],
            "y": [100.0, 300.0, 500.0, 500.0],
            "g": [12.0, 12.0, 13.0, 12.0],
            "bp_rp": bp,
            "excess": [f_ok, f_ok + 0.2, f_ok, f_ok],
        }
    )
    b = G.blended(stars, pixel_scale=1.9)
    # star 1: excess far beyond 3 sigma; star 2: a brighter star 1.9 arcsec away; star 3 is that brighter star
    # (its neighbour is 1 mag fainter: 40 % of its flux, so it is blended too)
    assert b.tolist() == [False, True, True, True]


def test_blended_thresholds_are_parameters():
    f_ok = polyval(1.0, G._C_STAR_PIECES[1][1])
    stars = Table({"x": [100.0, 500.0, 501.0], "y": [100.0, 500.0, 500.0], "g": [12.0, 12.0, 13.0], "bp_rp": [1.0] * 3, "excess": [f_ok + 0.2, f_ok, f_ok]})
    assert G.blended(stars, pixel_scale=1.9).tolist() == [True, True, True]
    # a 1e3-sigma cut keeps star 0; with dmag 0.5 the bright star of the pair ignores its 1 mag fainter neighbour,
    # while the faint one still has a brighter neighbour
    assert G.blended(stars, pixel_scale=1.9, n_sigma=1e3, dmag=0.5).tolist() == [False, False, True]


def test_stars_queries_the_archive_once_and_caches_what_it_got(tmp_path, wcs, monkeypatch):
    """Without a cache: one query for the cone over the frame and its margin, masked values as NaN, the result
    written with its depth; the next call reads the cache and does not query."""
    import re
    import sys
    import types

    from astropy.table import MaskedColumn

    queries = []
    rows = Table(
        {
            "ra": [60.0, 60.01],
            "dec": [20.0, 20.0],
            "pmra": [0.0, 0.0],
            "pmdec": [0.0, 0.0],
            "phot_g_mean_mag": [10.0, 12.0],
            "bp_rp": MaskedColumn([0.8, 0.0], mask=[False, True]),
            "phot_bp_rp_excess_factor": [1.2, 1.2],
        }
    )

    def launch_job_async(q):
        queries.append(q)
        return types.SimpleNamespace(get_results=lambda: rows)

    archive = types.ModuleType("astroquery.gaia")
    archive.Gaia = types.SimpleNamespace(launch_job_async=launch_job_async)
    monkeypatch.setitem(sys.modules, "astroquery", types.ModuleType("astroquery"))
    monkeypatch.setitem(sys.modules, "astroquery.gaia", archive)
    cache = tmp_path / "gaia.ecsv"
    s = G.stars(wcs.to_header(), (1000, 1000), g_max=13, epoch=2016.0, cache=cache)
    assert len(queries) == 1
    centre_ra, centre_dec, rad = map(float, re.search(r"CIRCLE\('ICRS', ([\d.]+), ([\d.]+), ([\d.]+)\)", queries[0]).groups())
    assert (centre_ra, centre_dec) == (60.0, 20.0)
    assert 0.42 < rad < 0.44  # half the diagonal of the frame and its 45 px margin, at 2"/px
    assert "phot_g_mean_mag <= 13.000" in queries[0]
    s.sort("g")
    assert s["bp_rp"][0] == 0.8 and np.isnan(s["bp_rp"][1])
    meta = Table.read(cache).meta
    assert meta["g_max"] == 13
    assert (meta["ra"], meta["dec"], meta["radius"]) == (centre_ra, centre_dec, rad)  # exactly the circle queried
    assert rad >= 0.42  # rounded up, never below what the frame needs
    again = G.stars(wcs.to_header(), (1000, 1000), g_max=13, epoch=2016.0, cache=cache)
    assert len(queries) == 1 and len(again) == 2


def test_without_astroquery_or_a_cache_the_error_says_how_to_install(monkeypatch, wcs):
    import builtins

    real = builtins.__import__

    def no_astroquery(name, *args, **kw):
        if name.startswith("astroquery"):
            raise ModuleNotFoundError("No module named 'astroquery'")
        return real(name, *args, **kw)

    monkeypatch.setattr(builtins, "__import__", no_astroquery)
    with pytest.raises(ImportError, match=r"rawsky\[gaia\]"):
        G.stars(wcs.to_header(), (1000, 1000), g_max=13, epoch=2016.0)


def test_stars_refuses_a_cache_written_for_another_field(tmp_path, wcs, monkeypatch):
    """A cache holds the circle it was queried for: the same frame reads it back, another target or a wider margin
    raises instead of silently losing stars."""
    import sys
    import types

    rows = Table({"ra": [60.0], "dec": [20.0], "pmra": [0.0], "pmdec": [0.0], "phot_g_mean_mag": [10.0],
                  "bp_rp": [0.8], "phot_bp_rp_excess_factor": [1.2]})
    archive = types.ModuleType("astroquery.gaia")
    archive.Gaia = types.SimpleNamespace(launch_job_async=lambda q: types.SimpleNamespace(get_results=lambda: rows))
    monkeypatch.setitem(sys.modules, "astroquery", types.ModuleType("astroquery"))
    monkeypatch.setitem(sys.modules, "astroquery.gaia", archive)
    cache = tmp_path / "gaia.ecsv"
    hdr = wcs.to_header()
    assert len(G.stars(hdr, (1000, 1000), g_max=13, epoch=2016.0, cache=cache)) == 1
    assert len(G.stars(hdr, (1000, 1000), g_max=13, epoch=2016.0, cache=cache)) == 1  # same frame: from the cache
    elsewhere = hdr.copy()
    elsewhere["CRVAL1"], elsewhere["CRVAL2"] = 10.68, 41.27
    with pytest.raises(ValueError, match="does not cover"):
        G.stars(elsewhere, (1000, 1000), g_max=13, epoch=2016.0, cache=cache)
    with pytest.raises(ValueError, match="does not cover"):
        G.stars(hdr, (1000, 1000), g_max=13, epoch=2016.0, cache=cache, margin=200)


def test_stars_refuses_a_cache_that_does_not_say_what_it_holds(tmp_path, wcs):
    """Without its depth and circle a cache could be another target's (0 stars, no error): refused, not trusted."""
    cache = tmp_path / "gaia.ecsv"
    t = Table({"ra": [60.0], "dec": [20.0], "pmra": [0.0], "pmdec": [0.0], "phot_g_mean_mag": [10.0], "bp_rp": [0.8], "phot_bp_rp_excess_factor": [1.2]})
    t.meta["g_max"] = 13.0  # what rawsky wrote before it recorded the circle
    t.write(cache)
    with pytest.raises(ValueError, match="does not say.*delete it"):
        G.stars(wcs.to_header(), (1000, 1000), g_max=13, epoch=2016.0, cache=cache)


def test_blended_takes_a_structured_array():
    st = np.zeros(2, [("x", float), ("y", float), ("g", float), ("bp_rp", float), ("excess", float)])
    st["x"], st["g"], st["bp_rp"] = [0.0, 500.0], [12.0, 12.0], [1.0, 1.0]
    st["excess"] = 1.2 + polyval(1.0, [0.0, 0.0])  # irrelevant here: only the call shape is tested
    assert G.blended(st, pixel_scale=2.0).shape == (2,)
    with pytest.raises(ValueError, match="needs columns"):
        G.blended(st[["x", "y", "g"]], pixel_scale=2.0)
