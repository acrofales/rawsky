# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import sys
import warnings

import numpy as np
import pytest

from rawsky import debayer
from rawsky.debayer import bilinear

PATTERNS = list(debayer.BayerPattern)


@pytest.fixture
def mosaic():
    """make(rgb, pattern) -> the CFA mosaic a camera with that Bayer pattern records of an RGB image."""

    def make(rgb, pattern):
        yy, xx = np.mgrid[: rgb.shape[0], : rgb.shape[1]]
        site = np.array(["RGB".index(c) for c in pattern]).reshape(2, 2)[yy % 2, xx % 2]
        return np.take_along_axis(rgb, site[..., None], 2)[..., 0].astype(np.float32)

    return make


@pytest.mark.parametrize("pattern", PATTERNS)
@pytest.mark.parametrize("centre", [(30, 30), (30.4, 29.7), (31, 30)])
def test_star_keeps_its_flux_in_every_channel(mosaic, pattern, centre):
    """Red at half of green, as unbalanced raw data has it: Siril's methods make this star 16 % too red."""
    yy, xx = np.mgrid[:60, :60]
    colour = np.array([0.5, 1, 0.65])
    star = np.exp(-((yy - centre[0]) ** 2 + (xx - centre[1]) ** 2) / 2 / 1.3**2)
    out = bilinear(mosaic(star[..., None] * colour, pattern), pattern)
    np.testing.assert_allclose(out.sum((0, 1)), 2 * np.pi * 1.3**2 * colour, rtol=0.01)


@pytest.mark.parametrize("pattern", PATTERNS)
@pytest.mark.parametrize("shape", [(20, 20), (21, 19)])
def test_flat_field_is_exact_up_to_the_edges(mosaic, pattern, shape):
    rgb = np.broadcast_to([-10.0, 20.0, 30.0], (*shape, 3))
    out = bilinear(mosaic(rgb, pattern), pattern)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, rgb)


def test_measured_values_stay_as_they_are():
    cfa = np.random.default_rng(0).normal(0, 1, (12, 12)).astype(np.float32)
    out = bilinear(cfa, "RGGB")
    np.testing.assert_array_equal(out[0::2, 0::2, 0], cfa[0::2, 0::2])
    np.testing.assert_array_equal(out[0::2, 1::2, 1], cfa[0::2, 1::2])
    np.testing.assert_array_equal(out[1::2, 0::2, 1], cfa[1::2, 0::2])
    np.testing.assert_array_equal(out[1::2, 1::2, 2], cfa[1::2, 1::2])


@pytest.mark.parametrize("pattern", ["", "RGB", "RRGB", "RGGX", "GGRB", None])
def test_unknown_pattern_is_refused(pattern):
    with pytest.raises(ValueError, match="pattern"):
        bilinear(np.ones((4, 4), np.float32), pattern)


def test_wrong_input_is_refused():
    with pytest.raises(ValueError, match="2-D"):
        bilinear(np.ones((4, 4, 3), np.float32), "RGGB")
    with pytest.raises(TypeError, match="float"):  # calibrate first: integers clip the sky
        bilinear(np.ones((4, 4), np.uint16), "RGGB")


def test_bayer_pattern_is_a_str_enum():
    assert [str(p) for p in debayer.BayerPattern] == ["RGGB", "BGGR", "GRBG", "GBRG"]
    assert debayer.BayerPattern("RGGB") is debayer.BayerPattern.RGGB == "RGGB"


def test_pattern_as_a_plain_string_gives_the_same_result():
    cfa = np.random.default_rng(0).random((8, 10), np.float32)
    np.testing.assert_array_equal(debayer.bilinear(cfa, "GBRG"), debayer.bilinear(cfa, debayer.BayerPattern.GBRG))


def test_unknown_pattern_lists_the_valid_ones():
    with pytest.raises(ValueError, match="RGGB, BGGR, GRBG, GBRG"):
        debayer.bilinear(np.zeros((4, 4), np.float32), "RGBG")


@pytest.fixture(scope="module")
def colour_demosaicing():
    """Without matplotlib, `colour` puts MagicMock modules in sys.modules; they would break astropy in later tests."""
    before = set(sys.modules)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # colour warns on import when matplotlib is absent
        cd = pytest.importorskip("colour_demosaicing")
    for name in set(sys.modules) - before:
        if type(sys.modules[name]).__name__ == "MagicMock":
            del sys.modules[name]
    return cd


@pytest.mark.parametrize("pattern", PATTERNS)
def test_matches_the_reference_bilinear(pattern, colour_demosaicing):
    """Textbook bilinear: the same result as colour-demosaicing (Losson et al. 2010) away from the 1 px border,
    where they reflect the edge pixel and we do not."""
    cd = colour_demosaicing
    cfa = np.random.default_rng(3).random((40, 50)).astype(np.float32) * 1000
    ref = cd.demosaicing_CFA_Bayer_bilinear(cfa.astype(np.float64), str(pattern))
    np.testing.assert_allclose(bilinear(cfa, pattern)[1:-1, 1:-1], ref[1:-1, 1:-1], rtol=1e-5, atol=1e-3)


@pytest.mark.parametrize("height", [64, 63])
def test_the_headers_pattern_holds_for_the_array_read_fits_returns(tmp_path, height):
    """rawsky's own round trip keeps the pattern on the array it was written for, even and odd heights. That Siril
    reads BAYERPAT the same way is a Siril-marked test (test_siril_integration, decided by the even height); on G9 raws, Siril's converted CFA
    after read_fits also equalled rawpy's raw image (measured with Siril 1.4.5, not a test here)."""
    from rawsky import siril

    cfa = np.full((height, 64), 10.0, np.float32)
    cfa[0::2, 0::2] = 100.0  # red sites of an RGGB sensor, top-down
    siril.write_fits(tmp_path / "cfa.fit", cfa, bayer=debayer.BayerPattern.RGGB)
    data, hdr = siril.read_fits(tmp_path / "cfa.fit")
    rgb = debayer.bilinear(data, hdr["BAYERPAT"])
    r, g, b = (rgb[2:-2, 2:-2, c].mean() for c in range(3))
    assert r == pytest.approx(100.0) and g == pytest.approx(10.0) and b == pytest.approx(10.0)


def test_bilinear_matches_opencv_away_from_the_edge():
    """As bilinear documents: OpenCV's BayerBG2RGB (its RGGB) gives the same on uniform random 16-bit data, 2 px in
    from the edge, to its integer rounding (0.5 counts)."""
    import cv2

    cfa = np.random.default_rng(1).integers(0, 60000, (200, 300)).astype(np.uint16)
    ours = bilinear(cfa.astype(np.float32), "RGGB")
    cv = cv2.cvtColor(cfa, cv2.COLOR_BayerBG2RGB).astype(np.float32)
    assert np.abs(ours - cv)[2:-2, 2:-2].max() <= 0.5
