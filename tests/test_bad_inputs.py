# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""The usual wrong inputs (one channel for RGB, mismatched pairs, missing table columns, a 2x2 for a 3x3) raise a
ValueError that names the argument and what it should be, not numpy's broadcast or axis errors."""

import numpy as np
import pytest
from astropy.table import Table

from rawsky import hdr as H
from rawsky import pattern as P
from rawsky import siril as SI
from rawsky import streaks as S
from rawsky import subexp as X
from rawsky import transparency as T
from rawsky.stars import checks as K
from rawsky.stars import colour as C
from rawsky.stars import gaia as G
from rawsky.stars import psf as PS
from rawsky.stars import rays as R

rgb = np.full((200, 200, 3), 0.1, np.float32)
mono = rgb[..., 1].copy()
no_g = Table({"x": [50.0], "y": [50.0]})
xy = np.array([[50.0, 50.0]])

CASES = {
    "valid_ramp one channel": (lambda: H.valid_ramp(mono, 1.0), r"img must be \(H, W, 3\)"),
    "fit_scale pairs": (lambda: H.fit_scale(rgb, rgb[:100], mono, mono[:100]), "one shape"),
    "merge layer not a triple": (lambda: H.merge([rgb], 1.0), r"\(image, exposure s, minutes\)"),
    "merge layer shapes": (lambda: H.merge([(rgb, 10.0, 1.0), (rgb[:100], 30.0, 1.0)], 1.0), "one shape"),
    "sub_residual RGB for the CFA": (lambda: P.sub_residual(rgb, "RGGB", rgb, np.ones((200, 200), bool)), r"cfa must be \(H, W\)"),
    "sub_residual ok shape": (lambda: P.sub_residual(mono, "RGGB", rgb, np.ones((100, 100), bool)), "one shape"),
    "stack_to_sensor 2x2": (lambda: P.stack_to_sensor(mono, np.eye(2), (200, 200)), "3x3"),
    "find RGB": (lambda: S.find(rgb, 0.0, 50.0), r"residual must be \(H, W\)"),
    "residual pairs": (lambda: S.residual(mono, mono[:100], np.zeros((200, 200), bool)), "one shape"),
    "pair_noise pairs": (lambda: X.pair_noise(mono, mono[:100]), "one shape"),
    "star_flux RGB": (lambda: T.star_flux(rgb, xy), r"img must be \(H, W\)"),
    "star_flux one position flat": (lambda: T.star_flux(mono, np.array([50.0, 50.0])), r"xy must be \(N, 2\)"),
    "transparency.measure 2x2": (lambda: T.measure(mono, xy, [1.0], np.eye(2)), "3x3"),
    "glow one channel": (lambda: K.glow(mono, xy), r"img must be \(H, W, 3\)"),
    "colour_t flat": (lambda: C.colour_t(np.ones(3)), r"flux must be \(N, 3\)"),
    "sun_white lengths": (lambda: C.sun_white(np.zeros(10), np.zeros(5), np.zeros(10)), "one length"),
    "sun_gains lengths": (lambda: C.sun_gains(np.ones((10, 3)), np.zeros(5), np.zeros(10)), "one length"),
    "Painter.apply one channel": (lambda: C.Painter.apply(mono, np.zeros((200, 200))), r"star_layer must be \(H, W, 3\)"),
    "colour_stars one channel": (lambda: C.colour_stars(mono, no_g, score_g_max=12), r"img must be \(H, W, 3\)"),
    "colour_stars no bp_rp": (lambda: C.colour_stars(rgb, Table({"x": [1.0], "y": [1.0], "g": [9.0]}), score_g_max=12), "bp_rp"),
    "sky one channel": (lambda: PS.sky(mono, xy), r"img must be \(H, W, 3\)"),
    "sky one position flat": (lambda: PS.sky(rgb, np.array([50.0, 50.0])), r"xy must be \(N, 2\)"),
    "Psf.measure one channel": (lambda: PS.Psf.measure(mono, no_g), r"img must be \(H, W, 3\)"),
    "Psf.measure no g": (lambda: PS.Psf.measure(rgb, no_g), "needs columns.*'g'"),
    "blended no columns": (lambda: G.blended(Table({"x": [1.0]}), pixel_scale=1.0), "needs columns"),
    "find_ray_stars no g": (lambda: R.find_ray_stars(rgb, no_g, sat=1.0, noise=0.01), "needs columns.*'g'"),
    "find_ray_stars dict no g": (lambda: R.find_ray_stars(rgb, {"x": [50.0], "y": [50.0]}, sat=1.0, noise=0.01), "needs columns.*'g'"),
    "bad_mask RGB": (lambda: P.bad_mask(rgb, 0.5), r"stack_g must be \(H, W\)"),
    "ok_mask RGB bad": (lambda: P.ok_mask(rgb, np.eye(3), (200, 200)), r"bad must be \(H, W\)"),
    "corrected_dark RGB": (lambda: P.corrected_dark(rgb, mono), r"dark must be \(H, W\)"),
    "corrected_dark pairs": (lambda: P.corrected_dark(mono, mono[:100]), "one shape"),
    "combine pairs": (lambda: P.combine(mono, mono[:100], mono, mono[:100]), "one shape"),
    "green_sites RGB": (lambda: X.green_sites(rgb, "RGGB", patch=(slice(0, 100), slice(0, 100))), r"cfa must be \(H, W\)"),
    "measure flux per star": (lambda: T.measure(mono, np.array([[50.0, 50.0], [100.0, 100.0]]), [1.0], np.eye(3)), "one length"),
    "report_card nn length": (lambda: K.report_card(np.zeros(10), np.zeros(10), white=0.0, nn=np.zeros(3)), "one length"),
    "glow positions": (lambda: K.glow(rgb, np.array([[50.0, 60.0, 70.0], [50.0, 60.0, 70.0]])), r"stars_xy must be \(N, 2\)"),
    "shrink lengths": (lambda: C.shrink(np.zeros(10), np.ones((5, 3)), np.ones(10), np.ones(3)), "one length"),
    "Painter.apply t_map": (lambda: C.Painter.apply(rgb, np.zeros((100, 100))), "one shape"),
    "wrong_matches 2x2": (lambda: SI.wrong_matches([np.eye(3), np.eye(2)], (100, 100)), r"mats\[1\]"),
}


@pytest.mark.parametrize("case", CASES)
def test_a_wrong_input_says_which_argument_and_what_it_should_be(case):
    call, match = CASES[case]
    with pytest.raises(ValueError, match=match):
        call()
