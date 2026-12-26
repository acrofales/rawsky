# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Debayering that keeps the colour of stars in data that is not white-balanced.

Use it on calibrated CFA subs (Siril's ``preprocess`` without ``-debayer``), before registration, and hand Siril
the debayered RGB frames to register and stack. See `bilinear` for why Siril's own debayer is not used for stars.

Where it fails: a wrong Bayer pattern puts the colours on the wrong pixels without an error (pass the header's BAYERPAT, read with
`rawsky.siril.read_fits`). Bilinear interpolation softens detail at the pixel scale; it is chosen to keep each
star's flux in every channel, not for sharpness.

Usage
-----
>>> cfa, hdr = siril.read_fits("pp_light_00001.fit")  # calibrated, still CFA
>>> rgb = debayer.bilinear(cfa, hdr["BAYERPAT"])  # the header's pattern holds for the read_fits array
>>> siril.write_fits("db_pp_light_00001.fit", rgb, hdr)  # BAYERPAT dropped: it is RGB now
"""

from enum import StrEnum

import cv2
import numpy as np

_RB = np.float32([[1, 2, 1], [2, 4, 2], [1, 2, 1]]) / 4
_G = np.float32([[0, 1, 0], [1, 4, 1], [0, 1, 0]]) / 4


class BayerPattern(StrEnum):
    """Colour of the 2x2 sites, row by row from the top left, as FITS BAYERPAT writes it."""

    RGGB = "RGGB"
    BGGR = "BGGR"
    GRBG = "GRBG"
    GBRG = "GBRG"


def bilinear(cfa, pattern: BayerPattern | str) -> np.ndarray:
    """Calibrated CFA frame (H, W) -> float32 RGB (H, W, 3): missing values are the mean of their neighbours
    of the same colour.

    Textbook bilinear: each channel uses its own pixels only, so a star keeps its flux in every channel
    (same kernels as colour-demosaicing's `demosaicing_CFA_Bayer_bilinear`, Losson et al. 2010; tested). OpenCV's
    ``cv2.COLOR_BayerBG2RGB`` (its name for RGGB) gives the same 2 px in from the frame edge (within its rounding, 0.5
    counts, on uniform random 16-bit data, tested; the edge was not compared), but takes 8- or 16-bit integers only: Siril's 32-bit float subs would have to be
    quantised first.
    Every Siril 1.4.5 debayer (`-debayer`) rebuilds red and blue from green detail and a smoothed colour
    difference, assuming colour changes slowly. That includes Siril's "bilinear", which is not bilinear: it
    calls librtprocess's `bayerfast_demosaic` (gradient-weighted green, R = G - mean(G - R)), a preview method. A star is 2-3 px across, so its colour
    is smoothed towards the sky's. Measured 20 Dec 2026 on a G9 M42 2.5 s layer, against the raw counts:

    - raw (red ~ half of green): stars 3-13 % too red;
    - white-balanced first, then debayered, then the balance undone: blue, orange and H-alpha stars
      still 4-19 % too close to white. White balance removes the camera's cast, not the star's colour.

    Smooth nebula is not affected. The price is a little sharpness: stars about 4 % larger than with
    Siril's RCD on one sub, 1.4 % in radius after registration and stacking.

    Mask streaks after this step: a zero in the CFA frame would be averaged into its neighbours.

    Parameters
    ----------
    pattern
        a BayerPattern, or the header's BAYERPAT as it is (a str), for a frame from `siril.read_fits` that Siril converted from raw.
    """
    cfa = np.asarray(cfa)
    if cfa.ndim != 2:
        raise ValueError(f"cfa must be 2-D (not debayered yet), got shape {cfa.shape}")
    if cfa.dtype.kind != "f":
        raise TypeError(f"calibrated float data only, got {cfa.dtype}")
    try:
        pattern = BayerPattern(pattern)
    except ValueError:
        raise ValueError(f"pattern must be one of {', '.join(BayerPattern)}, got {pattern!r}") from None
    out = np.empty((*cfa.shape, 3), np.float32)
    for c, name in enumerate("RGB"):
        own = np.zeros(cfa.shape, np.float32)
        for i, site in enumerate(pattern):
            if site == name:
                own[i // 2 :: 2, i % 2 :: 2] = cfa[i // 2 :: 2, i % 2 :: 2]
        out[..., c] = cv2.filter2D(own, -1, _G if name == "G" else _RB, borderType=cv2.BORDER_REFLECT_101)
    return out
