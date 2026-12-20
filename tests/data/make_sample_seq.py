# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Throwaway generator for tests/data/sample.seq (astropy + subprocess only).

Usage: python make_sample_seq.py WORKDIR   (RAWSKY_SIRIL must point at siril-cli)
Frame 0 is the reference, frames 1-3 are shifted by (+7, +3) px (x, y, top-down),
frame 4 is blank. FITS rows are written bottom-up, as Siril expects.
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

H = W = 200
_rng = np.random.default_rng(4)  # asymmetric pattern, top-down (x, y, amp)
STARS = [(_rng.uniform(25, 160), _rng.uniform(25, 160), _rng.uniform(0.4, 1.0)) for _ in range(25)]


def frame(dx, dy):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    img = np.zeros((H, W))
    for x, y, a in STARS:
        img += a * 0.5 * np.exp(-((xx - x - dx) ** 2 + (yy - y - dy) ** 2) / (2 * 1.8**2))
    return img.astype(np.float32)


def main(work):
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    shifts = [(0, 0), (7, 3), (7, 3), (7, 3), None]
    for i, s in enumerate(shifts, 1):
        img = np.zeros((H, W), np.float32) if s is None else frame(*s)
        hdr = fits.Header()
        hdr["ROWORDER"] = "BOTTOM-UP"
        fits.writeto(work / f"f_{i:05d}.fit", img[::-1].copy(), hdr, overwrite=True)
    (work / "s.ssf").write_text("requires 1.4.0\nset32bits\nconvert f\nregister f_\n")
    siril = os.environ["RAWSKY_SIRIL"]
    r = subprocess.run([siril, "-d", str(work), "-s", str(work / "s.ssf")],
                       check=False, capture_output=True, text=True)
    print(r.stdout, r.stderr)


if __name__ == "__main__":
    main(sys.argv[1])
