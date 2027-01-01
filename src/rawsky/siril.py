# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Siril bridge: FITS in and out, registration matrices, the stack command, and a script runner.

`read_fits` and `write_fits` give and take arrays top-down (row 0 at the top) whatever row order the file stores
(Siril writes bottom-up, with ROWORDER), and keep the Bayer keywords right for those arrays. `read_registration`
reads a sequence's 3x3 matrices for the same arrays, `wrong_matches` flags matrices no real registration gives,
`stack_command` builds a stack line, and `run` runs a script with siril-cli and raises when Siril fails or logs that
it ignored a flag.

Where it fails: row order, BAYERPAT and the registration matrices were measured on Siril 1.4.5, and the tests
marked ``siril`` also pass on 1.4.6 (run them, with RAWSKY_SIRIL set, on another version). The matrices need ``setref`` before ``register``, or
``register -2pass`` (otherwise `read_registration` raises); frames stored top-down need ``top_down_files=True``.
`run` retries only Siril's access-violation crash on Windows.

Usage
-----
>>> img, header = read_fits("pp_light_00001.fit")  # top-down, 0-1 for float files
>>> log = run("cd lights\\nconvert light\\n" + stack_command("light", "stack"), "C:/night")
>>> h = read_registration("db_pp_light_.seq", rebase=True)[i]  # after register -2pass, setref: sub i -> reference
"""

import os
import re
import shutil
import subprocess
import warnings
from enum import StrEnum
from pathlib import Path
from typing import Literal

import numpy as np
from astropy.io import fits

from rawsky.debayer import BayerPattern

from . import _check

_ACCESS_VIOLATION = 0xC0000005
_LOG_TAIL = 2000  # characters of Siril's log a SirilError quotes: the last lines, where Siril says what failed
ZERO_WARN = 0.001
"""`write_fits` warns when more than this share of pixels is exactly 0, unless told to expect zeros. A judgment: real
float data has almost no exact zeros, while a mask or a clipped frame has many."""
MIN_FREE_GB = 6.0
"""`disk_guard` default. A judgment, not measured: room for a stack's temporary files with a margin."""
WEIGHT_UNIT = 10_000
"""The STACKCNT `write_fits` stores for a sub of weight 1. Siril reads STACKCNT as a whole number, so this sets the
finest step between weights: 0.0001 of a reference sub, 1 % of a sub that is worth only 0.01."""
WEIGHT_MAX = 1000.0
"""`write_fits` refuses a larger weight. Siril adds the subs' STACKCNT up into the stack's own, and a 32-bit count holds
2.1e9: 200 subs of this weight. A sub worth 1000 reference subs is a mistake in the weights anyway."""
MATCH_TOL = 0.05
"""`wrong_matches` default. None of 192 real registrations of one M42 night (same optics) is flagged at it; a matrix
that shrinks the frame or mirrors it is far outside it."""


def find_siril() -> Path:
    """Siril CLI from RAWSKY_SIRIL, else siril-cli on PATH."""
    env = os.environ.get("RAWSKY_SIRIL")
    if env:
        p = Path(env)
        if not p.is_file():
            raise FileNotFoundError(f"RAWSKY_SIRIL points at a missing file: {p}")
        return p
    found = shutil.which("siril-cli")
    if found is None:
        raise FileNotFoundError("siril-cli not found: set RAWSKY_SIRIL or add it to PATH")
    return Path(found)


def write_fits(path, data, header=None, bayer: BayerPattern | str | None = None, expect_zeros=False, *, weight: float | None = None) -> None:
    """Write float data (top-down (H,W) or (H,W,3), as `read_fits` returns it) as a Siril FITS, channels first.

    Rows are stored bottom-up, as Siril writes them; but a `header` whose ROWORDER says TOP-DOWN (a file from
    capture software, read and processed) keeps its rows top-down, so its plate solution still fits.

    bayer: the pattern of a CFA frame, for the top-down array as given. Siril reads BAYERPAT as describing the
    top-down image (measured with Siril 1.4.5 and its default debayer settings, on a bottom-up file of even height:
    tests/test_siril_integration). RGB data drops a BAYERPAT carried over in `header`. expect_zeros: no warning for
    more than `ZERO_WARN` exact zeros (a masked frame).

    weight: what this sub counts for in ``stack_command(..., weight="nbstack")``, in any unit as long as every sub of
    the stack has one, for example from `grade.weigh`. It goes in the header as STACKCNT (weight x `WEIGHT_UNIT`),
    the number of images behind a frame, which is what Siril's ``nbstack`` weighs by. Siril keeps it through registration, and a
    frame read and written again with its header keeps it too. The finished stack's STACKCNT is the sum over its
    subs, not a number of subs. Leave a sub worth nothing (or NaN, unmeasured) out of the stack: Siril has no weight 0
    here, so it raises ValueError, as does a weight above `WEIGHT_MAX`.

    >>> img, hdr = read_fits("db_pp_light_00001.fit")
    >>> write_fits("m_db_pp_light_00001.fit", img * 1.04, hdr)  # the header, plate solution included, kept
    """
    data = np.asarray(data)
    if data.dtype.kind != "f":
        raise TypeError(f"float data only (zeros are masks in Siril), got {data.dtype}")
    if not np.isfinite(data).all():
        raise ValueError("NaN or inf in data: masks are exact zeros, a NaN turns a Siril stack to NaN")
    if not expect_zeros and (data == 0).mean() > ZERO_WARN:
        warnings.warn(
            f"more than {ZERO_WARN:.1%} exact zeros: Siril treats them as masked", UserWarning, stacklevel=2
        )
    hdr = fits.Header() if header is None else header.copy()
    if weight is not None:
        count = round(weight * WEIGHT_UNIT) if 0 < weight <= WEIGHT_MAX else 0  # NaN fails the comparison
        if count < 1:
            raise ValueError(f"weight must be from {1 / WEIGHT_UNIT:g} to {WEIGHT_MAX:g}, got {weight}: leave the sub out instead")
        hdr["STACKCNT"] = count
    top_down = not flipped(hdr)  # a top-down file's header (and plate solution) stays top-down
    out = (data if top_down else data[::-1]).astype(np.float32)
    if out.ndim == 3:
        out = out.transpose(2, 0, 1)
    hdr["ROWORDER"] = "TOP-DOWN" if top_down else "BOTTOM-UP"
    if out.ndim == 3:  # debayered: a CFA header's pattern no longer applies
        if bayer:
            raise ValueError("bayer is for CFA frames (H, W); this is RGB")
        for k in ("BAYERPAT", "XBAYROFF", "YBAYROFF"):
            hdr.remove(k, ignore_missing=True)
    if bayer:
        try:
            hdr["BAYERPAT"] = str(BayerPattern(bayer))
        except ValueError:
            raise ValueError(f"bayer must be one of {[p.value for p in BayerPattern]}, got {bayer!r}") from None
    fits.PrimaryHDU(np.ascontiguousarray(out), hdr).writeto(path, overwrite=True)


def read_fits(path):
    """Read a Siril FITS, plain or compressed (.fit.fz), as float32, top-down, channels last. Returns (data, header).

    Units are the file's: Siril's 32-bit float files (``set32bits``, and `write_fits`) hold 0-1; integer files
    (Siril's 16-bit conversions of raws) come back in ADU, 0-65535. Thresholds written for one do not fit the other.

    >>> img, hdr = read_fits("stack.fit")  # (H, W, 3) for colour, (H, W) for CFA or mono
    """
    with fits.open(path) as h:
        hdu = next((x for x in h if x.header.get("NAXIS", 0) >= 2), None)  # compressed: HDU 0 is empty
        if hdu is None:
            raise ValueError(f"no image in {path}: no HDU has 2 or more axes")
        data = hdu.data.astype(np.float32)
        hdr = hdu.header
    if data.ndim == 3:
        data = data.transpose(1, 2, 0)
    if flipped(hdr):
        data = data[::-1]
    return np.ascontiguousarray(data), hdr


def flipped(header) -> bool:
    """True when `read_fits` turned this file's rows over: every file but one whose ROWORDER says TOP-DOWN.

    >>> img, hdr = read_fits("light_00001.fit")
    >>> flipped(hdr)  # False only for a file stored top-down (some capture software)
    """
    if not hasattr(header, "keys"):
        raise TypeError(f"pass the FITS header (from read_fits), not a {type(header).__name__}")
    return header.get("ROWORDER", "BOTTOM-UP") != "TOP-DOWN"


def plate_solution(header):
    """The header's plate solution as an astropy WCS; raises if it holds none.

    >>> wcs = plate_solution(read_fits("stack.fit")[1])
    """
    from astropy.wcs import WCS

    flipped(header)  # a WCS passed for the header: TypeError
    w = WCS(header, naxis=2)
    if not w.has_celestial:
        raise ValueError("no plate solution in the header: plate-solve the image first (Siril: platesolve)")
    return w


def world_to_pixel(header, coords, height):
    """0-based x, y of sky coordinates on a `read_fits` array (top-down), from the file's plate solution.

    Siril stores FITS bottom-up and writes its plate solution in those pixels; `read_fits` turns the rows over, so
    y is turned over too. A file whose ROWORDER says TOP-DOWN (some capture software) is read as it is, and so is
    its y. Use this, not ``WCS.world_to_pixel`` alone, for anything placed on a `read_fits` array.

    Siril's ``platesolve`` followed by ``save`` on a single TOP-DOWN file turns the image upside down ("Flipping
    image and updating astrometry data"; Siril 1.4.5, measured): the plate solution still fits the saved file, but
    the file no longer lines up with the unsolved frames, masks or flats. ``seqplatesolve`` does not flip.

    header: the file's header (`read_fits`), with its plate solution. height: the array's row count.

    >>> img, hdr = read_fits("stack.fit")
    >>> x, y = world_to_pixel(hdr, SkyCoord(ra, dec, unit="deg"), img.shape[0])
    """
    flip = flipped(header)
    x, y = plate_solution(header).world_to_pixel(coords)
    return x, (height - 1 - np.asarray(y)) if flip else np.asarray(y)


class Rejection(StrEnum):
    """Siril's ``stack`` rejection methods, by the letter Siril takes."""

    NONE = "n"
    PERCENTILE = "p"
    SIGMA = "s"
    MAD = "a"
    MEDIAN = "m"
    WINSORIZED = "w"
    LINEAR = "l"
    GESD = "g"  # generalized extreme Studentized deviate


class Normalisation(StrEnum):
    """`stack_command`'s ``-norm=`` choices, the four Siril 1.4.5 accepts. Siril reads any other value as no
    normalisation, and then ignores ``-weight=noise`` (checked on Siril 1.4.5)."""

    ADD = "add"
    ADDSCALE = "addscale"
    MUL = "mul"
    MULSCALE = "mulscale"


REJ_DEFAULTS = {Rejection.PERCENTILE: (0.2, 0.1), Rejection.GESD: (0.3, 0.05)}
"""`stack_command`'s rej_params where Siril's range is 0-1: Siril 1.4.5's own defaults, as its error message gives
them. Every other method: 3 3."""


def stack_command(
    seq, out, weight: Literal["noise", "nbstack"] = "noise", *, rejection: Rejection | str = Rejection.WINSORIZED, rej_params: tuple | None = None,
    normalisation: Normalisation | str = Normalisation.ADD,
) -> str:
    """Siril stack line for masked, scaled frames (zeros ignored, normalised, 32-bit out).

    `rejection`: a `Rejection` (or its letter). `rej_params` (low, high): its two numbers, as Siril reads them: sigmas
    for sigma, MAD, median, winsorized and linear fit; fractions for percentile; significance and outlier fraction
    for generalized ESD, both of these strictly between 0 and 1 (Siril refuses others). Ignored for none. Default
    `REJ_DEFAULTS`: winsorized 3 3, with which the M31, M33 and M42 stacks were validated.
    `weight`: "noise", Siril's own, from each sub's noise after registration, which also depends on how far between
    pixels the sub landed (measured under `rawsky.transparency.scales`); "nbstack", the weight each sub was written with
    (`write_fits`'s `weight`; without one in any sub, all weigh the same). `normalisation`: a `Normalisation` (or its name); default additive, with which the
    same stacks were validated: the frames are already scaled to one transparency (`rawsky.transparency.scales`),
    so only their sky levels differ. On one M31 night's subs, so scaled, additive stacking was within 1 % of the
    optimal weighted mean and Siril's usual ``-norm=addscale`` 12 % worse.

    >>> run(stack_command("r_m_db_pp_light_", "stack", rejection=Rejection.LINEAR, rej_params=(5, 5)), workdir)
    >>> write_fits("s_00001.fit", sub * factor, header, weight=w)  # every sub, w from grade.weigh; then register s_
    >>> run(stack_command("r_s_", "stack", weight="nbstack"), workdir)
    """
    try:
        normalisation = Normalisation(str(normalisation).lower())
    except ValueError:
        raise ValueError(f"normalisation must be one of {[n.value for n in Normalisation]}, got {normalisation!r}") from None
    if weight not in ("noise", "nbstack"):
        raise ValueError(f"weight must be 'noise' or 'nbstack', got {weight!r}")
    try:
        rejection = Rejection(rejection)
    except ValueError:
        raise ValueError(f"rejection must be one of {[r.value for r in Rejection]}, got {rejection!r}") from None
    if rejection is Rejection.NONE:
        rej = "rej n"
    else:
        rej_params = REJ_DEFAULTS.get(rejection, (3, 3)) if rej_params is None else rej_params
        if np.ndim(rej_params) != 1 or len(rej_params) != 2 or not all(np.isfinite(v) and v > 0 for v in rej_params):
            raise ValueError(f"rej_params must be two positive numbers (low, high), got {rej_params!r}")
        if rejection in (Rejection.PERCENTILE, Rejection.GESD) and not all(v < 1 for v in rej_params):
            raise ValueError(f"rej_params for {rejection.name.lower()} must be between 0 and 1, got {rej_params!r}")
        rej = f"rej {rejection.value} {rej_params[0]:g} {rej_params[1]:g}"
    return f"stack {seq} {rej} -norm={normalisation.value} -weight={weight} -32b -out={out}"


class SirilError(RuntimeError):
    """Siril failed, or logged a phrase that means a flag was ignored."""


def run(
    script,
    workdir,
    siril=None,
    raise_on=("ignoring weights", "allowed only with"),
    allow=(),
    retries=2,
) -> str:
    """Run a Siril script in workdir and return its log; raise SirilError on failure.

    The script is written to ``workdir/rawsky.ssf`` (left there, to rerun by hand), after ``requires 1.4.0`` and
    ``set32bits``. `raise_on`: phrases in a log line that mean Siril ignored a flag and carried on; such a line
    raises unless it also holds one of the `allow` phrases (for a warning you expect). `siril`: the executable;
    default `find_siril`.

    >>> log = run("cd lights\\nconvert light\\n" + stack_command("light", "stack"), "C:/night")

    Siril 1.4.5 on Windows rarely crashes with an access violation while stacking. Only that is
    retried, up to `retries` times, after deleting the new files the crash left in workdir
    (`convert` would take them as input). Files it changed, or wrote elsewhere, are not restored."""
    if retries < 0:
        raise ValueError(f"retries must be >= 0, got {retries}")
    exe = find_siril() if siril is None else siril
    workdir = Path(workdir).resolve()  # Siril changes directory before it opens the script
    path = workdir / "rawsky.ssf"
    path.write_bytes(("requires 1.4.0\nset32bits\n" + script).encode())
    before = set(workdir.iterdir())
    def attempt():
        return subprocess.run(
            [str(exe), "-d", str(workdir), "-s", str(path)], capture_output=True, encoding="utf-8", errors="replace", check=False
        )

    r = attempt()
    for _ in range(retries):
        if r.returncode != _ACCESS_VIOLATION:
            break
        warnings.warn("Siril crashed (access violation), running the script again", UserWarning, stacklevel=2)
        for p in set(workdir.iterdir()) - before:
            if p.is_file():  # convert reads the files in workdir, not folders: a folder the crash made is left
                p.unlink()
        r = attempt()
    log = r.stdout + r.stderr
    if r.returncode != 0:
        raise SirilError(f"siril exited with {r.returncode}:\n{log[-_LOG_TAIL:]}")
    for line in log.splitlines():
        if any(p in line for p in raise_on) and not any(a in line for a in allow):
            raise SirilError(f"siril warned: {line.strip()}")
    return log


def read_registration(seq_path, height: int | None = None, top_down_files=False, rebase=False) -> list[np.ndarray | None]:
    """Per-image 3x3 image->reference matrices (float64) from a .seq, for arrays from `read_fits`.

    Measured on Siril 1.4.5: for bottom-up files (Siril's own conversions, and `write_fits` of them) the
    stored H works on top-down arrays as it is. For frames whose header says ROWORDER = TOP-DOWN (some
    capture software; Siril and `write_fits` keep such files top-down) it is in flipped rows: pass
    `top_down_files=True` to convert it, with `height` the rows of a frame (`flipped(header)` is False for
    them). None marks an unregistered image.
    Colour sequences keep registration on layer 1 (`R1`), mono on `R0`: the first layer with
    any registration is used. Raises ValueError if there is none, or if the S-line reference
    image is not the identity (plain `register` auto-picks a reference but stores H relative
    to frame 1): use `setref` (1-based) before `register`, or `register -2pass`. With `setref`
    after `register -2pass`, the matrices stay relative to Siril's own choice of reference:
    `rebase=True` converts them to the new one, which is where `seqapplyreg` puts the frames.

    >>> h = read_registration("db_pp_light_.seq", rebase=True)[i]  # after register -2pass, setref: sub i -> reference
    """
    if top_down_files and height is None:
        raise ValueError("top_down_files=True needs the frames' height (rows) to flip the matrices")
    text = Path(seq_path).read_text(encoding="utf-8", errors="replace").splitlines()
    layers: dict[str, list] = {}
    for line in text:
        m = re.match(r"R(\S+) .* H (.*)$", line)
        if m:
            h = np.array(m.group(2).split(), dtype=np.float64).reshape(3, 3)
            layers.setdefault(m.group(1), []).append(h if h.any() else None)
    mats = next((v for v in layers.values() if any(h is not None for h in v)), None)
    if mats is None:
        raise ValueError(f"no registration in {seq_path}: run `register` first")
    s_line = next((line for line in text if line.startswith("S ")), None)
    if s_line is None:
        raise ValueError(f"no S line in {seq_path}")
    # numbers after the closing quote (names can have spaces): start, nb_images, nb_selected, fixed_len, ref
    nums = s_line.rsplit("'", 1)[1].split()
    nb, ref = int(nums[1]), int(nums[4])
    if len(mats) != nb:
        raise ValueError(f"{seq_path} has {nb} images but {len(mats)} registration entries")
    if not 0 <= ref < nb:
        raise ValueError(f"reference image {ref} is not set or out of range (0..{nb - 1})")
    if mats[ref] is None:
        raise ValueError(f"reference image {ref} (0-based) is not registered")
    if rebase:
        to_ref = np.linalg.inv(mats[ref])
        mats = [None if h is None else (g := to_ref @ h) / g[2, 2] for h in mats]
    if not np.allclose(mats[ref], np.eye(3), atol=1e-6):
        raise ValueError(
            f"reference image {ref} (0-based) is not the identity: matrices are relative to "
            "another frame. Use `setref` before `register`, or `register -2pass`; "
            "`rebase=True` if you ran `setref` after `register -2pass`."
        )
    if top_down_files:
        flip = np.array([[1, 0, 0], [0, -1, height - 1], [0, 0, 1]], np.float64)
        mats = [None if h is None else flip @ h @ flip for h in mats]
    return mats


def wrong_matches(mats, shape, tol: float = MATCH_TOL) -> list[int]:
    """Indices of matrices that cannot be a shifted and turned view of the reference by the same optics.

    mats: from `read_registration` (None = not registered, skipped). shape: (rows, columns) of a frame.
    In the centre and the corners the scale must be within `tol` of 1 in every direction, and the image
    must not be mirrored. A count of matched stars does not show this: a fit that shrinks the frame to
    one point matches every star. Raise `tol` for subs from different focal lengths."""
    for i, m in enumerate(mats):
        if m is not None:
            _check.matrix3(f"mats[{i}]", m)
    h, w = shape
    bad = []
    for i, m in enumerate(mats):
        if m is None:
            continue
        for x, y in ((w / 2, h / 2), (0, 0), (w, 0), (0, h), (w, h)):
            u, v, d = m @ (x, y, 1)
            if not np.isfinite(m).all() or d <= 0:
                bad.append(i)
                break
            jac = (m[:2, :2] - np.outer((u / d, v / d), m[2, :2])) / d  # local scale and turn at (x, y)
            if np.linalg.det(jac) <= 0 or np.abs(np.linalg.svd(jac, compute_uv=False) - 1).max() > tol:
                bad.append(i)
                break
    return bad


def disk_guard(path, min_free_gb: float = MIN_FREE_GB) -> None:
    """Raise OSError if the drive holding path has less than min_free_gb free."""
    free = shutil.disk_usage(path)[2]
    if free < min_free_gb * 1e9:
        raise OSError(f"only {free / 1e9:.1f} GB free at {path}, need {min_free_gb} GB")
