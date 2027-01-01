# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Per-sub transparency from star photometry, and the scale each sub gets before Siril stacks it.

Each sub's stars are measured at the reference stars' positions (mapped with Siril's registration) and
compared with the same stars in the reference sub: the median flux ratio (`Transparency.rel`) holds both the
exposure ratio and the transparency (haze, thin cloud, extinction). `scales` turns it into the factor that puts
every sub on the flux of the longest exposure through clear sky; what is left of the haze is extra noise, which the
stack's weights then weigh down. Measure on the green channel of calibrated, debayered subs.

Photometry: `star_flux`, photutils' aperture photometry (aperture sum minus the background ring's mean). It costs
about 0.16 s per sub for 1000 stars on a 20 Mpx frame (10x the earlier hand-rolled sum, same result to 1e-9).

Assumptions: one transparency per sub (thin uniform haze; see `scales` for patchy cloud); the reference is a clear
sub, ideally the sharpest; the stars are unsaturated (pass `sat`, or keep stars peaking under half the maximum).

Where it fails: patchy cloud (stars dimmed unevenly: `Transparency.scatter` above ~0.1); a sub Siril did not register
(`measure` raises); fewer than `MIN_STARS` usable stars (NaN). On a frame clipped at 0 pass ``mask_zeros=False``.

Usage
-----
Register the debayered subs with Siril (``register db_pp_light_ -2pass``, then ``setref db_pp_light_ 7``, the
reference sub; no ``seqapplyreg`` needed), find reference stars on the reference sub with photutils' finder, then measure every sub against them:

>>> from photutils.detection import DAOStarFinder
>>> g = siril.read_fits("db_pp_light_00007.fit")[0][..., 1]  # the reference sub (Siril's setref), green
>>> found = DAOStarFinder(fwhm=4.0, threshold=10 * mad_std(g))(g - np.median(g))
>>> found = found[found["peak"] < 0.5 * g.max()]  # clear of saturation
>>> ref_xy = np.c_[found["x_centroid"], found["y_centroid"]]  # photutils 2: "xcentroid", "ycentroid"
>>> ref_flux = star_flux(g, ref_xy)
>>> H = siril.read_registration("db_pp_light_.seq", rebase=True)  # sub -> reference, None if not registered
>>> green = lambda n: siril.read_fits(f"db_pp_{n}.fit")[0][..., 1]  # n: "light_00001", ...
>>> res = {n: measure(green(n), ref_xy, ref_flux, H[i]) for i, n in enumerate(names) if H[i] is not None}
>>> factors, left_out = scales(res, exposures, reference=names[6])

Then multiply each calibrated sub by its factor, write it with `rawsky.siril.write_fits`, and stack with
``siril.stack_command(seq, out)`` (Siril's noise weights), or with weights of your own: see `scales`.
"""

from dataclasses import dataclass

import numpy as np
from astropy.stats import mad_std

from . import _check
from ._stats import ON_CIRCLE

R_AP = 10.0
"""Aperture radius, px. Wide enough to hold a soft (refocused, high-altitude-seeing) star's flux: the radius the M31
transparency checks passed with at 1.9"/px, half-flux radii 2.7-2.9 px (20 px for a defocused set, radius 6 px)."""
ANNULUS = (4.0, 10.0)
"""Background ring, from r + 4 to r + 10 px: clear of the star's wings, close enough to follow the sky. As in the
scripts this was ported from, which the M31 checks compare against."""
MIN_STARS = 20
"""Fewer usable stars than this -> transparency unknown (NaN), the sub is left out. A judgment, not a measurement:
with 20 stars at the per-star scatter of a clear sub (median 0.032 over 294 M31 subs), the median is good to ~1 %."""


@dataclass(frozen=True)
class Transparency:
    """One sub's transparency, from `measure`."""

    rel: float
    """Median star flux / reference flux, exposure ratio included (NaN when unknown)."""
    scatter: float
    """Robust spread of the per-star ratios, relative to `rel` (1.4826 MAD / median); above ~0.1 the sub was cloudy."""
    n: int
    """Stars used."""


def star_flux(
    img, xy, r=R_AP, *, annulus=ANNULUS, sat=None, mask_zeros=True
) -> np.ndarray:
    """Aperture sum minus the background ring's mean, for each (x, y): photutils' aperture photometry with
    ``method="center"`` (a pixel counts when its centre is inside), on positions rounded to the nearest pixel and with
    pixels exactly on a circle counted, the pixel rule the transparency checks were validated with.

    NaN for a star whose ring leaves the frame, whose aperture has a pixel at or above `sat`, or (with
    `mask_zeros`) whose aperture or ring touches an exact zero: a Siril mask, in 32-bit calibrated data that
    keeps negative values. Pass `mask_zeros=False` for frames clipped at 0, where a dark sky has real zeros.
    """
    _check.plane("img", img)
    _check.points("xy", xy)
    if r <= 0 or not 0 <= annulus[0] < annulus[1]:
        raise ValueError(
            f"need r > 0 and 0 <= annulus[0] < annulus[1], got r={r}, annulus={annulus}"
        )
    img = np.asarray(img)
    x, y = np.round(np.asarray(xy, np.float64)).astype(int).T
    edge = int(np.ceil(r + annulus[1]))
    ok = (
        (x >= edge)
        & (y >= edge)
        & (x < img.shape[1] - edge)
        & (y < img.shape[0] - edge)
    )
    out = np.full(len(x), np.nan)
    if not ok.any():
        return out
    from photutils.aperture import ApertureStats, CircularAnnulus, CircularAperture

    pos = np.c_[x[ok], y[ok]].astype(np.float64)
    ap = CircularAperture(pos, r + ON_CIRCLE)
    ring = CircularAnnulus(pos, r + annulus[0] + ON_CIRCLE, r + annulus[1] + ON_CIRCLE)
    img = img.astype(np.float64)
    a, b = ApertureStats(img, ap, sum_method="center"), ApertureStats(img, ring, sum_method="center")
    f = a.sum - a.sum_aper_area.value * b.mean
    bad = np.zeros(len(f), bool)
    if mask_zeros:
        z = (img == 0).astype(np.float64)
        bad |= (ApertureStats(z, ap, sum_method="center").sum > 0) | (ApertureStats(z, ring, sum_method="center").sum > 0)
    if sat is not None:
        bad |= a.max >= sat
    nf = ~np.isfinite(img)
    if nf.any():  # photutils would leave a NaN out silently; the validated rule gave the star NaN
        nf = nf.astype(np.float64)
        bad |= (ApertureStats(nf, ap, sum_method="center").sum > 0) | (ApertureStats(nf, ring, sum_method="center").sum > 0)
    out[ok] = np.where(bad, np.nan, f)
    return out


def measure(
    sub,
    ref_xy,
    ref_flux,
    h_sub_to_ref,
    *,
    r=R_AP,
    annulus=ANNULUS,
    sat=None,
    min_stars=MIN_STARS,
    mask_zeros=True,
):
    """Transparency of one sub against the reference stars.

    sub: (H, W) the sub's green channel, in the sub's own pixels (calibrated, debayered, before registration is
    applied). ref_xy, ref_flux: the reference stars' (x, y) on the reference and their `star_flux` there.
    h_sub_to_ref: Siril's 3x3 matrix for this sub (`siril.read_registration`), sub -> reference. r, annulus, sat,
    mask_zeros: as for `star_flux`; use the same r as for `ref_flux`. min_stars: fewer usable stars gives NaN.

    >>> t = measure(sub_g, ref_xy, ref_flux, H[i])
    """
    _check.one_length(ref_xy=ref_xy, ref_flux=ref_flux)
    if h_sub_to_ref is None:
        raise ValueError("no registration matrix for this sub (siril.read_registration gives None for a sub Siril did "
                         "not register): leave the sub out")
    _check.matrix3("h_sub_to_ref", h_sub_to_ref)
    ref_xy = np.asarray(ref_xy, np.float64)
    p = np.c_[ref_xy, np.ones(len(ref_xy))] @ np.linalg.inv(h_sub_to_ref).T
    xy = p[:, :2] / p[:, 2:]
    f = star_flux(sub, xy, r, annulus=annulus, sat=sat, mask_zeros=mask_zeros)
    f = f / np.asarray(ref_flux, np.float64)
    f = f[np.isfinite(f) & (f > 0)]
    if len(f) < min_stars:
        return Transparency(np.nan, np.nan, len(f))
    m = np.median(f)
    return Transparency(float(m), float(mad_std(f) / m), len(f))


def scales(results: dict, exposures: dict, reference: str) -> tuple[dict, list]:
    """Factor to multiply each sub by before Siril: what that sub would hold at the longest exposure, as clear as
    the reference. Returns (factors, names left out because their transparency is unknown).

    `results` maps sub names to `measure` results, `exposures` maps every name (the reference's too) to seconds;
    `reference` names the frame whose stars gave `ref_flux`. `measure`'s ratio is the sub's star flux over the
    reference's, so it already holds the exposure ratio: the factor is longest exposure / (reference exposure x
    ratio). A clear 20 s sub against a 30 s reference measures 0.667 and gets x1.5.

    Stack the scaled subs with Siril's own ``-weight=noise`` (its default). Measured on four M31 sets against the
    old stacker: noise weights pass on all four (8x8 noise -1.0 to -15 %, half-flux radius within 1.6 %); ``wfwhm``
    missed (+7 % noise on 10 Dec) and no weights only matched. The scale already undoes the dimming, so a thin-cloud
    sub is left with its extra noise only, which noise weighting down-weights.

    Siril reads that noise after registration, though, and interpolation lowers it by an amount that depends on how
    far between pixels the sub landed, not on its worth: equal subs with different part-pixel shifts got weights up to
    4.7x apart (synthetic subs, Siril 1.4.5). To give it the right weights instead, write each scaled sub with
    ``siril.write_fits(..., weight=w)``, w from `grade.weigh`, and stack with ``weight="nbstack"``. The gain on real
    subs is small: on 35 hazy M31 subs (Ager, 7 Nov 2026; noise of the weighted mean in 8x8 px blocks) Siril's weights
    reached 0.995 of the depth of `grade.weigh`'s in one registration and 0.981 in another; equal weights, 0.61.

    One number per sub is ill-defined under patchy cloud (stars dimmed unevenly): there the result depends on
    which stars were measured. Check ``Transparency.scatter``; above ~0.1 the sub was cloudy."""
    if reference not in exposures:
        raise ValueError(f"the reference {reference!r} needs its exposure in `exposures`")
    t_max, t_ref = max(exposures.values()), exposures[reference]
    out, left = {}, []
    for name, res in results.items():
        if np.isfinite(res.rel) and res.rel > 0:
            out[name] = t_max / (t_ref * res.rel)
        else:
            left.append(name)
    return out, left
