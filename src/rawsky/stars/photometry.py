# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Each star's total light per channel, separated from its neighbours' light.

A star's colour is the ratio of its total light in each channel, core and halo together (see `rawsky.stars.colour`).
In a crowded field the halos overlap, so a circle round a star also holds its neighbours' light. `StarFit` separates
them in two steps:

1. **Joint fit.** Every catalogue star is fitted at once at its known position with the PSF (`rawsky.stars.psf`):
   one linear least-squares solve per channel, clipped pixels left out. Each pixel's light is shared out to the
   stars that sent it, so a bright star's halo no longer counts as its faint neighbour's light.
2. **Leftover.** Each star's fitted flux, plus whatever light the fit left near it (the image minus every fitted
   star) inside a small circle. The leftover holds what the average PSF got wrong about this star (focus, a position
   0.4 px off on an undersampled core), so its own shape no longer biases its colour.

Measure on the linear stack before star removal (StarNet redraws stars: on M33 its star layer doubled the fit's
scatter, 0.072 -> 0.135).

Where it fails: catalogue positions off by more than about a pixel (a bad plate solve; `StarFit.measure` warns);
stars with too little unclipped light (saturated cores, the frame edge) get NaN flux. Siril's no-data zeros are left
out; on a frame clipped at 0 pass ``mask_zeros=False``.

Example
-------
>>> stars = gaia.stars(header, img.shape, g_max=16, epoch=2026.95, cache="gaia.ecsv")
>>> psf = Psf.measure(img, stars[stars["g"] <= 14])
>>> fluxes = StarFit(psf).measure(img, stars, score_g_max=14)
"""

import warnings
from dataclasses import dataclass

import numpy as np
from astropy.table import Table
from astropy.utils.exceptions import AstropyUserWarning
from photutils.aperture import CircularAperture
from scipy import ndimage as ndi
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from rawsky import _check
from rawsky._stats import ON_CIRCLE
from rawsky.stars.psf import CLIP_FRACTION, Psf, sky

_CHECK_STARS = 200
"""The position check centroids at most this many stars: enough for a median good to a few hundredths of a px."""
_CHECK_MIN_STARS = 5
"""Fewer usable stars than this: no position check."""
_CHECK_BOX = 11
"""Centroid box of the position check, px: a 2-3 px HFR core and a px or two of error fit in it."""
_CHECK_MIN_SNR = 50
"""Stars in the position check have a fitted green flux above this many sky sigmas: their centroids are good."""


@dataclass(frozen=True)
class FitSettings:
    """How `StarFit` measures each star. Defaults set on the test fields of `rawsky.stars.colour`."""

    fit_radius: float = 12
    """Pixels within this radius of each star enter the joint fit (core and inner halo). The fitted flux is the PSF's
    whole-stamp total, so the outer halo is accounted for by the PSF model itself."""
    fit_depth: float = 2.0
    """The fit models stars this many magnitudes fainter than the faintest scored star. On the Double Cluster, adding
    Gaia stars G 14-16 to a G <= 14 score cut the colour scatter 0.100 -> 0.082 (0.15-0.35 deg from the core 0.106 ->
    0.064): unmodelled faint stars put their light into their neighbours' circles."""
    clip_fraction: float = CLIP_FRACTION
    """Pixels at or above this fraction of the saturation level are left out of the fit."""
    clip_grow: int = 2
    """Pixels within this many px of a clipped pixel are also left out of the fit (survey pipelines grow their
    saturation masks the same way). In a stack the ring round a clipped core was clipped in some subs (seeing,
    tracking, registration) and reads low; the sensor itself is linear to the plateau: unclipped stars up to 0.95 of
    it measure within 0.03 mag of Gaia on four G9 fields. Clipped stars' G flux vs Gaia (mag, + = too faint) at
    0 / 1 / 2 / 3 / 5 px: Hyades (G80, 7 stars) +.17/+.17/.00/-.11/+.09; Double Cluster +.15/+.06/+.02/+.01/-.03;
    Pleiades (76 deeply clipped) +.56/+.26/+.12/+.03/-.02; M33 +.14/+.05/+.05/+.04/+.08; M31 +.07/+.05/+.03/+.04/+.05.
    Unclipped stars do not change. The smear is set by how far the stack wandered and how deep the clipping goes,
    not by the star's size: raise it for stacks with large registration jitter or very saturated stars, 0 for a
    single frame."""
    min_wing: float = 0.05
    """A star whose unclipped fit pixels hold less of its PSF than this is not measured (NaN): its flux would be
    extrapolated 20x or more from the faint wing."""
    r_min: float = 4.0
    """Smallest leftover circle, px: below 4 px the circle misses the leftover of a 2-3 px HFR core (on the Hyades
    4 px was right; 3 px was not tried)."""
    r_cap: float | None = None
    """A fixed largest circle, px. None: each star's own, from `circle_sigma`, up to the PSF radius."""
    circle_sigma: float = 3.0
    """Default circle: as far out as the star's own modelled light (green) stays above this many sky sigmas, and no
    further than half the way to its nearest comparable neighbour. On the Hyades, Double Cluster, Pleiades, M33 and
    M31 this rule stays within rounding of each field's best fixed circle, and the circle matters (without it,
    scatter M33 0.079 vs 0.043, M31 0.057 vs 0.026, Pleiades 0.064 vs 0.029). Before the far halo was added, no
    single multiple of the HFR (2x, 3x, 4x) did as well on four of the five."""
    neighbour_dmag: float = 2.0
    """For the circle, a neighbour is a star at most this much fainter (>= 16 % of the flux); fainter stars are
    fitted and their leftover is small."""
    max_offset_px: float = 1.0
    """A median catalogue-to-star offset above this warns: the fit assumes the positions are right to a fraction of
    the core (on the test fields Gaia matched the stars to 0.4 px)."""

    def __post_init__(self):
        if not self.fit_radius > 0:
            raise ValueError(f"fit_radius must be positive, got {self.fit_radius}")
        if self.fit_depth < 0 or self.r_min <= 0 or (self.r_cap is not None and self.r_cap < self.r_min):
            raise ValueError(f"need fit_depth >= 0 and 0 < r_min <= r_cap (got {self.fit_depth}, {self.r_min}, {self.r_cap})")


@dataclass(frozen=True, eq=False)  # == is identity: the dataclass default raises on array fields
class Fluxes:
    """What `StarFit.measure` found, one row per scored star."""

    flux: np.ndarray
    """(n, 3) total flux per channel, in the PSF's units; NaN when not measured."""
    r: np.ndarray
    """(n,) leftover circle radius used, px."""
    clipped: np.ndarray
    """(n,) a clipped or no-data (exactly 0) pixel inside the circle, so the plain fit was used."""
    index: np.ndarray
    """(n,) row of each scored star in the stars given to `StarFit.measure`."""
    left: np.ndarray
    """(H, W, 3) sky-subtracted image minus every fitted star (whole PSF)."""
    noise: np.ndarray
    """(3,) sky noise per pixel."""
    nn: np.ndarray
    """(n,) distance to the nearest comparable neighbour, px (inf when none within twice the largest circle)."""


def _disc(r):
    """Pixel offsets (dy, dx) within radius r of a pixel centre, pixels on the circle counted: photutils'
    ``method="center"`` mask, widened by `rawsky._stats.ON_CIRCLE` as in `rawsky.transparency`."""
    k = int(np.ceil(r))
    m = CircularAperture((k, k), float(r) + ON_CIRCLE).to_mask(method="center").to_image((2 * k + 1, 2 * k + 1))
    dy, dx = np.nonzero(m)
    return dy - k, dx - k


class _LinearSystem:
    """The joint fit for one star list: per channel, the design matrix A (one column per star: its PSF on its fit disc,
    clipped pixels dropped) and an LU factorisation of AᵀA, built once and solved for any image.

    Each star's flux is a linear parameter at a fixed position, so the least-squares fluxes solve the normal equations
    AᵀA F = Aᵀ img. AᵀA is sparse (stars only couple to the neighbours their discs overlap), so a sparse LU solves all
    stars at once in about a minute on the Double Cluster twin (5943 stars), where photutils' PSFPhotometry with
    fixed positions and a SourceGrouper needed 650 s per channel and was stopped at 30 min."""

    def __init__(self, psf: Psf, xy, clip, fit_radius, min_wing):
        H, W = clip.shape[:2]
        n = len(xy)
        dy, dx = _disc(fit_radius)
        self.n = n
        self.unmeasured = np.zeros((n, 3), bool)
        self.systems = []
        for c in range(3):
            rows, cols, vals = [], [], []
            for i, (x, y) in enumerate(xy):
                px, py = int(np.rint(x)) + dx, int(np.rint(y)) + dy
                ok = (px >= 0) & (py >= 0) & (px < W) & (py < H)
                if not ok.any():
                    continue
                rows.append(py[ok] * W + px[ok])
                cols.append(np.full(ok.sum(), i))
                v = psf.channels[c].evaluate(px[ok].astype(float), py[ok].astype(float), 1.0, x, y)
                if psf.halo is not None:  # the same light as Psf.render: the far halo beyond halo_from
                    d = np.hypot(px[ok] - x, py[ok] - y)
                    far = d > psf.halo_from
                    v[far] = np.interp(d[far], np.arange(len(psf.halo)) + 0.5, psf.halo[:, c])
                vals.append(v)
            rows, cols, vals = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
            keep = ~clip[..., c].ravel()[rows]
            # share of each star's modelled light on unclipped pixels (the max guards stars with no pixel at all)
            share = np.bincount(cols[keep], vals[keep], n) / np.maximum(np.bincount(cols, vals, n), 1e-30)
            self.unmeasured[:, c] = share < min_wing
            used, inv = np.unique(rows[keep], return_inverse=True)
            A = sparse.csr_matrix((vals[keep], (inv, cols[keep])), shape=(len(used), n))
            AtA = (A.T @ A).tocsc()
            AtA = AtA + sparse.diags((AtA.diagonal() == 0).astype(float))  # stars with no unclipped pixel: flux 0 (flagged)
            self.systems.append((A, used, splu(AtA)))

    def solve(self, img):
        """Least-squares flux per star and channel for this image. -> (n, 3)."""
        F = np.zeros((self.n, 3))
        for c, (A, used, lu) in enumerate(self.systems):
            F[:, c] = lu.solve(A.T @ img[..., c].ravel()[used].astype(np.float64))
        return F


class StarFit:
    """Measure every star's total light per channel with a PSF: the joint fit, then each star's own leftover.

    Parameters
    ----------
    psf : Psf
        From `rawsky.stars.psf.Psf.measure`.
    settings : FitSettings
        Every choice the measurement makes, with its default and the evidence for it.

    Tested against Gaia: at each field's best circle, Spearman of colour vs Gaia BP-RP / scatter: M31 -0.95 / 0.027
    (plain aperture photometry -0.90 / 0.035), M33 -0.91 / 0.044 (-0.77 / 0.070), Double Cluster -0.90 / 0.086
    (-0.60 / 0.179).

    Example
    -------
    >>> fluxes = StarFit(psf, FitSettings(clip_grow=0)).measure(img, stars, score_g_max=14)
    """

    def __init__(self, psf: Psf, settings: FitSettings = FitSettings()):
        self.psf = psf
        self.settings = settings

    def measure(self, img: np.ndarray, stars: Table, *, score_g_max: float, mask_zeros=True) -> Fluxes:
        """Fluxes of the catalogue stars down to `score_g_max` whose centre is on the frame.

        Every star down to ``score_g_max + fit_depth`` is fitted; the fainter ones are only there so their light is
        not counted as their neighbours'.

        Parameters
        ----------
        img : (H, W, 3) array
            Linear stack.
        stars : table
            ``x``, ``y``, ``g`` (as `rawsky.stars.gaia.stars` returns them, fetched to ``score_g_max + fit_depth``).
        score_g_max : float
            Faintest G magnitude returned.
        mask_zeros : bool, default True
            Pixels exactly 0 in every channel are Siril's no data (a registered stack's rotation wedges): left out of
            the sky and the fit. False for a frame clipped at 0, where a dark sky has real zeros: counting those as
            missing would bias the sky high and leave pinholes in it.

        Returns
        -------
        Fluxes. Stars with too little unclipped light have NaN flux.
        """
        _check.rgb("img", img)
        _check.columns(stars, ["x", "y", "g"])
        s = self.settings
        img = np.asarray(img, np.float32)
        H, W = img.shape[:2]
        xy_all = np.c_[np.asarray(stars["x"], float), np.asarray(stars["y"], float)]
        g_all = np.asarray(stars["g"], float)
        fitted = np.nonzero(g_all <= score_g_max + s.fit_depth)[0]
        xy, g = xy_all[fitted], g_all[fitted]
        missing = (img == 0).all(2) if mask_zeros else np.zeros((H, W), bool)  # Siril's no data: not sky, not star light
        clip = self._clip_mask(img) | missing[..., None]
        system = _LinearSystem(self.psf, xy, clip, s.fit_radius, s.min_wing)
        bg, noise = sky(img, xy, missing=missing)
        F, left = self._fit(system, img - bg, xy)
        if self.psf.halo is not None:
            # halos are not sky (standard in low-surface-brightness work): measure the sky again without them, refit
            halos = self.psf.render(xy, np.nan_to_num(np.maximum(F, 0)), img.shape, outside=self.psf.halo_from)
            bg, noise = sky(img - halos, xy, missing=missing)
            F, left = self._fit(system, img - bg, xy)
        scored = np.nonzero((g <= score_g_max) & (xy[:, 0] >= 0) & (xy[:, 1] >= 0) & (xy[:, 0] < W) & (xy[:, 1] < H))[0]
        nn = self._nearest_neighbour(xy, g, scored)
        r = self._circles(F[scored], nn, noise, img.shape)
        out, clipped = self._add_leftover(F[scored], left, xy[scored], r, clip.any(2))
        bad = system.unmeasured[scored].any(1)
        out[bad] = np.nan
        clipped |= bad
        self._check_positions(img[..., 1] - bg[..., 1], xy[scored], F[scored], noise, ~clipped & (nn > 2 * s.r_min))
        return Fluxes(out, r, clipped, fitted[scored], left, noise, nn)

    def _clip_mask(self, img):
        """Pixels left out of the fit: clipped, plus the grown ring round them (see `FitSettings.clip_grow`)."""
        s = self.settings
        clip = img >= s.clip_fraction * np.asarray(self.psf.sat, float)
        if s.clip_grow > 0:
            g = s.clip_grow
            disc = np.hypot(*np.mgrid[-g : g + 1, -g : g + 1]) <= g
            clip = np.stack([ndi.binary_dilation(clip[..., c], structure=disc) for c in range(3)], -1)
        return clip

    def _fit(self, system, resid, xy):
        """Joint fit in two passes. -> fluxes (n, 3), the image minus every fitted star.

        Pixels in one star's fit disc also hold its neighbours' halos beyond *their* discs, which no column of the fit
        covers. So the fit runs twice: the second time on the image minus every star's light outside its own disc
        (from the first fluxes). Without this, a faint star 15 px from one 100x brighter absorbs that star's blue halo
        (tests: +2.3 % in B with a single fit)."""
        F = system.solve(resid)
        F = system.solve(resid - self.psf.render(xy, F, resid.shape, outside=self.settings.fit_radius))
        return F, resid - self.psf.render(xy, F, resid.shape)

    def _nearest_neighbour(self, xy, g, scored):
        """Distance from each scored star to its nearest comparable neighbour (at most `neighbour_dmag` fainter), px.

        Only neighbours within twice the largest circle are looked for: a circle is at most half the distance to the
        neighbour, so farther ones never limit it (inf)."""
        s = self.settings
        cap = float(self.psf.radius) if s.r_cap is None else float(s.r_cap)
        nn = np.full(len(scored), np.inf)
        for a, (i, js) in enumerate(zip(scored, cKDTree(xy).query_ball_point(xy[scored], 2 * cap))):
            d = [np.hypot(*(xy[j] - xy[i])) for j in js if j != i and g[j] < g[i] + s.neighbour_dmag]
            nn[a] = min(d) if d else np.inf
        return nn

    def _circles(self, F, nn, noise, shape):
        """Each star's leftover circle radius, px: half the way to its nearest neighbour, and (without a fixed `r_cap`)
        no further than its own modelled green light stays above `circle_sigma` x the sky noise; at least `r_min`."""
        s = self.settings
        cap = float(self.psf.radius) if s.r_cap is None else float(s.r_cap)
        if s.r_cap is None:
            rc, prof = self.psf.radial_profile(shape)
            seen = np.maximum(F[:, 1], 0)[:, None] * prof[None, :] >= s.circle_sigma * noise[1]
            # the outermost ring where the star's light is still seen, to its outer edge
            reach = np.where(seen.any(1), rc[np.where(seen, np.arange(len(rc)), -1).max(1)] + 0.5, s.r_min)
            r = np.minimum(nn / 2, reach)
        else:
            r = nn / 2
        return np.clip(r, s.r_min, max(cap, s.r_min))

    def _add_leftover(self, F, left, xy, r, any_clip):
        """Fitted flux plus the leftover light inside each star's circle. Stars with a clipped pixel in the circle, or
        a circle off the frame, keep the plain fit. -> fluxes (n, 3), clipped (n,)."""
        H, W = left.shape[:2]
        out = F.copy()
        clipped = np.zeros(len(F), bool)
        for a in range(len(F)):
            X, Y = np.rint(xy[a]).astype(int)
            dy, dx = _disc(r[a])
            py, px = Y + dy, X + dx
            if px.min() < 0 or py.min() < 0 or px.max() >= W or py.max() >= H:
                continue
            if any_clip[py, px].any():
                clipped[a] = True
                continue
            out[a] += left[py, px].sum(0)
        return out, clipped

    def _check_positions(self, resid_g, xy, F, noise, ok):
        """Warn when the catalogue sits off the stars: the median offset of photutils centroids of isolated, unclipped,
        bright stars from their catalogue positions."""
        from photutils.centroids import centroid_quadratic, centroid_sources

        H, W = resid_g.shape
        b = _CHECK_BOX // 2 + 1  # the centroid box fits on the frame
        inner = (xy[:, 0] >= b) & (xy[:, 1] >= b) & (xy[:, 0] < W - b) & (xy[:, 1] < H - b)
        k = np.nonzero(ok & inner & (F[:, 1] > _CHECK_MIN_SNR * noise[1]))[0][:_CHECK_STARS]
        if len(k) < _CHECK_MIN_STARS:
            return
        with warnings.catch_warnings():  # a box peaking at its edge (a brighter neighbour): its peak, one star of a median
            warnings.simplefilter("ignore", AstropyUserWarning)
            cx, cy = centroid_sources(resid_g, xy[k, 0], xy[k, 1], box_size=_CHECK_BOX, centroid_func=centroid_quadratic)
        d = np.nanmedian(np.hypot(cx - xy[k, 0], cy - xy[k, 1]))
        if d > self.settings.max_offset_px:
            msg = f"the catalogue sits {d:.1f} px off the stars (median of {len(k)}): check the plate solve"
            warnings.warn(msg, UserWarning, stacklevel=3)
