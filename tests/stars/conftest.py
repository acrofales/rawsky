# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Fixtures for the `rawsky.stars` tests: a synthetic sky whose PSF per channel is known exactly.

The PSF is a Gaussian core plus a wide halo. The halo's share of the light differs per channel and, in blue, falls
from the field centre to the edge (B halo / R halo 4x at the centre, 2x at the edge, like the Pleiades refractor
field). Stars are rendered by sampling the PSF at pixel centres.
"""

import numpy as np
import pytest

from rawsky.stars.psf import Psf


class SyntheticSky:
    """Star fields rendered with a known PSF, and that PSF as a `rawsky.stars.psf.Psf` (to test the fit alone)."""

    stamp_radius = 45
    """PSF stamp half-width, px (the same as `PsfSettings.radius`)."""
    halo_w = 8.0
    """Halo scale, px."""
    halo_r, halo_g, halo_b_centre = 0.05, 0.08, 0.20
    """Halo share of the light in R and G, and in B at the field centre."""

    def halo_share(self, rad):
        """Halo share of the light per channel at field radius `rad` (0 centre, 1 corner)."""
        return np.array([self.halo_r, self.halo_g, self.halo_b_centre * (1 - 0.5 * rad)])

    def psf(self, dx, dy, rad, fwhm=3.5, halo=True):
        """(91, 91, 3) PSF centred at (dx, dy) px from the stamp centre, each channel summing to 1 over the stamp."""
        R = self.stamp_radius
        yy, xx = np.mgrid[-R : R + 1, -R : R + 1]
        r2 = (xx - dx) ** 2 + (yy - dy) ** 2
        s = fwhm / 2.3548
        core = np.exp(-r2 / (2 * s * s))
        core /= core.sum()
        if not halo:
            return np.repeat(core[..., None], 3, -1)
        h = 1 / (1 + r2 / self.halo_w**2) ** 2
        h /= h.sum()
        w = self.halo_share(rad)
        return (1 - w) * core[..., None] + w * h[..., None]

    @staticmethod
    def field_radius(x, y, shape):
        """Distance from the field centre, 0 at the centre and 1 in the corner."""
        H, W = shape[:2]
        return np.hypot(x - W / 2, y - H / 2) / np.hypot(W / 2, H / 2)

    def render(self, xy, flux, shape, *, sky=100.0, noise=1.0, fwhm=3.5, halo=True, clip=None, seed=0, fixed_rad=None):
        """(H, W, 3) float32 image: stars with flux (n,) or (n, 3), sky and Gaussian noise; values above `clip`
        clipped. fixed_rad: one PSF for the whole field (the PSF at that field radius), to match `exact_psf`."""
        H, W = shape
        R = self.stamp_radius
        pad = 2 * R + 2
        img = np.zeros((H + 2 * pad, W + 2 * pad, 3))
        flux = np.asarray(flux, float)
        flux = flux[:, None] * np.ones(3) if flux.ndim == 1 else flux
        for (x, y), f in zip(np.asarray(xy, float), flux):
            X, Y = int(np.floor(x)), int(np.floor(y))
            if not (-R - 1 <= X <= W + R and -R - 1 <= Y <= H + R):
                continue
            rad = self.field_radius(x, y, shape) if fixed_rad is None else fixed_rad
            p = self.psf(x - X, y - Y, rad, fwhm, halo)
            img[Y + pad - R : Y + pad + R + 1, X + pad - R : X + pad + R + 1] += f * p
        img = img[pad:-pad, pad:-pad] + sky + np.random.default_rng(seed).normal(0, noise, (H, W, 3))
        if clip is not None:
            img = np.minimum(img, clip)
        return img.astype(np.float32)

    @staticmethod
    def lattice(shape, spacing=140, margin=60, jitter=10, seed=1):
        """Star positions on a jittered square lattice: every star isolated by about `spacing` px."""
        rng = np.random.default_rng(seed)
        H, W = shape
        xs, ys = np.meshgrid(np.arange(margin, W - margin, spacing), np.arange(margin, H - margin, spacing))
        xy = np.c_[xs.ravel(), ys.ravel()].astype(float)
        return xy + rng.uniform(-jitter, jitter, xy.shape)

    def exact_psf(self, *, fwhm=3.5, halo=True, rad=0.0, noise=1.0, sat=1e9, oversampling=4) -> Psf:
        """A Psf holding the true (field-constant) PSF, oversampled analytically: tests the fit, not the PSF estimate.
        Render the field with the same `rad` (render(..., fixed_rad=rad))."""
        from astropy.nddata import NDData
        from photutils.psf import GriddedPSFModel

        R = self.stamp_radius
        n = 2 * R * oversampling + 1
        u = (np.arange(n) - n // 2) / oversampling
        yy, xx = np.meshgrid(u, u, indexing="ij")
        r2 = xx**2 + yy**2
        s = fwhm / 2.3548
        core = np.exp(-r2 / (2 * s * s))
        core /= core.sum()
        planes = []
        w = self.halo_share(rad) if halo else np.zeros(3)
        h = 1 / (1 + r2 / self.halo_w**2) ** 2
        h /= h.sum()
        for c in range(3):
            p = (1 - w[c]) * core + w[c] * h
            planes.append(p / p.sum() * oversampling**2)
        channels = tuple(
            GriddedPSFModel(NDData(np.array([pl]), meta={"grid_xypos": [(0.0, 0.0)], "oversampling": oversampling}))
            for pl in planes
        )
        grid = np.meshgrid(np.arange(-R, R + 1.0), np.arange(-R, R + 1.0))
        g = channels[1].evaluate(*grid, 1.0, 0.0, 0.0)
        rr = np.hypot(*grid).ravel()
        o = np.argsort(rr)
        hfr = float(np.interp(0.5, np.cumsum(g.ravel()[o]) / g.sum(), rr[o]))
        rr1 = np.hypot(*np.mgrid[-R : R + 1, -R : R + 1])
        truth = self.psf(0.0, 0.0, rad, fwhm, halo)
        ring = np.array([[truth[(rr1 >= r) & (rr1 < r + 1), c].mean() for c in range(3)] for r in range(R + 1)])
        return Psf(channels, np.full(3, float(sat)), np.full(3, float(noise)), hfr, R, (), ring, halo_from=12.0)


@pytest.fixture(scope="session")
def synth() -> SyntheticSky:
    """The synthetic sky: render fields, lay out stars, and build the exact Psf they were rendered with."""
    return SyntheticSky()


@pytest.fixture(scope="session")
def exact_psf(synth) -> Psf:
    """The true PSF of the default synthetic field (centre PSF, halo on, noise 1, no clipping)."""
    return synth.exact_psf()
