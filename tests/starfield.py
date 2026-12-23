# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Synthetic star fields with a known PSF per channel, for the star-colour tests.

The PSF is a Gaussian core plus a wide halo. The halo's share of the light differs per channel and, in blue, falls
from the field centre to the edge (B halo / R halo 4x at the centre, 2x at the edge, like the Phase A Pleiades
refractor field). Stars are rendered by sampling the PSF at pixel centres.
"""

import numpy as np

R_STAMP = 45
HALO_W = 8.0  # halo scale, px
HALO_R, HALO_G = 0.05, 0.08
HALO_B_CENTRE = 0.20


def halo_share(rad):
    """Halo share of the light per channel at field radius `rad` (0 centre, 1 corner)."""
    return np.array([HALO_R, HALO_G, HALO_B_CENTRE * (1 - 0.5 * rad)])


def psf(dx, dy, rad, fwhm=3.5, halo=True):
    """(91, 91, 3) PSF centred at (dx, dy) px from the stamp centre, each channel summing to 1 over the stamp."""
    yy, xx = np.mgrid[-R_STAMP : R_STAMP + 1, -R_STAMP : R_STAMP + 1]
    r2 = (xx - dx) ** 2 + (yy - dy) ** 2
    s = fwhm / 2.3548
    core = np.exp(-r2 / (2 * s * s))
    core /= core.sum()
    if not halo:
        return np.repeat(core[..., None], 3, -1)
    h = 1 / (1 + r2 / HALO_W**2) ** 2
    h /= h.sum()
    w = halo_share(rad)
    return (1 - w) * core[..., None] + w * h[..., None]


_true_psf = psf


def field_radius(x, y, shape):
    H, W = shape[:2]
    return np.hypot(x - W / 2, y - H / 2) / np.hypot(W / 2, H / 2)


def render(xy, flux, shape, *, sky=100.0, noise=1.0, fwhm=3.5, halo=True, clip=None, seed=0, fixed_rad=None):
    """(H, W, 3) float32 image: stars with flux (n,) or (n, 3), sky and Gaussian noise; values above `clip` clipped.
    fixed_rad: one PSF for the whole field (the PSF at that field radius), to match `exact_model`."""
    H, W = shape
    pad = 2 * R_STAMP + 2
    img = np.zeros((H + 2 * pad, W + 2 * pad, 3))
    flux = np.asarray(flux, float)
    flux = flux[:, None] * np.ones(3) if flux.ndim == 1 else flux
    for (x, y), f in zip(np.asarray(xy, float), flux):
        X, Y = int(np.floor(x)), int(np.floor(y))
        if not (-R_STAMP - 1 <= X <= W + R_STAMP and -R_STAMP - 1 <= Y <= H + R_STAMP):
            continue
        rad = field_radius(x, y, shape) if fixed_rad is None else fixed_rad
        p = psf(x - X, y - Y, rad, fwhm, halo)
        img[Y + pad - R_STAMP : Y + pad + R_STAMP + 1, X + pad - R_STAMP : X + pad + R_STAMP + 1] += f * p
    img = img[pad:-pad, pad:-pad] + sky + np.random.default_rng(seed).normal(0, noise, (H, W, 3))
    if clip is not None:
        img = np.minimum(img, clip)
    return img.astype(np.float32)


def lattice(shape, spacing=140, margin=60, jitter=10, seed=1):
    """Star positions on a jittered square lattice: every star isolated by about `spacing` px."""
    rng = np.random.default_rng(seed)
    H, W = shape
    xs, ys = np.meshgrid(np.arange(margin, W - margin, spacing), np.arange(margin, H - margin, spacing))
    xy = np.c_[xs.ravel(), ys.ravel()].astype(float)
    return xy + rng.uniform(-jitter, jitter, xy.shape)


def exact_model(*, fwhm=3.5, halo=True, rad=0.0, noise=1.0, sat=1e9, oversampling=4):
    """A PsfModel holding the true (field-constant) PSF, oversampled analytically: tests the fit, not the PSF estimate.
    Render the field with the same `rad` (render(..., fixed_rad=rad))."""
    from astropy.nddata import NDData
    from photutils.psf import GriddedPSFModel

    from rawsky.stars import colour as SC

    n = 2 * R_STAMP * oversampling + 1
    u = (np.arange(n) - n // 2) / oversampling
    yy, xx = np.meshgrid(u, u, indexing="ij")
    r2 = xx**2 + yy**2
    s = fwhm / 2.3548
    core = np.exp(-r2 / (2 * s * s))
    core /= core.sum()
    planes = []
    w = halo_share(rad) if halo else np.zeros(3)
    h = 1 / (1 + r2 / HALO_W**2) ** 2
    h /= h.sum()
    for c in range(3):
        p = (1 - w[c]) * core + w[c] * h
        planes.append(p / p.sum() * oversampling**2)
    psf = tuple(
        GriddedPSFModel(NDData(np.array([pl]), meta={"grid_xypos": [(0.0, 0.0)], "oversampling": oversampling}))
        for pl in planes
    )
    g = psf[1].evaluate(*np.meshgrid(np.arange(-R_STAMP, R_STAMP + 1.0), np.arange(-R_STAMP, R_STAMP + 1.0)), 1.0, 0.0, 0.0)
    rr = np.hypot(*np.meshgrid(np.arange(-R_STAMP, R_STAMP + 1.0), np.arange(-R_STAMP, R_STAMP + 1.0))).ravel()
    o = np.argsort(rr)
    hfr = float(np.interp(0.5, np.cumsum(g.ravel()[o]) / g.sum(), rr[o]))
    rr1 = np.hypot(*np.mgrid[-R_STAMP : R_STAMP + 1, -R_STAMP : R_STAMP + 1])
    truth = _true_psf(0.0, 0.0, rad, fwhm, halo)  # `psf` is the model tuple here
    ring = np.array([[truth[(rr1 >= r) & (rr1 < r + 1), c].mean() for c in range(3)] for r in range(R_STAMP + 1)])
    return SC.PsfModel(psf, np.full(3, float(sat)), np.full(3, float(noise)), hfr, R_STAMP, (), ring)
