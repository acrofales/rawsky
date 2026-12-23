# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import cv2
import numpy as np
import pytest

from rawsky import agreement
from rawsky.agreement import Agreement, AgreementSettings

SMALL = {"scales_px": (4.0, 8.0, 16.0), "bin": 2, "reference_px": 8.0, "stride": 1}
"""Scales small enough for a test field to hold thousands of independent patches per band (a correlation from N
patches is uncertain by ~1/sqrt(N)); real stacks are 10x larger, which is what the default scales are for."""
ONE_LEVEL = AgreementSettings(level_edges=(1.0, 1e6), **SMALL)
"""Every pixel above the sky in one level bin: tests that are not about levels."""


def _rgb(lum, t, e=0.0):
    """Channels with mean `lum` and colour indices t = ln(B/R), e = 2 ln G - ln(RB)."""
    c = np.dstack([np.exp(-t / 2 - e / 6), np.exp(e / 3 + 0 * t), np.exp(t / 2 - e / 6)])
    return (lum[..., None] * c / c.mean(2, keepdims=True)).astype(np.float32)


@pytest.fixture
def stacks():
    """Two independent noisy copies of one coloured field, and the field without noise.

    level: brightness in noise sigmas (left third: empty sky); t_amp: amplitude of a random warm-blue pattern between `band` px
    (Gaussian sigmas); blob: brightness falls off from the centre (levels populated) instead of a flat field."""

    def make(shape=(768, 768), level=50.0, t_amp=0.0, band=(4.0, 8.0), noise=1.0, seed=0, blob=False):
        rng = np.random.default_rng(seed)
        h, w = shape
        if blob:
            yy, xx = np.mgrid[:h, :w]
            lum = level * np.exp(-((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / (2 * (min(h, w) / 5) ** 2))
        else:
            lum = np.full(shape, level)
            lum[:, : w // 3] = 0  # empty sky, where the sky level and noise are measured
        t = np.zeros(shape)
        if t_amp:
            white = rng.standard_normal(shape).astype(np.float32)
            p = cv2.GaussianBlur(white, (0, 0), band[0]) - cv2.GaussianBlur(white, (0, 0), band[1])
            t = t_amp * p / p.std()
        clean = _rgb(lum, t)
        a = clean + rng.normal(0, noise, clean.shape).astype(np.float32)
        b = clean + rng.normal(0, noise, clean.shape).astype(np.float32)
        return a, b, clean

    return make


def _cells(ag):
    """Populated cells of both indices."""
    return np.isfinite(ag.r)


def test_identical_stacks_agree(stacks):
    a, _, _ = stacks(t_amp=0.2)
    ag = agreement.measure(a, a, settings=ONE_LEVEL)
    assert _cells(ag).any()
    assert np.allclose(ag.r[_cells(ag)], 1, atol=1e-6)


def test_independent_noise_disagrees(stacks):
    a, b, _ = stacks(level=30.0)
    ag = agreement.measure(a, b, settings=ONE_LEVEL)
    assert _cells(ag).all()
    assert np.abs(ag.r).max() < 0.05


def test_share_matches_signal_over_signal_plus_noise(stacks):
    """r in each band = S^2 / (S^2 + N^2), with S the band's amplitude without noise and S^2 + N^2 with it.

    The sky edge is masked in both runs, so both judge the same pixels (the noise-free run's level edge sits lower)."""
    a, b, clean = stacks(level=20.0, t_amp=0.02)
    mask = np.ones(a.shape[:2], bool)
    mask[:, 224:320] = False
    noisy = agreement.measure(a, b, mask, settings=ONE_LEVEL)
    trace = np.random.default_rng(9).normal(0, 1e-3, clean.shape).astype(np.float32)  # sky noise must exist
    signal = agreement.measure(clean + trace, clean + trace, mask, settings=ONE_LEVEL)
    expected = signal.amplitude[0] ** 2 / noisy.amplitude[0] ** 2
    assert np.abs(noisy.r[0] - expected).max() < 0.05
    assert np.nanmax(noisy.r[0]) > 0.3  # the test field has real signal in at least one band
    assert np.abs(noisy.r[1]).max() < 0.05  # no green-pink pattern was injected


def test_scale_and_balance_do_not_matter(stacks):
    """Another night 30 % dimmer and bluer (per-channel factors) measures the same agreement."""
    a, b, _ = stacks(level=20.0, t_amp=0.02)
    base = agreement.measure(a, b, settings=ONE_LEVEL)
    other = agreement.measure(a, b * np.float32([0.7 * 0.9, 0.7, 0.7 * 1.1]), settings=ONE_LEVEL)
    assert np.abs(other.r - base.r).max() < 0.02


def test_pedestal_does_not_matter(stacks):
    """A sky pedestal per channel (Siril output) is measured and taken off."""
    a, b, _ = stacks(level=20.0, t_amp=0.02, blob=True)
    s = AgreementSettings(level_edges=(1.0, 5.0, 1e6), **SMALL)
    base = agreement.measure(a, b, settings=s)
    ped = agreement.measure(a + np.float32([3, 5, 4]), b + np.float32([6, 2, 1]), settings=s)
    ok = _cells(base) & _cells(ped)
    assert ok.sum() > 4
    assert np.abs(ped.r[ok] - base.r[ok]).max() < 0.03


def test_mask_holes_do_not_leak(stacks):
    """A frame with its right half masked measures what the left half alone does: no zeros pulled in."""
    a, b, _ = stacks(shape=(768, 1536), level=20.0, t_amp=0.02)
    mask = np.zeros(a.shape[:2], bool)
    mask[:, :768] = True
    half = agreement.measure(a, b, mask, settings=ONE_LEVEL)
    alone = agreement.measure(a[:, :768], b[:, :768], settings=ONE_LEVEL)
    assert np.abs(half.r - alone.r).max() < 0.02


def test_sparse_cell_is_nan_with_zero_share(stacks):
    a, b, _ = stacks(level=20.0)
    ag = agreement.measure(a, b, settings=AgreementSettings(level_edges=(1.0, 1e3, 1e6), **SMALL))
    assert np.isnan(ag.r[:, 1]).all() and (ag.n[:, 1] < ag.settings.min_pixels).all()
    assert (ag.real_share()[:, 1] == 0).all()
    assert np.isfinite(ag.r[:, 0]).all()


def test_dark_and_negative_channels_stay_finite(stacks):
    """Sky-subtracted pixels at or below zero are floored: no inf or NaN anywhere."""
    a, b, _ = stacks(level=3.0, blob=True)
    a[:100] = -5.0
    ag = agreement.measure(a, b, settings=AgreementSettings(level_edges=(0.5, 1e6), **SMALL))
    assert np.isfinite(ag.amplitude[_cells(ag)]).all()
    assert not np.isinf(ag.r).any()


def test_odd_shape_and_nan_pixels(stacks):
    a, b, _ = stacks(shape=(771, 769), level=20.0, t_amp=0.02)
    a[200:240, 300:340] = np.nan
    ag = agreement.measure(a, b, settings=ONE_LEVEL)
    assert _cells(ag).all() and np.isfinite(ag.r).all()


def test_share_is_spearman_brown_clipped():
    s = AgreementSettings(level_edges=(1.0, 2.0), scales_px=(8.0, 16.0))
    r = np.array([[[0.5]], [[-0.2]]])
    ag = Agreement(r=r, amplitude=np.ones_like(r), n=np.full(r.shape, 500), level_edges_flux=np.array([1.0, 2.0]),
                   sky=np.zeros(3), sky_noise=1.0, settings=s)
    assert ag.real_share()[0, 0, 0] == pytest.approx(2 * 0.5 / 1.5)
    assert ag.real_share()[1, 0, 0] == 0


def test_table_has_one_row_per_cell(stacks):
    a, b, _ = stacks(level=20.0, blob=True)
    s = AgreementSettings(level_edges=(1.0, 5.0, 1e6))
    ag = agreement.measure(a, b, settings=s)
    rows = ag.table()
    n_bands = len(s.scales_px) - 1
    assert len(rows) == 2 * 2 * n_bands
    first = rows[0]
    assert (first.index, first.level_lo, first.level_hi, first.scale_lo, first.scale_hi) == ("t", 1.0, 5.0, 8.0, 16.0)
    assert first.share == ag.real_share()[0, 0, 0]


@pytest.mark.parametrize(
    "bad",
    [
        {"scales_px": (8.0,)},
        {"scales_px": (16.0, 8.0)},
        {"scales_px": (0.0, 8.0)},
        {"bin": 0},
        {"level_edges": (5.0,)},
        {"level_edges": (5.0, 2.0)},
        {"outlier_mad": 0.0},
        {"floor_sigma": -1.0},
        {"stride": 0},
        {"min_pixels": 0},
        {"min_weight": 1.5},
        {"sky_quantile": 0.0},
        {"reference_px": 0.0},
        {"fine_share": 1.5},
    ],
)
def test_impossible_settings_raise(bad):
    with pytest.raises(ValueError):
        AgreementSettings(**bad)


def test_noise_free_stacks_are_refused():
    """Levels are in sky-noise units: a stack without sky noise has no unit, and is refused, not measured as NaN."""
    flat = np.full((256, 256, 3), 5.0, np.float32)
    with pytest.raises(ValueError, match="sky noise"):
        agreement.measure(flat, flat)


def test_stacks_must_match(stacks):
    a, b, _ = stacks()
    with pytest.raises(ValueError):
        agreement.measure(a, b[:-8])
    with pytest.raises(ValueError):
        agreement.measure(a[..., 0], b[..., 0])
