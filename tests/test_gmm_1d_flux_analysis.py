"""Unit tests for 1D GMM fitting on ky-marginal flux spectra."""

import numpy as np
import pytest
from hygene.gmm_1d_flux_analysis import (
    GMM1DFrameResult,
    _find_peaks_1d,
    detect_saturation_from_gmm,
    fit_gmm_1d,
    fit_gmm_1d_all_frames,
    integrate_kx,
)


def test_integrate_kx_shape_and_values() -> None:
    """Summing over kx axis gives correct shape and values."""
    flux = np.ones((5, 10))
    q = integrate_kx(flux)
    assert q.shape == (10,)
    np.testing.assert_allclose(q, 5.0)


def test_integrate_kx_preserves_ky_structure() -> None:
    """Q(ky) reflects the ky structure of the input."""
    flux = np.zeros((4, 8))
    flux[:, 3] = 10.0  # spike at ky index 3
    q = integrate_kx(flux)
    assert np.argmax(q) == 3
    assert float(q[3]) == pytest.approx(40.0)


def test_find_peaks_1d_two_bumps() -> None:
    """Finds two peaks in a synthetic two-bump profile."""
    ky = np.linspace(0, 3, 100)
    q = 5.0 * np.exp(-0.5 * ((ky - 0.5) / 0.2) ** 2) + 3.0 * np.exp(
        -0.5 * ((ky - 2.0) / 0.3) ** 2
    )
    peaks = _find_peaks_1d(q, ky, max_peaks=6)
    assert len(peaks) == 2
    # Peaks should be near 0.5 and 2.0
    peaks_sorted = np.sort(peaks)
    assert abs(peaks_sorted[0] - 0.5) < 0.15
    assert abs(peaks_sorted[1] - 2.0) < 0.15


def test_find_peaks_1d_single_peak() -> None:
    """Single dominant peak returns one result."""
    ky = np.linspace(0, 3, 100)
    q = 10.0 * np.exp(-0.5 * ((ky - 1.5) / 0.2) ** 2)
    peaks = _find_peaks_1d(q, ky)
    assert len(peaks) == 1
    assert abs(peaks[0] - 1.5) < 0.15


def test_fit_gmm_1d_recovers_known_bumps() -> None:
    """1D GMM recovers two known Gaussian bumps."""
    rng = np.random.default_rng(42)
    ky = np.linspace(0, 3, 80)
    q = (
        4.0 * np.exp(-0.5 * ((ky - 0.5) / 0.2) ** 2)
        + 3.0 * np.exp(-0.5 * ((ky - 2.0) / 0.3) ** 2)
        + 0.01 * rng.random(len(ky))
    )
    result = fit_gmm_1d(q, ky, n_components=2)

    assert result.means.shape == (2,)
    assert result.variances.shape == (2,)
    assert result.weights.shape == (2,)
    np.testing.assert_allclose(result.weights.sum(), 1.0, atol=1e-6)

    means_sorted = np.sort(result.means)
    assert abs(means_sorted[0] - 0.5) < 0.3
    assert abs(means_sorted[1] - 2.0) < 0.3


def test_fit_gmm_1d_uniform() -> None:
    """Uniform Q(ky) produces valid output."""
    ky = np.linspace(0, 2, 50)
    q = np.ones_like(ky)
    result = fit_gmm_1d(q, ky, n_components=2)

    assert result.means.shape == (2,)
    assert result.variances.shape == (2,)
    np.testing.assert_allclose(result.weights.sum(), 1.0, atol=1e-6)
    assert result.n_active >= 1
    assert np.all(result.variances > 0)


def test_fit_gmm_1d_zero_flux() -> None:
    """Zero flux returns a single default component."""
    ky = np.linspace(0, 2, 50)
    q = np.zeros_like(ky)
    result = fit_gmm_1d(q, ky, n_components=2)

    assert result.means.shape == (1,)
    assert result.weights.shape == (1,)
    np.testing.assert_allclose(result.weights.sum(), 1.0)


def test_fit_gmm_1d_all_frames_batch() -> None:
    """Batch fitting across multiple frames and subplots."""
    rng = np.random.default_rng(123)
    n_kx, n_ky, n_frames = 10, 30, 5
    ky = np.linspace(0, 3, n_ky)
    kx = np.linspace(0, 2, n_kx)

    # Two ky modes at 0.5 and 2.0
    q_template = 4.0 * np.exp(-0.5 * ((ky - 0.5) / 0.2) ** 2) + 3.0 * np.exp(
        -0.5 * ((ky - 2.0) / 0.3) ** 2
    )
    # Broadcast to 2D and add noise
    frames = np.array(
        [
            np.outer(np.ones(n_kx), q_template) + 0.01 * rng.random((n_kx, n_ky))
            for _ in range(n_frames)
        ]
    )

    all_data = {(0, 0): frames, (0, 1): frames}
    results = fit_gmm_1d_all_frames(all_data, kx, ky, n_gaussians=2)

    assert len(results) == 2
    for key in [(0, 0), (0, 1)]:
        assert len(results[key]) == n_frames
        for r in results[key]:
            assert isinstance(r, GMM1DFrameResult)
            assert r.means.shape == (2,)
            np.testing.assert_allclose(r.weights.sum(), 1.0, atol=1e-6)


# ============================================================================
# Saturation onset detection (per-eddy energy)
# ============================================================================


def test_detect_saturation_from_gmm_growth_then_stable() -> None:
    """Detects transition from exponential growth to plateau in eddy energy."""
    rng = np.random.default_rng(99)
    n_growth = 20
    n_stable = 30
    n_total = n_growth + n_stable
    n_ky = 30
    ky = np.linspace(0, 3, n_ky)

    # Q(ky) with a single bump — amplitude grows exponentially then plateaus
    bump = np.exp(-0.5 * ((ky - 1.0) / 0.3) ** 2)
    growth_amplitudes = np.exp(np.linspace(0, 4, n_growth))  # exp growth
    stable_amplitude = growth_amplitudes[-1]
    stable_amplitudes = stable_amplitude * (1.0 + 0.05 * rng.standard_normal(n_stable))
    amplitudes = np.concatenate([growth_amplitudes, stable_amplitudes])

    q_ky_all = np.array([amp * bump for amp in amplitudes])

    frame_results = [
        GMM1DFrameResult(
            means=np.array([1.0, 2.5]),
            variances=np.array([0.09, 0.09]),
            weights=np.array([0.7, 0.3]),
            n_active=2,
        )
        for _ in range(n_total)
    ]
    frame_times = list(np.linspace(0.0, 500.0, n_total))

    onset, eddy_energies = detect_saturation_from_gmm(
        frame_results, frame_times, q_ky_all
    )

    # Transition is around frame 20 → time ~200
    transition_time = frame_times[n_growth]
    assert onset < transition_time + 100.0, (
        f"Onset {onset} should be near transition at {transition_time}"
    )
    assert onset > 0.0
    assert eddy_energies.shape == (2, n_total)


def test_detect_saturation_from_gmm_too_few_frames() -> None:
    """Returns fallback when too few frames are provided."""
    n_ky = 20
    q_ky_all = np.ones((5, n_ky))

    frame_results = [
        GMM1DFrameResult(
            means=np.array([1.0]),
            variances=np.array([0.04]),
            weights=np.array([1.0]),
            n_active=1,
        )
        for _ in range(5)
    ]
    frame_times = list(np.linspace(0.0, 100.0, 5))

    onset, eddy_energies = detect_saturation_from_gmm(
        frame_results, frame_times, q_ky_all, fallback_time=999.0
    )
    assert onset == 999.0
    assert eddy_energies.shape[0] == 1


def test_detect_saturation_from_gmm_already_saturated() -> None:
    """Returns fallback when energy is constant from the start."""
    n = 50
    n_ky = 20
    q_ky_all = np.ones((n, n_ky))  # Constant total flux

    frame_results = [
        GMM1DFrameResult(
            means=np.array([1.0]),
            variances=np.array([0.04]),
            weights=np.array([1.0]),
            n_active=1,
        )
        for _ in range(n)
    ]
    frame_times = list(np.linspace(0.0, 500.0, n))

    onset, _ = detect_saturation_from_gmm(
        frame_results, frame_times, q_ky_all, fallback_time=200.0
    )
    assert onset == 200.0
