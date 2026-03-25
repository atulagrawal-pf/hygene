"""Tests for growth rate saturation analysis."""

import matplotlib
import numpy as np
import pytest
from hygene.saturation_analysis import (
    compute_growth_rate,
    detect_saturation_time,
)

matplotlib.use("Agg")


@pytest.fixture()
def rng() -> np.random.Generator:
    return np.random.default_rng(42)


def test_growth_rate_exponential_is_constant() -> None:
    """Growth rate of pure exponential should be approximately constant."""
    gamma_true = 0.05
    time = np.linspace(0, 400, 4000)
    data = np.exp(gamma_true * time)

    gamma, gamma_time = compute_growth_rate(data, time)

    # Middle portion should be close to γ_true (edges affected by SavGol)
    mid = slice(len(gamma) // 4, 3 * len(gamma) // 4)
    np.testing.assert_allclose(np.mean(gamma[mid]), gamma_true, atol=0.005)


def test_growth_rate_saturated_signal_is_small(
    rng: np.random.Generator,
) -> None:
    """Saturated signal (constant amplitude + noise) should have γ ≈ 0."""
    time = np.linspace(0, 500, 5000)
    data = 1.0 + rng.standard_normal(5000) * 0.1

    gamma, gamma_time = compute_growth_rate(data, time)

    # Middle portion should have γ near zero
    mid = slice(len(gamma) // 4, 3 * len(gamma) // 4)
    assert np.mean(np.abs(gamma[mid])) < 0.05


def test_growth_rate_decreases_after_saturation(
    rng: np.random.Generator,
) -> None:
    """Growth-then-saturation signal should show γ dropping."""
    time = np.linspace(0, 500, 5000)
    t_sat = 150.0
    amplitude = np.where(time < t_sat, np.exp(0.05 * time), np.exp(0.05 * t_sat))
    data = amplitude + rng.standard_normal(5000) * 0.1

    gamma, gamma_time = compute_growth_rate(data, time)

    early_mask = gamma_time < 100
    late_mask = gamma_time > 300
    assert np.mean(gamma[early_mask]) > np.mean(gamma[late_mask])


def test_detect_saturation_near_true_transition(
    rng: np.random.Generator,
) -> None:
    """Saturation time should be near the true transition point."""
    time = np.linspace(0, 600, 6000)
    true_saturation = 150.0
    amplitude = np.where(
        time < true_saturation,
        np.exp(0.05 * time),
        np.exp(0.05 * true_saturation),
    )
    data = amplitude + rng.standard_normal(6000) * 0.5

    sat_time, sat_idx = detect_saturation_time(data, time)

    # Should detect saturation within a reasonable window of the true value.
    # SavGol smoothing introduces some lag proportional to the window size.
    assert sat_time > true_saturation * 0.5
    assert sat_time < true_saturation + 150.0


def test_detect_saturation_pure_exponential_returns_end() -> None:
    """Pure exponential growth should report no saturation (returns end)."""
    time = np.linspace(0, 400, 4000)
    data = np.exp(0.05 * time)

    sat_time, sat_idx = detect_saturation_time(data, time)

    assert sat_time == pytest.approx(time[-1], rel=0.01)


def test_growth_rate_handles_negative_flux(
    rng: np.random.Generator,
) -> None:
    """Negative fluxes should be handled via absolute value."""
    time = np.linspace(0, 200, 2000)
    data = -np.exp(0.03 * time) + rng.standard_normal(2000) * 0.1

    gamma, gamma_time = compute_growth_rate(data, time)

    assert len(gamma) > 0
    assert not np.any(np.isnan(gamma))


def test_growth_rate_all_zero_returns_finite() -> None:
    """All-zero data should return finite growth rate (clamped to epsilon)."""
    time = np.linspace(0, 100, 1000)
    data = np.zeros(1000)

    gamma, gamma_time = compute_growth_rate(data, time)

    assert not np.any(np.isnan(gamma))
    assert not np.any(np.isinf(gamma))


def test_growth_rate_short_data_does_not_crash() -> None:
    """Very short data should not crash."""
    time = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    data = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

    gamma, gamma_time = compute_growth_rate(data, time)

    assert len(gamma) > 0
    assert not np.any(np.isnan(gamma))
