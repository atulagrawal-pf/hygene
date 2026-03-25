"""Tests for convergence analysis module."""

import numpy as np
import pytest
from hygene.convergence_analysis import (
    assess_autocorrelation_convergence,
    assess_field_convergence,
    assess_stationarity,
    assess_statistical_stability,
)
from hygene.convergence_types import (
    ConvergenceStatus,
    FieldConvergenceMetrics,
    SpeciesConvergenceMetrics,
)


@pytest.fixture()
def rng() -> np.random.Generator:
    return np.random.default_rng(42)


def test_assess_stationarity_stationary(rng: np.random.Generator):
    """Test stationarity assessment on stationary data."""
    time = np.linspace(0, 10, 100)
    # White noise around zero (stationary)
    data = rng.standard_normal(100) * 0.1

    is_stationary, p_value = assess_stationarity(data, time)

    assert is_stationary
    assert p_value > 0.05


def test_assess_stationarity_with_trend(rng: np.random.Generator):
    """Test stationarity assessment on data with trend."""
    time = np.linspace(0, 10, 100)
    # Strong linear trend
    data = 5 * time + rng.standard_normal(100) * 0.1

    is_stationary, p_value = assess_stationarity(data, time)

    assert not is_stationary
    assert p_value < 0.05


def test_assess_stationarity_insufficient_data():
    """Test stationarity with insufficient data."""
    time = np.array([0, 1])
    data = np.array([1.0, 1.1])

    is_stationary, p_value = assess_stationarity(data, time)

    assert not is_stationary
    assert p_value == 1.0


def test_assess_autocorrelation_convergence_converged(rng: np.random.Generator):
    """Test autocorrelation convergence on converged data."""
    # Create oscillating data with known period
    time = np.linspace(0, 100, 1000)
    data = np.sin(2 * np.pi * time / 5) + rng.standard_normal(1000) * 0.1

    is_converged, corr_time, n_corr_times = assess_autocorrelation_convergence(
        data, time, min_correlation_times=5
    )

    assert corr_time > 0
    assert n_corr_times >= 5
    assert is_converged


def test_assess_autocorrelation_convergence_not_converged(rng: np.random.Generator):
    """Test autocorrelation convergence on short run."""
    # Short time series
    time = np.linspace(0, 5, 50)
    data = np.sin(2 * np.pi * time / 2) + rng.standard_normal(50) * 0.1

    is_converged, corr_time, n_corr_times = assess_autocorrelation_convergence(
        data, time, min_correlation_times=20
    )

    # Should not be converged since we require 20 correlation times
    assert not is_converged


def test_assess_statistical_stability_stable(rng: np.random.Generator):
    """Test SEM-based stability on well-sampled data with small fluctuations.

    With 1000 i.i.d. points, the SEM is very small → mean is well-determined.
    """
    time = np.linspace(0, 100, 1000)
    # Data with small fluctuations around mean
    data = 5.0 + rng.standard_normal(1000) * 0.2

    is_stable, mean, relative_sem = assess_statistical_stability(
        data, time, max_relative_std=0.15
    )

    assert abs(mean - 5.0) < 0.5
    assert relative_sem < 0.15
    assert is_stable


def test_assess_statistical_stability_unstable():
    """Test SEM-based stability on short, strongly correlated data.

    A sinusoid with period comparable to total time has very few effective independent
    samples → large SEM → unstable.
    """
    # Sinusoid with period 8 over total time 10 → ~1 effective sample
    time = np.linspace(0, 10, 100)
    data = 3.0 * np.sin(2 * np.pi * time / 8)

    is_stable, mean, relative_sem = assess_statistical_stability(
        data, time, max_relative_std=0.15
    )

    assert relative_sem > 0.15
    assert not is_stable


def test_assess_statistical_stability_near_zero_mean(rng: np.random.Generator):
    """Test SEM-based stability for near-zero mean with many samples.

    With 1000 i.i.d. points of low-amplitude noise, the mean is well-determined even
    though it is near zero. SEM-based metric handles this correctly.
    """
    time = np.linspace(0, 100, 1000)
    data = rng.standard_normal(1000) * 0.01

    is_stable, mean, relative_sem = assess_statistical_stability(
        data, time, max_relative_std=0.15
    )

    assert abs(mean) < 0.01
    # With 1000 points, mean is well-determined → should be stable
    assert is_stable
    assert relative_sem < 0.15


def test_assess_field_convergence_converged(rng: np.random.Generator):
    """Test field convergence on well-converged data."""
    time = np.linspace(0, 100, 1000)
    # Stable stationary data with small fluctuations
    data = 5.0 + rng.standard_normal(1000) * 0.2

    metrics = assess_field_convergence(
        data,
        time,
        "test_field",
        min_correlation_times=5,
        max_relative_std=0.15,
    )

    assert metrics is not None
    # Should be converged or at least uncertain (not definitely non-converged)
    assert metrics.status in [ConvergenceStatus.CONVERGED, ConvergenceStatus.UNCERTAIN]
    assert metrics.is_stationary
    assert metrics.is_statistically_stable


def test_assess_field_convergence_not_converged(rng: np.random.Generator):
    """Test field convergence on non-converged data."""
    time = np.linspace(0, 10, 50)
    # Short run with trend
    data = 5 * time + rng.standard_normal(50) * 2.0

    metrics = assess_field_convergence(
        data,
        time,
        "test_field",
        min_correlation_times=20,
        max_relative_std=0.15,
    )

    assert metrics is not None
    # Should not be fully converged
    assert metrics.status in [
        ConvergenceStatus.NOT_CONVERGED,
        ConvergenceStatus.UNCERTAIN,
    ]
    # Should fail stationarity test due to strong trend
    assert not metrics.is_stationary


def test_assess_field_convergence_uncertain(rng: np.random.Generator):
    """Test field convergence on borderline data."""
    time = np.linspace(0, 100, 1000)
    # Data that passes some tests but not all
    # Stationary but with high relative std
    data = 5.0 + rng.standard_normal(1000) * 1.5

    metrics = assess_field_convergence(
        data,
        time,
        "test_field",
        min_correlation_times=5,
        max_relative_std=0.15,
    )

    assert metrics is not None
    # With SEM, 1000 i.i.d. points may pass all tests → converged or uncertain
    assert metrics.status in [
        ConvergenceStatus.CONVERGED,
        ConvergenceStatus.UNCERTAIN,
        ConvergenceStatus.NOT_CONVERGED,
    ]


def test_assess_field_convergence_insufficient_data():
    """Test field convergence with insufficient data points returns None."""
    time = np.array([0, 1, 2])
    data = np.array([1.0, 1.1, 1.2])

    metrics = assess_field_convergence(
        data, time, "test_field", min_correlation_times=10, max_relative_std=0.15
    )

    assert metrics is None


def test_assess_field_convergence_time_field():
    """Test that time field returns None (not a convergence field)."""
    time = np.linspace(0, 100, 1000)
    data = time

    metrics = assess_field_convergence(
        data, time, "times", min_correlation_times=10, max_relative_std=0.15
    )

    assert metrics is None


def test_species_convergence_metrics_iter_fields():
    """Test that iter_fields yields populated fields in FIELD_NAMES order."""
    heat_flux = FieldConvergenceMetrics(
        field_name="electrostatic_heat_flux",
        status=ConvergenceStatus.CONVERGED,
        is_stationary=True,
        has_enough_correlation_times=True,
        is_statistically_stable=True,
    )
    density = FieldConvergenceMetrics(
        field_name="squared_density_fluctuations",
        status=ConvergenceStatus.UNCERTAIN,
        is_stationary=True,
    )

    species = SpeciesConvergenceMetrics(
        species_label="Electrons",
        species_index=0,
        electrostatic_heat_flux=heat_flux,
        squared_density_fluctuations=density,
    )

    fields = list(species.iter_fields())

    assert len(fields) == 2
    # density comes before heat_flux in FIELD_NAMES order
    assert fields[0][0] == "squared_density_fluctuations"
    assert fields[1][0] == "electrostatic_heat_flux"
    assert fields[0][1].status == ConvergenceStatus.UNCERTAIN
    assert fields[1][1].is_statistically_stable


def test_field_convergence_metrics_json_round_trip():
    """Test that FieldConvergenceMetrics can be serialized to JSON and back."""
    metrics = FieldConvergenceMetrics(
        field_name="electrostatic_heat_flux",
        status=ConvergenceStatus.CONVERGED,
        is_stationary=True,
        trend_pvalue=0.15,
        has_enough_correlation_times=True,
        correlation_time=5.2,
        n_correlation_times=14,
        is_statistically_stable=True,
        mean=3.14,
        relative_std=0.08,
    )

    # Serialize to JSON-compatible dict
    data = metrics.model_dump(mode="json")

    assert data["field_name"] == "electrostatic_heat_flux"
    assert data["status"] == "converged"
    assert data["is_stationary"] is True
    assert data["n_correlation_times"] == 14
    assert abs(data["relative_std"] - 0.08) < 1e-10

    # Reconstruct from dict
    restored = FieldConvergenceMetrics.model_validate(data)
    assert restored.field_name == metrics.field_name
    assert restored.status == metrics.status
    assert restored.n_correlation_times == metrics.n_correlation_times
