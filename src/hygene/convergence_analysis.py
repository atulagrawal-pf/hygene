"""Convergence analysis for GENE plasma turbulence simulations.

This module provides tools to assess convergence of GENE turbulence runs by analyzing
time series data from nrg files. It evaluates convergence using multiple statistical
criteria and provides visualization tools.
"""

from __future__ import annotations

import json
import logging
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from hygene.gene_types import GeneProcessedData
from hygene.gene_processing import process_raw_gene_outputs
from hygene import convergence_scoring
from hygene.convergence_settings import ConvergenceSettings
from hygene.convergence_types import (
    ANALYZABLE_FIELD_NAMES,
    FIELD_NAMES,
    ConvergenceStatus,
    FieldConvergenceMetrics,
    FieldImportance,
    RunConvergenceResult,
    SpeciesConvergenceMetrics,
)
from hygene.wavelet_analysis import (
    plot_combined_spectrogram,
)
from hygene.wavelet_settings import WaveletSettings
from hygene.nrg_io import (
    autocorrelation_time_1d,
)
from scipy import stats
from hygene._types import NpOrJaxArray

logger = logging.getLogger(__name__)

# ============================================================================
# Constants
# ============================================================================

# Statistical test thresholds
P_VALUE_THRESHOLD = 0.05  # p-value threshold for stationarity test
MEAN_THRESHOLD = 0.1  # Threshold for deciding relative vs absolute metrics
EPSILON = 1e-10  # Small value for numerical comparisons
MIN_DATA_POINTS = 10  # Minimum data points needed for analysis

# Transient detection parameters
DEFAULT_WINDOW_SIZE = 50  # Window size for transient detection
DEFAULT_STABILITY_THRESHOLD = 0.15  # Variance stability threshold

# Stationarity test parameters
MAX_RELATIVE_DRIFT = 0.2  # Max 20% relative drift for stationarity
ABSOLUTE_DRIFT_FACTOR = 2.0  # Allow drift up to 2× fluctuation magnitude


# ============================================================================
# Validation Helpers
# ============================================================================


def _validate_species_indices(species_indices: list[int], n_species: int) -> None:
    """Validate that species indices are within valid range.

    Args:
        species_indices: List of species indices to validate
        n_species: Total number of species in the data

    Raises:
        ValueError: If any species index is out of range
    """
    invalid_indices = [i for i in species_indices if i >= n_species]
    if invalid_indices:
        raise ValueError(
            f"Species indices {invalid_indices} out of range. "
            f"File contains {n_species} species (indices 0-{n_species - 1})."
        )


def _validate_field_names(fields: list[str]) -> None:
    """Validate that field names are valid.

    Args:
        fields: List of field names to validate

    Raises:
        ValueError: If any field name is invalid
    """
    invalid_fields = [f for f in fields if f not in FIELD_NAMES]
    if invalid_fields:
        raise ValueError(
            f"Invalid field names: {invalid_fields}. "
            f"Valid fields: {ANALYZABLE_FIELD_NAMES}"
        )


def _validate_species_labels(
    species_labels: list[str], species_indices: list[int]
) -> None:
    """Validate that species labels match species indices.

    Args:
        species_labels: List of species labels
        species_indices: List of species indices

    Raises:
        ValueError: If counts don't match
    """
    if len(species_labels) != len(species_indices):
        raise ValueError(
            f"Number of species_labels ({len(species_labels)}) must match "
            f"number of species_indices ({len(species_indices)})"
        )


# ============================================================================
# Transient Detection
# ============================================================================


def detect_transient_end(
    data: NpOrJaxArray,
    time: NpOrJaxArray | None = None,
    exclude_initial_time: float = 200.0,
) -> int:
    """Detect when transient phase ends using expert-recommended approach.

    **EXPERT-CALIBRATED**: Based on domain expert recommendation to exclude
    first 200 a/c_s as standard practice in GENE simulations.

    Finds the timestep index where time >= exclude_initial_time.

    Args:
        data: Time series data (e.g., particle flux, heat flux)
        time: Time array in a/c_s units (required for time-based exclusion)
        exclude_initial_time: Amount of initial time to exclude in a/c_s (default 200.0)

    Returns:
        Index where transient ends (0 if time array not provided or data too short)
    """
    if time is None:
        return 0

    # Find the first index where time >= exclude_initial_time
    indices = np.where(time >= exclude_initial_time)[0]

    if len(indices) > 0:
        return int(indices[0])
    else:
        # If no time point reaches the threshold, return 0 (keep all data)
        return 0


# ============================================================================
# Convergence Tests
# ============================================================================


def assess_stationarity(
    data: NpOrJaxArray,
    time: NpOrJaxArray,
    max_relative_slope: float = MAX_RELATIVE_DRIFT,
    exclude_initial_time: float = 200.0,
    p_value_threshold: float = P_VALUE_THRESHOLD,
) -> tuple[bool, float]:
    """Check if time series is stationary using linear trend test.

    Answers: Is the signal drifting? (trend test)

    Fits y(t) = a + b*t via OLS (Hamilton 1994, Ch. 16) and tests the null
    hypothesis b = 0. Because with 10k+ turbulent datapoints you almost always
    get a statisically significant slope even when the drift is negligble, we
    also check practical significance (Wasserstein & Lazar 2016): the total
    drift |b|*dT must stay below max_relative_slope of the mean.

    The first exclude_initial_time a/c_s are cut as transient before testing.

    Args:
        data: Time series data
        time: Time points in a/c_s
        max_relative_slope: Maximum acceptable total relative change
        exclude_initial_time: Amount of initial time to exclude in a/c_s (default 200.0)
        p_value_threshold: P-value threshold for stationarity test

    Returns:
        Tuple of (is_stationary, trend_pvalue)
    """
    if len(data) < MIN_DATA_POINTS:
        return False, 1.0

    # Exclude initial transient
    transient_end = detect_transient_end(
        data, time=time, exclude_initial_time=exclude_initial_time
    )

    # Extract steady-state portion
    data_steady = data[transient_end:]
    time_steady = time[transient_end:]

    if len(data_steady) < 3:
        return False, 1.0

    # Perform linear regression to detect trend
    linregress_result = stats.linregress(time_steady, data_steady)
    p_value: float = linregress_result.pvalue  # type: ignore[attr-defined]
    slope: float = linregress_result.slope  # type: ignore[attr-defined]

    # Check practical significance of drift
    is_stationary_practical = _check_drift_practical_significance(
        data_steady, time_steady, slope, max_relative_slope
    )

    # Stationary if: (p-value > threshold) OR (practical test passes)
    is_stationary = (p_value > p_value_threshold) or is_stationary_practical

    return is_stationary, p_value


def _check_drift_practical_significance(
    data: NpOrJaxArray,
    time: NpOrJaxArray,
    slope: float,
    max_relative_slope: float,
) -> bool:
    """Check if linear drift is practically significant.

    Uses relative change for large means, absolute change for near-zero means.

    Args:
        data: Time series data
        time: Time points
        slope: Linear regression slope
        max_relative_slope: Maximum acceptable relative change

    Returns:
        True if drift is small enough (stationary)
    """
    mean = float(np.mean(data))
    time_span = float(time[-1] - time[0])
    total_change = abs(slope * time_span)

    # Use relative change for large means
    if abs(mean) > MEAN_THRESHOLD:
        relative_change = total_change / abs(mean)
        return relative_change < max_relative_slope

    # Use absolute change for near-zero means
    data_scale = float(np.std(data))
    if data_scale > EPSILON:
        return total_change < (ABSOLUTE_DRIFT_FACTOR * data_scale)

    # Data is essentially constant
    return True


def assess_autocorrelation_convergence(
    data: NpOrJaxArray,
    time: NpOrJaxArray,
    min_correlation_times: int = 10,
    exclude_initial_time: float = 200.0,
) -> tuple[bool, float, int]:
    """Check if simulation ran for sufficient autocorrelation times.

    Answers: Do I have enough independent samples?

    Computes the autocorrelation time tau_corr via the 1/e threshold of the
    ACF (Tennekes & Lumley 1972, Ch. 6) and counts how many independent
    samples we have: n_tau = T_total / tau_corr. Following standard practice
    in gyrokinetic convergence studies (Dimits et al. 2000), we require at
    least min_correlation_times indpendent samples for the statistics to be
    trustworthy.

    Args:
        data: Time series data
        time: Time points in a/c_s
        min_correlation_times: Minimum number of autocorrelation times required
        exclude_initial_time: Amount of initial time to exclude in a/c_s (default 200.0)

    Returns:
        Tuple of (is_converged, correlation_time, n_correlation_times)
    """
    # Exclude initial transient
    transient_end = detect_transient_end(
        data, time=time, exclude_initial_time=exclude_initial_time
    )
    data_steady = data[transient_end:]
    time_steady = time[transient_end:]

    if len(data_steady) < MIN_DATA_POINTS:
        return False, 0.0, 0

    correlation_time = autocorrelation_time_1d(data_steady, time_steady)

    if correlation_time <= 0:
        return False, correlation_time, 0

    total_time = float(time_steady[-1] - time_steady[0])
    n_correlation_times = int(total_time / correlation_time)
    is_converged = n_correlation_times >= min_correlation_times

    return is_converged, correlation_time, n_correlation_times


def assess_statistical_stability(
    data: NpOrJaxArray,
    time: NpOrJaxArray,
    max_relative_std: float = 0.20,
    exclude_initial_time: float = 200.0,
) -> tuple[bool, float, float]:
    """Check if the time-averaged mean is well-determined using the Standard Error of
    the Mean (SEM) corrected for temporal autocorrelation.

    Answers: Given how many independent samples, is the mean well determined?

    Computes the effective number of independent samples accounting for
    autocorrelation, then derives the SEM and normalizes by RMS:

        N_eff = T / (2 · τ_corr)
        SEM   = σ / √N_eff
        relative_SEM = SEM / RMS

    This metric decreases as ~1/√T with simulation length, making it a
    proper convergence criterion.

    References:
        Barnes et al. (2010), Phys. Rev. Lett. 106, 175004 — SEM-based
            convergence for gyrokinetic turbulent transport.
        Trenberth (1984), Mon. Weather Rev. 112, 2359-2368 — effective
            sample size N_eff = T/(2τ) for autocorrelated processes.

    Args:
        data: Time series data
        time: Time points in a/c_s
        max_relative_std: Maximum acceptable relative SEM (default: 0.20 = 20%)
        exclude_initial_time: Amount of initial time to exclude in a/c_s (default 200.0)

    Returns:
        Tuple of (is_stable, mean, relative_sem)
        where relative_sem = SEM / RMS (fractional uncertainty in the mean)
    """
    # Exclude initial transient
    transient_end = detect_transient_end(
        data, time=time, exclude_initial_time=exclude_initial_time
    )
    data_steady = data[transient_end:]
    time_steady = time[transient_end:]

    if len(data_steady) < MIN_DATA_POINTS:
        return False, 0.0, float("inf")

    mean = float(np.mean(data_steady))
    std = float(np.std(data_steady))

    # Compute effective number of independent samples via autocorrelation time
    tau_corr = autocorrelation_time_1d(data_steady, time_steady)
    total_time = float(time_steady[-1] - time_steady[0])

    if tau_corr > 0 and np.isfinite(tau_corr) and total_time > 0:
        n_eff = max(1.0, total_time / (2.0 * tau_corr))
    else:
        # Fallback: treat each sample as independent (optimistic)
        n_eff = float(len(data_steady))

    # SEM corrected for autocorrelation
    sem = std / np.sqrt(n_eff)

    # Normalize by RMS (robust for near-zero-mean turbulent fields)
    rms = float(np.sqrt(np.mean(data_steady**2)))

    if rms < EPSILON:
        # Signal is essentially zero everywhere — perfectly determined
        return True, mean, 0.0

    relative_sem = float(sem / rms)

    is_stable = relative_sem < max_relative_std
    return is_stable, mean, relative_sem


# ============================================================================
# Field and Run Assessment
# ============================================================================


def assess_field_convergence(
    data: NpOrJaxArray,
    time: NpOrJaxArray,
    field_name: str,
    min_correlation_times: int = 10,
    max_relative_std: float = 0.20,
    exclude_initial_time: float = 200.0,
    p_value_threshold: float = P_VALUE_THRESHOLD,
) -> FieldConvergenceMetrics | None:
    """Assess convergence of a single field using multiple criteria.

    Args:
        data: Time series data for the field
        time: Time points in a/c_s
        field_name: Name of the field being analyzed
        min_correlation_times: Minimum autocorrelation times required
        max_relative_std: Maximum acceptable relative SEM
        exclude_initial_time: Amount of initial time to exclude in a/c_s (default 200.0)
        p_value_threshold: P-value threshold for stationarity test

    Returns:
        FieldConvergenceMetrics with test results, or None if the field
        cannot be analyzed (time field or insufficient data).
    """
    # Skip time field
    if field_name == "times":
        return None

    # Check if data has enough points
    if len(data) < MIN_DATA_POINTS:
        return None

    # Run all convergence tests
    is_stationary, trend_pvalue = assess_stationarity(
        data,
        time,
        exclude_initial_time=exclude_initial_time,
        p_value_threshold=p_value_threshold,
    )

    (
        has_enough_corr_times,
        correlation_time,
        n_correlation_times,
    ) = assess_autocorrelation_convergence(
        data,
        time,
        min_correlation_times,
        exclude_initial_time=exclude_initial_time,
    )

    is_stable, mean, relative_std = assess_statistical_stability(
        data,
        time,
        max_relative_std,
        exclude_initial_time=exclude_initial_time,
    )

    # Determine overall status based on tests passed
    status = _determine_field_status(is_stationary, has_enough_corr_times, is_stable)

    return FieldConvergenceMetrics(
        field_name=field_name,
        status=status,
        is_stationary=is_stationary,
        trend_pvalue=trend_pvalue,
        has_enough_correlation_times=has_enough_corr_times,
        correlation_time=correlation_time,
        n_correlation_times=n_correlation_times,
        is_statistically_stable=is_stable,
        mean=mean,
        relative_std=relative_std,
    )


def _determine_field_status(
    is_stationary: bool, has_enough_corr_times: bool, is_stable: bool
) -> ConvergenceStatus:
    """Determine field convergence status from test results."""
    passed_tests = sum([is_stationary, has_enough_corr_times, is_stable])

    if passed_tests == 3:
        return ConvergenceStatus.CONVERGED
    elif passed_tests == 0:
        return ConvergenceStatus.NOT_CONVERGED
    else:
        return ConvergenceStatus.UNCERTAIN


def assess_run_convergence(
    gene_data: GeneProcessedData,
    species_indices: list[int] | None = None,
    species_labels: list[str] | None = None,
    min_correlation_times: int = 10,
    max_relative_std: float = 0.20,
    exclude_initial_time: float = 200.0,
    fields: list[str] | None = None,
    p_value_threshold: float = P_VALUE_THRESHOLD,
) -> tuple[ConvergenceStatus, dict[str, SpeciesConvergenceMetrics]]:
    """Assess convergence of a GENE run for specified fields and species.

    Args:
        gene_data: Processed GENE diagnostic data
        species_indices: List of species indices to analyze
        species_labels: Labels for each species (e.g. ["Electrons", "Ions"])
        min_correlation_times: Minimum autocorrelation times required
        max_relative_std: Maximum acceptable relative SEM
        exclude_initial_time: Amount of initial time to exclude in a/c_s (default 200.0)
        fields: List of field names to analyze
        p_value_threshold: P-value threshold for stationarity test

    Returns:
        Tuple of (overall_status, species_metrics) where species_metrics maps
        lowercase species labels to SpeciesConvergenceMetrics.
    """
    n_species = len(gene_data.species_data)

    # Validate and determine species to analyze
    if species_indices is None:
        species_indices = list(range(n_species))

    _validate_species_indices(species_indices, n_species)

    # Default species labels from GeneProcessedData
    if species_labels is None:
        species_labels = [gene_data.species_data[i].name for i in species_indices]
    else:
        _validate_species_labels(species_labels, species_indices)

    # Validate and determine fields to analyze
    if fields is None:
        fields_to_analyze = ANALYZABLE_FIELD_NAMES
    else:
        _validate_field_names(fields)
        fields_to_analyze = fields

    # Assess each species and field
    species_metrics = _assess_all_species_and_fields(
        gene_data,
        species_indices,
        species_labels,
        fields_to_analyze,
        min_correlation_times,
        max_relative_std,
        exclude_initial_time,
        p_value_threshold,
    )

    # Determine overall status
    overall_status = _determine_overall_status(species_metrics)

    return overall_status, species_metrics


def _assess_all_species_and_fields(
    gene_data: GeneProcessedData,
    species_indices: list[int],
    species_labels: list[str],
    fields_to_analyze: list[str],
    min_correlation_times: int,
    max_relative_std: float,
    exclude_initial_time: float,
    p_value_threshold: float,
) -> dict[str, SpeciesConvergenceMetrics]:
    """Assess convergence for all species and fields."""
    species_metrics: dict[str, SpeciesConvergenceMetrics] = {}

    for idx_pos, species_idx in enumerate(species_indices):
        scalar_ts = gene_data.species_data[species_idx].scalar_time_series
        time = np.asarray(scalar_ts.times)
        field_kwargs: dict[str, FieldConvergenceMetrics] = {}

        for field_name in fields_to_analyze:
            field_data = np.asarray(getattr(scalar_ts, field_name))
            field_result = assess_field_convergence(
                field_data,
                time,
                field_name,
                min_correlation_times,
                max_relative_std,
                exclude_initial_time,
                p_value_threshold,
            )

            if field_result is not None:
                field_kwargs[field_name] = field_result

        label = species_labels[idx_pos]
        species_key = label.lower()
        species_metrics[species_key] = SpeciesConvergenceMetrics(
            species_label=label,
            species_index=species_idx,
            **field_kwargs,
        )

    return species_metrics


def _determine_overall_status(
    species_metrics: dict[str, SpeciesConvergenceMetrics],
) -> ConvergenceStatus:
    """Determine overall convergence status from all field statuses."""
    all_statuses: list[ConvergenceStatus] = []

    for species in species_metrics.values():
        for _field_name, metrics in species.iter_fields():
            all_statuses.append(metrics.status)

    if not all_statuses:
        return ConvergenceStatus.NOT_CONVERGED

    converged_count = sum(s == ConvergenceStatus.CONVERGED for s in all_statuses)
    not_converged_count = sum(
        s == ConvergenceStatus.NOT_CONVERGED for s in all_statuses
    )

    if converged_count == len(all_statuses):
        return ConvergenceStatus.CONVERGED
    elif not_converged_count > len(all_statuses) / 2:
        return ConvergenceStatus.NOT_CONVERGED
    else:
        return ConvergenceStatus.UNCERTAIN


# ============================================================================
# Visualization
# ============================================================================


def plot_time_evolution(
    gene_data: GeneProcessedData,
    species_indices: list[int] | None = None,
    species_labels: list[str] | None = None,
    fields: list[str] | None = None,
    save_path: Path | None = None,
    show: bool = True,
    exclude_initial_time: float = 200.0,
) -> None:
    """Plot time evolution of specified fields from a GENE run.

    Args:
        gene_data: Processed GENE diagnostic data
        species_indices: List of species indices to plot
        species_labels: Optional labels for the species
        fields: List of field names to plot
        save_path: Optional path to save the figure
        show: Whether to display the plot
        exclude_initial_time: Amount of initial time to mark as transient in a/c_s (default 200.0)
    """
    n_species = len(gene_data.species_data)

    # Validate and determine species
    if species_indices is None:
        species_indices = list(range(n_species))
    else:
        _validate_species_indices(species_indices, n_species)

    # Validate species labels
    if species_labels is None:
        species_labels = [gene_data.species_data[i].name for i in species_indices]
    else:
        _validate_species_labels(species_labels, species_indices)

    # Validate and determine fields
    if fields is None:
        fields_to_plot = ANALYZABLE_FIELD_NAMES
    else:
        _validate_field_names(fields)
        fields_to_plot = fields

    # Create plot
    _create_time_evolution_plot(
        gene_data,
        species_indices,
        species_labels,
        fields_to_plot,
        save_path,
        show,
        exclude_initial_time,
    )


def _create_time_evolution_plot(
    gene_data: GeneProcessedData,
    species_indices: list[int],
    species_labels: list[str],
    fields_to_plot: list[str],
    save_path: Path | None,
    show: bool,
    exclude_initial_time: float = 200.0,
) -> None:
    """Create and display/save the time evolution plot."""
    n_fields = len(fields_to_plot)
    n_species_plot = len(species_indices)

    if n_fields == 0:
        raise ValueError("No fields to plot")

    # Setup grid
    fig, axes = plt.subplots(
        n_fields, n_species_plot, figsize=(7 * n_species_plot, 3 * n_fields)
    )
    axes = _ensure_2d_axes(axes, n_fields, n_species_plot)

    # Get time array from first species
    first_ts = gene_data.species_data[species_indices[0]].scalar_time_series
    time = np.asarray(first_ts.times)

    # Calculate transient end for visualization
    first_field = ANALYZABLE_FIELD_NAMES[0]
    transient_end_idx = detect_transient_end(
        np.asarray(getattr(first_ts, first_field)),
        time=time,
        exclude_initial_time=exclude_initial_time,
    )
    transient_end_time = time[transient_end_idx] if transient_end_idx > 0 else 0

    # Add title and species headers
    _add_plot_headers(fig, time, species_labels, n_species_plot)

    # Plot data
    species_colors = ["steelblue", "coral", "forestgreen", "purple", "orange"]

    for row_idx, field_name in enumerate(fields_to_plot):
        title = field_name.replace("_", " ").title()

        for col_idx, species_idx in enumerate(species_indices):
            ax = axes[row_idx, col_idx]
            scalar_ts = gene_data.species_data[species_idx].scalar_time_series
            sp_time = np.asarray(scalar_ts.times)
            field_data = np.asarray(getattr(scalar_ts, field_name))
            color = species_colors[col_idx % len(species_colors)]

            # Shade transient region in red
            if transient_end_idx > 0:
                ax.axvspan(
                    time[0],
                    transient_end_time,
                    alpha=0.2,
                    color="red",
                )

            ax.plot(sp_time, field_data, color=color, linewidth=1)
            ax.set_xlabel("Time")
            ax.set_ylabel(title)
            ax.set_title(title, fontsize=10)
            ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()


def _ensure_2d_axes(axes: Any, n_rows: int, n_cols: int) -> Any:
    """Ensure axes is always 2D array."""
    if n_rows == 1 and n_cols == 1:
        return np.array([[axes]])
    elif n_rows == 1:
        return axes.reshape(1, -1)
    elif n_cols == 1:
        return axes.reshape(-1, 1)
    return axes


def _add_plot_headers(
    fig: Any, time: NpOrJaxArray, species_labels: list[str], n_cols: int
) -> None:
    """Add title and species column headers to plot."""
    fig.suptitle(
        f"GENE Time Evolution\n"
        f"Total time: {time[-1] - time[0]:.2f} | Time steps: {len(time)}",
        fontsize=14,
        y=0.995,
    )

    for col_idx, species_label in enumerate(species_labels):
        x_pos = (col_idx + 0.5) / n_cols
        fig.text(
            x_pos,
            0.97,
            species_label,
            ha="center",
            va="top",
            fontsize=13,
            fontweight="bold",
        )


# ============================================================================
# Reporting
# ============================================================================


@contextmanager
def _capture_output():
    """Context manager to capture stdout."""
    old_stdout = sys.stdout
    sys.stdout = StringIO()
    try:
        yield sys.stdout
    finally:
        sys.stdout = old_stdout


def _print_banner() -> None:
    """Print the hyGENE banner with ASCII art."""
    # ruff: noqa: E501
    banner = r"""
╔════════════════════════════════════════════════════════════════════════════════════════════════════════════════════╗
║                                                                                                                    ║
║     ██╗  ██╗██╗   ██╗ ██████╗ ███████╗███╗   ██╗███████╗    ┌─────────────────────────────────┐                    ║
║     ██║  ██║╚██╗ ██╔╝██╔════╝ ██╔════╝████╗  ██║██╔════╝    │ ∼∼∼  get your GENE in order  ∼∼∼│                    ║
║     ███████║ ╚████╔╝ ██║  ███╗█████╗  ██╔██╗ ██║█████╗      │  ∼∼  turbulence convergence  ∼∼ │                    ║
║     ██╔══██║  ╚██╔╝  ██║   ██║██╔══╝  ██║╚██╗██║██╔══╝      │   ∼      analysis tool       ∼  │                    ║
║     ██║  ██║   ██║   ╚██████╔╝███████╗██║ ╚████║███████╗    └─────────────────────────────────┘                    ║
║     ╚═╝  ╚═╝   ╚═╝    ╚═════╝ ╚══════╝╚═╝  ╚═══╝╚══════╝            ∼∼∼∼∼∼∼∼∼∼∼∼∼∼∼∼∼∼∼∼∼                          ║
║                                                                                                                    ║
╚════════════════════════════════════════════════════════════════════════════════════════════════════════════════════╝
"""
    print(banner)


def _generate_report_content(
    overall_status: ConvergenceStatus,
    species_metrics: dict[str, SpeciesConvergenceMetrics],
    settings: ConvergenceSettings | None,
    exclude_initial_time: float | None = None,
) -> None:
    """Generate the actual report content (without banner)."""
    print("=" * 120)
    print("CONVERGENCE REPORT (Detailed Metrics)")
    print("=" * 120)

    _print_convergence_criteria(settings, exclude_initial_time)
    print(f"\nOverall Status: {overall_status.value.upper()}\n")

    # Print table for each species
    for species_key, species in species_metrics.items():
        _print_species_table(species, settings)

    _print_legend(settings)


def _save_report_to_file(content: str, output_dir: Path | None) -> None:
    """Save report content to file.

    Args:
        content: Report content to save
        output_dir: Directory to write the report to
    """
    if output_dir is None:
        return

    report_path = output_dir / "convergence_report.txt"

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(content)

    logger.info("Report saved to: %s", report_path)


def _print_convergence_criteria(
    settings: ConvergenceSettings | None,
    exclude_initial_time: float | None = None,
) -> None:
    """Print convergence criteria section."""
    if settings is None:
        return

    print("\nConvergence Criteria:")
    print(f"  • Minimum correlation times: {settings.min_correlation_times}")
    print(f"  • Maximum relative SEM: {settings.max_relative_std * 100:.1f}%")
    if settings.exclude_initial_time is None:
        onset_str = f"{exclude_initial_time:.1f} a/c_s" if exclude_initial_time else "?"
        print(f"  • Exclude initial time: auto-detect (GMM) → {onset_str}")
    else:
        print(f"  • Exclude initial time: {settings.exclude_initial_time} a/c_s")
    print(
        f"  • Maximum relative drift: {MAX_RELATIVE_DRIFT * 100:.0f}% (for stationarity test)"
    )


def _print_species_table(
    species: SpeciesConvergenceMetrics,
    settings: ConvergenceSettings | None,
) -> None:
    """Print convergence table for one species."""
    print("-" * 120)
    print(f"{species.species_label.upper()}")
    print("-" * 120)

    # Table header
    print(
        f"{'Field':<45} {'Stationary':<15} {'Corr Times':<15} {'Rel. SEM':<15} {'Score':<10}"
    )
    print("-" * 120)

    # Table rows
    min_corr_times = settings.min_correlation_times if settings else 10
    for field_name, metrics in species.iter_fields():
        _print_field_row(field_name, metrics, min_corr_times)


def _print_field_row(
    field_name: str,
    metrics: FieldConvergenceMetrics,
    min_corr_times: int,
) -> None:
    """Print one row of the convergence table."""
    # Format test results
    stationary_str = "✓ Yes" if metrics.is_stationary else "✗ No"

    n_corr_times = metrics.n_correlation_times
    has_enough = metrics.has_enough_correlation_times
    corr_str = f"{'✓' if has_enough else '✗'} {n_corr_times}/{min_corr_times}"

    rel_std_pct = metrics.relative_std * 100
    is_stable = metrics.is_statistically_stable
    stable_str = f"{'✓' if is_stable else '✗'} {rel_std_pct:.1f}%"

    # Compute score
    tests_passed = sum(
        [
            metrics.is_stationary,
            metrics.has_enough_correlation_times,
            metrics.is_statistically_stable,
        ]
    )
    score = tests_passed / 3.0

    print(
        f"{field_name:<45} {stationary_str:<15} {corr_str:<15} {stable_str:<15} {score:.0%} ({tests_passed}/3)"
    )


def _print_legend(settings: ConvergenceSettings | None) -> None:
    """Print legend explaining the table columns."""
    print("=" * 120)
    print("\nLegend:")
    print(
        "  Stationary: Whether time series has no significant trend (after excluding transient)"
    )

    if settings is not None:
        print(
            f"  Corr Times: Number of autocorrelation times (need ≥{settings.min_correlation_times} for good statistics)"
        )
        print(
            f"  Rel. SEM: SEM/RMS — fractional uncertainty in the mean (need <{settings.max_relative_std * 100:.0f}%)"
        )
    else:
        print(
            "  Corr Times: Number of autocorrelation times (need ≥10 for good statistics)"
        )
        print("  Rel. SEM: SEM/RMS — fractional uncertainty in the mean (need <20%)")

    print("=" * 120)


# ============================================================================
# GMM-based saturation onset detection
# ============================================================================

_DEFAULT_FALLBACK_TIME = 200.0  # a/c_s


@dataclass(frozen=True)
class _EddyEnergyResult:
    """Internal container for eddy energy data needed for plotting."""

    eddy_energies: np.ndarray  # shape (n_components, n_frames)
    frame_times: list[float]
    onset_time: float
    component_means: np.ndarray  # time-averaged ky means
    frame_results: list[Any]  # GMM1DFrameResult per frame
    q_ky_all: np.ndarray  # shape (n_frames, n_ky)
    ky: np.ndarray  # ky grid


def _resolve_exclude_initial_time(
    settings: ConvergenceSettings,
    gene_data: GeneProcessedData,
    species_indices: list[int] | None,
) -> float:
    """Resolve exclude_initial_time: auto-detect via GMM or use explicit value.

    When ``settings.exclude_initial_time`` is None, extracts 2D flux spectra,
    fits 1D GMMs across all frames, and detects saturation from per-eddy
    energy stabilization.  Falls back to 200.0 a/c_s on failure.
    """
    if settings.exclude_initial_time is not None:
        return settings.exclude_initial_time

    try:
        onset, _ = _compute_eddy_energy_onset(gene_data, species_indices)
        logger.info("GMM saturation onset detected at %.1f a/c_s", onset)
        return onset

    except Exception:
        return _DEFAULT_FALLBACK_TIME


def _compute_eddy_energy_onset(
    gene_data: GeneProcessedData,
    species_indices: list[int] | None,
    fallback_time: float = _DEFAULT_FALLBACK_TIME,
) -> tuple[float, _EddyEnergyResult | None]:
    """Extract flux spectra, fit GMM, and detect per-eddy energy saturation.

    Returns (onset_time, eddy_result) where eddy_result contains the data needed for
    plotting.  Returns (fallback_time, None) on failure.
    """
    from hygene.gene_types import FluxSpectrumData
    from hygene.gmm_1d_flux_analysis import (
        detect_saturation_from_gmm,
        fit_gmm_1d_all_frames,
        integrate_kx,
    )
    from hygene.resolution_analysis import (
        _extract_2d_flux_data,
        _get_2d_flux_attrs,
    )

    if species_indices is None:
        species_indices = list(range(len(gene_data.species_data)))
    sp_idx = species_indices[0]
    fsts = gene_data.species_data[sp_idx].flux_spectrum_time_series
    if not fsts.flux_spectra:
        return fallback_time, None

    times = np.asarray(fsts.simulation_times)
    all_indices = np.arange(len(times))

    kx = np.asarray(fsts.flux_spectra[0].radial_wave_number_grid, dtype=float)
    ky = np.asarray(fsts.flux_spectra[0].binormal_wave_number_grid, dtype=float)

    # Get the first non-zero 2D flux attribute
    all_2d_attrs = _get_2d_flux_attrs(FluxSpectrumData)
    flux_frames: np.ndarray | None = None
    for _, attr_name in all_2d_attrs:
        flux_frames = _extract_2d_flux_data(fsts, attr_name, all_indices)
        if flux_frames is not None:
            break

    if flux_frames is None:
        return fallback_time, None

    all_data: dict[tuple[int, int], np.ndarray] = {(0, 0): flux_frames}
    gmm_results = fit_gmm_1d_all_frames(all_data, kx, ky)
    first_key = next(iter(gmm_results))
    frame_results = gmm_results[first_key]
    frame_times = [float(times[i]) for i in all_indices]

    # Compute ky-marginal flux per frame
    q_ky_all = np.array([integrate_kx(flux_frames[i]) for i in range(len(flux_frames))])

    onset, eddy_energies = detect_saturation_from_gmm(
        frame_results, frame_times, q_ky_all, fallback_time=fallback_time
    )

    # Time-averaged component means for labeling
    n_comp = frame_results[0].means.shape[0]
    avg_means = np.zeros(n_comp)
    for fr in frame_results:
        avg_means[: fr.means.shape[0]] += fr.means
    avg_means /= len(frame_results)

    return onset, _EddyEnergyResult(
        eddy_energies=eddy_energies,
        frame_times=frame_times,
        onset_time=onset,
        component_means=avg_means,
        frame_results=frame_results,
        q_ky_all=q_ky_all,
        ky=ky,
    )


# ============================================================================
# Main Analysis Function
# ============================================================================


def analyze_gene_convergence(
    gene_output_dir: Path,
    settings: ConvergenceSettings | None = None,
    gene_data: GeneProcessedData | None = None,
) -> RunConvergenceResult:
    """Analyze GENE convergence with a unified interface.

    This is the main entry point for GENE convergence analysis. Reads all required
    data from the GENE output directory via process_raw_gene_outputs and dumps
    results into a ``convergence_diagnostics/`` subfolder.

    Args:
        gene_output_dir: Path to the GENE output directory containing
            parameter files, nrg data, and field/moment data.
        settings: Convergence settings (if None, uses defaults)
        gene_data: Pre-computed GeneProcessedData. If provided, skips reading
            from gene_output_dir. Useful for testing or when the caller has
            already processed the data.

    Returns:
        RunConvergenceResult with overall status, weighted score, and
        per-species/field metrics accessible via attribute access.
    """
    if settings is None:
        settings = ConvergenceSettings()

    # Set up logging to file + console
    output_dir = _determine_output_dir(gene_output_dir, settings)
    from hygene import _logging

    _logging.setup_logging(output_dir)

    # Process raw GENE outputs into structured data (unless pre-computed)
    if gene_data is None:
        gene_data = process_raw_gene_outputs(gene_output_dir, quiet=True)

    # Extract species configuration
    species_indices, species_labels = _extract_species_config(settings)

    # Resolve exclude_initial_time: auto-detect or use explicit value
    exclude_initial_time = _resolve_exclude_initial_time(
        settings, gene_data, species_indices
    )

    # Assess convergence
    base_status, species_metrics = assess_run_convergence(
        gene_data,
        species_indices=species_indices,
        species_labels=species_labels,
        min_correlation_times=settings.min_correlation_times,
        max_relative_std=settings.max_relative_std,
        exclude_initial_time=exclude_initial_time,
        fields=settings.fields,
        p_value_threshold=settings.p_value_threshold,
    )

    # Determine output directory
    output_dir = _determine_output_dir(gene_output_dir, settings)
    plot_path = output_dir / "fields_time_evolution.png"

    # Generate plots if requested
    if settings.save_plot or settings.show_plot or settings.use_visual_verification:
        plot_time_evolution(
            gene_data,
            species_indices=species_indices,
            species_labels=species_labels,
            fields=settings.fields,
            save_path=plot_path
            if (settings.save_plot or settings.use_visual_verification)
            else None,
            show=settings.show_plot,
            exclude_initial_time=exclude_initial_time,
        )
        if settings.save_plot:
            logger.info("Plot saved to: %s", plot_path)

    # Generate and print reports
    if (
        settings.print_report
        or settings.save_results
        or settings.use_visual_verification
    ):
        overall_status, weighted_score = _generate_and_print_reports(
            base_status,
            species_metrics,
            settings,
            plot_path,
            output_dir,
            exclude_initial_time=exclude_initial_time,
        )
    else:
        # Just determine status without printing
        overall_status, weighted_score = _apply_expert_scoring(
            base_status, species_metrics, settings
        )

    # Wavelet spectrograms
    if settings.wavelet is not None:
        _run_wavelet_analysis(gene_data, settings, output_dir)

    # Per-eddy energy evolution plot
    if settings.save_plot and settings.exclude_initial_time is None:
        try:
            from hygene.gmm_1d_flux_analysis import (
                plot_eddy_energy_evolution,
                plot_gmm_fit_verification,
            )

            _, eddy_result = _compute_eddy_energy_onset(gene_data, species_indices)
            if eddy_result is not None:
                eddy_path = output_dir / "eddy_energy_evolution.png"
                plot_eddy_energy_evolution(
                    eddy_result.eddy_energies,
                    eddy_result.frame_times,
                    eddy_result.onset_time,
                    eddy_result.component_means,
                    save_path=eddy_path,
                    show=settings.show_plot,
                )
                logger.info("Eddy energy plot saved to: %s", eddy_path)

                verification_path = output_dir / "gmm_fit_verification.png"
                l2_err = plot_gmm_fit_verification(
                    eddy_result.frame_results,
                    eddy_result.frame_times,
                    eddy_result.q_ky_all,
                    eddy_result.ky,
                    eddy_result.onset_time,
                    save_path=verification_path,
                    show=settings.show_plot,
                )
                logger.info(
                    "GMM fit verification saved to: %s (L2 error: %.1f%%)",
                    verification_path,
                    l2_err * 100,
                )
        except Exception:
            pass  # Non-critical diagnostic

    # Resolution analysis from flux spectra
    if settings.save_plot:
        from hygene import moment_resolution_analysis
        from hygene.resolution_analysis import (
            animate_2d_flux_spectrum,
            plot_flux_spectrum_resolution,
        )

        plot_flux_spectrum_resolution(
            gene_data,
            output_dir=output_dir,
            species_indices=species_indices,
            species_labels=species_labels,
        )
        animate_2d_flux_spectrum(
            gene_data,
            output_dir=output_dir,
            species_indices=species_indices,
            species_labels=species_labels,
            n_gaussians=None,
        )
        moment_resolution_analysis.plot_zonal_flow_kx(
            gene_data,
            output_dir=output_dir,
            species_indices=species_indices,
            species_labels=species_labels,
            transient_time=exclude_initial_time or 200.0,
        )
        moment_resolution_analysis.animate_2d_non_zonal_moments(
            gene_data,
            output_dir=output_dir,
            species_indices=species_indices,
            species_labels=species_labels,
            transient_time=exclude_initial_time or 200.0,
        )

    # Build final result
    result = RunConvergenceResult(
        status=overall_status,
        weighted_score=weighted_score,
        exclude_initial_time=exclude_initial_time,
        species=species_metrics,
    )

    # Save JSON if requested
    if settings.save_results:
        _save_result_json(result, output_dir)

    # TODO(aagrawal): update the GENE run with the convergence results flag
    # TODO(aagrawal): access the convergance of the wavenumber using the moments file as step two.
    return result


def _extract_species_config(
    settings: ConvergenceSettings,
) -> tuple[list[int] | None, list[str] | None]:
    """Extract species indices and labels from settings."""
    if settings.species is None:
        return None, None

    species_indices = list(settings.species.keys())
    species_labels = list(settings.species.values())
    return species_indices, species_labels


def _generate_and_print_reports(
    base_status: ConvergenceStatus,
    species_metrics: dict[str, SpeciesConvergenceMetrics],
    settings: ConvergenceSettings,
    plot_path: Path | None,
    output_dir: Path | None,
    exclude_initial_time: float | None = None,
) -> tuple[ConvergenceStatus, float | None]:
    """Generate and print all reports (banner, expert scoring, detailed report).

    Args:
        base_status: Base convergence status
        species_metrics: Typed metrics for all species and fields
        settings: Convergence settings
        plot_path: Path to the time evolution plot (for visual verification)
        output_dir: Directory for saving report files
        exclude_initial_time: Resolved saturation onset time in a/c_s

    Returns:
        Tuple of (overall_status, weighted_score)
    """
    # Determine if we should save to file
    should_save = settings.save_results

    # Start capturing if saving to file
    if should_save:
        # Capture content for file (always includes detailed report)
        with _capture_output() as file_capture:
            _print_banner()
            print()
            overall_status, weighted_score = _apply_expert_scoring(
                base_status, species_metrics, settings
            )
            _generate_report_content(
                overall_status, species_metrics, settings, exclude_initial_time
            )
            if settings.use_visual_verification:
                _run_visual_verification(
                    plot_path,
                    species_metrics,
                    overall_status,
                    weighted_score,
                    field_importance=settings.field_importance,
                )
            file_content = file_capture.getvalue()

        # Print to console based on print_report setting
        if settings.print_report:
            print(file_content, end="")
        else:
            with _capture_output() as console_capture:
                _print_banner()
                print()
                _apply_expert_scoring(base_status, species_metrics, settings)
                if settings.use_visual_verification:
                    _run_visual_verification(
                        plot_path,
                        species_metrics,
                        overall_status,
                        weighted_score,
                        field_importance=settings.field_importance,
                    )
            print(console_capture.getvalue(), end="")

        # Save to file
        _save_report_to_file(file_content, output_dir)

    else:
        # Just print directly (no file saving)
        _print_banner()
        print()

        # Apply expert scoring and print if requested
        overall_status, weighted_score = _apply_expert_scoring(
            base_status, species_metrics, settings
        )

        # Print detailed report (without banner since already printed)
        if settings.print_report:
            _generate_report_content(
                overall_status, species_metrics, settings, exclude_initial_time
            )

        # Run visual verification if requested
        if settings.use_visual_verification:
            _run_visual_verification(
                plot_path,
                species_metrics,
                overall_status,
                weighted_score,
                field_importance=settings.field_importance,
            )

    return overall_status, weighted_score


def _apply_expert_scoring(
    base_status: ConvergenceStatus,
    species_metrics: dict[str, SpeciesConvergenceMetrics],
    settings: ConvergenceSettings,
) -> tuple[ConvergenceStatus, float | None]:
    """Apply expert scoring system.

    Scoring always runs unless field_importance is an empty dict, which explicitly
    disables it.
    """
    if len(settings.field_importance) == 0:
        return base_status, None

    overall_status, weighted_score, detailed_scores = (
        convergence_scoring.assess_convergence_with_scoring(
            species_metrics,
            field_importance=settings.field_importance,
            weights=settings.field_weights,
            converged_threshold=settings.converged_threshold,
            uncertain_threshold=settings.uncertain_threshold,
        )
    )

    if settings.print_report:
        convergence_scoring.print_scoring_report(
            weighted_score,
            detailed_scores,
            field_importance=settings.field_importance,
            weights=settings.field_weights,
            converged_threshold=settings.converged_threshold,
            uncertain_threshold=settings.uncertain_threshold,
            species_metrics=species_metrics,
            min_correlation_times=settings.min_correlation_times,
        )

    return overall_status, weighted_score


def _determine_output_dir(gene_output_dir: Path, settings: ConvergenceSettings) -> Path:
    """Determine the output directory for convergence diagnostics.

    Creates a ``convergence_diagnostics/`` subfolder inside the GENE output
    directory (or inside settings.output_dir if specified).

    Args:
        gene_output_dir: Path to the GENE output directory
        settings: Convergence settings

    Returns:
        Path to the convergence_diagnostics output directory (created if needed).
    """
    if settings.output_dir is not None:
        base_dir = settings.output_dir
    else:
        base_dir = gene_output_dir

    output_dir = base_dir / "convergence_diagnostics"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _run_visual_verification(
    plot_path: Path | None,
    species_metrics: dict[str, SpeciesConvergenceMetrics],
    overall_status: ConvergenceStatus,
    weighted_score: float | None,
    field_importance: dict[str, FieldImportance] | None = None,
) -> None:
    """Run visual verification using Claude API."""
    from hygene import visual_verification

    if plot_path and plot_path.exists():
        species_labels = [s.species_label for s in species_metrics.values()]

        visual_summary = visual_verification.visual_convergence_check(
            plot_path=plot_path,
            species_metrics=species_metrics,
            species_labels=species_labels,
            statistical_status=overall_status.value.upper(),
            statistical_score=weighted_score if weighted_score is not None else 0.0,
            field_importance=field_importance,
        )
        visual_verification.print_visual_summary(visual_summary)
    else:
        logger.warning("Visual verification skipped: Plot not generated or not found.")


def _save_result_json(result: RunConvergenceResult, output_dir: Path) -> None:
    """Save the structured convergence result to a JSON file.

    Args:
        result: The convergence result to serialize
        output_dir: Directory to write the JSON file to
    """
    json_path = output_dir / "convergence_result.json"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result.model_dump(mode="json"), f, indent=2)

    logger.info("Result JSON saved to: %s", json_path)


def _run_wavelet_analysis(
    gene_data: GeneProcessedData,
    settings: ConvergenceSettings,
    output_dir: Path,
) -> None:
    """Run wavelet spectrogram analysis alongside convergence.

    Propagates shared fields (species, fields, save_plot, output_dir, show_plot) from
    ConvergenceSettings directly to the plot function.
    """
    assert settings.wavelet is not None

    wavelet_settings = WaveletSettings(
        scale_range=settings.wavelet.scale_range,
    )
    plot_combined_spectrogram(
        gene_data,
        settings=wavelet_settings,
        fields=settings.fields,
        species=settings.species,
        save_plot=settings.save_plot,
        output_dir=output_dir,
        show_plot=settings.show_plot,
        field_importance=settings.field_importance,
    )
