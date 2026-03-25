"""Growth rate and saturation detection for GENE turbulence simulations.

Computes the instantaneous growth rate γ(t) = d/dt log(Q_smooth(t)) where
Q_smooth is the Savitzky-Golay smoothed absolute flux. Detects saturation
onset by finding when the rolling mean of |Q(t)| settles (its relative rate
of change drops below a threshold).

The saturation time determines:
1. When to start computing statistics (replaces hardcoded 200 a/c_s)
2. Combined with τ_corr, the minimum simulation time for converged statistics
"""

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from hygene.gene_types import GeneProcessedData
from scipy.signal import savgol_filter
from hygene._types import NpOrJaxArray

# Fields for which growth rate analysis is physically meaningful
GROWTH_RATE_FIELDS = [
    "electrostatic_heat_flux",
    "electrostatic_particle_flux",
]

# Savitzky-Golay defaults: 10% window for smoothing |Q(t)| before log
_DEFAULT_SAVGOL_WINDOW_FRACTION = 0.10
_DEFAULT_SAVGOL_POLYORDER = 3
_MIN_SAVGOL_WINDOW = 11

# Settling detection: the rolling mean of |Q| must change by less than
# this fraction per a/c_s to be considered settled.
_DEFAULT_SETTLING_RATE_THRESHOLD = 0.01

# Small value to avoid log(0)
_EPSILON = 1e-30


def compute_growth_rate(
    data: NpOrJaxArray,
    time: NpOrJaxArray,
    savgol_window_fraction: float = _DEFAULT_SAVGOL_WINDOW_FRACTION,
    savgol_polyorder: int = _DEFAULT_SAVGOL_POLYORDER,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute instantaneous growth rate γ(t) = d/dt log(|Q|_smooth).

    Smooths |Q(t)| with a Savitzky-Golay filter, takes the log, and
    differentiates. The analysis starts from when the signal first exceeds
    1% of its peak to avoid log(0) artifacts from the quiescent phase.

    Args:
        data: Time series flux data Q(t), shape (n_timesteps,)
        time: Time array in a/c_s, shape (n_timesteps,)
        savgol_window_fraction: Savitzky-Golay window as fraction of data length
        savgol_polyorder: Polynomial order for Savitzky-Golay filter

    Returns:
        Tuple of (gamma, gamma_time) where gamma is the smoothed growth rate
        and gamma_time are the corresponding midpoint times.
    """
    data = np.asarray(data, dtype=float)
    time = np.asarray(time, dtype=float)

    # Smooth |Q(t)| to remove turbulent fluctuations before taking log
    abs_data = np.abs(data)
    abs_smooth = _apply_savgol(abs_data, savgol_window_fraction, savgol_polyorder)

    # Start analysis when signal becomes non-negligible (>1% of peak).
    # This avoids log(epsilon) → log(real) spikes from the quiescent phase.
    peak_val = np.max(abs_smooth)
    if peak_val <= 0:
        midpoints = 0.5 * (time[:-1] + time[1:])
        return np.zeros_like(midpoints), midpoints

    signal_floor = 0.01 * peak_val
    above_floor = np.where(abs_smooth > signal_floor)[0]
    if len(above_floor) == 0:
        midpoints = 0.5 * (time[:-1] + time[1:])
        return np.zeros_like(midpoints), midpoints

    start_idx = above_floor[0]
    abs_trimmed = abs_smooth[start_idx:]
    time_trimmed = time[start_idx:]

    if len(abs_trimmed) < 3:
        midpoints = 0.5 * (time[:-1] + time[1:])
        return np.zeros_like(midpoints), midpoints

    # Clamp remaining values to avoid log(0)
    abs_trimmed = np.maximum(abs_trimmed, _EPSILON)

    # γ = d/dt log(|Q|_smooth)
    log_smooth = np.log(abs_trimmed)
    dt = np.diff(time_trimmed)
    gamma_raw = np.diff(log_smooth) / dt
    gamma_time = 0.5 * (time_trimmed[:-1] + time_trimmed[1:])

    # Second pass smoothing on γ itself for clean zero-crossing detection
    gamma_smooth = _apply_savgol(gamma_raw, savgol_window_fraction, savgol_polyorder)

    return gamma_smooth, gamma_time


def detect_saturation_time(
    data: NpOrJaxArray,
    time: NpOrJaxArray,
    settling_rate_threshold: float = _DEFAULT_SETTLING_RATE_THRESHOLD,
    savgol_window_fraction: float = _DEFAULT_SAVGOL_WINDOW_FRACTION,
    savgol_polyorder: int = _DEFAULT_SAVGOL_POLYORDER,
) -> tuple[float, int]:
    """Detect the onset of turbulence saturation from flux time series.

    Computes a rolling mean of |Q(t)| (window = 10% of total time) and
    its relative rate of change. Saturation is when this rate drops below
    settling_rate_threshold, meaning the signal amplitude has stopped
    changing significantly.

    This captures the full nonlinear transition (growth + overshoot +
    relaxation) rather than just the end of exponential growth.

    Args:
        data: Time series flux data Q(t), shape (n_timesteps,)
        time: Time array in a/c_s, shape (n_timesteps,)
        settling_rate_threshold: Maximum |d/dt log(rolling_mean)| for
            the signal to be considered settled, in units of 1/(a/c_s)
        savgol_window_fraction: Savitzky-Golay window as fraction of data
            length, used for smoothing the rate of change
        savgol_polyorder: Polynomial order for Savitzky-Golay filter

    Returns:
        Tuple of (saturation_time, saturation_index) where saturation_time
        is in a/c_s and saturation_index maps back to the original time array.
        Returns (time[-1], len(time)-1) if saturation is not detected.
    """
    data = np.asarray(data, dtype=float)
    time = np.asarray(time, dtype=float)

    # Rolling mean of |Q(t)| — captures the amplitude envelope
    abs_data = np.abs(data)
    window = max(10, len(data) // 10)
    rolling = _running_mean(abs_data, window)

    # Clamp to avoid division by zero
    rolling = np.maximum(rolling, _EPSILON)

    # Relative rate of change: d/dt log(rolling_mean)
    dt = np.diff(time)
    log_rolling = np.log(rolling)
    rate = np.diff(log_rolling) / dt
    rate_time = 0.5 * (time[:-1] + time[1:])

    # Smooth the rate to remove noise
    rate_smooth = _apply_savgol(np.abs(rate), savgol_window_fraction, savgol_polyorder)

    # Find when the signal has started (above 1% of peak rolling mean)
    peak_rolling = np.max(rolling)
    signal_start_indices = np.where(rolling > 0.01 * peak_rolling)[0]
    if len(signal_start_indices) == 0:
        return float(time[-1]), len(time) - 1
    signal_start = signal_start_indices[0]

    # Find first time after signal start where rate drops below threshold
    search_start = max(signal_start, window)  # skip the first window (edge effects)
    if search_start >= len(rate_smooth):
        return float(time[-1]), len(time) - 1

    below = np.where(rate_smooth[search_start:] < settling_rate_threshold)[0]
    if len(below) == 0:
        return float(time[-1]), len(time) - 1

    sat_rate_idx = search_start + below[0]
    saturation_time = float(rate_time[sat_rate_idx])

    # Map back to original time array index
    original_idx = int(np.searchsorted(time, saturation_time))
    original_idx = min(original_idx, len(time) - 1)

    return saturation_time, original_idx


def plot_growth_rate(
    gene_data: GeneProcessedData,
    species_indices: list[int] | None = None,
    species_labels: list[str] | None = None,
    fields: list[str] | None = None,
    save_path: Path | None = None,
    show: bool = True,
    savgol_window_fraction: float = _DEFAULT_SAVGOL_WINDOW_FRACTION,
    settling_rate_threshold: float = _DEFAULT_SETTLING_RATE_THRESHOLD,
) -> None:
    """Plot growth rate γ(t) with saturation onset markers.

    Creates a grid of subplots (fields × species) showing γ(t), the
    zero line, and vertical markers at detected saturation times.

    Args:
        gene_data: Processed GENE diagnostic data
        species_indices: Species indices to plot (None = all)
        species_labels: Labels for each species (None = auto from gene_data)
        fields: Field names to analyze (None = GROWTH_RATE_FIELDS)
        save_path: Path to save the figure
        show: Whether to display the plot interactively
        savgol_window_fraction: Savitzky-Golay window fraction for smoothing
        settling_rate_threshold: Settling rate threshold for saturation detection
    """
    n_species = len(gene_data.species_data)

    if species_indices is None:
        species_indices = list(range(n_species))
    if species_labels is None:
        species_labels = [gene_data.species_data[i].name for i in species_indices]
    if fields is None:
        fields = GROWTH_RATE_FIELDS

    n_fields = len(fields)
    n_sp = len(species_indices)

    fig, axes = plt.subplots(
        n_fields, n_sp, figsize=(7 * n_sp, 3.5 * n_fields), squeeze=False
    )

    species_colors = ["steelblue", "coral", "forestgreen", "purple", "orange"]

    fig.suptitle(
        "Growth Rate Analysis: γ(t) = d/dt log |Q(t)|",
        fontsize=13,
        fontweight="bold",
    )

    # Add species headers
    for col_idx, label in enumerate(species_labels):
        axes[0, col_idx].set_title(
            f"{label}\n{fields[0].replace('_', ' ').title()}", fontsize=10
        )

    for row_idx, field_name in enumerate(fields):
        title = field_name.replace("_", " ").title()

        for col_idx, species_idx in enumerate(species_indices):
            ax = axes[row_idx, col_idx]
            scalar_ts = gene_data.species_data[species_idx].scalar_time_series
            time = np.asarray(scalar_ts.times)
            field_data = np.asarray(getattr(scalar_ts, field_name))
            color = species_colors[col_idx % len(species_colors)]

            gamma, gamma_time = compute_growth_rate(
                field_data, time, savgol_window_fraction
            )
            sat_time, sat_idx = detect_saturation_time(
                field_data,
                time,
                settling_rate_threshold,
                savgol_window_fraction,
            )

            ax.plot(gamma_time, gamma, color=color, linewidth=1.2)
            ax.axhline(y=0, color="gray", linestyle="-", linewidth=0.5)

            # Saturation marker
            is_saturated = sat_time < time[-1] * 0.99
            if is_saturated:
                ax.axvline(
                    x=sat_time,
                    color="red",
                    linestyle="--",
                    linewidth=1.5,
                    label=f"t_sat = {sat_time:.0f} a/c_s",
                )
                ax.legend(fontsize=8, loc="upper right")

            if row_idx > 0 or col_idx > 0:
                ax.set_title(title, fontsize=10)
            ax.set_xlabel("Time [a/c_s]")
            ax.set_ylabel("γ [c_s/R]")
            ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()

    plt.close(fig)


def _running_mean(data: np.ndarray, window: int) -> np.ndarray:
    """Compute running mean with same-length output."""
    kernel = np.ones(window) / window
    return np.convolve(data, kernel, mode="same")


def _apply_savgol(
    data: np.ndarray,
    window_fraction: float,
    polyorder: int,
) -> np.ndarray:
    """Apply Savitzky-Golay filter with automatic window sizing."""
    n = len(data)
    if n < _MIN_SAVGOL_WINDOW:
        return data

    window = max(_MIN_SAVGOL_WINDOW, int(n * window_fraction))
    # Window must be odd
    if window % 2 == 0:
        window += 1
    window = min(window, n if n % 2 == 1 else n - 1)

    if window >= polyorder + 2:
        return savgol_filter(data, window, polyorder)
    return data


def _ensure_2d_axes(axes: Any, n_rows: int, n_cols: int) -> Any:
    """Ensure axes is always 2D array."""
    axes = np.atleast_2d(axes)
    if axes.shape != (n_rows, n_cols):
        axes = axes.reshape(n_rows, n_cols)
    return axes
