"""Spatial resolution convergence analysis for GENE turbulence simulations.

Provides wavenumber-resolved power spectrum analysis from raw field(kx, ky, t) data and
from pre-computed flux spectra in GeneProcessedData. Assesses whether the simulation box
and grid adequately resolve the turbulence in both kx and ky directions.
"""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from hygene.gene_types import (
    FluxSpectrumData,
    FluxSpectrumTimeSeries,
    GeneProcessedData,
)
from hygene.convergence_types import ConvergenceStatus
from hygene.gmm_1d_flux_analysis import (
    GMM1DFrameResult,
    fit_gmm_1d_all_frames,
    integrate_kx,
    plot_gmm_1d_fit,
)
from pydantic import BaseModel, ConfigDict
from matplotlib.axes import Axes
from matplotlib.collections import QuadMesh
from matplotlib.figure import Figure
from matplotlib.widgets import Slider
from plotly.subplots import make_subplots
# starfinder.plotting removed for standalone
from hygene._types import NpOrJaxArray

logger = logging.getLogger(__name__)

_AXIS_INDEX: dict[str, int] = {"kx": 0, "ky": 1}
_AXIS_LABEL: dict[str, str] = {"kx": r"$k_x \rho_s$", "ky": r"$k_y \rho_s$"}
_POWER_LABEL: dict[str, str] = {"kx": r"$P(k_x \rho_s)$", "ky": r"$P(k_y \rho_s)$"}


def _compute_power_from_field(
    field: NpOrJaxArray,
    axis: str,
    time: NpOrJaxArray | None = None,
    time_window: tuple[float, float] | None = None,
) -> NpOrJaxArray:
    """Compute P(k, t) from a raw 3D field array.

    Returns:
        Power array, shape (n_k, n_times).
    """
    field = np.asarray(field)
    average_axis = 1 - _AXIS_INDEX[axis]

    if time_window is not None and time is not None:
        time = np.asarray(time, dtype=float)
        t_start, t_end = time_window
        mask = (time >= t_start) & (time <= t_end)
        field = field[:, :, mask]

    return np.mean(np.abs(field) ** 2, axis=average_axis)


# ============================================================================
# Two plot functions + one entry point
# ============================================================================


def plot_power_evolution(
    power_k_t: NpOrJaxArray,
    time: NpOrJaxArray,
    wavenumber: NpOrJaxArray,
    axis: str = "ky",
    title: str | None = None,
    ax: Axes | None = None,
    *,
    field: NpOrJaxArray | None = None,
) -> Axes:
    """Plot a P(k, t) heatmap.

    Accepts either a pre-computed ``power_k_t`` array or a raw 3D ``field``
    array (shape ``(n_kx, n_ky, n_times)``). When ``field`` is provided,
    P(k, t) is computed as the mean of |field|² over the other spatial axis.

    Args:
        power_k_t: Power array, shape (n_k, n_times). Ignored when *field*
            is given.
        time: Time array in a/c_s, shape (n_times,).
        wavenumber: Wavenumber values, shape (n_k,).
        axis: Label for the wavenumber axis (e.g. "kx" or "ky").
        title: Plot title. If None, auto-generated.
        ax: Matplotlib axes. If None, a new figure is created.
        field: Raw Fourier-space field, shape (n_kx, n_ky, n_times).
            If provided, ``power_k_t`` is computed from it.

    Returns:
        The matplotlib Axes with the heatmap.
    """
    if field is not None:
        power_k_t = _compute_power_from_field(field, axis)

    power_k_t = np.asarray(power_k_t)
    time = np.asarray(time, dtype=float)
    wavenumber = np.asarray(wavenumber, dtype=float)

    if title is None:
        title = f"{axis} Power Evolution"

    if ax is None:
        _, ax = plt.subplots(figsize=(12, 6))

    power_db = 10.0 * np.log10(power_k_t + 1e-20)

    # Percentile-based range, capped at 40 dB dynamic range
    vmin = float(np.percentile(power_db, 2))
    vmax = float(np.percentile(power_db, 98))
    vmin = max(vmin, vmax - 40.0)

    im = ax.pcolormesh(
        time,
        wavenumber,
        power_db,
        shading="gouraud",
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
    )
    ax.set_yscale("log")
    ax.set_xlabel(r"Time [$a/c_s$]")
    ax.set_ylabel(_AXIS_LABEL.get(axis, axis))
    ax.set_title(title)
    plt.colorbar(im, ax=ax, label="Power [dB]")

    return ax


def plot_spectrum(
    p_k: NpOrJaxArray,
    wavenumber: NpOrJaxArray,
    axis: str = "ky",
    p_k_early: NpOrJaxArray | None = None,
    p_k_late: NpOrJaxArray | None = None,
    title: str | None = None,
    ax: Axes | None = None,
    *,
    field: NpOrJaxArray | None = None,
    time: NpOrJaxArray | None = None,
    time_window: tuple[float, float] | None = None,
) -> Axes:
    """Plot a time-averaged wavenumber power spectrum with early/late comparison.

    Accepts either pre-computed spectra (``p_k``, ``p_k_early``, ``p_k_late``)
    or a raw 3D ``field`` array (shape ``(n_kx, n_ky, n_times)``). When
    ``field`` is provided, spectra are computed from it (the positional ``p_k``
    and early/late arguments are ignored).

    If the two halves overlap, the turbulence spectrum is stationary. If power
    does not decay at high wavenumber, the simulation may be under-resolved.

    Args:
        p_k: Time-averaged power spectrum, shape (n_k,). Ignored when *field*
            is given.
        wavenumber: Wavenumber values, shape (n_k,).
        axis: Label for the wavenumber axis.
        p_k_early: Power spectrum from the first half. Ignored when *field*
            is given.
        p_k_late: Power spectrum from the second half. Ignored when *field*
            is given.
        title: Plot title. If None, auto-generated.
        ax: Matplotlib axes. If None, a new figure is created.
        field: Raw Fourier-space field, shape (n_kx, n_ky, n_times).
            If provided, ``p_k`` / early / late are computed from it.
        time: Time array in a/c_s (required when *field* is given).
        time_window: (t_start, t_end) in a/c_s when using *field*.

    Returns:
        The matplotlib Axes with the spectrum plot.
    """
    if field is not None:
        power_k_t = _compute_power_from_field(field, axis, time, time_window)
        n_t = power_k_t.shape[1]
        mid = n_t // 2
        p_k = np.mean(power_k_t, axis=1)
        p_k_early = np.mean(power_k_t[:, :mid], axis=1) if mid > 0 else p_k
        p_k_late = np.mean(power_k_t[:, mid:], axis=1)

    p_k = np.asarray(p_k)
    wavenumber = np.asarray(wavenumber, dtype=float)

    if title is None:
        title = f"Turbulent {axis} Spectrum P({axis})"

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5))

    k_positive = wavenumber > 0
    ax.loglog(wavenumber[k_positive], p_k[k_positive], "k-o", lw=2, label="Full window")

    if p_k_early is not None:
        p_k_early = np.asarray(p_k_early)
        ax.loglog(
            wavenumber[k_positive],
            p_k_early[k_positive],
            "b--",
            alpha=0.6,
            label="Early half",
        )
    if p_k_late is not None:
        p_k_late = np.asarray(p_k_late)
        ax.loglog(
            wavenumber[k_positive],
            p_k_late[k_positive],
            "r--",
            alpha=0.6,
            label="Late half",
        )

    # Warn if power does not decay at high wavenumber
    if len(wavenumber[k_positive]) >= 4:
        tail = p_k[k_positive][-3:]
        if np.all(tail > 0.5 * np.max(p_k[k_positive])):
            ax.text(
                0.05,
                0.95,
                f"Warning: power not decaying at high {axis}\n(may be under-resolved)",
                transform=ax.transAxes,
                fontsize=9,
                verticalalignment="top",
                color="red",
            )

    ax.set_xlabel(_AXIS_LABEL.get(axis, axis))
    ax.set_ylabel(_POWER_LABEL.get(axis, f"P({axis})"))
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3, which="both")

    return ax


# ============================================================================
# Resolution assessment
# ============================================================================


class ResolutionCheck(BaseModel):
    """Result of a single-axis resolution convergence check.

    Attributes:
        axis: Which wavenumber axis was checked ("kx" or "ky").
        status: Overall convergence status for this axis.
        high_k_decay_passed: Whether power decays at the grid cutoff (k_max).
        k_min_below_peak_passed: Whether k_min sits well below the spectral
            peak.
        tail_to_peak_ratio: P(k_max) / P(k_peak). Should be small (< 1%) for
            resolved turbulence.
        peak_to_kmin_ratio: k_peak / k_min. Should be large (> 2) so the peak
            is well inside the box.
        k_peak: Wavenumber at the spectral peak.
        k_min: Smallest positive wavenumber (set by box size).
        k_max: Largest wavenumber (grid cutoff).
    """

    axis: str
    status: ConvergenceStatus
    high_k_decay_passed: bool
    k_min_below_peak_passed: bool
    tail_to_peak_ratio: float
    peak_to_kmin_ratio: float
    k_peak: float
    k_min: float
    k_max: float


def assess_resolution_convergence(
    field: NpOrJaxArray,
    time: NpOrJaxArray,
    kx: NpOrJaxArray,
    ky: NpOrJaxArray,
    time_window: tuple[float, float] | None = None,
    tail_ratio_threshold: float = 0.01,
    peak_to_kmin_threshold: float = 2.0,
) -> dict[str, ResolutionCheck]:
    """Assess spatial resolution convergence from the wavenumber power spectrum.

    Two complementary checks determine whether the simulation box and grid are
    adequate to resolve the turbulence:

    1. High-k decay (upper end of the grid):
       The power spectrum P(k) must fall off before the grid cutoff k_max.
       If power piles up at k_max, the simulation cannot capture the energy
       cascade at small scales — it needs more modes. Quantified as
       P(k_max) / P(k_peak): should be below ``tail_ratio_threshold``
       (default 1%).

    2. k_min below the peak (lower end / box size):
       The minimum wavenumber k_min = 2*pi/L is set by the box size. The peak
       of P(k) — where the dominant transport-carrying modes live — must sit
       well above k_min. If k_min is near or above the peak, the box is too
       small and misses the dominant scales. Quantified as k_peak / k_min:
       should exceed ``peak_to_kmin_threshold`` (default 2).

    Together these ensure the physically important part of the spectrum is
    comfortably inside the resolved wavenumber range on both sides.

    Both checks are performed independently for kx and ky.

    Args:
        field: Field data in Fourier space, shape (n_kx, n_ky, n_times).
        time: Time array in a/c_s, shape (n_times,).
        kx: Array of kx mode values, shape (n_kx,).
        ky: Array of ky mode values, shape (n_ky,).
        time_window: (t_start, t_end) in a/c_s to average over. If None,
            uses the full time range.
        tail_ratio_threshold: Maximum acceptable P(k_max) / P(k_peak) ratio.
            Below this the high-k decay check passes.
        peak_to_kmin_threshold: Minimum acceptable k_peak / k_min ratio.
            Above this the box-size check passes.

    Returns:
        Dict with keys "kx" and "ky", each mapping to a ResolutionCheck.
    """
    field = np.asarray(field)
    time = np.asarray(time, dtype=float)

    # Select time window
    if time_window is not None:
        t_start, t_end = time_window
        mask = (time >= t_start) & (time <= t_end)
        field = field[:, :, mask]

    wavenumbers: dict[str, NpOrJaxArray] = {"kx": kx, "ky": ky}
    results: dict[str, ResolutionCheck] = {}

    for axis_name in ("kx", "ky"):
        k = np.asarray(wavenumbers[axis_name], dtype=float)
        average_axis = 1 - _AXIS_INDEX[axis_name]

        # P(k) = <|field|²> averaged over the other spatial axis and time
        p_k = np.mean(np.abs(field) ** 2, axis=(average_axis, 2))

        # Only consider positive wavenumbers
        k_positive_mask = k > 0
        k_pos = k[k_positive_mask]
        p_k_pos = p_k[k_positive_mask]

        # Find peak
        peak_idx = int(np.argmax(p_k_pos))
        k_peak = float(k_pos[peak_idx])
        p_peak = float(p_k_pos[peak_idx])

        k_min = float(k_pos[0])
        k_max = float(k_pos[-1])

        # Check 1: high-k decay
        # Average power over the last 3 modes (or fewer if grid is small)
        n_tail = min(3, len(p_k_pos))
        p_tail = float(np.mean(p_k_pos[-n_tail:]))
        tail_ratio = p_tail / p_peak if p_peak > 0 else float("inf")
        high_k_passed = tail_ratio < tail_ratio_threshold

        # Check 2: k_min well below peak
        peak_ratio = k_peak / k_min if k_min > 0 else float("inf")
        kmin_passed = peak_ratio > peak_to_kmin_threshold

        # Overall status
        if high_k_passed and kmin_passed:
            status = ConvergenceStatus.CONVERGED
        elif high_k_passed or kmin_passed:
            status = ConvergenceStatus.UNCERTAIN
        else:
            status = ConvergenceStatus.NOT_CONVERGED

        results[axis_name] = ResolutionCheck(
            axis=axis_name,
            status=status,
            high_k_decay_passed=high_k_passed,
            k_min_below_peak_passed=kmin_passed,
            tail_to_peak_ratio=tail_ratio,
            peak_to_kmin_ratio=peak_ratio,
            k_peak=k_peak,
            k_min=k_min,
            k_max=k_max,
        )

    return results


# ============================================================================
# GeneProcessedData flux spectra entry point
# ============================================================================

# Direction → (FluxSpectrumData attribute prefix, wavenumber grid attribute)
_DIRECTION_MAP: dict[str, tuple[str, str]] = {
    "kx": ("radial", "radial_wave_number_grid"),
    "ky": ("binormal", "binormal_wave_number_grid"),
}


def _get_1d_flux_attrs(
    spectrum_class: type,
    include_electromagnetic: bool = False,
) -> list[tuple[str, str, str]]:
    """Discover 1D flux spectrum attributes from the FluxSpectrumData model.

    Returns a list of (display_label, direction, attr_name) tuples by inspecting the
    field names — avoids hardcoding which fluxes exist.
    """
    attrs: list[tuple[str, str, str]] = []
    for name in spectrum_class.model_fields:
        if not include_electromagnetic and "electromagnetic" in name:
            continue
        for direction, (prefix, _) in _DIRECTION_MAP.items():
            if name.startswith(prefix + "_") and name.endswith("_flux"):
                # e.g. "radial_electrostatic_heat_flux" → "Electrostatic Heat Flux"
                label = name.removeprefix(prefix + "_").removesuffix("_flux")
                label = label.replace("_", " ").title()
                attrs.append((label, direction, name))
    return attrs


def _extract_flux_spectrum_arrays(
    fsts: FluxSpectrumTimeSeries,
    attr_name: str,
    k_grid_attr: str,
) -> tuple[NpOrJaxArray, NpOrJaxArray, NpOrJaxArray, NpOrJaxArray, NpOrJaxArray] | None:
    """Stack per-timestep 1D flux spectra into arrays for plotting.

    Only positive wavenumbers are kept (k > 0). Returns None if the flux is
    identically zero (e.g. electromagnetic flux in an electrostatic run).

    Returns:
        (wavenumber, time, power_k_t, p_k_early, p_k_late) or None.
    """
    times = np.asarray(fsts.simulation_times)
    spectra_list = list(fsts.flux_spectra)
    if not spectra_list:
        return None

    k = np.asarray(getattr(spectra_list[0], k_grid_attr), dtype=float)

    # Stack into (n_timesteps, n_k) and take absolute value (fluxes can be negative)
    stacked = np.abs(
        np.array([np.asarray(getattr(s, attr_name)) for s in spectra_list])
    )

    # Skip identically zero fluxes (e.g. EM flux in an ES-only run)
    if np.allclose(stacked, 0.0):
        return None

    # Keep only positive wavenumbers (exclude k=0 mode)
    k_pos = k > 0
    k = k[k_pos]
    stacked = stacked[:, k_pos]

    # P(k, t) has shape (n_k, n_times)
    power_k_t = stacked.T
    mid = len(spectra_list) // 2
    p_k_early = (
        np.mean(power_k_t[:, :mid], axis=1) if mid > 0 else np.mean(power_k_t, axis=1)
    )
    p_k_late = np.mean(power_k_t[:, mid:], axis=1)

    return k, times, power_k_t, p_k_early, p_k_late


def plot_flux_spectrum_resolution(
    gene_data: GeneProcessedData,
    output_dir: Path | None = None,
    species_indices: list[int] | None = None,
    species_labels: list[str] | None = None,
    show: bool = False,
) -> Figure | None:
    """Plot resolution analysis from pre-computed flux spectra in GeneProcessedData.

    For each species and 1D electrostatic flux attribute discovered from
    FluxSpectrumData, plots:
    - Top row: time-averaged P(k) spectrum with early/late comparison
    - Bottom row: P(k, t) heatmap showing spectral evolution over time

    Args:
        gene_data: Processed GENE diagnostic data with flux spectra.
        output_dir: Directory to save the plot. If None, plot is not saved.
        species_indices: Species to include. If None, uses all species.
        species_labels: Labels for species. If None, uses names from data.
        show: Whether to display the plot interactively.

    Returns:
        The matplotlib Figure, or None if no flux spectra are available.
    """
    pass  # matplotlib_template removed for standalone

    n_species = len(gene_data.species_data)
    if species_indices is None:
        species_indices = list(range(n_species))
    if species_labels is None:
        species_labels = [gene_data.species_data[i].name for i in species_indices]

    first_fsts = gene_data.species_data[species_indices[0]].flux_spectrum_time_series
    if not first_fsts.flux_spectra:
        return None

    # Discover which fluxes have non-zero data (using first species as probe)
    all_flux_attrs = _get_1d_flux_attrs(FluxSpectrumData)
    flux_attrs = []
    for flux_label, direction, attr_name in all_flux_attrs:
        _, k_grid_attr = _DIRECTION_MAP[direction]
        if (
            _extract_flux_spectrum_arrays(first_fsts, attr_name, k_grid_attr)
            is not None
        ):
            flux_attrs.append((flux_label, direction, attr_name))

    if not flux_attrs:
        return None

    n_cols = len(flux_attrs)
    n_rows = len(species_indices) * 2  # spectrum + P(k,t) per species

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 3.5 * n_rows))
    axes = np.atleast_2d(axes)

    for sp_pos, sp_idx in enumerate(species_indices):
        label = species_labels[sp_pos]
        fsts = gene_data.species_data[sp_idx].flux_spectrum_time_series
        if not fsts.flux_spectra:
            continue

        spectrum_row = sp_pos * 2
        evolution_row = sp_pos * 2 + 1

        for col, (flux_label, direction, attr_name) in enumerate(flux_attrs):
            _, k_grid_attr = _DIRECTION_MAP[direction]
            extracted = _extract_flux_spectrum_arrays(fsts, attr_name, k_grid_attr)
            if extracted is None:
                continue
            k, time, power_k_t, p_k_early, p_k_late = extracted
            p_k = np.mean(power_k_t, axis=1)

            plot_spectrum(
                p_k,
                k,
                axis=direction,
                p_k_early=p_k_early,
                p_k_late=p_k_late,
                title=f"{label} — {flux_label} ({direction})",
                ax=axes[spectrum_row, col],
            )
            plot_power_evolution(
                power_k_t,
                time,
                k,
                axis=direction,
                title=f"{label} — {flux_label} P({direction}, t)",
                ax=axes[evolution_row, col],
            )

    fig.suptitle("Flux Spectrum Resolution Analysis", fontsize=14, y=1.01)
    plt.tight_layout()

    if output_dir is not None:
        save_path = output_dir / "flux_spectrum_resolution.png"
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Resolution plot saved to: %s", save_path)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig


# ============================================================================
# Animated 2D flux spectrum P(kx, ky, t) GIF
# ============================================================================


def _get_2d_flux_attrs(
    spectrum_class: type,
    include_electromagnetic: bool = False,
) -> list[tuple[str, str]]:
    """Discover 2D flux spectrum attributes from FluxSpectrumData model fields.

    Returns a list of (display_label, attr_name) tuples for attributes whose names
    start with ``two_dim_`` and end with ``_flux``.
    """
    attrs: list[tuple[str, str]] = []
    for name in spectrum_class.model_fields:
        if not name.startswith("two_dim_") or not name.endswith("_flux"):
            continue
        if not include_electromagnetic and "electromagnetic" in name:
            continue
        label = name.removeprefix("two_dim_").removesuffix("_flux")
        label = label.replace("_", " ").title()
        attrs.append((label, name))
    return attrs


def _extract_2d_flux_data(
    fsts: FluxSpectrumTimeSeries,
    attr_name: str,
    frame_indices: np.ndarray,
) -> np.ndarray | None:
    """Stack 2D flux arrays at selected timesteps into (n_frames, n_kx, n_ky).

    Returns None if the flux is identically zero at all selected frames.
    """
    spectra = list(fsts.flux_spectra)
    frames = np.abs(
        np.array([np.asarray(getattr(spectra[i], attr_name)) for i in frame_indices])
    )
    if np.allclose(frames, 0.0):
        return None
    return frames


def _build_frame_indices(
    times: np.ndarray,
    max_frames: int,
    transient_time: float,
) -> np.ndarray:
    """Build frame indices with denser sampling during the transient phase.

    Allocates half of ``max_frames`` to the transient window (t < transient_time) and
    the other half to the saturated phase, so the early dynamics play back more slowly.
    Falls back to uniform sampling when the transient boundary doesn't split the data.
    """
    n_timesteps = len(times)
    n_frames = min(max_frames, n_timesteps)

    transient_mask = times < transient_time
    n_transient = int(transient_mask.sum())

    # Fall back to uniform if the split is degenerate
    if n_transient < 2 or n_transient >= n_timesteps - 1:
        return np.round(np.linspace(0, n_timesteps - 1, n_frames)).astype(int)

    n_early = n_frames // 2
    n_late = n_frames - n_early

    early_idx = np.round(np.linspace(0, n_transient - 1, n_early)).astype(int)
    late_idx = np.round(np.linspace(n_transient, n_timesteps - 1, n_late)).astype(int)
    return np.concatenate([early_idx, late_idx])


def animate_2d_flux_spectrum(
    gene_data: GeneProcessedData,
    output_dir: Path | None = None,
    species_indices: list[int] | None = None,
    species_labels: list[str] | None = None,
    max_frames: int = 80,
    fps: int = 8,
    transient_time: float = 200.0,
    show: bool = False,
    fit_gmm: bool = True,
    n_gaussians: int | None = None,
) -> None:
    """Create an animated GIF of the 2D flux spectrum P(kx, ky) over time.

    Layout: 2 columns (one per flux type, e.g. particle / heat), rows for species.
    Each frame shows one timestep as a pcolormesh on linear kx/ky axes with linear flux
    color scale. The first ``transient_time`` a/c_s receives half of the total frames so
    the early linear-growth phase plays back more slowly.

    When ``fit_gmm`` is True, a GMM is fitted to each frame and the results are used
    to overlay ellipses on snapshots and add weight-evolution panels in HTML.

    Args:
        gene_data: Processed GENE diagnostic data with flux spectra.
        output_dir: Directory to save the GIF. If None, GIF is not saved.
        species_indices: Species to include. If None, uses all species.
        species_labels: Labels for species. If None, uses names from data.
        max_frames: Maximum number of frames for temporal subsampling.
        fps: Frames per second in the output GIF.
        transient_time: Time in a/c_s below which sampling is denser (default 200).
        show: Whether to display the plot interactively with a time slider.
        fit_gmm: Whether to fit a GMM to each frame for convergence tracking.
        n_gaussians: Fixed number of Gaussian components for the GMM fit. If None,
            the number is selected automatically via BIC.
    """
    pass  # matplotlib_template removed for standalone

    n_species = len(gene_data.species_data)
    if species_indices is None:
        species_indices = list(range(n_species))
    if species_labels is None:
        species_labels = [gene_data.species_data[i].name for i in species_indices]

    first_fsts = gene_data.species_data[species_indices[0]].flux_spectrum_time_series
    if not first_fsts.flux_spectra:
        return

    times = np.asarray(first_fsts.simulation_times)
    frame_indices = _build_frame_indices(times, max_frames, transient_time)
    n_frames = len(frame_indices)

    # Discover non-zero 2D flux attributes
    all_2d_attrs = _get_2d_flux_attrs(FluxSpectrumData)
    flux_attrs: list[tuple[str, str]] = []
    for label, attr_name in all_2d_attrs:
        data = _extract_2d_flux_data(first_fsts, attr_name, frame_indices)
        if data is not None:
            flux_attrs.append((label, attr_name))

    if not flux_attrs:
        return

    n_rows = len(species_indices)
    n_cols = len(flux_attrs)

    # Pre-extract all data and compute global color limits per (species, flux)
    kx = np.asarray(first_fsts.flux_spectra[0].radial_wave_number_grid, dtype=float)
    ky = np.asarray(first_fsts.flux_spectra[0].binormal_wave_number_grid, dtype=float)

    all_data: dict[tuple[int, int], np.ndarray] = {}
    vlimits: dict[tuple[int, int], tuple[float, float]] = {}

    for row, sp_idx in enumerate(species_indices):
        fsts = gene_data.species_data[sp_idx].flux_spectrum_time_series
        for col, (_, attr_name) in enumerate(flux_attrs):
            frames = _extract_2d_flux_data(fsts, attr_name, frame_indices)
            if frames is None:
                continue
            all_data[(row, col)] = frames
            vmin = float(np.percentile(frames, 2))
            vmax = float(np.percentile(frames, 98))
            vlimits[(row, col)] = (vmin, vmax)

    if not all_data:
        return

    gmm_results: dict[tuple[int, int], list[GMM1DFrameResult]] | None = None
    if fit_gmm:
        gmm_results = fit_gmm_1d_all_frames(all_data, kx, ky, n_gaussians=n_gaussians)

    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(6 * n_cols, 5 * n_rows), squeeze=False
    )

    # Initial frame setup
    meshes: dict[tuple[int, int], QuadMesh] = {}
    for row in range(n_rows):
        label = species_labels[row]
        for col in range(n_cols):
            ax = axes[row, col]
            flux_label = flux_attrs[col][0]
            key = (row, col)
            if key not in all_data:
                ax.set_visible(False)
                continue
            vmin, vmax = vlimits[key]
            mesh = ax.pcolormesh(
                ky,
                kx,
                all_data[key][0],
                shading="gouraud",
                cmap="viridis",
                vmin=vmin,
                vmax=vmax,
            )
            ax.set_xlabel(r"$k_y \rho_s$")
            ax.set_ylabel(r"$k_x \rho_s$")
            ax.set_title(f"{label} — {flux_label}")
            plt.colorbar(mesh, ax=ax, label="Flux")
            meshes[key] = mesh

    plt.close(fig)

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        save_path = output_dir / "flux_spectrum_2d_animation.html"
        _save_2d_flux_html(
            all_data,
            vlimits,
            kx,
            ky,
            times,
            frame_indices,
            species_labels,
            flux_attrs,
            save_path,
        )
        logger.info("2D flux spectrum animation saved to: %s", save_path)

        snapshot_dir = output_dir / "flux_spectrum_2d_snapshots"
        _save_2d_flux_snapshots(
            all_data,
            vlimits,
            kx,
            ky,
            times,
            frame_indices,
            species_labels,
            flux_attrs,
            snapshot_dir,
        )

        if gmm_results is not None:
            frame_times = [float(times[fi]) for fi in frame_indices]
            _save_1d_gmm_snapshots(
                all_data,
                kx,
                ky,
                times,
                frame_indices,
                gmm_results,
                species_labels,
                flux_attrs,
                output_dir / "gmm_1d_snapshots",
            )
            _save_1d_gmm_html(
                all_data,
                kx,
                ky,
                times,
                frame_indices,
                gmm_results,
                species_labels,
                flux_attrs,
                output_dir / "gmm_1d_fit.html",
            )
            _save_gmm_tracking_png(
                gmm_results,
                frame_times,
                species_labels,
                flux_attrs,
                output_dir / "gmm_parameter_evolution.png",
            )

    if show:
        # Rebuild matplotlib figure with interactive slider for manual time control
        fig2, axes2 = plt.subplots(
            n_rows, n_cols, figsize=(6 * n_cols, 5 * n_rows), squeeze=False
        )
        meshes2: dict[tuple[int, int], QuadMesh] = {}
        for row in range(n_rows):
            label = species_labels[row]
            for col in range(n_cols):
                ax = axes2[row, col]
                flux_label = flux_attrs[col][0]
                key = (row, col)
                if key not in all_data:
                    ax.set_visible(False)
                    continue
                vmin, vmax = vlimits[key]
                mesh = ax.pcolormesh(
                    ky,
                    kx,
                    all_data[key][0],
                    shading="gouraud",
                    cmap="viridis",
                    vmin=vmin,
                    vmax=vmax,
                )
                ax.set_xlabel(_AXIS_LABEL["ky"])
                ax.set_ylabel(_AXIS_LABEL["kx"])
                ax.set_title(f"{label} — {flux_label}")
                plt.colorbar(mesh, ax=ax, label="Flux")
                meshes2[key] = mesh

        fig2.suptitle(f"t = {times[frame_indices[0]]:.1f} a/c_s", fontsize=14)
        slider_ax = fig2.add_axes((0.15, 0.02, 0.7, 0.03))
        slider = Slider(
            slider_ax,
            "Frame",
            0,
            n_frames - 1,
            valinit=0,
            valstep=1,
            valfmt="%d",
        )

        def _on_slider_change(val: float) -> None:
            idx = int(val)
            t_val = times[frame_indices[idx]]
            fig2.suptitle(f"t = {t_val:.1f} a/c_s", fontsize=14)
            for key, mesh in meshes2.items():
                mesh.set_array(all_data[key][idx].ravel())
            fig2.canvas.draw_idle()

        slider.on_changed(_on_slider_change)
        fig2.tight_layout(rect=(0, 0.06, 1, 0.96))
        plt.show()


def _save_2d_flux_snapshots(
    all_data: dict[tuple[int, int], np.ndarray],
    vlimits: dict[tuple[int, int], tuple[float, float]],
    kx: np.ndarray,
    ky: np.ndarray,
    times: np.ndarray,
    frame_indices: np.ndarray,
    species_labels: list[str],
    flux_attrs: list[tuple[str, str]],
    snapshot_dir: Path,
    n_snapshots: int = 10,
) -> None:
    """Save uniformly spaced PNG snapshots of the 2D flux spectrum for publication."""
    n_frames = len(frame_indices)
    n_snapshots = min(n_snapshots, n_frames)
    snap_frame_positions = np.round(np.linspace(0, n_frames - 1, n_snapshots)).astype(
        int
    )

    n_rows = len(species_labels)
    n_cols = len(flux_attrs)

    snapshot_dir.mkdir(parents=True, exist_ok=True)

    for snap_idx, frame_pos in enumerate(snap_frame_positions):
        t_val = float(times[frame_indices[frame_pos]])

        fig, axes = plt.subplots(
            n_rows, n_cols, figsize=(6 * n_cols, 5 * n_rows), squeeze=False
        )
        for row in range(n_rows):
            label = species_labels[row]
            for col in range(n_cols):
                ax = axes[row, col]
                flux_label = flux_attrs[col][0]
                key = (row, col)
                if key not in all_data:
                    ax.set_visible(False)
                    continue
                vmin, vmax = vlimits[key]
                mesh = ax.pcolormesh(
                    ky,
                    kx,
                    all_data[key][frame_pos],
                    shading="gouraud",
                    cmap="viridis",
                    vmin=vmin,
                    vmax=vmax,
                )
                ax.set_xlabel(_AXIS_LABEL["ky"])
                ax.set_ylabel(_AXIS_LABEL["kx"])
                ax.set_title(f"{label} — {flux_label}")
                plt.colorbar(mesh, ax=ax, label="Flux")

        fig.suptitle(f"t = {t_val:.1f} a/c_s", fontsize=14)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fig.savefig(
            snapshot_dir / f"flux_2d_t{snap_idx:02d}_{t_val:.0f}.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)

    logger.info(
        "2D flux spectrum snapshots (%d) saved to: %s", n_snapshots, snapshot_dir
    )


def _save_gmm_tracking_png(
    gmm_results: dict[tuple[int, int], list[GMM1DFrameResult]],
    frame_times: list[float],
    species_labels: list[str],
    flux_attrs: list[tuple[str, str]],
    save_path: Path,
) -> None:
    """Save a static PNG with 1D GMM parameter evolution over time.

    Creates 3 rows (weights, mean ky, sigma) x N columns (one per species/flux
    combination).
    """
    gmm_colors = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00", "#a65628"]
    keys = sorted(gmm_results.keys())
    n_panels = len(keys)
    if n_panels == 0:
        return

    fig, axes = plt.subplots(3, n_panels, figsize=(5 * n_panels, 9), squeeze=False)

    row_labels = ["Weight", r"Mean $k_y \rho_s$", r"$\sigma_{k_y}$"]

    for pi, key in enumerate(keys):
        sp_row, flux_col = key
        frame_results = gmm_results[key]
        n_comp = frame_results[0].weights.shape[0]
        title = f"{species_labels[sp_row]} — {flux_attrs[flux_col][0]}"

        for comp_idx in range(n_comp):
            color = gmm_colors[comp_idx % len(gmm_colors)]
            label = f"Comp {comp_idx}"

            weights = [float(r.weights[comp_idx]) for r in frame_results]
            axes[0, pi].plot(frame_times, weights, color=color, label=label)

            mean_ky = [float(r.means[comp_idx]) for r in frame_results]
            axes[1, pi].plot(frame_times, mean_ky, color=color, label=label)

            sigma = [float(np.sqrt(r.variances[comp_idx])) for r in frame_results]
            axes[2, pi].plot(frame_times, sigma, color=color, label=label)

        axes[0, pi].set_title(title, fontsize=10)
        for row_idx in range(3):
            axes[row_idx, pi].set_xlabel(r"Time [$a/c_s$]")
            axes[row_idx, pi].grid(True, alpha=0.3)
            axes[row_idx, pi].legend(fontsize=8)

    for row_idx in range(3):
        axes[row_idx, 0].set_ylabel(row_labels[row_idx])

    fig.suptitle("GMM Parameter Evolution", fontsize=13, y=1.01)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("GMM tracking plot saved to: %s", save_path)


def _save_2d_flux_html(
    all_data: dict[tuple[int, int], np.ndarray],
    vlimits: dict[tuple[int, int], tuple[float, float]],
    kx: np.ndarray,
    ky: np.ndarray,
    times: np.ndarray,
    frame_indices: np.ndarray,
    species_labels: list[str],
    flux_attrs: list[tuple[str, str]],
    save_path: Path,
) -> None:
    """Save an interactive Plotly HTML file with a time slider."""
    n_rows = len(species_labels)
    n_cols = len(flux_attrs)
    n_frames = len(frame_indices)

    subplot_titles = [
        f"{species_labels[row]} — {flux_attrs[col][0]}"
        for row in range(n_rows)
        for col in range(n_cols)
    ]

    h_spacing = 0.15
    v_spacing = 0.15

    plotly_fig = make_subplots(
        rows=n_rows,
        cols=n_cols,
        subplot_titles=subplot_titles,
        horizontal_spacing=h_spacing,
        vertical_spacing=v_spacing,
    )

    # --- colorbar positions per subplot ---------------------------------------
    col_width = (1.0 - h_spacing * (n_cols - 1)) / n_cols
    row_height = (1.0 - v_spacing * (n_rows - 1)) / n_rows

    # --- add traces -----------------------------------------------------------
    heatmap_trace_idx: dict[tuple[int, int], int] = {}

    for row in range(n_rows):
        for flux_col in range(n_cols):
            key = (row, flux_col)
            pcol = flux_col + 1

            if key not in all_data:
                continue

            # Position colorbar at the right edge of this subplot
            cb_x = (flux_col + 1) * col_width + flux_col * h_spacing + 0.04
            cb_y = 1.0 - (row * (row_height + v_spacing) + row_height / 2)

            vmin, vmax = vlimits[key]
            heatmap_trace_idx[key] = len(plotly_fig.data)  # type: ignore[arg-type]
            plotly_fig.add_trace(
                go.Heatmap(
                    z=all_data[key][0],
                    x=ky,
                    y=kx,
                    zmin=vmin,
                    zmax=vmax,
                    colorscale="Viridis",
                    colorbar=dict(
                        title="Flux",
                        len=row_height * 0.9,
                        x=cb_x,
                        y=cb_y,
                    ),
                ),
                row=row + 1,
                col=pcol,
            )

    # --- slider steps ---------------------------------------------------------
    trace_count = len(plotly_fig.data)  # type: ignore[arg-type]
    steps: list[dict] = []  # type: ignore[type-arg]
    for fi in range(n_frames):
        t_val = float(times[frame_indices[fi]])

        z_arr: list[np.ndarray | None] = [None] * trace_count

        for key, tidx in heatmap_trace_idx.items():
            z_arr[tidx] = all_data[key][fi]

        step = dict(
            method="update",
            args=[
                {"z": z_arr},
                {"title": f"2D Flux Spectrum — t = {t_val:.1f} a/c_s"},
            ],
            label=f"{t_val:.0f}",
        )
        steps.append(step)

    # --- layout ---------------------------------------------------------------
    plotly_fig.update_layout(
        sliders=[
            dict(
                active=0,
                currentvalue=dict(prefix="t = ", suffix=" a/c_s"),
                pad=dict(t=50),
                steps=steps,
            )
        ],
        title=f"2D Flux Spectrum — t = {float(times[frame_indices[0]]):.1f} a/c_s",
        height=500 * n_rows,
        width=450 * n_cols,
    )

    # --- axes labels ----------------------------------------------------------
    for row in range(n_rows):
        for flux_col in range(n_cols):
            plotly_fig.update_xaxes(
                title_text="k<sub>y</sub> ρ<sub>s</sub>",
                row=row + 1,
                col=flux_col + 1,
            )
            plotly_fig.update_yaxes(
                title_text="k<sub>x</sub> ρ<sub>s</sub>",
                row=row + 1,
                col=flux_col + 1,
            )

    plotly_fig.write_html(str(save_path))


def _save_1d_gmm_snapshots(
    all_data: dict[tuple[int, int], np.ndarray],
    kx: np.ndarray,
    ky: np.ndarray,
    times: np.ndarray,
    frame_indices: np.ndarray,
    gmm_results: dict[tuple[int, int], list[GMM1DFrameResult]],
    species_labels: list[str],
    flux_attrs: list[tuple[str, str]],
    snapshot_dir: Path,
    n_snapshots: int = 10,
) -> None:
    """Save PNG snapshots of Q(ky) with overlaid 1D GMM fits."""
    n_frames = len(frame_indices)
    n_snapshots = min(n_snapshots, n_frames)
    snap_positions = np.round(np.linspace(0, n_frames - 1, n_snapshots)).astype(int)

    n_rows = len(species_labels)
    n_cols = len(flux_attrs)

    snapshot_dir.mkdir(parents=True, exist_ok=True)

    for snap_idx, frame_pos in enumerate(snap_positions):
        t_val = float(times[frame_indices[frame_pos]])

        fig, axes = plt.subplots(
            n_rows, n_cols, figsize=(6 * n_cols, 4 * n_rows), squeeze=False
        )
        for row in range(n_rows):
            label = species_labels[row]
            for col in range(n_cols):
                ax = axes[row, col]
                flux_label = flux_attrs[col][0]
                key = (row, col)
                if key not in all_data or key not in gmm_results:
                    ax.set_visible(False)
                    continue
                q_ky = integrate_kx(all_data[key][frame_pos])
                plot_gmm_1d_fit(ax, q_ky, ky, gmm_results[key][frame_pos])
                ax.set_title(f"{label} — {flux_label}")

        fig.suptitle(f"Q(ky) GMM fit — t = {t_val:.1f} a/c_s", fontsize=14)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fig.savefig(
            snapshot_dir / f"gmm_1d_t{snap_idx:02d}_{t_val:.0f}.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)

    logger.info("1D GMM snapshots (%d) saved to: %s", n_snapshots, snapshot_dir)


def _save_1d_gmm_html(
    all_data: dict[tuple[int, int], np.ndarray],
    kx: np.ndarray,
    ky: np.ndarray,
    times: np.ndarray,
    frame_indices: np.ndarray,
    gmm_results: dict[tuple[int, int], list[GMM1DFrameResult]],
    species_labels: list[str],
    flux_attrs: list[tuple[str, str]],
    save_path: Path,
) -> None:
    """Save a Plotly HTML with Q(ky)+GMM overlay (top) and parameter evolution (bottom).

    Top row: Q(ky) + fitted Gaussians, toggled by the time slider.
    Bottom 3 rows: static weight / mean_ky / sigma_ky traces with a vertical time
    marker that moves with the slider.
    """
    from hygene.gmm_1d_flux_analysis import _GMM_COLORS

    keys = sorted(k for k in all_data if k in gmm_results)
    n_panels = len(keys)
    if n_panels == 0:
        return

    n_frames = len(frame_indices)
    frame_times = [float(times[frame_indices[fi]]) for fi in range(n_frames)]
    ky_fine = np.linspace(float(ky.min()), float(ky.max()), 200)

    # Layout: 4 rows x n_panels cols
    # Row 1: Q(ky) + GMM fit (toggled)
    # Rows 2-4: Weight, Mean ky, sigma (static + marker)
    row_titles = ["Weight", "Mean k<sub>y</sub>", "σ<sub>ky</sub>"]
    subplot_titles = [f"{species_labels[r]} — {flux_attrs[c][0]}" for r, c in keys] + [
        "" for _ in range(3 * n_panels)
    ]

    plotly_fig = make_subplots(
        rows=4,
        cols=n_panels,
        subplot_titles=subplot_titles,
        vertical_spacing=0.07,
        horizontal_spacing=0.08,
        row_heights=[0.40, 0.20, 0.20, 0.20],
    )

    # ---- Row 1: Q(ky) + GMM traces (visibility-toggled) ---------------------
    traces_per_frame: list[list[int]] = []

    for fi in range(n_frames):
        frame_trace_indices: list[int] = []
        visible = fi == 0

        for pi, key in enumerate(keys):
            q_ky = integrate_kx(all_data[key][fi])
            gmm_r = gmm_results[key][fi]
            col = pi + 1

            idx = len(plotly_fig.data)  # type: ignore[arg-type]
            frame_trace_indices.append(idx)
            plotly_fig.add_trace(
                go.Scatter(
                    x=ky.tolist(),
                    y=q_ky.tolist(),
                    mode="lines",
                    line=dict(color="black", width=1.5),
                    showlegend=False,
                    visible=visible,
                ),
                row=1,
                col=col,
            )

            dk = float(ky[1] - ky[0]) if len(ky) > 1 else 1.0
            q_total = float(np.sum(q_ky)) * dk

            for ci in range(len(gmm_r.weights)):
                if gmm_r.weights[ci] < 0.05:
                    continue
                mu = gmm_r.means[ci]
                sigma = np.sqrt(gmm_r.variances[ci])
                amp = gmm_r.weights[ci] * q_total / (np.sqrt(2 * np.pi) * sigma)
                gauss = amp * np.exp(-0.5 * (ky_fine - mu) ** 2 / gmm_r.variances[ci])
                color = _GMM_COLORS[ci % len(_GMM_COLORS)]

                idx = len(plotly_fig.data)  # type: ignore[arg-type]
                frame_trace_indices.append(idx)
                plotly_fig.add_trace(
                    go.Scatter(
                        x=ky_fine.tolist(),
                        y=gauss.tolist(),
                        mode="lines",
                        line=dict(color=color, width=1.5),
                        showlegend=False,
                        visible=visible,
                    ),
                    row=1,
                    col=col,
                )

        traces_per_frame.append(frame_trace_indices)

    # ---- Rows 2-4: static parameter evolution --------------------------------
    for pi, key in enumerate(keys):
        frame_results = gmm_results[key]
        n_comp = frame_results[0].weights.shape[0]
        col = pi + 1

        for ci in range(n_comp):
            color = _GMM_COLORS[ci % len(_GMM_COLORS)]

            # Row 2: weights
            w_vals = [float(r.weights[ci]) for r in frame_results]
            plotly_fig.add_trace(
                go.Scatter(
                    x=frame_times,
                    y=w_vals,
                    mode="lines",
                    line=dict(color=color, width=1.5),
                    showlegend=False,
                ),
                row=2,
                col=col,
            )

            # Row 3: mean ky
            m_vals = [float(r.means[ci]) for r in frame_results]
            plotly_fig.add_trace(
                go.Scatter(
                    x=frame_times,
                    y=m_vals,
                    mode="lines",
                    line=dict(color=color, width=1.5),
                    showlegend=False,
                ),
                row=3,
                col=col,
            )

            # Row 4: sigma
            s_vals = [float(np.sqrt(r.variances[ci])) for r in frame_results]
            plotly_fig.add_trace(
                go.Scatter(
                    x=frame_times,
                    y=s_vals,
                    mode="lines",
                    line=dict(color=color, width=1.5),
                    showlegend=False,
                ),
                row=4,
                col=col,
            )

    # ---- Layout shapes for vertical time markers in rows 2-4 ----------------
    # Using layout shapes avoids unreliable per-trace x updates in slider steps.
    marker_shapes: list[dict] = []  # type: ignore[type-arg]
    t0 = frame_times[0]
    for pi in range(n_panels):
        for tracking_row in (2, 3, 4):
            axis_idx = (tracking_row - 1) * n_panels + (pi + 1)
            xref = f"x{axis_idx}" if axis_idx > 1 else "x"
            yref = f"y{axis_idx}" if axis_idx > 1 else "y"
            marker_shapes.append(
                dict(
                    type="line",
                    x0=t0,
                    x1=t0,
                    y0=0,
                    y1=1,
                    xref=xref,
                    yref=f"{yref} domain",
                    line=dict(color="grey", width=1.5, dash="dash"),
                )
            )
    plotly_fig.update_layout(shapes=marker_shapes)

    # ---- Slider steps --------------------------------------------------------
    total_traces = len(plotly_fig.data)  # type: ignore[arg-type]
    steps: list[dict] = []  # type: ignore[type-arg]
    for fi in range(n_frames):
        t_val = frame_times[fi]

        vis = [True] * total_traces
        # Hide all Q(ky) frame traces, then show only current frame
        for fj in range(n_frames):
            for tidx in traces_per_frame[fj]:
                vis[tidx] = fj == fi

        # Update marker positions via shapes
        new_shapes = [dict(s, x0=t_val, x1=t_val) for s in marker_shapes]

        steps.append(
            dict(
                method="update",
                args=[
                    {"visible": vis},
                    {
                        "title": f"Q(ky) GMM fit — t = {t_val:.1f} a/c_s",
                        "shapes": new_shapes,
                    },
                ],
                label=f"{t_val:.0f}",
            )
        )

    t0_val = frame_times[0]
    plotly_fig.update_layout(
        sliders=[
            dict(
                active=0,
                currentvalue=dict(prefix="t = ", suffix=" a/c_s"),
                pad=dict(t=50),
                steps=steps,
            )
        ],
        title=f"Q(ky) GMM fit — t = {t0_val:.1f} a/c_s",
        height=1000,
        width=450 * n_panels,
    )

    # Axis labels and fixed y-ranges for row 1
    for pi in range(n_panels):
        plotly_fig.update_xaxes(
            title_text="k<sub>y</sub> ρ<sub>s</sub>", row=1, col=pi + 1
        )
        plotly_fig.update_yaxes(title_text="Q(k<sub>y</sub>)", row=1, col=pi + 1)
        for tracking_row, label in zip((2, 3, 4), row_titles, strict=True):
            plotly_fig.update_xaxes(
                title_text="Time [a/c<sub>s</sub>]", row=tracking_row, col=pi + 1
            )
            plotly_fig.update_yaxes(title_text=label, row=tracking_row, col=pi + 1)

    plotly_fig.write_html(str(save_path))
    logger.info("1D GMM interactive HTML saved to: %s", save_path)
