"""Moment amplitude spectrum resolution analysis for GENE turbulence simulations.

Provides 1D (kx, ky) and 2D (kx, ky) visualizations of squared moment amplitudes (|n|²,
|u_∥|², |T_∥|², |T_⊥|²) from MomentSpectrumTimeSeries in GeneProcessedData. Reuses
plotting primitives from resolution_analysis for consistency.
"""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from hygene.gene_types import (
    GeneProcessedData,
    MomentSpectrumData,
    MomentSpectrumTimeSeries,
)
from hygene import resolution_analysis
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure
from plotly.subplots import make_subplots
# starfinder.plotting removed for standalone
from hygene._types import NpOrJaxArray

logger = logging.getLogger(__name__)

_DIRECTION_MAP: dict[str, tuple[str, str]] = {
    "kx": ("radial", "radial_wave_number_grid"),
    "ky": ("binormal", "binormal_wave_number_grid"),
}


# ---------------------------------------------------------------------------
# Attribute discovery
# ---------------------------------------------------------------------------


def _get_1d_moment_attrs() -> list[tuple[str, str, str]]:
    """Discover 1D moment spectrum attributes from MomentSpectrumData.

    Returns:
        List of (display_label, direction, attr_name) tuples.
    """
    attrs: list[tuple[str, str, str]] = []
    for name in MomentSpectrumData.model_fields:
        for direction, (prefix, _) in _DIRECTION_MAP.items():
            if name.startswith(prefix + "_") and "wave_number" not in name:
                label = name.removeprefix(prefix + "_").replace("_", " ").title()
                attrs.append((label, direction, name))
    return attrs


def _get_2d_moment_attrs() -> list[tuple[str, str]]:
    """Discover 2D moment spectrum attributes from MomentSpectrumData.

    Returns:
        List of (display_label, attr_name) tuples for two_dim_* fields.
    """
    attrs: list[tuple[str, str]] = []
    for name in MomentSpectrumData.model_fields:
        if not name.startswith("two_dim_"):
            continue
        label = name.removeprefix("two_dim_").replace("_", " ").title()
        attrs.append((label, name))
    return attrs


# ---------------------------------------------------------------------------
# Data extraction
# ---------------------------------------------------------------------------


def _extract_moment_spectrum_arrays(
    msts: MomentSpectrumTimeSeries,
    attr_name: str,
    k_grid_attr: str,
) -> tuple[NpOrJaxArray, NpOrJaxArray, NpOrJaxArray, NpOrJaxArray, NpOrJaxArray] | None:
    """Stack per-timestep 1D moment spectra into arrays for plotting.

    Returns:
        (wavenumber, time, power_k_t, p_k_early, p_k_late) or None if all zero.
    """
    times = np.asarray(msts.simulation_times)
    spectra_list = list(msts.moment_spectra)
    if not spectra_list:
        return None

    k = np.asarray(getattr(spectra_list[0], k_grid_attr), dtype=float)
    stacked = np.array([np.asarray(getattr(s, attr_name)) for s in spectra_list])

    if np.allclose(stacked, 0.0):
        return None

    k_pos = k > 0
    k = k[k_pos]
    stacked = stacked[:, k_pos]

    power_k_t = stacked.T
    mid = len(spectra_list) // 2
    p_k_early = (
        np.mean(power_k_t[:, :mid], axis=1) if mid > 0 else np.mean(power_k_t, axis=1)
    )
    p_k_late = np.mean(power_k_t[:, mid:], axis=1)

    return k, times, power_k_t, p_k_early, p_k_late


def _extract_2d_moment_data(
    msts: MomentSpectrumTimeSeries,
    attr_name: str,
    frame_indices: np.ndarray,
) -> np.ndarray | None:
    """Stack 2D moment arrays at selected timesteps into (n_frames, n_kx, n_ky).

    Returns None if the data is identically zero at all selected frames.
    """
    spectra = list(msts.moment_spectra)
    frames = np.array(
        [np.asarray(getattr(spectra[i], attr_name)) for i in frame_indices]
    )
    if np.allclose(frames, 0.0):
        return None
    return frames


# ---------------------------------------------------------------------------
# 1D resolution plot (spectrum + heatmap)
# ---------------------------------------------------------------------------


def plot_moment_spectrum_resolution(
    gene_data: GeneProcessedData,
    output_dir: Path | None = None,
    species_indices: list[int] | None = None,
    species_labels: list[str] | None = None,
    show: bool = False,
) -> Figure | None:
    """Plot resolution analysis from pre-computed moment spectra in GeneProcessedData.

    For each species and 1D moment attribute, plots:
    - Top row: time-averaged P(k) spectrum with early/late comparison
    - Bottom row: P(k, t) heatmap showing spectral evolution over time

    Args:
        gene_data: Processed GENE diagnostic data with moment spectra.
        output_dir: Directory to save the plot. If None, plot is not saved.
        species_indices: Species to include. If None, uses all species.
        species_labels: Labels for species. If None, uses names from data.
        show: Whether to display the plot interactively.

    Returns:
        The matplotlib Figure, or None if no moment spectra are available.
    """
    pass  # matplotlib_template removed for standalone

    n_species = len(gene_data.species_data)
    if species_indices is None:
        species_indices = list(range(n_species))
    if species_labels is None:
        species_labels = [gene_data.species_data[i].name for i in species_indices]

    first_msts = gene_data.species_data[species_indices[0]].moment_spectrum_time_series
    if not first_msts.moment_spectra:
        return None

    # Discover which moments have non-zero data
    all_moment_attrs = _get_1d_moment_attrs()
    moment_attrs: list[tuple[str, str, str]] = []
    for label, direction, attr_name in all_moment_attrs:
        _, k_grid_attr = _DIRECTION_MAP[direction]
        if (
            _extract_moment_spectrum_arrays(first_msts, attr_name, k_grid_attr)
            is not None
        ):
            moment_attrs.append((label, direction, attr_name))

    if not moment_attrs:
        return None

    n_cols = len(moment_attrs)
    n_rows = len(species_indices) * 2

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 3.5 * n_rows))
    axes = np.atleast_2d(axes)

    for sp_pos, sp_idx in enumerate(species_indices):
        label = species_labels[sp_pos]
        msts = gene_data.species_data[sp_idx].moment_spectrum_time_series
        if not msts.moment_spectra:
            continue

        spectrum_row = sp_pos * 2
        evolution_row = sp_pos * 2 + 1

        for col, (moment_label, direction, attr_name) in enumerate(moment_attrs):
            _, k_grid_attr = _DIRECTION_MAP[direction]
            extracted = _extract_moment_spectrum_arrays(msts, attr_name, k_grid_attr)
            if extracted is None:
                continue
            k, time, power_k_t, p_k_early, p_k_late = extracted
            p_k = np.mean(power_k_t, axis=1)

            resolution_analysis.plot_spectrum(
                p_k,
                k,
                axis=direction,
                p_k_early=p_k_early,
                p_k_late=p_k_late,
                title=f"{label} — {moment_label} ({direction})",
                ax=axes[spectrum_row, col],
            )
            resolution_analysis.plot_power_evolution(
                power_k_t,
                time,
                k,
                axis=direction,
                title=f"{label} — {moment_label} P({direction}, t)",
                ax=axes[evolution_row, col],
            )

    fig.suptitle("Moment Spectrum Resolution Analysis", fontsize=14, y=1.01)
    plt.tight_layout()

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        save_path = output_dir / "moment_spectrum_resolution.png"
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Moment resolution plot saved to: %s", save_path)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig


# ---------------------------------------------------------------------------
# Frame index construction
# ---------------------------------------------------------------------------


def _build_moment_frame_indices(
    times: np.ndarray,
    max_frames: int,
    transient_time: float,
) -> np.ndarray:
    """Build frame indices with 25/75 split between transient and saturated phases.

    Allocates 25% of frames to t < transient_time (where dynamics change fast) and 75%
    to t >= transient_time (where we want decent time coverage of the saturated state).
    Falls back to uniform sampling when the split is degenerate.
    """
    n_timesteps = len(times)
    n_frames = min(max_frames, n_timesteps)

    transient_mask = times < transient_time
    n_transient = int(transient_mask.sum())

    if n_transient < 2 or n_transient >= n_timesteps - 1:
        return np.round(np.linspace(0, n_timesteps - 1, n_frames)).astype(int)

    n_early = max(n_frames // 4, 1)
    n_late = n_frames - n_early

    early_idx = np.round(np.linspace(0, n_transient - 1, n_early)).astype(int)
    late_idx = np.round(np.linspace(n_transient, n_timesteps - 1, n_late)).astype(int)
    return np.concatenate([early_idx, late_idx])


# ---------------------------------------------------------------------------
# 2D animated moment spectrum P(kx, ky, t)
# ---------------------------------------------------------------------------


def animate_2d_non_zonal_moments(
    gene_data: GeneProcessedData,
    output_dir: Path | None = None,
    species_indices: list[int] | None = None,
    species_labels: list[str] | None = None,
    max_frames: int = 80,
    transient_time: float = 200.0,
    show: bool = False,
) -> None:
    """Create an animated HTML + PNG snapshots of non-zonal 2D moment spectrum over
    time.

    Excludes the ky=0 (zonal) column so that the turbulent modes are not washed out
    by the typically dominant zonal amplitude.

    Layout: columns for each moment quantity, rows for species. Each frame shows one
    timestep as a pcolormesh heatmap on linear kx/ky axes. The transient phase
    (t < transient_time) receives 25% of the frames and the saturated phase 75%.

    Args:
        gene_data: Processed GENE diagnostic data with moment spectra.
        output_dir: Directory to save outputs. If None, outputs are not saved.
        species_indices: Species to include. If None, uses all species.
        species_labels: Labels for species. If None, uses names from data.
        max_frames: Maximum number of frames for temporal subsampling.
        transient_time: Time in a/c_s separating the transient and saturated phases.
        show: Whether to display the plot interactively.
    """
    pass  # matplotlib_template removed for standalone

    n_species = len(gene_data.species_data)
    if species_indices is None:
        species_indices = list(range(n_species))
    if species_labels is None:
        species_labels = [gene_data.species_data[i].name for i in species_indices]

    first_msts = gene_data.species_data[species_indices[0]].moment_spectrum_time_series
    if not first_msts.moment_spectra:
        return

    times = np.asarray(first_msts.simulation_times)
    frame_indices = _build_moment_frame_indices(times, max_frames, transient_time)

    # Build ky mask excluding ky=0
    ky_full = np.asarray(
        first_msts.moment_spectra[0].binormal_wave_number_grid, dtype=float
    )
    non_zonal_mask = np.abs(ky_full) > 1e-10
    ky = ky_full[non_zonal_mask]

    # Discover non-zero 2D moment attributes (after excluding zonal column)
    all_2d_attrs = _get_2d_moment_attrs()
    moment_attrs: list[tuple[str, str]] = []
    for label, attr_name in all_2d_attrs:
        data = _extract_2d_moment_data(first_msts, attr_name, frame_indices)
        if data is not None:
            masked = data[:, :, non_zonal_mask]
            if not np.allclose(masked, 0.0):
                moment_attrs.append((label, attr_name))

    if not moment_attrs:
        return

    kx = np.asarray(first_msts.moment_spectra[0].radial_wave_number_grid, dtype=float)

    all_data: dict[tuple[int, int], np.ndarray] = {}
    vlimits: dict[tuple[int, int], tuple[float, float]] = {}

    for row, sp_idx in enumerate(species_indices):
        msts = gene_data.species_data[sp_idx].moment_spectrum_time_series
        for col, (_, attr_name) in enumerate(moment_attrs):
            frames = _extract_2d_moment_data(msts, attr_name, frame_indices)
            if frames is None:
                continue
            frames = frames[:, :, non_zonal_mask]
            all_data[(row, col)] = frames
            positive = frames[frames > 0]
            if len(positive) == 0:
                vlimits[(row, col)] = (1e-20, 1e-20)
            else:
                vmin = float(np.percentile(positive, 2))
                vmax = float(np.percentile(positive, 98))
                vlimits[(row, col)] = (vmin, vmax)

    if not all_data:
        return

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)

        html_path = output_dir / "non_zonal_moment_spectrum_2d_animation.html"
        _save_2d_moment_html(
            all_data,
            vlimits,
            kx,
            ky,
            times,
            frame_indices,
            species_labels,
            moment_attrs,
            html_path,
        )
        logger.info("Non-zonal 2D moment spectrum animation saved to: %s", html_path)

        snapshot_dir = output_dir / "non_zonal_moment_spectrum_2d_snapshots"
        _save_2d_moment_snapshots(
            all_data,
            vlimits,
            kx,
            ky,
            times,
            frame_indices,
            species_labels,
            moment_attrs,
            snapshot_dir,
        )

    if show:
        _show_interactive_slider(
            all_data,
            vlimits,
            kx,
            ky,
            times,
            frame_indices,
            species_labels,
            moment_attrs,
        )


# ---------------------------------------------------------------------------
# HTML animation (Plotly)
# ---------------------------------------------------------------------------


def _save_2d_moment_html(
    all_data: dict[tuple[int, int], np.ndarray],
    vlimits: dict[tuple[int, int], tuple[float, float]],
    kx: np.ndarray,
    ky: np.ndarray,
    times: np.ndarray,
    frame_indices: np.ndarray,
    species_labels: list[str],
    moment_attrs: list[tuple[str, str]],
    save_path: Path,
) -> None:
    """Save an interactive Plotly HTML file with a time slider for moment spectra."""
    n_rows = len(species_labels)
    n_cols = len(moment_attrs)
    n_frames = len(frame_indices)

    subplot_titles = [
        f"{species_labels[row]} — {moment_attrs[col][0]}"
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

    col_width = (1.0 - h_spacing * (n_cols - 1)) / n_cols
    row_height = (1.0 - v_spacing * (n_rows - 1)) / n_rows

    heatmap_trace_idx: dict[tuple[int, int], int] = {}

    for row in range(n_rows):
        for flux_col in range(n_cols):
            key = (row, flux_col)
            if key not in all_data:
                continue

            cb_x = (flux_col + 1) * col_width + flux_col * h_spacing + 0.04
            cb_y = 1.0 - (row * (row_height + v_spacing) + row_height / 2)

            vmin, vmax = vlimits[key]
            log_vmin = float(np.log10(max(vmin, 1e-20)))
            log_vmax = float(np.log10(max(vmax, 1e-20)))
            heatmap_trace_idx[key] = len(plotly_fig.data)  # type: ignore[arg-type]
            plotly_fig.add_trace(
                go.Heatmap(
                    z=np.log10(np.maximum(all_data[key][0], 1e-20)),
                    x=ky,
                    y=kx,
                    zmin=log_vmin,
                    zmax=log_vmax,
                    colorscale="Viridis",
                    colorbar=dict(
                        title="log₁₀(Amplitude)",
                        len=row_height * 0.9,
                        x=cb_x,
                        y=cb_y,
                    ),
                ),
                row=row + 1,
                col=flux_col + 1,
            )

    trace_count = len(plotly_fig.data)  # type: ignore[arg-type]
    steps: list[dict] = []  # type: ignore[type-arg]
    for fi in range(n_frames):
        t_val = float(times[frame_indices[fi]])
        z_arr: list[np.ndarray | None] = [None] * trace_count
        for key, tidx in heatmap_trace_idx.items():
            z_arr[tidx] = np.log10(np.maximum(all_data[key][fi], 1e-20))
        step = dict(
            method="update",
            args=[
                {"z": z_arr},
                {"title": f"2D Moment Spectrum — t = {t_val:.1f} a/c_s"},
            ],
            label=f"{t_val:.0f}",
        )
        steps.append(step)

    plotly_fig.update_layout(
        sliders=[
            dict(
                active=0,
                currentvalue=dict(prefix="t = ", suffix=" a/c_s"),
                pad=dict(t=50),
                steps=steps,
            )
        ],
        title=f"2D Moment Spectrum — t = {float(times[frame_indices[0]]):.1f} a/c_s",
        height=500 * n_rows,
        width=450 * n_cols,
    )

    for row in range(n_rows):
        for col in range(n_cols):
            plotly_fig.update_xaxes(
                title_text="k<sub>y</sub> ρ<sub>s</sub>",
                row=row + 1,
                col=col + 1,
            )
            plotly_fig.update_yaxes(
                title_text="k<sub>x</sub> ρ<sub>s</sub>",
                row=row + 1,
                col=col + 1,
            )

    plotly_fig.write_html(str(save_path))


# ---------------------------------------------------------------------------
# PNG snapshots
# ---------------------------------------------------------------------------

_AXIS_LABEL: dict[str, str] = {"kx": r"$k_x \rho_s$", "ky": r"$k_y \rho_s$"}


def _save_2d_moment_snapshots(
    all_data: dict[tuple[int, int], np.ndarray],
    vlimits: dict[tuple[int, int], tuple[float, float]],
    kx: np.ndarray,
    ky: np.ndarray,
    times: np.ndarray,
    frame_indices: np.ndarray,
    species_labels: list[str],
    moment_attrs: list[tuple[str, str]],
    snapshot_dir: Path,
    n_snapshots: int = 10,
) -> None:
    """Save uniformly spaced PNG snapshots of the 2D moment spectrum."""
    n_frames = len(frame_indices)
    n_snapshots = min(n_snapshots, n_frames)
    snap_frame_positions = np.round(np.linspace(0, n_frames - 1, n_snapshots)).astype(
        int
    )

    n_rows = len(species_labels)
    n_cols = len(moment_attrs)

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
                moment_label = moment_attrs[col][0]
                key = (row, col)
                if key not in all_data:
                    ax.set_visible(False)
                    continue
                vmin, vmax = vlimits[key]
                norm = LogNorm(vmin=max(vmin, 1e-20), vmax=vmax)
                mesh = ax.pcolormesh(
                    ky,
                    kx,
                    np.maximum(all_data[key][frame_pos], 1e-20),
                    shading="gouraud",
                    cmap="viridis",
                    norm=norm,
                )
                ax.set_xlabel(_AXIS_LABEL["ky"])
                ax.set_ylabel(_AXIS_LABEL["kx"])
                ax.set_title(f"{label} — {moment_label}")
                plt.colorbar(mesh, ax=ax, label="Amplitude")

        fig.suptitle(f"t = {t_val:.1f} a/c_s", fontsize=14)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fig.savefig(
            snapshot_dir / f"moment_2d_t{snap_idx:02d}_{t_val:.0f}.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)

    logger.info(
        "2D moment spectrum snapshots (%d) saved to: %s", n_snapshots, snapshot_dir
    )


# ---------------------------------------------------------------------------
# Interactive matplotlib slider (for show=True)
# ---------------------------------------------------------------------------


def _show_interactive_slider(
    all_data: dict[tuple[int, int], np.ndarray],
    vlimits: dict[tuple[int, int], tuple[float, float]],
    kx: np.ndarray,
    ky: np.ndarray,
    times: np.ndarray,
    frame_indices: np.ndarray,
    species_labels: list[str],
    moment_attrs: list[tuple[str, str]],
) -> None:
    """Show an interactive matplotlib figure with a time slider."""
    from matplotlib.collections import QuadMesh
    from matplotlib.widgets import Slider

    n_rows = len(species_labels)
    n_cols = len(moment_attrs)
    n_frames = len(frame_indices)

    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(6 * n_cols, 5 * n_rows), squeeze=False
    )
    meshes: dict[tuple[int, int], QuadMesh] = {}
    for row in range(n_rows):
        label = species_labels[row]
        for col in range(n_cols):
            ax = axes[row, col]
            moment_label = moment_attrs[col][0]
            key = (row, col)
            if key not in all_data:
                ax.set_visible(False)
                continue
            vmin, vmax = vlimits[key]
            norm = LogNorm(vmin=max(vmin, 1e-20), vmax=vmax)
            mesh = ax.pcolormesh(
                ky,
                kx,
                np.maximum(all_data[key][0], 1e-20),
                shading="gouraud",
                cmap="viridis",
                norm=norm,
            )
            ax.set_xlabel(_AXIS_LABEL["ky"])
            ax.set_ylabel(_AXIS_LABEL["kx"])
            ax.set_title(f"{label} — {moment_label}")
            plt.colorbar(mesh, ax=ax, label="Amplitude")
            meshes[key] = mesh

    fig.suptitle(f"t = {times[frame_indices[0]]:.1f} a/c_s", fontsize=14)
    slider_ax = fig.add_axes((0.15, 0.02, 0.7, 0.03))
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
        fig.suptitle(f"t = {t_val:.1f} a/c_s", fontsize=14)
        for key, mesh in meshes.items():
            mesh.set_array(all_data[key][idx].ravel())
        fig.canvas.draw_idle()

    slider.on_changed(_on_slider_change)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    plt.show()


# ---------------------------------------------------------------------------
# Zonal flow Q(kx, t) analysis  (ky = 0 slice)
# ---------------------------------------------------------------------------


def _get_2d_moment_zonal_attrs() -> list[tuple[str, str]]:
    """Discover 2D moment spectrum attributes for zonal flow analysis.

    Returns:
        List of (display_label, attr_name) tuples for two_dim_* fields in
        MomentSpectrumData.
    """
    attrs: list[tuple[str, str]] = []
    for name in MomentSpectrumData.model_fields:
        if not name.startswith("two_dim_"):
            continue
        label = name.removeprefix("two_dim_").replace("_", " ").title()
        attrs.append((label, name))
    return attrs


def _extract_zonal_flow_kx(
    msts: MomentSpectrumTimeSeries,
    attr_name: str,
    frame_indices: np.ndarray,
) -> np.ndarray | None:
    """Extract ky=0 slice from 2D moment spectrum at selected frames.

    Returns:
        Array of shape (n_frames, n_kx) with |moment|²(kx) at ky=0, or None if
        all zero or ky=0 not in the grid.
    """
    spectra = list(msts.moment_spectra)
    ky = np.asarray(spectra[0].binormal_wave_number_grid, dtype=float)

    ky0_idx = int(np.argmin(np.abs(ky)))
    if np.abs(ky[ky0_idx]) > 1e-10:
        return None

    frames = np.array(
        [np.asarray(getattr(spectra[i], attr_name))[:, ky0_idx] for i in frame_indices]
    )
    if np.allclose(frames, 0.0):
        return None
    return frames


def plot_zonal_flow_kx(
    gene_data: GeneProcessedData,
    output_dir: Path | None = None,
    species_indices: list[int] | None = None,
    species_labels: list[str] | None = None,
    max_frames: int = 80,
    transient_time: float = 200.0,
) -> None:
    """Create an interactive HTML showing zonal flow |moment|²(kx) at ky=0 over time.

    Extracts the ky=0 slice from 2D moment spectra (|n|², |u∥|², |T∥|², |T⊥|²)
    to track zonal flow structure. The HTML contains:
    - Row 1: |moment|²(kx) line plot at the current time frame (toggled by slider)
    - Row 2: |moment|²(kx, t) heatmap showing zonal flow spectral evolution
    - Row 3: Total zonal power sum_kx |moment|²(kx, t) over time

    Args:
        gene_data: Processed GENE diagnostic data with moment spectra.
        output_dir: Directory to save the HTML. If None, output is not saved.
        species_indices: Species to include. If None, uses all species.
        species_labels: Labels for species. If None, uses names from data.
        max_frames: Maximum number of frames for temporal subsampling.
        transient_time: Time in a/c_s separating transient and saturated phases.
    """
    n_species = len(gene_data.species_data)
    if species_indices is None:
        species_indices = list(range(n_species))
    if species_labels is None:
        species_labels = [gene_data.species_data[i].name for i in species_indices]

    first_msts = gene_data.species_data[species_indices[0]].moment_spectrum_time_series
    if not first_msts.moment_spectra:
        return

    times = np.asarray(first_msts.simulation_times)
    frame_indices = _build_moment_frame_indices(times, max_frames, transient_time)

    # Discover non-zero 2D moment attributes at ky=0
    all_moment_attrs = _get_2d_moment_zonal_attrs()
    moment_attrs: list[tuple[str, str]] = []
    for label, attr_name in all_moment_attrs:
        data = _extract_zonal_flow_kx(first_msts, attr_name, frame_indices)
        if data is not None:
            moment_attrs.append((label, attr_name))

    if not moment_attrs:
        return

    kx = np.asarray(first_msts.moment_spectra[0].radial_wave_number_grid, dtype=float)

    # Collect zonal flow data per (species, moment)
    all_zonal: dict[tuple[int, int], np.ndarray] = {}
    for row, sp_idx in enumerate(species_indices):
        msts = gene_data.species_data[sp_idx].moment_spectrum_time_series
        for col, (_, attr_name) in enumerate(moment_attrs):
            zf = _extract_zonal_flow_kx(msts, attr_name, frame_indices)
            if zf is not None:
                all_zonal[(row, col)] = zf

    if not all_zonal:
        return

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        html_path = output_dir / "zonal_flow_kx.html"
        _save_zonal_flow_html(
            all_zonal,
            kx,
            times,
            frame_indices,
            species_labels,
            moment_attrs,
            html_path,
        )
        logger.info("Zonal flow Q(kx) HTML saved to: %s", html_path)


def _save_zonal_flow_html(
    all_zonal: dict[tuple[int, int], np.ndarray],
    kx: np.ndarray,
    times: np.ndarray,
    frame_indices: np.ndarray,
    species_labels: list[str],
    moment_attrs: list[tuple[str, str]],
    save_path: Path,
) -> None:
    """Save interactive Plotly HTML with zonal flow |moment|²(kx) sweep over time.

    Layout is species (rows) x moments (columns):
    - Odd rows: |moment|²(kx) line plot at ky=0 (visibility-toggled per frame).
    - Even rows: Total zonal power sum_kx |moment|²(kx, t) over time (static,
      with vertical time marker).
    """
    n_species = len(species_labels)
    n_cols = len(moment_attrs)
    if n_cols == 0:
        return

    n_frames = len(frame_indices)
    frame_times = [float(times[frame_indices[fi]]) for fi in range(n_frames)]

    n_rows = 2 * n_species
    subplot_titles: list[str] = []
    for sp in range(n_species):
        for col in range(n_cols):
            subplot_titles.append(f"{species_labels[sp]} — {moment_attrs[col][0]}")
        subplot_titles.extend([""] * n_cols)

    row_heights = [0.6, 0.4] * n_species

    plotly_fig = make_subplots(
        rows=n_rows,
        cols=n_cols,
        subplot_titles=subplot_titles,
        vertical_spacing=0.08,
        horizontal_spacing=0.08,
        row_heights=row_heights,
    )

    # ---- Odd rows: Q(kx) line traces (visibility-toggled per frame) ----------
    traces_per_frame: list[list[int]] = []

    for fi in range(n_frames):
        frame_trace_indices: list[int] = []
        visible = fi == 0

        for sp in range(n_species):
            plot_row = sp * 2 + 1
            for col_idx in range(n_cols):
                key = (sp, col_idx)
                if key not in all_zonal:
                    continue
                q_kx = all_zonal[key][fi]
                idx = len(plotly_fig.data)  # type: ignore[arg-type]
                frame_trace_indices.append(idx)
                plotly_fig.add_trace(
                    go.Scatter(
                        x=kx.tolist(),
                        y=q_kx.tolist(),
                        mode="lines",
                        line=dict(color="black", width=1.5),
                        showlegend=False,
                        visible=visible,
                    ),
                    row=plot_row,
                    col=col_idx + 1,
                )

        traces_per_frame.append(frame_trace_indices)

    # ---- Even rows: Q_total(t) line (static, with vertical time marker) ------
    for sp in range(n_species):
        plot_row = sp * 2 + 2
        for col_idx in range(n_cols):
            key = (sp, col_idx)
            if key not in all_zonal:
                continue
            q_total = np.sum(all_zonal[key], axis=1)
            plotly_fig.add_trace(
                go.Scatter(
                    x=frame_times,
                    y=q_total.tolist(),
                    mode="lines",
                    line=dict(color="#377eb8", width=1.5),
                    showlegend=False,
                ),
                row=plot_row,
                col=col_idx + 1,
            )

    # ---- Vertical time markers on Q_total rows ------------------------------
    marker_shapes: list[dict] = []  # type: ignore[type-arg]
    t0 = frame_times[0]
    for sp in range(n_species):
        plot_row = sp * 2 + 2
        for col_idx in range(n_cols):
            key = (sp, col_idx)
            if key not in all_zonal:
                continue
            axis_idx = (plot_row - 1) * n_cols + (col_idx + 1)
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
        for fj in range(n_frames):
            for tidx in traces_per_frame[fj]:
                vis[tidx] = fj == fi

        new_shapes = [dict(s, x0=t_val, x1=t_val) for s in marker_shapes]

        steps.append(
            dict(
                method="update",
                args=[
                    {"visible": vis},
                    {
                        "title": (
                            f"Zonal Flow Q(k<sub>x</sub>) — t = {t_val:.1f} a/c_s"
                        ),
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
        title=f"Zonal Flow Q(k<sub>x</sub>) — t = {t0_val:.1f} a/c_s",
        height=450 * n_species,
        width=450 * n_cols,
    )

    # Axis labels
    for sp in range(n_species):
        spectrum_row = sp * 2 + 1
        total_row = sp * 2 + 2
        for col_idx in range(n_cols):
            plotly_fig.update_xaxes(
                title_text="k<sub>x</sub> ρ<sub>s</sub>",
                row=spectrum_row,
                col=col_idx + 1,
            )
            plotly_fig.update_yaxes(
                title_text="Q(k<sub>x</sub>)",
                row=spectrum_row,
                col=col_idx + 1,
            )
            plotly_fig.update_xaxes(
                title_text="Time [a/c<sub>s</sub>]",
                row=total_row,
                col=col_idx + 1,
            )
            plotly_fig.update_yaxes(
                title_text="Q<sub>total</sub>(t)",
                row=total_row,
                col=col_idx + 1,
            )

    plotly_fig.write_html(str(save_path))
