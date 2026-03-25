"""Diagnostic plots for convergence monitoring sessions.

Produces a summary plot of the critical fields (derived from field importance mapping)
for electrons and ions, overlaid with saturation onset time, convergence status markers,
and a convergence score evolution panel.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.axes
import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np
from hygene import gene_types
from hygene import convergence_types

FIELD_LABELS: dict[str, str] = {
    "electrostatic_particle_flux": "Electrostatic Particle Flux",
    "electrostatic_heat_flux": "Electrostatic Heat Flux",
}


def _get_critical_fields(
    field_importance: dict[str, convergence_types.FieldImportance] | None = None,
) -> list[str]:
    """Derive critical field names from a field importance mapping.

    Args:
        field_importance: Mapping of field names to importance levels. If None,
            uses defaults from ConvergenceSettings.

    Returns:
        List of field names marked as CRITICAL.
    """
    if field_importance is None:
        from hygene.convergence_settings import ConvergenceSettings

        field_importance = ConvergenceSettings().field_importance
    return [
        name
        for name, imp in field_importance.items()
        if imp == convergence_types.FieldImportance.CRITICAL
    ]


@dataclass
class MonitoringCheckpoint:
    """Record of a single convergence analysis trigger during monitoring.

    Attributes:
        timestep_count: Number of timesteps when analysis was triggered.
        simulation_time: Approximate simulation time at trigger.
        status: Convergence status returned by the analysis.
        weighted_score: Expert-weighted convergence score (0-1), if available.
    """

    timestep_count: int
    simulation_time: float
    status: convergence_types.ConvergenceStatus
    weighted_score: float | None = None


@dataclass
class MonitoringHistory:
    """Full history of a monitoring session, used to produce the summary plot.

    Attributes:
        checkpoints: Ordered list of analysis checkpoints.
        exclude_initial_time: GMM saturation onset time in a/c_s, if detected.
    """

    checkpoints: list[MonitoringCheckpoint] = field(default_factory=list)
    exclude_initial_time: float | None = None


_STATUS_COLORS: dict[convergence_types.ConvergenceStatus, str] = {
    convergence_types.ConvergenceStatus.CONVERGED: "green",
    convergence_types.ConvergenceStatus.UNCERTAIN: "orange",
    convergence_types.ConvergenceStatus.NOT_CONVERGED: "red",
}


def plot_monitoring_summary(
    gene_data: gene_types.GeneProcessedData,
    history: MonitoringHistory,
    species_labels: dict[int, str] | None = None,
    output_dir: Path | None = None,
    show_plot: bool = False,
    field_importance: dict[str, convergence_types.FieldImportance] | None = None,
    converged_threshold: float = 0.60,
    uncertain_threshold: float = 0.40,
) -> matplotlib.figure.Figure:
    """Plot critical field time series with monitoring checkpoint overlays.

    Layout: rows x 2 columns for the critical fields per species, plus a bottom
    row spanning both columns showing convergence score evolution over time.

    Args:
        gene_data: Processed GENE data containing scalar time series per species.
        history: Monitoring session history with checkpoints and onset time.
        species_labels: Mapping of species index to label. Defaults to
            {0: "Electrons", 1: "Ions"} for 2-species runs.
        output_dir: If provided, saves the plot to this directory.
        show_plot: Whether to call plt.show().
        field_importance: Mapping of field names to importance levels. If None,
            uses DEFAULT_FIELD_IMPORTANCE.
        converged_threshold: Score threshold for CONVERGED status.
        uncertain_threshold: Score below this is NOT_CONVERGED.

    Returns:
        The matplotlib Figure object.
    """
    critical_fields = _get_critical_fields(field_importance)

    n_species = min(len(gene_data.species_data), 2)
    if species_labels is None:
        if n_species == 1:
            species_labels = {0: "Ions"}
        else:
            species_labels = {0: "Electrons", 1: "Ions"}

    fig = plt.figure(figsize=(14, 5 * n_species + 3))
    gs = fig.add_gridspec(n_species + 1, 2, height_ratios=[*([1] * n_species), 0.6])

    # Critical field panels (top rows).
    for row in range(n_species):
        species = gene_data.species_data[row]
        label = species_labels.get(row, f"Species {row}")
        scalar_ts = species.scalar_time_series
        times = np.asarray(scalar_ts.times)

        for col, field_name in enumerate(critical_fields):
            ax = fig.add_subplot(gs[row, col])
            values = np.asarray(getattr(scalar_ts, field_name))

            field_label = FIELD_LABELS.get(
                field_name, field_name.replace("_", " ").title()
            )
            ax.plot(times, values, color="black", linewidth=0.5, alpha=0.7)
            ax.set_xlabel("Time [a/c_s]")
            ax.set_ylabel(field_label)
            ax.set_title(f"{label} — {field_label}")

            _overlay_markers(ax, history)

    # Score evolution panel (bottom row, spanning both columns).
    ax_score = fig.add_subplot(gs[n_species, :])
    _plot_score_evolution(ax_score, history, converged_threshold, uncertain_threshold)

    # Single legend from the first gridspec cell.
    first_ax = fig.axes[0]
    handles, labels = first_ax.get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper right", fontsize=8)

    fig.suptitle("Monitoring Summary — Critical Fields", fontsize=14, y=1.01)
    fig.tight_layout()

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        save_path = output_dir / "monitoring_summary.png"
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    if show_plot:
        plt.show()
    else:
        plt.close(fig)

    return fig


def _overlay_markers(
    ax: matplotlib.axes.Axes,
    history: MonitoringHistory,
) -> None:
    """Add onset line and checkpoint markers to an axes."""
    if history.exclude_initial_time is not None:
        ax.axvline(
            history.exclude_initial_time,
            color="blue",
            linewidth=2,
            linestyle="-",
            label=f"Onset t={history.exclude_initial_time:.1f}",
        )

    added_labels: set[str] = set()
    for checkpoint in history.checkpoints:
        status = checkpoint.status
        color = _STATUS_COLORS.get(status, "gray")
        label_text = status.value
        label = label_text if label_text not in added_labels else None
        added_labels.add(label_text)
        ax.axvline(
            checkpoint.simulation_time,
            color=color,
            linewidth=1.5,
            linestyle="--",
            alpha=0.8,
            label=label,
        )


def _plot_score_evolution(
    ax: matplotlib.axes.Axes,
    history: MonitoringHistory,
    converged_threshold: float = 0.60,
    uncertain_threshold: float = 0.40,
) -> None:
    """Plot convergence score as a function of simulation time."""
    checkpoints_with_score = [
        cp for cp in history.checkpoints if cp.weighted_score is not None
    ]
    if not checkpoints_with_score:
        ax.text(
            0.5,
            0.5,
            "No score data available",
            transform=ax.transAxes,
            ha="center",
            va="center",
        )
        ax.set_visible(True)
        return

    sim_times = [cp.simulation_time for cp in checkpoints_with_score]
    scores: list[float] = [
        cp.weighted_score
        for cp in checkpoints_with_score
        if cp.weighted_score is not None
    ]
    colors = [_STATUS_COLORS.get(cp.status, "gray") for cp in checkpoints_with_score]

    ax.plot(sim_times, scores, color="black", linewidth=1.5, marker="o", markersize=4)
    # Color each marker by status.
    for t, s, c in zip(sim_times, scores, colors):
        ax.plot(t, s, marker="o", markersize=6, color=c, zorder=5)

    # Threshold lines.
    ax.axhline(
        converged_threshold,
        color="green",
        linewidth=1,
        linestyle=":",
        alpha=0.5,
        label=f"Converged ({converged_threshold:.0%})",
    )
    ax.axhline(
        uncertain_threshold,
        color="red",
        linewidth=1,
        linestyle=":",
        alpha=0.5,
        label=f"Not converged ({uncertain_threshold:.0%})",
    )

    ax.set_xlabel("Time [a/c_s]")
    ax.set_ylabel("Convergence Score")
    ax.set_title("Convergence Score Evolution")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="lower right", fontsize=8)
