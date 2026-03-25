"""Real-time convergence monitoring for running GENE simulations.

Polls the nrg file in a GENE output directory, detects when enough timesteps have
accumulated, and triggers convergence analysis at regular intervals. Designed for live
(still-running) GENE simulations. For finished runs, use ``analyze_gene_convergence``
directly.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

from hygene import gene_processing
from hygene import convergence_analysis, monitor_diagnostics
from hygene.convergence_settings import ConvergenceSettings
from hygene.convergence_types import ConvergenceStatus, RunConvergenceResult

logger = logging.getLogger(__name__)


def _count_timesteps(nrg_path: Path) -> int:
    """Count the number of timesteps in an nrg file.

    Timestep lines are identified as lines containing exactly one numeric value (the
    simulation time), as opposed to data lines which have 10 values per species.
    """
    count = 0
    with open(nrg_path) as f:
        for line in f:
            if len(line.split()) == 1:
                count += 1
    return count


def _detect_species_count(nrg_path: Path) -> int:
    """Auto-detect the number of species from the nrg file structure.

    Counts how many data rows (10 columns) appear between the first two time lines (1
    column).
    """
    first_time_line = -1
    with open(nrg_path) as f:
        for i, line in enumerate(f):
            if len(line.split()) == 1:
                if first_time_line == -1:
                    first_time_line = i
                else:
                    return i - first_time_line - 1
    raise ValueError(f"Could not detect species count from {nrg_path}")


def _build_species_labels(n_species: int) -> dict[int, str]:
    """Build default species labels based on common GENE conventions."""
    if n_species == 1:
        return {0: "Ions"}
    if n_species == 2:
        return {0: "Electrons", 1: "Ions"}
    return {i: f"Species {i}" for i in range(n_species)}


def _default_monitoring_settings(nrg_path: Path) -> ConvergenceSettings:
    """Create default settings for monitoring with auto-detected species."""
    n_species = _detect_species_count(nrg_path)
    species = _build_species_labels(n_species)
    return ConvergenceSettings(species=species)


def _read_last_simulation_time(nrg_path: Path) -> float:
    """Read the last simulation time from an nrg file."""
    last_time = 0.0
    with open(nrg_path) as f:
        for line in f:
            parts = line.split()
            if len(parts) == 1:
                last_time = float(parts[0])
    return last_time


def _run_analysis_checkpoint(
    gene_output_dir: Path,
    settings: ConvergenceSettings,
    nrg_path: Path,
    current_time: float,
    next_time_trigger: float,
    history: monitor_diagnostics.MonitoringHistory,
    output_dir: Path,
) -> RunConvergenceResult:
    """Run convergence analysis and record a monitoring checkpoint."""
    current_count = _count_timesteps(nrg_path)
    logger.info(
        "Triggering analysis at t=%.1f a/c_s (trigger at %.0f).",
        current_time,
        next_time_trigger,
    )
    gene_data = gene_processing.process_raw_gene_outputs(
        gene_output_dir, quiet=True
    )
    result = convergence_analysis.analyze_gene_convergence(
        gene_output_dir, settings, gene_data=gene_data
    )
    logger.info("Status: %s", result.status.value)

    history.checkpoints.append(
        monitor_diagnostics.MonitoringCheckpoint(
            timestep_count=current_count,
            simulation_time=current_time,
            status=result.status,
            weighted_score=result.weighted_score,
        )
    )
    if history.exclude_initial_time is None and result.exclude_initial_time:
        history.exclude_initial_time = result.exclude_initial_time

    _update_summary_plot(gene_data, history, output_dir)
    return result


def monitor_gene_convergence(
    gene_output_dir: Path,
    settings: ConvergenceSettings | None = None,
    poll_interval_seconds: float = 30.0,
    min_simulation_time: float = 500.0,
    recheck_every_time: float = 100.0,
    stop_on_converged: bool = False,
    stale_poll_limit: int = 3,
) -> RunConvergenceResult:
    """Monitor a live GENE simulation and analyze convergence at regular intervals.

    Polls the nrg file for new simulation time. First analysis runs when
    ``min_simulation_time`` a/c_s is reached, then every ``recheck_every_time``
    a/c_s from then on. Exits when the simulation appears finished (simulation
    time stops growing for ``stale_poll_limit`` consecutive polls), when
    ``stop_on_converged`` triggers, or on Ctrl+C.

    When the simulation is detected as finished or interrupted, a final analysis
    is run on the complete data before returning.

    For finished runs, use ``analyze_gene_convergence`` directly.

    Args:
        gene_output_dir: Path to the GENE output directory.
        settings: Convergence settings. If None, uses defaults with
            auto-detected species labels.
        poll_interval_seconds: How often to check the nrg file for growth.
        min_simulation_time: Minimum simulation time in a/c_s before first
            analysis.
        recheck_every_time: Re-analyze every N a/c_s of simulation time after
            the first trigger.
        stop_on_converged: If True, stop monitoring once status is CONVERGED.
        stale_poll_limit: Number of consecutive polls with no time growth
            before the simulation is considered finished. Set to 0 to disable
            stale detection (loop until Ctrl+C).

    Returns:
        The final RunConvergenceResult from the last analysis run.
    """
    # Wait for nrg file to appear before configuring.
    nrg_path: Path | None = None
    while nrg_path is None:
        candidates = sorted(gene_output_dir.glob("nrg*"))
        if candidates:
            nrg_path = candidates[0]
        else:
            logger.info("Waiting for nrg file in %s ...", gene_output_dir)
            time.sleep(poll_interval_seconds)

    if settings is None:
        settings = _default_monitoring_settings(nrg_path)

    result: RunConvergenceResult | None = None
    last_analysis_time = -1.0
    next_time_trigger = min_simulation_time
    history = monitor_diagnostics.MonitoringHistory()
    output_dir = gene_output_dir / "convergence_diagnostics"

    from hygene import _logging

    _logging.setup_logging(output_dir)
    # latest_observed_time tracks the most recent simulation time seen from
    # the nrg file. Updated immediately after reading, so it survives a
    # KeyboardInterrupt that fires later in the loop body.
    latest_observed_time = -1.0
    previous_time = -1.0
    stale_count = 0

    logger.info(
        "Monitoring %s (first analysis at %.0f a/c_s, then every %.0f a/c_s)",
        gene_output_dir,
        min_simulation_time,
        recheck_every_time,
    )

    def _run_final_analysis_if_needed(
        latest_time: float,
    ) -> RunConvergenceResult | None:
        """Run a final analysis if data has grown since the last one."""
        if latest_time > last_analysis_time and latest_time >= min_simulation_time:
            logger.info(
                "Running final analysis at t=%.1f a/c_s.",
                latest_time,
            )
            return _run_analysis_checkpoint(
                gene_output_dir,
                settings,  # type: ignore[arg-type]
                nrg_path,  # type: ignore[arg-type]
                latest_time,
                next_time_trigger,
                history,
                output_dir,
            )
        return None

    try:
        while True:
            if not nrg_path.exists():
                logger.info("Waiting for nrg file: %s", nrg_path)
                time.sleep(poll_interval_seconds)
                continue

            current_time = _read_last_simulation_time(nrg_path)
            latest_observed_time = current_time
            logger.info("Simulation time: %.1f a/c_s", current_time)

            if current_time >= next_time_trigger:
                result = _run_analysis_checkpoint(
                    gene_output_dir,
                    settings,
                    nrg_path,
                    current_time,
                    next_time_trigger,
                    history,
                    output_dir,
                )
                last_analysis_time = current_time
                next_time_trigger = current_time + recheck_every_time
                stale_count = 0

                if stop_on_converged and result.status == ConvergenceStatus.CONVERGED:
                    logger.info("Converged! Stopping monitor.")
                    return result
            else:
                # Detect stale simulation (time stopped growing).
                if current_time <= previous_time and stale_poll_limit > 0:
                    stale_count += 1
                    logger.info(
                        "Simulation time unchanged (%.1f a/c_s, stale %d/%d).",
                        current_time,
                        stale_count,
                        stale_poll_limit,
                    )
                    if stale_count >= stale_poll_limit:
                        logger.info(
                            "Simulation appears finished at t=%.1f a/c_s.",
                            current_time,
                        )
                        final = _run_final_analysis_if_needed(current_time)
                        if final is not None:
                            result = final
                        if result is not None:
                            return result
                        raise RuntimeError(
                            f"Simulation finished at {current_time:.0f} a/c_s "
                            f"before reaching min_simulation_time "
                            f"({min_simulation_time:.0f} a/c_s)."
                        )
                else:
                    stale_count = 0

            previous_time = current_time
            time.sleep(poll_interval_seconds)
    except KeyboardInterrupt:
        logger.info("Monitoring interrupted by user.")
        final = _run_final_analysis_if_needed(latest_observed_time)
        if final is not None:
            result = final

    if result is None:
        raise RuntimeError(
            f"Monitoring stopped before first analysis "
            f"(need {min_simulation_time:.0f} a/c_s)."
        )
    return result


def _update_summary_plot(
    gene_data: gene_processing.gene_types.GeneProcessedData,
    history: monitor_diagnostics.MonitoringHistory,
    output_dir: Path,
) -> None:
    """Update the monitoring summary plot with pre-loaded GENE data."""
    try:
        monitor_diagnostics.plot_monitoring_summary(
            gene_data=gene_data,
            history=history,
            output_dir=output_dir,
            show_plot=False,
        )
        logger.info(
            "Monitoring summary plot saved to: %s/monitoring_summary.png", output_dir
        )
    except Exception:
        logger.warning("Could not update summary plot.", exc_info=True)
