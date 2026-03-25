"""Tests for convergence monitor."""

from pathlib import Path
from unittest import mock

import pytest
from hygene import convergence_analysis, convergence_monitor
from hygene.convergence_monitor import (
    _build_species_labels,
    _count_timesteps,
    _detect_species_count,
)
from hygene.convergence_settings import ConvergenceSettings
from hygene.convergence_types import (
    ConvergenceStatus,
    RunConvergenceResult,
)

NRG_GOOD_PATH = Path(__file__).parent / "data" / "nrg_good.dat"


def test_count_timesteps() -> None:
    """Counting timesteps should return the number of time lines in nrg file."""
    count = _count_timesteps(NRG_GOOD_PATH)
    assert count > 0
    # nrg_good.dat runs from t=0 to t~619, with dt~0.1, so expect ~5000+ timesteps
    assert count > 1000


def test_detect_species_count() -> None:
    """Species count should match the known 2-species nrg_good.dat."""
    n_species = _detect_species_count(NRG_GOOD_PATH)
    assert n_species == 2


def test_build_species_labels_single() -> None:
    labels = _build_species_labels(1)
    assert labels == {0: "Ions"}


def test_build_species_labels_two() -> None:
    labels = _build_species_labels(2)
    assert labels == {0: "Electrons", 1: "Ions"}


def test_build_species_labels_many() -> None:
    labels = _build_species_labels(3)
    assert labels == {0: "Species 0", 1: "Species 1", 2: "Species 2"}


# ============================================================================
# Synthetic monitoring loop tests
# ============================================================================

SCRIPT_DIR = Path(__file__).parent / "data"


def _make_fake_result(
    status: ConvergenceStatus = ConvergenceStatus.UNCERTAIN,
    score: float = 0.5,
    exclude_time: float | None = None,
) -> RunConvergenceResult:
    """Build a minimal RunConvergenceResult for monitor tests."""
    return RunConvergenceResult(
        status=status,
        weighted_score=score,
        exclude_initial_time=exclude_time,
        species={},
    )


def _default_settings() -> ConvergenceSettings:
    return ConvergenceSettings(species={0: "Ions"})


def _monitor_mocks(
    sim_times: list[float],
    fake_result: RunConvergenceResult | None = None,
    sleep_side_effect: object | None = None,
) -> tuple:
    """Return a tuple of context managers that mock all external I/O."""
    if fake_result is None:
        fake_result = _make_fake_result()
    time_iter = iter(sim_times)
    sleep_kwargs: dict = {}
    if sleep_side_effect is not None:
        sleep_kwargs["side_effect"] = sleep_side_effect
    return (
        mock.patch("time.sleep", **sleep_kwargs),
        mock.patch(
            "hygene.convergence_monitor._read_last_simulation_time",
            side_effect=lambda _: next(time_iter),
        ),
        mock.patch(
            "hygene.convergence_monitor._count_timesteps",
            return_value=100,
        ),
        mock.patch(
            "hygene.gene_processing.process_raw_gene_outputs",
        ),
        mock.patch.object(
            convergence_analysis,
            "analyze_gene_convergence",
            return_value=fake_result,
        ),
        mock.patch(
            "hygene.convergence_monitor._update_summary_plot",
        ),
    )


def test_first_analysis_at_min_simulation_time() -> None:
    """First analysis fires when simulation time reaches min_simulation_time."""
    patches = _monitor_mocks([0.0, 50.0, 100.0, 100.0, 100.0])
    with (
        patches[0],
        patches[1],
        patches[2],
        patches[3],
        patches[4] as mock_analyze,
        patches[5],
    ):
        result = convergence_monitor.monitor_gene_convergence(
            gene_output_dir=SCRIPT_DIR,
            settings=_default_settings(),
            poll_interval_seconds=1.0,
            min_simulation_time=100.0,
            recheck_every_time=99999.0,
            stale_poll_limit=2,
        )

    # Analysis at t=100. Stale at 100 = last_analysis, so no redundant final.
    assert mock_analyze.call_count == 1
    assert result.status == ConvergenceStatus.UNCERTAIN


def test_rechecks_at_interval() -> None:
    """Analysis re-triggers every recheck_every_time a/c_s."""
    patches = _monitor_mocks([100.0, 200.0, 300.0, 300.0, 300.0])
    with (
        patches[0],
        patches[1],
        patches[2],
        patches[3],
        patches[4] as mock_analyze,
        patches[5],
    ):
        result = convergence_monitor.monitor_gene_convergence(
            gene_output_dir=SCRIPT_DIR,
            settings=_default_settings(),
            poll_interval_seconds=1.0,
            min_simulation_time=100.0,
            recheck_every_time=100.0,
            stale_poll_limit=2,
        )

    # Analyses at t=100, t=200, t=300. Stale at 300 = last_analysis, no final.
    assert mock_analyze.call_count == 3
    assert result.status == ConvergenceStatus.UNCERTAIN


def test_stale_detection_runs_final_analysis() -> None:
    """When simulation time stops growing, a final analysis runs before exit."""
    fake_result = _make_fake_result(score=0.75)
    patches = _monitor_mocks([500.0, 500.0, 500.0, 500.0], fake_result)
    with (
        patches[0],
        patches[1],
        patches[2],
        patches[3],
        patches[4] as mock_analyze,
        patches[5],
    ):
        result = convergence_monitor.monitor_gene_convergence(
            gene_output_dir=SCRIPT_DIR,
            settings=_default_settings(),
            poll_interval_seconds=1.0,
            min_simulation_time=500.0,
            recheck_every_time=100.0,
            stale_poll_limit=2,
        )

    # Analysis at t=500. Stale at 500 = last_analysis, no redundant final.
    assert mock_analyze.call_count == 1
    assert result.weighted_score == 0.75


def test_stale_detection_final_analysis_between_triggers() -> None:
    """Stale detection fires a final analysis even between scheduled triggers.

    Scenario: sim reaches 500 (trigger, next at 600), grows to 550, then stalls.
    Without stale detection the data at 550 would never be analyzed.
    """
    fake_result = _make_fake_result(score=0.65)
    patches = _monitor_mocks([500.0, 550.0, 550.0, 550.0], fake_result)
    with (
        patches[0],
        patches[1],
        patches[2],
        patches[3],
        patches[4] as mock_analyze,
        patches[5],
    ):
        result = convergence_monitor.monitor_gene_convergence(
            gene_output_dir=SCRIPT_DIR,
            settings=_default_settings(),
            poll_interval_seconds=1.0,
            min_simulation_time=500.0,
            recheck_every_time=100.0,
            stale_poll_limit=2,
        )

    # Scheduled at 500, final at stale (550 > last_analysis_time of 500).
    assert mock_analyze.call_count == 2
    assert result.weighted_score == 0.65


def test_stop_on_converged() -> None:
    """Monitor exits immediately when converged and stop_on_converged is set."""
    converged = _make_fake_result(status=ConvergenceStatus.CONVERGED, score=0.9)
    patches = _monitor_mocks([600.0], converged)
    with (
        patches[0],
        patches[1],
        patches[2],
        patches[3],
        patches[4] as mock_analyze,
        patches[5],
    ):
        result = convergence_monitor.monitor_gene_convergence(
            gene_output_dir=SCRIPT_DIR,
            settings=_default_settings(),
            poll_interval_seconds=1.0,
            min_simulation_time=500.0,
            stop_on_converged=True,
            stale_poll_limit=0,
        )

    assert mock_analyze.call_count == 1
    assert result.status == ConvergenceStatus.CONVERGED


def test_ctrl_c_runs_final_analysis() -> None:
    """Ctrl+C triggers a final analysis on the latest data before returning."""
    call_count = 0

    def _sim_time(_: Path) -> float:
        nonlocal call_count
        call_count += 1
        if call_count <= 1:
            return 500.0  # First poll: triggers analysis.
        if call_count == 2:
            return 600.0  # Data grew but below next trigger (700).
        # Called during final analysis after KeyboardInterrupt.
        return 600.0

    sleep_count = 0

    def _mock_sleep(_: float) -> None:
        nonlocal sleep_count
        sleep_count += 1
        if sleep_count >= 2:
            raise KeyboardInterrupt

    fake_result = _make_fake_result(score=0.6)

    with (
        mock.patch("time.sleep", side_effect=_mock_sleep),
        mock.patch(
            "hygene.convergence_monitor._read_last_simulation_time",
            side_effect=_sim_time,
        ),
        mock.patch(
            "hygene.convergence_monitor._count_timesteps",
            return_value=200,
        ),
        mock.patch(
            "hygene.gene_processing.process_raw_gene_outputs",
        ),
        mock.patch.object(
            convergence_analysis,
            "analyze_gene_convergence",
            return_value=fake_result,
        ) as mock_analyze,
        mock.patch(
            "hygene.convergence_monitor._update_summary_plot",
        ),
    ):
        result = convergence_monitor.monitor_gene_convergence(
            gene_output_dir=SCRIPT_DIR,
            settings=_default_settings(),
            poll_interval_seconds=1.0,
            min_simulation_time=500.0,
            recheck_every_time=200.0,
            stale_poll_limit=0,
        )

    # Scheduled analysis at 500 + final analysis on interrupt at 600.
    assert mock_analyze.call_count == 2
    assert result.weighted_score == 0.6


def test_ctrl_c_before_any_analysis_raises() -> None:
    """Ctrl+C before min_simulation_time raises RuntimeError."""

    def _mock_sleep(_: float) -> None:
        raise KeyboardInterrupt

    patches = _monitor_mocks([50.0], sleep_side_effect=_mock_sleep)
    with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
        with pytest.raises(RuntimeError, match="before first analysis"):
            convergence_monitor.monitor_gene_convergence(
                gene_output_dir=SCRIPT_DIR,
                settings=_default_settings(),
                poll_interval_seconds=1.0,
                min_simulation_time=500.0,
                stale_poll_limit=0,
            )


def test_stale_before_min_simulation_time_raises() -> None:
    """Simulation stalls before min_simulation_time raises RuntimeError."""
    patches = _monitor_mocks([50.0, 50.0, 50.0, 50.0])
    with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5]:
        with pytest.raises(RuntimeError, match="before reaching min_simulation_time"):
            convergence_monitor.monitor_gene_convergence(
                gene_output_dir=SCRIPT_DIR,
                settings=_default_settings(),
                poll_interval_seconds=1.0,
                min_simulation_time=500.0,
                stale_poll_limit=2,
            )
