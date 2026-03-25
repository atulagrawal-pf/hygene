"""Command-line interface for hyGENE convergence analysis.

Provides ``analyze`` and ``monitor`` subcommands with optional YAML settings override.

Usage:
    pants run beta/hyGENE/cli.py -- analyze /path/to/output
    pants run beta/hyGENE/cli.py -- analyze /path/to/output --settings settings.yaml
    pants run beta/hyGENE/cli.py -- monitor /path/to/output --settings settings.yaml
"""

import argparse
import sys
from pathlib import Path

import yaml
from hygene import convergence_analysis, convergence_monitor
from hygene.convergence_settings import ConvergenceSettings
from pydantic import BaseModel, ConfigDict


class MonitoringSettings(BaseModel):
    """Operational settings for live monitoring.

    These control the polling loop, not the convergence analysis itself.

    Attributes:
        poll_interval_seconds: How often to check the nrg file for growth.
        min_simulation_time: Minimum simulation time in a/c_s before first analysis.
        recheck_every_time: Re-analyze every N a/c_s after the first trigger.
        stop_on_converged: If True, stop monitoring once status is CONVERGED.
    """

    poll_interval_seconds: float = 30.0
    min_simulation_time: float = 500.0
    recheck_every_time: float = 200.0
    stop_on_converged: bool = False
    stale_poll_limit: int = 3


def _load_yaml(path: Path) -> dict:
    """Load a YAML file and return its contents as a dict."""
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping, got {type(data).__name__}")
    return data


def _build_settings(yaml_path: Path | None) -> tuple[ConvergenceSettings, dict]:
    """Build ConvergenceSettings from an optional YAML file.

    Returns:
        Tuple of (convergence_settings, raw_yaml_dict) where raw_yaml_dict
        contains any extra keys (like 'monitoring') not consumed by
        ConvergenceSettings.
    """
    if yaml_path is None:
        return ConvergenceSettings(), {}

    raw = _load_yaml(yaml_path)

    # Separate monitoring section from convergence settings
    monitoring_raw = raw.pop("monitoring", {})

    settings = ConvergenceSettings.model_validate(raw)
    return settings, {"monitoring": monitoring_raw}


def _build_monitoring_settings(extra: dict) -> MonitoringSettings:
    """Build MonitoringSettings from the 'monitoring' section of the YAML."""
    monitoring_raw = extra.get("monitoring", {})
    return MonitoringSettings.model_validate(monitoring_raw)


def cmd_analyze(args: argparse.Namespace) -> None:
    """Run one-shot convergence analysis."""
    settings, _ = _build_settings(args.settings)
    result = convergence_analysis.analyze_gene_convergence(
        gene_output_dir=Path(args.path),
        settings=settings,
    )
    score_str = f"{result.weighted_score:.1%}" if result.weighted_score else "N/A"
    print(f"\nResult: {result.status.value.upper()} (Score: {score_str})")


def cmd_monitor(args: argparse.Namespace) -> None:
    """Run live convergence monitoring."""
    settings, extra = _build_settings(args.settings)
    mon = _build_monitoring_settings(extra)
    result = convergence_monitor.monitor_gene_convergence(
        gene_output_dir=Path(args.path),
        settings=settings,
        poll_interval_seconds=mon.poll_interval_seconds,
        min_simulation_time=mon.min_simulation_time,
        recheck_every_time=mon.recheck_every_time,
        stop_on_converged=mon.stop_on_converged,
        stale_poll_limit=mon.stale_poll_limit,
    )
    score_str = f"{result.weighted_score:.1%}" if result.weighted_score else "N/A"
    print(f"\nFinal: {result.status.value.upper()} (Score: {score_str})")


def main() -> None:
    """Parse arguments and dispatch to the appropriate subcommand."""
    parser = argparse.ArgumentParser(
        prog="hygene",
        description="hyGENE — GENE turbulence convergence analysis",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # analyze subcommand
    p_analyze = subparsers.add_parser(
        "analyze",
        help="Run one-shot convergence analysis on a finished GENE run",
    )
    p_analyze.add_argument("path", help="Path to the GENE output directory")
    p_analyze.add_argument(
        "--settings",
        type=Path,
        default=None,
        help="Path to YAML settings file (optional, overrides defaults)",
    )

    # monitor subcommand
    p_monitor = subparsers.add_parser(
        "monitor",
        help="Monitor a live GENE simulation for convergence",
    )
    p_monitor.add_argument("path", help="Path to the GENE output directory")
    p_monitor.add_argument(
        "--settings",
        type=Path,
        default=None,
        help="Path to YAML settings file (optional, overrides defaults)",
    )

    args = parser.parse_args()

    if args.command == "analyze":
        cmd_analyze(args)
    elif args.command == "monitor":
        cmd_monitor(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
