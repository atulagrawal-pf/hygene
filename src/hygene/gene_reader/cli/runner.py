"""CLI batch mode runner for GENE diagnostics.

Provides headless execution of diagnostics without the PyQt6 GUI. Reads data from a
specified path, runs selected diagnostics, and writes output files.
"""

from __future__ import annotations

import argparse
import signal
import sys
from pathlib import Path

from hygene.gene_reader.core.config import read_config
from hygene.gene_reader.core.state import DiagState
from hygene.gene_reader.io.file_path import get_file_path
from hygene.gene_reader.lib.data_loop import data_loop
from hygene.gene_reader.lib.nrg_lib import get_nrg_time
from hygene.gene_reader.plugins.registry import PluginRegistry


def setup_state(
    data_path: str,
    out_path: str | None = None,
    start_t: float = 0.0,
    end_t: float = 1e20,
    species: list[int] | None = None,
    run_labels: str = "",
    out_format: list[str] | None = None,
    Lref_sel: float | None = None,
) -> DiagState:
    """Create and configure a DiagState for CLI execution.

    Parameters
    ----------
    data_path : path to GENE data directory
    out_path : output directory (default: data_path)
    start_t : start time for analysis window
    end_t : end time for analysis window
    species : species indices to analyze (default: all)
    run_labels : comma-separated run labels (auto-detected if empty)
    out_format : output formats ('dat', 'h5', 'png')
    Lref_sel : reference length selection
    """
    state = DiagState()
    state.cl_mode = True

    # Paths
    data_path = str(Path(data_path).resolve())
    if not data_path.endswith("/"):
        data_path += "/"
    state.data_path = data_path
    state.out_path = out_path or data_path

    # Time window
    state.start_t = start_t
    state.end_t = end_t

    # Run labels: auto-detect if not specified
    if run_labels:
        state.series.run_labels = run_labels
        state.series.n_runs = len(run_labels.split(","))
    else:
        _detect_runs(state)

    # Detect file format and check parameter files
    get_file_path("parameters", state, set_fmt=True)

    # Output formats
    fmt_flags = [False, False, False, False, False]
    if out_format:
        for fmt in out_format:
            if fmt == "dat":
                fmt_flags[0] = True
            elif fmt == "h5":
                fmt_flags[1] = True
            elif fmt == "png":
                fmt_flags[2] = True
            elif fmt in ("ps", "eps"):
                fmt_flags[3] = True
            elif fmt == "json":
                fmt_flags[4] = True
    else:
        fmt_flags[0] = True  # Default: ASCII output
    state.out_format = fmt_flags

    # Read configuration
    cfg_path = Path(data_path) / "diag.cfg"
    if cfg_path.exists():
        state.cfg = read_config(str(cfg_path))

    return state


def _find_continuation_labels(data_path: Path) -> list[str]:
    """Return sorted numeric continuation labels found in data_path.

    Scans for files matching ``nrg_NN`` where ``NN`` is a numeric suffix
    (e.g. ``nrg_01``, ``nrg_02``).  Returns labels sorted numerically ascending
    so that earlier simulation segments come first.
    """
    labels = []
    for f in data_path.glob("nrg_*"):
        suffix = f.name[len("nrg_") :]
        if suffix.isdigit():
            labels.append(suffix)
    return sorted(labels, key=lambda s: int(s))


def _detect_runs(state: DiagState) -> None:
    """Auto-detect run labels from files in the data directory.

    Looks for parameter files with various naming conventions.
    """
    data_path = Path(state.data_path)

    # Try single-run conventions first
    if (data_path / "parameters.dat").exists():
        continuation_labels = _find_continuation_labels(data_path)
        all_labels = continuation_labels + ["dat"]
        state.series.run_labels = ",".join(all_labels)
        state.series.n_runs = len(all_labels)
        return

    # "parameters" without extension uses "act" label (IDL convention)
    if (data_path / "parameters").exists():
        state.series.run_labels = "act"
        state.series.n_runs = 1
        return

    # Try numbered runs
    labels = []
    for fmt in ["parameters_{}", "{}_parameters"]:
        for i in range(1000):
            label = f"{i:04d}"
            if (data_path / fmt.format(label)).exists():
                labels.append(label)

    if labels:
        state.series.run_labels = ",".join(labels)
        state.series.n_runs = len(labels)
        return

    # Fallback
    state.series.run_labels = ""
    state.series.n_runs = 0


def run_diagnostics(
    state: DiagState,
    diag_names: list[str],
    quiet: bool = False,
    ext_vars: dict[str, str] | None = None,
) -> None:
    """Execute selected diagnostics.

    Parameters
    ----------
    state : configured DiagState
    diag_names : list of diagnostic names to run
    quiet : suppress progress output
    ext_vars : external variable overrides (key=value strings)
    """
    # Discover available plugins
    registry = PluginRegistry(show_global=state.show_global)
    registry.discover()

    # Instantiate selected diagnostics
    plugins = registry.instantiate_by_names(state, diag_names)

    if not plugins:
        print("No diagnostics selected or found")
        return

    # Apply CLI external variable overrides
    if ext_vars:
        from hygene.gene_reader.plugins.base import _convert_table_entry

        for plugin in plugins:
            for key, val in ext_vars.items():
                plugin.ext_vars[key] = _convert_table_entry(val)

    if not quiet:
        print(
            f"Running {len(plugins)} diagnostic(s): "
            f"{', '.join(p.name for p in plugins)}"
        )
        print(f"Data path: {state.data_path}")
        print(f"Time window: [{state.start_t}, {state.end_t}]")

    # Group plugins by tab type and run each group.
    from collections import defaultdict

    tab_groups: dict[str, list] = defaultdict(list)
    for plugin in plugins:
        for tab in plugin.tab_types:
            if plugin not in tab_groups[tab]:
                tab_groups[tab].append(plugin)

    # Install SIGINT handler to set abort flag for graceful Ctrl+C
    prev_handler = signal.getsignal(signal.SIGINT)

    def _sigint_handler(signum: int, frame: object) -> None:
        print("\nAbort requested (Ctrl+C) — finishing current step...")
        state.abort_requested.set()

    signal.signal(signal.SIGINT, _sigint_handler)

    try:
        for tab_name, group_plugins in tab_groups.items():
            if state.abort_requested.is_set():
                break
            if not quiet:
                print(f"\n--- Running {tab_name} diagnostics ---")
            data_loop(state, group_plugins, tab_name=tab_name, quiet=quiet)
    finally:
        signal.signal(signal.SIGINT, prev_handler)

    if state.abort_requested.is_set() and not quiet:
        print("\nDiagnostics aborted by user.")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.

    Usage:
        python -m gene_reader --cli /path/to/data [options]
        python -m gene_reader.cli.runner /path/to/data [options]
    """
    parser = argparse.ArgumentParser(
        description="GENE Diagnostics Tool - CLI Mode",
        prog="gene_reader",
    )
    parser.add_argument(
        "data_path",
        help="Path to GENE data directory",
    )
    parser.add_argument(
        "-d",
        "--diags",
        nargs="+",
        default=["timetrace"],
        help="Diagnostic names to run (default: timetrace)",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output directory (default: data directory)",
    )
    parser.add_argument(
        "-t",
        "--time",
        nargs=2,
        type=float,
        default=[0.0, 1e20],
        metavar=("START", "END"),
        help="Time window [start end]",
    )
    parser.add_argument(
        "-s",
        "--species",
        nargs="+",
        type=int,
        default=None,
        help="Species indices to analyze (default: all)",
    )
    parser.add_argument(
        "-r",
        "--runs",
        default="",
        help="Comma-separated run labels (default: auto-detect)",
    )
    parser.add_argument(
        "-f",
        "--format",
        nargs="+",
        default=["dat"],
        choices=["dat", "h5", "png", "ps", "json"],
        help="Output formats (default: dat)",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress progress output",
    )
    parser.add_argument(
        "--list-diags",
        action="store_true",
        help="List available diagnostics and exit",
    )
    parser.add_argument(
        "--sparse",
        type=int,
        default=1,
        help="Sparse factor: read only every Nth time step (default: 1)",
    )
    parser.add_argument(
        "--last",
        action="store_true",
        help="Use only the last time step",
    )
    parser.add_argument(
        "--res-steps",
        type=int,
        default=1,
        choices=[0, 1],
        help="Resolve time steps (1, default) or time-average (0)",
    )
    parser.add_argument(
        "-e",
        "--ext-vars",
        nargs="+",
        metavar="KEY=VALUE",
        help="External variables for diagnostics (e.g., norm=1 reim=1)",
    )

    args = parser.parse_args(argv)

    if args.list_diags:
        registry = PluginRegistry()
        registry.discover()
        print("Available diagnostics:")
        for tab_name, tab in sorted(registry.tabs.items()):
            print(f"\n  [{tab_name}]")
            for entry in tab.diagnostics:
                print(f"    {entry.name:20s} - {entry.title}")
        return 0

    state = setup_state(
        data_path=args.data_path,
        out_path=args.output,
        start_t=args.time[0],
        end_t=args.time[1],
        species=args.species,
        run_labels=args.runs,
        out_format=args.format,
    )
    state.sparsefac = args.sparse
    state.res_steps = args.res_steps

    if state.series.n_runs == 0:
        print(f"Error: no GENE data found in {args.data_path}")
        return 1

    if not state.file_par.exist:
        print(f"Error: no parameter file found in {args.data_path}")
        return 1

    # Handle --last: set time window to last step
    if args.last:
        state.only_last = True
        last_time = get_nrg_time(state, run=0, last=True)
        if last_time > 0:
            state.start_t = last_time
            state.end_t = last_time
            if not args.quiet:
                print(f"Using last time step: t = {last_time}")
        else:
            print("Warning: could not determine last time from nrg file")

    # Parse ext_vars
    ext_vars = None
    if args.ext_vars:
        ext_vars = {}
        for item in args.ext_vars:
            if "=" in item:
                key, val = item.split("=", 1)
                ext_vars[key.strip()] = val.strip()
            else:
                print(
                    f"Warning: ignoring malformed ext-var '{item}' (expected KEY=VALUE)"
                )

    run_diagnostics(state, args.diags, quiet=args.quiet, ext_vars=ext_vars)
    return 0


if __name__ == "__main__":
    sys.exit(main())
