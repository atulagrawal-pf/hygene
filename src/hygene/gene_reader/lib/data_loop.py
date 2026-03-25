"""Main data loop orchestrator for GENE diagnostics.

Transpiled from IDL data_loop.pro. Coordinates the execution of diagnostic plugins
through the init -> loop -> output lifecycle, dispatching to the appropriate data loop
(mom, nrg, scan, etc.) based on the diagnostic type.
"""

from __future__ import annotations

import time as _time
import traceback as _traceback
from typing import TYPE_CHECKING

import numpy as np
from hygene.gene_reader.core.geometry import read_geometry
from hygene.gene_reader.core.grids import set_series_lengths
from hygene.gene_reader.core.normalization import set_reference_values
from hygene.gene_reader.core.parameters import read_par
from hygene.gene_reader.lib.mom_lib import mom_loop
from hygene.gene_reader.lib.nrg_lib import nrg_loop
from hygene.gene_reader.lib.tools import rm0es

if TYPE_CHECKING:
    from hygene.gene_reader.core.state import DiagState
    from hygene.gene_reader.plugins.base import DiagnosticPlugin


def call_diags(
    plugins: list[DiagnosticPlugin],
    stage: str,
    quiet: bool = False,
) -> list[tuple[str, str, str]]:
    """Call a lifecycle stage on all selected plugins.

    Mirrors IDL call_diags procedure.  Each plugin is wrapped in
    try-except so that one failing plugin does not abort the others.

    Parameters
    ----------
    plugins : list of plugin instances
    stage : one of 'init', 'loop', 'output'
    quiet : suppress timing output

    Returns
    -------
    List of (plugin_name, stage, traceback_str) for any plugins that
    raised an exception.  Failed plugins are deselected so that
    subsequent stages skip them.
    """
    errors: list[tuple[str, str, str]] = []

    for plugin in plugins:
        if not plugin.selected:
            continue

        if stage == "init":
            # Only set defaults if ext_vars not already populated (e.g., by GUI)
            if not plugin.ext_vars:
                plugin.set_external_vars()

        stime = 0.0
        if not quiet:
            print(f"    starting {plugin.name}_{stage}")
            stime = _time.time()

        try:
            if stage == "init":
                plugin.init()
            elif stage == "loop":
                plugin.loop()
            elif stage == "output":
                plugin.output()
        except Exception:
            tb = _traceback.format_exc()
            errors.append((plugin.name, stage, tb))
            if not quiet:
                print(f"    ERROR in {plugin.name}_{stage}:")
                print(f"      {tb.splitlines()[-1]}")
            plugin.selected = False
            continue

        if not quiet:
            elapsed = _time.time() - stime
            print(f"    elapsed time: {rm0es(elapsed)} s")

        if stage == "output":
            plugin.clear_external_vars()

    return errors


def data_loop(
    state: DiagState,
    plugins: list[DiagnosticPlugin],
    tab_name: str = "nrg",
    quiet: bool = False,
) -> None:
    """Execute the full diagnostic data loop.

    Mirrors IDL data_loop procedure. Steps:
    1. Read parameters and geometry
    2. Call plugin init stage
    3. Dispatch to appropriate data loop (mom, nrg, scan, etc.)
    4. Call plugin output stage
    5. Clean up

    Parameters
    ----------
    state : DiagState
    plugins : list of selected DiagnosticPlugin instances
    tab_name : diagnostic tab type ('nrg', 'mom', 'scan', etc.)
    quiet : suppress progress output
    """
    # Reset request flags
    if state.series.request_mom is not None:
        state.series.request_mom[:] = 0
    state.series.request_nrg = False
    if state.series.request_energy is not None:
        state.series.request_energy[:] = 0
    if state.series.request_srcmom is not None:
        state.series.request_srcmom[:] = 0

    if not state.file_par.exist:
        print("skipping time loop (missing parameter file)")
        return

    # Read parameters, geometry, grids
    read_par(state, state.file_par.path)
    set_reference_values(state)
    read_geometry(state)
    set_series_lengths(state)

    # Default species selection if not set
    if state.spec_select is None:
        state.spec_select = list(range(state.par.n_spec))
        state.n_spec_sel = state.par.n_spec
    elif state.n_spec_sel == 0:
        state.n_spec_sel = len(state.spec_select)

    # Init stage
    selected = [p for p in plugins if p.selected]
    n_sel = len(selected)
    if not quiet:
        print(f"  {n_sel} diagnostic(s) selected")

    init_errors = call_diags(selected, "init", quiet=quiet)

    state.series.step_count = 0

    # Dispatch to appropriate loop
    loop_type = tab_name.split()[0]  # 'mom', 'nrg', 'scan', etc.

    if loop_type == "nrg":
        nrg_loop(state, selected)
    elif loop_type in ("mom", "field"):
        mom_loop(state, selected)
    elif loop_type == "scan":
        _scan_loop(state, selected)
    elif loop_type == "energy":
        _energy_loop(state, selected)
    elif loop_type == "vsp":
        _vsp_loop(state, selected)
    elif loop_type == "srcmom":
        _srcmom_loop(state, selected)
    elif loop_type == "nlt":
        _nlt_loop(state, selected)
    elif loop_type == "chpt":
        _chpt_loop(state, selected)
    elif loop_type == "triplet":
        _triplet_loop(state, selected)
    elif loop_type == "extended":
        _extended_loop(state, selected)
    else:
        print(f"unknown loop type: {loop_type}")
        return

    if not quiet:
        print(f"- number of steps: {rm0es(state.series.step_count)} -")

    # Output stage (skip if user aborted)
    output_errors: list[tuple[str, str, str]] = []
    if state.abort_requested.is_set():
        if not quiet:
            print("output stage skipped (aborted by user)")
    elif state.series.step_count >= 1:
        output_errors = call_diags(selected, "output", quiet=quiet)

    # Report accumulated plugin errors
    state.plugin_errors = init_errors + output_errors
    if state.plugin_errors and not quiet:
        print(f"\n--- {len(state.plugin_errors)} plugin error(s) ---")
        for name, stage, tb in state.plugin_errors:
            print(f"  {name}_{stage}: {tb.splitlines()[-1]}")

    # Cleanup
    for plugin in selected:
        plugin.reset()


# ---------------------------------------------------------------------------
# Stub loops for types not yet fully transpiled
# ---------------------------------------------------------------------------


def _scan_loop(state: DiagState, plugins: list[DiagnosticPlugin]) -> None:
    """Scan parameter sweep loop.

    Transpiled from IDL scan_loop in scan_lib.pro (lines 546-634).

    Reads the scan.log file if not already loaded. For scan diagnostics with empty
    loop() (like growthrates), this simply loads the scanlog and sets step_count=1 so
    output() gets called.
    """
    from pathlib import Path

    from hygene.gene_reader.io.scanlog_reader import ScanLog, read_scanlog

    # Load scanlog if not already present
    if state.scanlog is None:
        scanlog_path = Path(state.data_path) / "scan.log"
        if not scanlog_path.exists():
            print("scan loop: scan.log not found")
            return
        result = read_scanlog(scanlog_path)
        if isinstance(result, ScanLog):
            state.scanlog = result
        elif result:
            print("scan loop: scan.log parsed as simple format (no eigenvalue data)")
            state.scanlog = result
        else:
            print("scan loop: failed to parse scan.log")
            return

    if not isinstance(state.scanlog, ScanLog):
        print("scan loop: scanlog not in full format, cannot proceed")
        return

    steps = 0

    # Check if any plugin requests nrg or mom data
    has_nrg_request = state.series.request_nrg
    has_mom_request = state.series.request_mom is not None and np.any(
        state.series.request_mom > 0
    )

    if has_nrg_request or has_mom_request:
        # Full scan loop: iterate over scan runs reading nrg/mom per run
        # This requires per-run parameter files (parameters_0001, etc.)
        print("scan loop: per-run nrg/mom reading not yet implemented")
        steps = 1
    else:
        # No data loop needed (e.g. growthrates with empty loop())
        # Just call plugin loop() once for bookkeeping
        call_diags(plugins, "loop", quiet=True)
        steps = 1

    # IDL: series.step_count = steps > 1  (i.e. max(steps, 1))
    state.series.step_count = max(steps, 1)


def _energy_loop(state: DiagState, plugins: list[DiagnosticPlugin]) -> None:
    """Energy balance loop -- delegates to energy_lib."""
    from hygene.gene_reader.lib.energy_lib import energy_loop

    energy_loop(state, plugins)


def _vsp_loop(state: DiagState, plugins: list[DiagnosticPlugin]) -> None:
    """Velocity space loop -- delegates to vsp_lib."""
    from hygene.gene_reader.lib.vsp_lib import vsp_loop

    vsp_loop(state, plugins)


def _srcmom_loop(state: DiagState, plugins: list[DiagnosticPlugin]) -> None:
    """Source moment loop -- delegates to srcmom_lib."""
    from hygene.gene_reader.lib.srcmom_lib import srcmom_loop

    srcmom_loop(state, plugins)


def _nlt_loop(state: DiagState, plugins: list[DiagnosticPlugin]) -> None:
    """Nonlinear transfer loop -- delegates to nlt_lib."""
    from hygene.gene_reader.lib.nlt_lib import nlt_loop

    nlt_loop(state, plugins)


def _chpt_loop(state: DiagState, plugins: list[DiagnosticPlugin]) -> None:
    """Checkpoint loop -- delegates to chpt_lib."""
    from hygene.gene_reader.lib.chpt_lib import chpt_loop

    chpt_loop(state, plugins)


def _triplet_loop(state: DiagState, plugins: list[DiagnosticPlugin]) -> None:
    """Triplet loop -- delegates to triplet_lib."""
    from hygene.gene_reader.lib.triplet_lib import triplet_loop

    triplet_loop(state, plugins)


def _extended_loop(state: DiagState, plugins: list[DiagnosticPlugin]) -> None:
    """Extended loop -- delegates to extended_lib."""
    from hygene.gene_reader.lib.extended_lib import extended_loop

    extended_loop(state, plugins)
