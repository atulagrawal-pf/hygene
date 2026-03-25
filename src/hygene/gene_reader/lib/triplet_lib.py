"""Triplet interaction data loop library.

Transpiled from IDL triplet_lib.pro.

Reads triplet interaction data from GENE's ASCII triplet files. Each file contains time
traces of three-wave coupling amplitudes for each (pod, triplet, field) combination.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from hygene.gene_reader.core.state import DiagState
from hygene.gene_reader.io.file_path import FilePath, get_file_path
from hygene.gene_reader.lib.nrg_lib import time_renorm

# ---------------------------------------------------------------------------
# Renormalization
# ---------------------------------------------------------------------------


def triplet_renorm(state: DiagState, var: int = 0) -> float:
    """Renormalization factor for triplet energy transfer data.

    Mirrors IDL triplet_renorm.  Units of dE/dt:
    ``E_ref * c_ref / Lref`` where
    ``E_ref = nref^2 * mref * Qref * Tref * (rho_ref/Lref)^2``.

    Parameters
    ----------
    state : DiagState
    var : variable index (currently only 0 is defined)
    """
    s = state.series
    rho_ref = math.sqrt(s.mref * s.Tref / s.Qref) / s.Bref
    c_ref = math.sqrt(s.Tref * s.Qref / s.mref)
    E_ref = s.nref**2 * s.mref * s.Qref * s.Tref * (rho_ref / s.Lref) ** 2

    if var == 0:
        return E_ref * c_ref / s.Lref
    else:
        print(f"error in triplet_renorm (var {var} not found)")
        return 1.0


# ---------------------------------------------------------------------------
# Reading triplet files
# ---------------------------------------------------------------------------


def read_triplet(
    state: DiagState,
    run: int,
    get_steps: bool = False,
) -> tuple[np.ndarray, np.ndarray, int] | int:
    """Read a triplet data file for one run.

    Mirrors IDL read_triplet.

    Parameters
    ----------
    state : DiagState
    run : run index
    get_steps : if True, return only the number of time steps

    Returns
    -------
    If get_steps: n_steps (int)
    Otherwise: (time, data, n_steps) where
        time has shape (n_steps,)
        data has shape (n_pod_triplets, n_triplets, n_fields, n_steps)
    """
    par = state.par

    triplet_file_result = get_file_path("triplet", state, run=[run])
    triplet_file = (
        triplet_file_result
        if isinstance(triplet_file_result, FilePath)
        else triplet_file_result[0]
    )
    triplet_path = Path(triplet_file.path[0]) if triplet_file.path else None

    if triplet_path is None or not triplet_path.exists():
        print(
            f"{triplet_file.path[0] if triplet_file.path else 'triplet'} "
            f"does not exist, skipping triplet"
        )
        if get_steps:
            return 0
        return np.array([]), np.array([]), 0

    with open(triplet_path) as f:
        lines = f.readlines()

    n_lines = len(lines)
    if n_lines <= 3:
        print(f"{triplet_path} has wrong format, skipping triplet")
        if get_steps:
            return 0
        return np.array([]), np.array([]), 0

    # 3 header lines
    n_fields = par.n_fields if par.n_fields > 0 else 1
    n_steps_f = (n_lines - 3) / n_fields
    n_steps = int(n_steps_f)

    if abs(10 * n_steps - 10 * n_steps_f) > 0.01:
        print(f"{triplet_path} has wrong structure, skipping triplet")
        if get_steps:
            return 0
        return np.array([]), np.array([]), 0

    if get_steps:
        return n_steps

    # Parse data lines (after 3 header lines)
    n_pod = par.n_pod_triplets if par.n_pod_triplets > 0 else 1
    n_triplets = par.n_triplets if par.n_triplets > 0 else 1
    n_cols = 1 + n_triplets * n_pod  # time column + data columns

    rawdata = np.zeros((n_steps * n_fields, n_cols))
    for i, line in enumerate(lines[3 : 3 + n_steps * n_fields]):
        vals = line.split()
        ncols_read = min(len(vals), n_cols)
        rawdata[i, :ncols_read] = [float(v) for v in vals[:ncols_read]]

    # Time: take from every n_fields-th row (field 0)
    time = rawdata[n_fields * np.arange(n_steps), 0]

    # Data: reshape to (n_pod, n_triplets, n_fields, n_steps)
    data_flat = rawdata[:, 1:]  # (n_steps*n_fields, n_pod*n_triplets)
    data = data_flat.reshape((n_steps, n_fields, n_pod * n_triplets), order="C")
    # Reorder to (n_pod, n_triplets, n_fields, n_steps)
    data = data.reshape((n_steps, n_fields, n_pod, n_triplets), order="C")
    data = data.transpose((2, 3, 1, 0))  # (n_pod, n_triplets, n_fields, n_steps)

    return time, data, n_steps


def get_triplet_time(
    state: DiagState,
    run: int,
    get_n_steps: bool = False,
    first: bool = False,
    last: bool = False,
) -> float | int:
    """Read time information from a triplet file.

    Mirrors IDL get_triplet_time.
    """
    t_renorm = time_renorm(state)

    triplet_file_result = get_file_path("triplet", state, run=[run])
    triplet_file = (
        triplet_file_result
        if isinstance(triplet_file_result, FilePath)
        else triplet_file_result[0]
    )
    if not triplet_file.exist:
        return 0.0

    triplet_path = Path(triplet_file.path[0])
    with open(triplet_path) as f:
        lines = f.readlines()

    n_lines = len(lines)
    if n_lines <= 3:
        print("triplet file has wrong format")
        return 0.0

    n_fields = state.par.n_fields if state.par.n_fields > 0 else 1

    if get_n_steps:
        n_steps = int((n_lines - 3) / n_fields)
        return n_steps

    if first:
        time = float(lines[3].split()[0])
        return time * t_renorm

    if last:
        time = float(lines[-1].split()[0])
        return time * t_renorm

    return 0.0


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def get_triplet_data(state: DiagState) -> None:
    """Aggregate triplet data across all runs.

    Mirrors IDL get_triplet_data.  Stores results in
    ``state.triplet_time`` and ``state.triplet_data``.
    """
    series = state.series
    par = state.par

    n_steps_all = np.zeros(series.n_runs, dtype=int)
    for run in range(series.n_runs):
        steps_result = read_triplet(state, run, get_steps=True)
        n_steps_all[run] = steps_result if isinstance(steps_result, int) else 0

    n_steps_tot = int(n_steps_all.sum())
    if n_steps_tot < 1:
        return

    start_step = np.zeros(series.n_runs, dtype=int)
    if series.n_runs > 1:
        start_step[1:] = np.cumsum(n_steps_all[:-1])

    n_pod = par.n_pod_triplets if par.n_pod_triplets > 0 else 1
    n_triplets = par.n_triplets if par.n_triplets > 0 else 1
    n_fields = par.n_fields if par.n_fields > 0 else 1

    all_time = np.zeros(n_steps_tot)
    all_data = np.zeros((n_pod, n_triplets, n_fields, n_steps_tot))

    for run in range(series.n_runs):
        result = read_triplet(state, run)
        if isinstance(result, int):
            continue
        time, data, n_steps = result
        if n_steps == 0:
            continue
        s = start_step[run]
        all_time[s : s + n_steps] = time
        all_data[:, :, :, s : s + n_steps] = data

    state.triplet_time = all_time
    state.triplet_data = all_data


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------


def triplet_loop(
    state: DiagState,
    plugins: list,
) -> None:
    """Triplet data loop.

    Mirrors IDL triplet_loop.  Reads all triplet data upfront (text file format), stores
    on state, and sets step_count = 1 so that output() is called on the plugins.
    """
    state.series.step_count = 1
    get_triplet_data(state)
