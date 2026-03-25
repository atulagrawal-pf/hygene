"""Nonlinear transfer (NLT) data loop library.

Transpiled from IDL nlt_lib.pro. Contains functions for reading, renormalizing, and
processing GENE nonlinear transfer data files.

The nlt binary file contains 2D (kx, ky) real arrays for each NLT mode, representing
nonlinear energy transfer spectra. The nlt_info ASCII file contains time traces of
integrated NLT quantities.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from hygene.gene_reader.core.state import DiagState
from hygene.gene_reader.io.binary_reader import FortranBinaryReader
from hygene.gene_reader.io.file_path import FilePath, get_file_path
from hygene.gene_reader.lib.nrg_lib import time_renorm
from hygene.gene_reader.lib.tools import append_th, rm0es

if TYPE_CHECKING:
    from hygene.gene_reader.plugins.base import DiagnosticPlugin


# ---------------------------------------------------------------------------
# Renormalization
# ---------------------------------------------------------------------------


def nlt_renorm(state: DiagState) -> float:
    """Renormalization factor for NLT quantities.

    Mirrors IDL nlt_renorm. Always returns units of energy per time
    (E_ref * c_ref / Lref).

    Parameters
    ----------
    state : DiagState

    Returns
    -------
    Multiplicative factor to convert code units to physical (energy/time).
    """
    s = state.series

    rho_ref = math.sqrt(s.mref * s.Tref / s.Qref) / s.Bref
    c_ref = math.sqrt(s.Tref * s.Qref / s.mref)

    E_ref = s.nref**2 * s.mref * s.Qref * s.Tref * (rho_ref / s.Lref) ** 2

    return E_ref * c_ref / s.Lref


# ---------------------------------------------------------------------------
# File naming
# ---------------------------------------------------------------------------


def _get_nlt_file_string(state: DiagState) -> str:
    """Return the NLT data file base name.

    For nlp_gdt mode: ``nlp_kyYYYYkxXXXX``
    Otherwise: ``nlt``
    """
    par = state.par
    if par.nlp_gdt:
        return f"nlp_ky{par.nlp_kyind:04d}kx{par.nlp_kxind:04d}"
    return "nlt"


def _get_nlt_info_file_string(state: DiagState) -> str:
    """Return the NLT info (ASCII terms) file base name.

    For nlp_gdt mode: ``nlp_info_kyYYYYkxXXXX``
    Otherwise: ``nlt_info``
    """
    par = state.par
    if par.nlp_gdt:
        return f"nlp_info_ky{par.nlp_kyind:04d}kx{par.nlp_kxind:04d}"
    return "nlt_info"


def _get_num_nlt_read(state: DiagState) -> int:
    """Number of NLT mode records per time step.

    For nlp_gdt: num_nlt_pod_modes + 1
    Otherwise: num_nlt_modes
    """
    par = state.par
    if par.nlp_gdt:
        return par.num_nlt_pod_modes + 1
    return par.num_nlt_modes


# ---------------------------------------------------------------------------
# Content/step byte size
# ---------------------------------------------------------------------------


def _get_nlt_content_byte_size(state: DiagState, run: int) -> int:
    """Compute byte size of the content portion of one NLT step.

    Each step has num_modes records, each containing a 2D real array of shape (nkx0,
    2*nky0-1). The +8 per record accounts for Fortran record markers.
    """
    par = state.par
    prec_single = (
        par.prec_single[run]
        if par.prec_single is not None and run < len(par.prec_single)
        else False
    )
    prec_bytes = 4 if prec_single else 8

    num_modes = _get_num_nlt_read(state)
    nkx = par.nkx0
    nky_full = 2 * par.nky0 - 1

    return (prec_bytes * nkx * nky_full + 8) * num_modes


def _get_nlt_step_byte_size(state: DiagState, run: int) -> int:
    """Total byte size of one NLT time step (time record + data records)."""
    prec_single = (
        state.par.prec_single[run]
        if state.par.prec_single is not None and run < len(state.par.prec_single)
        else False
    )
    content = _get_nlt_content_byte_size(state, run)
    time_overhead = 16 - 4 * int(prec_single)
    return content + time_overhead


# ---------------------------------------------------------------------------
# Binary search for start step
# ---------------------------------------------------------------------------


def get_nlt_time(
    state: DiagState,
    run: int,
    get_n_steps: bool = False,
    first: bool = False,
    last: bool = False,
) -> int | float:
    """Determine time step position in the NLT binary file.

    Mirrors IDL get_nlt_time. Uses binary search to find the step
    at which the requested start time falls.

    Parameters
    ----------
    state : DiagState
    run : run index
    get_n_steps : return total number of steps
    first : return first time stamp
    last : return last time stamp

    Returns
    -------
    Step index to jump to.
    Special returns: 0 = start from beginning, -1 = error, -2 = skip run.
    """
    series = state.series
    par = state.par
    start_time = state.start_t

    run_labels = series.run_labels.split(",") if series.run_labels else []
    run_label = run_labels[run] if run < len(run_labels) else str(run)

    nlp_file_string = _get_nlt_file_string(state)
    print(f"Using file: {nlp_file_string}")

    file_nlt_result = get_file_path(nlp_file_string, state, run=[run])
    file_nlt = (
        file_nlt_result if isinstance(file_nlt_result, FilePath) else file_nlt_result[0]
    )
    if not file_nlt.exist:
        return 0.0

    prec_single = (
        par.prec_single[run]
        if par.prec_single is not None and run < len(par.prec_single)
        else False
    )

    content_byte_size = _get_nlt_content_byte_size(state, run)
    step_byte_size = _get_nlt_step_byte_size(state, run)

    filepath = file_nlt.path[0]
    file_size = Path(filepath).stat().st_size
    if file_size == 0:
        return 0.0

    # IDL: n_steps = ROUND(SIZE/step_byte_size) - 2
    n_steps = round(file_size / step_byte_size) - 2
    if n_steps <= 0:
        return 0.0

    pos_last_step = (n_steps - 1) * step_byte_size

    if get_n_steps:
        return n_steps

    t_renorm = time_renorm(state)

    reader = FortranBinaryReader(filepath, swap_endian=series.swap_endian)
    with reader:
        # Read first time stamp
        time_first_step = float(reader.read_real_record(single=prec_single)[0])
        time_first_step *= t_renorm

        if first:
            return time_first_step

        # Skip past content to read second time stamp
        reader.seek(reader.position + content_byte_size)

        time_second_step = 0.0
        if not reader.eof:
            time_second_step = float(reader.read_real_record(single=prec_single)[0])
            time_second_step *= t_renorm

        # Read last time stamp
        reader.seek(pos_last_step)
        time_last_step = float(reader.read_real_record(single=prec_single)[0])
        time_last_step *= t_renorm

        if last:
            return time_last_step

        avg_step_diff = (time_last_step - time_first_step) / float(n_steps)

        if time_first_step > start_time:
            return 0

        if time_last_step < start_time:
            print(f"run {run_label} not in time range")
            return -2

        if time_last_step == time_first_step:
            print(f"warning: run {run_label} has only one time step")
            return 0

        if time_second_step > start_time:
            return 0

        # -- Binary search for the step bracketing start_time --
        estimated_step = round((start_time - time_first_step) / avg_step_diff)
        estimated_pos_init = min(
            step_byte_size * estimated_step - step_byte_size,
            pos_last_step - step_byte_size,
        )
        if estimated_pos_init < 0:
            estimated_pos_init = 0

        found = False
        iterations = 0
        max_iterations = 20
        estimated_pos = estimated_pos_init

        while not found and iterations <= max_iterations and estimated_pos >= 0:
            if estimated_pos < 0:
                print("estimated_pos LT 0, file position error!")
                return -1

            reader.seek(estimated_pos)
            time_prev = float(reader.read_real_record(single=prec_single)[0])
            time_prev *= t_renorm

            # Skip past content to next time record
            reader.seek(reader.position + content_byte_size)
            time_act = float(reader.read_real_record(single=prec_single)[0])
            time_act *= t_renorm

            time_diff_act = time_act - time_prev

            if start_time > time_prev and start_time <= time_act:
                found = True
                break

            if time_diff_act != 0.0:
                new_estimated_pos = (
                    step_byte_size * round((start_time - time_act) / time_diff_act)
                    + estimated_pos
                )
            else:
                new_estimated_pos = estimated_pos + step_byte_size

            if new_estimated_pos == estimated_pos and not found:
                new_estimated_pos += step_byte_size

            estimated_pos = min(new_estimated_pos, pos_last_step - step_byte_size)
            if estimated_pos < 0:
                estimated_pos = 0

            iterations += 1

        # Fallback: simplified search (single-step increments)
        if not found:
            print("using simplified search pattern")
            estimated_pos = estimated_pos_init
            while not found:
                if estimated_pos < 0:
                    print("estimated_pos LT 0, file position error!")
                    return -1

                reader.seek(estimated_pos)
                time_prev = float(reader.read_real_record(single=prec_single)[0])
                time_prev *= t_renorm

                reader.seek(reader.position + content_byte_size)
                time_act = float(reader.read_real_record(single=prec_single)[0])
                time_act *= t_renorm

                time_diff_act = time_act - time_prev

                if start_time > time_prev and start_time <= time_act:
                    found = True
                    break

                if time_diff_act != 0.0:
                    step_delta = round((start_time - time_act) / time_diff_act)
                    if step_delta == 0:
                        step_delta = 1
                    else:
                        step_delta = 1 if step_delta > 0 else -1
                    new_estimated_pos = step_byte_size * step_delta + estimated_pos
                else:
                    new_estimated_pos = estimated_pos + step_byte_size

                if new_estimated_pos == estimated_pos and not found:
                    new_estimated_pos += step_byte_size

                estimated_pos = min(new_estimated_pos, pos_last_step - step_byte_size)
                if estimated_pos < 0:
                    estimated_pos = 0

                if not found:
                    print(
                        f"new estimate: {estimated_pos}, "
                        f"{pos_last_step - step_byte_size}"
                    )

        step_pos = round(estimated_pos / step_byte_size)
        return step_pos


# ---------------------------------------------------------------------------
# Jump to step
# ---------------------------------------------------------------------------


def _jump_to_nlt_step(
    state: DiagState,
    reader: FortranBinaryReader,
    run: int,
    jump_step: int,
) -> None:
    """Seek the reader to the given step position.

    Mirrors IDL jump_to_nlt_step. Reads one step to measure the byte
    size, then seeks to ``jump_step * step_bytes``.

    Parameters
    ----------
    state : DiagState
    reader : open FortranBinaryReader on the NLT file
    run : run index
    jump_step : step number to jump to
    """
    if jump_step == -1:
        print("omitting run, not in time range")
        return

    par = state.par
    prec_single = (
        par.prec_single[run]
        if par.prec_single is not None and run < len(par.prec_single)
        else False
    )
    num_nlt_read = _get_num_nlt_read(state)

    # Measure step size by reading one time record + num_nlt_read content records
    start_pos = reader.position
    time_val = reader.read_real_record(single=prec_single)
    print(f"time {float(time_val[0])}")
    for _ in range(num_nlt_read):
        reader.skip_record()
    step_bytes = reader.position - start_pos

    # Seek to target step
    jump_byte = step_bytes * jump_step
    reader.seek(jump_byte)


# ---------------------------------------------------------------------------
# Read one NLT time step
# ---------------------------------------------------------------------------


def read_nlt_step(
    state: DiagState,
    reader: FortranBinaryReader,
    run: int,
) -> float:
    """Read one time step of NLT data from an open binary reader.

    Mirrors IDL read_nlt_step. Reads time, then num_modes records
    of shape (nkx0, 2*nky0-1). Applies nlt_renorm and shifts kx
    indices (FFT shift: move zero-frequency to center).

    The kx shift follows the IDL convention:
        nlt2d[nkx0/2-1:nkx0-1, *, nr] = content[0:nkx0/2, *]
        nlt2d[0:nkx0/2-2, *, nr]       = content[nkx0/2+1:nkx0-1, *]

    Parameters
    ----------
    state : DiagState
    reader : open FortranBinaryReader on the NLT file
    run : run index

    Returns
    -------
    Physical time of this step, or NaN on failure.
    """
    par = state.par
    prec_single = (
        par.prec_single[run]
        if par.prec_single is not None and run < len(par.prec_single)
        else False
    )

    if reader.eof:
        return float("nan")

    nkx = par.nkx0
    nky_full = 2 * par.nky0 - 1
    num_nlt_read = _get_num_nlt_read(state)

    dtype_str = "f4" if prec_single else "f8"
    content_byte_size = (4 if prec_single else 8) * nkx * nky_full + 8

    # Read time
    time_val = float(reader.read_real_record(single=prec_single)[0])
    time_val *= time_renorm(state)

    renorm = nlt_renorm(state)

    for nlt_nr in range(num_nlt_read):
        print(
            f"    reading {content_byte_size / 1048576.0:.2f} MB from nlt "
            f"file (nlt time: {rm0es(time_val)})"
        )

        content_raw = reader.read_record(dtype_str)
        content = content_raw.reshape((nkx, nky_full), order="F")

        # Apply kx shift and renormalization
        # IDL: nlt2d[nkx/2-1:nkx-1, *, nr] = content[0:nkx/2, *] * renorm
        #      nlt2d[0:nkx/2-2, *, nr]       = content[nkx/2+1:nkx-1, *] * renorm
        assert state.nlt2d is not None
        half = nkx // 2
        state.nlt2d[half - 1 : nkx, :, nlt_nr] = content[: half + 1, :] * renorm
        state.nlt2d[: half - 1, :, nlt_nr] = content[half + 1 : nkx, :] * renorm

    state.nlt_time = time_val
    return time_val


# ---------------------------------------------------------------------------
# ASCII NLT terms
# ---------------------------------------------------------------------------


def read_nltterms(
    state: DiagState,
    run: int,
    get_steps: bool = False,
) -> tuple[np.ndarray, np.ndarray] | int:
    """Read the ASCII nlt_info_XXX file for one run.

    Mirrors IDL read_nltterms. The file has 1 header line followed by
    whitespace-delimited data rows. The first column is time; remaining
    columns are NLT terms.

    Parameters
    ----------
    state : DiagState
    run : run index
    get_steps : if True, return only the number of data rows

    Returns
    -------
    If ``get_steps`` is True: number of steps (int).
    Otherwise: (time_array, data_array) tuple where
        time_array has shape (n_steps,) and data_array has
        shape (n_steps, num_nltterms).
    """
    par = state.par

    # Determine number of NLT term columns
    if par.nlp_gdt:
        num_nltterms = 4 * (par.num_nlt_pod_modes + 1)
    else:
        num_nltterms = 4 * par.num_nlt_modes

    if par.nlt_old:
        num_nltterms = 80

    nlp_info_string = _get_nlt_info_file_string(state)
    nltterms_file_result = get_file_path(nlp_info_string, state, run=[run])
    nltterms_file = (
        nltterms_file_result
        if isinstance(nltterms_file_result, FilePath)
        else nltterms_file_result[0]
    )

    if not nltterms_file.exist:
        print(f"{nltterms_file.path} does not exist, skipping nltterms")
        if get_steps:
            return 0
        return np.array([]), np.array([])

    filepath = Path(nltterms_file.path[0])
    if not filepath.exists():
        print(f"{filepath} does not exist, skipping nltterms")
        if get_steps:
            return 0
        return np.array([]), np.array([])

    with open(filepath) as f:
        lines = f.readlines()

    n_lines = len(lines)
    if n_lines <= 1:
        print(f"{filepath} has wrong format, skipping nltterms")
        if get_steps:
            return 0
        return np.array([]), np.array([])

    # 1 header line
    n_steps = n_lines - 1
    if n_steps <= 0:
        if get_steps:
            return 0
        return np.array([]), np.array([])

    if get_steps:
        return n_steps

    # Parse data lines (first column is time, rest are terms)
    total_cols = num_nltterms + 1  # time + terms
    data_lines = lines[1:]
    rawdata = np.zeros((n_steps, total_cols))
    for i, line in enumerate(data_lines):
        vals = line.split()
        n_vals = min(len(vals), total_cols)
        for j in range(n_vals):
            try:
                rawdata[i, j] = float(vals[j])
            except (ValueError, IndexError):
                pass

    time_arr = rawdata[:, 0]
    data_arr = rawdata[:, 1:]

    return time_arr, data_arr


def get_nltterms_data(state: DiagState) -> None:
    """Aggregate NLT terms data across all runs.

    Mirrors IDL get_nltterms_data. Reads each run's ASCII nlt_info file
    and concatenates results into ``state.nltterms`` and
    ``state.nltterms_time``.

    Parameters
    ----------
    state : DiagState
    """
    par = state.par
    series = state.series
    n_runs = series.n_runs

    # Determine column count for allocation
    num_nltterms = 240
    if par.nlt_old:
        num_nltterms = 80
    print(f"num_nltterms {num_nltterms}")

    # Count steps per run
    n_steps_all = np.zeros(n_runs, dtype=int)
    for run in range(n_runs):
        result = read_nltterms(state, run, get_steps=True)
        n_steps_all[run] = result if isinstance(result, int) else 0

    n_steps_tot = int(np.sum(n_steps_all))
    if n_steps_tot < 1:
        return

    # Compute start offsets
    if n_runs > 1:
        start_step = np.zeros(n_runs, dtype=int)
        start_step[1:] = np.cumsum(n_steps_all[:-1])
    else:
        start_step = np.array([0], dtype=int)

    nltterms_time = np.zeros(n_steps_tot)
    nltterms = np.zeros((n_steps_tot, num_nltterms))

    for run in range(n_runs):
        if n_steps_all[run] == 0:
            continue
        result = read_nltterms(state, run)
        if not isinstance(result, tuple) or len(result) != 2:
            continue
        time_arr, data_arr = result
        if time_arr.size == 0:
            continue

        s = start_step[run]
        e = s + len(time_arr)
        nltterms_time[s:e] = time_arr
        cols = min(data_arr.shape[1], num_nltterms)
        nltterms[s:e, :cols] = data_arr[:, :cols]

    state.nltterms_time = nltterms_time
    state.nltterms = nltterms


# ---------------------------------------------------------------------------
# Main NLT loop
# ---------------------------------------------------------------------------


def nlt_loop(
    state: DiagState,
    plugins: list[DiagnosticPlugin],
) -> None:
    """Execute the nonlinear transfer data loop.

    Mirrors IDL nlt_loop. Reads ASCII NLT terms first, then iterates
    over runs reading the NLT binary file, performing the kx shift,
    and calling diagnostic plugins at each step.

    Parameters
    ----------
    state : DiagState
    plugins : list of DiagnosticPlugin instances
    """
    from hygene.gene_reader.lib.data_loop import call_diags

    par = state.par
    series = state.series

    if par.num_nlt_modes == 0:
        print("no nlt data available")
        return

    num_nlt_use = _get_num_nlt_read(state)

    # Read ASCII terms first
    get_nltterms_data(state)
    series.step_count = 1

    nlp_file_string = _get_nlt_file_string(state)
    file_nlt_loop_result = get_file_path(nlp_file_string, state)
    file_nlt_loop = (
        file_nlt_loop_result
        if isinstance(file_nlt_loop_result, FilePath)
        else file_nlt_loop_result[0]
    )

    if not file_nlt_loop.exist:
        print("skipping nlt loop due to missing nlt file(s)")
        return

    last_time = -1e20

    if state.sparsefac > 1:
        print(f"sparse nlt loop: reading only every {append_th(state.sparsefac)} step")

    jump_step = 0

    for run in range(series.n_runs):
        if state.abort_requested.is_set():
            print("loop aborted by user")
            break

        run_labels = series.run_labels.split(",") if series.run_labels else []
        run_label = run_labels[run] if run < len(run_labels) else str(run)

        prec_single = (
            par.prec_single[run]
            if par.prec_single is not None and run < len(par.prec_single)
            else False
        )

        # Compute step byte size for sparse skipping
        # (initialize before prec_change block)
        nlt_step_byte_size = _get_nlt_step_byte_size(state, run)

        # Recreate nlt2d on precision change
        prec_change = run == 0 or (
            par.prec_single is not None
            and len(par.prec_single) > run
            and par.prec_single[run] != par.prec_single[run - 1]
        )

        if prec_change:
            dtype = np.float32 if prec_single else np.float64
            state.nlt2d = np.zeros(
                (par.nkx0, 2 * par.nky0 - 1, num_nlt_use), dtype=dtype
            )

            # Recompute after confirming prec state
            nlt_step_byte_size = _get_nlt_step_byte_size(state, run)

        # Open binary file
        filepath = (
            file_nlt_loop.path[run]
            if run < len(file_nlt_loop.path)
            else file_nlt_loop.path[0]
        )
        reader = FortranBinaryReader(filepath, swap_endian=series.swap_endian)
        try:
            reader.open()
        except Exception:
            print(f"{filepath} does not exist")
            return
        print(f"reading {filepath}")

        jump_step = int(get_nlt_time(state, run))
        if jump_step < 0:
            end_loop = True
            print(f"omitting run {run_label}")
        else:
            _jump_to_nlt_step(state, reader, run, jump_step)
            if jump_step > 0:
                print(f"- starting nlt loop at step {rm0es(jump_step)} -")
            else:
                print("- starting nlt loop -")
            end_loop = False

        # Determine start time of the next run for overlap detection
        if run < series.n_runs - 1:
            start_next = get_nlt_time(state, run + 1, first=True)
        else:
            start_next = 2.0 * abs(state.end_t)

        sparse_count = 0

        # --- start nlt loop ---
        while not end_loop:
            if state.abort_requested.is_set():
                print("loop aborted by user")
                break

            if sparse_count % state.sparsefac == 0:
                nlt_time = read_nlt_step(state, reader, run)
            else:
                # Skip this step by seeking past it
                if not reader.eof:
                    current_pos = reader.position
                    reader.seek(current_pos + nlt_step_byte_size)
                nlt_time = state.nlt_time  # keep previous

            if math.isnan(nlt_time):
                end_loop = True
                break

            if last_time < nlt_time:
                if nlt_time > state.end_t + 1e-5:
                    end_loop = True
                elif nlt_time > start_next:
                    print("overlapping time windows; continuing with follow-up")
                    end_loop = True
                elif nlt_time >= state.start_t - 1e-5:
                    if sparse_count % state.sparsefac == 0:
                        sparse_count = 0

                        last_time = nlt_time
                        series.step_count += 1
                        if state.progress_callback is not None:
                            state.progress_callback(series.step_count, 0, "")
                        print(f"  time: {rm0es(nlt_time)}")

                        call_diags(plugins, "loop")

            # Check if reader has reached EOF
            if reader.eof:
                end_loop = True

            sparse_count += 1

        # Close current NLT file
        reader.close()

    # Cleanup
    if jump_step >= 0:
        print("- finished nlt loop (nlt_loop) -")
