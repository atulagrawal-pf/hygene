"""Source moment (srcmom) data loop library.

Transpiled from IDL srcmom_lib.pro (483 lines). Contains functions for reading,
renormalizing, and processing GENE source moment diagnostics.

Source moment files are per-species (srcmom_SPECIESNAME), each containing n_srcmoms
records of shape (nx0, 3) per time step.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from hygene.gene_reader.core.state import DiagState
from hygene.gene_reader.io.binary_reader import FortranBinaryReader
from hygene.gene_reader.io.file_path import get_file_path
from hygene.gene_reader.lib.data_loop import call_diags
from hygene.gene_reader.lib.nrg_lib import time_renorm
from hygene.gene_reader.lib.tools import append_th, rm0es

# ---------------------------------------------------------------------------
# Renormalization
# ---------------------------------------------------------------------------


def srcmom_renorm(state: DiagState, var: int) -> float:
    """Renormalization factor for srcmom quantity *var*.

    Mirrors IDL srcmom_renorm. Currently returns 1.0 for all valid
    variable indices (0, 1, 2).

    Parameters
    ----------
    state : DiagState
    var : srcmom variable index

    Returns
    -------
    Multiplicative factor (always 1.0).
    """
    # IDL: the var is mapped modulo the moment block structure, but the
    # renormalization always returns 1.0 for vars 0, 1, 2.
    par = state.par
    v = var
    if v > par.n_fields + 5:
        v = ((v - par.n_fields) % 6) + par.n_fields

    if v in (0, 1, 2):
        return 1.0

    raise ValueError(f"error in srcmom_renorm (var {var} not found)")


# ---------------------------------------------------------------------------
# Binary search for srcmom time step
# ---------------------------------------------------------------------------


def get_srcmom_time(
    state: DiagState,
    run: int,
    get_n_steps: bool = False,
    first: bool = False,
    last: bool = False,
) -> float | int:
    """Read time information from srcmom file(s) via binary search.

    Mirrors IDL get_srcmom_time. Source moment files are per-species;
    this function opens the first available species file to determine
    timing.

    Parameters
    ----------
    state : DiagState
    run : run index
    get_n_steps : if True, return number of time steps
    first : if True, return first time stamp
    last : if True, return last time stamp

    Returns
    -------
    Step position, time value, step count, or 0 / -1 / -2 on failure/skip.
    """
    par = state.par
    series = state.series
    start_time = state.start_t

    run_labels = series.run_labels.split(",") if series.run_labels else []
    run_label = run_labels[run] if run < len(run_labels) else str(run)

    # Build per-species file names
    species = state.species
    spec_names = [
        "srcmom_" + species[sp].name for sp in range(par.n_spec) if sp < len(species)
    ]

    file_srcmom = get_file_path(spec_names, state, run=[run])
    if isinstance(file_srcmom, list):
        # Find first existing species file
        sp_idx = -1
        for i, fp in enumerate(file_srcmom):
            if fp.exist:
                sp_idx = i
                break
        if sp_idx < 0:
            return 0.0
        srcmom_path = Path(file_srcmom[sp_idx].path[0])
    else:
        if not file_srcmom.exist:
            return 0.0
        srcmom_path = Path(file_srcmom.path[0])

    t_renorm = time_renorm(state)
    single = bool(par.prec_single[run]) if par.prec_single is not None else False
    prec_bytes = 4 if single else 8

    # content_byte_size: n_srcmoms records of (nx0, 3) each with Fortran markers
    # IDL: LONG64(4L*(2-prec_single)*par.nx0*3L+8L) * 3L
    # Each record: 2 markers (4 bytes each) + prec_bytes * nx0 * 3
    single_record_size = 2 * 4 + prec_bytes * par.nx0 * 3
    content_byte_size = single_record_size * par.n_srcmoms

    # full_entry_size: data block + time record
    # IDL: content_byte_size + 16L - 4L * prec_single
    time_record_size = 2 * 4 + prec_bytes  # markers + time value
    full_entry_size = content_byte_size + time_record_size

    interleave_factor = 1
    step_byte_size = full_entry_size * interleave_factor

    file_size = srcmom_path.stat().st_size
    n_steps = round(file_size / step_byte_size)
    pos_last_step = (n_steps - 1) * step_byte_size

    if get_n_steps:
        return n_steps

    with FortranBinaryReader(srcmom_path, swap_endian=series.swap_endian) as reader:
        # Read first time
        time_first = float(reader.read_real_record(single=single)[0])
        time_first *= t_renorm

        if first:
            return time_first

        # Skip content, read second time
        pos_before = reader.position
        pos_after = pos_before + content_byte_size
        reader.seek(pos_after)

        time_second = 0.0
        if not reader.eof:
            time_second = float(reader.read_real_record(single=single)[0])
            time_second *= t_renorm

        # Read last time
        reader.seek(pos_last_step)
        time_last = float(reader.read_real_record(single=single)[0])
        time_last *= t_renorm

        if last:
            return time_last

        avg_step_diff = (
            (time_last - time_first) / float(n_steps) if n_steps > 0 else 0.0
        )

        if time_first > start_time:
            return 0
        if time_last < start_time:
            print(f"run {run_label} not in time range")
            return -2
        if time_last == time_first:
            print(f"warning: run {run_label} has only one time step")
            return 0
        if time_second > start_time:
            return 0

        # Binary search for start step
        estimated_step = round((start_time - time_first) / avg_step_diff)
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
                print("estimated_pos < 0, file position error!")
                return -1

            reader.seek(estimated_pos)
            time_prev = float(reader.read_real_record(single=single)[0])
            time_prev *= t_renorm

            pos_before = reader.position
            pos_after = (
                pos_before
                + content_byte_size
                + full_entry_size * (interleave_factor - 1)
            )
            reader.seek(pos_after)

            time_act = float(reader.read_real_record(single=single)[0])
            time_act *= t_renorm
            time_diff_act = time_act - time_prev

            if start_time > time_prev and start_time <= time_act:
                found = True

            if time_diff_act != 0:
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

        # Fallback: simplified linear search
        if not found:
            print("using simplified search pattern")
            estimated_pos = estimated_pos_init

            while not found:
                if estimated_pos < 0:
                    print("estimated_pos < 0, file position error!")
                    return -1

                reader.seek(estimated_pos)
                time_prev = float(reader.read_real_record(single=single)[0])
                time_prev *= t_renorm

                pos_before = reader.position
                pos_after = (
                    pos_before
                    + content_byte_size
                    + full_entry_size * (interleave_factor - 1)
                )
                reader.seek(pos_after)

                time_act = float(reader.read_real_record(single=single)[0])
                time_act *= t_renorm
                time_diff_act = time_act - time_prev

                if start_time > time_prev and start_time <= time_act:
                    found = True

                if time_diff_act != 0:
                    step_dir = round((start_time - time_act) / time_diff_act)
                    if step_dir == 0:
                        step_dir = 1
                    else:
                        step_dir = step_dir // abs(step_dir)
                    new_estimated_pos = step_byte_size * step_dir + estimated_pos
                else:
                    new_estimated_pos = estimated_pos + step_byte_size

                if new_estimated_pos == estimated_pos and not found:
                    new_estimated_pos += step_byte_size

                estimated_pos = min(new_estimated_pos, pos_last_step - step_byte_size)
                if estimated_pos < 0:
                    estimated_pos = 0

        # Refine to exact step boundary
        step_pos = round(estimated_pos / step_byte_size)
        estimated_pos = step_pos * step_byte_size

        # Read the actual step time at this position
        reader.seek(estimated_pos)
        step_time = float(reader.read_real_record(single=single)[0])
        step_time *= t_renorm

        # Advance forward until we are at or past start_time
        while step_time < start_time and not reader.eof:
            estimated_pos += step_byte_size
            reader.seek(estimated_pos)
            step_time = float(reader.read_real_record(single=single)[0])
            step_time *= t_renorm

        step_pos = estimated_pos // step_byte_size
        return step_pos


# ---------------------------------------------------------------------------
# srcmom loop
# ---------------------------------------------------------------------------


def srcmom_loop(
    state: DiagState,
    plugins: list,
) -> None:
    """Execute the source moment data loop.

    Mirrors IDL srcmom_loop. Per run: open per-species srcmom files,
    binary-search start step, read n_srcmoms records per species per
    time step, apply renorm, store in state.srcmom, call plugin loop.

    Parameters
    ----------
    state : DiagState
    plugins : list of DiagnosticPlugin instances
    """
    par = state.par
    series = state.series
    species = state.species

    # Check that srcmom data is requested
    request_srcmom = series.request_srcmom
    if request_srcmom is None or np.sum(request_srcmom) == 0:
        print("no srcmom data requested in srcmom loop")
        return

    run_labels = series.run_labels.split(",") if series.run_labels else []
    if not run_labels:
        print("Skipping srcmom loop due to missing run labels")
        return

    n_spec_sel = state.n_spec_sel
    spec_select = (
        state.spec_select if state.spec_select is not None else list(range(par.n_spec))
    )

    # Build per-species file paths for selected species
    spec_names = [
        "srcmom_" + species[sp].name for sp in spec_select if sp < len(species)
    ]

    file_srcmom_list = get_file_path(spec_names, state)
    if not isinstance(file_srcmom_list, list):
        file_srcmom_list = [file_srcmom_list]

    # Check existence
    n_existing = sum(1 for fp in file_srcmom_list if fp.exist)
    if n_existing != n_spec_sel:
        print("Skipping srcmom loop due to missing srcmom file(s)")
        return

    if state.sparsefac > 1:
        print(
            f"Sparse srcmom loop: reading only every {append_th(state.sparsefac)} step"
        )

    last_time = -1.0e20
    jump_step: int | float = 0

    for run in range(series.n_runs):
        if state.abort_requested.is_set():
            print("loop aborted by user")
            break

        run_label = run_labels[run] if run < len(run_labels) else str(run)
        single = bool(par.prec_single[run]) if par.prec_single is not None else False
        prec_bytes = 4 if single else 8
        dtype_str = "f4" if single else "f8"

        # Per-record byte sizes for skipping
        single_record_size = 2 * 4 + prec_bytes * par.nx0 * 3
        content_byte_size = single_record_size * par.n_srcmoms
        time_record_size = 2 * 4 + prec_bytes
        full_entry_size = content_byte_size + time_record_size

        interleave_factor = state.sparsefac

        # Open per-species files
        readers: list[FortranBinaryReader | None] = []
        open_error = False
        for j in range(n_spec_sel):
            fpath = file_srcmom_list[j].path[run]
            if not Path(fpath).exists():
                print(f"{fpath} does not exist")
                open_error = True
                break
            rdr = FortranBinaryReader(fpath, swap_endian=series.swap_endian)
            rdr.open()
            print(f"reading {fpath}")
            readers.append(rdr)

        if open_error:
            for rdr in readers:
                if rdr is not None:
                    rdr.close()
            return

        # Determine start step
        jump_step = get_srcmom_time(state, run)
        end_loop = False

        if isinstance(jump_step, (int, np.integer)) and jump_step < 0:
            end_loop = True
            print(f"omitting run {run_label}")
        else:
            jump_step = int(jump_step)

            # Jump all species files to the start step
            if jump_step > 0:
                for rdr in readers:
                    if rdr is not None:
                        # Read one step to measure step bytes
                        rdr.read_real_record(single=single)  # time
                        for _ in range(par.n_srcmoms):
                            rdr.read_record(dtype_str)  # content
                        step_bytes = rdr.position
                        rdr.seek(0)
                        jump_byte = step_bytes * jump_step
                        rdr.seek(jump_byte)

                print(f"- starting srcmom loop at step {rm0es(jump_step)} -")
            else:
                print("- starting srcmom loop -")

            print(f"reading run {run_label}: srcmom")

        # Overlapping time windows: get start time of next run
        if run < series.n_runs - 1:
            start_next = get_srcmom_time(state, run + 1, first=True)
            if isinstance(start_next, (int, np.integer)):
                start_next = float(start_next)
        else:
            start_next = 2.0 * abs(state.end_t)

        # --- start srcmom loop ---
        srcmom_time = 0.0

        while not end_loop:
            if state.abort_requested.is_set():
                print("loop aborted by user")
                break

            # Read one step from all species files
            any_eof = False
            step_data: list[list[np.ndarray | None]] = []

            for j in range(n_spec_sel):
                rdr = readers[j]
                if rdr is None or rdr.eof:
                    any_eof = True
                    break

                # Read time
                time_val = float(rdr.read_real_record(single=single)[0])
                time_val *= time_renorm(state)
                if j == 0:
                    srcmom_time = time_val

                # Read n_srcmoms records
                sp_data: list[np.ndarray | None] = []
                for mom_nr in range(par.n_srcmoms):
                    if (
                        request_srcmom is not None
                        and mom_nr < len(request_srcmom)
                        and request_srcmom[mom_nr] >= 1
                    ):
                        raw = rdr.read_record(dtype_str)
                        content = raw.reshape((par.nx0, 3), order="F")
                        content = content * srcmom_renorm(state, mom_nr)
                        sp_data.append(content)
                    else:
                        # Skip this record
                        rdr.skip_record()
                        sp_data.append(None)

                step_data.append(sp_data)

            if any_eof:
                end_loop = True
                break

            # Advance file pointers by sparse factor (skip interleave-1 steps)
            for j in range(n_spec_sel):
                rdr = readers[j]
                if rdr is not None and not rdr.eof:
                    skip_bytes = full_entry_size * (interleave_factor - 1)
                    if skip_bytes > 0:
                        pos_before = rdr.position
                        rdr.seek(pos_before + skip_bytes)

            # Process this step
            if last_time < srcmom_time:
                if srcmom_time > state.end_t * (1.0 + 1e-7):
                    end_loop = True
                elif srcmom_time > start_next:
                    print("overlapping time windows; continuing with follow-up")
                    end_loop = True
                elif srcmom_time >= state.start_t * (1.0 - 1e-7):
                    last_time = srcmom_time
                    series.step_count += 1
                    if state.progress_callback is not None:
                        state.progress_callback(series.step_count, 0, "")
                    print(f"  time: {rm0es(srcmom_time)}")

                    # Store in state
                    state.srcmom = step_data
                    state.srcmom_time = srcmom_time

                    call_diags(plugins, "loop")

            # Check if all files still open
            all_closed = all(rdr is None or rdr.eof for rdr in readers)
            if all_closed:
                end_loop = True

        # Close files for this run
        for rdr in readers:
            if rdr is not None:
                rdr.close()

    # Clean up
    state.srcmom = None

    if isinstance(jump_step, (int, np.integer)) and jump_step >= 0:
        print("- finished srcmom loop -")
