"""Energy balance data loop library.

Transpiled from IDL energy_lib.pro. Contains functions for reading,
renormalizing, and processing GENE energy3d files.

The energy3d file contains spectrally resolved energy quantities:
  E, dE/dt_noncons, dE/dt_drive, dE/dt_coll, dE/dt_hyp, NL
stored as real (not complex) 3D arrays in (kx, ky, z) space.
The ASCII energy file contains time-integrated energy terms.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from hygene.gene_reader.core.state import DiagState, MomData
from hygene.gene_reader.io.binary_reader import FortranBinaryReader
from hygene.gene_reader.io.file_path import FilePath, get_file_path
from hygene.gene_reader.lib.nrg_lib import time_renorm
from hygene.gene_reader.lib.tools import append_th, rm0es

if TYPE_CHECKING:
    from hygene.gene_reader.plugins.base import DiagnosticPlugin


# ---------------------------------------------------------------------------
# Renormalization
# ---------------------------------------------------------------------------


def energy_renorm(state: DiagState, var: int) -> float:
    """Renormalization factor for energy quantity *var*.

    Mirrors IDL energy_renorm.

    Parameters
    ----------
    state : DiagState
    var : energy variable index (0-5)
        0 = E (energy density)
        1 = dE/dt_noncons
        2 = dE/dt_drive
        3 = dE/dt_coll
        4 = dE/dt_hyp
        5 = NL (nonlinear transfer)

    Returns
    -------
    Multiplicative factor to convert code units to physical.
    """
    s = state.series

    rho_ref = math.sqrt(s.mref * s.Tref / s.Qref) / s.Bref
    c_ref = math.sqrt(s.Tref * s.Qref / s.mref)

    E_ref = s.nref**2 * s.mref * s.Qref * s.Tref * (rho_ref / s.Lref) ** 2

    if var == 0:
        return E_ref
    elif 1 <= var <= 5:
        return E_ref * c_ref / s.Lref
    else:
        raise ValueError(f"error in energy_renorm (var {rm0es(var)} not found)")


# ---------------------------------------------------------------------------
# FFT request registration
# ---------------------------------------------------------------------------


def fft_format_en(
    state: DiagState,
    kxky: list[int] | None = None,
    sxky: list[int] | None = None,
    kxsy: list[int] | None = None,
    sxsy: list[int] | None = None,
    terms: bool = False,
) -> None:
    """Register which energy data representations are needed.

    Mirrors IDL fft_format_en. Called by diagnostic init() to request
    that certain energy fields be read and transformed.

    Parameters
    ----------
    state : DiagState
    kxky : list of energy variable indices needed in (kx, ky) Fourier space
    sxky : list of energy variable indices needed in (x, ky) mixed space
    kxsy : list of energy variable indices needed in (kx, y) mixed space
    sxsy : list of energy variable indices needed in (x, y) real space
    terms : if True, also request ASCII energy terms
    """
    req = state.series.request_energy
    if req is None:
        req = np.zeros((6, 4), dtype=int)
        state.series.request_energy = req

    if kxky is not None:
        for v in kxky:
            req[v, 0] = 1
    if sxky is not None:
        for v in sxky:
            req[v, 1] = 1
    if kxsy is not None:
        for v in kxsy:
            req[v, 2] = 1
    if sxsy is not None:
        for v in sxsy:
            req[v, 3] = 1

    if terms:
        state.series.request_eterms = True


# ---------------------------------------------------------------------------
# FFT computation for energy fields
# ---------------------------------------------------------------------------


def calc_energy_ffts(
    state: DiagState,
    energy_fields: list[MomData],
) -> None:
    """Compute FFTs for all requested energy representations.

    Mirrors IDL calc_energy_ffts / calc_ffts_3darr. Transforms kxky data
    to sxky, kxsy, sxsy as requested.

    Parameters
    ----------
    state : DiagState
    energy_fields : list of MomData, one per energy variable
    """
    par = state.par
    req = state.series.request_energy
    if req is None:
        return
    n_en = par.n_energies

    for var in range(n_en):
        if req[var, 0] == 0:
            continue  # No kxky data for this variable
        md = energy_fields[var]
        if md.kxky is None:
            continue

        kxky_data = md.kxky

        # sxky: IFFT along kx -> x
        if req[var, 1]:
            md.sxky = np.fft.ifft(kxky_data, axis=0).real * kxky_data.shape[0]

        # kxsy: IFFT along ky -> y (extend from half to full y)
        if req[var, 2]:
            md.kxsy = np.fft.ifft(kxky_data, axis=1).real * kxky_data.shape[1]

        # sxsy: double IFFT along kx, ky -> x, y
        if req[var, 3]:
            if req[var, 1] and md.sxky is not None:
                md.sxsy = np.fft.ifft(md.sxky, axis=1).real * md.sxky.shape[1]
            else:
                temp = np.fft.ifft(kxky_data, axis=0).real * kxky_data.shape[0]
                md.sxsy = np.fft.ifft(temp, axis=1).real * temp.shape[1]


# ---------------------------------------------------------------------------
# Binary search for start step
# ---------------------------------------------------------------------------


def _get_content_byte_size(state: DiagState, run: int) -> int:
    """Compute the byte size of the content portion of one energy step.

    Each step has n_energies records, each containing a real (not complex) 3D array. The
    +8 accounts for Fortran record markers per sub-record.
    """
    par = state.par
    prec_single = (
        par.prec_single[run]
        if par.prec_single is not None and run < len(par.prec_single)
        else False
    )
    prec_bytes = 4 if prec_single else 8

    if par.in_data != "sykx":
        nkx = par.nkx0
        nky = par.nky0 - par.ky0_ind
        nz = par.nz0
    else:
        nkx = par.nkx0 // 2
        nky = par.ny0
        nz = par.nz0

    return (prec_bytes * nkx * nky * nz + 8) * par.n_energies


def _get_step_byte_size(state: DiagState, run: int) -> int:
    """Total byte size of one time step (time record + data records)."""
    prec_single = (
        state.par.prec_single[run]
        if state.par.prec_single is not None and run < len(state.par.prec_single)
        else False
    )
    content = _get_content_byte_size(state, run)
    # Time record: prec_bytes for the value + 2 * marker_size (4 each) = prec_bytes + 8
    # IDL formula: content_byte_size + 16 - 4 * prec_single
    time_overhead = 16 - 4 * int(prec_single)
    return content + time_overhead


def get_energy_time(
    state: DiagState,
    run: int,
    get_n_steps: bool = False,
    first: bool = False,
    last: bool = False,
) -> int | float:
    """Determine time step position in the energy3d binary file.

    Mirrors IDL get_energy_time. Uses binary search to find the step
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

    file_energy_result = get_file_path("energy3d", state, run=[run])
    file_energy = (
        file_energy_result
        if isinstance(file_energy_result, FilePath)
        else file_energy_result[0]
    )
    if not file_energy.exist:
        return 0.0

    prec_single = (
        par.prec_single[run]
        if par.prec_single is not None and run < len(par.prec_single)
        else False
    )

    content_byte_size = _get_content_byte_size(state, run)
    step_byte_size = _get_step_byte_size(state, run)

    filepath = file_energy.path[0]
    file_size = Path(filepath).stat().st_size
    if file_size == 0:
        return 0.0

    n_steps = round(file_size / step_byte_size)
    if get_n_steps:
        return n_steps

    if n_steps == 0:
        return 0.0

    pos_last_step = file_size - step_byte_size
    t_renorm = time_renorm(state)

    reader = FortranBinaryReader(filepath, swap_endian=series.swap_endian)
    with reader:
        # Read first time stamp
        time_first_step = float(reader.read_real_record(single=prec_single)[0])
        time_first_step *= t_renorm

        if first:
            return time_first_step

        # Skip past the content to read the second time stamp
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
                        # IDL: sign(step_delta) * 1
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


def _jump_to_energy_step(
    state: DiagState,
    reader: FortranBinaryReader,
    run: int,
    jump_step: int,
) -> None:
    """Seek the reader to the given step position.

    Mirrors IDL jump_to_energy_step. Reads one step to measure
    the byte size, then seeks to ``jump_step * step_bytes``.

    Parameters
    ----------
    state : DiagState
    reader : open FortranBinaryReader on energy3d file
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

    # Measure step size by reading one time record + n_energies content records
    start_pos = reader.position
    reader.read_real_record(single=prec_single)  # time
    for _ in range(par.n_energies):
        reader.skip_record()
    step_bytes = reader.position - start_pos

    # Seek to target step
    jump_byte = step_bytes * jump_step
    reader.seek(jump_byte)


# ---------------------------------------------------------------------------
# Read one energy time step
# ---------------------------------------------------------------------------


def read_energy_step(
    state: DiagState,
    reader: FortranBinaryReader,
    run: int,
    energy_fields: list[MomData],
) -> float:
    """Read one time step of energy data from an open binary reader.

    Mirrors IDL read_energy_step. Reads time, then n_energies records.
    Stores into ``energy_fields[var]`` MomData based on the input data
    format (``par.in_data``). Applies ``energy_renorm``. Skips
    unrequested fields by seeking past them.

    Parameters
    ----------
    state : DiagState
    reader : open FortranBinaryReader on energy3d file
    run : run index
    energy_fields : list of MomData, one per energy variable

    Returns
    -------
    Physical time of this step, or NaN on failure.
    """
    par = state.par
    series = state.series
    prec_single = (
        par.prec_single[run]
        if par.prec_single is not None and run < len(par.prec_single)
        else False
    )

    if reader.eof:
        return float("nan")

    # Determine which variables are requested
    req = series.request_energy
    assert req is not None
    n_en = par.n_energies
    request_per_var = np.sum(req[:n_en, :], axis=1)  # shape (n_en,)

    # Content byte size per record (for seeking past unrequested fields)
    if par.in_data != "sykx":
        nkx = par.nkx0
        nky = par.nky0 - par.ky0_ind
        nz = par.nz0
    else:
        nkx = par.nkx0 // 2
        nky = par.ny0
        nz = par.nz0
    prec_bytes = 4 if prec_single else 8
    content_byte_size = prec_bytes * nkx * nky * nz + 8  # per record

    # Read time
    time_val = float(reader.read_real_record(single=prec_single)[0])
    time_val *= time_renorm(state)

    dtype_str = "f4" if prec_single else "f8"

    for energy_nr in range(n_en):
        if request_per_var[energy_nr] >= 1:
            print(
                f"    reading {content_byte_size / 1048576.0:.2f} MB from energy "
                f"file (energy time: {rm0es(time_val)})"
            )

            content_raw = reader.read_record(dtype_str)

            # Reshape: Fortran column-major order
            if par.in_data == "sykx":
                content = content_raw.reshape((nky, nkx, nz), order="F")
            else:
                content = content_raw.reshape((nkx, nky, nz), order="F")

            # Apply kpar filter if configured
            if state.cfg.kpar_filter >= 0:
                if state.cfg.kpar_filter < par.nz0 // 2 and par.nz0 > 1:
                    content = _apply_kpar_filter_real(content, state.cfg.kpar_filter)

            renorm = energy_renorm(state, energy_nr)
            md = energy_fields[energy_nr]

            if par.in_data == "sxky":
                # Data is already in (sx, ky) space
                if md.sxky is None:
                    md.sxky = np.zeros(
                        (par.nkx0, par.nky0, par.nz0), dtype=content.dtype
                    )
                if par.ky0_ind > 0:
                    md.sxky[:, : par.ky0_ind, :] = 0
                md.sxky[:, par.ky0_ind :, :] = content * renorm

            elif par.in_data == "sykx":
                # Data is in (sy, kx) space -> transpose to (kx, sy)
                if md.kxsy is None:
                    md.kxsy = np.zeros((par.nkx0, nky, par.nz0), dtype=content.dtype)
                for iz in range(par.nz0):
                    md.kxsy[:nkx, :, iz] = content[:, :, iz].T * renorm
                    if par.nkx0 > nkx:
                        md.kxsy[nkx:, :, iz] = 0.0

            else:
                # Default: data is in (kx, ky) space
                if md.kxky is None:
                    md.kxky = np.zeros(
                        (par.nkx0, par.nky0 - par.ky0_ind, par.nz0),
                        dtype=content.dtype,
                    )
                if par.ky0_ind > 0:
                    if md.kxky.shape[1] >= par.nky0:
                        md.kxky[:, : par.ky0_ind, :] = 0
                        md.kxky[:, par.ky0_ind :, :] = content * renorm
                    else:
                        md.kxky[:] = content * renorm
                else:
                    md.kxky[:] = content * renorm

        else:
            # Skip this record (seek past it)
            reader.skip_record()

    return time_val


def _apply_kpar_filter_real(data: np.ndarray, kpar_filter: int) -> np.ndarray:
    """Apply k-parallel filter to 3D real data (last axis is z)."""
    nz = data.shape[-1]
    data_kpar = np.fft.fft(data, axis=-1)

    if kpar_filter == 0:
        data_kpar[..., 1:] = 0
    else:
        neg_kpar = nz - kpar_filter
        data_kpar[..., :kpar_filter] = 0
        data_kpar[..., kpar_filter + 1 : neg_kpar] = 0
        if kpar_filter != 1:
            data_kpar[..., neg_kpar + 1 :] = 0

    return np.fft.ifft(data_kpar, axis=-1).real


# ---------------------------------------------------------------------------
# ASCII energy terms (eterms)
# ---------------------------------------------------------------------------


def read_eterms(
    state: DiagState,
    run: int,
    get_steps: bool = False,
) -> tuple[np.ndarray, np.ndarray, int] | int:
    """Read the ASCII energy_XXX file for one run.

    Mirrors IDL read_eterms. The file has 14 (or 13+1) header lines
    followed by whitespace-delimited data rows. The first column is
    time; remaining columns are energy terms.

    Parameters
    ----------
    state : DiagState
    run : run index
    get_steps : if True, return only the number of data rows

    Returns
    -------
    If ``get_steps`` is True: number of steps (int).
    Otherwise: (time_array, data_array, n_en) tuple where
        time_array has shape (n_steps,) and data_array has
        shape (n_steps, n_en - 1).
    """
    eterms_file_result = get_file_path("energy", state, run=[run])
    eterms_file = (
        eterms_file_result
        if isinstance(eterms_file_result, FilePath)
        else eterms_file_result[0]
    )
    if not eterms_file.exist:
        print(f"{eterms_file.path} does not exist, skipping eterms")
        if get_steps:
            return 0
        return np.array([]), np.array([]), 0

    filepath = Path(eterms_file.path[0])
    if not filepath.exists():
        print(f"{filepath} does not exist, skipping eterms")
        if get_steps:
            return 0
        return np.array([]), np.array([]), 0

    with open(filepath) as f:
        lines = f.readlines()

    n_lines = len(lines)
    if n_lines <= 14:
        print(f"{filepath} has wrong format, skipping eterms")
        if get_steps:
            return 0
        return np.array([]), np.array([]), 0

    # Determine header size: 14 header lines, check if 14th line
    # starts with " #  14" indicating an extra header line
    header_14th = lines[13].strip()
    if header_14th.startswith("#  14") or header_14th.startswith("# 14"):
        n_en = 14
        header_lines = 15  # 14 header + 1 extra
    else:
        n_en = 13
        header_lines = 14

    n_steps = n_lines - header_lines
    if n_steps <= 0:
        if get_steps:
            return 0
        return np.array([]), np.array([]), 0

    if get_steps:
        return n_steps

    # Parse data lines
    data_lines = lines[header_lines:]
    rawdata = np.zeros((n_steps, n_en))
    for i, line in enumerate(data_lines):
        vals = line.split()
        n_vals = min(len(vals), n_en)
        for j in range(n_vals):
            try:
                rawdata[i, j] = float(vals[j])
            except (ValueError, IndexError):
                pass

    time_arr = rawdata[:, 0]
    data_arr = rawdata[:, 1:]

    return time_arr, data_arr, n_en


def get_eterms_data(state: DiagState) -> None:
    """Aggregate eterms data across all runs.

    Mirrors IDL get_eterms_data. Reads each run's ASCII energy file
    and concatenates results into ``state.eterms`` and
    ``state.eterms_time``.

    Parameters
    ----------
    state : DiagState
    """
    series = state.series
    n_runs = series.n_runs

    # Count steps per run
    n_steps_all = np.zeros(n_runs, dtype=int)
    n_en_global = 0
    for run in range(n_runs):
        result = read_eterms(state, run, get_steps=True)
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

    # First pass to determine n_en
    for run in range(n_runs):
        if n_steps_all[run] > 0:
            result = read_eterms(state, run)
            if isinstance(result, tuple) and len(result) == 3:
                _, _, n_en_global = result
                break

    if n_en_global == 0:
        return

    eterms_time = np.zeros(n_steps_tot)
    eterms = np.zeros((n_steps_tot, n_en_global))

    for run in range(n_runs):
        if n_steps_all[run] == 0:
            continue
        result = read_eterms(state, run)
        if not isinstance(result, tuple) or len(result) != 3:
            continue
        time_arr, data_arr, n_en = result
        if time_arr.size == 0:
            continue

        s = start_step[run]
        e = s + len(time_arr)
        eterms_time[s:e] = time_arr
        # data_arr has shape (n_steps, n_en - 1); store in eterms
        cols = min(data_arr.shape[1], n_en_global)
        eterms[s:e, :cols] = data_arr[:, :cols]

    state.eterms_time = eterms_time
    state.eterms = eterms


# ---------------------------------------------------------------------------
# Main energy loop
# ---------------------------------------------------------------------------


def energy_loop(
    state: DiagState,
    plugins: list[DiagnosticPlugin],
) -> None:
    """Execute the energy data loop.

    Mirrors IDL energy_loop. If no 3D energy data is requested and
    eterms are not requested, defaults to requesting sxsy for all
    variables. Reads ASCII eterms if requested. Then iterates over
    runs, opening energy3d binary files, binary-searching for the
    start step, reading steps within the time range, and calling
    diagnostic plugins at each step.

    Parameters
    ----------
    state : DiagState
    plugins : list of DiagnosticPlugin instances
    """
    from hygene.gene_reader.lib.data_loop import call_diags

    par = state.par
    series = state.series
    req = series.request_energy

    if req is None:
        req = np.zeros((6, 4), dtype=int)
        series.request_energy = req

    # Default: if nothing requested, request sxsy for all variables
    if np.sum(req) == 0 and not series.request_eterms:
        req[:, 3] = 1  # request sxsy for all 6 energy variables

    # Read eterms if requested
    if series.request_eterms:
        get_eterms_data(state)

    # Check if any 3D energy data is requested
    n_en = par.n_energies
    request_energy_total = np.sum(req[:n_en, :])

    if request_energy_total > 0:
        file_energy_result = get_file_path("energy3d", state)
        file_energy = (
            file_energy_result
            if isinstance(file_energy_result, FilePath)
            else file_energy_result[0]
        )

        if not file_energy.exist:
            print("Skipping energy loop due to missing energy file(s)")
            return

        last_time = -1e20

        if state.sparsefac > 1:
            print(
                f"Sparse energy loop: reading only every "
                f"{append_th(state.sparsefac)} step"
            )

        jump_step = 0
        energy_fields: list[MomData] = []
        energy_step_byte_size: int = 0

        for run in range(series.n_runs):
            if state.abort_requested.is_set():
                print("loop aborted by user")
                break

            run_labels = series.run_labels.split(",") if series.run_labels else []
            run_label = run_labels[run] if run < len(run_labels) else str(run)

            (
                par.prec_single[run]
                if par.prec_single is not None and run < len(par.prec_single)
                else False
            )

            # Create energy data structures (recreate on precision change)
            prec_change = run == 0 or (
                par.prec_single is not None
                and len(par.prec_single) > run
                and par.prec_single[run] != par.prec_single[run - 1]
            )

            if prec_change:
                energy_fields = _create_energy_struct(state, run)

                # Compute step byte size for sparse skipping
                energy_step_byte_size = _get_step_byte_size(state, run)

            # Open binary file
            filepath = (
                file_energy.path[run]
                if run < len(file_energy.path)
                else file_energy.path[0]
            )
            reader = FortranBinaryReader(filepath, swap_endian=series.swap_endian)
            try:
                reader.open()
            except Exception:
                print(f"{filepath} does not exist")
                return
            print(f"reading {filepath}")

            jump_step = int(get_energy_time(state, run))
            if jump_step < 0:
                end_loop = True
                print(f"omitting run {run_label}")
            else:
                _jump_to_energy_step(state, reader, run, jump_step)
                if jump_step > 0:
                    print(f"- starting energy loop at step {rm0es(jump_step)} -")
                else:
                    print("- starting energy loop -")
                end_loop = False

            # Determine start time of the next run for overlap detection
            if run < series.n_runs - 1:
                start_next = get_energy_time(state, run + 1, first=True)
            else:
                start_next = 2.0 * abs(state.end_t)

            sparse_count = 0

            # --- start energy loop ---
            while not end_loop:
                if state.abort_requested.is_set():
                    print("loop aborted by user")
                    break

                if sparse_count % state.sparsefac == 0:
                    energy_time = read_energy_step(state, reader, run, energy_fields)
                else:
                    # Skip this step by seeking past it
                    if not reader.eof:
                        current_pos = reader.position
                        reader.seek(current_pos + energy_step_byte_size)
                    energy_time = state.energy_time  # keep previous

                if math.isnan(energy_time):
                    end_loop = True
                    break

                if last_time < energy_time:
                    if energy_time > state.end_t + 1e-5:
                        end_loop = True
                    elif energy_time > start_next:
                        print("overlapping time windows; continuing with follow-up")
                        end_loop = True
                    elif energy_time >= state.start_t - 1e-5:
                        if sparse_count % state.sparsefac == 0:
                            sparse_count = 0

                            last_time = energy_time
                            series.step_count += 1
                            if state.progress_callback is not None:
                                state.progress_callback(series.step_count, 0, "")
                            state.energy_time = energy_time
                            print(f"  time: {rm0es(energy_time)}")

                            calc_energy_ffts(state, energy_fields)

                            # Expose current energy fields to plugins
                            state._energy_fields = energy_fields
                            call_diags(plugins, "loop")

                # Check if reader has reached EOF
                if reader.eof:
                    end_loop = True

                sparse_count += 1

            reader.close()

        # Cleanup
        state._energy_fields = None

        if jump_step >= 0:
            print("- finished energy loop -")

    elif series.request_eterms:
        # Only eterms requested, no 3D data loop needed
        series.step_count = 1


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _create_energy_struct(
    state: DiagState,
    run: int,
) -> list[MomData]:
    """Create MomData structures for each energy variable.

    Parameters
    ----------
    state : DiagState
    run : run index (for precision determination)

    Returns
    -------
    List of 6 MomData objects, one per energy variable.
    """
    par = state.par
    prec_single = (
        par.prec_single[run]
        if par.prec_single is not None and run < len(par.prec_single)
        else False
    )

    dtype = np.float32 if prec_single else np.float64

    if par.in_data != "sykx":
        nkx = par.nkx0
        nky = par.nky0 - par.ky0_ind
    else:
        nkx = par.nkx0 // 2
        nky = par.ny0
    nz = par.nz0

    req = state.series.request_energy
    assert req is not None
    n_en = par.n_energies
    fields: list[MomData] = []

    for var in range(n_en):
        md = MomData()
        # Allocate arrays for requested representations
        if req[var, 0]:
            md.kxky = np.zeros((nkx, nky, nz), dtype=dtype)
        if req[var, 1]:
            md.sxky = np.zeros((par.nkx0, par.nky0, nz), dtype=dtype)
        if req[var, 2]:
            md.kxsy = np.zeros((par.nkx0, par.ny0, nz), dtype=dtype)
        if req[var, 3]:
            md.sxsy = np.zeros((par.nkx0, par.ny0, nz), dtype=dtype)
        fields.append(md)

    return fields
