"""Standalone field amplitude spectra diagnostic for GENE.

Computes |phi|², and optionally |Apar|², |Bpar|² decomposed by kx, ky wavenumber, with
Jacobian-weighted z-averaging. All values in GENE code units. Fields are not species-
dependent.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from hygene.gene_reader.core.geometry import read_geometry
from hygene.gene_reader.core.normalization import set_reference_values
from hygene.gene_reader.core.parameters import read_par
from hygene.gene_reader.core.state import DiagState
from hygene.gene_reader.io.file_path import FilePath, get_file_path
from hygene.gene_reader.lib.mom_lib import (
    MomStruct,
    calc_mom_ffts,
    fft_format,
    get_mom_time,
    read_mom_step_binary,
    read_mom_step_h5,
)
from hygene.gene_reader.plugins.spectra import (
    _calc_kx_amplitude,
    _calc_kxy_amplitude,
    _calc_ky_amplitude,
)
from hygene.gene_reader.standalone.fluxspectra import _detect_runs, _set_series_grids

# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------


@dataclass
class FieldSpectraStep:
    """Field amplitude spectra at a single time step."""

    time: float
    available_fields: list[str]
    spectra_kx: dict[str, np.ndarray] = field(default_factory=dict)
    spectra_ky: dict[str, np.ndarray] = field(default_factory=dict)
    spectra_kxy: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass
class FieldSpectraResult:
    """Output of compute_field_spectra."""

    ky: np.ndarray
    kx: np.ndarray
    available_fields: list[str]
    steps: list[FieldSpectraStep]


# ---------------------------------------------------------------------------
# Single-step computation
# ---------------------------------------------------------------------------


def _compute_step_spectra(
    state: DiagState,
    mom: MomStruct,
    field_indices: dict[str, int],
) -> FieldSpectraStep:
    """Compute field amplitude spectra for one time step.

    Fields use species index 0 in MomStruct since they are not species-dependent.
    """
    par = state.par
    series = state.series
    geom = series.geom
    nkxpos = max(par.nkx0 // 2, 1)

    jac = geom.jac_norm if geom is not None else None
    local = par.x_local and par.y_local
    zslice = slice(None)
    nzind = par.nz0

    spec_kx: dict[str, np.ndarray] = {}
    spec_ky: dict[str, np.ndarray] = {}
    spec_kxy: dict[str, np.ndarray] = {}

    for field_name, var_idx in field_indices.items():
        # Fields are stored at species index 0
        data = mom.kxky.get((0, var_idx))
        if data is None:
            spec_kx[field_name] = np.zeros(nkxpos)
            spec_ky[field_name] = np.zeros(par.nky0)
            spec_kxy[field_name] = np.zeros((nkxpos, par.nky0))
            continue

        spec_kx[field_name] = _calc_kx_amplitude(
            data,
            par,
            ky_sel=-1,
            zslice=zslice,
            nzind=nzind,
            nkxpos=nkxpos,
            jac=jac,
            local=local,
        )
        spec_ky[field_name] = _calc_ky_amplitude(
            data,
            par,
            kx_sel=-1,
            zslice=zslice,
            nzind=nzind,
            jac=jac,
            local=local,
        )
        spec_kxy[field_name] = _calc_kxy_amplitude(
            data,
            par,
            zslice=zslice,
            nzind=nzind,
            nkxpos=nkxpos,
            jac=jac,
            local=local,
        )

    return FieldSpectraStep(
        time=state.mom_time,
        available_fields=list(field_indices.keys()),
        spectra_kx=spec_kx,
        spectra_ky=spec_ky,
        spectra_kxy=spec_kxy,
    )


# ---------------------------------------------------------------------------
# Data loops
# ---------------------------------------------------------------------------


def _run_data_loop(
    state: DiagState,
    field_indices: dict[str, int],
) -> list[FieldSpectraStep]:
    """Iterate over time steps, collect per-step field spectra."""
    par = state.par
    series = state.series
    req = series.request_mom

    if req is None or np.sum(req) == 0:
        raise RuntimeError("No field/moment data requested")

    spec_select = state.spec_select or list(range(par.n_spec))

    file_field = get_file_path("field", state)
    mom_names = [
        f"mom_{state.species[s].name}" for s in spec_select if s < len(state.species)
    ]
    file_mom = get_file_path(mom_names, state) if mom_names else []

    req_field = int(np.sum(req[: par.n_fields, :]))
    req_mom = int(np.sum(req[par.n_fields : par.n_fields + par.n_moms, :]))

    all_steps: list[FieldSpectraStep] = []

    for run in range(series.n_runs):
        mom_struct = MomStruct(state, req)
        state.mom_struct = mom_struct

        if par.write_h5:
            _loop_h5(
                state,
                mom_struct,
                run,
                file_field,
                file_mom,
                req_field=req_field,
                req_mom=req_mom,
                field_indices=field_indices,
                all_steps=all_steps,
            )
        else:
            _loop_binary(
                state,
                mom_struct,
                run,
                file_field,
                file_mom,
                req_field=req_field,
                req_mom=req_mom,
                field_indices=field_indices,
                all_steps=all_steps,
            )

        mom_struct.clear()
        state.mom_struct = None

    return all_steps


def _loop_binary(
    state: DiagState,
    mom_struct: MomStruct,
    run: int,
    file_field: Any,
    file_mom: Any,
    *,
    req_field: int,
    req_mom: int,
    field_indices: dict[str, int],
    all_steps: list[FieldSpectraStep],
) -> None:
    """Binary-file data loop for one run."""
    from hygene.gene_reader.io.binary_reader import FortranBinaryReader

    par = state.par
    series = state.series
    spec_select = state.spec_select or list(range(par.n_spec))

    prec_single = (
        par.prec_single[run]
        if par.prec_single is not None and run < len(par.prec_single)
        else False
    )
    prec_bytes = 4 if prec_single else 8
    complex_bytes = 2 * prec_bytes
    nkx = par.nkx0
    nky_file = par.nky0 - par.ky0_ind
    nz = par.nz0
    entry_bytes = complex_bytes * nkx * nky_file * nz + 8
    time_record_bytes = prec_bytes + 2 * 4
    field_step_bytes = time_record_bytes + entry_bytes * par.n_fields
    mom_step_bytes = time_record_bytes + entry_bytes * par.n_moms

    field_reader = None
    field_file_size = 0
    if req_field and file_field.exist:
        path = (
            file_field.path[run] if run < len(file_field.path) else file_field.path[0]
        )
        field_file_size = Path(path).stat().st_size
        field_reader = FortranBinaryReader(path, swap_endian=series.swap_endian)
        field_reader.open()

    mom_readers: list[FortranBinaryReader | None] = [None] * len(spec_select)
    mom_file_sizes: list[int] = [0] * len(spec_select)
    if req_mom:
        file_mom_list = file_mom if isinstance(file_mom, list) else [file_mom]
        for j, fp in enumerate(file_mom_list):
            if fp.exist:
                path = fp.path[run] if run < len(fp.path) else fp.path[0]
                mom_file_sizes[j] = Path(path).stat().st_size
                reader = FortranBinaryReader(path, swap_endian=series.swap_endian)
                reader.open()
                mom_readers[j] = reader

    jump_step = int(get_mom_time(state, run))
    if jump_step < 0:
        _close_readers(field_reader, mom_readers)
        return

    sparse = state.sparsefac
    effective_start = jump_step + (sparse - 1) if sparse > 1 else jump_step
    if effective_start > 0:
        _skip_to_step_binary(field_reader, mom_readers, effective_start, state, run)

    last_time = -1e20

    while True:
        if field_reader is not None and field_reader.position >= field_file_size:
            break
        if req_mom and all(
            r is None or r.position >= mom_file_sizes[j]
            for j, r in enumerate(mom_readers)
        ):
            break

        mom_time = read_mom_step_binary(
            state, mom_struct, run, field_reader, mom_readers
        )
        if math.isnan(mom_time):
            break

        if last_time < mom_time:
            if mom_time > state.end_t * (1.0 + 1e-7):
                break
            if mom_time >= state.start_t * (1.0 - 1e-7):
                state.mom_time = mom_time
                last_time = mom_time
                calc_mom_ffts(state, mom_struct, run)

                step = _compute_step_spectra(state, mom_struct, field_indices)
                all_steps.append(step)

                if sparse > 1:
                    skip = sparse - 1
                    if field_reader is not None:
                        field_reader.seek(skip * field_step_bytes, 1)
                    for r in mom_readers:
                        if r is not None:
                            r.seek(skip * mom_step_bytes, 1)

    _close_readers(field_reader, mom_readers)


def _loop_h5(
    state: DiagState,
    mom_struct: MomStruct,
    run: int,
    file_field: Any,
    file_mom: Any,
    *,
    req_field: int,
    req_mom: int,
    field_indices: dict[str, int],
    all_steps: list[FieldSpectraStep],
) -> None:
    """HDF5 data loop for one run."""
    import h5py

    par = state.par
    series = state.series
    spec_select = state.spec_select or list(range(par.n_spec))

    field_h5 = None
    if req_field and file_field.exist:
        path = (
            file_field.path[run] if run < len(file_field.path) else file_field.path[0]
        )
        if h5py.is_hdf5(path):
            field_h5 = h5py.File(path, "r")

    mom_h5_files: list[Any] = [None] * len(spec_select)
    if req_mom:
        file_mom_list = file_mom if isinstance(file_mom, list) else [file_mom]
        for j, fp in enumerate(file_mom_list):
            if fp.exist:
                path = fp.path[run] if run < len(fp.path) else fp.path[0]
                if h5py.is_hdf5(path):
                    mom_h5_files[j] = h5py.File(path, "r")

    jump_step = int(get_mom_time(state, run))
    if jump_step < 0:
        _close_h5(field_h5, mom_h5_files)
        return

    n_steps_total = int(get_mom_time(state, run, get_n_steps=True))
    series.h5_count_field = jump_step
    series.h5_count_mom = jump_step

    sparse = state.sparsefac
    loop_step = jump_step + (sparse - 1) if sparse > 1 else jump_step
    last_time = -1e20

    while loop_step < n_steps_total:
        series.h5_count_field = loop_step
        series.h5_count_mom = loop_step

        mom_time = read_mom_step_h5(state, mom_struct, run, field_h5, mom_h5_files)
        if math.isnan(mom_time):
            break

        if last_time < mom_time:
            if mom_time > state.end_t * (1.0 + 1e-7):
                break
            if mom_time >= state.start_t * (1.0 - 1e-7):
                state.mom_time = mom_time
                last_time = mom_time
                calc_mom_ffts(state, mom_struct, run)

                step = _compute_step_spectra(state, mom_struct, field_indices)
                all_steps.append(step)

        loop_step += sparse

    _close_h5(field_h5, mom_h5_files)


# ---------------------------------------------------------------------------
# File handling helpers
# ---------------------------------------------------------------------------


def _skip_to_step_binary(
    field_reader: Any,
    mom_readers: list[Any],
    step: int,
    state: DiagState,
    run: int,
) -> None:
    par = state.par
    prec_single = (
        par.prec_single[run]
        if par.prec_single is not None and run < len(par.prec_single)
        else False
    )
    prec_bytes = 4 if prec_single else 8
    complex_bytes = 2 * prec_bytes
    nkx = par.nkx0
    nky_file = par.nky0 - par.ky0_ind
    nz = par.nz0

    if field_reader is not None:
        entry_bytes = complex_bytes * nkx * nky_file * nz + 8
        time_bytes = prec_bytes + 8
        step_bytes = time_bytes + entry_bytes * par.n_fields
        field_reader._file.seek(step * step_bytes)

    for reader in mom_readers:
        if reader is not None:
            entry_bytes = complex_bytes * nkx * nky_file * nz + 8
            time_bytes = prec_bytes + 8
            step_bytes = time_bytes + entry_bytes * par.n_moms
            reader._file.seek(step * step_bytes)


def _close_readers(field_reader: Any, mom_readers: list[Any]) -> None:
    if field_reader is not None:
        field_reader.close()
    for r in mom_readers:
        if r is not None:
            r.close()


def _close_h5(field_h5: Any, mom_h5_files: list[Any]) -> None:
    if field_h5 is not None:
        field_h5.close()
    for f in mom_h5_files:
        if f is not None:
            f.close()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def compute_field_spectra(
    data_path: str | Path,
    *,
    start_t: float = 0.0,
    end_t: float = 1e10,
    sparsefac: int = 1,
) -> FieldSpectraResult:
    """Compute per-time-step field amplitude spectra from a GENE run directory.

    For each time step, computes |phi|² and optionally |Apar|², |Bpar|²
    decomposed by kx, ky, and (kx, ky) wavenumber. All values are in GENE
    code units with Jacobian-weighted z-averaging.

    Apar is included if the simulation is electromagnetic (n_fields > 1 and
    beta > 1e-5). Bpar is included if n_fields > 2.

    Args:
        data_path: Path to GENE output directory.
        start_t: Start of time window (code units a/c_s).
        end_t: End of time window (code units a/c_s).
        sparsefac: Only process every Nth time step.
    """
    data_path = str(Path(data_path).resolve())
    if not data_path.endswith("/"):
        data_path += "/"

    state = DiagState()
    state.data_path = data_path
    state.start_t = start_t
    state.end_t = end_t
    state.sparsefac = sparsefac

    run_labels = _detect_runs(data_path)
    state.series.run_labels = ",".join(run_labels)
    state.series.n_runs = len(run_labels)

    fp_result_raw = get_file_path("parameters", state, set_fmt=True)
    fp_result = (
        fp_result_raw if isinstance(fp_result_raw, FilePath) else fp_result_raw[0]
    )
    if not fp_result.exist:
        raise FileNotFoundError(f"No GENE parameter file found in {data_path}")

    read_par(state, fp_result.path)

    # Fields are not species-dependent, but we still need species selection
    # for the mom file readers (which are per-species)
    state.spec_select = list(range(state.par.n_spec))
    state.n_spec_sel = state.par.n_spec

    set_reference_values(state)
    _set_series_grids(state)
    read_geometry(state)

    par = state.par
    nf = par.n_fields
    with_em = nf > 1 and par.beta > 1e-5

    # Determine which fields are available
    field_indices: dict[str, int] = {"phi": 0}
    if with_em:
        field_indices["Apar"] = 1
    if nf > 2:
        field_indices["Bpar"] = 2

    available_fields = list(field_indices.keys())

    # Request field variables in kxky format
    vars_needed = list(field_indices.values())
    fft_format(state, kxky=vars_needed)

    steps = _run_data_loop(state, field_indices)

    # Build wavenumber grids
    series = state.series
    nkxpos = max(par.nkx0 // 2, 1)
    kxind = (
        2.0 * np.pi * np.arange(nkxpos) / series.lx
        if series.lx > 0
        else np.arange(nkxpos, dtype=float)
    )
    kyind = series.ky if series.ky is not None else np.arange(par.nky0, dtype=float)

    return FieldSpectraResult(
        ky=kyind,
        kx=kxind,
        available_fields=available_fields,
        steps=steps,
    )
