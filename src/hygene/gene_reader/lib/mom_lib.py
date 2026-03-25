"""Momentum/field data loop library.

Transpiled from IDL mom_lib.pro. Contains functions for reading, transforming, and
processing GENE field and moment data.

The mom loop iterates over time steps in the field/mom binary or HDF5 files, applies
FFTs, computes derived variables, and calls diagnostic plugins at each step.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from hygene.gene_reader.core.state import DiagState
from hygene.gene_reader.io.binary_reader import FortranBinaryReader
from hygene.gene_reader.io.file_path import FilePath, get_file_path
from hygene.gene_reader.lib.nrg_lib import time_renorm
from hygene.gene_reader.lib.tools import rm0es

# ---------------------------------------------------------------------------
# Renormalization
# ---------------------------------------------------------------------------


def mom_renorm(state: DiagState, var: int, Lref: float | None = None) -> float:
    """Renormalization factor for field/moment quantity *var*.

    Mirrors IDL mom_renorm. Variable indices:
      0 = phi, 1 = Apar, 2 = Bpar
      n_fields + 0 = n, +1 = Tpar, +2 = Tperp, +3 = qpar,
      +4 = qperp, +5 = upar, +6 = densI1, +7 = TparI1, +8 = TperpI1

    Parameters
    ----------
    state : DiagState
    var : variable index
    Lref : override reference length (default: series.Lref)

    Returns
    -------
    Multiplicative factor for renormalization.
    """
    s = state.series
    par = state.par

    if Lref is None:
        Lref = s.Lref

    # Handle trapped particle diagnostics remapping
    if par.diag_trap_levels > 0:
        if par.n_fields <= var < 100:
            var = ((var - par.n_fields) % (par.n_moms // 3)) + par.n_fields

    rho_ref = math.sqrt(s.mref * s.Tref / s.Qref) / s.Bref
    c_ref = math.sqrt(s.Tref * s.Qref / s.mref)
    p_ref = s.nref * s.Tref * s.Qref

    nf = par.n_fields

    # Special derived variables
    if var == 199:
        return s.nref * s.Qref  # sum_j q_j n_j
    if var == 104:
        return s.nref / Lref  # -d/dx n_1
    if var == 103:
        return s.Tref / Lref  # -d/dx T_1
    if var == 102:
        return s.Tref * (s.Qref / s.Qref) / (rho_ref * Lref)  # d^2/dx^2 phi
    if var == 101:
        return p_ref * rho_ref / Lref  # p_j0
    if var == 100:
        return s.Tref * rho_ref / Lref  # T_tot

    # Moment variables (above n_fields)
    if var == nf + 8:
        return (p_ref * c_ref**2 / s.Bref) * rho_ref / Lref  # TperpI1
    if var == nf + 7:
        return (p_ref * c_ref**2 / s.Bref) * rho_ref / Lref  # TparI1
    if var == nf + 6:
        return (p_ref / s.Bref) * rho_ref / Lref  # densI1
    if var == nf + 5:
        factor = c_ref * rho_ref / Lref
        return (
            factor
            if par.norm08
            else factor / math.sqrt(par.ehat)
            if par.ehat > 0
            else factor
        )  # upar
    if var == nf + 4:
        factor = p_ref * c_ref * rho_ref / Lref
        return (
            factor
            if par.norm08
            else factor / math.sqrt(par.ehat)
            if par.ehat > 0
            else factor
        )  # qperp
    if var == nf + 3:
        factor = p_ref * c_ref * rho_ref / Lref
        return (
            factor
            if par.norm08
            else factor / math.sqrt(par.ehat)
            if par.ehat > 0
            else factor
        )  # qpar
    if var == nf + 2:
        return s.Tref * rho_ref / Lref  # Tperp
    if var == nf + 1:
        return s.Tref * rho_ref / Lref  # Tpar
    if var == nf:
        return s.nref * rho_ref / Lref  # n

    # Field variables
    if var == 2:
        return s.Bref * rho_ref / Lref  # Bpar
    if var == 1:
        factor = s.Bref * rho_ref**2 / Lref
        if par.norm08:
            return factor
        return (
            0.5 * par.beta * math.sqrt(par.ehat) * factor if par.ehat > 0 else factor
        )  # Apar
    if var == 0:
        return s.Tref * (s.Qref / s.Qref) * rho_ref / Lref  # phi

    raise ValueError(f"error in mom_renorm (var {var} not found)")


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


class MomStruct:
    """Managed storage for field/moment data in multiple representations.

    Replaces the IDL mom array of {kxky, kxsy, sxky, sxsy} pointer structs.
    For each species and variable, stores 3D complex arrays in up to 4
    representations (Fourier/real space in x and y).

    Attributes
    ----------
    n_species : number of species
    n_vars : total number of variables (fields + moments)
    kxky, sxky, kxsy, sxsy : dicts mapping (species, var) to 3D arrays
    """

    def __init__(
        self,
        state: DiagState,
        request_mom: np.ndarray,
    ):
        par = state.par
        self.n_species = state.n_spec_sel
        self.n_vars = 200  # max variable index

        nkx = par.nkx0
        # par.nky0 already includes ky0_ind (added in read_par post-processing),
        # so it matches the storage dimension needed: indices 0..nky0-1 where
        # 0..ky0_ind-1 are dummy (zeroed) and ky0_ind..nky0-1 hold actual data.
        nky = par.nky0
        nz = par.nz0

        self.kxky: dict[tuple[int, int], np.ndarray] = {}
        self.sxky: dict[tuple[int, int], np.ndarray] = {}
        self.kxsy: dict[tuple[int, int], np.ndarray] = {}
        self.sxsy: dict[tuple[int, int], np.ndarray] = {}

        # Determine file-level source format. The file reader always stores
        # into this representation; other representations are derived via FFT.
        in_data = getattr(par, "in_data", "kxky")

        for sp in range(self.n_species):
            for var in range(self.n_vars):
                if var < request_mom.shape[0] and np.any(request_mom[var, :]):
                    # Always allocate the source format so the reader can store data
                    if in_data in ("kxky", "") or request_mom[var, 0]:
                        self.kxky[(sp, var)] = np.zeros((nkx, nky, nz), dtype=complex)
                    if in_data == "sxky" or request_mom[var, 1]:
                        self.sxky[(sp, var)] = np.zeros((nkx, nky, nz), dtype=complex)
                    if in_data == "sykx":
                        # Source format: reader stores (nkx0//2, ny0, nz)
                        ny_src = getattr(par, "ny0", 2 * nky)
                        self.kxsy[(sp, var)] = np.zeros(
                            (nkx // 2, ny_src, nz), dtype=complex
                        )
                    elif request_mom[var, 2]:
                        # Derived from kxky: Hermitian-padded ky
                        nsx = nkx // 2 + 1
                        self.kxsy[(sp, var)] = np.zeros(
                            (nsx, 2 * nky, nz), dtype=complex
                        )
                    # sxsy has doubled y-dimension from Hermitian padding
                    if request_mom[var, 3]:
                        self.sxsy[(sp, var)] = np.zeros(
                            (nkx, 2 * nky, nz), dtype=complex
                        )

    def clear(self) -> None:
        """Free all data arrays."""
        self.kxky.clear()
        self.sxky.clear()
        self.kxsy.clear()
        self.sxsy.clear()


# ---------------------------------------------------------------------------
# FFT request and computation
# ---------------------------------------------------------------------------


def fft_format(
    state: DiagState,
    kxky: list[int] | None = None,
    sxky: list[int] | None = None,
    kxsy: list[int] | None = None,
    sxsy: list[int] | None = None,
    doppler_freq: float | None = None,
) -> None:
    """Register which data representations are needed.

    Mirrors IDL fft_format. Called by diagnostic init() to request
    that certain fields/moments be read and transformed.

    Parameters
    ----------
    state : DiagState
    kxky : list of var indices needed in (kx, ky) Fourier space
    sxky : list of var indices needed in (x, ky) mixed space
    kxsy : list of var indices needed in (kx, y) mixed space
    sxsy : list of var indices needed in (x, y) real space
    doppler_freq : optional Doppler correction frequency
    """
    req = state.series.request_mom
    if req is None:
        req = np.zeros((200, 4), dtype=int)
        state.series.request_mom = req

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

    # Resolve dependencies of derived variables
    _resolve_derived_vars_deps(state)

    if doppler_freq is not None:
        print(
            f"Info: Doppler correction is activated; "
            f"omega_doppler = {rm0es(doppler_freq)}"
        )
        print(f"initial ExB_stime = {state.par.ExB_stime}")
        state.series.doppler_corr_mom = doppler_freq
    else:
        state.series.doppler_corr_mom = 0.0


def calc_mom_ffts(
    state: DiagState,
    mom_struct: MomStruct,
    run: int,
) -> None:
    """Compute FFTs for all requested representations.

    Mirrors IDL calc_mom_ffts / calc_ffts_3darr. Transforms data between
    kxky, sxky, kxsy, sxsy representations as requested.

    For local runs (in_data='kxky'): kxky is the source, FFT to others.
    For global runs (in_data='sxky'): sxky is the source, FFT to others.
    For sykx runs (in_data='sykx'): kxsy is the source, FFT to others.

    Parameters
    ----------
    state : DiagState
    mom_struct : MomStruct holding the data
    run : current run index
    """
    par = state.par
    req = state.series.request_mom
    assert req is not None

    if par.in_data == "sxky":
        _calc_ffts_from_sxky(par, req, mom_struct)
    elif par.in_data == "sykx":
        _calc_ffts_from_kxsy(par, req, mom_struct)
    else:
        _calc_ffts_from_kxky(par, req, mom_struct)


def _calc_ffts_from_kxky(par: Any, req: np.ndarray, mom_struct: MomStruct) -> None:
    """FFT transforms starting from kxky (local runs).

    Mirrors IDL calc_ffts_3darr for the xy_local (kxky) case. For sxsy and kxsy, ky-
    modes are extended from nky0 to 2*nky0 via Hermitian symmetry f(-ky) = conj(f(ky))
    before the inverse FFT, giving a real-space y grid of 2*nky0 points.
    """
    nky = par.nky0
    nkx0o2 = par.nkx0 // 2

    for sp in range(mom_struct.n_species):
        for var in range(req.shape[0]):
            key = (sp, var)
            if key not in mom_struct.kxky:
                continue

            kxky_data = mom_struct.kxky[key]

            # sxky: IFFT along kx -> x (no ky padding needed)
            if req[var, 1]:
                if key not in mom_struct.sxky:
                    mom_struct.sxky[key] = np.zeros_like(kxky_data)
                mom_struct.sxky[key] = (
                    np.fft.ifft(kxky_data, axis=0) * kxky_data.shape[0]
                )

            # kxsy: Hermitian-pad ky to 2*nky0, then IFFT along ky
            # IDL: temp_data(nkx0/2+1, 2*nky0, nz0), positive kx only
            if req[var, 2]:
                nsx = nkx0o2 + 1
                padded = np.zeros((nsx, 2 * nky, par.nz0), dtype=complex)
                # Positive kx, positive ky
                padded[:, :nky, :] = kxky_data[:nsx, :, :]
                # Nyquist ky = 0 (already zero)
                # Negative ky: Hermitian symmetry
                if nky > 1:
                    # kx=0: f(0,-ky) = conj(f(0,ky))
                    padded[0, nky + 1 :, :] = np.conj(kxky_data[0, nky - 1 : 0 : -1, :])
                    # kx>0: f(kx,-ky) = conj(f(-kx,ky)) = conj(f(nkx0-kx,ky))
                    if nsx > 1 and par.nkx0 > nsx:
                        neg_kx = kxky_data[par.nkx0 - 1 : nsx - 1 : -1, :, :]
                        padded[1:nsx, nky + 1 :, :] = np.conj(
                            neg_kx[:, nky - 1 : 0 : -1, :]
                        )
                if key not in mom_struct.kxsy:
                    mom_struct.kxsy[key] = np.zeros(
                        (nsx, 2 * nky, par.nz0), dtype=complex
                    )
                mom_struct.kxsy[key] = np.fft.ifft(padded, axis=1) * padded.shape[1]

            # sxsy: IFFT kx->x, then Hermitian-pad ky to 2*nky0, then IFFT ky->y
            # IDL: temp_data(nkx0, 2*nky0, nz0)
            if req[var, 3]:
                # Get sxky data (compute if not already done)
                if req[var, 1]:
                    sxky_data = mom_struct.sxky[key]
                else:
                    sxky_data = np.fft.ifft(kxky_data, axis=0) * kxky_data.shape[0]

                # Hermitian-pad along ky: extend from nky0 to 2*nky0
                padded = np.zeros((par.nkx0, 2 * nky, par.nz0), dtype=complex)
                padded[:, :nky, :] = sxky_data
                # Nyquist ky = 0 (already zero)
                # Negative ky modes: f_x(-ky) = conj(f_x(ky)) for real-valued f
                if nky > 1:
                    padded[:, nky + 1 :, :] = np.conj(sxky_data[:, nky - 1 : 0 : -1, :])

                if key not in mom_struct.sxsy:
                    mom_struct.sxsy[key] = np.zeros(
                        (par.nkx0, 2 * nky, par.nz0), dtype=complex
                    )
                mom_struct.sxsy[key] = np.fft.ifft(padded, axis=1) * padded.shape[1]


def _calc_ffts_from_sxky(par: Any, req: np.ndarray, mom_struct: MomStruct) -> None:
    """FFT transforms starting from sxky (global runs, in_data='sxky').

    sxky is already populated by the reader. Derive other representations.
    """
    for sp in range(mom_struct.n_species):
        for var in range(req.shape[0]):
            if req[var, 1] == 0:
                continue  # No sxky data available

            key = (sp, var)
            if key not in mom_struct.sxky:
                continue

            sxky_data = mom_struct.sxky[key]

            # kxky: FFT along x -> kx
            if req[var, 0]:
                if key not in mom_struct.kxky:
                    mom_struct.kxky[key] = np.zeros_like(sxky_data)
                mom_struct.kxky[key] = (
                    np.fft.fft(sxky_data, axis=0) / sxky_data.shape[0]
                )

            # sxsy: Hermitian-pad ky to 2*nky0, then IFFT along ky
            if req[var, 3]:
                nky = par.nky0
                padded = np.zeros((par.nkx0, 2 * nky, par.nz0), dtype=complex)
                padded[:, :nky, :] = sxky_data
                if nky > 1:
                    padded[:, nky + 1 :, :] = np.conj(sxky_data[:, nky - 1 : 0 : -1, :])
                if key not in mom_struct.sxsy:
                    mom_struct.sxsy[key] = np.zeros(
                        (par.nkx0, 2 * nky, par.nz0), dtype=complex
                    )
                mom_struct.sxsy[key] = np.fft.ifft(padded, axis=1) * padded.shape[1]

            # kxsy: FFT x->kx, then Hermitian-pad ky, then IFFT ky->y
            if req[var, 2]:
                nky = par.nky0
                nsx = par.nkx0 // 2 + 1
                kxky_temp = np.fft.fft(sxky_data, axis=0) / sxky_data.shape[0]
                padded = np.zeros((nsx, 2 * nky, par.nz0), dtype=complex)
                padded[:, :nky, :] = kxky_temp[:nsx, :, :]
                if nky > 1:
                    padded[0, nky + 1 :, :] = np.conj(kxky_temp[0, nky - 1 : 0 : -1, :])
                    if nsx > 1 and par.nkx0 > nsx:
                        neg_kx = kxky_temp[par.nkx0 - 1 : nsx - 1 : -1, :, :]
                        padded[1:nsx, nky + 1 :, :] = np.conj(
                            neg_kx[:, nky - 1 : 0 : -1, :]
                        )
                if key not in mom_struct.kxsy:
                    mom_struct.kxsy[key] = np.zeros(
                        (nsx, 2 * nky, par.nz0), dtype=complex
                    )
                mom_struct.kxsy[key] = np.fft.ifft(padded, axis=1) * padded.shape[1]


def _calc_ffts_from_kxsy(par: Any, req: np.ndarray, mom_struct: MomStruct) -> None:
    """FFT transforms starting from kxsy (in_data='sykx').

    kxsy is already populated by the reader. Derive other representations.
    """
    for sp in range(mom_struct.n_species):
        for var in range(req.shape[0]):
            if req[var, 2] == 0:
                continue  # No kxsy data available

            key = (sp, var)
            if key not in mom_struct.kxsy:
                continue

            kxsy_data = mom_struct.kxsy[key]

            # kxky: FFT along y -> ky
            if req[var, 0]:
                if key not in mom_struct.kxky:
                    mom_struct.kxky[key] = np.zeros_like(kxsy_data)
                mom_struct.kxky[key] = (
                    np.fft.fft(kxsy_data, axis=1) / kxsy_data.shape[1]
                )

            # sxky: IFFT kx->x then FFT y->ky
            if req[var, 1]:
                if key not in mom_struct.sxky:
                    mom_struct.sxky[key] = np.zeros_like(kxsy_data)
                temp = np.fft.ifft(kxsy_data, axis=0) * kxsy_data.shape[0]
                mom_struct.sxky[key] = np.fft.fft(temp, axis=1) / temp.shape[1]

            # sxsy: IFFT kx->x
            if req[var, 3]:
                if key not in mom_struct.sxsy:
                    mom_struct.sxsy[key] = np.zeros_like(kxsy_data)
                mom_struct.sxsy[key] = (
                    np.fft.ifft(kxsy_data, axis=0) * kxsy_data.shape[0]
                )


# ---------------------------------------------------------------------------
# Time stepping utilities
# ---------------------------------------------------------------------------


def get_mom_time(
    state: DiagState,
    run: int,
    get_n_steps: bool = False,
    first: bool = False,
    last: bool = False,
) -> int | float:
    """Determine time step position in field/mom files.

    Mirrors IDL get_mom_time. Returns the step index to jump to for
    the requested start time, or time/step-count information.

    Parameters
    ----------
    state : DiagState
    run : run index
    get_n_steps : return total number of steps
    first : return first time stamp
    last : return last time stamp

    Returns
    -------
    Step index, time value, or step count.
    Special returns: 0 = start from beginning, -1 = error, -2 = skip run.
    """
    par = state.par
    series = state.series

    run_labels = series.run_labels.split(",") if series.run_labels else []
    if run >= len(run_labels):
        return 0

    run_labels[run]
    file_field_result = get_file_path("field", state, run=[run])
    file_field = (
        file_field_result
        if isinstance(file_field_result, FilePath)
        else file_field_result[0]
    )

    # Build list of species mom file names
    spec_select = state.spec_select or list(range(par.n_spec))
    mom_names = [
        f"mom_{state.species[s].name}" for s in spec_select if s < len(state.species)
    ]
    file_mom = get_file_path(mom_names, state, run=[run]) if mom_names else []

    mom_exists = (
        any(fp.exist for fp in file_mom) if isinstance(file_mom, list) else False
    )
    if not file_field.exist and not mom_exists:
        return 0

    # Determine which file to use for timing
    (
        np.sum(series.request_mom[: par.n_fields, :])
        if series.request_mom is not None
        else 0
    )
    (
        np.sum(series.request_mom[par.n_fields : par.n_fields + par.n_moms, :])
        if series.request_mom is not None
        else 0
    )

    t_renorm_val = time_renorm(state)

    if par.write_h5:
        return _get_mom_time_h5(
            state, run, file_field, file_mom, get_n_steps, first, last, t_renorm_val
        )
    else:
        return _get_mom_time_binary(
            state, run, file_field, file_mom, get_n_steps, first, last, t_renorm_val
        )


def _get_mom_time_h5(
    state: DiagState,
    run: int,
    file_field,
    file_mom,
    get_n_steps: bool,
    first: bool,
    last: bool,
    t_renorm_val: float,
) -> int | float:
    """HDF5 variant of get_mom_time."""
    try:
        import h5py
    except ImportError:
        return 0

    par = state.par
    spec_select = state.spec_select or list(range(par.n_spec))

    # Determine which file has timing info
    use_field = file_field.exist
    if use_field:
        filepath = file_field.path[0]
        time_path = "field/time"
    else:
        for fp in file_mom if isinstance(file_mom, list) else []:
            if fp.exist:
                filepath = fp.path[0]
                sp_name = state.species[spec_select[0]].name if spec_select else "ions"
                time_path = f"mom_{sp_name}/time"
                break
        else:
            return 0

    if not h5py.is_hdf5(filepath):
        return 0

    with h5py.File(filepath, "r") as f:
        if time_path not in f:
            return 0
        time_ds = f[time_path]
        assert isinstance(time_ds, h5py.Dataset)
        time_arr = np.asarray(time_ds) * t_renorm_val

        if "n_steps" in time_ds.attrs:
            n_steps = int(np.asarray(time_ds.attrs["n_steps"]).flat[0])
        else:
            n_steps = len(time_arr)

    if get_n_steps:
        return n_steps

    if n_steps == 0:
        return 0

    if first:
        return float(time_arr[0])

    if last:
        return float(time_arr[-1])

    start_time = state.start_t

    if time_arr[0] > start_time:
        return 0
    if time_arr[-1] < start_time:
        print(f"run {run} not in time range")
        return -2

    # Find the step index >= start_time
    idx = int(np.searchsorted(time_arr, start_time))
    return max(0, idx)


def _get_mom_time_binary(
    state: DiagState,
    run: int,
    file_field,
    file_mom,
    get_n_steps: bool,
    first: bool,
    last: bool,
    t_renorm_val: float,
) -> int | float:
    """Binary file variant of get_mom_time."""
    par = state.par
    series = state.series
    prec_single = (
        par.prec_single[run]
        if par.prec_single is not None and run < len(par.prec_single)
        else False
    )

    # Determine file and content size
    use_field = file_field.exist
    if use_field:
        filepath = file_field.path[0]
        n_entries = par.n_fields
    else:
        for fp in file_mom if isinstance(file_mom, list) else []:
            if fp.exist:
                filepath = fp.path[0]
                n_entries = par.n_moms
                break
        else:
            return 0

    nkx = par.nkx0
    nky_file = par.nky0 - par.ky0_ind  # Actual modes in the data file
    nz = par.nz0
    prec_bytes = 4 if prec_single else 8
    complex_bytes = 2 * prec_bytes

    # Content size per entry (one field/moment): complex array + record markers
    entry_bytes = complex_bytes * nkx * nky_file * nz + 8  # 8 for F77 record markers
    # Full step: time record + n_entries data records
    time_record_bytes = prec_bytes + 2 * 4  # time value + 2 markers
    step_bytes = time_record_bytes + entry_bytes * n_entries

    file_size = Path(filepath).stat().st_size
    n_steps = round(file_size / step_bytes)

    if get_n_steps:
        return n_steps

    if n_steps == 0:
        return 0

    reader = FortranBinaryReader(filepath, swap_endian=series.swap_endian)
    with reader:
        # Read first time
        time_first = (
            float(reader.read_real_record(single=prec_single)[0]) * t_renorm_val
        )

        if first:
            return time_first

        if time_first > state.start_t:
            return 0

        # Estimate step position
        # Read last time
        last_pos = (n_steps - 1) * step_bytes
        reader.seek(last_pos)
        time_last = float(reader.read_real_record(single=prec_single)[0]) * t_renorm_val

        if last:
            return time_last

        if time_last < state.start_t:
            return -2

        if time_last == time_first:
            print("warning: run has only one time step")
            return 0

        # Binary search for start time
        avg_dt = (time_last - time_first) / n_steps
        est_step = int((state.start_t - time_first) / avg_dt)
        est_step = max(0, min(est_step, n_steps - 2))

        # Refine by reading
        for _ in range(20):
            pos = est_step * step_bytes
            assert reader._file is not None
            reader.seek(pos)
            t_prev = (
                float(reader.read_real_record(single=prec_single)[0]) * t_renorm_val
            )

            next_pos = (est_step + 1) * step_bytes
            if next_pos >= file_size:
                break
            assert reader._file is not None
            reader.seek(next_pos)
            t_next = (
                float(reader.read_real_record(single=prec_single)[0]) * t_renorm_val
            )

            if t_prev <= state.start_t <= t_next:
                return est_step + 1

            if state.start_t < t_prev:
                est_step = max(
                    0, est_step - max(1, int((t_prev - state.start_t) / avg_dt))
                )
            else:
                est_step = min(
                    n_steps - 2,
                    est_step + max(1, int((state.start_t - t_next) / avg_dt)),
                )

        return est_step


# ---------------------------------------------------------------------------
# Reading field/mom data
# ---------------------------------------------------------------------------


def read_mom_step_binary(
    state: DiagState,
    mom_struct: MomStruct,
    run: int,
    field_reader: FortranBinaryReader | None,
    mom_readers: list[FortranBinaryReader | None],
) -> float:
    """Read one time step of field and moment data from binary files.

    Mirrors IDL read_mom_step.

    Parameters
    ----------
    state : DiagState
    mom_struct : MomStruct to store data into
    run : current run index
    field_reader : open binary reader for field file (or None)
    mom_readers : list of open binary readers for mom files (per species)

    Returns
    -------
    Time value for this step, or NaN on failure.
    """
    par = state.par
    series = state.series
    prec_single = (
        par.prec_single[run]
        if par.prec_single is not None and run < len(par.prec_single)
        else False
    )

    nkx = par.nkx0
    # par.nky0 includes ky0_ind (added in post-processing); the data file
    # stores only the actual simulated modes.
    nky_file = par.nky0 - par.ky0_ind
    nz = par.nz0

    # For sykx format, data shape differs
    if par.in_data == "sykx":
        read_shape = (par.ny0, par.nkx0 // 2, nz)
    else:
        read_shape = (nkx, nky_file, nz)

    # Select target storage based on data format
    if par.in_data == "sxky":
        target_store = mom_struct.sxky
    elif par.in_data == "sykx":
        target_store = mom_struct.kxsy
    else:
        target_store = mom_struct.kxky

    req = series.request_mom
    assert req is not None
    req_field = np.sum(req[: par.n_fields, :], axis=1)
    req_mom = np.sum(req[par.n_fields : par.n_fields + par.n_moms, :], axis=1)

    mom_time = float("nan")

    # Read field data
    if field_reader is not None and not field_reader.eof:
        time_val = float(field_reader.read_real_record(single=prec_single)[0])
        time_val *= time_renorm(state)

        for field_nr in range(par.n_fields):
            if req_field[field_nr] >= 1:
                content = field_reader.read_complex_record(single=prec_single)
                content = content.reshape(read_shape, order="F")
                if par.in_data == "sykx":
                    content = content.transpose((1, 0, 2))  # (nkx/2, ny0, nz)
                renorm_val = mom_renorm(state, field_nr)
                content = content * renorm_val

                # Apply kpar filter if configured
                if (
                    state.cfg.kpar_filter >= 0
                    and state.cfg.kpar_filter < nz // 2
                    and nz > 1
                ):
                    content = _apply_kpar_filter(content, state.cfg.kpar_filter)

                for sp in range(mom_struct.n_species):
                    key = (sp, field_nr)
                    if key in target_store:
                        if par.ky0_ind > 0 and par.in_data == "kxky":
                            target_store[key][:, : par.ky0_ind, :] = 0
                            target_store[key][:, par.ky0_ind :, :] = content
                        else:
                            target_store[key][:] = content
            else:
                field_reader.skip_record()

        mom_time = time_val

    # Read moment data per species
    for sp_idx, reader in enumerate(mom_readers):
        if reader is None or reader.eof:
            continue

        time_val = float(reader.read_real_record(single=prec_single)[0])
        time_val *= time_renorm(state)

        for mom_nr in range(par.n_moms):
            if req_mom[mom_nr] >= 1:
                content = reader.read_complex_record(single=prec_single)
                content = content.reshape(read_shape, order="F")
                if par.in_data == "sykx":
                    content = content.transpose((1, 0, 2))
                renorm_val = mom_renorm(state, mom_nr + par.n_fields)
                content = content * renorm_val

                if (
                    state.cfg.kpar_filter >= 0
                    and state.cfg.kpar_filter < nz // 2
                    and nz > 1
                ):
                    content = _apply_kpar_filter(content, state.cfg.kpar_filter)

                key = (sp_idx, mom_nr + par.n_fields)
                if key in target_store:
                    if par.ky0_ind > 0 and par.in_data == "kxky":
                        target_store[key][:, : par.ky0_ind, :] = 0
                        target_store[key][:, par.ky0_ind :, :] = content
                    else:
                        target_store[key][:] = content
            else:
                reader.skip_record()

        # Compute derived variables for this species
        _mom_compute_derived_vars(state, mom_struct, sp_idx)

        if math.isnan(mom_time):
            mom_time = time_val
        elif mom_time != time_val:
            if sp_idx == 0:
                print("warning: field and mom files have asynchronous time stamps")

    return mom_time


def read_mom_step_h5(
    state: DiagState,
    mom_struct: MomStruct,
    run: int,
    field_h5: Any,
    mom_h5_files: list[Any],
) -> float:
    """Read one time step of field and moment data from HDF5 files.

    Parameters
    ----------
    state : DiagState
    mom_struct : MomStruct to store data into
    run : current run index
    field_h5 : open h5py File for field data (or None)
    mom_h5_files : list of open h5py Files for mom data

    Returns
    -------
    Time value for this step.
    """

    par = state.par
    series = state.series
    (
        par.prec_single[run]
        if par.prec_single is not None and run < len(par.prec_single)
        else False
    )
    req = series.request_mom
    assert req is not None

    field_map = ["phi", "A_par", "B_par"]
    mom_map = (
        ["dens", "T_par", "T_perp", "q_par", "q_perp", "u_par"]
        if par.n_moms <= 6
        else [
            "dens_pass",
            "T_par_pass",
            "T_perp_pass",
            "q_par_pass",
            "q_perp_pass",
            "u_par_pass",
            "dens_trap",
            "T_par_trap",
            "T_perp_trap",
            "q_par_trap",
            "q_perp_trap",
            "u_par_trap",
            "dens_FLR",
            "T_par_FLR",
            "T_perp_FLR",
            "q_par_FLR",
            "q_perp_FLR",
            "u_par_FLR",
        ]
    )

    mom_time = float("nan")
    step_nr_str = f"{series.h5_count_field:010d}"
    nkx = par.nkx0
    nky_file = par.nky0 - par.ky0_ind  # Actual modes in the data file
    nz = par.nz0

    # Select target storage based on data format
    if par.in_data == "sxky":
        h5_target = mom_struct.sxky
    elif par.in_data == "sykx":
        h5_target = mom_struct.kxsy
    else:
        h5_target = mom_struct.kxky

    if par.in_data == "sykx":
        h5_read_shape = (par.ny0, par.nkx0 // 2, nz)
    else:
        h5_read_shape = (nkx, nky_file, nz)

    # Read fields
    if field_h5 is not None and series.h5_count_field < series.h5_nst_field:
        # Read time from first field
        step_loc = f"/field/{field_map[0]}/{step_nr_str}/"
        if step_loc in field_h5:
            ds = field_h5[step_loc]
            time_val = float(ds.attrs.get("time", 0.0)) * time_renorm(state)
            mom_time = time_val

        for field_nr in range(par.n_fields):
            if field_nr < len(field_map) and np.sum(req[field_nr, :]) > 0:
                step_loc = f"/field/{field_map[field_nr]}/{step_nr_str}/"
                if step_loc in field_h5:
                    ds = field_h5[step_loc]
                    data_raw = ds[:]
                    # Convert real/imag struct to complex
                    if hasattr(data_raw.dtype, "names") and data_raw.dtype.names:
                        content = data_raw["real"] + 1j * data_raw["imaginary"]
                    else:
                        content = data_raw.astype(complex)

                    content = content.reshape(h5_read_shape, order="F")
                    if par.in_data == "sykx":
                        content = content.transpose((1, 0, 2))
                    content = content * mom_renorm(state, field_nr)

                    for sp in range(mom_struct.n_species):
                        key = (sp, field_nr)
                        if key in h5_target:
                            if par.ky0_ind > 0 and par.in_data == "kxky":
                                h5_target[key][:, : par.ky0_ind, :] = 0
                                h5_target[key][:, par.ky0_ind :, :] = content
                            else:
                                h5_target[key][:] = content

    # Read moments
    spec_select = state.spec_select or list(range(par.n_spec))
    step_nr_str_mom = f"{series.h5_count_mom:010d}"

    for sp_idx, h5f in enumerate(mom_h5_files):
        if h5f is None:
            continue
        if series.h5_count_mom >= series.h5_nst_mom:
            continue

        sp = spec_select[sp_idx] if sp_idx < len(spec_select) else sp_idx
        sp_name = state.species[sp].name if sp < len(state.species) else f"sp{sp}"

        # Read time
        first_mom = mom_map[0] if mom_map else "dens"
        time_loc = f"/mom_{sp_name}/{first_mom}/{step_nr_str_mom}/"
        if time_loc in h5f:
            ds = h5f[time_loc]
            time_val = float(ds.attrs.get("time", 0.0)) * time_renorm(state)
            if math.isnan(mom_time):
                mom_time = time_val

        for mom_nr in range(min(par.n_moms, len(mom_map))):
            if np.sum(req[par.n_fields + mom_nr, :]) > 0:
                step_loc = f"/mom_{sp_name}/{mom_map[mom_nr]}/{step_nr_str_mom}/"
                if step_loc in h5f:
                    ds = h5f[step_loc]
                    data_raw = ds[:]
                    if hasattr(data_raw.dtype, "names") and data_raw.dtype.names:
                        content = data_raw["real"] + 1j * data_raw["imaginary"]
                    else:
                        content = data_raw.astype(complex)

                    content = content.reshape(h5_read_shape, order="F")
                    if par.in_data == "sykx":
                        content = content.transpose((1, 0, 2))
                    content = content * mom_renorm(state, mom_nr + par.n_fields)

                    key = (sp_idx, mom_nr + par.n_fields)
                    if key in h5_target:
                        if par.ky0_ind > 0 and par.in_data == "kxky":
                            h5_target[key][:, : par.ky0_ind, :] = 0
                            h5_target[key][:, par.ky0_ind :, :] = content
                        else:
                            h5_target[key][:] = content

        _mom_compute_derived_vars(state, mom_struct, sp_idx)

    return mom_time


# ---------------------------------------------------------------------------
# Derived variable computation
# ---------------------------------------------------------------------------


def _resolve_derived_vars_deps(state: DiagState) -> None:
    """Resolve dependencies of derived variables.

    Mirrors IDL resolve_derived_vars_deps. When a derived variable (index >= 100) is
    requested, ensure its constituent fields/moments are also requested.
    """
    req = state.series.request_mom
    if req is None:
        return

    nf = state.par.n_fields
    col = 0 if state.par.in_data != "sxky" else 1

    # Total temperature (100) needs Tpar and Tperp
    if np.sum(req[100, :]) > 0:
        req[nf + 1, col] = 1  # Tpar
        req[nf + 2, col] = 1  # Tperp

    # Pressure (101) needs density and T_tot
    if np.sum(req[101, :]) > 0:
        req[nf, col] = 1
        req[100, col] = 1

    # Shearing rate (102) needs phi and density
    if np.sum(req[102, :]) > 0:
        req[0, col] = 1
        req[nf, col] = 1

    # Temperature gradient (103) needs T_tot
    if np.sum(req[103, :]) > 0:
        req[100, col] = 1

    # Density gradient (104) needs density
    if np.sum(req[104, :]) > 0:
        req[nf, col] = 1

    # Quasineutrality (199) needs density
    if np.sum(req[199, :]) > 0:
        req[nf, col] = 1

    # Transport quantities
    # Gamma_es (150): phi * n
    if np.sum(req[150, :]) > 0:
        req[0, col] = 1
        req[nf, col] = 1

    # Q_es (151): phi * (Tpar + Tperp + n)
    if np.sum(req[151, :]) > 0:
        req[0, col] = 1
        req[nf : nf + 3, col] = 1

    # P_es (152): phi * upar
    if np.sum(req[152, :]) > 0:
        req[0, col] = 1
        req[nf + 5, col] = 1

    # Gamma_em (153): Apar * upar + Bpar * densI1
    if np.sum(req[153, :]) > 0:
        if nf >= 2:
            req[1, col] = 1
            req[nf + 5, col] = 1
            if nf >= 3 and state.par.n_moms > 6:
                req[2, col] = 1
                req[nf + 6, col] = 1
        else:
            req[153, :] = 0

    # Q_em (154): Apar * (qpar + qperp) - Bpar * (TparI1 + TperpI1)
    if np.sum(req[154, :]) > 0:
        if nf >= 2:
            req[1, col] = 1
            req[nf + 3 : nf + 5, col] = 1
            if nf >= 3 and state.par.n_moms > 6:
                req[2, col] = 1
                req[nf + 7 : nf + 9, col] = 1
        else:
            req[154, :] = 0

    # P_em (155): Apar * (n + Tpar)
    if np.sum(req[155, :]) > 0:
        if nf >= 2:
            req[1, col] = 1
            req[nf, col] = 1
            req[nf + 1, col] = 1
        else:
            req[155, :] = 0


def _mom_compute_derived_vars(
    state: DiagState,
    mom_struct: MomStruct,
    sp_idx: int,
) -> None:
    """Compute derived variables from primary fields/moments.

    Mirrors IDL mom_compute_derived_vars.
    """
    par = state.par
    series = state.series
    req = series.request_mom
    if req is None:
        return
    nf = par.n_fields

    spec_select = state.spec_select or list(range(par.n_spec))
    sp = spec_select[sp_idx] if sp_idx < len(spec_select) else sp_idx
    species = state.species[sp] if sp < len(state.species) else None

    for var in range(100, req.shape[0]):
        if np.sum(req[var, :]) == 0:
            continue

        key = (sp_idx, var)

        if var == 100:  # Total temperature = (Tpar + 2*Tperp) / 3
            k_tpar = (sp_idx, nf + 1)
            k_tperp = (sp_idx, nf + 2)
            if k_tpar in mom_struct.kxky and k_tperp in mom_struct.kxky:
                if key not in mom_struct.kxky:
                    mom_struct.kxky[key] = np.zeros_like(mom_struct.kxky[k_tpar])
                mom_struct.kxky[key][:] = (
                    mom_struct.kxky[k_tpar] + 2.0 * mom_struct.kxky[k_tperp]
                ) / 3.0

        elif var == 101 and species is not None:  # Pressure = n1*T0 + n0*T1
            k_n = (sp_idx, nf)
            k_T = (sp_idx, 100)
            if k_n in mom_struct.kxky and k_T in mom_struct.kxky:
                press = species.temp * species.dens
                if key not in mom_struct.kxky:
                    mom_struct.kxky[key] = np.zeros_like(mom_struct.kxky[k_n])
                mom_struct.kxky[key][:] = (
                    mom_struct.kxky[k_n] + mom_struct.kxky[k_T]
                ) * press

        elif var == 102:  # Shearing rate = -kx^2 * phi
            k_phi = (sp_idx, 0)
            if k_phi in mom_struct.kxky and series.kx is not None:
                if key not in mom_struct.kxky:
                    mom_struct.kxky[key] = np.zeros_like(mom_struct.kxky[k_phi])
                kx2 = series.kx**2
                mom_struct.kxky[key][:] = (
                    -kx2[:, np.newaxis, np.newaxis] * mom_struct.kxky[k_phi]
                )

        elif var == 103:  # Temperature gradient = -i*kx * T_tot
            k_T = (sp_idx, 100)
            if k_T in mom_struct.kxky and series.kx is not None:
                if key not in mom_struct.kxky:
                    mom_struct.kxky[key] = np.zeros_like(mom_struct.kxky[k_T])
                mom_struct.kxky[key][:] = (
                    -1j * series.kx[:, np.newaxis, np.newaxis] * mom_struct.kxky[k_T]
                )

        elif var == 104:  # Density gradient = -i*kx * n
            k_n = (sp_idx, nf)
            if k_n in mom_struct.kxky and series.kx is not None:
                if key not in mom_struct.kxky:
                    mom_struct.kxky[key] = np.zeros_like(mom_struct.kxky[k_n])
                mom_struct.kxky[key][:] = (
                    -1j * series.kx[:, np.newaxis, np.newaxis] * mom_struct.kxky[k_n]
                )

        elif var == 150 and species is not None:  # Gamma_es = -i*ky * phi * conj(n)
            k_phi = (sp_idx, 0)
            k_n = (sp_idx, nf)
            if (
                k_phi in mom_struct.kxky
                and k_n in mom_struct.kxky
                and series.ky is not None
            ):
                if key not in mom_struct.kxky:
                    mom_struct.kxky[key] = np.zeros_like(mom_struct.kxky[k_phi])
                ky_3d = series.ky[np.newaxis, :, np.newaxis]
                mom_struct.kxky[key][:] = (
                    -1j
                    * ky_3d
                    * mom_struct.kxky[k_phi]
                    * np.conj(mom_struct.kxky[k_n])
                    * species.dens
                )

        elif var == 151 and species is not None:  # Q_es
            k_phi = (sp_idx, 0)
            k_n = (sp_idx, nf)
            k_tpar = (sp_idx, nf + 1)
            k_tperp = (sp_idx, nf + 2)
            keys_needed = [k_phi, k_n, k_tpar, k_tperp]
            if all(k in mom_struct.kxky for k in keys_needed) and series.ky is not None:
                if key not in mom_struct.kxky:
                    mom_struct.kxky[key] = np.zeros_like(mom_struct.kxky[k_phi])
                ky_3d = series.ky[np.newaxis, :, np.newaxis]
                mom_struct.kxky[key][:] = (
                    -1j
                    * ky_3d
                    * mom_struct.kxky[k_phi]
                    * np.conj(
                        0.5 * mom_struct.kxky[k_tpar]
                        + mom_struct.kxky[k_tperp]
                        + 1.5 * mom_struct.kxky[k_n]
                    )
                    * species.dens
                    * species.temp
                )

        elif var == 199 and species is not None:  # Quasineutrality
            k_n = (sp_idx, nf)
            if k_n in mom_struct.kxky:
                if key not in mom_struct.kxky:
                    mom_struct.kxky[key] = np.zeros_like(mom_struct.kxky[k_n])
                mom_struct.kxky[key][:] = (
                    mom_struct.kxky[k_n] * species.charge * species.dens
                )


# ---------------------------------------------------------------------------
# kpar filter
# ---------------------------------------------------------------------------


def _apply_kpar_filter(data: np.ndarray, kpar_filter: int) -> np.ndarray:
    """Apply k-parallel filter to 3D data (last axis is z).

    Mirrors IDL kpar_filter logic in read_mom_step.
    """
    nz = data.shape[2]
    data_kpar = np.fft.fft(data, axis=2)

    if kpar_filter == 0:
        data_kpar[:, :, 1:] = 0
    else:
        neg_kpar = nz - kpar_filter
        data_kpar[:, :, :kpar_filter] = 0
        data_kpar[:, :, kpar_filter + 1 : neg_kpar] = 0
        if kpar_filter != 1:
            data_kpar[:, :, neg_kpar + 1 :] = 0

    return np.fft.ifft(data_kpar, axis=2)


# ---------------------------------------------------------------------------
# Main mom loop
# ---------------------------------------------------------------------------


def mom_loop(
    state: DiagState,
    plugins: list,
) -> None:
    """Execute the momentum/field data loop.

    Mirrors IDL mom_loop. Opens field/mom files, iterates over time steps,
    reads data, computes FFTs, and calls diagnostic plugins at each step.

    Parameters
    ----------
    state : DiagState
    plugins : list of DiagnosticPlugin instances to call at each step
    """
    par = state.par
    series = state.series
    req = series.request_mom

    if req is None or np.sum(req) == 0:
        print("no mom or field data requested in mom/field loop")
        return

    spec_select = state.spec_select or list(range(par.n_spec))
    len(spec_select)

    file_field_result = get_file_path("field", state)
    file_field = (
        file_field_result
        if isinstance(file_field_result, FilePath)
        else file_field_result[0]
    )
    mom_names = [
        f"mom_{state.species[s].name}" for s in spec_select if s < len(state.species)
    ]
    file_mom = get_file_path(mom_names, state) if mom_names else []

    req_field = np.sum(req[: par.n_fields, :])
    req_mom = np.sum(req[par.n_fields : par.n_fields + par.n_moms, :])

    if req_field and not file_field.exist:
        print("Skipping mom loop due to missing field file(s)")
        return

    if req_mom:
        if isinstance(file_mom, list):
            if not all(fp.exist for fp in file_mom):
                print("Skipping mom loop due to missing mom file(s)")
                return
        elif not file_mom.exist:
            print("Skipping mom loop due to missing mom file(s)")
            return

    last_time = -1e20

    for run in range(series.n_runs):
        if state.abort_requested.is_set():
            print("loop aborted by user")
            break

        run_labels = series.run_labels.split(",") if series.run_labels else []
        run_labels[run] if run < len(run_labels) else str(run)

        # Create data structures
        mom_struct = MomStruct(state, req)
        state.mom_struct = mom_struct  # Expose to plugins

        if par.write_h5:
            _mom_loop_h5(
                state, mom_struct, plugins, run, file_field, file_mom, last_time
            )
        else:
            last_time = _mom_loop_binary(
                state, mom_struct, plugins, run, file_field, file_mom, last_time
            )

        mom_struct.clear()
        state.mom_struct = None

    print(f"- number of steps: {rm0es(series.step_count)} -")


def _mom_loop_binary(
    state: DiagState,
    mom_struct: MomStruct,
    plugins: list,
    run: int,
    file_field,
    file_mom,
    last_time: float,
) -> float:
    """Binary file variant of the mom loop for one run."""
    par = state.par
    series = state.series
    (
        par.prec_single[run]
        if par.prec_single is not None and run < len(par.prec_single)
        else False
    )
    req = series.request_mom
    assert req is not None

    req_field = np.sum(req[: par.n_fields, :])
    req_mom = np.sum(req[par.n_fields : par.n_fields + par.n_moms, :])

    spec_select = state.spec_select or list(range(par.n_spec))

    # Open files
    field_reader = None
    if req_field and file_field.exist:
        field_reader = FortranBinaryReader(
            file_field.path[run] if run < len(file_field.path) else file_field.path[0],
            swap_endian=series.swap_endian,
        )
        field_reader.open()
        print(f"reading {field_reader.filepath}")

    mom_readers: list[FortranBinaryReader | None] = [None] * len(spec_select)
    if req_mom:
        file_mom_list = file_mom if isinstance(file_mom, list) else [file_mom]
        for j, fp in enumerate(file_mom_list):
            if fp.exist:
                path = fp.path[run] if run < len(fp.path) else fp.path[0]
                reader = FortranBinaryReader(path, swap_endian=series.swap_endian)
                reader.open()
                print(f"reading {reader.filepath}")
                mom_readers[j] = reader

    # Determine start step
    if not state.only_last:
        jump_step = int(get_mom_time(state, run))
        if jump_step < 0:
            print(f"omitting run {run}")
            _close_readers(field_reader, mom_readers)
            return last_time

        if jump_step > 0:
            print(f"- starting field/mom loop at step {rm0es(jump_step)} -")
            # Skip to position
            _skip_to_step(field_reader, mom_readers, jump_step, state, run)
        else:
            print("- starting field/mom loop -")
    else:
        print("- reading last step only -")

    # Loop over time steps
    end_loop = False
    sparse = state.sparsefac
    sparse_count = 0
    while not end_loop:
        if state.abort_requested.is_set():
            print("loop aborted by user")
            break

        mom_time = read_mom_step_binary(
            state, mom_struct, run, field_reader, mom_readers
        )

        if math.isnan(mom_time):
            end_loop = True
            break

        # Check for EOF
        field_eof = field_reader is None or field_reader.eof
        mom_eof = all(r is None or r.eof for r in mom_readers)
        if (req_field and field_eof) or (req_mom and mom_eof):
            end_loop = True

        if last_time < mom_time:
            if mom_time > state.end_t * (1.0 + 1e-7):
                end_loop = True
            elif mom_time >= state.start_t * (1.0 - 1e-7):
                # Apply sparse factor: only process every Nth step
                # IDL increments BEFORE checking (pre-increment), so we do the same
                sparse_count += 1
                if sparse_count % sparse == 0:
                    series.step_count += 1
                    if state.progress_callback is not None:
                        state.progress_callback(series.step_count, 0, "")
                    state.mom_time = mom_time
                    print(f"  time: {rm0es(mom_time)}")
                    last_time = mom_time

                    calc_mom_ffts(state, mom_struct, run)

                    for plugin in plugins:
                        if plugin.selected:
                            plugin.loop()

    _close_readers(field_reader, mom_readers)
    print("- finished field/mom loop -")
    return last_time


def _mom_loop_h5(
    state: DiagState,
    mom_struct: MomStruct,
    plugins: list,
    run: int,
    file_field,
    file_mom,
    last_time: float,
) -> float:
    """HDF5 variant of the mom loop for one run."""
    import h5py

    par = state.par
    series = state.series
    req = series.request_mom
    assert req is not None

    req_field = np.sum(req[: par.n_fields, :])
    req_mom = np.sum(req[par.n_fields : par.n_fields + par.n_moms, :])

    spec_select = state.spec_select or list(range(par.n_spec))

    # Open HDF5 files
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

    # Determine step range
    jump_step = int(get_mom_time(state, run))
    if jump_step < 0:
        _close_h5(field_h5, mom_h5_files)
        return last_time

    n_steps = int(get_mom_time(state, run, get_n_steps=True))
    series.h5_count_field = jump_step
    series.h5_count_mom = jump_step

    sparse = state.sparsefac

    # IDL sparse behavior: skip first (sparse-1) steps in the time window,
    # then process every sparse-th step. This matches pre-increment modulo logic.
    step = jump_step + (sparse - 1) if sparse > 1 else jump_step
    while step < n_steps:
        if state.abort_requested.is_set():
            print("loop aborted by user")
            break

        series.h5_count_field = step
        series.h5_count_mom = step

        mom_time = read_mom_step_h5(state, mom_struct, run, field_h5, mom_h5_files)

        if math.isnan(mom_time):
            break

        if last_time < mom_time:
            if mom_time > state.end_t * (1.0 + 1e-7):
                break
            elif mom_time >= state.start_t * (1.0 - 1e-7):
                series.step_count += 1
                if state.progress_callback is not None:
                    state.progress_callback(series.step_count, 0, "")
                state.mom_time = mom_time
                print(f"  time: {rm0es(mom_time)}")
                last_time = mom_time

                calc_mom_ffts(state, mom_struct, run)

                for plugin in plugins:
                    if plugin.selected:
                        plugin.loop()

        step += sparse

    _close_h5(field_h5, mom_h5_files)
    return last_time


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _skip_to_step(
    field_reader: FortranBinaryReader | None,
    mom_readers: list[FortranBinaryReader | None],
    step: int,
    state: DiagState,
    run: int,
) -> None:
    """Skip to a given step in binary files by seeking."""
    par = state.par
    prec_single = (
        par.prec_single[run]
        if par.prec_single is not None and run < len(par.prec_single)
        else False
    )
    prec_bytes = 4 if prec_single else 8
    complex_bytes = 2 * prec_bytes
    nkx = par.nkx0
    nky_file = par.nky0 - par.ky0_ind  # Actual modes in the data file
    nz = par.nz0

    if field_reader is not None:
        entry_bytes = complex_bytes * nkx * nky_file * nz + 8
        time_bytes = prec_bytes + 8
        step_bytes = time_bytes + entry_bytes * par.n_fields
        field_reader.seek(step * step_bytes)

    for reader in mom_readers:
        if reader is not None:
            entry_bytes = complex_bytes * nkx * nky_file * nz + 8
            time_bytes = prec_bytes + 8
            step_bytes = time_bytes + entry_bytes * par.n_moms
            reader.seek(step * step_bytes)


def _close_readers(
    field_reader: FortranBinaryReader | None,
    mom_readers: list[FortranBinaryReader | None],
) -> None:
    """Close all open binary readers."""
    if field_reader is not None:
        field_reader.close()
    for reader in mom_readers:
        if reader is not None:
            reader.close()


def _close_h5(field_h5: Any, mom_h5_files: list[Any]) -> None:
    """Close all open HDF5 files."""
    if field_h5 is not None:
        field_h5.close()
    for f in mom_h5_files:
        if f is not None:
            f.close()


def lcm(a: int, b: int) -> int:
    """Least common multiple of two integers."""
    return abs(a * b) // math.gcd(a, b)
