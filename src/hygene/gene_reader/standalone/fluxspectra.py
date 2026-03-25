"""Standalone flux spectra diagnostic for GENE.

Computes electrostatic and electromagnetic particle (Gamma), heat (Q),
and momentum (Pi) flux spectra decomposed in ky and kx wavenumber space.

Usage:
    from hygene.gene_reader.standalone.fluxspectra import compute_flux_spectra, plot_flux_spectra

    result = compute_flux_spectra("/path/to/gene/run")
    plot_flux_spectra(result)
"""  # noqa: E501

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from hygene.gene_reader.cli import runner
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
from hygene.gene_reader.lib.tools import TimeAverage

# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


@dataclass
class SpeciesFluxSpectra:
    """Flux spectra for a single species."""

    name: str
    spectra_ky: dict[str, np.ndarray] = field(default_factory=dict)
    spectra_kx: dict[str, np.ndarray] = field(default_factory=dict)
    total_fluxes: dict[str, float] = field(default_factory=dict)


@dataclass
class FluxSpectraResult:
    """Output of compute_flux_spectra."""

    ky: np.ndarray
    kx: np.ndarray
    species: list[SpeciesFluxSpectra]
    n_steps: int = 0
    start_t: float = 0.0
    end_t: float = 0.0
    with_em: bool = False
    norm_projection: bool = False


# ---------------------------------------------------------------------------
# Spectrum reduction (from fluxspectra.py plugin)
# ---------------------------------------------------------------------------


def _calc_x_spectrum(
    par: Any,
    var: np.ndarray,
    geom: Any,
    x_local: bool,
) -> np.ndarray:
    """Reduce 3D (kx, ky, z) cross-spectrum to 1D kx spectrum.

    Sums over ky modes accounting for Hermitian symmetry, weights by Jacobian, and
    averages over z.  Returns real part.
    """
    nkx0 = par.nkx0
    nkx0o2 = nkx0 // 2
    nky0 = par.nky0
    nz0 = par.nz0

    tempspecx = np.zeros((nkx0o2 + 1, nz0), dtype=complex)

    # kx = 0
    tempspecx[0, :] = var[0, 0, :]
    if nky0 > 1:
        tempspecx[0, :] += 2.0 * np.sum(var[0, 1:nky0, :], axis=0)

    # Interior kx modes: combine +kx and -kx
    for x in range(1, nkx0o2):
        tempspecx[x, :] = 2.0 * var[x, 0, :]
        if nky0 > 1:
            tempspecx[x, :] += 2.0 * np.sum(
                var[x, 1:nky0, :] + var[nkx0 - x, 1:nky0, :], axis=0
            )

    # Nyquist kx mode
    tempspecx[nkx0o2, :] = var[nkx0o2, 0, :]
    if nky0 > 1:
        tempspecx[nkx0o2, :] += 2.0 * np.sum(var[nkx0o2, 1:nky0, :], axis=0)

    # Weight by Jacobian
    jac = geom.jac_norm
    if jac is not None:
        if x_local:
            tempspecx *= jac[np.newaxis, :]
        else:
            tempspecx *= jac[: nkx0o2 + 1, :]

    if nz0 > 1:
        return np.real(np.sum(tempspecx, axis=1)) / nz0
    return np.real(tempspecx[:, 0])


def _calc_y_spectrum(
    par: Any,
    var: np.ndarray,
    geom: Any,
    x_local: bool,
) -> np.ndarray:
    """Reduce 3D (kx, ky, z) cross-spectrum to 1D ky spectrum."""
    nkx0 = par.nkx0
    nkx0o2 = nkx0 // 2
    nky0 = par.nky0
    nz0 = par.nz0

    tempspecy = np.zeros((nky0, nz0), dtype=complex)

    if x_local:
        tempspecy[0, :] = var[0, 0, :] + var[nkx0o2, 0, :]
        if nkx0o2 > 1:
            tempspecy[0, :] += 2.0 * np.sum(var[1:nkx0o2, 0, :], axis=0)
        if nky0 > 1:
            tempspecy[1:nky0, :] = 2.0 * np.sum(var[:, 1:nky0, :], axis=0)

        jac = geom.jac_norm
        if jac is not None:
            tempspecy *= jac[np.newaxis, :]
    else:
        jac = geom.jac_norm if geom.jac_norm is not None else np.ones((nkx0, nz0))

        tempspecy[0, :] = var[0, 0, :] + var[nkx0o2, 0, :]
        if nkx0o2 > 1:
            tempspecy[0, :] += 2.0 * np.sum(
                var[1:nkx0o2, 0, :] * jac[1:nkx0o2, :], axis=0
            )
        if nky0 > 1:
            jac_3d = jac[:nkx0, np.newaxis, :]
            tempspecy[1:nky0, :] = 2.0 * np.sum(var[:, 1:nky0, :] * jac_3d, axis=0)

    if nz0 > 1:
        return np.real(np.sum(tempspecy, axis=1)) / nz0
    return np.real(tempspecy[:, 0])


# ---------------------------------------------------------------------------
# Normalization helpers
# ---------------------------------------------------------------------------


def _compute_area_ref(state: DiagState, norm_proj: bool) -> float:
    """Reference area for SI unit conversion."""
    par = state.par
    series = state.series
    geom = series.geom

    # NOTE: IDL original multiplied by n_pol here, but the flux surface area
    # should not depend on n_pol (the number of poloidal turns in the
    # parallel domain).  The (2*pi)^2 factor already accounts for the full
    # poloidal and toroidal integration range.
    area_ref = (2.0 * np.pi) ** 2 * (par.Lref / series.Lref) ** 2
    if geom is not None:
        C_y = abs(geom.C_y) if hasattr(geom, "C_y") else 1.0
        area_ref *= C_y
        if geom.jacobian is not None:
            if norm_proj and geom.gxx is not None:
                gxx_safe = np.maximum(geom.gxx, 1e-30)
                area_ref *= np.mean(geom.jacobian * np.sqrt(gxx_safe))
            else:
                area_ref *= np.mean(geom.jacobian)

    return float(area_ref)


def _compute_norm_factors(
    state: DiagState,
    area_ref: float,
    momentum: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute gyroBohm normalization factors for SI fluxes.

    Returns (norm_Gamma_Q, norm_Gamma_Q_A).
    """
    par = state.par
    series = state.series
    eps_r = np.finfo(np.float64).eps

    if par.mref == 0.0:
        mref = 2.0 * 1.6726231e-27  # deuterium
        for sp in state.species:
            if abs(sp.charge + 1.0) < eps_r:
                mref = 1.0 / sp.mass * 9.1e-31
                break
    else:
        mref = par.mref

    series_mref = series.mref if series.mref != 0.0 else 1.0

    v_norm = math.sqrt(par.Tref * par.Qref / mref) / math.sqrt(
        series.Tref * series.Qref / series_mref
    )
    rho_norm = (
        math.sqrt(mref * par.Tref / par.Qref)
        / par.Bref
        / math.sqrt(series_mref * series.Tref / series.Qref)
        * series.Bref
    )
    D_gb_norm = v_norm * rho_norm**2 / (par.Lref / series.Lref)

    norm_GQ = D_gb_norm * par.nref / series.nref * series.Lref / par.Lref
    norm_Gamma_Q = np.array(
        [
            norm_GQ,
            norm_GQ * par.Tref / series.Tref * par.Qref / series.Qref,
            norm_GQ * mref * v_norm,
        ]
    )

    norm_Gamma_Q_A = (
        norm_Gamma_Q
        * area_ref
        * np.array(
            [
                1e-3 * par.Qref / series.Qref,  # MW/keV
                1e-6,  # MW
                1.0,  # J
            ]
        )
    )

    return norm_Gamma_Q, norm_Gamma_Q_A


# ---------------------------------------------------------------------------
# Flux labels
# ---------------------------------------------------------------------------

_ES_LABELS = ("Gamma_es", "Q_es")
_EM_LABELS = ("Gamma_em", "Q_em")
_PI_ES_LABEL = "Pi_es"
_PI_EM_LABEL = "Pi_em"


def _flux_keys(with_em: bool, momentum: bool) -> list[str]:
    """Ordered list of flux channel keys."""
    keys: list[str] = list(_ES_LABELS)
    if with_em:
        keys.extend(_EM_LABELS)
    if momentum:
        keys.append(_PI_ES_LABEL)
        if with_em:
            keys.append(_PI_EM_LABEL)
    return keys


# ---------------------------------------------------------------------------
# Single-step flux computation
# ---------------------------------------------------------------------------


def _compute_step_spectra(
    state: DiagState,
    mom: MomStruct,
    *,
    with_em: bool,
    momentum: bool,
    norm_proj: bool,
    proj_fac: Any,
) -> tuple[list[dict[str, np.ndarray]], list[dict[str, np.ndarray]]]:
    """Compute ky and kx flux spectra for one time step, all species.

    Returns (list_of_spectra_ky, list_of_spectra_kx), one dict per species.
    """
    par = state.par
    series = state.series
    geom = series.geom

    nf = par.n_fields
    n_moms_base = 9 if nf > 2 else 6
    nkx0o2 = par.nkx0 // 2
    n_spec = state.n_spec_sel
    spec_select = state.spec_select or list(range(par.n_spec))

    with_Bpar_moms = with_em and nf > 2 and par.n_moms > 6
    keys = _flux_keys(with_em, momentum)

    # ExB velocity: ve_x = -i * ky * phi * proj_fac
    ky_3d = (
        series.ky[np.newaxis, :, np.newaxis]
        if series.ky is not None
        else np.zeros((1, par.nky0, 1))
    )
    phi = mom.kxky.get((0, 0))
    if phi is None:
        empty_ky = {k: np.zeros(par.nky0) for k in keys}
        empty_kx = {k: np.zeros(nkx0o2 + 1) for k in keys}
        return [empty_ky] * n_spec, [empty_kx] * n_spec

    C_xy: float | np.ndarray = 1.0
    if par.x_local:
        C_xy_fac = -1.0
    else:
        C_xy = geom.C_xy if geom is not None and geom.C_xy != 0 else 1.0
        C_xy_fac = -1.0 / C_xy
        if isinstance(C_xy_fac, np.ndarray):
            C_xy_fac = C_xy_fac.reshape(par.nkx0, 1, 1) * np.ones(
                (par.nkx0, par.nky0, par.nz0)
            )

    ve_x = 1j * C_xy_fac * ky_3d * phi * proj_fac

    # Electromagnetic: B_x = i * ky * Apar * proj_fac
    B_x = None
    if with_em:
        apar = mom.kxky.get((0, 1))
        if apar is not None:
            if par.x_local:
                C_xy_fac_em = 1.0
            else:
                C_xy_fac_em = (
                    1.0 / C_xy if isinstance(C_xy, (int, float)) else 1.0 / C_xy
                )
                if isinstance(C_xy_fac_em, np.ndarray):
                    C_xy_fac_em = C_xy_fac_em.reshape(par.nkx0, 1, 1) * np.ones(
                        (par.nkx0, par.nky0, par.nz0)
                    )
            B_x = 1j * C_xy_fac_em * ky_3d * apar * proj_fac

    # Bpar contributions
    dBpar_dy = None
    if with_Bpar_moms:
        bpar = mom.kxky.get((0, 2))
        if bpar is not None and geom is not None and geom.Bfield is not None:
            dBpar_dy = (
                1j
                * ky_3d
                * bpar
                / series.Bref
                / geom.Bfield[np.newaxis, np.newaxis, :]
                * proj_fac
            )

    results_ky: list[dict[str, np.ndarray]] = []
    results_kx: list[dict[str, np.ndarray]] = []

    for isp in range(n_spec):
        sp = spec_select[isp] if isp < len(spec_select) else isp
        species = state.species[sp] if sp < len(state.species) else None
        if species is None:
            results_ky.append({k: np.zeros(par.nky0) for k in keys})
            results_kx.append({k: np.zeros(nkx0o2 + 1) for k in keys})
            continue

        spec_ky: dict[str, np.ndarray] = {}
        spec_kx: dict[str, np.ndarray] = {}

        for j in range(par.n_moms // n_moms_base):
            jmod = nf + n_moms_base * j

            n1 = mom.kxky.get((isp, jmod))
            Tpar1 = mom.kxky.get((isp, jmod + 1))
            Tperp1 = mom.kxky.get((isp, jmod + 2))
            qpar1 = mom.kxky.get((isp, jmod + 3))
            qperp1 = mom.kxky.get((isp, jmod + 4))
            upar1 = mom.kxky.get((isp, jmod + 5))

            # --- Electrostatic ---

            # Gamma_es = <n* ve_x> * n0
            if n1 is not None:
                cross = np.conj(n1) * ve_x
                gy = _calc_y_spectrum(par, cross, geom, par.x_local) * species.dens
                gx = _calc_x_spectrum(par, cross, geom, par.x_local) * species.dens
                spec_ky["Gamma_es"] = spec_ky.get("Gamma_es", np.zeros(par.nky0)) + gy
                spec_kx["Gamma_es"] = spec_kx.get("Gamma_es", np.zeros(nkx0o2 + 1)) + gx

            # Q_es
            if n1 is not None and Tpar1 is not None and Tperp1 is not None:
                q_content = (
                    0.5 * Tpar1 * series.nref
                    + Tperp1 * series.nref
                    + 1.5 * n1 * series.Tref
                )
                cross = np.conj(q_content) * ve_x
                q_fac = species.dens * species.temp * series.Qref
                spec_ky["Q_es"] = spec_ky.get("Q_es", np.zeros(par.nky0)) + (
                    _calc_y_spectrum(par, cross, geom, par.x_local) * q_fac
                )
                spec_kx["Q_es"] = spec_kx.get("Q_es", np.zeros(nkx0o2 + 1)) + (
                    _calc_x_spectrum(par, cross, geom, par.x_local) * q_fac
                )

            # Pi_es
            if momentum and upar1 is not None:
                cross = np.conj(upar1) * ve_x
                p_fac = species.dens * species.mass
                spec_ky["Pi_es"] = spec_ky.get("Pi_es", np.zeros(par.nky0)) + (
                    _calc_y_spectrum(par, cross, geom, par.x_local) * p_fac
                )
                spec_kx["Pi_es"] = spec_kx.get("Pi_es", np.zeros(nkx0o2 + 1)) + (
                    _calc_x_spectrum(par, cross, geom, par.x_local) * p_fac
                )

            # --- Electromagnetic ---

            if with_em and B_x is not None:
                if not with_Bpar_moms:
                    # Gamma_em = <upar* B_x> * n0
                    if upar1 is not None:
                        cross = np.conj(upar1) * B_x
                        spec_ky["Gamma_em"] = spec_ky.get(
                            "Gamma_em", np.zeros(par.nky0)
                        ) + (
                            _calc_y_spectrum(par, cross, geom, par.x_local)
                            * species.dens
                        )
                        spec_kx["Gamma_em"] = spec_kx.get(
                            "Gamma_em", np.zeros(nkx0o2 + 1)
                        ) + (
                            _calc_x_spectrum(par, cross, geom, par.x_local)
                            * species.dens
                        )

                    # Q_em = <(qpar + qperp)* B_x> * n0*T0
                    if qpar1 is not None and qperp1 is not None:
                        cross = np.conj(qpar1 + qperp1) * B_x
                        q_fac = species.dens * species.temp
                        spec_ky["Q_em"] = spec_ky.get("Q_em", np.zeros(par.nky0)) + (
                            _calc_y_spectrum(par, cross, geom, par.x_local) * q_fac
                        )
                        spec_kx["Q_em"] = spec_kx.get("Q_em", np.zeros(nkx0o2 + 1)) + (
                            _calc_x_spectrum(par, cross, geom, par.x_local) * q_fac
                        )
                else:
                    densI1 = mom.kxky.get((isp, jmod + 6))
                    TparI1 = mom.kxky.get((isp, jmod + 7))
                    TperpI1 = mom.kxky.get((isp, jmod + 8))

                    # Gamma_em with Bpar
                    if (
                        upar1 is not None
                        and densI1 is not None
                        and dBpar_dy is not None
                    ):
                        cross = np.conj(upar1) * B_x * species.dens - np.conj(
                            densI1
                        ) * dBpar_dy * (species.temp * species.dens / species.charge)
                        spec_ky["Gamma_em"] = spec_ky.get(
                            "Gamma_em", np.zeros(par.nky0)
                        ) + (_calc_y_spectrum(par, cross, geom, par.x_local))
                        spec_kx["Gamma_em"] = spec_kx.get(
                            "Gamma_em", np.zeros(nkx0o2 + 1)
                        ) + (_calc_x_spectrum(par, cross, geom, par.x_local))

                    # Q_em with Bpar
                    if (
                        qpar1 is not None
                        and qperp1 is not None
                        and TparI1 is not None
                        and TperpI1 is not None
                        and dBpar_dy is not None
                    ):
                        cross = np.conj(qpar1 + qperp1) * B_x * (
                            species.dens * species.temp
                        ) - np.conj(TparI1 + TperpI1) * dBpar_dy * (
                            species.temp**2 * species.dens / species.charge
                        )
                        spec_ky["Q_em"] = spec_ky.get("Q_em", np.zeros(par.nky0)) + (
                            _calc_y_spectrum(par, cross, geom, par.x_local)
                        )
                        spec_kx["Q_em"] = spec_kx.get("Q_em", np.zeros(nkx0o2 + 1)) + (
                            _calc_x_spectrum(par, cross, geom, par.x_local)
                        )

                # Pi_em
                if momentum and Tpar1 is not None and n1 is not None:
                    cross = np.conj(Tpar1 * series.nref + n1 * series.Tref) * B_x
                    p_fac = species.dens * species.temp
                    spec_ky["Pi_em"] = spec_ky.get("Pi_em", np.zeros(par.nky0)) + (
                        _calc_y_spectrum(par, cross, geom, par.x_local) * p_fac
                    )
                    spec_kx["Pi_em"] = spec_kx.get("Pi_em", np.zeros(nkx0o2 + 1)) + (
                        _calc_x_spectrum(par, cross, geom, par.x_local) * p_fac
                    )

        # Fill missing keys with zeros
        for k in keys:
            spec_ky.setdefault(k, np.zeros(par.nky0))
            spec_kx.setdefault(k, np.zeros(nkx0o2 + 1))

        results_ky.append(spec_ky)
        results_kx.append(spec_kx)

    return results_ky, results_kx


# ---------------------------------------------------------------------------
# Data loop
# ---------------------------------------------------------------------------


def _run_data_loop(
    state: DiagState,
    *,
    with_em: bool,
    momentum: bool,
    norm_proj: bool,
    proj_fac: Any,
) -> tuple[list[dict[str, np.ndarray]], list[dict[str, np.ndarray]], int]:
    """Iterate over time steps, accumulate time-averaged spectra.

    Returns (avg_spectra_ky, avg_spectra_kx, n_steps) per species.
    """
    par = state.par
    series = state.series
    req = series.request_mom
    keys = _flux_keys(with_em, momentum)

    if req is None or np.sum(req) == 0:
        raise RuntimeError("No field/moment data requested")

    spec_select = state.spec_select or list(range(par.n_spec))
    n_spec = len(spec_select)

    file_field = get_file_path("field", state)
    mom_names = [
        f"mom_{state.species[s].name}" for s in spec_select if s < len(state.species)
    ]
    file_mom = get_file_path(mom_names, state) if mom_names else []

    req_field = int(np.sum(req[: par.n_fields, :]))
    req_mom = int(np.sum(req[par.n_fields : par.n_fields + par.n_moms, :]))

    # Initialize time-average accumulators per species per key
    avg_ky: list[dict[str, TimeAverage]] = [
        {k: TimeAverage() for k in keys} for _ in range(n_spec)
    ]
    avg_kx: list[dict[str, TimeAverage]] = [
        {k: TimeAverage() for k in keys} for _ in range(n_spec)
    ]

    total_steps = 0

    for run in range(series.n_runs):
        mom_struct = MomStruct(state, req)
        state.mom_struct = mom_struct

        if par.write_h5:
            total_steps += _loop_h5(
                state,
                mom_struct,
                run,
                file_field,
                file_mom,
                with_em=with_em,
                momentum=momentum,
                norm_proj=norm_proj,
                proj_fac=proj_fac,
                avg_ky=avg_ky,
                avg_kx=avg_kx,
                req_field=req_field,
                req_mom=req_mom,
            )
        else:
            total_steps += _loop_binary(
                state,
                mom_struct,
                run,
                file_field,
                file_mom,
                with_em=with_em,
                momentum=momentum,
                norm_proj=norm_proj,
                proj_fac=proj_fac,
                avg_ky=avg_ky,
                avg_kx=avg_kx,
                req_field=req_field,
                req_mom=req_mom,
            )

        mom_struct.clear()
        state.mom_struct = None

    # Extract averaged spectra
    out_ky: list[dict[str, np.ndarray]] = []
    out_kx: list[dict[str, np.ndarray]] = []
    for isp in range(n_spec):
        out_ky.append({k: avg_ky[isp][k].get_average() for k in keys})
        out_kx.append({k: avg_kx[isp][k].get_average() for k in keys})

    return out_ky, out_kx, total_steps


def _loop_binary(
    state: DiagState,
    mom_struct: MomStruct,
    run: int,
    file_field,
    file_mom,
    *,
    with_em: bool,
    momentum: bool,
    norm_proj: bool,
    proj_fac: Any,
    avg_ky: list[dict[str, TimeAverage]],
    avg_kx: list[dict[str, TimeAverage]],
    req_field: int,
    req_mom: int,
) -> int:
    """Binary-file data loop for one run.

    Optimized: uses seek to skip past unneeded time steps (sparse > 1)
    instead of reading and discarding their data.
    """
    from hygene.gene_reader.io.binary_reader import FortranBinaryReader

    par = state.par
    series = state.series
    spec_select = state.spec_select or list(range(par.n_spec))

    # Precompute step sizes in bytes for seek-based skipping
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
    entry_bytes = complex_bytes * nkx * nky_file * nz + 8  # data + 2 markers
    time_record_bytes = prec_bytes + 2 * 4  # time + 2 markers
    field_step_bytes = time_record_bytes + entry_bytes * par.n_fields
    mom_step_bytes = time_record_bytes + entry_bytes * par.n_moms

    # Open files and get their sizes for EOF detection without seek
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

    # Determine start step
    jump_step = get_mom_time(state, run)
    if jump_step < 0:
        _close_readers(field_reader, mom_readers)
        return 0

    sparse = state.sparsefac

    # For sparse > 1, skip to (jump_step + sparse - 1) to match IDL behavior:
    # the first processed step is the sparse-th one in the time window.
    effective_start = jump_step + (sparse - 1) if sparse > 1 else jump_step
    if effective_start > 0:
        _skip_to_step_binary(field_reader, mom_readers, effective_start, state, run)

    last_time = -1e20
    steps = 0

    while True:
        # Check EOF using file position vs file size (no seek needed)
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

                step_ky, step_kx = _compute_step_spectra(
                    state,
                    mom_struct,
                    with_em=with_em,
                    momentum=momentum,
                    norm_proj=norm_proj,
                    proj_fac=proj_fac,
                )
                for isp in range(len(step_ky)):
                    for k in step_ky[isp]:
                        avg_ky[isp][k].add(mom_time, step_ky[isp][k])
                        avg_kx[isp][k].add(mom_time, step_kx[isp][k])
                steps += 1

                # Seek past (sparse - 1) steps we don't need
                if sparse > 1:
                    skip = sparse - 1
                    if field_reader is not None:
                        field_reader.seek(
                            skip * field_step_bytes,
                            1,  # relative seek
                        )
                    for r in mom_readers:
                        if r is not None:
                            r.seek(skip * mom_step_bytes, 1)

    _close_readers(field_reader, mom_readers)
    return steps


def _loop_h5(
    state: DiagState,
    mom_struct: MomStruct,
    run: int,
    file_field,
    file_mom,
    *,
    with_em: bool,
    momentum: bool,
    norm_proj: bool,
    proj_fac: Any,
    avg_ky: list[dict[str, TimeAverage]],
    avg_kx: list[dict[str, TimeAverage]],
    req_field: int,
    req_mom: int,
) -> int:
    """HDF5 data loop for one run."""
    import h5py

    par = state.par
    series = state.series
    spec_select = state.spec_select or list(range(par.n_spec))

    # Open files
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
        return 0

    n_steps_total = int(get_mom_time(state, run, get_n_steps=True))
    series.h5_count_field = jump_step
    series.h5_count_mom = jump_step

    sparse = state.sparsefac
    step = jump_step + (sparse - 1) if sparse > 1 else jump_step
    last_time = -1e20
    steps = 0

    while step < n_steps_total:
        series.h5_count_field = step
        series.h5_count_mom = step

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

                step_ky, step_kx = _compute_step_spectra(
                    state,
                    mom_struct,
                    with_em=with_em,
                    momentum=momentum,
                    norm_proj=norm_proj,
                    proj_fac=proj_fac,
                )
                for isp in range(len(step_ky)):
                    for k in step_ky[isp]:
                        avg_ky[isp][k].add(mom_time, step_ky[isp][k])
                        avg_kx[isp][k].add(mom_time, step_kx[isp][k])
                steps += 1

        step += sparse

    _close_h5(field_h5, mom_h5_files)
    return steps


# ---------------------------------------------------------------------------
# File handling helpers
# ---------------------------------------------------------------------------


def _skip_to_step_binary(field_reader, mom_readers, step, state, run):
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


def _close_readers(field_reader, mom_readers):
    if field_reader is not None:
        field_reader.close()
    for r in mom_readers:
        if r is not None:
            r.close()


def _close_h5(field_h5, mom_h5_files):
    if field_h5 is not None:
        field_h5.close()
    for f in mom_h5_files:
        if f is not None:
            f.close()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def compute_flux_spectra(
    data_path: str | Path,
    *,
    start_t: float = 0.0,
    end_t: float = 1e10,
    species: list[int] | None = None,
    norm_projection: bool = False,
    momentum: bool | None = None,
    sparsefac: int = 1,
) -> FluxSpectraResult:
    """Compute time-averaged flux spectra from a GENE run directory.

    Parameters
    ----------
    data_path : path to GENE output directory
    start_t : start of time window (code units a/c_s)
    end_t : end of time window (code units a/c_s)
    species : species indices to include (None = all)
    norm_projection : use normalized contravariant radial unit vector
    momentum : include momentum flux (None = auto-detect from ExBrate/pfsrate)
    sparsefac : only process every Nth time step

    Returns
    -------
    FluxSpectraResult with ky/kx arrays and per-species spectra dicts.
    """
    data_path = str(Path(data_path).resolve())
    if not data_path.endswith("/"):
        data_path += "/"

    # --- Set up state ---
    state = DiagState()
    state.data_path = data_path
    state.start_t = start_t
    state.end_t = end_t
    state.sparsefac = sparsefac

    # Detect runs
    run_labels = _detect_runs(data_path)
    state.series.run_labels = ",".join(run_labels)
    state.series.n_runs = len(run_labels)

    # Detect file format and get parameter file paths
    fp_result_raw = get_file_path("parameters", state, set_fmt=True)
    fp_result = (
        fp_result_raw if isinstance(fp_result_raw, FilePath) else fp_result_raw[0]
    )
    if not fp_result.exist:
        raise FileNotFoundError(f"No GENE parameter file found in {data_path}")

    # Parse parameters
    read_par(state, fp_result.path)

    # Species selection
    if species is not None:
        state.spec_select = species
        state.n_spec_sel = len(species)
    else:
        state.spec_select = list(range(state.par.n_spec))
        state.n_spec_sel = state.par.n_spec

    # Reference values (gyroBohm normalized)
    set_reference_values(state)

    # Renormalized grid quantities
    _set_series_grids(state)

    # Read geometry
    read_geometry(state)

    par = state.par
    geom = state.series.geom

    # Determine EM and momentum
    nf = par.n_fields
    with_em = nf > 1 and par.beta > 1e-5

    if momentum is None:
        momentum_flag = par.ExBrate > 0 or par.pfsrate > 0
    else:
        momentum_flag = momentum

    if momentum_flag and par.n_moms > 12:
        print("fluxspectra: momentum with trapdiag not implemented, disabling")
        momentum_flag = False

    if par.lx == 0:
        raise RuntimeError("ky-dependent lx not supported by fluxspectra")

    # Projection factor
    if norm_projection and geom is not None and geom.gxx is not None:
        gxx_safe = np.maximum(geom.gxx, 1e-30)
        sqrt_gxx = np.sqrt(gxx_safe)
        if par.x_local:
            proj_fac = 1.0 / sqrt_gxx[np.newaxis, np.newaxis, :]
        else:
            proj_fac = 1.0 / sqrt_gxx[:, np.newaxis, :]
    else:
        proj_fac = 1.0

    # Build variable request
    n_moms_base = 9 if nf > 2 else 6
    if with_em:
        vars_needed = list(range(nf + par.n_moms))
    else:
        if par.n_moms == 6:
            vars_needed = [0, nf, nf + 1, nf + 2]
            if momentum_flag:
                vars_needed.append(nf + 5)
        else:
            vars_needed = [0]
            for j in range(par.n_moms // n_moms_base):
                base = nf + n_moms_base * j
                vars_needed.extend([base, base + 1, base + 2])
                if momentum_flag:
                    vars_needed.append(base + 5)

    fft_format(state, kxky=vars_needed)

    # --- Run data loop ---
    out_ky, out_kx, n_steps = _run_data_loop(
        state,
        with_em=with_em,
        momentum=momentum_flag,
        norm_proj=norm_projection,
        proj_fac=proj_fac,
    )

    # --- Build result ---
    series = state.series
    nkx0o2 = par.nkx0 // 2
    kxind = (
        2.0 * np.pi * np.arange(nkx0o2 + 1) / series.lx
        if series.lx > 0
        else np.arange(nkx0o2 + 1, dtype=float)
    )
    kyind = series.ky if series.ky is not None else np.arange(par.nky0, dtype=float)

    spec_select = state.spec_select or list(range(par.n_spec))
    species_results = []
    for isp in range(state.n_spec_sel):
        sp = spec_select[isp]
        sp_name = state.species[sp].name if sp < len(state.species) else f"sp{sp}"

        total = {}
        for k in out_ky[isp]:
            total[k] = float(np.sum(out_ky[isp][k]))

        species_results.append(
            SpeciesFluxSpectra(
                name=sp_name,
                spectra_ky=out_ky[isp],
                spectra_kx=out_kx[isp],
                total_fluxes=total,
            )
        )

    return FluxSpectraResult(
        ky=kyind,
        kx=kxind,
        species=species_results,
        n_steps=n_steps,
        start_t=start_t,
        end_t=end_t,
        with_em=with_em,
        norm_projection=norm_projection,
    )


# ---------------------------------------------------------------------------
# Internal setup helpers
# ---------------------------------------------------------------------------


def _detect_runs(data_path: str) -> list[str]:
    """Detect GENE run labels from parameter files in data_path."""
    dp = Path(data_path)

    # Check for single-run files first
    if (dp / "parameters.dat").exists() or (dp / "parameters").exists():
        if (dp / "parameters.dat").exists():
            continuation_labels = runner._find_continuation_labels(dp)
            return continuation_labels + ["dat"]
        return ["act"]

    # Multi-run: look for parameters_NNNN files
    labels = []
    for f in sorted(dp.glob("parameters_*")):
        label = f.name.replace("parameters_", "")
        if label and not label.endswith(".dat"):
            labels.append(label)

    if not labels:
        # Try NNNN_parameters format
        for f in sorted(dp.glob("*_parameters")):
            label = f.name.replace("_parameters", "")
            if label:
                labels.append(label)

    if not labels:
        # Try parnew_ format
        for f in sorted(dp.glob("parnew_*")):
            label = f.name.replace("parnew_", "")
            if label:
                labels.append(label)

    if not labels:
        # Try subdirectory format
        for d in sorted(dp.glob("run_*")):
            if d.is_dir() and (d / "parameters.dat").exists():
                labels.append(d.name.replace("run_", ""))

    if not labels:
        raise FileNotFoundError(f"No GENE parameter files found in {data_path}")

    return labels


def _set_series_grids(state: DiagState) -> None:
    """Set renormalized grid quantities on the series state."""
    par = state.par
    series = state.series

    # With series.Lref = series.Bref = 1.0 (gyroBohm), these are identity
    series.lx = par.lx
    series.ly = par.ly
    series.dx = par.dx
    series.dy = par.dy
    series.kymin = par.kymin

    if par.ky is not None:
        series.ky = par.ky.copy()
    else:
        series.ky = np.array([0.0])

    if par.kx is not None:
        # For local runs, kx is 2D (nkx0, nky0) but series.kx is 1D
        if par.kx.ndim == 2:
            series.kx = par.kx[:, 0].copy()
        else:
            series.kx = par.kx.copy()

    if par.lxarr is not None:
        series.lxarr = par.lxarr.copy()

    # H5 step counts for first run
    if par.write_h5:
        series.h5_nst_field = int(get_mom_time(state, 0, get_n_steps=True))
        series.h5_nst_mom = series.h5_nst_field


# ---------------------------------------------------------------------------
# Plotting (for testing)
# ---------------------------------------------------------------------------


def plot_flux_spectra(
    result: FluxSpectraResult,
    *,
    figsize: tuple[float, float] = (14, 10),
    save_path: str | None = None,
) -> None:
    """Plot flux spectra for visual verification.

    Creates one figure per species with 6 panels:
    top row: ky log-log, ky log-lin, ky lin-lin
    bottom row: kx log-log, kx log-lin, kx lin-lin

    Parameters
    ----------
    result : output from compute_flux_spectra
    figsize : figure size in inches
    save_path : if set, save figures to this directory
    """
    import matplotlib.pyplot as plt

    for sp in result.species:
        fig, axes = plt.subplots(2, 3, figsize=figsize)
        fig.suptitle(f"Flux spectra - {sp.name} ({result.n_steps} steps)", fontsize=13)

        plot_configs = [
            ("log", "log", "log-log"),
            ("log", "linear", "log-lin"),
            ("linear", "linear", "lin-lin"),
        ]

        for col, (xscale, yscale, label) in enumerate(plot_configs):
            # ky spectra (top row)
            ax = axes[0, col]
            _plot_panel(
                ax,
                result.ky,
                sp.spectra_ky,
                xscale,
                yscale,
                xlabel=r"$k_y \rho$",
                title=f"ky {label}",
            )

            # kx spectra (bottom row)
            ax = axes[1, col]
            _plot_panel(
                ax,
                result.kx,
                sp.spectra_kx,
                xscale,
                yscale,
                xlabel=r"$k_x \rho$",
                title=f"kx {label}",
            )

        fig.tight_layout()

        if save_path is not None:
            out_dir = Path(save_path)
            out_dir.mkdir(parents=True, exist_ok=True)
            fig.savefig(
                out_dir / f"fluxspectra_{sp.name}.png", dpi=150, bbox_inches="tight"
            )

    plt.show()


def _plot_panel(
    ax,
    k: np.ndarray,
    spectra: dict[str, np.ndarray],
    xscale: str,
    yscale: str,
    xlabel: str,
    title: str,
) -> None:
    """Plot one panel of flux spectra."""
    colors = {
        "Gamma_es": "C0",
        "Q_es": "C1",
        "Gamma_em": "C2",
        "Q_em": "C3",
        "Pi_es": "C4",
        "Pi_em": "C5",
    }
    labels = {
        "Gamma_es": r"$\Gamma_\mathrm{es}$",
        "Q_es": r"$Q_\mathrm{es}$",
        "Gamma_em": r"$\Gamma_\mathrm{em}$",
        "Q_em": r"$Q_\mathrm{em}$",
        "Pi_es": r"$\Pi_\mathrm{es}$",
        "Pi_em": r"$\Pi_\mathrm{em}$",
    }

    for key, vals in spectra.items():
        color = colors.get(key, "C6")
        label = labels.get(key, key)

        if yscale == "log":
            # Plot absolute values with dotted, positive with solid
            ax.plot(k, np.abs(vals), color=color, linestyle=":", alpha=0.5)
            pos = vals > 0
            if np.any(pos):
                ax.plot(k[pos], vals[pos], color=color, label=label)
        else:
            ax.plot(k, vals, color=color, label=label)

    ax.set_xscale(xscale)
    if yscale == "log":
        max_val = max(
            (np.max(np.abs(v)) for v in spectra.values() if v.size > 0),
            default=0.0,
        )
        if max_val > 0:
            ax.set_yscale("log")
            ax.set_ylim(bottom=max_val * 1e-5)

    # Avoid log(0) on x-axis
    if xscale == "log" and len(k) > 1 and k[0] == 0:
        ax.set_xlim(left=k[1])

    if yscale != "log":
        ax.axhline(0, color="black", linewidth=0.5)

    ax.set_xlabel(xlabel)
    ax.set_ylabel("flux (gyroBohm)")
    ax.set_title(title)
    ax.legend(fontsize="small")
