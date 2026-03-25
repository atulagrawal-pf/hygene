"""Grid computation for GENE diagnostics.

Transpiled from IDL data_struct.pro: grid-related code in read_par and
set_series_lengths.
"""

from __future__ import annotations

import math

import numpy as np
from hygene.gene_reader.core.state import DiagState


def compute_grids(state: DiagState) -> None:
    """Compute kx, ky, z grid arrays from parameters.

    This is called after read_par to set up the grid arrays in state.par. The grids are
    already computed during read_par, so this function is mainly for recomputation if
    parameters change.
    """
    par = state.par

    # ky array
    if par.nky0 > 0:
        par.ky = par.kymin * np.arange(par.nky0, dtype=np.float64)
    else:
        par.ky = np.array([0.0])

    # z array
    if par.nz0 > 0:
        par.z = math.pi * (-par.n_pol + 2.0 * par.n_pol / par.nz0 * np.arange(par.nz0))
        if par.nz0 % 2 != 0:
            par.z += math.pi * par.n_pol / par.nz0
    else:
        par.z = np.array([0.0])

    # lxarr
    par.lxarr = np.zeros(max(par.nky0, 1), dtype=np.float64)
    if abs(par.shat) > 1e-3 and par.nky0 > 0:
        if par.adapt_lx:
            par.lxarr[0] = par.lx
            if par.nky0 > 1:
                par.lxarr[1:] = 1.0 / (abs(par.shat) * par.ky[1:])
        else:
            par.lxarr[:] = par.lx
    else:
        par.lxarr[:] = par.lx

    # kx array
    if par.nkx0 > 0 and par.nky0 > 0:
        par.kx = np.zeros((par.nkx0, par.nky0), dtype=np.float64)
        if par.nkx0 > 1:
            for ikx in range(par.nkx0 // 2 + 1):
                par.kx[ikx, :] = par.kx_center
                finite = par.lxarr != 0.0
                if np.any(finite):
                    par.kx[ikx, finite] = (
                        2.0 * math.pi / par.lxarr[finite] * ikx + par.kx_center
                    )
            for ikx in range(par.nkx0 // 2 + 1, par.nkx0):
                par.kx[ikx, :] = -par.kx[par.nkx0 - ikx, :] + 2.0 * par.kx_center
        elif par.kx0_ind > 0:
            finite = par.lxarr != 0.0
            if np.any(finite):
                par.kx[0, finite] = 2.0 * math.pi / par.lxarr[finite] * par.kx0_ind
        else:
            par.kx[:, :] = par.kx_center
    else:
        par.kx = np.array([[par.kx_center]])


def set_series_lengths(state: DiagState) -> None:
    """Compute renormalized grid lengths for the series.

    Transpiled from IDL set_series_lengths in data_struct.pro. This converts from GENE-
    normalized to physical units using reference values.
    """
    par = state.par
    series = state.series

    rho_ref = math.sqrt(series.mref * series.Tref / series.Qref) / series.Bref

    series.kymin = par.kymin / rho_ref if rho_ref != 0 else par.kymin
    series.ly = par.ly * rho_ref
    series.lx = par.lx * rho_ref

    if par.x_local:
        series.dx = float(series.lx) / par.nx0 if par.nx0 > 0 else 0.0
    else:
        series.dx = float(series.lx) / (par.nx0 - 1) if par.nx0 > 1 else 0.0
    series.dy = float(series.ly) / par.ny0 if par.ny0 > 0 else 0.0

    # ky array
    series.ky = series.kymin * np.arange(par.nky0, dtype=np.float64)

    # lxarr
    series.lxarr = np.zeros(max(par.nky0, 1), dtype=np.float64)
    if abs(par.shat) > 1e-3 and par.nky0 > 0:
        if par.adapt_lx:
            series.lxarr[0] = par.lx
            if par.nky0 > 1:
                series.lxarr[1:] = 1.0 / (abs(par.shat) * series.ky[1:])
        else:
            series.lxarr[:] = series.lx
    else:
        series.lxarr[:] = series.lx

    # kx array
    series.kx = np.zeros((par.nkx0, par.nky0), dtype=np.float64)
    kx_center_phys = par.kx_center / rho_ref if rho_ref != 0 else par.kx_center

    if par.nkx0 > 1:
        for ikx in range(par.nkx0 // 2 + 1):
            series.kx[ikx, :] = kx_center_phys
            finite = series.lxarr != 0.0
            if np.any(finite):
                series.kx[ikx, finite] = (
                    2.0 * math.pi / series.lxarr[finite] * ikx + kx_center_phys
                )
        for ikx in range(par.nkx0 // 2 + 1, par.nkx0):
            series.kx[ikx, :] = -series.kx[par.nkx0 - ikx, :] + 2.0 * kx_center_phys
    elif par.nkx0 == 1:
        if par.kx0_ind > 0:
            finite = series.lxarr != 0.0
            if np.any(finite):
                series.kx[0, finite] = (
                    2.0 * math.pi / series.lxarr[finite] * par.kx0_ind
                )
        else:
            series.kx[:, :] = kx_center_phys
