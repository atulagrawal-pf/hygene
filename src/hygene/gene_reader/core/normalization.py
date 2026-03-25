"""Reference value computation and normalization utilities.

Handles the mapping between GENE-normalized units and physical (SI) units using
experimental reference values (Tref, Lref, Bref, mref, nref, Qref).
"""

from __future__ import annotations

import math

from hygene.gene_reader.core.state import DiagState


def set_reference_values(
    state: DiagState,
    Tref: float | None = None,
    Lref: float | None = None,
    mref: float | None = None,
) -> None:
    """Set series reference values from user selection or defaults.

    The series reference values are dimensionless normalization factors,
    NOT SI values. They default to 1.0 to produce gyroBohm-normalized
    output, matching IDL behavior. The actual SI reference values remain
    in par.Tref, par.nref, etc.

    When a reference species is selected (Tref != None), the series values
    become ratios relative to that species.

    Parameters
    ----------
    state : DiagState
    Tref : optional override for reference temperature ratio
    Lref : optional override for reference length ratio
    mref : optional override for reference mass ratio
    """
    par = state.par
    series = state.series

    # Default: all 1.0 for gyroBohm-normalized output (like IDL)
    # When Tref/Lref/mref are specified, they are ratios, not SI values
    series.Tref = Tref if Tref is not None else 1.0
    series.Lref = Lref if Lref is not None else 1.0
    series.mref = mref if mref is not None else 1.0
    series.nref = 1.0
    series.Qref = 1.0
    series.Bref = 1.0

    # Update label strings
    if Tref is not None:
        # For SI display, multiply ratio by par.Tref
        series.Tref_str = f"T = {Tref * par.Tref:.0f} eV"
    else:
        series.Tref_str = r"T$_\mathrm{ref}$"

    if Lref is not None:
        series.Lref_str = f"L = {Lref * par.Lref:.3f} m"
    else:
        series.Lref_str = r"L$_\mathrm{ref}$"

    if mref is not None:
        series.mref_str = f"m = {mref * par.mref:.2e} kg"
    else:
        series.mref_str = r"m$_\mathrm{ref}$"


def cref(state: DiagState) -> float:
    """Thermal velocity c_ref = sqrt(T_ref * q_ref / m_ref) [m/s]."""
    s = state.series
    return math.sqrt(s.Tref * s.Qref / s.mref)


def rhoref(state: DiagState) -> float:
    """Larmor radius rho_ref = sqrt(m_ref * T_ref / q_ref) / B_ref [m]."""
    s = state.series
    return math.sqrt(s.mref * s.Tref / s.Qref) / s.Bref


def gyrofrequency(state: DiagState) -> float:
    """Gyrofrequency Omega_ref = q_ref * B_ref / m_ref [rad/s]."""
    s = state.series
    return s.Qref * s.Bref / s.mref


def to_physical_length(x_norm: float, state: DiagState) -> float:
    """Convert GENE-normalized length to physical [m]."""
    return x_norm * rhoref(state)


def to_physical_time(t_norm: float, state: DiagState) -> float:
    """Convert GENE-normalized time to physical [s]."""
    return t_norm * state.series.Lref / cref(state)


def to_physical_frequency(omega_norm: float, state: DiagState) -> float:
    """Convert GENE-normalized frequency to physical [rad/s]."""
    return omega_norm * cref(state) / state.series.Lref
