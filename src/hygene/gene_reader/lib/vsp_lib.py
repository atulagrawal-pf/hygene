"""Velocity-space (vsp) data loop library.

Transpiled from IDL vsp_lib.pro (714 lines). Contains functions for reading,
renormalizing, and processing GENE velocity-space diagnostics.

The vsp file contains velocity-space-resolved transport flux data per species:
  G_es, G_em, Q_es, Q_em, sqrt(<|f|^2>)
with shape (nz0, nv0, nw0, n_spec, 5) per time step.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from hygene.gene_reader.core.state import DiagState
from hygene.gene_reader.io.binary_reader import FortranBinaryReader
from hygene.gene_reader.io.file_path import FilePath, get_file_path
from hygene.gene_reader.lib.data_loop import call_diags
from hygene.gene_reader.lib.nrg_lib import time_renorm
from hygene.gene_reader.lib.tools import rm0es

# ---------------------------------------------------------------------------
# Renormalization
# ---------------------------------------------------------------------------


def vsp_renorm(state: DiagState, var: int) -> float:
    """Renormalization factor for vsp quantity *var*.

    Mirrors IDL vsp_renorm. The variable index *var* is taken modulo 8
    (repeats per species). Only vars 0-4 are defined.

    Parameters
    ----------
    state : DiagState
    var : vsp variable index (0-4 within each species block)

    Returns
    -------
    Multiplicative factor to convert code units -> physical.
    """
    s = state.series
    Lref = s.Lref
    mref = s.mref
    Tref = s.Tref  # eV
    nref = s.nref
    Qref = s.Qref
    Bref = s.Bref

    v_ref = math.sqrt(Tref * Qref / mref)
    rho_ref = math.sqrt(mref * Tref / Qref) / Bref
    D_gb = v_ref * rho_ref**2 / Lref

    col = var % 8
    if col == 0:
        return 1.0 / (D_gb * nref / Lref)  # G_es
    elif col == 1:
        return 1.0 / (D_gb * nref / Lref)  # G_em
    elif col == 2:
        return 1.0 / (D_gb * nref * Tref / Lref)  # Q_es
    elif col == 3:
        return 1.0 / (D_gb * nref * Tref / Lref)  # Q_em
    elif col == 4:
        return 1.0 / (nref / v_ref**3 * rho_ref / Lref)  # sqrt(<|f|^2>)
    else:
        raise ValueError(f"error in vsp_renorm: invalid var index {var}")


# ---------------------------------------------------------------------------
# Label strings
# ---------------------------------------------------------------------------

# Plain labels for vsp quantities
VSP_LABELS = [
    "<G_es>",
    "<G_em>",
    "<Q_es>",
    "<Q_em>",
    "<|f|^2>^(1/2)",
]

# Fancy (mathtext) labels for vsp quantities
VSP_FANCY = [
    r"$\langle\Gamma_\mathrm{es}\rangle$",
    r"$\langle\Gamma_\mathrm{em}\rangle$",
    r"$\langle Q_\mathrm{es}\rangle$",
    r"$\langle Q_\mathrm{em}\rangle$",
    r"$\langle|f|^2\rangle^{1/2}$",
]


def get_vsp_string(
    state: DiagState,
    var_index: int,
    fancy: bool = False,
    units: bool = False,
) -> str:
    """Get the label string for a vsp variable.

    Mirrors IDL get_vsp_string.

    Parameters
    ----------
    state : DiagState
    var_index : vsp column index (0-4)
    fancy : return mathtext label
    units : return label with units (currently empty unit strings)

    Returns
    -------
    Label string
    """
    if var_index < 0 or var_index >= len(VSP_LABELS):
        return f"vsp[{var_index}]"

    # Unit strings are currently empty in the IDL source
    vu = [""] * 5

    if units:
        label = VSP_FANCY[var_index] if fancy else VSP_LABELS[var_index]
        if vu[var_index]:
            return label + " / (" + vu[var_index] + ")"
        return label

    if fancy:
        return VSP_FANCY[var_index]

    return VSP_LABELS[var_index]


# ---------------------------------------------------------------------------
# Gauss-Legendre quadrature
# ---------------------------------------------------------------------------


def gauleg(x1: float, x2: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute Gauss-Legendre abscissas and weights in interval [x1, x2].

    Original Fortran program written by T-M Tran (CRPP, Lausanne).
    Transpiled from IDL gauleg procedure in vsp_lib.pro.

    Parameters
    ----------
    x1 : lower bound
    x2 : upper bound
    n : number of quadrature points

    Returns
    -------
    (knots, weights) tuple of 1D arrays of length n
    """
    x = np.zeros(n, dtype=np.float64)
    w = np.zeros(n, dtype=np.float64)

    m = (n + 1) // 2
    xm = 0.5 * (x2 + x1)
    xl = 0.5 * (x2 - x1)
    eps = np.finfo(np.float64).eps

    for i in range(1, m + 1):
        z = math.cos(math.pi * (i - 0.25) / (n + 0.5))

        while True:
            p1 = 1.0
            p2 = 0.0
            for j in range(1, n + 1):
                p3 = p2
                p2 = p1
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j
            pp = n * (z * p1 - p2) / (z * z - 1.0)
            z1 = z
            z = z1 - p1 / pp
            if abs(z - z1) < eps:
                break

        x[i - 1] = xm - xl * z
        x[n - i] = xm + xl * z
        w[i - 1] = 2.0 * xl / ((1.0 - z * z) * pp * pp)
        w[n - i] = w[i - 1]

    return x, w


# ---------------------------------------------------------------------------
# Gauss-Laguerre quadrature
# ---------------------------------------------------------------------------


def gaulag(x1: float, x2: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute Gauss-Laguerre abscissas and weights, scaled to [x1, x2].

    Adapted from a F77 specfun routine. Computes zeros of the Laguerre
    polynomial Ln(x) in [0, inf) and corresponding weights, then scales
    to the interval [x1, x2].

    Transpiled from IDL gaulag procedure in vsp_lib.pro.

    Parameters
    ----------
    x1 : lower bound (typically 0)
    x2 : upper bound
    n : number of quadrature points

    Returns
    -------
    (knots, weights) tuple of 1D arrays of length n
    """
    x = np.zeros(n, dtype=np.float64)
    w = np.zeros(n, dtype=np.float64)

    hn = 1.0 / n

    for nr in range(1, n + 1):
        z = hn
        if nr > 1:
            z = x[nr - 2] + hn * nr**1.27

        it = 0
        while True:
            it += 1
            z0 = z

            # Product over previous roots
            p = 1.0
            for i in range(1, nr):
                p *= z - x[i - 1]

            # Laguerre polynomial recurrence
            f0 = 1.0
            f1 = 1.0 - z
            pf = f1
            pd = 0.0
            for k in range(2, n + 1):
                pf = ((2.0 * k - 1.0 - z) * f1 - (k - 1.0) * f0) / k
                pd = k / z * (pf - f1)
                f0 = f1
                f1 = pf

            fd = pf / p

            # Deflation sum
            q = 0.0
            for i in range(1, nr):
                wp = 1.0
                for j in range(1, nr):
                    if j != i:
                        wp *= z - x[j - 1]
                q += wp

            gd = (pd - q * fd) / p
            z = z - fd / gd

            if it > 40 or abs((z - z0) / z) <= 1.0e-15:
                break

        x[nr - 1] = z
        w[nr - 1] = 1.0 / (z * pd * pd)

    # Scale weights and knots
    w = w * np.exp(x)
    fac = x2 / np.sum(w)
    x = x * fac
    w = w * fac

    return x, w


# ---------------------------------------------------------------------------
# Mu grid weights and knots
# ---------------------------------------------------------------------------


def get_mu_weights_and_knots(
    state: DiagState,
    lw: float | None = None,
    nw0: int | None = None,
    nw_per_block: int = 4,
    mu_grid_type: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute quadrature weights and knots for mu integration.

    Mirrors IDL GetMuWeightsAndKnots procedure in vsp_lib.pro.

    Parameters
    ----------
    state : DiagState
    lw : velocity-space box width in mu. Defaults to par.lw.
    nw0 : number of mu grid points. Defaults to par.nw0.
    nw_per_block : points per sub-block for blocked quadratures
    mu_grid_type : grid type string. Defaults to par.mu_grid_type.
        Supported: 'equidist', 'eq_vperp', 'gau_leg', 'gau_leg_block',
                   'gau_leg_block_lin', 'gau_lag'

    Returns
    -------
    (weights, knots) tuple of 1D arrays of length nw0
    """
    par = state.par
    if lw is None:
        lw = float(par.lw)
    if nw0 is None:
        nw0 = par.nw0
    if mu_grid_type is None:
        mu_grid_type = par.mu_grid_type.strip()

    weights = np.zeros(nw0, dtype=np.float64)
    knots = np.zeros(nw0, dtype=np.float64)

    if mu_grid_type == "equidist":
        deltamu = lw / nw0
        for i in range(nw0):
            knots[i] = (i + 0.5) * deltamu
            weights[i] = deltamu

    elif mu_grid_type == "eq_vperp":
        deltamu = lw / (nw0 * nw0)
        for i in range(nw0):
            knots[i] = (i - 0.5) * (i - 0.5) * deltamu
            weights[i] = (2 * i - 1) * deltamu

    elif mu_grid_type == "gau_leg":
        knots, weights = gauleg(0.0, lw, nw0)
        # Rest of the integration is added to the last weight
        weights[nw0 - 1] += math.exp(knots[nw0 - 1] - lw)

    elif mu_grid_type == "gau_leg_block":
        ndomain = nw0 // nw_per_block
        if nw0 % nw_per_block != 0:
            raise ValueError("nw0 not divisible by nw_per_block")
        dbl_ub = 0.0
        for i in range(ndomain):
            dbl_lb = dbl_ub
            dbl_ub = lw / ndomain * (i + 1)
            dbl_knots, dbl_weights = gauleg(dbl_lb, dbl_ub, nw_per_block)
            weights[i * nw_per_block : (i + 1) * nw_per_block] = dbl_weights
            knots[i * nw_per_block : (i + 1) * nw_per_block] = dbl_knots

    elif mu_grid_type == "gau_leg_block_lin":
        ndomain = nw0 // nw_per_block
        if nw0 % nw_per_block != 0:
            raise ValueError("nw0 not divisible by nw_per_block")
        sub_lw_norm = 0.0
        for i in range(ndomain):
            sub_lw_norm += float(i + 1)
        dbl_ub = 0.0
        for i in range(ndomain):
            dbl_lb = dbl_ub
            dbl_ub = dbl_ub + lw * float(i + 1) / sub_lw_norm
            dbl_knots, dbl_weights = gauleg(dbl_lb, dbl_ub, nw_per_block)
            weights[i * nw_per_block : (i + 1) * nw_per_block] = dbl_weights
            knots[i * nw_per_block : (i + 1) * nw_per_block] = dbl_knots
        # Rest of the integration is added to the last weight
        weights[nw0 - 1] += math.exp(knots[nw0 - 1] - lw)

    elif mu_grid_type == "gau_lag":
        if nw0 >= 124:
            raise ValueError(
                "Gauss-Laguerre integration is currently not possible for nw0 >= 124."
            )
        knots, weights = gaulag(0.0, lw, nw0)

    else:
        raise ValueError(f"Unknown mu_grid_type: {mu_grid_type}")

    return weights, knots


# ---------------------------------------------------------------------------
# Binary search for vsp time step
# ---------------------------------------------------------------------------


def get_vsp_time(
    state: DiagState,
    run: int,
    get_n_steps: bool = False,
    first: bool = False,
    last: bool = False,
) -> float | int:
    """Read time information from a vsp file via binary search.

    Mirrors IDL get_vsp_time. Supports both binary and HDF5 formats.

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

    file_vsp_result = get_file_path("vsp", state, run=[run])
    file_vsp = (
        file_vsp_result if isinstance(file_vsp_result, FilePath) else file_vsp_result[0]
    )
    if not file_vsp.exist:
        return 0.0

    t_renorm = time_renorm(state)
    single = bool(par.prec_single[run]) if par.prec_single is not None else False

    # HDF5 path
    if par.write_h5:
        try:
            import h5py
        except ImportError:
            print("h5py not available for HDF5 vsp reading")
            return 0

        vsp_path = file_vsp.path[0]
        try:
            with h5py.File(vsp_path, "r") as h5f:
                time_dset = h5f["vsp/time"]
                assert isinstance(time_dset, h5py.Dataset)
                time_arr = np.asarray(time_dset) * t_renorm
                n_steps = int(np.asarray(time_dset.attrs["n_steps"]).flat[0])

                if len(time_arr) != n_steps:
                    print("invalid time array for HDF5 get_vsp_time")
                    return 0

                series.h5_nst_vsp = n_steps

                if get_n_steps:
                    return n_steps

                time_first = float(time_arr[0])
                time_last = float(time_arr[n_steps - 1])

                if first:
                    return time_first
                if last:
                    return time_last

                if time_first > start_time:
                    return 0
                if time_last < start_time:
                    print(f"run {run_label} not in time range")
                    return -2
                if time_last == time_first:
                    print(f"warning: run {run_label} has only one time step")
                    return 0

                # Find first step >= start_time
                step_ind = int(
                    np.searchsorted(
                        time_arr.astype(np.float32), np.float32(start_time), side="left"
                    )
                )
                step_ind = max(step_ind, 0)
                return step_ind
        except Exception as exc:
            print(f"file error occurred in get_vsp_time: {exc}")
            return 0

    # Binary path
    vsp_path = Path(file_vsp.path[0])
    vsp_size = vsp_path.stat().st_size

    prec_bytes = 4 if single else 8
    # content_byte_size: time record already read, this is just the data block
    # IDL: 4LL * (2 - prec_single) * nz0 * nv0 * nw0 * n_spec * 5 + 8
    content_byte_size = prec_bytes * par.nz0 * par.nv0 * par.nw0 * par.n_spec * 5 + 8
    # step_byte_size: content + time record (Fortran markers + data)
    # IDL: content_byte_size + 16 - 4 * prec_single
    time_record_size = 2 * 4 + prec_bytes  # two 4-byte markers + time value
    step_byte_size = content_byte_size + time_record_size

    n_steps = round(vsp_size / step_byte_size)
    pos_last_step = vsp_size - step_byte_size

    if get_n_steps:
        return n_steps

    with FortranBinaryReader(vsp_path, swap_endian=series.swap_endian) as reader:
        # Read first time step
        time_first = float(reader.read_real_record(single=single)[0])
        time_first *= t_renorm

        if first:
            return time_first

        # Save position, skip data, read second step time
        pos_before = reader.position
        pos_after = pos_before + content_byte_size
        reader.seek(pos_after)

        time_second = 0.0
        if not reader.eof:
            time_second = float(reader.read_real_record(single=single)[0])
            time_second *= t_renorm

        # Read last step time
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
            pos_after = pos_before + content_byte_size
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
                pos_after = pos_before + content_byte_size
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

                if not found:
                    print(
                        f"new estimate: {estimated_pos}, "
                        f"{pos_last_step - step_byte_size}"
                    )

        step_pos = round(estimated_pos / step_byte_size)
        return step_pos


# ---------------------------------------------------------------------------
# Jump to vsp step
# ---------------------------------------------------------------------------


def _jump_to_vsp_step(
    state: DiagState,
    run: int,
    jump_step: int,
    reader: FortranBinaryReader,
) -> None:
    """Jump to the desired step in the vsp file.

    Mirrors IDL jump_to_vsp_step procedure.

    Parameters
    ----------
    state : DiagState
    run : run index
    jump_step : step index to jump to (-1 = skip)
    reader : open FortranBinaryReader
    """
    par = state.par
    series = state.series

    if jump_step == -1:
        print("omitting run, not in time range")
        return

    if par.write_h5:
        series.h5_count_vsp = jump_step
        return

    single = bool(par.prec_single[run]) if par.prec_single is not None else False

    # Determine step byte size by reading one complete step

    # Read time record
    reader.read_real_record(single=single)
    # Read data record
    prec_bytes = 4 if single else 8
    par.nz0 * par.nv0 * par.nw0 * state.n_spec_sel * 5
    reader.read_record(f"f{prec_bytes}")

    vsp_step_bytes = reader.position
    reader.seek(0)

    jump_byte = vsp_step_bytes * jump_step
    reader.seek(jump_byte)


# ---------------------------------------------------------------------------
# vsp loop
# ---------------------------------------------------------------------------


def vsp_loop(
    state: DiagState,
    plugins: list,
) -> None:
    """Execute the velocity-space data loop.

    Mirrors IDL vsp_loop. Per run: open vsp file, binary-search the start
    step, read (nz0, nv0, nw0, n_spec, 5) data per time step, apply
    renormalization for vars 0-3, optional kpar filtering, store in
    state.vsp, call plugin loop, free.

    Parameters
    ----------
    state : DiagState
    plugins : list of DiagnosticPlugin instances
    """
    par = state.par
    series = state.series
    cfg = state.cfg

    run_labels = series.run_labels.split(",") if series.run_labels else []
    if not run_labels:
        print("Skipping vsp loop due to missing run labels")
        return

    file_vsp_result = get_file_path("vsp", state)
    file_vsp = (
        file_vsp_result if isinstance(file_vsp_result, FilePath) else file_vsp_result[0]
    )
    if not file_vsp.exist:
        print("Skipping vsp loop due to missing vsp file(s)")
        return

    # HDF5 field name mapping
    vsp_map = ["G_es", "G_em", "Q_es", "Q_em", "<f_>"]

    spec_select = (
        state.spec_select if state.spec_select is not None else list(range(par.n_spec))
    )

    for run in range(len(run_labels)):
        if state.abort_requested.is_set():
            print("loop aborted by user")
            break

        run_label = run_labels[run]
        single = bool(par.prec_single[run]) if par.prec_single is not None else False
        prec_bytes = 4 if single else 8
        dtype_str = "f4" if single else "f8"

        content_byte_size = (
            prec_bytes * par.nz0 * par.nv0 * par.nw0 * par.n_spec * 5 + 8
        )

        reader = None
        h5f = None
        vsp_err = False

        if par.write_h5:
            try:
                import h5py

                vsp_path = file_vsp.path[run]
                if not Path(vsp_path).exists():
                    vsp_err = True
                else:
                    h5f = h5py.File(vsp_path, "r")
                    series.h5_count_field = 0
            except Exception:
                vsp_err = True
        else:
            vsp_path = file_vsp.path[run]
            if not Path(vsp_path).exists():
                vsp_err = True
            else:
                reader = FortranBinaryReader(vsp_path, swap_endian=series.swap_endian)
                reader.open()

        if vsp_err:
            print(f"{file_vsp.path[run]} does not exist")
            return

        # Determine start step
        jump_step = get_vsp_time(state, run)
        end_loop = False

        if isinstance(jump_step, (int, np.integer)) and jump_step < 0:
            end_loop = True
            print(f"omitting run {run_label}")
        else:
            jump_step = int(jump_step)
            if par.write_h5:
                series.h5_count_vsp = jump_step
            elif reader is not None:
                # Jump to step position
                time_record_size = 2 * 4 + prec_bytes
                step_byte_size = content_byte_size + time_record_size
                jump_byte = step_byte_size * jump_step
                reader.seek(jump_byte)

            if jump_step > 0:
                print(f"- starting vsp loop at step {rm0es(jump_step)} -")
            else:
                print("- starting vsp loop -")
            print(f"reading run {run_label}: vsp" + (" (HDF5)" if par.write_h5 else ""))

        end_t = state.end_t
        vsp_time = end_t  # Initialize to enter while loop

        # Check EOF
        if par.write_h5:
            eof_vsp = series.h5_nst_vsp <= series.h5_count_vsp
        else:
            eof_vsp = reader.eof if reader is not None else True

        if eof_vsp:
            if par.write_h5 and h5f is not None:
                h5f.close()
                h5f = None
            elif reader is not None:
                reader.close()
                reader = None

        while not eof_vsp and vsp_time <= end_t and not end_loop:
            if state.abort_requested.is_set():
                print("loop aborted by user")
                break

            # Read time
            if par.write_h5 and h5f is not None:
                step_nr = f"{series.h5_count_vsp:010d}"
                step_loc = f"/vsp/{vsp_map[0]}/{step_nr}/"
                dset = h5f[step_loc]
                vsp_time = float(np.asarray(dset.attrs["time"]).flat[0])
            elif reader is not None:
                time_arr = reader.read_real_record(single=single)
                vsp_time = float(time_arr[0])
                vsp_time *= time_renorm(state)

            # Check time range
            eps_lo = 1.0e-7
            if vsp_time >= state.start_t * (1.0 - eps_lo) and vsp_time < state.end_t * (
                1.0 + eps_lo
            ):
                print(f"time: {rm0es(vsp_time)}")
                series.step_count += 1
                if state.progress_callback is not None:
                    state.progress_callback(series.step_count, 0, "")

                # Read vsp data: shape (nz0, nv0, nw0, n_spec, 5)
                vsp_data = np.zeros(
                    (par.nz0, par.nv0, par.nw0, par.n_spec, 5),
                    dtype=np.float32 if single else np.float64,
                )

                if par.write_h5 and h5f is not None:
                    for v in range(5):
                        step_nr = f"{series.h5_count_vsp:010d}"
                        step_loc = f"/vsp/{vsp_map[v]}/{step_nr}/"
                        dset = h5f[step_loc]
                        vsp_data[:, :, :, :, v] = np.asarray(dset)

                    series.h5_count_vsp += 1
                elif reader is not None:
                    raw = reader.read_record(dtype_str)
                    expected = par.nz0 * par.nv0 * par.nw0 * par.n_spec * 5
                    if raw.size == expected:
                        vsp_data = raw.reshape(
                            (par.nz0, par.nv0, par.nw0, par.n_spec, 5),
                            order="F",
                        )
                    else:
                        print(
                            f"vsp data size mismatch: expected {expected}, "
                            f"got {raw.size}"
                        )

                # Select species subset
                vsp_data = vsp_data[:, :, :, spec_select, :]

                # Optional kpar filtering
                kpar_filter = cfg.kpar_filter
                if kpar_filter >= 0:
                    if kpar_filter < par.nz0 // 2 and par.nz0 > 1:
                        vsp_data_kpar = np.fft.fft(vsp_data, axis=0)
                        if kpar_filter == 0:
                            vsp_data_kpar[1:, :, :, :, :] = 0
                        else:
                            neg_kpar = par.nz0 - kpar_filter
                            vsp_data_kpar[:kpar_filter, :, :, :, :] = 0
                            vsp_data_kpar[kpar_filter + 1 : neg_kpar, :, :, :, :] = 0
                            if kpar_filter != 1:
                                vsp_data_kpar[neg_kpar + 1 :, :, :, :, :] = 0
                        vsp_data = np.fft.ifft(vsp_data_kpar, axis=0).real

                # Apply renormalization for vars 0-3
                for v in range(4):
                    vsp_data[:, :, :, :, v] *= vsp_renorm(state, v)

                # Store on state
                state.vsp = vsp_data
                state.vsp_time = vsp_time

                call_diags(plugins, "loop")

                # Free vsp data
                state.vsp = None

            else:
                # Skip this step
                if par.write_h5:
                    series.h5_count_vsp += 1
                elif reader is not None:
                    pos_before = reader.position
                    pos_after = pos_before + content_byte_size
                    reader.seek(pos_after)

            # Check EOF
            if par.write_h5:
                eof_vsp = series.h5_nst_vsp <= series.h5_count_vsp
            else:
                eof_vsp = reader.eof if reader is not None else True

            if eof_vsp:
                if par.write_h5 and h5f is not None:
                    h5f.close()
                    h5f = None
                elif reader is not None:
                    reader.close()
                    reader = None

        # Clean up if still open
        if par.write_h5 and h5f is not None:
            h5f.close()
        elif reader is not None:
            reader.close()


# ---------------------------------------------------------------------------
# Maxwellian distribution function
# ---------------------------------------------------------------------------


def get_fm(
    state: DiagState,
    v_par: np.ndarray,
    mu: np.ndarray,
) -> np.ndarray:
    """Compute the Maxwellian distribution function (local code).

    Mirrors IDL get_fm function. Returns pi^(-3/2) * exp(-v_abs^2)
    where v_abs = mu * B + v_par^2 (with appropriate broadcasting).

    Parameters
    ----------
    state : DiagState
    v_par : parallel velocity grid, shape (nv0,)
    mu : mu grid, shape (nw0,)

    Returns
    -------
    3D array of shape (nz0, nv0, nw0) with the Maxwellian distribution.
    """
    geom = state.series.geom

    if geom is None or geom.Bfield is None:
        raise ValueError("geometry data (Bfield) not available")

    # Bfield has shape (nz0,) for local code
    bfield = geom.Bfield
    if bfield.ndim > 1:
        bfield = bfield[:, 0]  # Take first radial point for local

    # Broadcast: mu[nw0] * B[nz0] -> (nz0, nw0), then add v_par^2[nv0]
    # Final shape: (nz0, nv0, nw0)
    mu_3d = mu[np.newaxis, np.newaxis, :]  # (1, 1, nw0)
    b_3d = bfield[:, np.newaxis, np.newaxis]  # (nz0, 1, 1)
    vpar_3d = v_par[np.newaxis, :, np.newaxis]  # (1, nv0, 1)

    v_abs = mu_3d * b_3d + vpar_3d**2

    return math.pi ** (-1.5) * np.exp(-v_abs)
