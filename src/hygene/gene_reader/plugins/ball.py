"""Ballooning representation diagnostic plugin.

Transpiled from IDL prog/ball.pro (~540 lines).

Plots modes in the ballooning representation by connecting kx modes across the parallel
domain with appropriate phase factors, stretching the mode structure beyond the
simulation box in the parallel (theta) direction.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from hygene.gene_reader.lib.mom_lib import fft_format
from hygene.gene_reader.lib.tools import TimeAverage, get_var_string, rm0es
from hygene.gene_reader.output.device import (
    save_figure,
    save_multipage_pdf,
    save_multipage_ps,
    write_dat,
)
from hygene.gene_reader.plugins.base import (
    DiagInfo,
    DiagnosticPlugin,
    DiagType,
    ExternalVar,
)


def _parse_int(val: Any) -> int:
    try:
        return int(float(val))
    except (ValueError, TypeError):
        return 0


def _parse_int_list(val: Any) -> list[int]:
    if isinstance(val, (list, np.ndarray)):
        return [int(v) for v in val]
    if isinstance(val, str):
        parts = val.replace("[", "").replace("]", "").split(",")
        return [int(v.strip()) for v in parts if v.strip()]
    return [int(float(val))]


def _parse_float_list(val: Any) -> list[float]:
    if isinstance(val, (list, np.ndarray)):
        return [float(v) for v in val]
    if isinstance(val, str):
        parts = val.replace("[", "").replace("]", "").split(",")
        return [float(v.strip()) for v in parts if v.strip()]
    try:
        return [float(val)]
    except (ValueError, TypeError):
        return [-1.0, -1.0]


def _theta_miller(
    R: np.ndarray,
    Z: np.ndarray,
    jacobian: np.ndarray,
    x0: float,
    minor_r: float,
    Lref: float,
    kappa: float,
    zeta: float,
    sign_Ip_CW: int,
) -> np.ndarray:
    """Compute theta in the Miller definition for the Z coordinate.

    Transpiled from IDL ball_theta_miller. Uses Newton iteration to invert the
    squareness relation theta + zeta*sin(2*theta) = B.
    """
    maxit = 10000
    nth = len(Z)

    torR = np.sum(R * jacobian) / np.sum(jacobian)
    torZ = np.sum(Z * jacobian) / np.sum(jacobian)

    diffZ = Z - torZ
    diffR = R - torR

    denom = x0 * minor_r * Lref * kappa
    if abs(denom) < 1e-30:
        return np.zeros(nth)

    # Initial theta from arcsin
    arg = np.clip(diffZ / denom, -1.0, 1.0)
    theta = np.arcsin(arg)

    # Correct quadrants
    mask_neg_z_neg_r = (diffZ < 0) & (diffR < 0)
    mask_pos_z_neg_r = (diffZ >= 0) & (diffR < 0)
    theta[mask_neg_z_neg_r] = -theta[mask_neg_z_neg_r] - np.pi
    theta[mask_pos_z_neg_r] = -theta[mask_pos_z_neg_r] + np.pi

    if sign_Ip_CW * theta[0] > 0:
        theta[0] -= sign_Ip_CW * 2.0 * np.pi

    # Handle non-finite values
    non_finite = ~np.isfinite(theta)
    if np.any(non_finite):
        nf_idx = np.where(non_finite)[0]
        for idx in nf_idx:
            if idx > 0:
                theta[idx] = 0.5 * np.pi * np.sign(theta[idx - 1])
            else:
                theta[idx] = 0.0

    B = theta.copy()
    eps = np.finfo(np.float64).eps

    # Newton iteration to solve theta + zeta*sin(2*theta) = B
    for ith in range(nth):
        for it in range(maxit):
            f = theta[ith] + zeta * np.sin(2.0 * theta[ith]) - B[ith]
            fprime = 1.0 + 2.0 * zeta * np.cos(2.0 * theta[ith])

            if abs(f) < 10.0 * eps:
                break
            if abs(fprime) > 1e-30:
                theta[ith] -= f / fprime
        else:
            print(f"Warning: theta_Miller computation not converged at ith={ith}")

    return theta


class BallPlugin(DiagnosticPlugin):
    """Ballooning representation diagnostic.

    Connects kx modes across the parallel domain with phase factors to construct the
    ballooning mode structure beyond the simulation box boundaries. Requires finite
    magnetic shear (shat != 0).
    """

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.MOM_UNI,
            title="Ballooning modes",
            help_text=(
                "Plots modes in the ballooning representation (stretching "
                "out beyond the parallel box)."
            ),
            ext_vars=[
                ExternalVar(
                    "vars",
                    "variables to be investigated; default: 0",
                    "0",
                ),
                ExternalVar(
                    "range",
                    "relative zoom-in range, e.g., [0.4,0.6]; default: off",
                    "0",
                ),
                ExternalVar(
                    "kyind",
                    "i_ky or [i_ky1,...,i_kyn]; default: lowest non-zero mode",
                    "0",
                ),
                ExternalVar(
                    "n_pod",
                    "set to nonzero integer to plot POD data for n_pod "
                    "modes; set to -1 for maximal n_pod",
                    "0",
                ),
                ExternalVar(
                    "norm",
                    "switch on/off normalization to zero ballooning angle "
                    "which is often used for benchmarks but which is also "
                    "erasing phase information",
                    "0",
                ),
                ExternalVar(
                    "var_ratios",
                    "show pairwise ratios of plot variables; must specify "
                    "even number of vars",
                    "0",
                ),
            ],
        )

    def init(self) -> None:
        state = self.state
        par = state.par
        ev = self.ext_vars
        series = state.series
        geom = series.geom

        # Requires finite shat
        if abs(par.shat) < 1e-5:
            print(
                f"Skipping {self.name}: shat not finite, "
                f"use zprofile diagnostic instead"
            )
            self.selected = False
            return

        # Parse external variables
        vars_raw = ev.get("vars", 0)
        if isinstance(vars_raw, (int, float)):
            vars_list = [int(vars_raw)]
        else:
            vars_list = _parse_int_list(vars_raw)

        range_raw = ev.get("range", 0)
        if isinstance(range_raw, (int, float)) and int(range_raw) == 0:
            plot_range = [-1.0, -1.0]
        else:
            plot_range = _parse_float_list(range_raw)
            if len(plot_range) < 2:
                plot_range = [-1.0, -1.0]
            elif plot_range[0] >= plot_range[1]:
                plot_range = [-1.0, -1.0]

        kyind_raw = ev.get("kyind", 0)
        if isinstance(kyind_raw, (int, float)) and int(kyind_raw) == 0:
            kyind = [par.ky0_ind if par.ky0_ind > 0 else 1]
        else:
            kyind = _parse_int_list(kyind_raw)

        n_pod_raw = ev.get("n_pod", 0)
        n_pod = _parse_int(n_pod_raw)
        use_pod = n_pod != 0

        # IDL: IF NOT KEYWORD_SET(*e.norm) THEN *e.norm = 0
        # Due to IDL's bitwise NOT, this always sets norm=0 regardless of
        # the ext_vars default.  Match that behavior.
        norm_raw = ev.get("norm", 0)
        norm = bool(_parse_int(norm_raw))

        # Same for var_ratios
        var_ratios_raw = ev.get("var_ratios", 0)
        var_ratios = bool(_parse_int(var_ratios_raw))

        # Always plot Re/Im (IDL: reim = 1)
        reim = True

        # Filter out ky indices below ky0_ind
        if par.ky0_ind > 0:
            valid = [k for k in kyind if k >= par.ky0_ind]
            invalid = [k for k in kyind if k < par.ky0_ind]
            if invalid:
                print(f"{self.name}: skipping analysis of ky=0 or dummy modes")
            if valid:
                kyind = valid
            else:
                self.selected = False
                return

        # Check var_ratios parity
        if var_ratios and len(vars_list) % 2 != 0:
            print(f"{self.name}: odd number of variables; not plotting ratios")
            var_ratios = False

        # Compute C_y * q0 / x0 correction
        Cyq0_x0 = 1.0
        if (
            par.magn_geometry != "circular"
            and par.x0 > 0.0
            and par.x0 < 1e10
            and geom is not None
        ):
            Cyq0_x0 = geom.C_y * par.q0 / par.x0

        # Number of meaningful (connected) x modes
        nxmod = ((par.nx0 - 1) // 2) * 2 + 1 if par.x_local else par.nx0

        # Compute ballooning index jbar and phase factors
        jbar = np.array([0])
        nexc = 1
        aux_jbar_fac = np.ones(1, dtype=complex)

        if nxmod > 1:
            sign_shear = -1 if par.shat < 0 else 1
            nexc_sign = sign_shear * par.sign_Ip_CW * par.sign_Bt_CW

            if par.adapt_lx:
                nexc = 1
            else:
                nexc = round(
                    float(par.lx * par.n_pol * abs(par.shat) * par.kymin * abs(Cyq0_x0))
                )
            nexc *= nexc_sign

            # jbar: index from -kx to kx (correcting for FFT alignment)
            jbar = np.zeros(nxmod, dtype=int)
            jbar[0 : nxmod // 2] = par.nx0 // 2 + 1 + np.arange(nxmod // 2)
            jbar[nxmod // 2 :] = np.arange(nxmod - nxmod // 2)

            # Reverse if kx coupled in negative direction
            if nexc_sign < 0:
                jbar = jbar[::-1]

            if reim:
                twopii = 2.0 * np.pi * 1j
                nky = len(kyind)
                shift = np.array([nexc * k for k in kyind], dtype=int)

                # Phase factor per ky for f(kx,ky,z) = f(kx',ky,z+2pi)*phasefac
                phasefac = (-1.0) ** shift * np.exp(
                    twopii
                    * par.n_pol
                    * par.n0_global
                    * par.q0
                    * np.array(kyind, dtype=float)
                )

                aux_jbar_fac = np.zeros((nxmod, nky, par.nz0), dtype=complex)

                for k in range(par.nz0):
                    for j in range(nky):
                        if abs(shift[j]) < 1:
                            # Avoid division by zero; single connection
                            aux_jbar_fac[:, j, k] = 1.0
                            continue

                        # Positive wing: indices > center
                        for ix in range(nxmod // 2 + 1, nxmod):
                            n_conn = (
                                abs((ix - nxmod // 2)) // abs(shift[j])
                                if abs(shift[j]) > 0
                                else 0
                            )
                            aux_jbar_fac[ix, j, k] = np.conj(phasefac[j]) ** n_conn

                        # Negative wing: indices < center
                        for ix in range(nxmod // 2):
                            n_conn = (
                                abs(ix - par.nx0 // 2) // abs(shift[j])
                                if abs(shift[j]) > 0
                                else 0
                            )
                            aux_jbar_fac[ix, j, k] = phasefac[j] ** n_conn

                        # Center: no phase factor
                        aux_jbar_fac[nxmod // 2, j, k] = 1.0

        self.internal_vars.update(
            {
                "n_vars": len(vars_list),
                "vars": vars_list,
                "range": plot_range,
                "kyind": kyind,
                "norm": norm,
                "reim": reim,
                "var_ratios": var_ratios,
                "use_pod": use_pod,
                "n_pod": n_pod,
                "nxmod": nxmod,
                "jbar": jbar,
                "Cyq0_x0": Cyq0_x0,
                "nexc": nexc,
                "aux_jbar_fac": aux_jbar_fac,
                "time_avg": {},  # keyed by (var, ky, sp)
                "varb_steps": [],  # for res_steps / POD mode
            }
        )

        # Request data format
        if par.x_local:
            fft_format(state, kxky=vars_list)
        else:
            fft_format(state, sxky=vars_list)

    def loop(self) -> None:
        state = self.state
        par = state.par
        mom = state.mom_struct
        if mom is None:
            return

        i = self.internal_vars
        nky = len(i["kyind"])
        n_vars = i["n_vars"]
        nxmod = i["nxmod"]
        nz0 = par.nz0
        n_spec = state.n_spec_sel
        jbar = i["jbar"]
        aux = i["aux_jbar_fac"]

        # Output array: shape (nxmod*nz0, nky, n_vars, n_spec)
        varb_temp = np.zeros((nxmod * nz0, nky, n_vars, n_spec), dtype=complex)

        if par.x_local:
            for isp in range(n_spec):
                for v_idx, var in enumerate(i["vars"]):
                    data = mom.kxky.get((isp, var))
                    if data is None:
                        continue
                    for j_ky in range(nky):
                        ky_idx = i["kyind"][j_ky]
                        for ix in range(nxmod):
                            jb = jbar[ix]
                            if jb >= data.shape[0]:
                                continue
                            for iz in range(nz0):
                                idx_flat = ix * nz0 + iz
                                phase = (
                                    aux[ix, j_ky, iz]
                                    if isinstance(aux, np.ndarray) and aux.ndim >= 3
                                    else 1.0
                                )
                                varb_temp[idx_flat, j_ky, v_idx, isp] = (
                                    phase * data[jb, ky_idx, iz]
                                )
        else:
            # Global x: sxky format with Fourier reconstruction
            if par.n0_global != 0:
                print(f"{self.name}: n0_global not implemented in global ball diag")

            nx0_inv = 1.0 / par.nx0
            xvar = -0.5 * par.lx + np.arange(par.nx0) * par.dx

            for isp in range(n_spec):
                for v_idx, var in enumerate(i["vars"]):
                    data = mom.sxky.get((isp, var))
                    if data is None:
                        continue
                    for j_ky in range(nky):
                        ky_idx = i["kyind"][j_ky]
                        for ix in range(nxmod):
                            jb = jbar[ix] if nxmod > 1 else 0
                            exp_fac = np.exp(-2.0 * np.pi * 1j / par.lx * jb * xvar)
                            for iz in range(nz0):
                                idx_flat = ix * nz0 + iz
                                vals = data[:nxmod, ky_idx, iz]
                                varb_temp[idx_flat, j_ky, v_idx, isp] = (
                                    nx0_inv * np.sum(vals * exp_fac[:nxmod])
                                )

        # Accumulate: either store all steps or time-average
        if state.res_steps or i["use_pod"]:
            i["varb_steps"].append((state.mom_time, varb_temp.copy()))
        else:
            # Accumulate into time averager
            for v_idx in range(n_vars):
                for j_ky in range(nky):
                    for isp in range(n_spec):
                        key = (v_idx, j_ky, isp)
                        if key not in i["time_avg"]:
                            i["time_avg"][key] = TimeAverage()
                        i["time_avg"][key].add(
                            state.mom_time,
                            varb_temp[:, j_ky, v_idx, isp],
                        )

    def output(self) -> None:
        import matplotlib.pyplot as plt

        state = self.state
        par = state.par
        series = state.series
        geom = series.geom
        i = self.internal_vars

        nky = len(i["kyind"])
        n_vars = i["n_vars"]
        i["nxmod"]
        nz0 = par.nz0
        n_spec = state.n_spec_sel
        reim = i["reim"]
        use_pod = i["use_pod"]
        n_pod = i["n_pod"]

        # Construct poloidal angle
        R = geom.R if geom is not None and geom.R is not None else np.ones(nz0)
        Z = geom.Z if geom is not None and geom.Z is not None else np.zeros(nz0)
        jacobian = (
            geom.jacobian
            if geom is not None and geom.jacobian is not None
            else np.ones(nz0)
        )

        if par.x_local and par.y_local:
            R_1d = R.ravel() if R.ndim > 1 else R
            Z_1d = Z.ravel() if Z.ndim > 1 else Z
            jac_1d = jacobian.ravel() if jacobian.ndim > 1 else jacobian
        else:
            R_1d = R[0, :] if R.ndim > 1 else R
            Z_1d = Z[0, :] if Z.ndim > 1 else Z
            jac_1d = jacobian[0, :] if jacobian.ndim > 1 else jacobian

        torR = np.sum(R_1d * jac_1d) / np.sum(jac_1d)
        torZ = np.sum(Z_1d * jac_1d) / np.sum(jac_1d)
        theta_pol = np.arctan2(Z_1d - torZ, R_1d - torR)

        if par.sign_Ip_CW * theta_pol[0] > 0:
            theta_pol[0] -= par.sign_Ip_CW * 2.0 * np.pi

        # Miller theta
        with_miller = "miller" in par.magn_geometry.lower()
        theta_mil = None
        if with_miller:
            theta_mil = _theta_miller(
                R_1d,
                Z_1d,
                jac_1d,
                par.x0,
                par.minor_r,
                par.Lref,
                par.kappa,
                par.zeta,
                par.sign_Ip_CW,
            )

        # Determine number of variable plots
        n_varplots = n_vars // 2 if i["var_ratios"] else n_vars

        # Get data: either time-averaged or step-resolved
        if state.res_steps or use_pod:
            if not i["varb_steps"]:
                print(f"{self.name}: no data collected")
                return
            times = np.array([t for t, _ in i["varb_steps"]])
            varb_all = np.array([d for _, d in i["varb_steps"]])
            # varb_all: (n_steps, nxmod*nz0, nky, n_vars, n_spec)
            step_count = len(times)
        else:
            times = None
            varb_all = None
            step_count = 0

        # POD validation
        if use_pod:
            if step_count < 2:
                print(f"{self.name} error: need multiple time steps for POD analysis")
                return

            if n_pod > step_count:
                n_pod = step_count
                print(
                    f"{self.name} warning: reducing n_pod to {rm0es(n_pod)} "
                    f"(number of time steps)"
                )
                i["n_pod"] = n_pod

            if n_pod == -1:
                n_pod = step_count
                i["n_pod"] = n_pod

        spec_select = state.spec_select or list(range(n_spec))
        z_arr = par.z if par.z is not None else np.linspace(-np.pi, np.pi, nz0)

        for isp_idx in range(n_spec):
            sp = spec_select[isp_idx] if isp_idx < len(spec_select) else isp_idx

            # Determine number of time steps to loop over (for res_steps without POD)
            if state.res_steps and not use_pod:
                n_time_steps = step_count
            else:
                n_time_steps = 1

            # Collect figures for multi-page PS
            species_figures: list = []

            for n_t in range(n_time_steps):
                for v in range(n_varplots):
                    plotdata = None  # Will hold data from last modeind
                    tppr: np.ndarray = np.array([])
                    tpol: np.ndarray = np.array([])
                    tpolm: np.ndarray | None = None
                    kyreal: float = 0.0
                    var_str_plain: str = ""
                    for modeind in range(nky):
                        ky_idx = i["kyind"][modeind]
                        bigN = abs(i["nexc"] * ky_idx)
                        if bigN == 0:
                            bigN = 1

                        # Number of connections
                        pindc = ((par.nx0 - 1) // 2 // bigN) * 2 + 1
                        pinddim = pindc * nz0
                        pindrange = (pindc - 1) // 2
                        origrange = (par.nx0 - 1) // 2

                        # Build plot index
                        reloffset = round(
                            (origrange / bigN - int(origrange / bigN + 0.001)) * bigN
                        )
                        pind = np.zeros(pinddim, dtype=int)
                        for p in range(2 * pindrange + 1):
                            pind[p * nz0 : (p + 1) * nz0] = (
                                reloffset + p * bigN
                            ) * nz0 + np.arange(nz0)

                        # Build theta arrays
                        tppr = np.zeros(pinddim)
                        tpol = np.zeros(pinddim)
                        tpolm = np.zeros(pinddim) if with_miller else None

                        for p in range(pindc):
                            sl = slice(p * nz0, (p + 1) * nz0)
                            # IDL: - pindc / 2 + p  (truncates toward zero)
                            # Python // floors toward -inf, so use -(pindc // 2)
                            tppr[sl] = (
                                z_arr / np.pi + (-(pindc // 2) + p) * 2.0 * par.n_pol
                            )
                            tpol[sl] = (
                                theta_pol / np.pi
                                + par.sign_Ip_CW * (-(pindc // 2) + p) * 2.0 * par.n_pol
                            )
                            if with_miller and theta_mil is not None:
                                assert tpolm is not None
                                tpolm[sl] = (
                                    theta_mil / np.pi
                                    + par.sign_Ip_CW * (-(pindc // 2) + p) * 2.0
                                )

                        # Build labels
                        kyreal = (
                            float(series.ky[ky_idx])
                            if series.ky is not None
                            else float(ky_idx)
                        )
                        kyreal = round(kyreal * 1e3) * 1e-3

                        if i["var_ratios"]:
                            _vs0 = get_var_string(state, i["vars"][v], fancy=True)
                            _vs1 = get_var_string(state, i["vars"][v + 1], fancy=True)
                            var_str_fancy = f"({_vs0}/{_vs1})"
                            var_str_plain = (
                                f"({get_var_string(state, i['vars'][v])}"
                                f"/{get_var_string(state, i['vars'][v + 1])})"
                            )
                        else:
                            var_str_fancy = get_var_string(
                                state, i["vars"][v], fancy=True
                            )
                            var_str_plain = get_var_string(state, i["vars"][v])

                        fulltitle_base = f"$k_y$ = {rm0es(kyreal)}"
                        ylabel = f"|{var_str_fancy}|" + (
                            r"$_B$" if not i["var_ratios"] else ""
                        )

                        # --- POD Analysis ---
                        if use_pod:
                            assert varb_all is not None
                            # Extract data for POD: shape (pinddim, n_steps)
                            if i["var_ratios"]:
                                pod_data_in = (
                                    varb_all[:, pind, modeind, v, isp_idx]
                                    / np.where(
                                        np.abs(
                                            varb_all[:, pind, modeind, v + 1, isp_idx]
                                        )
                                        > 1e-30,
                                        varb_all[:, pind, modeind, v + 1, isp_idx],
                                        1e-30,
                                    )
                                ).T  # Transpose to (pinddim, n_steps)
                            else:
                                pod_data_in = varb_all[:, pind, modeind, v, isp_idx].T

                            # Perform SVD: pod_data_in = U @ diag(s) @ Vh
                            # IDL: LA_SVD returns A = U * diag(W) * V^T
                            # NumPy: returns U, s, Vh where A = U @ diag(s) @ Vh
                            U_matrix, sing_vals, Vh_matrix = np.linalg.svd(
                                pod_data_in, full_matrices=False
                            )
                            # U_matrix: (pinddim, k) - spatial modes
                            # sing_vals: (k,) - singular values
                            # Vh_matrix: (k, n_steps) - temporal coefficients
                            # (conjugate transpose)

                            # V_matrix = Vh^H for complex data
                            V_matrix = Vh_matrix.conj().T  # (n_steps, k)

                            # Extract first n_pod modes
                            # IDL: plotdata_ext = TRANSPOSE(V_matrix[0:n_pod-1, *])
                            # which gives (pinddim, n_pod) spatial structure from V
                            # But actually IDL uses V for spatial and U for temporal...
                            # Let me re-check: LA_SVD gives A = U * W * V^T
                            # where A is (m x n), U is (m x m), V is (n x n)
                            # For pod_data_in (pinddim x n_steps):
                            #   U is (pinddim x pinddim) - spatial
                            #   V is (n_steps x n_steps) - temporal
                            # IDL extracts V[0:n_pod-1, *] and transposes
                            # -> (n_steps, n_pod). Then plots U as temporal and V as
                            # spatial... wait that's backwards

                            # Actually looking at the IDL more carefully:
                            # pod_data_in is (pinddim, step_count)
                            # LA_SVD, pod_data_in, sing_vals_t, U_matrix_tt, V_matrix_tz
                            # U_matrix_tt is used for time traces (tt = time-time?)
                            # V_matrix_tz is used for spatial structure (tz = theta-z?)
                            # plotdata_ext = TRANSPOSE(V_matrix_tz[0:n_pod-1,*])
                            # gives (pinddim, n_pod) for the spatial modes

                            # In NumPy SVD of (m x n) matrix:
                            # U: (m, k), s: (k,), Vh: (k, n) where k = min(m, n)
                            # For (pinddim x n_steps): U is (pinddim, k),
                            # Vh is (k, n_steps)
                            # U contains spatial modes, Vh.conj().T contains temporal
                            # coefficients

                            # So:
                            # plotdata_ext = U_matrix[:, :n_pod]  # spatial modes
                            # U_temporal = V_matrix[:, :n_pod]   # temporal coeffs
                            plotdata_ext = U_matrix[:, :n_pod]  # (pinddim, n_pod)
                            U_temporal = V_matrix[:, :n_pod]  # (n_steps, n_pod)

                            # Plot singular values (if n_pod > 1)
                            if n_pod > 1:
                                fig_sv, (ax_sv, ax_tt) = plt.subplots(
                                    2, 1, figsize=(10, 8)
                                )

                                # Singular values plot
                                pod_indices = np.arange(1, n_pod + 1)
                                ax_sv.plot(pod_indices, sing_vals[:n_pod], "k-")
                                for p_idx in range(n_pod):
                                    color = f"C{(p_idx + 1) % 10}"
                                    ax_sv.plot(
                                        p_idx + 1,
                                        sing_vals[p_idx],
                                        marker="d",
                                        color=color,
                                        markersize=8,
                                    )
                                ax_sv.set_xlabel("POD #")
                                ax_sv.set_ylabel(f"$S_{{POD}}$({var_str_plain}$_B$)")
                                ax_sv.set_title(fulltitle_base)
                                ax_sv.set_xlim(0.5, n_pod + 0.5)

                                # Time traces plot
                                assert times is not None
                                tt_abs = np.abs(U_temporal)
                                tt_min, tt_max = tt_abs.min(), tt_abs.max()
                                ax_tt.set_xlim(times[0], times[-1])
                                ax_tt.set_ylim(tt_min * 0.9, tt_max * 1.1)
                                for p_idx in range(n_pod):
                                    color = f"C{(p_idx + 1) % 10}"
                                    ax_tt.plot(
                                        times,
                                        tt_abs[:, p_idx],
                                        color=color,
                                        label=f"POD {p_idx + 1}",
                                    )
                                ax_tt.set_xlabel("t")
                                ax_tt.set_ylabel(ylabel)
                                ax_tt.set_title(fulltitle_base)
                                ax_tt.legend(fontsize="small", ncol=min(n_pod, 5))

                                fig_sv.tight_layout()
                                if state.out_format[2]:
                                    save_figure(
                                        state,
                                        fig_sv,
                                        self.name,
                                        species=[sp],
                                        suffix=f"_POD_sv_ky{rm0es(kyreal)}_v{v}",
                                        fmt="png",
                                    )
                                plt.close(fig_sv)

                            # Loop over POD modes
                            for p_idx in range(n_pod):
                                plotdata = plotdata_ext[:, p_idx]

                                # Normalize to theta=0 if requested
                                if i["norm"]:
                                    center_val = plotdata[pinddim // 2]
                                    if abs(center_val) > 1e-30:
                                        plotdata = plotdata / center_val

                                fulltitle = f"{fulltitle_base}: POD {p_idx + 1}/{n_pod}"
                                timeinfo = (
                                    f", t={rm0es(state.start_t)}-{rm0es(state.end_t)}"
                                )

                                # --- Plot: linear and log scale ---
                                fig, axes = plt.subplots(2, 1, figsize=(10, 10))

                                for log_idx, ax in enumerate(axes):
                                    use_log = log_idx == 1
                                    abs_data = np.abs(plotdata)
                                    abs_data_safe = np.where(
                                        abs_data > 1e-30, abs_data, 1e-30
                                    )

                                    if reim:
                                        re_data = np.real(plotdata)
                                        im_data = np.imag(plotdata)

                                        if use_log:
                                            ax.semilogy(
                                                tppr,
                                                abs_data_safe,
                                                "C0",
                                                label=f"|{var_str_plain}|",
                                            )
                                        else:
                                            ax.plot(
                                                tppr,
                                                re_data,
                                                "C1",
                                                label=f"Re({var_str_plain})",
                                            )
                                            ax.plot(
                                                tppr,
                                                im_data,
                                                "C3",
                                                label=f"Im({var_str_plain})",
                                            )
                                            ax.axhline(
                                                0,
                                                color="gray",
                                                linewidth=0.5,
                                                linestyle="--",
                                            )
                                            ax.plot(
                                                tppr,
                                                abs_data,
                                                "C0",
                                                label=f"|{var_str_plain}|",
                                            )
                                    else:
                                        if use_log:
                                            ax.semilogy(tppr, abs_data_safe, "C0")
                                        else:
                                            ax.plot(tppr, abs_data, "C0")

                                    ax.set_xlabel(r"$\theta_p / \pi$")
                                    ax.set_ylabel(ylabel)
                                    ax.set_title(fulltitle + timeinfo)
                                    ax.set_xlim(tppr[0], tppr[-1])
                                    ax.legend(fontsize="small")

                                # Zoomed range
                                if i["range"][0] >= 0.0:
                                    lo = int(round(i["range"][0] * (pinddim - 1)))
                                    hi = int(round(i["range"][1] * (pinddim - 1)))
                                    detail = slice(lo, hi)

                                    fig_zoom, axes_z = plt.subplots(
                                        2, 1, figsize=(10, 10)
                                    )
                                    for log_idx, ax in enumerate(axes_z):
                                        use_log = log_idx == 1
                                        abs_d = np.abs(plotdata[detail])
                                        abs_d_safe = np.where(
                                            abs_d > 1e-30, abs_d, 1e-30
                                        )

                                        if reim:
                                            if use_log:
                                                ax.semilogy(
                                                    tppr[detail], abs_d_safe, "C0"
                                                )
                                            else:
                                                ax.plot(
                                                    tppr[detail],
                                                    np.real(plotdata[detail]),
                                                    "C1",
                                                )
                                                ax.plot(
                                                    tppr[detail],
                                                    np.imag(plotdata[detail]),
                                                    "C3",
                                                )
                                                ax.axhline(
                                                    0,
                                                    color="gray",
                                                    linewidth=0.5,
                                                    linestyle="--",
                                                )
                                                ax.plot(tppr[detail], abs_d, "C0")
                                        else:
                                            if use_log:
                                                ax.semilogy(
                                                    tppr[detail], abs_d_safe, "C0"
                                                )
                                            else:
                                                ax.plot(tppr[detail], abs_d, "C0")

                                        rangetitle = (
                                            f"range [{rm0es(i['range'][0])},"
                                            f"{rm0es(i['range'][1])}], "
                                            f"$k_y$ = {rm0es(kyreal)}: "
                                            f"POD {p_idx + 1}/{n_pod}"
                                        )
                                        ax.set_xlabel(r"$\theta_p / \pi$")
                                        ax.set_ylabel(ylabel)
                                        ax.set_title(rangetitle)

                                    fig_zoom.tight_layout()
                                    if state.out_format[2]:
                                        save_figure(
                                            state,
                                            fig_zoom,
                                            self.name,
                                            species=[sp],
                                            suffix=(
                                                f"_zoom_ky{rm0es(kyreal)}"
                                                f"_POD{p_idx + 1}"
                                            ),
                                            fmt="png",
                                        )
                                    plt.close(fig_zoom)

                                fig.tight_layout()
                                if state.out_format[2]:
                                    save_figure(
                                        state,
                                        fig,
                                        self.name,
                                        species=[sp],
                                        suffix=(
                                            f"_ky{rm0es(kyreal)}_v{v}_POD{p_idx + 1}"
                                        ),
                                        fmt="png",
                                    )

                                # Data output for POD mode
                                comment_pod = [
                                    f"ky={rm0es(kyreal)}, POD={p_idx + 1}/{n_pod} "
                                    f"with SV={rm0es(sing_vals[p_idx])}"
                                    + (
                                        "; *** data normalized to theta=0 value ***"
                                        if i["norm"]
                                        else ""
                                    ),
                                ]
                                write_dat(
                                    state,
                                    self.name,
                                    np.column_stack(
                                        [tppr, np.real(plotdata), np.imag(plotdata)]
                                    ),
                                    species=[sp],
                                    header=[
                                        "theta",
                                        f"Re({var_str_plain})",
                                        f"Im({var_str_plain})",
                                    ],
                                    comment_lines=comment_pod,
                                    append=(v + p_idx + modeind > 0),
                                )

                                plt.close(fig)

                        else:
                            # --- Non-POD mode: original behavior ---
                            # Get the mode data
                            if state.res_steps:
                                assert varb_all is not None
                                varb_t = varb_all[
                                    n_t
                                ]  # (nxmod*nz0, nky, n_vars, n_spec)
                                if i["var_ratios"]:
                                    plotdata = varb_t[
                                        pind, modeind, v, isp_idx
                                    ] / np.where(
                                        np.abs(varb_t[pind, modeind, v + 1, isp_idx])
                                        > 1e-30,
                                        varb_t[pind, modeind, v + 1, isp_idx],
                                        1e-30,
                                    )
                                else:
                                    plotdata = varb_t[pind, modeind, v, isp_idx]
                            else:
                                # Time-averaged data
                                key = (v, modeind, isp_idx)
                                if key in i["time_avg"]:
                                    avg_data = i["time_avg"][key].get_average()
                                    if i["var_ratios"]:
                                        key2 = (v + 1, modeind, isp_idx)
                                        avg_data2 = (
                                            i["time_avg"][key2].get_average()
                                            if key2 in i["time_avg"]
                                            else np.ones_like(avg_data)
                                        )
                                        plotdata = avg_data[pind] / np.where(
                                            np.abs(avg_data2[pind]) > 1e-30,
                                            avg_data2[pind],
                                            1e-30,
                                        )
                                    else:
                                        plotdata = avg_data[pind]
                                else:
                                    print(
                                        f"{self.name}: no data for "
                                        f"var={v}, ky={modeind}, sp={isp_idx}"
                                    )
                                    continue

                            # Normalize to theta=0 if requested
                            if i["norm"]:
                                center_val = plotdata[pinddim // 2]
                                if abs(center_val) > 1e-30:
                                    plotdata = plotdata / center_val

                            fulltitle = fulltitle_base

                            # Time info
                            if state.res_steps and times is not None:
                                timeinfo = f", t = {rm0es(times[n_t])}"
                            else:
                                timeinfo = (
                                    f", t={rm0es(state.start_t)}-{rm0es(state.end_t)}"
                                )

                            # --- Plot: linear and log scale ---
                            fig, axes = plt.subplots(2, 1, figsize=(10, 10))

                            for log_idx, ax in enumerate(axes):
                                use_log = log_idx == 1
                                abs_data = np.abs(plotdata)
                                abs_data_safe = np.where(
                                    abs_data > 1e-30, abs_data, 1e-30
                                )

                                if reim:
                                    re_data = np.real(plotdata)
                                    im_data = np.imag(plotdata)

                                    if use_log:
                                        ax.semilogy(
                                            tppr,
                                            abs_data_safe,
                                            "C0",
                                            label=f"|{var_str_plain}|",
                                        )
                                    else:
                                        ax.plot(
                                            tppr,
                                            re_data,
                                            "C1",
                                            label=f"Re({var_str_plain})",
                                        )
                                        ax.plot(
                                            tppr,
                                            im_data,
                                            "C3",
                                            label=f"Im({var_str_plain})",
                                        )
                                        ax.axhline(
                                            0,
                                            color="gray",
                                            linewidth=0.5,
                                            linestyle="--",
                                        )
                                        ax.plot(
                                            tppr,
                                            abs_data,
                                            "C0",
                                            label=f"|{var_str_plain}|",
                                        )
                                else:
                                    if use_log:
                                        ax.semilogy(tppr, abs_data_safe, "C0")
                                    else:
                                        ax.plot(tppr, abs_data, "C0")

                                ax.set_xlabel(r"$\theta_p / \pi$")
                                ax.set_ylabel(ylabel)
                                ax.set_title(fulltitle + timeinfo)
                                ax.set_xlim(tppr[0], tppr[-1])
                                ax.legend(fontsize="small")

                            # Zoomed range
                            if i["range"][0] >= 0.0:
                                lo = int(round(i["range"][0] * (pinddim - 1)))
                                hi = int(round(i["range"][1] * (pinddim - 1)))
                                detail = slice(lo, hi)

                                fig_zoom, axes_z = plt.subplots(2, 1, figsize=(10, 10))
                                for log_idx, ax in enumerate(axes_z):
                                    use_log = log_idx == 1
                                    abs_d = np.abs(plotdata[detail])
                                    abs_d_safe = np.where(abs_d > 1e-30, abs_d, 1e-30)

                                    if reim:
                                        if use_log:
                                            ax.semilogy(tppr[detail], abs_d_safe, "C0")
                                        else:
                                            ax.plot(
                                                tppr[detail],
                                                np.real(plotdata[detail]),
                                                "C1",
                                            )
                                            ax.plot(
                                                tppr[detail],
                                                np.imag(plotdata[detail]),
                                                "C3",
                                            )
                                            ax.axhline(
                                                0,
                                                color="gray",
                                                linewidth=0.5,
                                                linestyle="--",
                                            )
                                            ax.plot(tppr[detail], abs_d, "C0")
                                    else:
                                        if use_log:
                                            ax.semilogy(tppr[detail], abs_d_safe, "C0")
                                        else:
                                            ax.plot(tppr[detail], abs_d, "C0")

                                    rangetitle = (
                                        f"range [{rm0es(i['range'][0])},"
                                        f"{rm0es(i['range'][1])}], "
                                        f"$k_y$ = {rm0es(kyreal)}"
                                    )
                                    ax.set_xlabel(r"$\theta_p / \pi$")
                                    ax.set_ylabel(ylabel)
                                    ax.set_title(rangetitle)

                                fig_zoom.tight_layout()
                                if state.out_format[2]:
                                    save_figure(
                                        state,
                                        fig_zoom,
                                        self.name,
                                        species=[sp],
                                        suffix=f"_zoom_ky{rm0es(kyreal)}",
                                        fmt="png",
                                    )
                                species_figures.append(fig_zoom)

                            fig.tight_layout()
                            if state.out_format[2]:
                                save_figure(
                                    state,
                                    fig,
                                    self.name,
                                    species=[sp],
                                    suffix=f"_ky{rm0es(kyreal)}_v{v}",
                                    fmt="png",
                                )
                            species_figures.append(fig)

                    # --- Non-POD data output (outside modeind loop, matching IDL) ---
                    # Uses plotdata/tppr/tpol/tpolm from the LAST modeind iteration
                    if not use_pod and plotdata is not None:
                        cols = [tppr, np.real(plotdata), np.imag(plotdata), tpol]
                        comment = [
                            f"ky={rm0es(kyreal)}"
                            + (
                                "; *** data normalized to theta=0 value ***"
                                if i["norm"]
                                else ""
                            ),
                            "theta is the straight field line angle divided by pi",
                            "theta_pol is the poloidal angle divided by pi with "
                            "respect to estimated (R,Z) center values",
                        ]
                        if with_miller and tpolm is not None:
                            headers = [
                                "theta",
                                f"Re({var_str_plain})",
                                f"Im({var_str_plain})",
                                "theta_pol",
                                "theta_M",
                            ]
                            cols.append(tpolm)
                            comment.append(
                                "theta_M is the angle used in the Miller definition"
                            )
                        else:
                            # IDL passes 6 headers even for non-Miller
                            headers = [
                                "theta",
                                f"Re({var_str_plain})",
                                f"Im({var_str_plain})",
                                "theta_pol",
                                "theta_M",
                                "th_M2",
                            ]

                        frame_time = (
                            times[n_t]
                            if state.res_steps and times is not None
                            else None
                        )
                        write_dat(
                            state,
                            self.name,
                            np.column_stack(cols),
                            species=[sp],
                            header=headers,
                            comment_lines=comment,
                            append=(v > 0),
                            time=frame_time,
                        )

            # Multi-page PS/PDF per species (matches IDL set_output, /reset)
            if state.out_format[3] and species_figures:
                save_multipage_ps(
                    state,
                    species_figures,
                    self.name,
                    species=[sp],
                )
                save_multipage_pdf(
                    state,
                    species_figures,
                    self.name,
                    species=[sp],
                )
            for f in species_figures:
                plt.close(f)
