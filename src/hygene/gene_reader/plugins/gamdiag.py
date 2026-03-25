"""GAM (Geodesic Acoustic Mode) diagnostic plugin.

Transpiled from IDL prog/gamdiag.pro (~560 lines).

Tracks the zonal potential phi(kx, ky=0) over time, fits the damped
GAM oscillation function
f(t) = (A_R - d*t) + (1 - (A_R - d*t))*cos(omega*t)*exp(-gamma*t),
and compares with analytical predictions from Sugama (2006) and
Gao-Zhou (2010/2011).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from hygene.gene_reader.lib.mom_lib import fft_format
from hygene.gene_reader.lib.tools import get_var_string, rm0es
from hygene.gene_reader.output.device import save_all_figures, write_dat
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


# ---------------------------------------------------------------------------
# GAM fit functions
# ---------------------------------------------------------------------------


def _gamfunct(t: np.ndarray, A: np.ndarray) -> np.ndarray:
    """GAM oscillation model: f(t) = A_R + (1 - A_R)*cos(omega*t)*exp(-gamma*t).

    Parameters A = [A_R, gamma, omega].
    Transpiled from IDL gamfunct.
    """
    A_R, gamma, omega = A[0], A[1], A[2]
    f1 = np.exp(-gamma * t)
    f2 = np.cos(omega * t)
    return A_R + (1.0 - A_R) * f1 * f2


def _gamfunct_damp(t: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Damped GAM model with linear drift.

    f(t) = (A_R - d*t) + (1 - (A_R - d*t))*cos(omega*t)*exp(-gamma*t).
    Parameters A = [A_R, gamma, omega, d].
    Transpiled from IDL gamfunct_damp.
    """
    A_R, gamma, omega, d = A[0], A[1], A[2], A[3]
    f1 = np.exp(-gamma * t)
    f2 = np.cos(omega * t)
    f3 = A_R - d * t
    return f3 + (1.0 - f3) * f1 * f2


def _gamfunct_damp_residuals(A: np.ndarray, t: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Residuals for least-squares fitting of damped GAM model."""
    return y - _gamfunct_damp(t, A)


def _get_sugama_result(
    q: float,
    x: float,
    R0: float,
    kx: float,
    Ti: float,
    Te: float,
) -> np.ndarray:
    """Compute Sugama (2006) analytical GAM prediction.

    Reference: J. Plasma Phys, 72 (2006), pp.825-828.
    Returns [A_R, gamma, omega] in c_ref/L_ref units.

    Transpiled from IDL gamdiag_get_sugama_res.
    """
    L_par = q * R0
    sqrt2 = np.sqrt(2.0)
    TeTi = Te / Ti

    # Renormalize from rho_ref to v_Ti/Omega * q
    khat = kx * q * sqrt2 * np.sqrt(Ti)

    help_fac = (
        1.0 + 2.0 * (23.0 + 16.0 * TeTi + 4.0 * TeTi**2) / (q * (7.0 + 4.0 * TeTi)) ** 2
    )

    omega_hat = 0.5 * np.sqrt(7.0 + 4.0 * TeTi) * q * np.sqrt(help_fac)

    # Non-corrected version (fits better according to IDL comment)
    gamma_hat = (
        np.sqrt(np.pi)
        / 2.0
        * q**2
        / help_fac
        * (
            np.exp(-(omega_hat**2)) * omega_hat**2 * (omega_hat**2 + 1.0 + 2.0 * TeTi)
            + 0.25
            * khat**2
            * np.exp(-0.25 * omega_hat**2)
            * omega_hat**2
            * (
                omega_hat**4 / 64.0
                + (1.0 + 3.0 * TeTi / 8.0) * (omega_hat**2 / 8.0 + 3.0 / 4.0)
            )
        )
    )

    # Translate from v_Ti/L_|| to c_ref/Lref
    omega_f = omega_hat * np.sqrt(2.0 * Ti) / L_par
    gamma_f = gamma_hat * np.sqrt(2.0 * Ti) / L_par

    A_R = 1.0 / (1.0 + 1.6 * q**2 / np.sqrt(x / R0))

    return np.array([A_R, gamma_f, omega_f])


def _get_GaoZhou_result(
    q: float,
    x: float,
    R0: float,
    kx: float,
    Ti: float,
    Te: float,
    kappa: float,
    s_kappa: float,
    delta: float,
    drR: float,
    major_R: float,
    minor_r: float,
) -> np.ndarray:
    """Compute Gao-Zhou analytical GAM prediction.

    Frequency/damping from Z. Gao, Phys. Plasmas 17, 092503 (2010). Residual from D.
    Zhou and W. Yu, Phys. Plasmas 18, 052505 (2011). Returns [A_R, gamma, omega] in
    c_ref/L_ref units.

    Transpiled from IDL gamdiag_get_GaoZhou_res.
    """
    k = kappa
    eps = x / R0
    tau = Te / Ti

    # Normalize from rho_s to v_Ti/Omega
    khat = kx * np.sqrt(2.0 * Ti)

    Qterm = (
        (7.0 / 4.0 + tau) ** (-2)
        * (k**2 + 1.0)
        / 2.0
        * (747.0 / 32.0 + 481.0 / 32.0 * tau + 35.0 / 8.0 * tau**2 + 0.5 * tau**3)
        - (7.0 / 4.0 + tau) ** (-1)
        * (
            (39.0 + 13.0 * k**2) / 16.0
            + (25.0 - k**2) / 8.0 * tau
            + (5.0 - k**2) / 4.0 * tau**2
        )
        + (9.0 + 6.0 * k**2 + 9.0 * k**4) / (16.0 * k**2 * (k**2 + 1.0))
        + (k**2 - 1.0) ** 2 / (4.0 * k**2 * (k**2 + 1.0)) * tau
    )

    omega_hat = (
        np.sqrt((7.0 / 4.0 + tau) * 2.0 / (k**2 + 1.0))
        * (
            1.0
            - s_kappa * k**2 / (4.0 * k**2 + 4.0)
            - eps**2 * (9.0 * k**2 + 3.0) / (8.0 * k**2 + 8.0)
            - drR**2 * k**2 / (4.0 * k**2 + 4.0)
            + eps * drR * (4.0 * k**2 + 1.0) / (4.0 * k**2 + 4.0)
        )
        * (
            1.0
            + (k**2 + 1.0)
            / (4.0 * q**2)
            * (23.0 / 8.0 + 2.0 * tau + 0.5 * tau**2)
            * (7.0 / 4.0 + tau) ** (-2)
            + khat**2 / (4.0 * k**2) * Qterm
        )
    )

    # Protect against khat = 0 in exponential
    khat_safe = max(abs(khat), 1e-30)
    exp_arg = (
        np.sqrt((7.0 / 4.0 + tau))
        / khat_safe
        * np.sqrt(2.0 * k**2 / (k**2 + 1.0))
        * (
            1.0
            + (3.0 * k**2 + 4.0) / (4.0 * k**2 + 4.0) * s_kappa
            - (9.0 * k**2 + 3.0) / (8.0 * k**2 + 8.0) * eps**2
            - (3.0 * k**2 + 2.0) / (4.0 * k**2 + 4.0) * drR**2
            + (4.0 * k**2 + 1.0) / (4.0 * k**2 + 4.0) * eps * drR
        )
    )

    gamma_hat = (
        4.0
        * k**2
        * np.sqrt(7.0 / 4.0 + tau)
        / (khat_safe**2 * (k**2 + 1.0) ** 1.5)
        * (
            1.0
            + (2.0 * k**2 + 5.0) / (4.0 * k**2 + 4.0) * s_kappa
            - (27.0 * k**2 + 9.0) / (8.0 * k**2 + 8.0) * eps**2
            - (7.0 * k**2 + 4.0) / (4.0 * k**2 + 4.0) * drR**2
            + 9.0 * k**2 / (4.0 * k**2 + 4.0) * eps * drR
        )
        * np.exp(-exp_arg)
    )

    # Normalize from v_Ti/R0 to cref/Lref
    gamma_f = gamma_hat * np.sqrt(2.0 * Ti) / major_R
    omega_f = omega_hat * np.sqrt(2.0 * Ti) / major_R

    # Residual level from Zhou & Yu (2011)
    delt = delta
    nth = 100
    th = np.linspace(0, 2.0 * np.pi, nth)

    grhrh = (
        k**2 * np.cos(th) ** 2
        + np.sin(th) ** 2
        + 2.0 * delt * np.sin(th) * np.sin(2.0 * th)
        + (delt * np.sin(2.0 * th)) ** 2
    ) / (k**2 * (1.0 + delt * np.sin(th) ** 2 * np.cos(th)) ** 2)

    integrand_I0 = (1.0 + delt * np.sin(th) ** 2 * np.cos(th)) * grhrh
    integrand_I1 = (
        (1.0 + delt * np.sin(th) ** 2 * np.cos(th))
        * (np.cos(th) - delt * np.sin(th) ** 2)
        * grhrh
    )

    I0 = np.trapezoid(integrand_I0, th) / (2.0 * np.pi)
    I1 = np.trapezoid(integrand_I1, th) / (2.0 * np.pi)

    eps_safe = max(abs(eps), 1e-30)
    Sfac = (
        (25.0 / 16.0 - 53.0 / 256.0 * delt)
        + 0.5 * np.sqrt(eps_safe)
        - (
            3.0 / 64.0
            - 93.0 / 256.0 * delt
            + 9.0 * k**2 / (8.0 * q**2) * (0.75 * I0 + I1)
        )
        * eps
    ) / (k**2 * (1.0 + 3.0 / 8.0 * delt * eps) ** 2 * I0)

    A_R = 1.0 / (1.0 + Sfac * q**2 / np.sqrt(eps_safe))

    return np.array([A_R, gamma_f, omega_f])


def _print_result(
    A_Sugama: np.ndarray,
    A_GaoZhou: np.ndarray,
    B: np.ndarray,
    avg: float,
    median: float,
) -> None:
    """Print comparison table of fit vs analytical results.

    Transpiled from IDL gamdiag_print_result.
    """
    print("        Fit      Sugama   Gao-Zhou Gao-Zhou/Fit Average  Median")

    # Residual level
    ratio_AR = A_GaoZhou[0] / B[0] if abs(B[0]) > 1e-30 else 0.0
    print(
        f"A_R     {B[0]:7.4f}     {A_Sugama[0]:7.4f}  {A_GaoZhou[0]:7.4f}  "
        f"{ratio_AR:7.4f}      {avg:7.4f}  {median:7.4f}"
    )

    # Damping rate
    ratio_g = A_GaoZhou[1] / B[1] if abs(B[1]) > 1e-30 else 0.0
    print(
        f"gamma g {B[1]:7.4f}  {A_Sugama[1]:7.4f}  {A_GaoZhou[1]:7.4f}  {ratio_g:7.4f}"
    )

    # Frequency
    ratio_o = A_GaoZhou[2] / B[2] if abs(B[2]) > 1e-30 else 0.0
    print(
        f"omega o {B[2]:7.4f}  {A_Sugama[2]:7.4f}  {A_GaoZhou[2]:7.4f}  {ratio_o:7.4f}"
    )

    if len(B) > 3:
        print(f"damp. d {B[3]:7.4f}  {0.0:7.4f}  {0.0:7.4f}")

    print("fit function: f(t) = (A_R-d t) + (1-(A_R-d t))*COS(o t)*EXP(-g t)")
    print(
        "Sugama:   [H. Sugama and T.-H. Watanabe, "
        "J. Plasma Phys, 72 (2006), pp.825-828]"
    )
    print("Gao-Zhou: [Z. Gao, Phys. Plasmas 17, 092504 (2010)] for gamma/omega")
    print("          [D. Zhou and W. Yu, Phys. Plasmas 18, 052505 (2011)] for residual")


class GamdiagPlugin(DiagnosticPlugin):
    """GAM (Geodesic Acoustic Mode) diagnostic.

    Tracks phi(kx, ky=0) over time, fits the GAM damped oscillation function, and
    compares with Sugama (2006) and Gao-Zhou (2010/2011) analytical predictions.
    """

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.MOM_UNI,
            title="GAM diag",
            help_text=(
                "Draws a linear-linear and a log-linear plot of the time "
                "trace of the real, imaginary and absolute value of selected "
                "modes and variable. The corresponding kx, ky and z values "
                "can be found in the legend. Data output will only be done "
                "for first choice of var, kxind and zind."
            ),
            ext_vars=[
                ExternalVar(
                    "var",
                    "index of the fluctuating quantity to be plotted "
                    "(see variable list)",
                    "0",
                ),
                ExternalVar(
                    "kxind",
                    "index of kx modes to be plotted (integer between 0 "
                    "and nkx0 - 1; default: 1 if kx_center=0 else 0)",
                    "0",
                ),
                ExternalVar(
                    "zind",
                    "index of z-value to be plotted (integer between 0 "
                    "and nz0 - 1; default: -1 (average))",
                    "0",
                ),
                ExternalVar(
                    "norm",
                    "switch on/off normalization to first time step",
                    "1",
                ),
            ],
        )

    def init(self) -> None:
        state = self.state
        par = state.par
        ev = self.ext_vars

        eps_r = np.finfo(np.float64).eps

        # Parse external variables
        var_raw = ev.get("var", 0)
        var = (
            _parse_int(var_raw)
            if not isinstance(var_raw, (list, np.ndarray))
            else _parse_int(var_raw)
        )

        kxind_raw = ev.get("kxind", 0)
        if isinstance(kxind_raw, (int, float)) and int(kxind_raw) == 0:
            # Default: 1 if kx_center == 0, else 0
            kxind = [1] if par.kx_center == 0.0 else [0]
        else:
            kxind = _parse_int_list(kxind_raw)

        zind_raw = ev.get("zind", 0)
        if isinstance(zind_raw, (int, float)) and int(zind_raw) == 0:
            zind = [-1]  # z-average
        else:
            zind = _parse_int_list(zind_raw)

        norm_raw = ev.get("norm", 1)
        norm = bool(_parse_int(norm_raw))

        # Find electron and ion temperatures
        Te = 1.0
        Ti = 1.0
        for sp in state.species:
            if sp.charge < -eps_r:
                Te = sp.temp
            elif sp.charge > eps_r:
                Ti = sp.temp

        self.internal_vars.update(
            {
                "vars": var,
                "kxind": kxind,
                "zind": zind,
                "norm": norm,
                "Te": Te,
                "Ti": Ti,
                "time_steps": [],
                "data_steps": [],
            }
        )

        # Request data format
        if par.x_local and par.y_local:
            fft_format(state, kxky=[var])
        elif par.y_local:
            fft_format(state, sxky=[var])
        else:
            fft_format(state, kxsy=[var])

    def loop(self) -> None:
        state = self.state
        par = state.par
        mom = state.mom_struct
        if mom is None:
            return

        i = self.internal_vars
        series = state.series
        geom = series.geom

        n_kxind = len(i["kxind"])
        n_zind = len(i["zind"])
        n_spec = state.n_spec_sel

        tt_data = np.zeros((n_kxind, n_zind, n_spec), dtype=complex)

        if par.x_local and par.y_local:
            for isp in range(n_spec):
                data = mom.kxky.get((isp, i["vars"]))
                if data is None:
                    continue
                for ikx in range(n_kxind):
                    for ins in range(n_zind):
                        if i["zind"][ins] == -1:
                            # Jacobian-weighted z average of ky=0
                            jac = (
                                geom.jac_norm
                                if geom is not None and geom.jac_norm is not None
                                else np.ones(par.nz0)
                            )
                            val = 0.0 + 0.0j
                            for nsi in range(par.nz0):
                                val += data[i["kxind"][ikx], 0, nsi] * jac[nsi]
                            tt_data[ikx, ins, isp] = val / par.nz0
                        else:
                            tt_data[ikx, ins, isp] = data[
                                i["kxind"][ikx], 0, i["zind"][ins]
                            ]
        elif par.y_local:
            for isp in range(n_spec):
                data = mom.sxky.get((isp, i["vars"]))
                if data is None:
                    continue
                for ikx in range(n_kxind):
                    for ins in range(n_zind):
                        if i["zind"][ins] == -1:
                            jac = (
                                geom.jacobian
                                if geom is not None and geom.jacobian is not None
                                else np.ones(par.nz0)
                            )
                            # For global-x, jacobian may be 2D
                            if jac.ndim > 1:
                                jac_1d = jac[i["kxind"][ikx], :]
                            else:
                                jac_1d = jac
                            val = 0.0 + 0.0j
                            for nsi in range(par.nz0):
                                val += data[i["kxind"][ikx], 0, nsi] * jac_1d[nsi]
                            tt_data[ikx, ins, isp] = val / np.sum(jac_1d)
                        else:
                            tt_data[ikx, ins, isp] = data[
                                i["kxind"][ikx], 0, i["zind"][ins]
                            ]
        else:
            # Global y: kxsy format
            for isp in range(n_spec):
                data = mom.kxsy.get((isp, i["vars"]))
                if data is None:
                    continue
                jac = (
                    geom.jacobian
                    if geom is not None and geom.jacobian is not None
                    else np.ones(par.nz0)
                )
                for ikx in range(n_kxind):
                    for ins in range(n_zind):
                        if i["zind"][ins] == -1:
                            total_jac = np.sum(jac)
                            if total_jac > 0:
                                tt_data[ikx, ins, isp] = (
                                    np.sum(data[i["kxind"][ikx], :, :] * jac)
                                    / total_jac
                                )
                        else:
                            # Average over y
                            tt_data[ikx, ins, isp] = np.mean(
                                data[i["kxind"][ikx], :, i["zind"][ins]]
                            )

        i["time_steps"].append(state.mom_time)
        i["data_steps"].append(tt_data.copy())

    def output(self) -> None:
        import matplotlib.pyplot as plt

        state = self.state
        par = state.par
        series = state.series
        i = self.internal_vars

        step_count = len(i["time_steps"])
        if step_count < 2:
            print(f"{self.name}: need at least 2 time steps")
            return

        n_kxind = len(i["kxind"])
        n_zind = len(i["zind"])

        time = np.array(i["time_steps"])
        # full_data shape: (n_kxind, n_zind, n_spec, n_steps) complex
        full_data = np.array(i["data_steps"])  # (n_steps, n_kxind, n_zind, n_spec)
        full_data = np.moveaxis(
            full_data, 0, -1
        )  # -> (n_kxind, n_zind, n_spec, n_steps)

        spec_select = state.spec_select or list(range(state.n_spec_sel))

        for isp_idx in range(state.n_spec_sel):
            sp = spec_select[isp_idx] if isp_idx < len(spec_select) else isp_idx

            tt_data = np.real(
                full_data[:, :, isp_idx, :]
            ).copy()  # (n_kxind, n_zind, n_steps)

            # Normalize to t=0 if requested
            if i["norm"]:
                for ikx in range(n_kxind):
                    for ins in range(n_zind):
                        t0_val = tt_data[ikx, ins, 0]
                        if abs(t0_val) > 1e-30:
                            tt_data[ikx, ins, :] /= t0_val

            # Build legend strings and compute analytical results
            legend_str = []
            fit_res = np.zeros((4, n_kxind * n_zind))
            Sugama_res = np.zeros((3, n_kxind * n_zind))
            GaoZhou_res = np.zeros((3, n_kxind * n_zind))
            coord_arr = np.zeros((2, n_kxind * n_zind))

            count = 0
            for ikx in range(n_kxind):
                for ins in range(n_zind):
                    # Construct geometric values
                    if par.x_local:
                        x_R = par.trpeps
                        q_ = par.q0
                        kx_val = (
                            series.kx[i["kxind"][ikx], 0]
                            if series.kx is not None and series.kx.ndim > 1
                            else (
                                series.kx[i["kxind"][ikx]]
                                if series.kx is not None
                                else float(i["kxind"][ikx])
                            )
                        )
                    else:
                        lx = series.lx if series.lx else par.lx
                        dx = series.dx if series.dx else par.dx
                        x_R = (
                            (0.5 + (-lx / 2.0 + i["kxind"][ikx] * dx) * par.rhostar)
                            * par.minor_r
                            / par.major_R
                        )
                        _geom_q = series.geom.q if series.geom is not None else par.q0
                        q_ = (
                            float(_geom_q[i["kxind"][ikx]])
                            if isinstance(_geom_q, np.ndarray)
                            else float(_geom_q)
                        )
                        kx_val = 2.0 * np.pi / par.lx if par.lx > 0 else 1.0

                    # Analytical predictions
                    A_Sugama = _get_sugama_result(
                        float(q_),
                        float(x_R * par.major_R),
                        par.major_R,
                        float(kx_val),
                        i["Ti"],
                        i["Te"],
                    )
                    A_GaoZhou = _get_GaoZhou_result(
                        float(q_),
                        float(x_R * par.major_R),
                        par.major_R,
                        float(kx_val),
                        i["Ti"],
                        i["Te"],
                        par.kappa,
                        par.s_kappa,
                        par.delta,
                        par.drR,
                        par.major_R,
                        par.minor_r,
                    )

                    # Use analytical result as initial condition for fit
                    B = np.array([A_GaoZhou[0], A_GaoZhou[1], A_GaoZhou[2], 0.0])

                    # Nonlinear least-squares fit
                    if step_count > 5:
                        try:
                            from scipy.optimize import least_squares

                            y_data = tt_data[ikx, ins, :]
                            result = least_squares(
                                _gamfunct_damp_residuals,
                                B.copy(),
                                args=(time, y_data),
                                method="lm",
                                max_nfev=5000,
                            )
                            B = result.x
                        except Exception as e:
                            print(f"{self.name}: curve fit failed: {e}")

                    # Print comparison
                    print(f"x/R={rm0es(x_R)}, q={rm0es(q_)}")
                    avg_val = float(np.mean(tt_data[ikx, ins, :]))
                    med_val = float(np.median(tt_data[ikx, ins, :]))
                    _print_result(A_Sugama, A_GaoZhou, B, avg_val, med_val)

                    # Store fit results
                    fit_res[:, count] = B
                    coord_arr[0, count] = q_
                    coord_arr[1, count] = x_R
                    Sugama_res[:, count] = A_Sugama
                    GaoZhou_res[:, count] = A_GaoZhou

                    # Legend
                    if par.x_local:
                        leg = f"({rm0es(kx_val, prec=3)}"
                    else:
                        lxarr_val = (
                            series.lxarr[0] if series.lxarr is not None else par.lx
                        )
                        _kx_val = lxarr_val * (-0.5 + i["kxind"][ikx] / par.nx0)
                        leg = f"({rm0es(_kx_val, prec=3)}"

                    if i["zind"][ins] == -1:
                        leg += ")"
                    else:
                        z_arr = (
                            par.z
                            if par.z is not None
                            else np.linspace(-np.pi, np.pi, par.nz0)
                        )
                        leg += f",{rm0es(z_arr[i['zind'][ins]], prec=2)})"
                    legend_str.append(leg)

                    count += 1

            # --- Plotting ---
            show_theory = n_kxind * n_zind == 1

            # Build title
            var_label_fancy = get_var_string(state, i["vars"], fancy=True)
            var_label = get_var_string(state, i["vars"])
            title = f"{var_label_fancy}(t)"
            text_tit = f"{var_label}(t)"
            if i["norm"]:
                title += f"/{var_label_fancy}(t=0)"
                text_tit += f"/{var_label}(t=0)"

            # Summed over species
            (np.sum(tt_data[:, :, :], axis=-1) if tt_data.ndim > 2 else tt_data)
            # For single species, plot_data is already (n_kxind, n_zind, n_steps)
            # Need to handle correctly: full_data is (n_kxind, n_zind, n_spec, n_steps)
            # tt_data is (n_kxind, n_zind, n_steps) for this species only

            n_plots = 1  # time trace
            if n_kxind * n_zind > 1:
                n_plots += 2  # residual and result_vs_x

            fig, axes = plt.subplots(n_plots, 1, figsize=(10, 5 * n_plots))
            if n_plots == 1:
                axes = [axes]

            # --- Main time trace plot ---
            ax = axes[0]
            maxval = np.max(tt_data)
            minval = np.min(tt_data)

            cnt = 0
            for ikx in range(n_kxind):
                for ins in range(n_zind):
                    color = f"C{cnt % 10}"
                    ax.plot(
                        time, tt_data[ikx, ins, :], color=color, label=legend_str[cnt]
                    )

                    if show_theory:
                        # Plot Sugama prediction
                        F_sugama = _gamfunct(time, Sugama_res[:, cnt])
                        ax.plot(
                            time,
                            F_sugama,
                            linestyle="--",
                            color=f"C{(cnt * 3 + 1) % 10}",
                            label="Sugama06",
                        )

                        # Plot Gao-Zhou prediction
                        F_gaozh = _gamfunct(time, GaoZhou_res[:, cnt])
                        ax.plot(
                            time,
                            F_gaozh,
                            linestyle="--",
                            color=f"C{(cnt * 3 + 2) % 10}",
                            label="Gao10Zhou11",
                        )

                        # Plot fit
                        F_fit = _gamfunct_damp(time, fit_res[:, cnt])
                        ax.plot(
                            time,
                            F_fit,
                            linestyle="-.",
                            color=f"C{(cnt * 3 + 3) % 10}",
                            label="Fit",
                        )

                    cnt += 1

            # Zero line
            if minval <= 0 <= maxval:
                ax.axhline(0, color="gray", linewidth=0.5)

            ax.set_xlabel(get_var_string(state, 0, time=True, units=True))
            ax.set_ylabel(title)
            ax.set_title(title)

            if show_theory:
                ax.legend(
                    ["Sim.", "Fit", "[Sugama06]", "[Gao10Zhou11]"],
                    fontsize="small",
                    ncol=2,
                )
            else:
                ax.legend(fontsize="small")

            # --- Residual vs h = q^2 / sqrt(x/R) plot ---
            if n_kxind * n_zind > 1:
                ax_res = axes[1]
                h_vals = np.sqrt(coord_arr[1, :]) / coord_arr[0, :] ** 2
                A_R_vals = fit_res[0, :]

                ax_res.plot(h_vals, A_R_vals, "C0x", markersize=8, label="GENE")
                # Theoretical curve
                h_theory = np.linspace(0, 1.1 * np.max(h_vals), 20)
                A_R_theory = 1.0 / (1.0 + 1.6 / np.where(h_theory > 0, h_theory, 1e-30))
                ax_res.plot(h_theory, A_R_theory, "C1", label="theory")
                ax_res.set_xlabel(r"$h = \sqrt{\epsilon} / q^2$")
                ax_res.set_ylabel(r"$A_R$")
                ax_res.set_ylim(
                    0, np.max(A_R_vals) * 1.1 if np.max(A_R_vals) > 0 else 1
                )
                ax_res.legend(fontsize="small")

                # --- Result vs x ---
                ax_xa = axes[2]
                xa_vals = coord_arr[1, :] * par.major_R / par.minor_r
                labels_p = [r"$A_R$", r"$\gamma_G$", r"$\omega_G$"]
                for p in range(3):
                    ax_xa.plot(xa_vals, fit_res[p, :], "x", color=f"C{p}", markersize=8)
                    ax_xa.plot(
                        xa_vals,
                        GaoZhou_res[p, :],
                        "-",
                        color=f"C{p}",
                        label=labels_p[p],
                    )
                ax_xa.set_xlabel("x/a")
                ax_xa.legend(["GENE", "theory"], fontsize="small")

            fig.tight_layout()
            # --- Data output ---
            xind = n_kxind // 2
            real_temp = np.real(full_data[xind, 0, isp_idx, :])
            imag_temp = np.imag(full_data[xind, 0, isp_idx, :])

            write_dat(
                state,
                self.name,
                np.column_stack([time, real_temp, imag_temp]),
                species=[sp],
                header=["t", f"Re[{var_label}]", f"Im[{var_label}]"],
                comment_lines=[
                    f"xind= {rm0es(xind)}, "
                    f"x/a= {rm0es(coord_arr[1, xind] * par.major_R / par.minor_r)}"
                    f", q= {rm0es(coord_arr[0, xind])}",
                    f"Fit:    {rm0es(fit_res[0, xind])},"
                    f"{rm0es(fit_res[1, xind])},{rm0es(fit_res[2, xind])}",
                    f"Analytic (Gao, Zhou/Yu): "
                    f"{rm0es(GaoZhou_res[0, xind])},"
                    f"{rm0es(GaoZhou_res[1, xind])},"
                    f"{rm0es(GaoZhou_res[2, xind])}",
                ],
            )

            if n_kxind * n_zind > 1:
                xa = coord_arr[1, :] * par.major_R / par.minor_r
                write_dat(
                    state,
                    self.name,
                    np.column_stack(
                        [
                            xa,
                            coord_arr[0, :],
                            fit_res[0, :],
                            fit_res[1, :],
                            fit_res[2, :],
                            GaoZhou_res[0, :],
                            GaoZhou_res[1, :],
                            GaoZhou_res[2, :],
                        ]
                    ),
                    species=[sp],
                    header=[
                        "x/a",
                        "q",
                        "A_R",
                        "gamma",
                        "omega",
                        "A_R(theo)",
                        "gam(theo)",
                        "om(theo)",
                    ],
                    append=True,
                )

            save_all_figures(state, fig, self.name, species=[sp])
