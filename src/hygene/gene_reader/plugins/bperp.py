"""B_perp diagnostic plugin.

Transpiled from IDL prog/bperp.pro (~320 lines).

Shows time traces of perpendicular magnetic field fluctuations B_x, B_y (and optionally
E_x, E_y and B_parallel) derived from the A_parallel and phi fields in Fourier space.
Supports multiple normalization modes and optional growth-rate fitting.

Requires nonlinear electromagnetic runs (n_fields >= 2, nonlinear).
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


class BperpPlugin(DiagnosticPlugin):
    """Perpendicular magnetic field fluctuation time traces.

    Computes RMS of B_x = -ky*Apar and B_y = kx*Apar in Fourier space, with optional
    E_x/E_y from phi and B_parallel, supporting several normalization options and
    growth-rate fitting per (kx,ky) mode.
    """

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.MOM_NL,
            title="B_perp",
            help_text=(
                "Shows time trace of perpendicular magnetic field fluctuations."
            ),
            ext_vars=[
                ExternalVar(
                    "normalize",
                    "0: rms of B_perp (default), 1: rms of B_perp/B_0, "
                    "2: B_perp_rms/B_0_rms, 3: divide data by B_y,max(t)",
                    "0",
                ),
                ExternalVar(
                    "gamma_kx",
                    "indices of kx for growth rate fit; default: off/avg. "
                    "(if ky is specified; -1)",
                    "0",
                ),
                ExternalVar(
                    "gamma_ky",
                    "indices of ky for growth rate fit; default: off/1st "
                    "finite (if kx is specified)",
                    "0",
                ),
                ExternalVar(
                    "add_Exy",
                    "also display the electric field",
                    "1",
                ),
                ExternalVar(
                    "add_Bpar",
                    "display B_parallel (if available)",
                    "1",
                ),
            ],
        )

    def init(self) -> None:
        state = self.state
        par = state.par

        if par.n_fields <= 1 or not par.nonlinear:
            print(f"{self.name}: need nonlinear electromagnetic runs")
            self.selected = False
            return

        ev = self.ext_vars
        norm = _parse_int(ev.get("normalize", 0))

        # Growth-rate fitting setup
        gfit = False
        kx_avg = False
        kx_indices: list[int] | None = None
        ky_indices: list[int] | None = None

        gamma_kx_raw = ev.get("gamma_kx", 0)
        gamma_ky_raw = ev.get("gamma_ky", 0)

        has_gamma_kx = not (
            isinstance(gamma_kx_raw, (int, float)) and int(gamma_kx_raw) == 0
        )
        has_gamma_ky = not (
            isinstance(gamma_ky_raw, (int, float)) and int(gamma_ky_raw) == 0
        )

        # If only ky specified, default kx to -1 (average)
        if not has_gamma_kx and has_gamma_ky:
            gamma_kx_raw = -1
            has_gamma_kx = True

        if has_gamma_kx:
            gfit = True
            kx_list = _parse_int_list(gamma_kx_raw)
            if kx_list[0] == -1:
                kx_indices = list(range(par.nkx0))
                kx_avg = True
            else:
                # Filter valid positive kx indices
                half = par.nkx0 - par.nkx0 // 2 - 1
                kx_pos = [k for k in kx_list if k <= half]
                if not kx_pos:
                    kx_pos = [min(1, par.nkx0 - 1)]
                # Add corresponding negative kx
                kx_neg = [par.nkx0 - k for k in kx_pos if k != 0]
                kx_indices = kx_pos + kx_neg

            if not has_gamma_ky:
                ky_indices = [1]

        if has_gamma_ky:
            gfit = True
            ky_indices = _parse_int_list(gamma_ky_raw)
            if not has_gamma_kx:
                kx_indices = [min(1, par.nkx0 - 1)]

        add_Exy = bool(_parse_int(ev.get("add_Exy", 1)))
        add_Bpar = bool(_parse_int(ev.get("add_Bpar", 1))) and par.n_fields >= 3

        # Geometry-based normalization
        geom = state.series.geom
        B_0_inv = None
        B_0_rms_inv = None
        if norm == 1 and geom is not None and geom.Bfield is not None:
            B_0_inv = 1.0 / geom.Bfield
        if (
            norm == 2
            and geom is not None
            and geom.Bfield is not None
            and geom.jac_norm is not None
        ):
            B_0_rms_inv = 1.0 / np.sqrt(
                np.sum(geom.Bfield**2 * geom.jac_norm) / par.nz0
            )

        self.internal_vars.update(
            {
                "norm": norm,
                "gfit": gfit,
                "kx_avg": kx_avg,
                "kx": kx_indices,
                "ky": ky_indices,
                "add_Exy": add_Exy,
                "add_Bpar": add_Bpar,
                "B_0_inv": B_0_inv,
                "B_0_rms_inv": B_0_rms_inv,
                "time_steps": [],
                "B_x_rms_steps": [],
                "B_y_rms_steps": [],
                "E_x_rms_steps": [],
                "E_y_rms_steps": [],
                "B_par_rms_steps": [],
                "B_ymax_steps": [],
            }
        )

        kxky_vars = [0, 1] if add_Exy else [1]
        fft_format(state, kxky=kxky_vars)
        if add_Bpar:
            fft_format(state, kxky=[2])

    def loop(self) -> None:
        state = self.state
        par = state.par
        mom = state.mom_struct
        if mom is None:
            return

        i = self.internal_vars
        series = state.series
        geom = series.geom

        nkx0 = par.nkx0
        nky0 = par.nky0
        nz0 = par.nz0

        ky_arr = series.ky if series.ky is not None else np.arange(nky0, dtype=float)
        kx_arr = series.kx if series.kx is not None else np.arange(nkx0, dtype=float)

        # Get kx 1-D array (first column if 2-D)
        if kx_arr.ndim > 1:
            kx_1d = kx_arr[:, 0]
        else:
            kx_1d = kx_arr

        # Get ky 1-D array
        ky_1d = ky_arr.ravel() if ky_arr.ndim == 1 else ky_arr[:nky0]

        jac_norm = geom.jac_norm if geom is not None else np.ones(nz0)

        # Apar field data (var index 1)
        apar_data = mom.kxky.get((0, 1))
        if apar_data is None:
            return

        if not i["gfit"]:
            # Full mode: compute rms over all kx, ky modes
            # B_x = -ky * Apar,  B_y = kx * Apar (sign omitted for rms)
            ky_3d = np.broadcast_to(
                ky_1d[np.newaxis, :nky0, np.newaxis],
                (nkx0, nky0, nz0),
            )
            kx_3d = np.broadcast_to(
                kx_1d[:nkx0, np.newaxis, np.newaxis],
                (nkx0, nky0, nz0),
            )

            B_x_sqd = np.abs(ky_3d * apar_data) ** 2
            B_y_sqd = np.abs(kx_3d * apar_data) ** 2

            # Sum over kx to get (nky0, nz0) then sum ky with factor of 2
            B_x_by_kx = np.sum(B_x_sqd, axis=0)  # (nky0, nz0)
            B_y_by_kx = np.sum(B_y_sqd, axis=0)

            B_x_rms_z = (
                B_x_by_kx[0, :] + 2.0 * np.sum(B_x_by_kx[1:nky0, :], axis=0)
                if nky0 > 1
                else B_x_by_kx[0, :]
            )
            B_y_rms_z = (
                B_y_by_kx[0, :] + 2.0 * np.sum(B_y_by_kx[1:nky0, :], axis=0)
                if nky0 > 1
                else B_y_by_kx[0, :]
            )

            # Normalize by B_0 if requested
            if i["norm"] == 1 and i["B_0_inv"] is not None:
                B_x_rms_z *= i["B_0_inv"] ** 2
                B_y_rms_z *= i["B_0_inv"] ** 2

            # z-average with Jacobian weight
            B_x_rms = float(np.sqrt(np.sum(B_x_rms_z * jac_norm) / nz0))
            B_y_rms = float(np.sqrt(np.sum(B_y_rms_z * jac_norm) / nz0))

            # E fields
            E_x_rms = 0.0
            E_y_rms = 0.0
            if i["add_Exy"]:
                phi_data = mom.kxky.get((0, 0))
                if phi_data is not None:
                    E_x_sqd = np.abs(kx_3d * phi_data) ** 2
                    E_y_sqd = np.abs(ky_3d * phi_data) ** 2

                    E_x_by_kx = np.sum(E_x_sqd, axis=0)
                    E_y_by_kx = np.sum(E_y_sqd, axis=0)

                    E_x_rms_z = (
                        E_x_by_kx[0, :] + 2.0 * np.sum(E_x_by_kx[1:nky0, :], axis=0)
                        if nky0 > 1
                        else E_x_by_kx[0, :]
                    )
                    E_y_rms_z = (
                        E_y_by_kx[0, :] + 2.0 * np.sum(E_y_by_kx[1:nky0, :], axis=0)
                        if nky0 > 1
                        else E_y_by_kx[0, :]
                    )

                    if i["norm"] == 1 and i["B_0_inv"] is not None:
                        E_x_rms_z *= i["B_0_inv"] ** 2
                        E_y_rms_z *= i["B_0_inv"] ** 2

                    E_x_rms = float(np.sqrt(np.sum(E_x_rms_z * jac_norm) / nz0))
                    E_y_rms = float(np.sqrt(np.sum(E_y_rms_z * jac_norm) / nz0))

            # B_parallel
            B_par_rms = 0.0
            if i["add_Bpar"]:
                bpar_data = mom.kxky.get((0, 2))
                if bpar_data is not None:
                    B_par_sqd = np.abs(bpar_data) ** 2
                    B_par_by_kx = np.sum(B_par_sqd, axis=0)
                    B_par_rms_z = (
                        B_par_by_kx[0, :] + 2.0 * np.sum(B_par_by_kx[1:nky0, :], axis=0)
                        if nky0 > 1
                        else B_par_by_kx[0, :]
                    )
                    if i["norm"] == 1 and i["B_0_inv"] is not None:
                        B_par_rms_z *= i["B_0_inv"] ** 2
                    B_par_rms = float(np.sqrt(np.sum(B_par_rms_z * jac_norm) / nz0))

            # Norm == 2: divide by B_0_rms after z-averaging
            if i["norm"] == 2 and i["B_0_rms_inv"] is not None:
                B_x_rms *= i["B_0_rms_inv"]
                B_y_rms *= i["B_0_rms_inv"]
                E_x_rms *= i["B_0_rms_inv"]
                E_y_rms *= i["B_0_rms_inv"]
                B_par_rms *= i["B_0_rms_inv"]

        else:
            # Growth-rate fitting mode: compute per (kx, ky) pair
            kx_sel = i["kx"]
            ky_sel = i["ky"]
            if kx_sel is None or ky_sel is None:
                return

            nkx_sel = len(kx_sel)
            nky_sel = len(ky_sel)

            B_x_rms = np.zeros((nkx_sel, nky_sel))
            B_y_rms = np.zeros((nkx_sel, nky_sel))
            E_x_rms = np.zeros((nkx_sel, nky_sel))
            E_y_rms = np.zeros((nkx_sel, nky_sel))
            B_par_rms = np.zeros((nkx_sel, nky_sel))

            for ix, kxi in enumerate(kx_sel):
                for iy, kyi in enumerate(ky_sel):
                    if kxi >= nkx0 or kyi >= nky0:
                        continue

                    a_slice = apar_data[kxi, kyi, :]  # (nz0,)
                    B_x_sqd_z = np.abs(ky_1d[kyi] * a_slice) ** 2
                    B_y_sqd_z = np.abs(kx_1d[kxi] * a_slice) ** 2

                    if i["norm"] == 1 and i["B_0_inv"] is not None:
                        B_x_sqd_z *= i["B_0_inv"] ** 2
                        B_y_sqd_z *= i["B_0_inv"] ** 2

                    B_x_rms[ix, iy] = np.sqrt(np.sum(B_x_sqd_z * jac_norm) / nz0)
                    B_y_rms[ix, iy] = np.sqrt(np.sum(B_y_sqd_z * jac_norm) / nz0)

                    if i["add_Exy"]:
                        phi_data = mom.kxky.get((0, 0))
                        if phi_data is not None:
                            p_slice = phi_data[kxi, kyi, :]
                            E_x_rms[ix, iy] = np.sqrt(
                                np.sum(np.abs(kx_1d[kxi] * p_slice) ** 2 * jac_norm)
                                / nz0
                            )
                            E_y_rms[ix, iy] = np.sqrt(
                                np.sum(np.abs(ky_1d[kyi] * p_slice) ** 2 * jac_norm)
                                / nz0
                            )

                    if i["add_Bpar"]:
                        bpar_data = mom.kxky.get((0, 2))
                        if bpar_data is not None:
                            B_par_rms[ix, iy] = np.sqrt(
                                np.sum(np.abs(bpar_data[kxi, kyi, :]) ** 2 * jac_norm)
                                / nz0
                            )

            if i["norm"] == 2 and i["B_0_rms_inv"] is not None:
                B_x_rms *= i["B_0_rms_inv"]
                B_y_rms *= i["B_0_rms_inv"]
                E_x_rms *= i["B_0_rms_inv"]
                E_y_rms *= i["B_0_rms_inv"]
                B_par_rms *= i["B_0_rms_inv"]

            if i["kx_avg"]:
                B_x_rms = np.sum(B_x_rms, axis=0, keepdims=True)
                B_y_rms = np.sum(B_y_rms, axis=0, keepdims=True)
                E_x_rms = np.sum(E_x_rms, axis=0, keepdims=True)
                E_y_rms = np.sum(E_y_rms, axis=0, keepdims=True)
                B_par_rms = np.sum(B_par_rms, axis=0, keepdims=True)

        i["time_steps"].append(state.mom_time)
        i["B_x_rms_steps"].append(B_x_rms)
        i["B_y_rms_steps"].append(B_y_rms)
        i["E_x_rms_steps"].append(E_x_rms)
        i["E_y_rms_steps"].append(E_y_rms)
        i["B_par_rms_steps"].append(B_par_rms)

    def output(self) -> None:
        import matplotlib.pyplot as plt

        state = self.state
        par = state.par
        series = state.series
        i = self.internal_vars

        if not i["time_steps"]:
            print(f"{self.name}: no data collected")
            return

        time = np.array(i["time_steps"])
        B_x_all = np.array(i["B_x_rms_steps"])
        B_y_all = np.array(i["B_y_rms_steps"])
        len(time)

        time_str = get_var_string(state, 0, time=True, units=True)

        # Norm labels
        norm_labels = {
            0: (
                r"$\langle B_{x,y}^2\rangle^{1/2}$",
                r"$\langle E_{x,y}^2\rangle^{1/2}$",
                r"$\langle B_\parallel^2\rangle^{1/2}$",
            ),
            1: (
                r"$\langle (B_{x,y}/B_0)^2\rangle^{1/2}$",
                r"$\langle (E_{x,y}/B_0)^2\rangle^{1/2}$",
                r"$\langle (B_\parallel/B_0)^2\rangle^{1/2}$",
            ),
            2: (
                r"$\langle B_{x,y}^2\rangle^{1/2}/\langle B_0^2\rangle^{1/2}$",
                r"$\langle E_{x,y}^2\rangle^{1/2}/\langle B_0^2\rangle^{1/2}$",
                r"$\langle B_\parallel^2\rangle^{1/2}/\langle B_0^2\rangle^{1/2}$",
            ),
            3: (
                r"$\langle B_{x,y}^2\rangle^{1/2}$",
                r"$\langle E_{x,y}^2\rangle^{1/2}$",
                r"$\langle B_\parallel^2\rangle^{1/2}$",
            ),
        }
        ylabel_B, ylabel_E, ylabel_Bp = norm_labels.get(i["norm"], norm_labels[0])

        all_figs = []

        if not i["gfit"]:
            # --- Scalar RMS time traces ---
            # Determine how many field categories to plot
            E_x_all: np.ndarray = np.array([])
            E_y_all: np.ndarray = np.array([])
            B_par_all: np.ndarray = np.array([])
            categories = [("B", B_x_all, B_y_all, ylabel_B)]
            if i["add_Exy"]:
                E_x_all = np.array(i["E_x_rms_steps"])
                E_y_all = np.array(i["E_y_rms_steps"])
                categories.append(("E", E_x_all, E_y_all, ylabel_E))
            if i["add_Bpar"]:
                B_par_all = np.array(i["B_par_rms_steps"])
                categories.append(("B_par", B_par_all, B_par_all, ylabel_Bp))

            fig, axes = plt.subplots(
                len(categories),
                1,
                figsize=(10, 4 * len(categories)),
                squeeze=False,
            )

            for idx, (label, x_rms, y_rms, ylabel) in enumerate(categories):
                ax = axes[idx, 0]
                x_avg = float(np.mean(x_rms))
                y_avg = float(np.mean(y_rms))

                if label == "B_par":
                    ax.plot(time, x_rms.ravel(), "C0", label=r"$B_\parallel$")
                    ax.axhline(x_avg, color="C0", linestyle="--", alpha=0.5)
                    print(f"{self.name}: {ylabel} = {rm0es(x_avg, prec=4)}")
                else:
                    ax.plot(time, x_rms.ravel(), "C0", label=f"{label}_x")
                    ax.plot(time, y_rms.ravel(), "C1", label=f"{label}_y")
                    ax.axhline(x_avg, color="C0", linestyle="--", alpha=0.5)
                    ax.axhline(y_avg, color="C1", linestyle="--", alpha=0.5)
                    print(
                        f"{self.name}: {ylabel} = "
                        f"{rm0es(x_avg, prec=4)}, {rm0es(y_avg, prec=4)}"
                    )

                ax.set_xlabel(time_str)
                ax.set_ylabel(ylabel)
                ax.legend(fontsize="small")

            fig.suptitle("B_perp time traces", fontsize=12)
            fig.tight_layout()
            all_figs.append((fig, "_traces"))

            # Write data
            dat_cols = [time, B_x_all.ravel(), B_y_all.ravel()]
            headers = ["t", "B_x_rms", "B_y_rms"]
            if i["add_Exy"]:
                dat_cols.extend([E_x_all.ravel(), E_y_all.ravel()])
                headers.extend(["E_x_rms", "E_y_rms"])
            if i["add_Bpar"]:
                dat_cols.append(B_par_all.ravel())
                headers.append("B_par_rms")
            write_dat(
                state,
                self.name,
                np.column_stack(dat_cols),
                header=headers,
            )

        else:
            # --- Growth-rate fitting per (kx, ky) ---
            kx_sel = i["kx"]
            ky_sel = i["ky"]
            if kx_sel is None or ky_sel is None:
                return

            nkx = 1 if i["kx_avg"] else len(kx_sel)
            nky = len(ky_sel)

            B_x_arr = np.array(B_x_all)  # (n_steps, nkx, nky)
            B_y_arr = np.array(B_y_all)

            if B_x_arr.ndim == 1:
                B_x_arr = B_x_arr[:, np.newaxis, np.newaxis]
                B_y_arr = B_y_arr[:, np.newaxis, np.newaxis]
            elif B_x_arr.ndim == 2:
                B_x_arr = (
                    B_x_arr[:, :, np.newaxis] if nky == 1 else B_x_arr[:, np.newaxis, :]
                )
                B_y_arr = (
                    B_y_arr[:, :, np.newaxis] if nky == 1 else B_y_arr[:, np.newaxis, :]
                )

            kx_1d = (
                series.kx[:, 0]
                if series.kx is not None and series.kx.ndim > 1
                else (
                    series.kx
                    if series.kx is not None
                    else np.arange(par.nkx0, dtype=float)
                )
            )
            ky_1d = (
                series.ky if series.ky is not None else np.arange(par.nky0, dtype=float)
            )

            for iy in range(nky):
                for ix in range(nkx):
                    bx_trace = B_x_arr[:, ix, iy]
                    by_trace = B_y_arr[:, ix, iy]

                    # Log-linear fit for growth rate
                    valid_x = bx_trace > 0
                    valid_y = by_trace > 0
                    coeff_x: np.ndarray = np.array([0.0, 0.0])
                    coeff_y: np.ndarray = np.array([0.0, 0.0])

                    if np.sum(valid_x) >= 2 and np.sum(valid_y) >= 2:
                        coeff_x = np.polyfit(
                            time[valid_x], np.log(bx_trace[valid_x]), 1
                        )
                        coeff_y = np.polyfit(
                            time[valid_y], np.log(by_trace[valid_y]), 1
                        )
                        gamma_x = coeff_x[0]
                        gamma_y = coeff_y[0]
                    else:
                        gamma_x = gamma_y = 0.0

                    kx_str = (
                        "avg."
                        if i["kx_avg"]
                        else rm0es(
                            kx_1d[kx_sel[ix]]
                            if kx_sel[ix] < len(kx_1d)
                            else kx_sel[ix],
                            prec=5,
                        )
                    )
                    ky_val = (
                        ky_1d[ky_sel[iy]] if ky_sel[iy] < len(ky_1d) else ky_sel[iy]
                    )
                    print(
                        f"gamma(kx={kx_str},ky={rm0es(ky_val)}) "
                        f"for Bx, By: "
                        f"{rm0es(gamma_x, prec=6)}, {rm0es(gamma_y, prec=6)}"
                    )

                    fig, ax = plt.subplots(figsize=(8, 5))
                    ax.semilogy(time, bx_trace, "C0", label=r"$B_x$")
                    ax.semilogy(time, by_trace, "C1", label=r"$B_y$")

                    # Plot fit lines
                    if gamma_x != 0:
                        ax.semilogy(
                            time,
                            np.exp(coeff_x[1] + time * coeff_x[0]),
                            "C0",
                            linestyle=":",
                            alpha=0.7,
                        )
                    if gamma_y != 0:
                        ax.semilogy(
                            time,
                            np.exp(coeff_y[1] + time * coeff_y[0]),
                            "C1",
                            linestyle=":",
                            alpha=0.7,
                        )

                    ax.set_xlabel(time_str)
                    ax.set_ylabel(ylabel_B)
                    ax.set_title(f"$k_x$={kx_str}, $k_y$={rm0es(ky_val, prec=5)}")
                    ax.legend(fontsize="small")
                    fig.tight_layout()

                    all_figs.append((fig, f"_kx{ix}_ky{iy}"))

        save_all_figures(state, all_figs, self.name)
