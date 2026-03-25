"""Energy contour plot diagnostic plugin.

Transpiled from IDL prog/energycont.pro (~502 lines).

Draws contour plots of energy quantities (E_tot, dE/dt, drive, collisions, dissipation,
nonlinearity) in a specified x-y plane.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from hygene.gene_reader.lib.energy_lib import fft_format_en
from hygene.gene_reader.lib.tools import TimeAverage
from hygene.gene_reader.output.device import save_all_figures, write_dat
from hygene.gene_reader.plugins.base import (
    DiagInfo,
    DiagnosticPlugin,
    DiagType,
    ExternalVar,
)


def _parse_int_list(value: Any) -> list[int]:
    if value is None or value == "" or value == "0":
        return []
    if isinstance(value, (list, np.ndarray)):
        return [int(v) for v in value]
    if isinstance(value, str):
        parts = value.replace("[", "").replace("]", "").split(",")
        return [int(v.strip()) for v in parts if v.strip()]
    return [int(value)]


# Energy variable labels
EN_VAR_LABELS = [
    r"$E_\mathrm{tot}$",
    r"$dE/dt|_\mathrm{NC}$",
    r"$Q = dE/dt|_\mathrm{drive}$",
    r"$C = dE/dt|_\mathrm{coll}$",
    r"$D$ (hyp z,v,x,y)",
    r"$dE/dt|_\mathrm{NL}$",
    r"$\frac{1}{E} dE/dt|_\mathrm{NL}$",
]

EN_VAR_LABELS_TAVG = [
    r"$\langle E_\mathrm{tot}\rangle_t$",
    r"$\langle dE/dt|_\mathrm{NC}\rangle_t$",
    r"$\langle Q\rangle_t$",
    r"$\langle C\rangle_t$",
    r"$\langle D\rangle_t$",
    r"$\langle dE/dt|_\mathrm{NL}\rangle_t$",
    r"$\langle\frac{1}{E} dE/dt|_\mathrm{NL}\rangle_t$",
]

EN_VAR_PLAIN = [
    "E_tot",
    "dEdt_NC",
    "Q_drive",
    "C_coll",
    "D_hyp",
    "dEdt_NL",
    "1_E_dEdt_NL",
]


class EnergycontPlugin(DiagnosticPlugin):
    """Energy contour plot diagnostic.

    Produces contour plots of energy balance quantities in the kx-ky (or x-y) plane.
    """

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.ENERGY,
            title="Contour plots",
            help_text=(
                "Draws a time series of color-coded contour plots "
                "of an energy quantity in a specified x-y plane."
            ),
            ext_vars=[
                ExternalVar(
                    "vars",
                    "energy quantities (0:E, 1:dEdt_NC, 2:drive, 3:coll, 4:diss, 5:NL)",
                    "0,1",
                ),
                ExternalVar(
                    "zind",
                    "parallel (z) index of x-y plane; -1 for z-average",
                    "-1",
                ),
                ExternalVar("kx2x", "toggle x direction: Fourier to real space", "0"),
                ExternalVar("ky2y", "toggle y direction: Fourier to real space", "0"),
            ],
        )

    def init(self) -> None:
        par = self.state.par
        series = self.state.series

        vars_ = _parse_int_list(self.ext_vars.get("vars", "0,1"))
        if not vars_:
            vars_ = [0, 1]

        zind = int(self.ext_vars.get("zind", -1))
        if zind >= par.nz0:
            zind = -1

        kx2x = int(self.ext_vars.get("kx2x", 0))
        ky2y = int(self.ext_vars.get("ky2y", 0))

        fft_mode = 3 - kx2x - 2 * ky2y
        nkx0 = par.nkx0
        nky0 = par.nky0

        # Register FFT requests based on mode
        if fft_mode == 0:
            fft_format_en(self.state, sxsy=vars_)
        elif fft_mode == 1:
            fft_format_en(self.state, kxsy=vars_)
        elif fft_mode == 2:
            fft_format_en(self.state, sxky=vars_)
        else:
            fft_format_en(self.state, kxky=vars_)

        # Compute extra points for boundary conditions
        add_x_pt = 0
        if not kx2x and not (nkx0 % 2):
            add_x_pt = -1
        if kx2x and par.x_local and not (nkx0 % 2):
            add_x_pt = 1

        add_y_pt = 1 if ky2y else -1

        # Build axis arrays
        if fft_mode == 0:  # x, y
            x_axis = np.arange(nkx0 + add_x_pt) * series.dx - 0.5 * series.lx
            y_axis = np.arange(2 * nky0 + add_y_pt) * series.dy - 0.5 * series.ly
        elif fft_mode == 1:  # kx, y
            x_axis = (np.arange(nkx0 + add_x_pt) - nkx0 + nkx0 // 2 + 1) * (
                2.0 * np.pi / series.lx
            )
            y_axis = np.arange(2 * nky0 + add_y_pt) * series.dy - 0.5 * series.ly
        elif fft_mode == 2:  # x, ky
            x_axis = np.arange(nkx0 + add_x_pt) * series.dx - 0.5 * series.lx
            y_axis = (np.arange(2 * nky0 + add_y_pt) - nky0 + 1) * (
                2.0 * np.pi / series.ly
            )
        else:  # kx, ky
            x_axis = (np.arange(nkx0 + add_x_pt) - nkx0 + nkx0 // 2 + 1) * (
                2.0 * np.pi / series.lx
            )
            y_axis = (np.arange(2 * nky0 + add_y_pt) - nky0 + 1) * (
                2.0 * np.pi / series.ly
            )

        self.internal_vars.update(
            {
                "vars": vars_,
                "add_x_pt": add_x_pt,
                "add_y_pt": add_y_pt,
                "zind": zind,
                "fft_mode": fft_mode,
                "x_axis": x_axis,
                "y_axis": y_axis,
                "tavg": TimeAverage(),
            }
        )

    def loop(self) -> None:
        state = self.state
        par = state.par
        i = self.internal_vars

        energy_fields = getattr(state, "_energy_fields", None)
        if energy_fields is None:
            return

        vars_ = i["vars"]
        fft_mode = i["fft_mode"]
        zind = i["zind"]
        add_x_pt = i["add_x_pt"]
        add_y_pt = i["add_y_pt"]

        nkx0 = par.nkx0
        nky0 = par.nky0
        geom = state.series.geom

        # Get Jacobian for z-averaging
        if geom is not None and geom.jacobian is not None:
            jac = geom.jacobian
            if jac.ndim > 1:
                jac = jac[:, 0]
            jac_norm = jac / np.sum(jac)
        else:
            jac_norm = np.ones(par.nz0) / par.nz0

        data = np.zeros((nkx0 + add_x_pt, 2 * nky0 + add_y_pt, len(vars_)))

        for vi, var in enumerate(vars_):
            if var >= len(energy_fields):
                continue
            md = energy_fields[var]

            if fft_mode == 0 and md.sxsy is not None:  # x, y
                if zind != -1:
                    data_temp = md.sxsy[:, :, zind]
                else:
                    data_temp = np.sum(
                        md.sxsy * jac_norm[np.newaxis, np.newaxis, :], axis=2
                    )
                # Fill data array
                nx, ny = data_temp.shape
                data[: min(nx, nkx0), : min(ny, 2 * nky0), vi] = data_temp[
                    :nkx0, : 2 * nky0
                ]
                if add_x_pt > 0:
                    data[nkx0, :, vi] = data[0, :, vi]
                if add_y_pt > 0:
                    data[:, 2 * nky0, vi] = data[:, 0, vi]

            elif fft_mode == 1 and md.kxsy is not None:  # kx, y
                if zind != -1:
                    data_temp = md.kxsy[:, :, zind]
                else:
                    data_temp = np.sum(
                        md.kxsy * jac_norm[np.newaxis, np.newaxis, :], axis=2
                    )
                # Shift kx and fill
                half = nkx0 // 2
                shifted = np.zeros((nkx0 + add_x_pt, data_temp.shape[1]))
                shifted[half - 1 :, : data_temp.shape[1]] = data_temp[: half + 1, :]
                shifted[: half - 1, : data_temp.shape[1]] = data_temp[half + 1 :, :][
                    ::-1, :
                ]
                data[:, : data_temp.shape[1], vi] = shifted
                if add_y_pt > 0:
                    data[:, 2 * nky0, vi] = data[:, 0, vi]

            elif fft_mode == 2 and md.sxky is not None:  # x, ky
                if zind != -1:
                    data_temp = md.sxky[:, :, zind]
                else:
                    data_temp = np.sum(
                        md.sxky * jac_norm[np.newaxis, np.newaxis, :], axis=2
                    )
                # Mirror ky
                data[:nkx0, nky0 - 1 : nky0 - 1 + data_temp.shape[1], vi] = data_temp[
                    :nkx0, :
                ]
                for y in range(nky0 - 1):
                    data[:nkx0, y, vi] = data[:nkx0, 2 * nky0 - 2 - y, vi]
                if add_x_pt > 0:
                    data[nkx0, :, vi] = data[0, :, vi]

            elif md.kxky is not None:  # kx, ky
                if zind != -1:
                    data_temp = md.kxky[:, :, zind]
                else:
                    data_temp = np.sum(
                        md.kxky * jac_norm[np.newaxis, np.newaxis, :], axis=2
                    )
                # Shift both kx and ky
                half = nkx0 // 2
                # Positive kx, positive ky
                data[half - 1 : nkx0, nky0 - 1 : nky0 - 1 + data_temp.shape[1], vi] = (
                    data_temp[: half + 1, :]
                )
                # Negative kx, positive ky
                if data_temp.shape[0] > half + 1:
                    data[: half - 1, nky0 - 1 : nky0 - 1 + data_temp.shape[1], vi] = (
                        data_temp[half + 1 :, :]
                    )
                # Mirror for negative ky
                data[:, : nky0 - 1, vi] = data[:, 2 * nky0 - 2 : nky0 - 1 : -1, vi][
                    ::-1, :
                ]

        i["tavg"].add(state.energy_time, data)

    def output(self) -> None:
        import matplotlib.pyplot as plt

        state = self.state
        i = self.internal_vars

        tavg: TimeAverage = i["tavg"]
        if tavg.n_steps < 1:
            print(f"{self.name}: no data collected")
            return

        vars_ = i["vars"]
        fft_mode = i["fft_mode"]
        x_axis = i["x_axis"]
        y_axis = i["y_axis"]
        n_vars = len(vars_)

        # IDL energycont uses fwd=0 (always time-averaged)
        data_tavg = tavg.get_average()  # (nx, ny, n_vars)

        x_label = (
            r"$x / \rho_\mathrm{ref}$"
            if fft_mode in (0, 2)
            else r"$k_x \rho_\mathrm{ref}$"
        )
        y_label = (
            r"$y / \rho_\mathrm{ref}$"
            if fft_mode in (0, 1)
            else r"$k_y \rho_\mathrm{ref}$"
        )

        times_arr = np.array(tavg._times)
        tmin = times_arr[0]
        tmax = times_arr[-1]
        trange = f"t=[{tmin:.2f},{tmax:.2f}]"

        # Time-averaged contour plots
        fig, axes_arr = plt.subplots(
            n_vars,
            1,
            figsize=(8, 5 * n_vars),
            squeeze=False,
        )

        for v_idx in range(n_vars):
            ax = axes_arr[v_idx, 0]
            vi = vars_[v_idx]
            label = (
                EN_VAR_LABELS_TAVG[vi]
                if vi < len(EN_VAR_LABELS_TAVG)
                else f"<var {vi}>_t"
            )

            plot_data = data_tavg[: len(x_axis), : len(y_axis), v_idx]
            vmax = np.max(np.abs(plot_data))
            if vmax == 0:
                vmax = 1.0

            pcm = ax.pcolormesh(
                x_axis,
                y_axis,
                plot_data.T,
                shading="auto",
                cmap="RdBu_r",
                vmin=-vmax,
                vmax=vmax,
            )
            fig.colorbar(pcm, ax=ax, label=label)
            ax.set_xlabel(x_label)
            ax.set_ylabel(y_label)
            ax.set_title(f"{label}")
            ax.text(
                0.02,
                0.02,
                trange,
                transform=ax.transAxes,
                fontsize=9,
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
            )

        fig.tight_layout()
        save_all_figures(state, fig, self.name)

        # Data output
        for v_idx in range(n_vars):
            vi = vars_[v_idx]
            plain = EN_VAR_PLAIN[vi] if vi < len(EN_VAR_PLAIN) else f"var{vi}"
            write_dat(
                state,
                self.name,
                data_tavg[: len(x_axis), : len(y_axis), v_idx],
                comment_lines=[f"time avg., variable: {plain}({x_label},{y_label})"],
                append=(v_idx > 0),
            )
