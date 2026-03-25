"""NLT terms diagnostic plugin.

Transpiled from IDL prog/nltterms.pro (~116 lines).

Plots individual nonlinear transfer energy terms from the nlt_info.dat ASCII file,
showing E_k, dE/dt_NL, and dE/dt_lin for each tracked mode.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from hygene.gene_reader.output.device import save_all_figures, write_dat
from hygene.gene_reader.plugins.base import (
    DiagInfo,
    DiagnosticPlugin,
    DiagType,
    ExternalVar,
)


def _parse_int_list(value: Any, default: list[int] | None = None) -> list[int]:
    """Parse external variable into a list of integers."""
    if value is None or value == "":
        return default if default is not None else []
    if isinstance(value, (list, np.ndarray)):
        return [int(v) for v in value]
    if isinstance(value, str):
        parts = value.replace("[", "").replace("]", "").split(",")
        result = []
        for v in parts:
            v = v.strip()
            if v:
                result.append(int(v))
        return result if result else (default if default is not None else [])
    return [int(value)]


def _parse_float_list(value: Any, default: list[float] | None = None) -> list[float]:
    """Parse external variable into a list of floats."""
    if value is None or value == "" or value == "0":
        return default if default is not None else []
    if isinstance(value, (list, np.ndarray)):
        return [float(v) for v in value]
    if isinstance(value, str):
        parts = value.replace("[", "").replace("]", "").split(",")
        result = []
        for v in parts:
            v = v.strip()
            if v:
                result.append(float(v))
        return result if result else (default if default is not None else [])
    return [float(value)]


class NlttermsPlugin(DiagnosticPlugin):
    """NLT terms diagnostic.

    Plots individual nonlinear energy transfer terms from the ASCII
    nlt_info file. For each tracked mode, shows:
    - E_k: mode energy
    - dE/dt_NL: nonlinear energy transfer rate
    - dE/dt_lin: linear energy transfer rate
    """

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.NLT,
            title="NLT terms",
            help_text="Nonlinear transfer energy terms from nlt_info.dat",
            ext_vars=[
                ExternalVar(
                    "vars",
                    "Variables to plot (indices 0-20). Default: 0:20",
                    "",
                ),
                ExternalVar(
                    "trange",
                    "Time window to plot, e.g., [100,200]. Default: all",
                    "",
                ),
                ExternalVar(
                    "yrange",
                    "Y-axis range, e.g., [-1,1]. Default: auto",
                    "",
                ),
            ],
        )

    def init(self) -> None:
        e = self.ext_vars

        vars_raw = e.get("vars", "")
        if vars_raw in (None, ""):
            vars_sel = list(range(21))
        else:
            vars_sel = _parse_int_list(vars_raw, list(range(21)))

        trange = _parse_float_list(e.get("trange", ""), [-1.0, -1.0])
        yrange = _parse_float_list(e.get("yrange", ""), [-1.0, -1.0])

        if len(trange) < 2:
            trange = [-1.0, -1.0]
        if len(yrange) < 2:
            yrange = [-1.0, -1.0]

        self.internal_vars.update(
            {
                "vars": vars_sel,
                "trange": trange,
                "yrange": yrange,
            }
        )

    def loop(self) -> None:
        # This diagnostic reads from ASCII file in output(), no binary loop needed
        pass

    def output(self) -> None:
        import matplotlib.pyplot as plt

        state = self.state
        par = state.par
        i = self.internal_vars

        # Check if nltterms data is available
        nltterms = state.nltterms
        nltterms_time = state.nltterms_time

        if nltterms is None or nltterms_time is None:
            print(f"{self.name}: no nltterms data available")
            return

        if len(nltterms_time) <= 1:
            print(f"{self.name}: less than two time steps, skipping output")
            return

        trange = i["trange"]
        yrange_ext = i["yrange"]

        kxmin = 2.0 * np.pi / par.lx

        # Determine mode indices
        if par.nlp_gdt:
            kx_ind = par.nlp_kxind
            ky_ind = par.nlp_kyind
            nlt_loop_max = par.num_nlt_pod_modes
        else:
            kx_ind = par.kx_nlt_ind if par.kx_nlt_ind is not None else [0]
            ky_ind = par.ky_nlt_ind if par.ky_nlt_ind is not None else [0]
            nlt_loop_max = par.num_nlt_modes - 1

        # Apply time range
        time = nltterms_time.copy()
        if trange[0] != -1.0:
            xrange = [trange[0], trange[1]]
        else:
            xrange = [time[0], time[-1]]

        # Create output plots
        fig, axes = plt.subplots(
            nlt_loop_max + 1,
            1,
            figsize=(10, 4 * (nlt_loop_max + 1)),
            squeeze=False,
        )

        colors = {"Ek": "blue", "dE_NL": "red", "dE_lin": "green"}

        for f in range(nlt_loop_max + 1):
            ax = axes[f, 0]

            # Build plot title
            if par.nlp_gdt:
                kx_ind_int = int(kx_ind) if isinstance(kx_ind, int) else int(kx_ind[0])
                ky_ind_int = int(ky_ind) if isinstance(ky_ind, int) else int(ky_ind[0])
                kx_val = kxmin * kx_ind_int
                if kx_ind_int > par.nx0 // 2:
                    kx_val = -(par.nx0 - kx_ind_int) * kxmin
                kxstring = f"{kx_val:5.2f}"

                if f < par.num_nlt_pod_modes:
                    ptitle = (
                        f"$k_x$={kxstring}, $k_y$={ky_ind_int * par.kymin:5.2f} "
                        f"(POD n={f + 1})"
                    )
                else:
                    ptitle = (
                        f"$k_x$={kxstring}, $k_y$={ky_ind_int * par.kymin:5.2f} "
                        f"(POD n=res.)"
                    )
            else:
                kx_val = (
                    kxmin * kx_ind[f]
                    if isinstance(kx_ind, (list, np.ndarray))
                    else kxmin * kx_ind
                )
                if isinstance(kx_ind, (list, np.ndarray)):
                    if kx_ind[f] > par.nx0 // 2:
                        kx_val = -(par.nx0 - kx_ind[f]) * kxmin
                kxstring = f"{kx_val:5.2f}"
                ky_val = ky_ind[f] if isinstance(ky_ind, (list, np.ndarray)) else ky_ind
                ptitle = f"$k_x$={kxstring}, $k_y$={ky_val * par.kymin:5.2f}"

            # Data columns for this mode:
            # Column layout: f*4+0 = E_k, f*4+1 = dE/dt_NL, f*4+2 = dE/dt_lin
            # Note: The IDL plots column f*4+2, f*4+0, f*4+1 with labels
            # E_k, dE/dt_NL, dE/dt_lin
            col_ek = f * 4 + 2  # E_k (plotted first in IDL)
            col_nl = f * 4 + 0  # dE/dt_NL
            col_lin = f * 4 + 1  # dE/dt_lin

            if col_ek >= nltterms.shape[1] or col_lin >= nltterms.shape[1]:
                ax.text(
                    0.5,
                    0.5,
                    "No data",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                )
                ax.set_title(ptitle)
                continue

            # Determine y-range
            if yrange_ext[0] == -1.0:
                ymin = np.min(nltterms[:, f * 4 : f * 4 + 3])
                ymax = np.max(nltterms[:, f * 4 : f * 4 + 3])
                if ymin == ymax:
                    ymin -= 1.0
                    ymax += 1.0
                yrange = [ymin, ymax]
            else:
                yrange = yrange_ext

            # Plot E_k (energy)
            ax.plot(time, nltterms[:, col_ek], color=colors["Ek"], label=r"$E_k$")
            # Plot dE/dt_NL
            ax.plot(
                time, nltterms[:, col_nl], color=colors["dE_NL"], label=r"$dE/dt_{NL}$"
            )
            # Plot dE/dt_lin
            ax.plot(
                time,
                nltterms[:, col_lin],
                color=colors["dE_lin"],
                label=r"$dE/dt_{lin}$",
            )

            ax.set_xlabel("Time")
            ax.set_ylabel("Energy / Energy rate")
            ax.set_title(ptitle)
            ax.set_xlim(xrange)
            ax.set_ylim(yrange)
            ax.legend(loc="upper right")
            ax.axhline(0, color="black", linewidth=0.5)

        fig.tight_layout()

        # Data output
        header = ["time"]
        for f in range(nlt_loop_max + 1):
            header.extend([f"E_k_mode{f}", f"dE_NL_mode{f}", f"dE_lin_mode{f}"])

        # Build output array
        1 + 3 * (nlt_loop_max + 1)
        max_col = min(nltterms.shape[1], 3 * (nlt_loop_max + 1))
        out_data = np.column_stack([time, nltterms[:, :max_col]])

        write_dat(
            state,
            self.name,
            out_data,
            header=header[: out_data.shape[1]],
            comment_lines=[
                "NLT terms from nlt_info.dat: E_k, dE/dt_NL, dE/dt_lin for each mode"
            ],
        )

        save_all_figures(state, fig, self.name)
