"""NLT contour diagnostic plugin.

Transpiled from IDL prog/nltcont.pro (~425 lines).

Produces contour plots of nonlinear transfer quantities in wavenumber space (kx', ky').
"""

from __future__ import annotations

from typing import Any

import numpy as np
from hygene.gene_reader.lib.tools import rm0es
from hygene.gene_reader.output.device import save_all_figures, write_dat
from hygene.gene_reader.plugins.base import (
    DiagInfo,
    DiagnosticPlugin,
    DiagType,
    ExternalVar,
)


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


class NltcontPlugin(DiagnosticPlugin):
    """NLT contour diagnostic.

    Produces 2D contour plots of nonlinear energy transfer in the (kx', ky') wavenumber
    plane, showing the spatial structure of the nonlinear cascade.
    """

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.NLT,
            title="NLT contour",
            help_text="Nonlinear transfer contour plots in (kx', ky') space",
            ext_vars=[
                ExternalVar(
                    "kx_range",
                    "Plot range in kx, e.g., [-0.5,0.5]. Default: full range",
                    "",
                ),
                ExternalVar(
                    "ky_range",
                    "Plot range in ky, e.g., [-1.5,1.5]. Default: full range",
                    "",
                ),
                ExternalVar(
                    "tout",
                    "Output time-resolved contours (0/1). Default: 0",
                    "0",
                ),
            ],
        )

    def init(self) -> None:
        par = self.state.par
        series = self.state.series

        e = self.ext_vars

        kx_range = _parse_float_list(e.get("kx_range", ""), [999.0, 999.0])
        ky_range = _parse_float_list(e.get("ky_range", ""), [999.0, 999.0])
        tout_raw = e.get("tout", "0")
        tout = int(tout_raw) if tout_raw not in (None, "") else 0

        if len(kx_range) < 2:
            kx_range = [999.0, 999.0]
        if len(ky_range) < 2:
            ky_range = [999.0, 999.0]

        if par.lx == 0:
            raise ValueError("lx cannot be 0")

        # Build kx' and ky' index arrays
        nkx0 = par.nkx0
        nky0 = par.nky0

        xind = (np.arange(nkx0) - nkx0 + nkx0 // 2 + 1) * (2.0 * np.pi / series.lx)
        yind = (np.arange(2 * nky0 - 1) - nky0 + 1) * (2.0 * np.pi / series.ly)

        self.internal_vars.update(
            {
                "kx_range": kx_range,
                "ky_range": ky_range,
                "tout": tout,
                "xind": xind,
                "yind": yind,
                "time_list": [],
                "data_list": [],
            }
        )

    def loop(self) -> None:
        par = self.state.par
        nlt2d = self.state.nlt2d
        nlt_time = self.state.nlt_time

        if nlt2d is None:
            return

        i = self.internal_vars
        num_nlt_out = par.num_nlt_pod_modes + 1 if par.nlp_gdt else par.num_nlt_modes

        i["time_list"].append(nlt_time)
        i["data_list"].append(nlt2d[:, :, :num_nlt_out].copy())

    def output(self) -> None:
        import matplotlib.pyplot as plt

        state = self.state
        par = state.par
        i = self.internal_vars

        n_steps = len(i["time_list"])
        if n_steps < 1:
            print(f"{self.name}: no data collected")
            return

        xind = i["xind"]
        yind = i["yind"]
        kx_range = i["kx_range"]
        ky_range = i["ky_range"]
        tout = i["tout"]

        # Determine plot ranges
        if kx_range[0] == 999.0:
            xrange = [np.min(xind), np.max(xind)]
        else:
            xrange = kx_range

        if ky_range[0] == 999.0:
            yrange = [np.min(yind), np.max(yind)]
        else:
            yrange = ky_range

        num_nlt_out = par.num_nlt_pod_modes + 1 if par.nlp_gdt else par.num_nlt_modes
        kxmin = 2.0 * np.pi / par.lx

        # Build variable labels
        en_var_string = []
        kxstring = []
        kxind0 = np.zeros(num_nlt_out)

        for var in range(num_nlt_out):
            if par.nlp_gdt:
                kxind0[var] = kxmin * par.nlp_kxind
                if par.nlp_kxind > par.nx0 // 2:
                    kxind0[var] = -(par.nx0 - par.nlp_kxind) * kxmin
                kxs = f"{kxind0[var]:5.2f}"
                mode_num = str(var + 1) if var < num_nlt_out - 1 else "res."
                en_var_string.append(
                    f"$T_{{NL}}$(kx={kxs},"
                    f"ky={par.nlp_kyind * par.kymin:5.2f})(POD n={mode_num})"
                )
            else:
                kx_nlt_ind = par.kx_nlt_ind[var] if par.kx_nlt_ind is not None else 0
                ky_nlt_ind = par.ky_nlt_ind[var] if par.ky_nlt_ind is not None else 0
                kxind0[var] = kxmin * kx_nlt_ind
                if kx_nlt_ind > par.nx0 // 2:
                    kxind0[var] = -(par.nx0 - kx_nlt_ind) * kxmin
                kxs = f"{kxind0[var]:5.2f}"
                en_var_string.append(
                    f"$T_{{NL}}$(kx={kxs},ky={ky_nlt_ind * par.kymin:5.2f})"
                )
            kxstring.append(kxs)

        time_arr = np.array(i["time_list"])
        data_all = np.array(i["data_list"])  # (n_steps, nkx0, 2*nky0-1, num_nlt_out)

        # Time-averaged contour
        data_tavg = np.mean(data_all, axis=0)  # (nkx0, 2*nky0-1, num_nlt_out)

        tmin = time_arr[0]
        tmax = time_arr[-1]
        trange = f"t=[{tmin:.2f},{tmax:.2f}]"

        out_suffix = "_POD_tavg" if par.nlp_gdt else "_tavg"

        # Update labels for time-averaged version
        en_var_string_tavg = []
        for var in range(num_nlt_out):
            if par.nlp_gdt:
                mode_num = str(var + 1) if var < num_nlt_out - 1 else "res."
                en_var_string_tavg.append(
                    f"$<T_{{NL}}>_t$(kx={kxstring[var]},"
                    f"ky={par.nlp_kyind * par.kymin:5.2f})(POD n={mode_num})"
                )
            else:
                kx_nlt_ind = par.kx_nlt_ind[var] if par.kx_nlt_ind is not None else 0
                ky_nlt_ind = par.ky_nlt_ind[var] if par.ky_nlt_ind is not None else 0
                en_var_string_tavg.append(
                    f"$<T_{{NL}}>_t$(kx={kxstring[var]},"
                    f"ky={ky_nlt_ind * par.kymin:5.2f})"
                )

        all_figs = []

        # Create time-averaged contour plot
        fig, axes = plt.subplots(
            num_nlt_out,
            1,
            figsize=(10, 6 * num_nlt_out),
            squeeze=False,
        )

        for var in range(num_nlt_out):
            ax = axes[var, 0]
            plot_data = data_tavg[:, :, var]  # (nkx0, 2*nky0-1)

            # Determine colormap limits
            vmax = np.max(np.abs(plot_data))
            if vmax == 0:
                vmax = 1.0

            pcm = ax.pcolormesh(
                xind,
                yind,
                plot_data.T,
                shading="auto",
                cmap="RdBu_r",
                vmin=-vmax,
                vmax=vmax,
            )
            fig.colorbar(pcm, ax=ax, label="NLT")
            ax.set_xlabel(r"$k'_x \rho_s$")
            ax.set_ylabel(r"$k'_y \rho_s$")
            ax.set_title(en_var_string_tavg[var])
            ax.set_xlim(xrange)
            ax.set_ylim(yrange)

            # Add time range annotation
            ax.text(
                0.02,
                0.02,
                trange,
                transform=ax.transAxes,
                fontsize=9,
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
            )

            # Mark the NLT mode location
            if par.nlp_gdt:
                ax.plot(
                    kxind0[var],
                    par.nlp_kyind * par.kymin,
                    "ko",
                    markersize=6,
                )
            elif par.kx_nlt_ind is not None and par.ky_nlt_ind is not None:
                ax.plot(
                    kxind0[var],
                    par.ky_nlt_ind[var] * par.kymin,
                    "ko",
                    markersize=6,
                )

        fig.tight_layout()
        all_figs.append((fig, out_suffix))

        # Data output for time-averaged
        for var in range(num_nlt_out):
            comment = (
                f"time average, variable: {en_var_string_tavg[var]}"
                f"(kx'={xind[0]:.3f}..{xind[-1]:.3f}, "
                f"ky'={yind[0]:.3f}..{yind[-1]:.3f})"
            )
            write_dat(
                state,
                self.name,
                data_tavg[:, :, var],
                comment_lines=[comment],
                append=(var > 0),
                suffix="_tavg",
            )

        # Time-resolved output if requested
        if tout and n_steps > 1:
            for var in range(num_nlt_out):
                out_suffix_var = f"_POD{var:02d}" if par.nlp_gdt else f"_{var:02d}"

                fig, axes = plt.subplots(
                    n_steps,
                    1,
                    figsize=(10, 5 * n_steps),
                    squeeze=False,
                )

                for n in range(n_steps):
                    ax = axes[n, 0]
                    plot_data = data_all[n, :, :, var]

                    vmax = np.max(np.abs(plot_data))
                    if vmax == 0:
                        vmax = 1.0

                    pcm = ax.pcolormesh(
                        xind,
                        yind,
                        plot_data.T,
                        shading="auto",
                        cmap="RdBu_r",
                        vmin=-vmax,
                        vmax=vmax,
                    )
                    fig.colorbar(pcm, ax=ax, label="NLT")
                    ax.set_xlabel(r"$k'_x \rho_s$")
                    ax.set_ylabel(r"$k'_y \rho_s$")
                    ax.set_title(f"{en_var_string[var]}, t={time_arr[n]:.4f}")
                    ax.set_xlim(xrange)
                    ax.set_ylim(yrange)

                fig.tight_layout()
                all_figs.append((fig, out_suffix_var))

                # Data output for this variable's time series
                for n in range(n_steps):
                    comment = (
                        f"time: {rm0es(time_arr[n])}, variable: {en_var_string[var]}"
                    )
                    write_dat(
                        state,
                        self.name,
                        data_all[n, :, :, var],
                        comment_lines=[comment],
                        append=(n > 0),
                        suffix=out_suffix_var,
                    )

        save_all_figures(state, all_figs, self.name)
