"""NLT spectra diagnostic plugin.

Transpiled from IDL prog/nltspect.pro (~382 lines).

Plots spectra of nonlinear transfer quantities as a function of wavenumber (kx' and ky'
spectra).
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


class NltspectPlugin(DiagnosticPlugin):
    """NLT spectra diagnostic.

    Plots kx and ky spectra of the nonlinear energy transfer rate, showing the
    distribution of nonlinear coupling across scales.
    """

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.NLT,
            title="NLT spectra",
            help_text="Nonlinear transfer spectra (kx' and ky' sums/slices)",
            ext_vars=[
                ExternalVar(
                    "kx_data",
                    "1000: sum over kx. Otherwise: slice at kx index "
                    "(neg allowed). Default: sum",
                    "1000",
                ),
                ExternalVar(
                    "ky_data",
                    "1000: sum over ky. Otherwise: slice at ky index "
                    "(neg allowed). Default: sum",
                    "1000",
                ),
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
            ],
        )

    def init(self) -> None:
        par = self.state.par
        series = self.state.series

        e = self.ext_vars

        kx_data_raw = e.get("kx_data", "1000")
        ky_data_raw = e.get("ky_data", "1000")
        kx_data = int(kx_data_raw) if kx_data_raw not in (None, "") else 1000
        ky_data = int(ky_data_raw) if ky_data_raw not in (None, "") else 1000

        kx_range = _parse_float_list(e.get("kx_range", ""), [999.0, 999.0])
        ky_range = _parse_float_list(e.get("ky_range", ""), [999.0, 999.0])

        if len(kx_range) < 2:
            kx_range = [999.0, 999.0]
        if len(ky_range) < 2:
            ky_range = [999.0, 999.0]

        if par.lx == 0:
            raise ValueError("lx cannot be 0")

        # Build kx' and ky' index arrays (shifted coordinates)
        # IDL: xind = (FINDGEN(nkx0) - nkx0 + nkx0/2 + 1) * (2*PI/lx)
        nkx0 = par.nkx0
        nky0 = par.nky0

        xind = (np.arange(nkx0) - nkx0 + nkx0 // 2 + 1) * (2.0 * np.pi / series.lx)
        yind = (np.arange(2 * nky0 - 1) - nky0 + 1) * (2.0 * np.pi / series.ly)

        self.internal_vars.update(
            {
                "kx_data": kx_data,
                "ky_data": ky_data,
                "kx_range": kx_range,
                "ky_range": ky_range,
                "xind": xind,
                "yind": yind,
                "time_list": [],
                "data_kx_list": [],
                "data_ky_list": [],
                "data_full_list": [],
            }
        )

    def loop(self) -> None:
        par = self.state.par
        nlt2d = self.state.nlt2d
        nlt_time = self.state.nlt_time

        if nlt2d is None:
            return

        i = self.internal_vars

        # nlt2d shape: (nkx0, 2*nky0-1, num_nlt_modes)
        num_nlt_out = par.num_nlt_pod_modes + 1 if par.nlp_gdt else par.num_nlt_modes

        # Sum over ky to get kx spectrum: data_kx[kx, mode]
        data_kx = np.sum(nlt2d[:, :, :num_nlt_out], axis=1)  # (nkx0, num_nlt_out)

        # Sum over kx to get ky spectrum: data_ky[ky, mode]
        data_ky = np.sum(nlt2d[:, :, :num_nlt_out], axis=0)  # (2*nky0-1, num_nlt_out)

        i["time_list"].append(nlt_time)
        i["data_kx_list"].append(data_kx.copy())
        i["data_ky_list"].append(data_ky.copy())
        i["data_full_list"].append(nlt2d[:, :, :num_nlt_out].copy())

    def output(self) -> None:
        from typing import cast as _cast

        import matplotlib
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap

        state = self.state
        par = state.par
        i = self.internal_vars

        n_steps = len(i["time_list"])
        if n_steps < 1:
            print(f"{self.name}: no data collected")
            return

        xind = i["xind"]
        yind = i["yind"]
        kx_data = i["kx_data"]
        ky_data = i["ky_data"]
        kx_range = i["kx_range"]
        ky_range = i["ky_range"]

        # Time-average the data
        data_kx_all = np.array(i["data_kx_list"])  # (n_steps, nkx0, num_nlt_out)
        data_ky_all = np.array(i["data_ky_list"])  # (n_steps, 2*nky0-1, num_nlt_out)
        data_full_all = np.array(i["data_full_list"])

        data_kx = np.mean(data_kx_all, axis=0)
        data_ky = np.mean(data_ky_all, axis=0)
        data_full = np.mean(data_full_all, axis=0)

        num_nlt_out = par.num_nlt_pod_modes + 1 if par.nlp_gdt else par.num_nlt_modes
        kxmin = 2.0 * np.pi / par.lx

        # Determine output suffix
        out_suffix = "_POD" if par.nlp_gdt else ""

        # Build variable strings for labeling
        en_var_string_kx = []
        en_var_string_ky = []
        comments_kx = []
        comments_ky = []

        kxind0 = np.zeros(num_nlt_out)
        kxstring = []

        for var in range(num_nlt_out):
            if par.nlp_gdt:
                kxind0[var] = kxmin * par.nlp_kxind
                if par.nlp_kxind > par.nx0 // 2:
                    kxind0[var] = -(par.nx0 - par.nlp_kxind) * kxmin
                kxs = f"{kxind0[var]:5.2f}"
                mode_num = str(var + 1) if var < num_nlt_out - 1 else "res."

                en_var_string_ky.append(
                    f"<NLT>$_{{kx'}}$(kx={kxs},"
                    f"ky={par.nlp_kyind * par.kymin:5.2f})(POD n={mode_num})"
                )
                en_var_string_kx.append(
                    f"<NLT>$_{{ky'}}$(kx={kxs},"
                    f"ky={par.nlp_kyind * par.kymin:5.2f})(POD n={mode_num})"
                )
                comments_ky.append(
                    f"ky spectrum: <NLT>_kx'(k_x={kxs},"
                    f"k_y={par.nlp_kyind * par.kymin:5.2f})(POD n={mode_num})"
                )
                comments_kx.append(
                    f"kx spectrum: <NLT>_ky'(k_x={kxs},"
                    f"k_y={par.nlp_kyind * par.kymin:5.2f})(POD n={mode_num})"
                )
            else:
                kx_nlt_ind = par.kx_nlt_ind[var] if par.kx_nlt_ind is not None else 0
                ky_nlt_ind = par.ky_nlt_ind[var] if par.ky_nlt_ind is not None else 0
                kxind0[var] = kxmin * kx_nlt_ind
                if kx_nlt_ind > par.nx0 // 2:
                    kxind0[var] = -(par.nx0 - kx_nlt_ind) * kxmin
                kxs = f"{kxind0[var]:5.2f}"

                en_var_string_ky.append(
                    f"<NLT>$_{{kx'}}$(kx={kxs},ky={ky_nlt_ind * par.kymin:5.2f})"
                )
                en_var_string_kx.append(
                    f"<NLT>$_{{ky'}}$(kx={kxs},ky={ky_nlt_ind * par.kymin:5.2f})"
                )
                comments_ky.append(
                    f"<NLT>_kx'(k_x={kxs},k_y={ky_nlt_ind * par.kymin:5.2f})"
                )
                comments_kx.append(
                    f"<NLT>_ky'(k_x={kxs},k_y={ky_nlt_ind * par.kymin:5.2f})"
                )
            kxstring.append(kxs)

        # Handle slicing if kx_data != 1000 or ky_data != 1000
        if kx_data != 1000:
            kx_index = kx_data + par.nkx0 // 2 - 1
            if kx_index < 0:
                kx_index = 0
            if kx_index >= par.nkx0:
                kx_index = par.nkx0 - 1
            data_ky = data_full[kx_index, :, :]

        if ky_data != 1000:
            ky_index = ky_data + (2 * par.nky0 - 1) // 2
            if ky_index < 0:
                ky_index = 0
            if ky_index >= 2 * par.nky0 - 1:
                ky_index = 2 * par.nky0 - 2
            data_kx = data_full[:, ky_index, :]

        # Time range info
        time_arr = np.array(i["time_list"])
        tmin = time_arr[0]
        tmax = time_arr[-1]
        trange = f"t=[{tmin:.2f},{tmax:.2f}]"

        # Determine plot ranges
        if kx_range[0] == 999.0:
            kx_plot_range = [np.min(xind), np.max(xind)]
        else:
            kx_plot_range = kx_range

        if ky_range[0] == 999.0:
            ky_plot_range = [np.min(yind), np.max(yind)]
        else:
            ky_plot_range = ky_range

        # Create output plots: one page for ky spectra, one for kx spectra
        fig, axes = plt.subplots(num_nlt_out, 2, figsize=(14, 5 * num_nlt_out))
        if num_nlt_out == 1:
            axes = axes[np.newaxis, :]

        colors = list(
            np.asarray(_cast(ListedColormap, matplotlib.colormaps["tab10"]).colors)
        )

        for var in range(num_nlt_out):
            # ky spectrum (left column)
            ax = axes[var, 0]
            ax.plot(yind, data_ky[:, var], color=colors[0])
            ax.set_xlabel(r"$k'_y \rho_s$")
            ax.set_ylabel("NLT")
            ax.set_title(en_var_string_ky[var])
            ax.set_xlim(ky_plot_range)
            ax.text(0.05, 0.05, trange, transform=ax.transAxes, fontsize=9)

            # kx spectrum (right column)
            ax = axes[var, 1]
            ax.plot(xind, data_kx[:, var], color=colors[0])
            ax.set_xlabel(r"$k'_x \rho_s$")
            ax.set_ylabel("NLT")
            ax.set_title(en_var_string_kx[var])
            ax.set_xlim(kx_plot_range)
            ax.text(0.05, 0.05, trange, transform=ax.transAxes, fontsize=9)

        fig.tight_layout()
        # Data output: kx spectra
        for var in range(num_nlt_out):
            write_dat(
                state,
                self.name,
                np.column_stack([xind, data_kx[:, var]]),
                header=["kx'", f"NLT_mode{var}"],
                comment_lines=[comments_kx[var]],
                append=(var > 0),
                suffix=out_suffix,
            )

        # Data output: ky spectra
        for var in range(num_nlt_out):
            write_dat(
                state,
                self.name,
                np.column_stack([yind, data_ky[:, var]]),
                header=["ky'", f"NLT_mode{var}"],
                comment_lines=[comments_ky[var]],
                append=True,
                suffix=out_suffix,
            )

        save_all_figures(state, fig, self.name)
