"""NLT time trace diagnostic plugin.

Transpiled from IDL prog/nlt_timetrace.pro (~219 lines).

Plots time traces of nonlinear transfer quantities, with options to sum or slice over
kx' and ky' directions.
"""

from __future__ import annotations

import numpy as np
from hygene.gene_reader.output.device import save_all_figures, write_dat
from hygene.gene_reader.plugins.base import (
    DiagInfo,
    DiagnosticPlugin,
    DiagType,
    ExternalVar,
)


class NltTimetracePlugin(DiagnosticPlugin):
    """NLT time trace diagnostic.

    Plots time traces of the nonlinear energy transfer rate
    and related quantities, with flexible kx'/ky' aggregation.
    Options: sum over kx'/ky' or slice at specific index.
    """

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.NLT,
            title="NLT time trace",
            help_text="Nonlinear transfer time traces with kx'/ky' selection",
            ext_vars=[
                ExternalVar(
                    "kx_data",
                    "1000: sum over kx'. Otherwise: slice at kx' index. Default: sum",
                    "1000",
                ),
                ExternalVar(
                    "ky_data",
                    "1000: sum over ky'. Otherwise: slice at ky' index. Default: sum",
                    "1000",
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

        if par.lx == 0:
            raise ValueError("lx cannot be 0")

        # Build kx' and ky' index arrays
        nkx0 = par.nkx0
        nky0 = par.nky0

        xind = (np.arange(nkx0) - nkx0 + nkx0 // 2 + 1) * (2.0 * np.pi / series.lx)
        yind = (np.arange(2 * nky0 - 1) - nky0 + 1) * (2.0 * np.pi / series.ly)

        self.internal_vars.update(
            {
                "kx_data": kx_data,
                "ky_data": ky_data,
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

        i["xind"]
        i["yind"]
        kx_data = i["kx_data"]
        ky_data = i["ky_data"]

        time_arr = np.array(i["time_list"])
        data_all = np.array(i["data_list"])  # (n_steps, nkx0, 2*nky0-1, num_nlt_out)

        num_nlt_out = par.num_nlt_pod_modes + 1 if par.nlp_gdt else par.num_nlt_modes
        kxmin = 2.0 * np.pi / par.lx

        out_suffix = "_POD" if par.nlp_gdt else ""

        # Process kx sums/slices to get data_kx: (n_steps, nkx0, num_nlt_out)
        if ky_data == 1000:
            # Sum over ky'
            data_kx = np.sum(data_all, axis=2)  # (n_steps, nkx0, num_nlt_out)
        else:
            # Slice at ky' index
            ky_index = ky_data + (2 * par.nky0 - 1) // 2
            ky_index = max(0, min(ky_index, 2 * par.nky0 - 2))
            data_kx = data_all[:, :, ky_index, :]  # (n_steps, nkx0, num_nlt_out)

        # Process to get time trace: (n_steps, num_nlt_out)
        if kx_data == 1000:
            # Sum over kx'
            time_trace = np.sum(data_kx, axis=1)  # (n_steps, num_nlt_out)
        else:
            # Slice at kx' index
            kx_index = kx_data + par.nkx0 // 2 - 1
            kx_index = max(0, min(kx_index, par.nkx0 - 1))
            time_trace = data_kx[:, kx_index, :]  # (n_steps, num_nlt_out)

        # Build variable labels
        en_var_string = []
        comments = []

        kxind0 = np.zeros(num_nlt_out)
        kxstring = []

        for var in range(num_nlt_out):
            if par.nlp_gdt:
                kxind0[var] = kxmin * par.nlp_kxind
                if par.nlp_kxind > par.nx0 // 2:
                    kxind0[var] = -(par.nx0 - par.nlp_kxind) * kxmin
                kxs = f"{kxind0[var]:5.2f}"
                mode_num = str(var + 1) if var < num_nlt_out - 1 else "res."

                base_str = (
                    f"$T_{{NL}}$(k_x={kxs},k_y={par.nlp_kyind * par.kymin:5.2f})"
                    f"(POD n={mode_num})"
                )
                base_comment = (
                    f"T_NL(k_x={kxs},k_y={par.nlp_kyind * par.kymin:5.2f})"
                    f"(POD n={mode_num})"
                )
            else:
                kx_nlt_ind = par.kx_nlt_ind[var] if par.kx_nlt_ind is not None else 0
                ky_nlt_ind = par.ky_nlt_ind[var] if par.ky_nlt_ind is not None else 0
                kxind0[var] = kxmin * kx_nlt_ind
                if kx_nlt_ind > par.nx0 // 2:
                    kxind0[var] = -(par.nx0 - kx_nlt_ind) * kxmin
                kxs = f"{kxind0[var]:5.2f}"

                base_str = f"$T_{{NL}}$(k_x={kxs},k_y={ky_nlt_ind * par.kymin:5.2f})"
                base_comment = f"T_NL(k_x={kxs},k_y={ky_nlt_ind * par.kymin:5.2f})"

            kxstring.append(kxs)

            # Add kx'/ky' aggregation info to labels
            if kx_data == 1000:
                if ky_data == 1000:
                    en_var_string.append(f"<{base_str}>$_{{kx',ky'}}$")
                    comments.append(f"<{base_comment}>_kx',ky'")
                else:
                    en_var_string.append(
                        f"<{base_str}>$_{{kx'}}$[k'_y={par.kymin * ky_data:5.2f}]"
                    )
                    comments.append(
                        f"<{base_comment}>_kx'[k'_y={par.kymin * ky_data:5.2f}]"
                    )
            else:
                if ky_data == 1000:
                    en_var_string.append(
                        f"<{base_str}>$_{{ky'}}$[k'_x={kxmin * kx_data:5.2f}]"
                    )
                    comments.append(
                        f"<{base_comment}>_ky'[k'_x={kxmin * kx_data:5.2f}]"
                    )
                else:
                    en_var_string.append(
                        f"{base_str}"
                        f"[k'_x={kxmin * kx_data:5.2f},k'_y={par.kymin * ky_data:5.2f}]"
                    )
                    comments.append(
                        f"{base_comment}"
                        f"[k'_x={kxmin * kx_data:5.2f},k'_y={par.kymin * ky_data:5.2f}]"
                    )

        # Create output plots
        fig, axes = plt.subplots(
            num_nlt_out,
            1,
            figsize=(10, 4 * num_nlt_out),
            squeeze=False,
        )

        colors = list(
            np.asarray(_cast(ListedColormap, matplotlib.colormaps["tab10"]).colors)
        )

        for var in range(num_nlt_out):
            ax = axes[var, 0]

            y_data = time_trace[:, var]
            yrange = [np.min(y_data), np.max(y_data)]
            if yrange[0] == yrange[1]:
                yrange[0] -= 1.0
                yrange[1] += 1.0

            ax.plot(time_arr, y_data, color=colors[0])
            ax.set_xlabel("Time")
            ax.set_ylabel("NLT")
            ax.set_title(en_var_string[var])
            ax.set_ylim(yrange)
            ax.axhline(0, color="black", linewidth=0.5)

        fig.tight_layout()
        # Data output
        for var in range(num_nlt_out):
            write_dat(
                state,
                self.name,
                np.column_stack([time_arr, time_trace[:, var]]),
                header=["time", f"NLT_mode{var}"],
                comment_lines=[comments[var]],
                append=(var > 0),
                suffix=out_suffix,
            )

        save_all_figures(state, fig, self.name)
