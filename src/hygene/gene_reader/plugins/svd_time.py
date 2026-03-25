"""SVD time traces diagnostic plugin.

Transpiled from IDL prog/svd_time.pro.

Plots time traces of SVD (singular value decomposition) mode
amplitudes and phases from extended simulation data.

Note: This plugin reads accumulated field data and performs SVD
to track mode evolution over time. The extended_loop framework
calls loop() once and the plugin handles its own analysis.
"""

from __future__ import annotations

import numpy as np
from hygene.gene_reader.lib.tools import get_var_string
from hygene.gene_reader.output.device import save_all_figures, write_dat
from hygene.gene_reader.plugins.base import (
    DiagInfo,
    DiagnosticPlugin,
    DiagType,
    ExternalVar,
)


class SvdTimePlugin(DiagnosticPlugin):
    """SVD time traces diagnostic.

    Plots the time evolution of SVD mode amplitudes extracted from the extended
    simulation data. Shows how the dominant spatial modes grow, saturate, or decay over
    time.

    Uses accumulated field data from previous diagnostics or reads field time series
    directly.
    """

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.EXTENDED,
            title="SVD time traces",
            help_text="SVD mode amplitude time traces",
            ext_vars=[
                ExternalVar(
                    "mnums",
                    "number of SVD modes to plot",
                    "5",
                ),
                ExternalVar(
                    "field",
                    "field index for SVD analysis (0=phi)",
                    "0",
                ),
            ],
        )

    def init(self) -> None:
        par = self.state.par

        mnums = int(self.ext_vars.get("mnums", 5))
        field = int(self.ext_vars.get("field", 0))

        if field >= par.n_fields:
            field = 0
        if mnums < 1:
            mnums = 5

        self.internal_vars.update(
            {
                "mnums": mnums,
                "field": field,
                "time_series": None,
                "mode_amplitudes": None,
                "svd_computed": False,
            }
        )

    def loop(self) -> None:
        """Analyze accumulated field data.

        This is called once by extended_loop. The plugin uses any time-series data that
        has been accumulated.
        """
        state = self.state
        i = self.internal_vars

        mnums = i["mnums"]
        i["field"]

        # Check for accumulated field data from a mom diagnostic
        # This would be stored in state by a timetrace or similar plugin
        field_time_data = getattr(state, "field_time_data", None)

        if field_time_data is None:
            # Try to use nrg data as a proxy for mode amplitudes
            nrg = getattr(state, "nrg", None)
            nrg_time = getattr(state, "nrg_time", None)

            if nrg is not None and nrg_time is not None:
                # nrg contains energy data which can proxy for mode amplitudes
                # Shape: (n_steps, n_cols)
                print(f"{self.name}: using nrg data for SVD time analysis")

                len(nrg_time)
                n_cols = nrg.shape[1] if nrg.ndim > 1 else 1

                # Perform SVD on the nrg data
                if n_cols > 1:
                    try:
                        U, s, Vh = np.linalg.svd(nrg, full_matrices=False)
                        n_keep = min(mnums, len(s))

                        # Mode amplitudes over time are the columns of U scaled by s
                        mode_amps = U[:, :n_keep] * s[:n_keep]

                        i["time_series"] = nrg_time.copy()
                        i["mode_amplitudes"] = mode_amps
                        i["singular_values"] = s[:n_keep]
                        i["svd_computed"] = True

                    except np.linalg.LinAlgError as e:
                        print(f"{self.name}: SVD failed: {e}")
                else:
                    # Single column - just track amplitude
                    i["time_series"] = nrg_time.copy()
                    i["mode_amplitudes"] = nrg.reshape(-1, 1)
                    i["singular_values"] = np.array([1.0])
                    i["svd_computed"] = True

                return

            print(f"{self.name}: no time-series data available")
            print(f"{self.name}: run an nrg diagnostic first to populate data")
            return

        # Use accumulated field time data if available
        time_arr, data_arr = field_time_data
        if data_arr.ndim < 2:
            print(f"{self.name}: insufficient data dimensions")
            return

        # Perform SVD on the time-stacked data
        try:
            U, s, Vh = np.linalg.svd(data_arr, full_matrices=False)
            n_keep = min(mnums, len(s))

            # Project data onto SVD modes to get time traces
            mode_amps = data_arr @ Vh[:n_keep, :].T

            i["time_series"] = time_arr.copy()
            i["mode_amplitudes"] = mode_amps
            i["singular_values"] = s[:n_keep]
            i["svd_computed"] = True

        except np.linalg.LinAlgError as e:
            print(f"{self.name}: SVD failed: {e}")

    def output(self) -> None:
        from typing import cast as _cast

        import matplotlib
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap

        state = self.state
        i = self.internal_vars

        if not i["svd_computed"]:
            print(f"{self.name}: no SVD time data computed")
            return

        i["mnums"]
        field = i["field"]
        time_arr = i["time_series"]
        mode_amps = i["mode_amplitudes"]
        s = i["singular_values"]

        n_modes = mode_amps.shape[1]
        time_label = get_var_string(state, 0, time=True, fancy=True)

        fig, axes = plt.subplots(2, 1, figsize=(12, 8))

        # Plot 1: Mode amplitudes vs time
        ax = axes[0]
        colors = list(
            np.asarray(_cast(ListedColormap, matplotlib.colormaps["tab10"]).colors)
        )
        for m in range(n_modes):
            ax.plot(
                time_arr,
                np.abs(mode_amps[:, m]),
                color=colors[m % len(colors)],
                label=f"Mode {m + 1}",
            )
        ax.set_xlabel(time_label)
        ax.set_ylabel("Mode amplitude")
        ax.set_title("SVD Mode Amplitudes")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)

        # Plot 2: Mode amplitudes on log scale
        ax = axes[1]
        for m in range(n_modes):
            amp = np.abs(mode_amps[:, m])
            amp[amp <= 0] = np.nan  # Avoid log of zero
            ax.semilogy(
                time_arr,
                amp,
                color=colors[m % len(colors)],
                label=f"Mode {m + 1}",
            )
        ax.set_xlabel(time_label)
        ax.set_ylabel("Mode amplitude (log)")
        ax.set_title("SVD Mode Amplitudes (log scale)")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)

        fig.suptitle(f"SVD Time Traces (field {field})", fontsize=12)
        fig.tight_layout()

        # Data output
        header = ["time"] + [f"mode{m + 1}" for m in range(n_modes)]
        write_dat(
            state,
            self.name,
            np.column_stack([time_arr, np.abs(mode_amps)]),
            header=header,
            comment_lines=[
                f"SVD mode amplitudes for field {field}",
                f"Singular values: {s}",
            ],
        )

        save_all_figures(state, fig, self.name)
