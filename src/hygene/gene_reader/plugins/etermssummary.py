"""Energy terms summary diagnostic plugin.

Transpiled from IDL prog/etermssummary.pro.

Plots fields from the ASCII energy file as time traces with time-averaged values
indicated. This diagnostic reads the complete energy data in the output stage rather
than accumulating per-step.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from hygene.gene_reader.lib.energy_lib import fft_format_en
from hygene.gene_reader.lib.tools import get_var_string
from hygene.gene_reader.output.device import save_all_figures, write_dat
from hygene.gene_reader.plugins.base import (
    DiagInfo,
    DiagnosticPlugin,
    DiagType,
    ExternalVar,
)


def _parse_int_list(value: Any) -> list[int]:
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

EN_VAR_PLAIN = [
    "E_tot",
    "dEdt_NC",
    "Q_drive",
    "C_coll",
    "D_hyp",
    "dEdt_NL",
    "1_E_dEdt_NL",
]


class EtermssummaryPlugin(DiagnosticPlugin):
    """Energy terms summary diagnostic.

    Reads energy balance data and produces time-trace plots for selected energy
    quantities. Each trace is annotated with its time-averaged value over the selected
    time window.
    """

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.ENERGY,
            title="Energy terms summary",
            help_text="Plots fields from the energy file",
            ext_vars=[
                ExternalVar(
                    "vars",
                    "energy quantities to plot (0: default selection)",
                    "0",
                ),
            ],
        )

    def init(self) -> None:
        vars_raw = self.ext_vars.get("vars", 0)
        if isinstance(vars_raw, int) and vars_raw == 0:
            vars_ = list(range(6))
        else:
            vars_ = _parse_int_list(vars_raw)

        # Request ASCII energy terms to be read
        fft_format_en(self.state, terms=True)

        self.internal_vars.update(
            {
                "vars": vars_,
            }
        )

    def loop(self) -> None:
        """No per-step processing; data is read in output.

        The energy terms summary reads the complete energy data in the output stage
        rather than accumulating per-step.
        """
        pass

    def output(self) -> None:
        import matplotlib.pyplot as plt

        state = self.state
        i = self.internal_vars
        vars_ = i["vars"]
        n_vars = len(vars_)

        # Get energy terms data from state (populated by energy_loop)
        eterms = state.eterms
        eterms_time = state.eterms_time

        if eterms is None or eterms_time is None:
            print(f"{self.name}: no energy terms data available")
            return

        if len(eterms_time) < 1:
            print(f"{self.name}: no energy time steps")
            return

        time_label = get_var_string(state, 0, time=True, fancy=True)

        fig, axes = plt.subplots(
            n_vars,
            1,
            figsize=(10, 3 * max(n_vars, 1)),
            squeeze=False,
        )

        for v_idx in range(n_vars):
            ax = axes[v_idx, 0]
            vi = vars_[v_idx]
            label = EN_VAR_LABELS[vi] if vi < len(EN_VAR_LABELS) else f"var {vi}"
            EN_VAR_PLAIN[vi] if vi < len(EN_VAR_PLAIN) else f"var{vi}"

            if vi >= eterms.shape[1]:
                ax.text(
                    0.5,
                    0.5,
                    f"{label}: data not available",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                )
                continue

            data = eterms[:, vi]
            mean_val = np.mean(data)

            ax.plot(eterms_time, data, "-", color="C0", label=label)
            ax.axhline(
                mean_val,
                color="C1",
                linestyle="--",
                linewidth=1.5,
                label=f"mean = {mean_val:.4g}",
            )
            ax.set_xlabel(time_label)
            ax.set_ylabel(label)
            ax.set_title(f"{label} time trace")
            ax.legend(loc="upper right")

        fig.suptitle("Energy terms summary", fontsize=12)
        fig.tight_layout()

        # Data output
        header = ["time"] + [
            EN_VAR_PLAIN[vi] if vi < len(EN_VAR_PLAIN) else f"var{vi}" for vi in vars_
        ]
        dat_cols = [eterms_time]
        for vi in vars_:
            if vi < eterms.shape[1]:
                dat_cols.append(eterms[:, vi])
            else:
                dat_cols.append(np.zeros_like(eterms_time))

        write_dat(
            state,
            self.name,
            np.column_stack(dat_cols),
            header=header,
            comment_lines=["Energy terms time traces"],
        )

        save_all_figures(state, fig, self.name)
