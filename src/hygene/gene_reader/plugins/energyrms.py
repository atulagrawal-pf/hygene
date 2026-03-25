"""Energy RMS diagnostic plugin.

Transpiled from IDL prog/energyrms.pro.

Plots root-mean-square values of energy quantities as time traces. This is an energy-
type diagnostic that accumulates RMS values during the energy data loop and produces
time-trace plots.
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


class EnergyrmsPlugin(DiagnosticPlugin):
    """Energy RMS diagnostic.

    Computes the root-mean-square of energy balance quantities over the spatial domain
    at each time step and plots the resulting time traces.
    """

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.ENERGY,
            title="Root mean square",
            help_text="Plots rms of energy quantities",
            ext_vars=[
                ExternalVar(
                    "vars",
                    "energy quantities to analyze (0: default selection)",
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

        # Register FFT requests - need sxsy (real space) for RMS
        fft_format_en(self.state, sxsy=vars_)

        self.internal_vars.update(
            {
                "vars": vars_,
                "rms_list": [],
                "time_list": [],
            }
        )

    def loop(self) -> None:
        """Compute RMS of energy fields and accumulate.

        RMS is computed over the (x, y, z) spatial domain using the real-space (sxsy)
        representation.
        """
        state = self.state
        par = state.par
        i = self.internal_vars

        energy_fields = getattr(state, "_energy_fields", None)
        if energy_fields is None:
            return

        vars_ = i["vars"]
        n_vars = len(vars_)

        geom = state.series.geom

        # Get Jacobian for z-weighting
        if geom is not None and geom.jacobian is not None:
            jac = geom.jacobian
            if jac.ndim > 1:
                jac = jac[:, 0]
            jac_norm = jac / np.sum(jac)
        else:
            jac_norm = np.ones(par.nz0) / par.nz0

        rms_vals = np.zeros(n_vars)

        for vi, var in enumerate(vars_):
            if var >= len(energy_fields):
                continue
            md = energy_fields[var]
            if md.sxsy is None:
                continue

            # sxsy has shape (nx, ny, nz)
            sxsy_data = md.sxsy

            # RMS over x, y, and z (with Jacobian weighting for z)
            # First compute z-weighted average at each (x,y)
            sxsy_zavg = np.sum(
                sxsy_data**2 * jac_norm[np.newaxis, np.newaxis, :], axis=2
            )

            # Mean over x and y, then sqrt
            mean_sq = np.mean(sxsy_zavg)
            rms_vals[vi] = np.sqrt(mean_sq)

        i["rms_list"].append(rms_vals.copy())
        i["time_list"].append(state.energy_time)

    def output(self) -> None:
        import matplotlib.pyplot as plt

        state = self.state
        i = self.internal_vars

        n_steps = len(i["time_list"])
        if n_steps < 1:
            print(f"{self.name}: no data collected")
            return

        vars_ = i["vars"]
        n_vars = len(vars_)
        time_arr = np.array(i["time_list"])
        rms_arr = np.array(i["rms_list"])

        time_label = get_var_string(state, 0, time=True, fancy=True)

        fig, axes = plt.subplots(
            n_vars,
            1,
            figsize=(10, 3 * n_vars),
            squeeze=False,
        )

        for v_idx in range(n_vars):
            ax = axes[v_idx, 0]
            vi = vars_[v_idx]
            label = EN_VAR_LABELS[vi] if vi < len(EN_VAR_LABELS) else f"var {vi}"

            ax.plot(time_arr, rms_arr[:, v_idx], "-", color="C0")
            ax.set_xlabel(time_label)
            ax.set_ylabel(f"RMS({label})")
            ax.set_title(f"RMS of {label}")

        fig.tight_layout()
        # Data output
        dat = np.column_stack([time_arr, rms_arr])
        plain_names = [
            EN_VAR_PLAIN[vi] if vi < len(EN_VAR_PLAIN) else f"var{vi}" for vi in vars_
        ]
        write_dat(
            state,
            self.name,
            dat,
            header=["time"] + [f"RMS_{n}" for n in plain_names],
        )

        save_all_figures(state, fig, self.name)
