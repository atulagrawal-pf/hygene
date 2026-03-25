"""Nrg time step diagnostic plugin.

Transpiled from IDL prog/nrgtstep.pro (~100 lines).

Displays the (possibly adapted) simulation time step as obtained from the nrg file,
together with dt_max from the parameters file. Optionally overlays an nrg variable time
trace.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from hygene.gene_reader.core.state import DiagState
from hygene.gene_reader.lib.nrg_lib import get_nrg_string, time_renorm
from hygene.gene_reader.lib.tools import get_var_string, rm0es
from hygene.gene_reader.plugins.base import (
    DiagInfo,
    DiagnosticPlugin,
    DiagType,
    ExternalVar,
)


class NrgTstepPlugin(DiagnosticPlugin):
    """Time step adaptation diagnostic.

    Computes the actual simulation time step from consecutive nrg output times and plots
    it vs time. Optionally shows dt_max and an nrg variable time trace for comparison.
    """

    def __init__(self, state: DiagState) -> None:
        super().__init__(state)

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.NRG,
            title="time step",
            help_text=(
                "Displays the (possibly adapted) time step as obtained "
                "from the nrg file together with the dt_max taken "
                "from the parameters file"
            ),
            ext_vars=[
                ExternalVar(
                    "var",
                    "var",
                    "0",
                ),
                ExternalVar(
                    "dt_max",
                    "dt_max",
                    "1",
                ),
                ExternalVar(
                    "log",
                    "log",
                    "1",
                ),
            ],
        )

    def init(self) -> None:
        """Parse external variables.

        Transpiled from IDL nrgtstep_init.
        """
        ev = self.ext_vars
        var = _parse_int(ev.get("var", -1))
        show_dt_max = bool(_parse_int(ev.get("dt_max", 1)))
        log_plot = bool(_parse_int(ev.get("log", 1)))

        self.internal_vars["var"] = var
        self.internal_vars["show_dt_max"] = show_dt_max
        self.internal_vars["log"] = log_plot

    def loop(self) -> None:
        """Empty loop -- nrg data is read all at once."""
        pass

    def output(self) -> None:
        """Plot time step adaptation and optional nrg variable.

        Transpiled from IDL nrgtstep_output.
        """
        import matplotlib.pyplot as plt
        from hygene.gene_reader.output.device import save_all_figures, write_dat

        state = self.state
        par = state.par
        i = self.internal_vars
        nrg = state.nrg

        if nrg is None:
            print(f"{self.name}: no nrg data found")
            return

        nrg_time = nrg["time"]
        nrg_data = nrg["data"]

        # Time window selection
        if state.start_t > 0 or state.end_t > 0:
            mask = (nrg_time >= state.start_t) & (nrg_time <= state.end_t)
            t_idx = np.where(mask)[0]
        else:
            t_idx = np.arange(len(nrg_time))

        if len(t_idx) < 2:
            print(f"{self.name}: insufficiently large time window")
            return

        time_sel = nrg_time[t_idx]
        n_steps = len(time_sel)

        # Compute dt array: actual simulation time step
        # dt_nrg = time difference between consecutive nrg outputs
        # dt_sim = dt_nrg / istep_nrg (nrg output interval in sim steps)
        istep_nrg = 1
        if par.istep_nrg is not None and len(par.istep_nrg) > 0:
            istep_nrg = abs(int(par.istep_nrg[0]))
            if istep_nrg == 0:
                istep_nrg = 1

        dt_arr = np.zeros(n_steps)
        dt_arr[:-1] = (time_sel[1:] - time_sel[:-1]) / istep_nrg
        dt_arr[-1] = dt_arr[-2] if n_steps > 1 else 0.0

        # dt_max from parameters (already time-renormalized via nrg reading)
        t_renorm = time_renorm(state)
        dt_max = par.dt_max * t_renorm

        var = i["var"]
        show_dt_max = i["show_dt_max"]
        log_plot = i["log"]

        time_label = get_var_string(state, 0, time=True, fancy=True)
        time_ounit = get_var_string(state, -1, time=True, ounit=True)

        nrgcols = par.nrgcols
        n_spec = par.n_spec if par.n_spec > 0 else 1

        # Determine how many species panels to show
        if var != -1:
            spec_list = state.spec_select if state.spec_select else list(range(n_spec))
        else:
            spec_list = [None]  # single panel, no species

        for sp in spec_list:
            if var != -1 and sp is not None:
                # Two subplots: dt and nrg variable
                fig, (ax1, ax2) = plt.subplots(
                    2,
                    1,
                    figsize=(8, 8),
                    sharex=True,
                )
            else:
                fig, ax1 = plt.subplots(1, 1, figsize=(8, 4))
                ax2 = None

            # --- Time step plot ---
            ax1.plot(time_sel, dt_arr, color="C0", label="dt")
            if show_dt_max and dt_max > 0:
                ax1.axhline(
                    dt_max,
                    color="C1",
                    linestyle="--",
                    label=f"dt_max = {rm0es(dt_max)}",
                )

            if log_plot and np.all(dt_arr[dt_arr > 0]):
                ax1.set_yscale("log")

            y_lo = float(np.min(dt_arr[dt_arr > 0])) if np.any(dt_arr > 0) else 0.0
            y_hi = (
                max(float(np.max(dt_arr)), float(dt_max))
                if show_dt_max
                else float(np.max(dt_arr))
            )
            if not log_plot:
                y_lo = 0.0
            if y_hi > y_lo:
                ax1.set_ylim(y_lo * 0.9, y_hi * 1.1)

            ax1.set_xlabel(time_label)
            ax1.set_ylabel(f"$\\Delta t$ [{time_ounit}]")
            ax1.set_title("nrg time step adaptation")
            ax1.legend(fontsize="small")

            # --- Optional nrg variable time trace ---
            if var != -1 and sp is not None and ax2 is not None:
                col_idx = sp * nrgcols + var
                if col_idx < nrg_data.shape[1]:
                    var_data = nrg_data[t_idx, col_idx]
                    var_label = get_nrg_string(state, var, fancy=True)

                    ax2.plot(time_sel, var_data, color="C0")
                    if log_plot:
                        ax2.set_yscale("log")
                    ax2.set_xlabel(time_label)
                    ax2.set_ylabel(var_label)
                    ax2.set_title("nrg time trace")

            fig.tight_layout()

            species_arg = [sp] if sp is not None else None

            # Write .dat file
            if var != -1 and sp is not None:
                col_idx = sp * nrgcols + var
                if col_idx < nrg_data.shape[1]:
                    var_data = nrg_data[t_idx, col_idx]
                    dat = np.column_stack([time_sel, var_data])
                    write_dat(
                        state,
                        self.name,
                        dat,
                        species=[sp],
                        header=["t", "dt"],
                        comment_lines=[f"dt_max = {rm0es(dt_max)}"],
                    )
            else:
                dat = np.column_stack([time_sel, dt_arr])
                write_dat(
                    state,
                    self.name,
                    dat,
                    header=["t", "dt"],
                    comment_lines=[f"dt_max = {rm0es(dt_max)}"],
                )

            save_all_figures(state, fig, self.name, species=species_arg)


def _parse_int(val: Any) -> int:
    try:
        return int(float(val))
    except (ValueError, TypeError):
        return 0
