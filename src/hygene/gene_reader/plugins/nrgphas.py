"""NRG phase space diagnostic plugin.

Transpiled from IDL prog/nrgphas.pro (~100 lines).

Plots phase-space portraits of selected nrg quantities: variable value
vs its time derivative, colour-coded by time progression.  Optionally
overlays a 2-D histogram contour of the phase-space density.
"""

from __future__ import annotations

import numpy as np
from hygene.gene_reader.lib.nrg_lib import get_nrg_string
from hygene.gene_reader.lib.tools import get_var_string
from hygene.gene_reader.output.device import save_all_figures, write_dat
from hygene.gene_reader.plugins.base import (
    DiagInfo,
    DiagnosticPlugin,
    DiagType,
    ExternalVar,
)


class NrgPhasPlugin(DiagnosticPlugin):
    """Phase-space portrait of nrg quantities.

    For each selected nrg variable, plots (data, d(data)/dt) coloured by time, and the
    corresponding time trace.  Optionally adds a 2-D histogram contour of the density in
    phase space.
    """

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.NRG,
            title="nrg phase space",
            help_text="nrg phase space",
            ext_vars=[
                ExternalVar(
                    "vars",
                    "nrg vars; default: [1,6]",
                    "0",
                ),
                ExternalVar(
                    "cont",
                    "add a contour plot",
                    "1",
                ),
            ],
        )

    def init(self) -> None:
        pass

    def loop(self) -> None:
        pass

    def output(self) -> None:
        import matplotlib.pyplot as plt
        from matplotlib.colors import Normalize

        state = self.state
        par = state.par
        ev = self.ext_vars

        # Parse external variables
        vars_raw = ev.get("vars", 0)
        if isinstance(vars_raw, (list, np.ndarray)):
            vars_ = [int(v) for v in vars_raw]
        elif isinstance(vars_raw, str) and "," in str(vars_raw):
            vars_ = [int(v.strip()) for v in str(vars_raw).split(",") if v.strip()]
        elif isinstance(vars_raw, (int, float)) and int(vars_raw) == 0:
            vars_ = [1, 6]
        else:
            vars_ = [int(vars_raw)]

        cont = bool(int(ev.get("cont", 1)))

        nrg = state.nrg
        if nrg is None:
            print("nrgphas: no nrg data found")
            return

        nrg_time = nrg["time"]
        nrg_data = nrg["data"]
        len(nrg_time)

        # Time window
        t_mask = (nrg_time >= state.start_t) & (nrg_time <= state.end_t)
        if np.sum(t_mask) < 2:
            print("nrgphas error: insufficiently large time window")
            return

        time_sel = nrg_time[t_mask]

        nrgcols = par.nrgcols
        n_spec = par.n_spec if par.n_spec > 0 else nrg_data.shape[1] // nrgcols
        spec_select = state.spec_select or list(range(n_spec))

        # Colour map setup: 50 colours representing time progression

        for isp, sp in enumerate(spec_select):
            n_vars = len(vars_)
            n_rows = 2 + (1 if cont else 0)

            fig, axes = plt.subplots(
                n_rows,
                n_vars,
                figsize=(6 * n_vars, 4 * n_rows),
                squeeze=False,
            )

            for vind, var in enumerate(vars_):
                col_idx = sp * nrgcols + var
                if col_idx >= nrg_data.shape[1]:
                    print(
                        f"nrgphas: variable index {var} out of range for species {sp}"
                    )
                    continue

                data_nrg = nrg_data[t_mask, col_idx]
                deriv_nrg = np.gradient(data_nrg, time_sel)

                var_label = get_nrg_string(state, var, fancy=True)
                var_plain = get_nrg_string(state, var)

                row = 0

                # --- Optional contour plot of phase-space density ---
                if cont:
                    ax_cont = axes[row, vind]
                    row += 1

                    # Reduce data if too many steps
                    n_steps = len(time_sel)
                    max_steps = 10000
                    if n_steps > max_steps:
                        idx_interp = np.linspace(0, n_steps - 1, max_steps).astype(int)
                        data_cont = data_nrg[idx_interp]
                        deriv_cont = np.gradient(
                            data_cont,
                            np.interp(idx_interp, np.arange(n_steps), time_sel),
                        )
                    else:
                        data_cont = data_nrg
                        deriv_cont = deriv_nrg

                    grid_res = 200
                    data_min, data_max = np.min(data_cont), np.max(data_cont)
                    deriv_min, deriv_max = np.min(deriv_cont), np.max(deriv_cont)

                    if (
                        abs(data_max - data_min) < 1e-8
                        or abs(deriv_max - deriv_min) < 1e-8
                    ):
                        print("nrgphas error: constant data or derivative")
                        ax_cont.text(
                            0.5,
                            0.5,
                            "constant data",
                            ha="center",
                            va="center",
                            transform=ax_cont.transAxes,
                        )
                    else:
                        xy_grid = np.zeros((grid_res, grid_res), dtype=int)
                        xi = np.clip(
                            (
                                (data_cont - data_min)
                                / (data_max - data_min)
                                * (grid_res - 1)
                            ).astype(int),
                            0,
                            grid_res - 1,
                        )
                        yi = np.clip(
                            (
                                (deriv_cont - deriv_min)
                                / (deriv_max - deriv_min)
                                * (grid_res - 1)
                            ).astype(int),
                            0,
                            grid_res - 1,
                        )
                        for x, y in zip(xi, yi):
                            xy_grid[y, x] += 1

                        x_edges = np.linspace(data_min, data_max, grid_res)
                        y_edges = np.linspace(deriv_min, deriv_max, grid_res)
                        ax_cont.contourf(
                            x_edges,
                            y_edges,
                            xy_grid,
                            levels=20,
                            cmap="RdYlBu_r",
                        )
                        ax_cont.set_xlabel(var_label)
                        ax_cont.set_ylabel(f"d({var_label})/dt")
                        ax_cont.set_title("Phase-space density")

                # --- Phase-space scatter plot ---
                ax_phase = axes[row, vind]
                row += 1

                # Assign colours by time
                norm = Normalize(vmin=time_sel[0], vmax=time_sel[-1])
                ax_phase.scatter(
                    data_nrg,
                    deriv_nrg,
                    c=time_sel,
                    cmap="plasma",
                    norm=norm,
                    s=1,
                    alpha=0.7,
                    rasterized=True,
                )
                ax_phase.set_xlabel(var_label)
                ax_phase.set_ylabel(f"d({var_label})/dt")
                ax_phase.set_title("Phase-space portrait")
                cbar = fig.colorbar(
                    plt.cm.ScalarMappable(norm=norm, cmap="plasma"),
                    ax=ax_phase,
                    pad=0.02,
                )
                cbar.set_label("time")

                # --- Time trace ---
                ax_time = axes[row, vind]
                ax_time.scatter(
                    time_sel,
                    data_nrg,
                    c=time_sel,
                    cmap="plasma",
                    norm=norm,
                    s=1,
                    alpha=0.7,
                    rasterized=True,
                )
                time_label = get_var_string(state, 0, time=True, fancy=True)
                ax_time.set_xlabel(time_label)
                ax_time.set_ylabel(var_label)
                ax_time.set_title("Time trace")

                # Write data
                dat = np.column_stack([data_nrg, deriv_nrg])
                write_dat(
                    state,
                    self.name,
                    dat,
                    species=[sp],
                    header=[var_plain, f"d{var_plain}/dt"],
                    suffix=f"_{var_plain}",
                )

            sp_name = state.species[sp].name if sp < len(state.species) else f"sp{sp}"
            fig.suptitle(f"NRG phase space — {sp_name}", fontsize=12)
            fig.tight_layout()
            save_all_figures(state, fig, self.name, species=[sp])
