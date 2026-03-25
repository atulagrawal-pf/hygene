"""Velocity space 1D diagnostic plugin.

Transpiled from IDL prog/vsp1.pro (~238 lines).

Produces 2D velocity space contour plots of transport flux quantities or distribution
function magnitude at selected z-slices. Shows the trapped/passing boundary overlay.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from hygene.gene_reader.lib.tools import rm0es
from hygene.gene_reader.lib.vsp_lib import get_mu_weights_and_knots, get_vsp_string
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
        return [int(v.strip()) for v in parts if v.strip()]
    return [int(value)]


class Vsp1Plugin(DiagnosticPlugin):
    """Velocity space 2D contour diagnostic.

    Plots 2D contour maps of the distribution function or transport fluxes in (vpar, mu)
    velocity space at selected z-slices. Overlays the trapped/passing particle boundary.
    """

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.VSP,
            title="Velocity space",
            help_text=(
                "2D velocity space contour plots. "
                "var: 0=G_es, 1=G_em, 2=Q_es, 3=Q_em, 4=sqrt(|f|^2)"
            ),
            ext_vars=[
                ExternalVar(
                    "var",
                    "variable index (0-4); default: 4",
                    "4",
                ),
                ExternalVar(
                    "zind",
                    "z-slice indices; default: [0,nz0/2,nz0-1]",
                    "",
                ),
                ExternalVar(
                    "log",
                    "logarithmic color scale (0/1)",
                    "0",
                ),
            ],
        )

    def init(self) -> None:
        par = self.state.par

        var_raw = self.ext_vars.get("var", 4)
        var = int(var_raw) if var_raw not in (None, "") else 4

        zind_raw = self.ext_vars.get("zind", "")
        if zind_raw in (None, "", "0"):
            # Default: first, middle, last z
            zind = [0, par.nz0 // 2, par.nz0 - 1]
        else:
            zind = _parse_int_list(zind_raw)

        log_raw = self.ext_vars.get("log", 0)
        use_log = int(log_raw) if log_raw not in (None, "") else 0

        self.internal_vars.update(
            {
                "var": var,
                "zind": zind,
                "log": use_log,
                "data_list": [],
                "time_list": [],
            }
        )

    def loop(self) -> None:
        vsp = self.state.vsp
        if vsp is None:
            return

        i = self.internal_vars
        var = i["var"]
        zind = i["zind"]

        # vsp shape: (nz0, nv0, nw0, n_spec, 5)
        # Extract selected z slices and variable
        # Result shape: (nzind, nv0, nw0, n_spec)
        data_slice = vsp[zind, :, :, :, var]

        i["data_list"].append(data_slice.copy())
        i["time_list"].append(self.state.vsp_time)

    def output(self) -> None:
        import matplotlib.pyplot as plt
        from matplotlib.colors import LogNorm

        state = self.state
        par = state.par
        i = self.internal_vars

        n_steps = len(i["time_list"])
        if n_steps < 1:
            print(f"{self.name}: no data collected")
            return

        var = i["var"]
        zind = i["zind"]
        use_log = i["log"]
        nzind = len(zind)

        # Time-average the data
        data_all = np.array(i["data_list"])  # (n_steps, nzind, nv0, nw0, n_spec)
        data = np.mean(data_all, axis=0)  # (nzind, nv0, nw0, n_spec)

        # Build velocity grids
        vpar = -par.lv + np.arange(par.nv0) * 2.0 * par.lv / (par.nv0 - 1.0)
        _, mu = get_mu_weights_and_knots(state)

        # Get z coordinate array
        z_arr = (
            par.z
            if par.z is not None
            else np.linspace(-np.pi * par.n_pol, np.pi * par.n_pol, par.nz0)
        )

        var_label = get_vsp_string(state, var, fancy=True)

        spec_select = state.spec_select or list(range(par.n_spec))

        for isp in range(state.n_spec_sel):
            sp = spec_select[isp] if isp < len(spec_select) else isp

            fig, axes = plt.subplots(
                nzind,
                1,
                figsize=(8, 4 * nzind),
                squeeze=False,
            )

            for iz, z_idx in enumerate(zind):
                ax = axes[iz, 0]
                plot_data = data[iz, :, :, isp]  # (nv0, nw0)

                # Skip empty plots
                if np.all(plot_data == 0):
                    ax.text(
                        0.5,
                        0.5,
                        "No data",
                        ha="center",
                        va="center",
                        transform=ax.transAxes,
                    )
                    ax.set_xlabel(r"$v_\parallel$")
                    ax.set_ylabel(r"$\mu$")
                    ax.set_title(f"z/qR = {rm0es(z_arr[z_idx], prec=3)}")
                    continue

                # Plot contour
                if use_log and np.min(plot_data) > 0:
                    norm = LogNorm(
                        vmin=max(np.min(plot_data[plot_data > 0]), 1e-10),
                        vmax=np.max(plot_data),
                    )
                    pcm = ax.pcolormesh(
                        vpar,
                        mu,
                        plot_data.T,
                        shading="auto",
                        cmap="hot",
                        norm=norm,
                    )
                else:
                    pcm = ax.pcolormesh(
                        vpar,
                        mu,
                        plot_data.T,
                        shading="auto",
                        cmap="hot",
                    )

                fig.colorbar(pcm, ax=ax, label=var_label)
                ax.set_xlabel(r"$v_\parallel$")
                ax.set_ylabel(r"$\mu$")
                ax.set_title(f"{var_label} @ z/qR = {rm0es(z_arr[z_idx], prec=3)}")

                # Plot trapped/passing boundary
                self._plot_trapped_passing_boundary(ax, z_idx, vpar, mu)

            fig.tight_layout()
            # Data output
            write_dat(
                state,
                self.name,
                np.column_stack([vpar]),
                species=[sp],
                header=["vpar"],
                comment_lines=["vpar grid"],
            )
            write_dat(
                state,
                self.name,
                np.column_stack([mu]),
                species=[sp],
                header=["mu"],
                comment_lines=["mu grid"],
                append=True,
            )

            for iz, z_idx in enumerate(zind):
                write_dat(
                    state,
                    self.name,
                    data[iz, :, :, isp],
                    species=[sp],
                    comment_lines=[
                        f"var = {get_vsp_string(state, var)}, z = {rm0es(z_arr[z_idx])}"
                    ],
                    append=True,
                )

            save_all_figures(state, fig, self.name, species=[sp])

    def _plot_trapped_passing_boundary(
        self,
        ax,
        zind: int,
        vpar: np.ndarray,
        mu: np.ndarray,
    ) -> None:
        """Plot the trapped/passing particle boundary.

        The boundary is where E = mu * B_max, i.e., particles with v_par^2 + mu*B(z) =
        mu*B_max are at the separatrix.
        """
        par = self.state.par
        geom = self.state.series.geom

        if geom is None or geom.Bfield is None:
            return

        # Get local and maximum B field
        bfield = geom.Bfield
        if bfield.ndim > 1:
            bfield = bfield[:, 0]  # Local code: first index

        if par.x_local and par.y_local:
            b_local = bfield[zind]
            b_max = np.max(bfield)
        else:
            # Global: use first radial point
            b_local = bfield[zind]
            b_max = np.max(bfield)

        # Find trapped/passing boundary points
        # E = v_par^2 + mu*B_local = mu*B_max for trapped particles
        # At boundary: v_par^2 = mu*(B_max - B_local)
        vpar_fine = np.linspace(vpar[0], vpar[-1], 512)

        boundary_vpar = []
        boundary_mu = []

        for mu_val in mu:
            for vp in vpar_fine:
                # Check if this point is at the boundary
                energy = vp**2 + mu_val * b_local
                e_trap = mu_val * b_max

                # Find where energy crosses e_trap
                if abs(energy - e_trap) < 0.05 * max(energy, e_trap, 1e-10):
                    boundary_vpar.append(vp)
                    boundary_mu.append(mu_val)
                    break

        # Also check negative vpar
        for mu_val in mu:
            for vp in vpar_fine[::-1]:
                energy = vp**2 + mu_val * b_local
                e_trap = mu_val * b_max

                if abs(energy - e_trap) < 0.05 * max(energy, e_trap, 1e-10):
                    boundary_vpar.append(vp)
                    boundary_mu.append(mu_val)
                    break

        if boundary_vpar:
            ax.scatter(
                boundary_vpar,
                boundary_mu,
                c="cyan",
                s=10,
                marker="d",
                alpha=0.7,
                label="Trapped/passing",
            )
