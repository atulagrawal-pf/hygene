"""2D derivative profiles diagnostic plugin.

Transpiled from IDL prog/derivprof2D.pro.

Displays the 0th, 1st and 2nd radial derivative of the flux surface average of a chosen
variable vs. x and t.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from hygene.gene_reader.lib.mom_lib import fft_format
from hygene.gene_reader.lib.tools import get_var_string, rm0es
from hygene.gene_reader.output.device import (
    dat_output_enabled,
    save_all_figures,
    write_dat,
)
from hygene.gene_reader.plugins.base import (
    DiagInfo,
    DiagnosticPlugin,
    DiagType,
    ExternalVar,
)


def _parse_int_list(value: Any) -> list[int]:
    """Parse an external variable value into a list of ints."""
    if isinstance(value, (list, np.ndarray)):
        return [int(v) for v in value]
    if isinstance(value, str):
        parts = value.replace("[", "").replace("]", "").split(",")
        return [int(v.strip()) for v in parts if v.strip()]
    return [int(value)]


class Derivprof2DPlugin(DiagnosticPlugin):
    """2D derivative profile diagnostic.

    Computes the flux-surface averaged ky=0 component of a selected variable, and its
    1st and 2nd radial derivatives, as functions of the radial coordinate x and time t.
    """

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.MOM_GLOBAL,
            title="Deriv. profile (2D)",
            help_text=(
                "Displays the 0th, 1st and 2nd radial derivative "
                "of the flux surface average of the chosen variable "
                "vs. x and t"
            ),
            ext_vars=[
                ExternalVar(
                    "var",
                    "index of the variable; default: 0",
                    "0",
                ),
                ExternalVar(
                    "xind",
                    "indices of x grid points to be plotted; default: 0:nx0-1",
                    "0",
                ),
            ],
        )

    def init(self) -> None:
        par = self.state.par
        series = self.state.series
        geom = series.geom

        # Parse external variables
        var_raw = self.ext_vars.get("var", 0)
        var = int(var_raw) if not isinstance(var_raw, int) else var_raw

        xind_raw = self.ext_vars.get("xind", 0)
        if isinstance(xind_raw, int) and xind_raw == 0:
            xind = np.arange(par.nx0)
        else:
            xind = np.array(_parse_int_list(xind_raw))

        # Radial grids
        derivxgrid = -series.lx / 2.0 + xind * series.dx
        xgrid = derivxgrid.copy()
        if not par.x_local:
            xgrid = xgrid * par.rhostar + par.x0

        # Jacobian factor for flux-surface averaging
        if geom is not None and geom.jacobian is not None:
            jac = geom.jacobian.copy().astype(float)
            if par.x_local:
                # Local: 1D jacobian broadcast to (nx0, nz0), normalize globally
                jac_2d = np.broadcast_to(
                    jac.reshape(1, par.nz0), (par.nx0, par.nz0)
                ).copy()
                jac_fac = jac_2d / np.sum(jac)
            else:
                # Global: 2D jacobian (nx0, nz0), normalize per x-point
                jac_total = np.sum(jac, axis=1, keepdims=True)
                jac_total = np.where(jac_total == 0, 1.0, jac_total)
                jac_fac = jac / jac_total
        else:
            nz = par.nz0 if par.nz0 > 0 else 1
            jac_fac = np.ones((par.nx0, nz)) / nz

        self.internal_vars.update(
            {
                "var": var,
                "xind": xind,
                "derivxgrid": derivxgrid,
                "xgrid": xgrid,
                "jac_fac": jac_fac,
                "time_list": [],
                "profx_list": [],
            }
        )

        fft_format(self.state, sxky=[var])

    def loop(self) -> None:
        state = self.state
        par = state.par
        mom = state.mom_struct
        if mom is None:
            return

        i = self.internal_vars
        var = i["var"]
        xind = i["xind"]
        jac_fac = i["jac_fac"]
        nxind = len(xind)

        spec_select = state.spec_select or list(range(par.n_spec))
        n_spec = state.n_spec_sel

        profx = np.zeros((nxind, n_spec, 3))

        for isp in range(n_spec):
            sp = spec_select[isp] if isp < len(spec_select) else isp

            key = (sp, var)
            arr = mom.sxky.get(key)
            if arr is None:
                continue

            # Flux surface average: sum over z of ky=0 component weighted by jacobian
            fluxsrfavg = np.sum(
                np.real(arr[xind, 0, :]) * jac_fac[xind, :],
                axis=1,
            )

            # 0th derivative
            profx[:, isp, 0] = fluxsrfavg
            # 1st derivative (negative sign matches IDL convention)
            profx[:, isp, 1] = -np.gradient(fluxsrfavg, i["derivxgrid"])
            # 2nd derivative
            profx[:, isp, 2] = np.gradient(profx[:, isp, 1], i["derivxgrid"])

        i["time_list"].append(state.mom_time)
        i["profx_list"].append(profx)

    def output(self) -> None:
        import matplotlib.pyplot as plt

        state = self.state
        par = state.par
        i = self.internal_vars

        n_steps = len(i["time_list"])
        if n_steps < 1:
            print(f"{self.name}: no data collected")
            return

        time = np.array(i["time_list"])
        # profx_list: list of (nxind, n_spec, 3) arrays
        profx = np.array(i["profx_list"])  # (n_steps, nxind, n_spec, 3)

        xgrid = i["xgrid"]
        var = i["var"]

        rho_str = get_var_string(state, 0, rhostr=True)
        if par.x_local:
            xtitle = f"x / {rho_str}"
        else:
            xtitle = "x / a"

        var_label = get_var_string(state, var, fancy=True)
        deriv_labels = [
            rf"$\langle${var_label}$\rangle_{{FS}}$",
            rf"$-\partial_x \langle${var_label}$\rangle_{{FS}}$",
            rf"$-\partial_x^2 \langle${var_label}$\rangle_{{FS}}$",
        ]
        ytitle = get_var_string(state, 1, time=True, ounit=True)

        spec_select = state.spec_select or list(range(par.n_spec))

        for isp in range(state.n_spec_sel):
            sp = spec_select[isp] if isp < len(spec_select) else isp
            sp_name = state.species[sp].name if sp < len(state.species) else f"sp{sp}"

            timeline = (
                f"t={rm0es(state.start_t)}-{rm0es(state.end_t)} "
                + get_var_string(state, 1, time=True, ounit=True)
                + f", {state.series.step_count} steps, {sp_name}"
            )

            species_figs = []

            if state.res_steps:
                # 1D line plots per timestep: overlay 0th, 1st, 2nd derivatives
                fig, ax = plt.subplots(1, 1, figsize=(8, 5))
                colors = ["C0", "C1", "C2"]
                for t_idx in range(n_steps):
                    alpha = 0.3 + 0.7 * (t_idx / max(n_steps - 1, 1))
                    for d in range(3):
                        label = deriv_labels[d] if t_idx == 0 else None
                        ax.plot(
                            xgrid,
                            profx[t_idx, :, isp, d],
                            color=colors[d],
                            alpha=alpha,
                            label=label,
                        )
                ax.axhline(0, color="black", linewidth=0.5)
                ax.set_xlabel(xtitle)
                ax.legend(fontsize="small")
                fig.text(0.15, 0.02, timeline, fontsize=8)
                fig.tight_layout(rect=(0, 0.04, 1, 1))

                species_figs.append((fig, ""))
            else:
                # 2D contour plots: x vs t for each derivative order
                for d in range(3):
                    data_2d = profx[:, :, isp, d].T  # (nxind, n_steps)

                    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
                    if data_2d.size > 0 and n_steps > 1:
                        vmin = np.min(data_2d)
                        vmax = np.max(data_2d)
                        if vmin == vmax:
                            vmax = vmin + 1.0
                        im = ax.pcolormesh(
                            xgrid,
                            time,
                            data_2d.T,
                            shading="auto",
                            cmap="RdBu_r",
                            vmin=vmin,
                            vmax=vmax,
                        )
                        fig.colorbar(im, ax=ax)
                    ax.set_xlabel(xtitle)
                    ax.set_ylabel(f"t / [{ytitle}]")
                    ax.set_title(deriv_labels[d])
                    fig.text(0.15, 0.02, timeline, fontsize=8)
                    fig.tight_layout(rect=(0, 0.04, 1, 1))

                    species_figs.append((fig, f"_d{d}"))

            save_all_figures(state, species_figs, self.name, species=[sp])

            # Data output
            if dat_output_enabled(state):
                for d in range(3):
                    dat = np.column_stack(
                        [
                            xgrid,
                            np.mean(profx[:, :, isp, d], axis=0),
                        ]
                    )
                    write_dat(
                        state,
                        self.name,
                        dat,
                        species=[sp],
                        header=["x", deriv_labels[d]],
                        suffix=f"_d{d}",
                        append=False,
                    )
