"""Non-Maxwellian velocity space diagnostic plugin.

Transpiled from IDL prog/vspnonmaxw.pro (~154 lines).

Plots contours of the non-Maxwellian part of the distribution function
(f - f_Maxwellian) in (v_parallel, v_perp) coordinates. Useful for
identifying anisotropies, beams, and other deviations from thermal equilibrium.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from hygene.gene_reader.lib.tools import rm0es
from hygene.gene_reader.lib.vsp_lib import get_mu_weights_and_knots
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
        result = []
        for v in parts:
            v = v.strip()
            if v:
                result.append(int(v))
        return result if result else (default if default is not None else [])
    return [int(value)]


class VspnonmaxwPlugin(DiagnosticPlugin):
    """Non-Maxwellian velocity space diagnostic.

    Plots the deviation of the distribution function from a Maxwellian
    in 2D velocity space (v_parallel, v_perp). The Maxwellian is
    computed as f_M = pi^{-3/2} * exp(-v_par^2 - mu*B).
    """

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.VSP,
            title="Non-Maxwellian v-space",
            help_text=(
                "Contours of f - f_Maxwellian in (v_par, v_perp). "
                "Shows anisotropies and non-thermal features."
            ),
            ext_vars=[
                ExternalVar(
                    "zind",
                    "z-slice indices; default: nz0/2",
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

        zind_raw = self.ext_vars.get("zind", "")
        if zind_raw in (None, "", "0"):
            zind = [par.nz0 // 2]
        else:
            zind = _parse_int_list(zind_raw)

        log_raw = self.ext_vars.get("log", 0)
        use_log = int(log_raw) if log_raw not in (None, "") else 0

        self.internal_vars.update(
            {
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
        zind = i["zind"]

        # vsp shape: (nz0, nv0, nw0, n_spec, 5)
        # Variable 4 is sqrt(<|f|^2>)
        data_slice = vsp[zind, :, :, :, 4]

        i["data_list"].append(data_slice.copy())
        i["time_list"].append(self.state.vsp_time)

    def output(self) -> None:
        import matplotlib.pyplot as plt
        from matplotlib.colors import LogNorm

        state = self.state
        par = state.par
        geom = state.series.geom
        i = self.internal_vars

        n_steps = len(i["time_list"])
        if n_steps < 1:
            print(f"{self.name}: no data collected")
            return

        zind = i["zind"]
        use_log = i["log"]
        nzind = len(zind)

        # Time-average data
        data_all = np.array(i["data_list"])  # (n_steps, nzind, nv0, nw0, n_spec)
        data = np.mean(data_all, axis=0)

        # Build grids
        vpar = -par.lv + np.arange(par.nv0) * 2.0 * par.lv / (par.nv0 - 1.0)
        vpar_hires = np.linspace(-par.lv, par.lv, 500)
        mu_weights, mu = get_mu_weights_and_knots(state)

        # Get z coordinate and B field
        z_arr = (
            par.z
            if par.z is not None
            else np.linspace(-np.pi * par.n_pol, np.pi * par.n_pol, par.nz0)
        )

        if geom is None or geom.Bfield is None:
            print(f"Skipping {self.name}: geometry data not available")
            return

        bfield = geom.Bfield
        if bfield.ndim > 1:
            bfield = bfield[:, 0]

        # Compute Maxwellian: f_M = pi^(-3/2) * exp(-vpar^2 - mu*B)
        maxwellian = np.zeros((par.nz0, par.nv0, par.nw0))
        for iz in range(par.nz0):
            for iv in range(par.nv0):
                for iw in range(par.nw0):
                    maxwellian[iz, iv, iw] = np.pi ** (-1.5) * np.exp(
                        -(vpar[iv] ** 2) - mu[iw] * bfield[iz]
                    )

        spec_select = state.spec_select or list(range(par.n_spec))

        for isp in range(state.n_spec_sel):
            sp = spec_select[isp] if isp < len(spec_select) else isp

            fig, axes = plt.subplots(
                nzind,
                1,
                figsize=(8, 5 * nzind),
                squeeze=False,
            )

            for iz_plot, z_idx in enumerate(zind):
                ax = axes[iz_plot, 0]

                zdata = data[iz_plot, :, :, isp]  # (nv0, nw0)

                # Normalize both distributions to [-1, 1]
                zd_max = np.max(zdata)
                zd_min = np.min(zdata)
                if zd_max != zd_min:
                    zdata_norm = 2 * (zdata - zd_min) / (zd_max - zd_min) - 1
                else:
                    print(
                        f"{self.name}: zdata contains uniform values at z_idx={z_idx}"
                    )
                    zdata_norm = np.zeros_like(zdata)

                zmw = maxwellian[z_idx, :, :]
                zmw_max = np.max(zmw)
                zmw_min = np.min(zmw)
                if zmw_max != zmw_min:
                    zmaxwell_norm = 2 * (zmw - zmw_min) / (zmw_max - zmw_min) - 1
                else:
                    zmaxwell_norm = np.zeros_like(zmw)

                # Compute difference
                diff = zdata_norm - zmaxwell_norm
                if use_log:
                    diff = np.abs(diff)

                # Convert mu to v_perp = sqrt(mu * B)
                vperp = np.sqrt(mu * bfield[z_idx])

                # Plot
                if np.any(diff != 0):
                    if use_log:
                        vmin = (
                            max(np.min(diff[diff > 0]), 1e-10)
                            if np.any(diff > 0)
                            else 1e-10
                        )
                        norm = LogNorm(vmin=vmin, vmax=np.max(diff))
                        pcm = ax.pcolormesh(
                            vpar,
                            vperp,
                            diff.T,
                            shading="auto",
                            cmap="hot",
                            norm=norm,
                        )
                        title_prefix = r"|f[-1,1] - f$_M$[-1,1]|"
                    else:
                        vmax = max(abs(np.min(diff)), abs(np.max(diff)))
                        pcm = ax.pcolormesh(
                            vpar,
                            vperp,
                            diff.T,
                            shading="auto",
                            cmap="RdBu_r",
                            vmin=-vmax,
                            vmax=vmax,
                        )
                        title_prefix = r"f[-1,1] - f$_M$[-1,1]"

                    fig.colorbar(pcm, ax=ax)
                    ax.set_xlabel(r"$v_\parallel$")
                    ax.set_ylabel(r"$v_\perp$")
                    ax.set_title(
                        f"{title_prefix} @ z/qR = {rm0es(z_arr[z_idx], prec=3)}"
                    )

                    # Plot trapped/passing boundary for s-alpha geometry
                    if hasattr(par, "trpeps") and par.trpeps > 0:
                        z_coord = (
                            z_arr[z_idx]
                            if z_arr is not None
                            else (-np.pi + z_idx * par.dz if hasattr(par, "dz") else 0)
                        )
                        # v_perp^2 = B * (1 - eps) * v_par^2 / (eps * (1 + cos(z)))
                        denom = par.trpeps * (1.0 + np.cos(z_coord))
                        if denom > 0:
                            vperp_bnd = np.sqrt(
                                bfield[z_idx]
                                * (1.0 - par.trpeps)
                                * vpar_hires**2
                                / denom
                            )
                            valid = vperp_bnd <= np.max(vperp)
                            if np.any(valid):
                                ax.plot(
                                    vpar_hires[valid],
                                    vperp_bnd[valid],
                                    "g-",
                                    linewidth=1.5,
                                    alpha=0.7,
                                    label="Trapped/passing",
                                )

                else:
                    ax.text(
                        0.5,
                        0.5,
                        "No data",
                        ha="center",
                        va="center",
                        transform=ax.transAxes,
                    )
                    ax.set_xlabel(r"$v_\parallel$")
                    ax.set_ylabel(r"$v_\perp$")
                    ax.set_title(f"z/qR = {rm0es(z_arr[z_idx], prec=3)}")

            fig.tight_layout()
            # Data output
            for iz_plot, z_idx in enumerate(zind):
                zdata = data[iz_plot, :, :, isp]
                zd_max = np.max(zdata)
                zd_min = np.min(zdata)
                if zd_max != zd_min:
                    zdata_norm = 2 * (zdata - zd_min) / (zd_max - zd_min) - 1
                else:
                    zdata_norm = np.zeros_like(zdata)

                zmw = maxwellian[z_idx, :, :]
                zmw_max = np.max(zmw)
                zmw_min = np.min(zmw)
                if zmw_max != zmw_min:
                    zmaxwell_norm = 2 * (zmw - zmw_min) / (zmw_max - zmw_min) - 1
                else:
                    zmaxwell_norm = np.zeros_like(zmw)

                diff = zdata_norm - zmaxwell_norm
                if use_log:
                    diff = np.abs(diff)

                write_dat(
                    state,
                    self.name,
                    diff,
                    species=[sp],
                    comment_lines=[
                        f"f - f_Maxwellian at z = {rm0es(z_arr[z_idx])}",
                        "Shape: (nv0, nw0)",
                    ],
                    append=(iz_plot > 0),
                )

            save_all_figures(state, fig, self.name, species=[sp])
