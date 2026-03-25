"""Energy spectra diagnostic plugin.

Transpiled from IDL prog/energyspect.pro (~309 lines).

Plots kx and ky spectra for the free energy, energy drive, dissipation, collisions, and
nonlinear transfer.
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
    r"$dE/dt|_\mathrm{noncons}$",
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


class EnergyspectPlugin(DiagnosticPlugin):
    """Energy spectra diagnostic.

    Produces kx and ky spectra for energy balance quantities. Supports optional
    nonlinear transfer rate computation.
    """

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.ENERGY,
            title="Energy spectra",
            help_text=(
                "Plots kx and ky spectra for the free energy, "
                "energy drive, dissipation, etc."
            ),
            ext_vars=[
                ExternalVar("vars", "energy quantities to analyze; default: all", "0"),
                ExternalVar(
                    "kx_range",
                    "plot range [min,max] of kx indices; default: all",
                    "0",
                ),
                ExternalVar(
                    "ky_range",
                    "plot range [min,max] of ky indices; default: all",
                    "0",
                ),
                ExternalVar(
                    "kperp_range",
                    "[kperp_min,kperp_max]; prints relative contribution",
                    "0",
                ),
                ExternalVar(
                    "add_transf",
                    "add spectra of nonlinear transfer rate",
                    "1",
                ),
            ],
        )

    def init(self) -> None:
        par = self.state.par

        vars_raw = self.ext_vars.get("vars", 0)
        if isinstance(vars_raw, int) and vars_raw == 0:
            vars_ = list(range(6))
        else:
            vars_ = _parse_int_list(vars_raw)

        kx_range_raw = self.ext_vars.get("kx_range", 0)
        if isinstance(kx_range_raw, int) and kx_range_raw == 0:
            kx_range = [0, par.nx0 - par.nx0 // 2 - 1]
        else:
            kx_range = _parse_int_list(kx_range_raw)
            if len(kx_range) != 2:
                kx_range = [0, par.nx0 - par.nx0 // 2 - 1]

        ky_range_raw = self.ext_vars.get("ky_range", 0)
        if isinstance(ky_range_raw, int) and ky_range_raw == 0:
            ky_range = [0, par.nky0 - 1]
        else:
            ky_range = _parse_int_list(ky_range_raw)
            if len(ky_range) != 2:
                ky_range = [0, par.nky0 - 1]

        add_transf = bool(int(self.ext_vars.get("add_transf", 0)))

        if add_transf:
            if 0 not in vars_:
                vars_.append(0)
            if 5 not in vars_:
                vars_.append(5)

        # Register FFT requests - need kxky data for spectra
        fft_format_en(self.state, kxky=vars_)

        self.internal_vars.update(
            {
                "vars": vars_,
                "n_vars": len(vars_),
                "kx_range": kx_range,
                "ky_range": ky_range,
                "add_transf": add_transf,
                "data_kx_list": [],
                "data_ky_list": [],
                "time_list": [],
            }
        )

    def loop(self) -> None:
        """Process one energy time step.

        Computes kx and ky spectra from the energy fields by summing over the other
        wavenumber dimension and z.
        """
        state = self.state
        par = state.par
        i = self.internal_vars

        energy_fields = getattr(state, "_energy_fields", None)
        if energy_fields is None:
            return

        vars_ = i["vars"]
        n_vars = len(vars_)

        nkx0 = par.nkx0
        nky0 = par.nky0
        geom = state.series.geom

        # Get Jacobian for z-averaging
        if geom is not None and geom.jacobian is not None:
            jac = geom.jacobian
            if jac.ndim > 1:
                jac = jac[:, 0]
            jac_norm = jac / np.sum(jac)
        else:
            jac_norm = np.ones(par.nz0) / par.nz0

        # Compute spectra: sum over z with Jacobian weighting
        # kx spectrum: sum over ky and z
        # ky spectrum: sum over kx and z
        data_kx = np.zeros((nkx0, n_vars))
        data_ky = np.zeros((nky0, n_vars))

        for vi, var in enumerate(vars_):
            if var >= len(energy_fields):
                continue
            md = energy_fields[var]
            if md.kxky is None:
                continue

            # kxky has shape (nkx0, nky0, nz0)
            kxky_data = md.kxky

            # Sum over z with Jacobian weighting
            kxky_zavg = np.sum(kxky_data * jac_norm[np.newaxis, np.newaxis, :], axis=2)

            # kx spectrum: sum over ky
            data_kx[:, vi] = np.sum(kxky_zavg, axis=1)

            # ky spectrum: sum over kx
            data_ky[:, vi] = np.sum(kxky_zavg, axis=0)

        i["data_kx_list"].append(data_kx.copy())
        i["data_ky_list"].append(data_ky.copy())
        i["time_list"].append(state.energy_time)

    def output(self) -> None:
        import matplotlib.pyplot as plt

        state = self.state
        series = state.series
        i = self.internal_vars

        n_steps = len(i["time_list"])
        if n_steps < 1:
            print(f"{self.name}: no data collected")
            return

        vars_ = i["vars"]
        n_vars = i["n_vars"]
        kx_range = i["kx_range"]
        ky_range = i["ky_range"]
        i["add_transf"]

        data_kx_all = np.array(i["data_kx_list"])
        data_ky_all = np.array(i["data_ky_list"])
        data_kx = np.mean(data_kx_all, axis=0)
        data_ky = np.mean(data_ky_all, axis=0)

        kx_inds = list(range(kx_range[0], kx_range[1] + 1))
        ky_inds = list(range(ky_range[0], ky_range[1] + 1))

        kx_axis = (
            series.kx[kx_inds, 0]
            if series.kx is not None and series.kx.ndim > 1
            else (
                series.kx[kx_inds] if series.kx is not None else np.arange(len(kx_inds))
            )
        )
        ky_axis = (
            series.ky[ky_inds] if series.ky is not None else np.arange(len(ky_inds))
        )

        rho_str = get_var_string(state, 0, rhostr=True)

        # ky spectra
        fig_ky, axes_ky = plt.subplots(
            n_vars, 2, figsize=(12, 4 * n_vars), squeeze=False
        )
        for v in range(n_vars):
            vi = vars_[v]
            label = EN_VAR_LABELS[vi] if vi < len(EN_VAR_LABELS) else f"var {vi}"

            plot_data = data_ky[ky_inds, v]

            # Linear
            axes_ky[v, 0].plot(ky_axis, plot_data, "o-", color="C0")
            axes_ky[v, 0].set_xlabel(f"$k_y$ {rho_str}")
            axes_ky[v, 0].set_title(label)

            # Log-log
            has_0 = int(ky_inds[0] == 0)
            pos = plot_data[has_0:] > 0
            if np.any(pos):
                axes_ky[v, 1].plot(
                    ky_axis[has_0:][pos],
                    np.abs(plot_data[has_0:])[pos],
                    "o-",
                    color="C0",
                )
            neg = plot_data[has_0:] < 0
            if np.any(neg):
                axes_ky[v, 1].plot(
                    ky_axis[has_0:][neg],
                    np.abs(plot_data[has_0:])[neg],
                    "x",
                    color="C1",
                )
            axes_ky[v, 1].set_xscale("log")
            axes_ky[v, 1].set_yscale("log")
            axes_ky[v, 1].set_xlabel(f"$k_y$ {rho_str}")
            axes_ky[v, 1].set_title(f"{label} (log-log)")

        fig_ky.tight_layout()

        # kx spectra
        fig_kx, axes_kx = plt.subplots(
            n_vars, 2, figsize=(12, 4 * n_vars), squeeze=False
        )
        for v in range(n_vars):
            vi = vars_[v]
            label = EN_VAR_LABELS[vi] if vi < len(EN_VAR_LABELS) else f"var {vi}"

            plot_data = data_kx[kx_inds, v]

            axes_kx[v, 0].plot(kx_axis, plot_data, "o-", color="C0")
            axes_kx[v, 0].set_xlabel(f"$k_x$ {rho_str}")
            axes_kx[v, 0].set_title(label)

            has_0 = int(kx_inds[0] == 0)
            pos = plot_data[has_0:] > 0
            if np.any(pos):
                axes_kx[v, 1].plot(
                    kx_axis[has_0:][pos],
                    np.abs(plot_data[has_0:])[pos],
                    "o-",
                    color="C0",
                )
            neg = plot_data[has_0:] < 0
            if np.any(neg):
                axes_kx[v, 1].plot(
                    kx_axis[has_0:][neg],
                    np.abs(plot_data[has_0:])[neg],
                    "x",
                    color="C1",
                )
            axes_kx[v, 1].set_xscale("log")
            axes_kx[v, 1].set_yscale("log")
            axes_kx[v, 1].set_xlabel(f"$k_x$ {rho_str}")
            axes_kx[v, 1].set_title(f"{label} (log-log)")

        fig_kx.tight_layout()

        # Data output
        dat_ky = np.column_stack([ky_axis, data_ky[ky_inds, :]])
        plain_names = [
            EN_VAR_PLAIN[vi] if vi < len(EN_VAR_PLAIN) else f"var{vi}" for vi in vars_
        ]
        write_dat(
            state,
            self.name,
            dat_ky,
            header=["ky"] + plain_names,
            comment_lines=[f"ky, energy vars: {', '.join(plain_names)}"],
        )

        dat_kx = np.column_stack([kx_axis, data_kx[kx_inds, :]])
        write_dat(
            state,
            self.name,
            dat_kx,
            header=["kx"] + plain_names,
            comment_lines=[f"kx, energy vars: {', '.join(plain_names)}"],
            append=True,
        )

        save_all_figures(state, [(fig_ky, "_ky"), (fig_kx, "_kx")], self.name)
