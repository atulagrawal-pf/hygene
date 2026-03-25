"""Beta profile diagnostic plugin (nonlocal).

Transpiled from IDL prog/betaprofile.pro.

Plots the radial beta profile and critical beta profile from global GENE simulations.
Requires all species to be selected.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from hygene.gene_reader.lib.mom_lib import fft_format
from hygene.gene_reader.lib.tools import TimeAverage, get_var_string, rm0es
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


class BetaprofilePlugin(DiagnosticPlugin):
    """Radial beta profile diagnostic (nonlocal).

    Computes the radial profile of beta = 2 * sum_j(n_j T_j) / B^2 and the critical beta
    beta_crit ~ 0.6 * shat / (q^2 * (1+eps)) / sum_j(omn_j + omt_j), from flux-surface
    averaged moment data over time.
    """

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.MOM_GLOBAL,
            title="Beta profile (nonlocal)",
            help_text="Plots beta and beta_crit profile",
            ext_vars=[
                ExternalVar(
                    "xind",
                    "index of x grid points to be plotted "
                    "(integer between 0 and nkx0 - 1; default: 0)",
                    "0",
                ),
            ],
        )

    def init(self) -> None:
        par = self.state.par
        series = self.state.series
        geom = series.geom

        # This diagnostic requires all species to be selected
        if par.n_spec != self.state.n_spec_sel:
            print(f"Skipping {self.name}: requires all species to be selected")
            self.selected = False
            return

        # Parse external variable
        xind_raw = self.ext_vars.get("xind", 0)
        if isinstance(xind_raw, int) and xind_raw == 0:
            xind = np.arange(par.nx0)
        else:
            xind = np.array(_parse_int_list(xind_raw))

        # Jacobian factor for flux-surface averaging (normalized per x-point)
        if geom is not None and geom.jacobian is not None:
            jac_fac = geom.jacobian.copy().astype(float)
            for ix in range(par.nx0):
                row_sum = np.sum(jac_fac[ix, :])
                if row_sum != 0:
                    jac_fac[ix, :] /= row_sum
        else:
            nz = par.nz0 if par.nz0 > 0 else 1
            jac_fac = np.ones((par.nx0, nz)) / nz

        # Radial coordinate in physical units
        x_a = par.x0 + par.rhostar * (np.arange(par.nx0) * par.dx - 0.5 * par.lx)
        xaxis = par.x0 + (-series.lx / 2.0 + xind * series.dx) * par.rhostar

        # Rescaling factor: rhostar * minor_r
        rsc = par.rhostar * par.minor_r
        if rsc == 0.0:
            print("betaprofile: Warning: rescaling of fluctuations equals zero")

        # Geometry-dependent quantities for critical beta
        q_prof = geom.q if geom is not None else par.q0
        if isinstance(q_prof, np.ndarray):
            shat = x_a / q_prof * np.gradient(q_prof, x_a)
        else:
            shat = np.full(par.nx0, par.shat)
            q_prof = np.full(par.nx0, q_prof)

        eps = x_a * par.minor_r / par.major_R

        # Flux-surface averaged B-field
        if geom is not None and geom.Bfield is not None:
            bfield_flxavg = np.sum(geom.Bfield * jac_fac, axis=1)
        else:
            bfield_flxavg = np.ones(par.nx0)

        # Critical beta prefactor: 0.6 * shat / (q^2 * (1 + eps))
        bcrit_fac = 0.6 * shat / (q_prof**2 * (1.0 + eps))

        # Beta factor: beta/2 / <B>_fs (factor of 2 from sum n_j T_j convention)
        beta_fac = par.beta / 2.0 / bfield_flxavg

        # Store initial (background) profiles for each species
        spec_select = self.state.spec_select or list(range(par.n_spec))
        n_spec = self.state.n_spec_sel
        initial_prof = np.zeros((par.nx0, 4, n_spec))

        for isp in range(n_spec):
            sp = spec_select[isp] if isp < len(spec_select) else isp
            if sp < len(self.state.species):
                species = self.state.species[sp]
                if species.prof_temp is not None:
                    initial_prof[:, 0, isp] = species.prof_temp
                if species.prof_dens is not None:
                    initial_prof[:, 1, isp] = species.prof_dens
                if species.prof_omt is not None:
                    initial_prof[:, 2, isp] = species.prof_omt
                if species.prof_omn is not None:
                    initial_prof[:, 3, isp] = species.prof_omn

        self.internal_vars.update(
            {
                "xind": xind,
                "xaxis": xaxis,
                "rsc": rsc,
                "bcrit_fac": bcrit_fac,
                "beta_fac": beta_fac,
                "jac_fac": jac_fac,
                "initial_prof": initial_prof,
                "beta_avg": TimeAverage(),
                "beta_crit_avg": TimeAverage(),
            }
        )

        # Request sxky data: n (n_fields), T_par (n_fields+1), T_perp (n_fields+2)
        nf = par.n_fields
        fft_format(self.state, sxky=[nf, nf + 1, nf + 2])

    def loop(self) -> None:
        state = self.state
        par = state.par
        mom = state.mom_struct
        if mom is None:
            return

        i = self.internal_vars
        xind = i["xind"]
        jac_fac = i["jac_fac"]
        rsc = i["rsc"]
        nxind = len(xind)
        nf = par.n_fields

        spec_select = state.spec_select or list(range(par.n_spec))
        n_spec = state.n_spec_sel

        pressure = np.zeros(nxind)
        grad_sum = np.zeros(nxind)
        xaxis = i["xaxis"]

        for isp in range(n_spec):
            sp = spec_select[isp] if isp < len(spec_select) else isp
            species = state.species[sp] if sp < len(state.species) else None

            key_tpar = (sp, nf + 1)
            key_tperp = (sp, nf + 2)
            key_n = (sp, nf)

            arr_tpar = mom.sxky.get(key_tpar)
            arr_tperp = mom.sxky.get(key_tperp)
            arr_n = mom.sxky.get(key_n)

            # Flux-surface averaged temperature and density fluctuations
            temp_fluc = np.zeros(nxind)
            dens_fluc = np.zeros(nxind)

            for iz in range(par.nz0):
                jf = jac_fac[xind, iz] if jac_fac.ndim > 1 else jac_fac[iz]

                if arr_tpar is not None and arr_tperp is not None:
                    temp_fluc += (
                        np.real(
                            arr_tpar[xind, 0, iz] / 3.0
                            + arr_tperp[xind, 0, iz] * 2.0 / 3.0
                        )
                        * jf
                    )

                if arr_n is not None:
                    dens_fluc += np.real(arr_n[xind, 0, iz]) * jf

            # Total profiles: background + fluctuation * rescaling
            bg_temp = (
                species.prof_temp
                if species is not None and species.prof_temp is not None
                else None
            )
            bg_dens = (
                species.prof_dens
                if species is not None and species.prof_dens is not None
                else None
            )

            if bg_temp is not None:
                temp = bg_temp[xind] + temp_fluc * rsc
            else:
                temp = temp_fluc * rsc

            if bg_dens is not None:
                dens = bg_dens[xind] + dens_fluc * rsc
            else:
                dens = dens_fluc * rsc

            # Logarithmic gradients
            with np.errstate(divide="ignore", invalid="ignore"):
                omt = -np.gradient(np.log(np.abs(temp)), xaxis) / par.minor_r
                omn = -np.gradient(np.log(np.abs(dens)), xaxis) / par.minor_r

            pressure += dens * temp
            grad_sum += omn + omt

        # Compute beta and beta_crit at selected x indices
        with np.errstate(divide="ignore", invalid="ignore"):
            beta_crit = i["bcrit_fac"][xind] / grad_sum
        beta = i["beta_fac"][xind] * pressure

        i["beta_avg"].add(state.mom_time, beta)
        i["beta_crit_avg"].add(state.mom_time, beta_crit)

    def output(self) -> None:
        import matplotlib.pyplot as plt

        state = self.state
        i = self.internal_vars

        beta_tavg: TimeAverage = i["beta_avg"]
        bcrit_tavg: TimeAverage = i["beta_crit_avg"]

        if beta_tavg.n_steps < 1:
            print(f"{self.name}: no data collected")
            return

        xaxis = i["xaxis"]

        # Time-averaged values
        beta = beta_tavg.get_average()
        beta_crit = bcrit_tavg.get_average()

        timeline = (
            f"avg. between t={rm0es(state.start_t, prec=3)}"
            f"-{rm0es(state.end_t, prec=3)} "
            + get_var_string(state, 0, time=True, ounit=True)
        )

        # Plot beta(x) and beta_crit(x)
        fig, ax = plt.subplots(1, 1, figsize=(8, 5))

        ax.plot(xaxis, beta, "C0-", linewidth=2, label=r"$\beta(x)$")
        ax.plot(
            xaxis,
            beta_crit,
            "C1--",
            linewidth=1.5,
            label=r"$\beta_\mathrm{crit}(x)$",
        )

        ymax = 1.5 * np.max(beta)
        ymin = 1.5 * np.min(beta)
        if ymin > 0:
            ymin = 0
        ax.set_ylim(bottom=ymin, top=ymax)
        ax.set_xlabel("x / a")
        ax.set_ylabel(r"$\beta(x)$, $\beta_\mathrm{crit}$")
        ax.legend(fontsize="small")
        if ymin * ymax < 0:
            ax.axhline(0, color="black", linewidth=0.5)

        fig.text(0.15, 0.02, timeline, fontsize=8)
        fig.tight_layout(rect=(0, 0.04, 1, 1))

        save_all_figures(state, fig, self.name)

        # Data output
        if dat_output_enabled(state):
            dat = np.column_stack([xaxis, beta, beta_crit])
            write_dat(
                state,
                self.name,
                dat,
                header=["x/a", "beta", "beta_crit"],
            )
