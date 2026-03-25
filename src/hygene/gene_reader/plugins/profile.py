"""Radial profiles diagnostic plugin (nonlocal).

Transpiled from IDL prog/profile.pro.

Plots T, n and gradient profiles for each species. Computes flux-surface averaged
temperature and density from moment data and reconstructs the total profiles (background
+ fluctuation).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from hygene.gene_reader.lib.mom_lib import fft_format
from hygene.gene_reader.lib.tools import TimeAverage, get_var_string, rm0es
from hygene.gene_reader.output.device import (
    dat_output_enabled,
    save_figure,
    save_multipage_pdf,
    save_multipage_ps,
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


class ProfilePlugin(DiagnosticPlugin):
    """Radial profile diagnostic (nonlocal).

    Computes flux-surface averaged temperature and density fluctuations from T_par,
    T_perp, and n moment data. Reconstructs total profiles (background + fluctuation),
    and their logarithmic gradients omega_T and omega_n.
    """

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.MOM_GLOBAL,
            title="Profile (nonlocal)",
            help_text="Plots T, n and gradient profile for each species",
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
        xaxis = par.x0 + (-series.lx / 2.0 + xind * series.dx) * par.rhostar

        # Rescaling factor: rhostar * minor_r
        rsc = par.rhostar * par.minor_r
        if rsc == 0.0:
            print("profile: Warning: rescaling of fluctuations equals zero")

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
                "jac_fac": jac_fac,
                "initial_prof": initial_prof,
                "temp_avg": TimeAverage(),
                "dens_avg": TimeAverage(),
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
        nxind = len(xind)
        nf = par.n_fields

        spec_select = state.spec_select or list(range(par.n_spec))
        n_spec = state.n_spec_sel

        temp = np.zeros((nxind, n_spec))
        dens = np.zeros((nxind, n_spec))

        for isp in range(n_spec):
            sp = spec_select[isp] if isp < len(spec_select) else isp

            key_tpar = (sp, nf + 1)
            key_tperp = (sp, nf + 2)
            key_n = (sp, nf)

            arr_tpar = mom.sxky.get(key_tpar)
            arr_tperp = mom.sxky.get(key_tperp)
            arr_n = mom.sxky.get(key_n)

            for iz in range(par.nz0):
                jf = jac_fac[xind, iz] if jac_fac.ndim > 1 else jac_fac[iz]

                if arr_tpar is not None and arr_tperp is not None:
                    # T = Tpar/3 + 2*Tperp/3 (isotropic average)
                    temp[:, isp] += (
                        np.real(
                            arr_tpar[xind, 0, iz] / 3.0
                            + arr_tperp[xind, 0, iz] * 2.0 / 3.0
                        )
                        * jf
                    )

                if arr_n is not None:
                    dens[:, isp] += np.real(arr_n[xind, 0, iz]) * jf

        i["temp_avg"].add(state.mom_time, temp)
        i["dens_avg"].add(state.mom_time, dens)

    def output(self) -> None:
        import matplotlib.pyplot as plt

        state = self.state
        par = state.par
        i = self.internal_vars

        temp_tavg: TimeAverage = i["temp_avg"]
        dens_tavg: TimeAverage = i["dens_avg"]

        if temp_tavg.n_steps < 1:
            print(f"{self.name}: no data collected")
            return

        xind = i["xind"]
        xaxis = i["xaxis"]
        rsc = i["rsc"]
        initial_prof = i["initial_prof"]

        spec_select = state.spec_select or list(range(par.n_spec))
        n_spec = state.n_spec_sel

        # Time average or time-resolved
        if state.res_steps:
            times, temp_all = temp_tavg.get_time_series()
            _, dens_all = dens_tavg.get_time_series()
            n_frames = len(times)
        else:
            temp_all = temp_tavg.get_average()[np.newaxis, ...]
            dens_all = dens_tavg.get_average()[np.newaxis, ...]
            n_frames = 1
            times = None

        for isp in range(n_spec):
            sp = spec_select[isp] if isp < len(spec_select) else isp
            species = state.species[sp] if sp < len(state.species) else None
            sp_name = species.name if species is not None else f"sp{sp}"

            # Background profiles at selected x indices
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
            bg_omt = (
                species.prof_omt
                if species is not None and species.prof_omt is not None
                else None
            )
            bg_omn = (
                species.prof_omn
                if species is not None and species.prof_omn is not None
                else None
            )

            # Collect all figures across frames for multi-page PS/PDF
            all_species_figs: list = []

            for t_idx in range(n_frames):
                temp_fluc = temp_all[t_idx, :, isp]
                dens_fluc = dens_all[t_idx, :, isp]

                # Total profiles: background + fluctuation * rescaling
                if bg_temp is not None:
                    total_temp = bg_temp[xind] + temp_fluc * rsc
                else:
                    total_temp = temp_fluc * rsc

                if bg_dens is not None:
                    total_dens = bg_dens[xind] + dens_fluc * rsc
                else:
                    total_dens = dens_fluc * rsc

                # Logarithmic gradients: omega_T = -d/dx(ln T) / minor_r
                with np.errstate(divide="ignore", invalid="ignore"):
                    log_temp = np.log(np.abs(total_temp))
                    log_dens = np.log(np.abs(total_dens))
                total_omt = -np.gradient(log_temp, xaxis) / par.minor_r
                total_omn = -np.gradient(log_dens, xaxis) / par.minor_r

                # For local or lilo simulations, add the background gradients
                if par.x_local or par.lilo:
                    if species is not None:
                        total_omt += species.omt
                        total_omn += species.omn

                # Build timeline string
                if state.res_steps and times is not None:
                    timeline = f"t={rm0es(times[t_idx])} " + get_var_string(
                        state, 1, time=True, ounit=True
                    )
                else:
                    timeline = (
                        f"t={rm0es(state.start_t)}-{rm0es(state.end_t)} "
                        + get_var_string(state, 1, time=True, ounit=True)
                        + f", {state.series.step_count} steps"
                    )

                # Multi-panel plot: T(x), omega_T(x), n(x), omega_n(x)
                fig, axes = plt.subplots(2, 2, figsize=(12, 10))

                # T(x)
                ax = axes[0, 0]
                ax.plot(xaxis, total_temp, "C0-", linewidth=2, label="total T")
                if bg_temp is not None:
                    ax.plot(
                        xaxis,
                        bg_temp[xind],
                        "C0--",
                        linewidth=1,
                        label="bg T (current)",
                    )
                ax.plot(
                    xaxis,
                    initial_prof[xind, 0, isp],
                    "C1--",
                    linewidth=1,
                    label="bg T (initial)",
                )
                ax.set_xlabel("x / a")
                ax.set_ylabel("T(x)")
                ax.legend(fontsize="small")
                yvals = [total_temp]
                if bg_temp is not None:
                    yvals.append(bg_temp[xind])
                ymin = min(np.min(y) for y in yvals)
                ymax = max(np.max(y) for y in yvals)
                if ymin * ymax < 0:
                    ax.axhline(0, color="black", linewidth=0.5)

                # omega_T(x)
                ax = axes[0, 1]
                ax.plot(
                    xaxis, total_omt, "C0-", linewidth=2, label=r"$\omega_T$ (total)"
                )
                if bg_omt is not None:
                    ax.plot(
                        xaxis,
                        bg_omt[xind],
                        "C1-",
                        linewidth=1,
                        label=r"$\omega_T$ (initial)",
                    )
                ax.plot(
                    xaxis, initial_prof[xind, 2, isp], "C1-", linewidth=1, alpha=0.5
                )
                ax.set_xlabel("x / a")
                ax.set_ylabel(r"$\omega_T$(x)")
                ax.legend(fontsize="small")

                # n(x)
                ax = axes[1, 0]
                ax.plot(xaxis, total_dens, "C0-", linewidth=2, label="total n")
                if bg_dens is not None:
                    ax.plot(
                        xaxis,
                        bg_dens[xind],
                        "C0--",
                        linewidth=1,
                        label="bg n (current)",
                    )
                ax.plot(
                    xaxis,
                    initial_prof[xind, 1, isp],
                    "C1--",
                    linewidth=1,
                    label="bg n (initial)",
                )
                ax.set_xlabel("x / a")
                ax.set_ylabel("n(x)")
                ax.legend(fontsize="small")
                yvals = [total_dens]
                if bg_dens is not None:
                    yvals.append(bg_dens[xind])
                ymin = min(np.min(y) for y in yvals)
                ymax = max(np.max(y) for y in yvals)
                if ymin * ymax < 0:
                    ax.axhline(0, color="black", linewidth=0.5)

                # omega_n(x)
                ax = axes[1, 1]
                ax.plot(
                    xaxis, total_omn, "C0-", linewidth=2, label=r"$\omega_n$ (total)"
                )
                if bg_omn is not None:
                    ax.plot(
                        xaxis,
                        bg_omn[xind],
                        "C1-",
                        linewidth=1,
                        label=r"$\omega_n$ (initial)",
                    )
                ax.plot(
                    xaxis, initial_prof[xind, 3, isp], "C1-", linewidth=1, alpha=0.5
                )
                ax.set_xlabel("x / a")
                ax.set_ylabel(r"$\omega_n$(x)")
                ax.legend(fontsize="small")

                fig.suptitle(f"{sp_name}, {timeline}", fontsize=12)
                fig.tight_layout(rect=(0, 0, 1, 0.96))

                # Save PNGs per-frame (with frame_nr for time-resolved)
                fr = t_idx if n_frames > 1 else None
                if state.out_format[2]:
                    save_figure(
                        state, fig, self.name, species=[sp], fmt="png", frame_nr=fr
                    )

                all_species_figs.append(fig)

                # Data output
                if dat_output_enabled(state):
                    cols = [xaxis, total_temp, total_omt, total_dens, total_omn]
                    header = ["x/a", "T", "omt", "n", "omn"]

                    if bg_temp is not None:
                        cols.append(bg_temp[xind])
                        header.append("T_ini")
                    if bg_omt is not None:
                        cols.append(bg_omt[xind])
                        header.append("omt_ini")
                    if bg_dens is not None:
                        cols.append(bg_dens[xind])
                        header.append("n_ini")
                    if bg_omn is not None:
                        cols.append(bg_omn[xind])
                        header.append("omn_ini")

                    dat = np.column_stack(cols)
                    frame_time = times[t_idx] if times is not None else None
                    write_dat(
                        state,
                        self.name,
                        dat,
                        species=[sp],
                        header=header,
                        append=(t_idx > 0),
                        time=frame_time,
                    )

            # --- After frame loop: save all figures to PS/PDF ---
            if state.out_format[3] and all_species_figs:
                save_multipage_ps(state, all_species_figs, self.name, species=[sp])
                save_multipage_pdf(state, all_species_figs, self.name, species=[sp])

            for fig in all_species_figs:
                plt.close(fig)
