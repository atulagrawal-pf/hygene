"""Flux-gradient relation diagnostic plugin.

Transpiled from IDL prog/fluxgrad.pro.

Plots heat diffusivity chi vs. temperature gradient R/L_T, and particle diffusivity D
vs. density gradient R/L_n, for global (nonlocal) GENE simulations. Computes
electrostatic and electromagnetic fluxes averaged over a user-specified radial range,
derives transport coefficients, and produces time traces, scatter plots, and data files.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from hygene.gene_reader.lib.mom_lib import fft_format
from hygene.gene_reader.lib.tools import get_var_string, rm0es
from hygene.gene_reader.output.device import (
    dat_output_enabled,
    save_figure,
    save_multipage_ps,
    write_dat,
    write_h5,
)
from hygene.gene_reader.plugins.base import (
    DiagInfo,
    DiagnosticPlugin,
    DiagType,
    ExternalVar,
)


def _parse_float_list(value: Any) -> list[float]:
    """Parse an external variable value into a list of floats."""
    if isinstance(value, (list, np.ndarray)):
        return [float(v) for v in value]
    if isinstance(value, str):
        parts = value.replace("[", "").replace("]", "").split(",")
        return [float(v.strip()) for v in parts if v.strip()]
    return [float(value)]


def _calc_flux(
    var1: np.ndarray,
    var2: np.ndarray,
    jac_fac: np.ndarray,
    xind: np.ndarray,
    nky: int,
) -> np.ndarray:
    """Compute radial flux profile from cross-spectrum of two sxky fields.

    Transpiled from IDL fluxgrad_calc_flux. Sums Re(var1 * conj(var2))
    over ky with Hermitian symmetry (factor 2 for ky > 0), weights by
    Jacobian, and sums over z.

    Parameters
    ----------
    var1, var2 : complex (nx_sel, nky0, nz0) already sliced to xind
    jac_fac : normalised Jacobian (nx0, nz0)
    xind : 1-D int array of selected x indices
    nky : number of ky modes

    Returns
    -------
    1-D real array of length len(xind)
    """
    nx = len(xind)
    nz0 = var1.shape[2]
    tmpflux = np.zeros((nx, nz0), dtype=np.float64)

    for x in range(nx):
        # ky = 0 contribution
        tmpflux[x, :] = np.real(var1[x, 0, :] * np.conj(var2[x, 0, :]))
        # ky > 0 (Hermitian factor 2)
        if nky > 1:
            cross = np.conj(var1[x, 1:nky, :]) * var2[x, 1:nky, :]
            tmpflux[x, :] += 2.0 * np.sum(np.real(cross), axis=0)

    tmpflux *= jac_fac[xind, :]

    return np.sum(tmpflux, axis=1)


class FluxgradPlugin(DiagnosticPlugin):
    """Flux-gradient relation diagnostic for global (nonlocal) simulations.

    Computes and plots:
    - chi(t) heat diffusivity time trace
    - R/L_T(t) temperature gradient time trace
    - chi vs. R/L_T scatter plot
    - D(t) particle diffusivity time trace (analogous)
    - Writes time series data to file
    """

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.MOM_GLOBAL,
            title="Chi vs. gradient (nonlocal)",
            help_text="Plots heat diffusivity vs. gradient",
            ext_vars=[
                ExternalVar(
                    "xrange",
                    "lower/upper radial range for averaging "
                    "(real[2] between 0.0 and 1.0; default: 0.4,0.6)",
                    "0",
                ),
                ExternalVar(
                    "norm_projection",
                    "switch on/off radial projection using the normalized "
                    "contravariant radial unit vector (grad x is taken otherwise)",
                    "0",
                ),
            ],
        )

    def init(self) -> None:
        par = self.state.par
        series = self.state.series
        geom = series.geom

        # Parse external variables
        xrange_raw = self.ext_vars.get("xrange", 0)
        if isinstance(xrange_raw, (list, np.ndarray)) and len(xrange_raw) == 2:
            xrange = [float(xrange_raw[0]), float(xrange_raw[1])]
        elif isinstance(xrange_raw, str) and "," in xrange_raw:
            xrange = _parse_float_list(xrange_raw)[:2]
        else:
            xrange = [0.4, 0.6]

        # Radial coordinate array (in x/a units)
        xval_a = (
            par.x0 + (-0.5 * series.lx + np.arange(par.nx0) * series.dx) * par.rhostar
        )

        # Select x indices within range
        xind = np.where((xval_a >= xrange[0]) & (xval_a <= xrange[1]))[0]
        if len(xind) == 0:
            print(f"fluxgrad: no x points in range [{xrange[0]}, {xrange[1]}]")
            xind = np.arange(par.nx0)
        nx = len(xind)

        norm_proj = int(self.ext_vars.get("norm_projection", 0))

        # Projection factor
        if norm_proj and geom is not None and geom.gxx is not None:
            if par.x_local:
                proj_fac = (
                    1.0 / np.sqrt(geom.gxx)[np.newaxis, np.newaxis, :]
                ) * np.ones((nx, par.nky0, par.nz0))
            else:
                proj_fac = (1.0 / np.sqrt(geom.gxx[xind])[:, np.newaxis, :]) * np.ones(
                    (nx, par.nky0, par.nz0)
                )
        else:
            proj_fac = 1.0

        nf = par.n_fields
        with_em = nf > 1 and par.beta > 1e-5

        # Determine variables needed and flux count
        if with_em:
            n_fluxes = 4 * (par.n_moms // 6)
            vars_ = list(range(nf + par.n_moms))
        else:
            n_fluxes = 2 * (par.n_moms // 6)
            if par.n_moms == 6:
                vars_ = [0, nf, nf + 1, nf + 2]
            else:
                vars_ = [0]
                for j in range(par.n_moms // 6):
                    vars_.extend([nf + 6 * j, nf + 1 + 6 * j, nf + 2 + 6 * j])

        # Jacobian weighting: normalize per x-point
        if geom is not None and geom.jacobian is not None:
            jac_fac = geom.jacobian.copy().astype(np.float64)
            for x in range(par.nx0):
                row_sum = np.sum(jac_fac[x, :])
                if row_sum != 0:
                    jac_fac[x, :] /= row_sum
        else:
            jac_fac = np.ones((par.nx0, par.nz0)) / par.nz0

        # Geometry factor for diffusivity normalization
        if norm_proj and geom is not None and geom.gxx is not None:
            geo_fac = np.sum(np.sqrt(geom.gxx) * jac_fac, axis=1)
        else:
            if geom is not None and geom.gxx is not None:
                geo_fac = np.sum(geom.gxx * jac_fac, axis=1)
            else:
                geo_fac = np.ones(par.nx0)

        self.internal_vars.update(
            {
                "with_em": with_em,
                "xind": xind,
                "xvals": xval_a,
                "rsc": par.rhostar * par.minor_r,
                "jac_fac": jac_fac,
                "norm_projection": norm_proj,
                "proj_fac": proj_fac,
                "geo_fac": geo_fac[xind],
                "n_fluxes": n_fluxes,
                "time_data": [],
                "flux_data": [],
                "grad_data": [],
            }
        )

        fft_format(self.state, sxky=vars_)

    def loop(self) -> None:
        state = self.state
        par = state.par
        series = state.series
        geom = series.geom
        mom = state.mom_struct
        if mom is None:
            return

        i = self.internal_vars
        xind = i["xind"]
        nx = len(xind)
        nf = par.n_fields
        nky = par.nky0
        with_em = i["with_em"]
        n_fluxes = i["n_fluxes"]
        jac_fac = i["jac_fac"]
        proj_fac = i["proj_fac"]
        geo_fac = i["geo_fac"]
        rsc = i["rsc"]
        xvals = i["xvals"]
        n_spec = state.n_spec_sel
        spec_sel = state.spec_select or list(range(par.n_spec))

        n_notrap = 2 + 2 * int(with_em)

        avflux = np.zeros((5, n_fluxes, n_spec), dtype=np.float64)
        avgrad = np.zeros((2, n_spec), dtype=np.float64)

        # Compute ExB velocity: ve_x = -i * ky * phi / (Bref * C_xy) * proj_fac
        ky_3d = (
            series.ky[np.newaxis, :, np.newaxis]
            if series.ky is not None
            else np.zeros((1, nky, 1))
        )

        phi = mom.sxky.get((0, 0))
        if phi is None:
            return

        Bref = series.Bref if series.Bref != 0 else 1.0
        C_xy = geom.C_xy if geom is not None and geom.C_xy != 0 else 1.0

        if isinstance(C_xy, np.ndarray):
            C_xy_sel = C_xy[xind]
            ky_over_BCxy = (ky_3d / (Bref * C_xy_sel[:, np.newaxis, :])) * np.ones(
                (nx, nky, par.nz0)
            )
        else:
            ky_over_BCxy = ky_3d / (Bref * C_xy) * np.ones((nx, nky, par.nz0))

        ve_x = -1j * ky_over_BCxy * phi[xind, :, :] * proj_fac

        B_x = None
        if with_em:
            apar = mom.sxky.get((0, 1))
            if apar is not None:
                B_x = 1j * ky_over_BCxy * apar[xind, :, :] * proj_fac

        # Flux arrays
        flux = np.zeros((nx, n_fluxes), dtype=np.float64)

        for isp in range(n_spec):
            sp = spec_sel[isp] if isp < len(spec_sel) else isp
            species = state.species[sp] if sp < len(state.species) else None
            if species is None:
                continue

            for j in range(par.n_moms // 6):
                jmod = nf + 6 * j

                n1 = mom.sxky.get((isp, jmod))
                Tpar = mom.sxky.get((isp, jmod + 1))
                Tperp = mom.sxky.get((isp, jmod + 2))
                qpar = mom.sxky.get((isp, jmod + 3))
                qperp = mom.sxky.get((isp, jmod + 4))
                upar = mom.sxky.get((isp, jmod + 5))

                # Gamma_es = <n * ve_x> * dens
                if n1 is not None:
                    flux[:, n_notrap * j + 0] = (
                        _calc_flux(n1[xind, :, :], ve_x, jac_fac, xind, nky)
                        * species.dens
                    )

                # Q_es = <(0.5*Tpar + Tperp) * prof_dens/nref
                #          + 1.5*n * prof_temp/(Tref*Qref)) * ve_x> * dens * temp
                if n1 is not None and Tpar is not None and Tperp is not None:
                    pd = (
                        species.prof_dens[xind, np.newaxis, np.newaxis]
                        if species.prof_dens is not None
                        else np.full((nx, 1, 1), species.dens)
                    )
                    pt = (
                        species.prof_temp[xind, np.newaxis, np.newaxis]
                        if species.prof_temp is not None
                        else np.full((nx, 1, 1), species.temp)
                    )

                    v1 = (
                        0.5 * Tpar[xind, :, :] + Tperp[xind, :, :]
                    ) * pd / series.nref + 1.5 * n1[xind, :, :] * pt / (
                        series.Tref * series.Qref
                    )
                    flux[:, n_notrap * j + 1] = _calc_flux(
                        v1, ve_x, jac_fac, xind, nky
                    ) * (species.dens * species.temp)

                if with_em and B_x is not None:
                    # Gamma_em = <upar * prof_dens * B_x>
                    if upar is not None:
                        pd = (
                            species.prof_dens[xind, np.newaxis, np.newaxis]
                            if species.prof_dens is not None
                            else np.full((nx, 1, 1), species.dens)
                        )
                        v1_em = upar[xind, :, :] * pd
                        flux[:, n_notrap * j + 2] = (
                            _calc_flux(v1_em, B_x, jac_fac, xind, nky) * species.dens
                        )

                    # Q_em = <(qpar + qperp) * B_x> * dens * temp
                    if qpar is not None and qperp is not None:
                        flux[:, n_notrap * j + 3] = _calc_flux(
                            qpar[xind, :, :] + qperp[xind, :, :],
                            B_x,
                            jac_fac,
                            xind,
                            nky,
                        ) * (species.dens * species.temp)

            # Print diagnostics
            print("--- fluxgrad ---")
            print(species.name)
            print(f"G_es = {np.sum(flux[:, 0]) / nx:12.4e}")
            print(f"Q_es = {np.sum(flux[:, 1]) / nx:12.4e}")
            if with_em:
                print(f"G_em = {np.sum(flux[:, 2]) / nx:12.4e}")
                print(f"Q_em = {np.sum(flux[:, 3]) / nx:12.4e}")

            # Flux-surface averaged temperature and density perturbations
            # Using all x-points for derivatives, then selecting xind
            temp_fsa = np.sum(
                np.real(
                    (
                        mom.sxky.get((isp, nf + 1), np.zeros((par.nx0, nky, par.nz0)))[
                            :, 0, :
                        ]
                    )
                    / 3.0
                    + (
                        mom.sxky.get((isp, nf + 2), np.zeros((par.nx0, nky, par.nz0)))[
                            :, 0, :
                        ]
                    )
                    * (2.0 / 3.0)
                )
                * jac_fac,
                axis=1,
            )
            dens_fsa = np.sum(
                np.real(
                    mom.sxky.get((isp, nf), np.zeros((par.nx0, nky, par.nz0)))[:, 0, :]
                )
                * jac_fac,
                axis=1,
            )

            prof_temp = (
                species.prof_temp
                if species.prof_temp is not None
                else np.full(par.nx0, species.temp)
            )
            prof_dens = (
                species.prof_dens
                if species.prof_dens is not None
                else np.full(par.nx0, species.dens)
            )

            total_temp = prof_temp + temp_fsa * rsc
            total_dens = prof_dens + dens_fsa * rsc

            # Logarithmic gradients R/L_T and R/L_n
            safe_temp = np.where(total_temp > 0, total_temp, 1e-30)
            safe_dens = np.where(total_dens > 0, total_dens, 1e-30)

            omt = -np.gradient(np.log(safe_temp), xvals) / par.minor_r
            omn = -np.gradient(np.log(safe_dens), xvals) / par.minor_r

            avgrad[0, isp] = np.sum(omt[xind]) / nx
            avgrad[1, isp] = np.sum(omn[xind]) / nx

            # Compute flux-averaged transport coefficients
            for n in range(n_fluxes):
                # <Q>_r (radial average)
                avflux[0, n, isp] = np.sum(flux[:, n]) / nx

                # <chi(x,t)>_r = <Q(x) / [-n(x)*T(x)*omt(x)*geo_fac]>_r
                denom1 = (
                    species.dens
                    * total_dens[xind]
                    * species.temp
                    * total_temp[xind]
                    * omt[xind]
                    * geo_fac
                )
                safe_denom1 = np.where(np.abs(denom1) > 1e-30, denom1, 1e-30)
                avflux[1, n, isp] = np.sum(flux[:, n] / safe_denom1) / nx

                # <Q>_r / <-n(x)*T(x)*omt(x)*geo_fac>_r
                total_denom1 = np.sum(denom1)
                if np.abs(total_denom1) > 1e-30:
                    avflux[2, n, isp] = np.sum(flux[:, n]) / total_denom1
                else:
                    avflux[2, n, isp] = 0.0

                # <D(x,t)>_r = <G(x) / [-dn(x)/dx * geo_fac]>_r
                denom2 = species.dens * total_dens[xind] * omn[xind] * geo_fac
                safe_denom2 = np.where(np.abs(denom2) > 1e-30, denom2, 1e-30)
                avflux[3, n, isp] = np.sum(flux[:, n] / safe_denom2) / nx

                # <G>_r / <-dn(x)/dx * geo_fac>_r
                total_denom2 = np.sum(denom2)
                if np.abs(total_denom2) > 1e-30:
                    avflux[4, n, isp] = np.sum(flux[:, n]) / total_denom2
                else:
                    avflux[4, n, isp] = 0.0

        i["time_data"].append(state.mom_time)
        i["flux_data"].append(avflux.copy())
        i["grad_data"].append(avgrad.copy())

    def output(self) -> None:
        state = self.state
        par = state.par
        i = self.internal_vars

        time_list = i["time_data"]
        flux_list = i["flux_data"]
        grad_list = i["grad_data"]

        if len(time_list) < 1:
            print("fluxgrad: no data collected")
            return

        xind = i["xind"]
        xvals = i["xvals"]
        with_em = i["with_em"]
        n_fluxes = i["n_fluxes"]
        norm_proj = i["norm_projection"]
        i["geo_fac"]

        time = np.array(time_list)
        avflux = np.array(flux_list)  # (n_steps, 5, n_fluxes, n_spec)
        avgrad = np.array(grad_list)  # (n_steps, 2, n_spec)
        n_steps = len(time)

        n_notrap = 2 + 2 * int(with_em)
        n_spec = state.n_spec_sel
        spec_sel = state.spec_select or list(range(par.n_spec))

        # Variable names
        var_names = [""] * n_notrap
        var_names2 = [""] * n_notrap
        var_names[:2] = [r"$\Gamma_\mathrm{es}$", r"$Q_\mathrm{es}$"]
        var_names2[:2] = ["G_es", "Q_es"]
        if with_em:
            var_names[2:4] = [r"$\Gamma_\mathrm{em}$", r"$Q_\mathrm{em}$"]
            var_names2[2:4] = ["G_em", "Q_em"]

        get_var_string(state, 0, rhostr=True)
        geo_fac_str = (
            r"$\langle\sqrt{g^{xx}}\rangle_\mathrm{FS}$"
            if norm_proj
            else r"$\langle g^{xx}\rangle_\mathrm{FS}$"
        )

        title = (
            f"avg. over x/a = "
            f"{rm0es(xvals[xind[0]], prec=3)}-"
            f"{rm0es(xvals[xind[-1]], prec=3)}"
        )

        import matplotlib.pyplot as plt

        for isp in range(n_spec):
            sp = spec_sel[isp] if isp < len(spec_sel) else isp
            species = state.species[sp] if sp < len(state.species) else None
            sp_name = species.name if species is not None else f"sp{sp}"

            timeline = (
                f"t={rm0es(state.start_t)}-{rm0es(state.end_t)} "
                + get_var_string(state, 1, time=True, ounit=True)
                + f", {n_steps}, {sp_name}"
            )

            # Extract time traces
            chi_t = avflux[:, 1, 1, isp]  # <chi_es(t)>
            omt_t = avgrad[:, 0, isp]  # <R/L_T(t)>

            figs = []

            # Chi vs. time
            fig = _fluxgrad_scatter_plot(
                time,
                chi_t,
                xtitle="t",
                ytitle=rf"$\langle\chi_{{{sp_name}}}\rangle$",
                timeline=timeline,
                titleline=title,
            )
            figs.append((fig, f"_chi_t_{sp_name}"))

            # R/L_T vs. time
            fig = _fluxgrad_scatter_plot(
                time,
                omt_t,
                xtitle="t",
                ytitle=rf"$\langle R/L_{{T,{sp_name}}}\rangle$",
                timeline=timeline,
                titleline=title,
            )
            figs.append((fig, f"_omt_t_{sp_name}"))

            # Chi vs. R/L_T scatter
            fig = _fluxgrad_scatter_plot(
                omt_t,
                chi_t,
                xtitle=rf"$\langle R/L_{{T,{sp_name}}}\rangle$",
                ytitle=rf"$\langle\chi_{{{sp_name}}}\rangle$",
                timeline=timeline,
                titleline=title,
            )
            figs.append((fig, f"_chi_vs_omt_{sp_name}"))

            # Save all figures for this species
            figs_only = [fig for fig, _ in figs]

            # Multi-page PS for PS output
            if state.out_format[3] and figs_only:
                ps_path = save_multipage_ps(state, figs_only, "fluxgrad", species=[sp])
                if ps_path:
                    state.series.recent_ps = [ps_path]

            # Individual PNGs if enabled
            if state.out_format[2]:
                for fig, suffix in figs:
                    save_figure(
                        state, fig, "fluxgrad", species=[sp], suffix=suffix, fmt="png"
                    )

            # Close all figures
            for fig, _ in figs:
                plt.close(fig)

            # Print time-averaged chi and R/L_T
            if n_steps > 1 and time[-1] > time[0]:
                chi_xt_avg = np.trapezoid(chi_t, time) / (time[-1] - time[0])
                omt_xt_avg = np.trapezoid(omt_t, time) / (time[-1] - time[0])
            else:
                chi_xt_avg = np.mean(chi_t)
                omt_xt_avg = np.mean(omt_t)

            print(f"Chi{sp_name}; {title}: {rm0es(chi_xt_avg)} Chi_gb")
            print(f"omt_{sp_name}; {title}: {rm0es(omt_xt_avg)}")

            # Data file output
            if n_fluxes > 2:
                header = [
                    "t",
                    "<R/LT>",
                    "<chi_es>",
                    "<chi_em>",
                    "<chi2_es>",
                    "<chi2_em>",
                    "<Q_es>",
                    "<Q_em>",
                    "<R/Ln>",
                    "<D_es>",
                    "<D_em>",
                    "<D2_es>",
                    "<D2_em>",
                    "<G_es>",
                    "<G_em>",
                ]
                dat = np.column_stack(
                    [
                        time,
                        avgrad[:, 0, isp],
                        avflux[:, 1, 1, isp],
                        avflux[:, 1, 3, isp],
                        avflux[:, 2, 1, isp],
                        avflux[:, 2, 3, isp],
                        avflux[:, 0, 1, isp],
                        avflux[:, 0, 3, isp],
                        avgrad[:, 1, isp],
                        avflux[:, 3, 0, isp],
                        avflux[:, 3, 2, isp],
                        avflux[:, 4, 0, isp],
                        avflux[:, 4, 2, isp],
                        avflux[:, 0, 0, isp],
                        avflux[:, 0, 2, isp],
                    ]
                )
            else:
                header = [
                    "t",
                    "<R/LT>",
                    "<chi_es>",
                    "<chi2_es>",
                    "<Q_es>",
                    "<R/Ln>",
                    "<D_es>",
                    "<D2_es>",
                    "<G_es>",
                ]
                dat = np.column_stack(
                    [
                        time,
                        avgrad[:, 0, isp],
                        avflux[:, 1, 1, isp],
                        avflux[:, 2, 1, isp],
                        avflux[:, 0, 1, isp],
                        avgrad[:, 1, isp],
                        avflux[:, 3, 0, isp],
                        avflux[:, 4, 0, isp],
                        avflux[:, 0, 0, isp],
                    ]
                )

            comment_lines = [
                title,
                f"<chi>=<Q(x)/[-n(x) d/dx T(x) {geo_fac_str}]>",
                f"<chi2(x)>=<Q>/<-n(x) d/dx T(x) {geo_fac_str}>",
                f"<D>=<G(x)/[-d/dx n(x) {geo_fac_str}]>",
                f"<D2(x)>=<G>/<-d/dx n(x) {geo_fac_str}>",
            ]

            if dat_output_enabled(state):
                write_dat(
                    state,
                    "fluxgrad",
                    dat,
                    species=[sp],
                    header=header,
                    comment_lines=comment_lines,
                )

            if state.out_format[1]:
                write_h5(
                    state,
                    "fluxgrad",
                    dat,
                    species=[sp],
                    header=header,
                    comment_lines=comment_lines,
                )


def _fluxgrad_scatter_plot(
    xval: np.ndarray,
    yval: np.ndarray,
    xtitle: str,
    ytitle: str,
    timeline: str,
    *,
    titleline: str = "",
) -> Any:
    """Create a fluxgrad scatter/time-trace plot.

    Transpiled from IDL fluxgrad_plot. Draws both a line plot and
    scatter markers.

    Parameters
    ----------
    xval, yval : 1D data arrays
    xtitle, ytitle : axis labels
    timeline : info string at bottom
    titleline : plot title

    Returns
    -------
    matplotlib Figure
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(xval, yval, color="C3", linewidth=0.8)
    ax.scatter(xval, yval, color="C3", marker="d", s=15, zorder=5)

    ax.set_xlabel(xtitle)
    ax.set_ylabel(ytitle)
    if titleline:
        ax.set_title(titleline)

    fig.text(0.05, 0.01, timeline, fontsize=7)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig
