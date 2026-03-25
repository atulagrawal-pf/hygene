"""2D flux profile diagnostic plugin.

Transpiled from IDL prog/fluxprof2D.pro.

Displays radial fluxes vs. x and t as 2D contour plots. Computes electrostatic and
electromagnetic particle, heat, and optionally momentum fluxes from sxky-format data,
using cross-spectra with ExB velocity and magnetic flutter velocity.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from hygene.gene_reader.lib.mom_lib import fft_format
from hygene.gene_reader.lib.tools import get_var_string
from hygene.gene_reader.output.device import (
    dat_output_enabled,
    save_figure,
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


def _calc_x_prof(
    var1: np.ndarray,
    var2: np.ndarray,
    xind: np.ndarray,
    jac_fac: np.ndarray,
    nky0: int,
    x_local: bool,
) -> np.ndarray:
    """Compute x-profile from cross-spectrum of two sxky fields.

    Sums Re(var1 * conj(var2)) over ky with Hermitian symmetry
    (factor 2 for ky > 0), weights by Jacobian, and sums over z.

    Parameters
    ----------
    var1, var2 : complex (nx, nky0, nz0) in sxky representation
    xind : 1-D int array of selected x indices
    jac_fac : normalised Jacobian -- (nz0,) or (nx0, nz0)
    nky0 : number of ky modes
    x_local : True for flux-tube

    Returns
    -------
    1-D real array of length len(xind)
    """
    n_xi = len(xind)
    nz0 = var1.shape[2]
    tmp = np.zeros((n_xi, nz0))

    for nx_i in range(n_xi):
        xi = xind[nx_i]
        # ky = 0
        tmp[nx_i, :] = np.real(var1[xi, 0, :] * np.conj(var2[xi, 0, :]))
        # ky > 0 (Hermitian factor 2)
        if nky0 > 1:
            cross = np.conj(var1[xi, 1:nky0, :]) * var2[xi, 1:nky0, :]
            tmp[nx_i, :] += 2.0 * np.sum(np.real(cross), axis=0)

    # Weight by Jacobian
    if x_local:
        tmp *= jac_fac[np.newaxis, :]
    else:
        tmp *= jac_fac[xind, :]

    return np.sum(tmp, axis=1)


class Fluxprof2DPlugin(DiagnosticPlugin):
    """2D flux profile diagnostic.

    Computes and plots 2D profiles of turbulent transport fluxes (particle flux, heat
    flux, optionally momentum flux) as functions of radial position x and time t.
    """

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.MOM_GLOBAL,
            title="Flux Profile (2D)",
            help_text="Displays radial fluxes vs. x and t",
            ext_vars=[
                ExternalVar(
                    "xind",
                    "indices of x grid points to be plotted; default: 0:nx0-1",
                    "0",
                ),
                ExternalVar(
                    "momentum",
                    "add parallel momentum fluxes; default: off",
                    "0",
                ),
                ExternalVar(
                    "with_area",
                    "also display the fluxes multiplied by the flux-surface "
                    "area (for nonlocal simulations); default: off",
                    "0",
                ),
            ],
        )

    def init(self) -> None:
        par = self.state.par
        series = self.state.series
        geom = series.geom

        # Parse external variables
        xind_raw = self.ext_vars.get("xind", 0)
        if isinstance(xind_raw, int) and xind_raw == 0:
            xind = np.arange(par.nx0)
        else:
            xind = np.array(_parse_int_list(xind_raw))

        momentum = int(self.ext_vars.get("momentum", 0))
        with_area = int(self.ext_vars.get("with_area", 0))
        if par.x_local:
            with_area = 0

        len(xind)

        # Radial grid
        xgrid = -series.lx / 2.0 + xind * series.dx
        if not par.x_local:
            xgrid = xgrid * par.rhostar + par.x0

        nf = par.n_fields
        with_em = nf > 1 and par.beta > 1e-5

        # Determine variables needed and flux count
        if with_em:
            n_fluxes = (4 + 2 * momentum) * (par.n_moms // 6)
            vars_ = list(range(nf + par.n_moms))
        else:
            n_fluxes = (2 + momentum) * (par.n_moms // 6)
            if par.n_moms == 6:
                vars_ = [0, nf, nf + 1, nf + 2]
                if momentum:
                    vars_.append(nf + 5)
            else:
                vars_ = [0]
                for j in range(par.n_moms // 6):
                    base = nf + 6 * j
                    if momentum:
                        vars_.extend([base, base + 1, base + 2, base + 5])
                    else:
                        vars_.extend([base, base + 1, base + 2])

        # Jacobian weighting
        if geom is not None and geom.jacobian is not None and geom.gxx is not None:
            if par.x_local:
                jac_fac = np.zeros((par.nx0, par.nz0))
                for ix in range(par.nx0):
                    jac_fac[ix, :] = geom.jacobian
                jac_total = np.sum(geom.jacobian)
                if jac_total != 0:
                    jac_fac /= jac_total
                area = np.sum(geom.jacobian * np.sqrt(geom.gxx)) / par.nz0
            else:
                jac_fac = geom.jacobian.copy().astype(float)
                row_sums = np.sum(jac_fac, axis=1, keepdims=True)
                row_sums = np.where(row_sums == 0, 1.0, row_sums)
                jac_fac *= 1.0 / row_sums
                area = np.sum(geom.jacobian * np.sqrt(geom.gxx), axis=1) / par.nz0
        else:
            jac_fac = np.ones((par.nx0, par.nz0)) / par.nz0
            area = np.ones(par.nx0)

        # Scale area by geometric factors
        C_y = abs(geom.C_y) if geom is not None else 1.0
        # NOTE: IDL original multiplied by n_pol here, but the flux surface
        # area should not depend on n_pol (the number of poloidal turns in
        # the parallel domain).
        area = area * (2.0 * np.pi) ** 2 * C_y

        # Flux-surface area for SI output
        if geom is not None and geom.jacobian is not None and geom.gxx is not None:
            area_si = (
                series.ly
                * par.rhostar
                * par.minor_r
                * 2.0
                * np.pi
                * par.n0_global
                * np.sum(
                    geom.jacobian * np.sqrt(geom.gxx),
                    axis=1 - int(par.x_local),
                )
                / par.nz0
            )
        else:
            area_si = np.ones(par.nx0)

        self.internal_vars.update(
            {
                "xind": xind,
                "xgrid": xgrid,
                "n_fluxes": n_fluxes,
                "momentum": momentum,
                "with_area": with_area,
                "with_em": with_em,
                "jac_fac": jac_fac,
                "area": area_si,
                "time_data": [],
                "profx_data": [],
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
        nxind = len(xind)
        nf = par.n_fields
        nky0 = par.nky0
        with_em = i["with_em"]
        n_fluxes = i["n_fluxes"]
        momentum = i["momentum"]
        jac_fac = i["jac_fac"]
        n_spec = state.n_spec_sel
        spec_sel = state.spec_select or list(range(par.n_spec))

        n_notrap = (2 + momentum) * (1 + int(with_em))

        tmp_profx = np.zeros((nxind, n_fluxes, n_spec))

        # Compute ExB velocity: ve_x = -i * ky * phi / (Bref * C_xy) / sqrt(gxx)
        ky_3d = (
            series.ky[np.newaxis, :, np.newaxis]
            if series.ky is not None
            else np.zeros((1, nky0, 1))
        )

        phi = mom.sxky.get((0, 0))
        if phi is None:
            return

        Bref = series.Bref if series.Bref != 0 else 1.0
        C_xy = geom.C_xy if geom is not None and geom.C_xy != 0 else 1.0

        if geom is not None and geom.gxx is not None:
            if par.x_local:
                sqrtgxx_inv = (
                    1.0 / np.sqrt(geom.gxx)[np.newaxis, np.newaxis, :]
                ) * np.ones((par.nx0, nky0, par.nz0))
            else:
                sqrtgxx_inv = (1.0 / np.sqrt(geom.gxx)[:, np.newaxis, :]) * np.ones(
                    (par.nx0, nky0, par.nz0)
                )
        else:
            sqrtgxx_inv = 1.0

        C_xy_3d: np.ndarray | float = Bref * C_xy
        if par.x_local:
            ve_x = -1j * ky_3d * phi / (Bref * C_xy) * sqrtgxx_inv
        else:
            if isinstance(C_xy, np.ndarray):
                C_xy_3d = (Bref * C_xy)[:, np.newaxis, :] * np.ones(
                    (par.nx0, nky0, par.nz0)
                )
            else:
                C_xy_3d = Bref * C_xy
            ve_x = -1j * ky_3d * phi / C_xy_3d * sqrtgxx_inv

        # Electromagnetic: B_x = i * ky * Apar / (Bref * C_xy) / sqrt(gxx)
        B_x = None
        if with_em:
            apar = mom.sxky.get((0, 1))
            if apar is not None:
                if par.x_local:
                    B_x = 1j * ky_3d * apar / (Bref * C_xy) * sqrtgxx_inv
                else:
                    B_x = 1j * ky_3d * apar / C_xy_3d * sqrtgxx_inv

        profx = np.zeros((nxind, n_fluxes))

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
                    profx[:, n_notrap * j + 0] = (
                        _calc_x_prof(n1, ve_x, xind, jac_fac, nky0, par.x_local)
                        * species.dens
                    )

                # Q_es = <(0.5*Tpar + Tperp)/nref + 1.5*n/(Tref*Qref)) ve_x>
                #         * dens * temp
                if n1 is not None and Tpar is not None and Tperp is not None:
                    if par.x_local:
                        v1 = (0.5 * Tpar + Tperp) / series.nref + 1.5 * n1 / (
                            series.Tref * series.Qref
                        )
                    else:
                        pd = (
                            species.prof_dens[:, np.newaxis, np.newaxis]
                            if species.prof_dens is not None
                            else np.full((par.nx0, 1, 1), species.dens)
                        )
                        pt = (
                            species.prof_temp[:, np.newaxis, np.newaxis]
                            if species.prof_temp is not None
                            else np.full((par.nx0, 1, 1), species.temp)
                        )
                        v1 = (0.5 * Tpar + Tperp) * pd / series.nref + 1.5 * n1 * pt / (
                            series.Tref * series.Qref
                        )

                    profx[:, n_notrap * j + 1] = _calc_x_prof(
                        v1, ve_x, xind, jac_fac, nky0, par.x_local
                    ) * (species.dens * species.temp)

                # P_es = <upar * ve_x> * dens * mass (if momentum)
                if momentum and upar is not None:
                    profx[:, n_notrap * j + 2 * (1 + int(with_em))] = (
                        _calc_x_prof(upar, ve_x, xind, jac_fac, nky0, par.x_local)
                        * species.dens
                        * species.mass
                    )

                if with_em and B_x is not None:
                    # Gamma_em = <upar * B_x>
                    if upar is not None:
                        if par.x_local:
                            v1_em = upar
                        else:
                            pd = (
                                species.prof_dens[:, np.newaxis, np.newaxis]
                                if species.prof_dens is not None
                                else np.full((par.nx0, 1, 1), species.dens)
                            )
                            v1_em = upar * pd

                        profx[:, n_notrap * j + 2] = _calc_x_prof(
                            v1_em, B_x, xind, jac_fac, nky0, par.x_local
                        )

                    # Q_em = <(qpar + qperp) * B_x> * dens * temp
                    if qpar is not None and qperp is not None:
                        profx[:, n_notrap * j + 3] = _calc_x_prof(
                            qpar + qperp, B_x, xind, jac_fac, nky0, par.x_local
                        ) * (species.dens * species.temp)

                    # P_em = <(Tpar*nref + n*Tref) * B_x> * dens * temp
                    if momentum and Tpar is not None and n1 is not None:
                        profx[:, n_notrap * j + 2 * (1 + int(with_em)) + 1] = (
                            _calc_x_prof(
                                Tpar * series.nref + n1 * series.Tref,
                                B_x,
                                xind,
                                jac_fac,
                                nky0,
                                par.x_local,
                            )
                            * (species.dens * species.temp)
                        )

            tmp_profx[:, :, isp] = profx

        i["time_data"].append(state.mom_time)
        i["profx_data"].append(tmp_profx.copy())

    def output(self) -> None:
        state = self.state
        par = state.par
        series = state.series
        i = self.internal_vars

        time_data = i["time_data"]
        profx_data = i["profx_data"]

        if len(time_data) < 1:
            print("fluxprof2D: no data collected")
            return

        xind = i["xind"]
        xgrid = i["xgrid"]
        n_fluxes = i["n_fluxes"]
        momentum = i["momentum"]
        with_em = i["with_em"]
        with_area = i["with_area"]
        area = i["area"]
        nxind = len(xind)

        time = np.array(time_data)
        profx = np.array(profx_data)  # (n_steps, nxind, n_fluxes, n_spec)
        len(time)

        n_notrap = (2 + momentum) * (1 + int(with_em))
        n_spec = state.n_spec_sel
        spec_sel = state.spec_select or list(range(par.n_spec))

        # Variable names for flux types
        var_names = [""] * n_notrap
        var_names2 = [""] * n_notrap
        var_unit = [""] * n_notrap

        var_names[:2] = [r"$\Gamma_\mathrm{es}$", r"$Q_\mathrm{es}$"]
        var_names2[:2] = ["G_es", "Q_es"]
        var_unit[0] = r"$\Gamma_\mathrm{GB}$"
        var_unit[1] = r"$Q_\mathrm{GB}$"

        if momentum:
            idx_pes = 2 * (1 + int(with_em))
            var_names[idx_pes] = r"$\Pi_\mathrm{es}$"
            var_names2[idx_pes] = "P_es"
            var_unit[idx_pes] = r"$\Pi_\mathrm{GB}$"

        if with_em:
            var_names[2:4] = [r"$\Gamma_\mathrm{em}$", r"$Q_\mathrm{em}$"]
            var_names2[2:4] = ["G_em", "Q_em"]
            var_unit[2] = r"$\Gamma_\mathrm{GB}$"
            var_unit[3] = r"$Q_\mathrm{GB}$"
            if momentum:
                var_names[5] = r"$\Pi_\mathrm{em}$"
                var_names2[5] = "P_em"
                var_unit[5] = r"$\Pi_\mathrm{GB}$"

        nbflux = n_notrap

        rho_str = get_var_string(state, 0, rhostr=True)
        xtitle = "x / a" if not par.x_local else f"x / {rho_str}"

        import matplotlib.pyplot as plt

        for isp in range(n_spec):
            sp = spec_sel[isp] if isp < len(spec_sel) else isp
            species = state.species[sp] if sp < len(state.species) else None
            sp_name = species.name if species is not None else f"sp{sp}"

            # Data output: x/a and time arrays
            if dat_output_enabled(state):
                write_dat(
                    state,
                    "fluxprof2D",
                    np.column_stack([xgrid]),
                    species=[sp],
                    header=["x/a"],
                )
                write_dat(
                    state,
                    "fluxprof2D",
                    np.column_stack([time]),
                    species=[sp],
                    header=["t"],
                    append=True,
                )

            # Collect all figures for this species
            all_figs = []

            data: np.ndarray = np.empty(0)
            iflux: int = 0
            for iflux in range(nbflux):
                if n_fluxes != n_notrap:
                    print("fluxprof2D: trapdiag currently not supported")
                    continue

                data = profx[:, :, iflux, isp].T  # (nxind, n_steps)
                title = f"{var_names[iflux]}, {sp_name} / {var_unit[iflux]}"

                # 2D contour plot
                fig = _plot_2d_contour(
                    data,
                    xgrid,
                    time,
                    xtitle=xtitle,
                    ytitle=f"t / [{get_var_string(state, 0, time=True, ounit=True)}]",
                    title=title,
                )
                suffix = f"_{var_names2[iflux]}_{sp_name}"
                all_figs.append((fig, suffix))

                # Flux * area plot
                if with_area:
                    data_area = data.copy()
                    for ix in range(nxind):
                        data_area[ix, :] *= area[xind[ix]]

                    title_area = (
                        f"{var_names[iflux]}, {sp_name} "
                        rf"* $A_\mathrm{{FS}}$ / {series.Lref_str}$^2$"
                    )
                    fig = _plot_2d_contour(
                        data_area,
                        xgrid,
                        time,
                        xtitle=xtitle,
                        ytitle=(
                            f"t / [{get_var_string(state, 0, time=True, ounit=True)}]"
                        ),
                        title=title_area,
                    )
                    suffix_area = f"_{var_names2[iflux]}_area_{sp_name}"
                    all_figs.append((fig, suffix_area))

            # Save all figures for this species
            figs_only = [fig for fig, _ in all_figs]

            # Multi-page PS for PS output
            if state.out_format[3] and figs_only:
                ps_path = save_multipage_ps(
                    state, figs_only, "fluxprof2D", species=[sp]
                )
                if ps_path:
                    state.series.recent_ps = [ps_path]

            # Individual PNGs if enabled
            if state.out_format[2]:
                for fig, suffix in all_figs:
                    save_figure(
                        state, fig, "fluxprof2D", species=[sp], suffix=suffix, fmt="png"
                    )

            # Close all figures
            for fig, _ in all_figs:
                plt.close(fig)

                # Data output
                if dat_output_enabled(state):
                    write_dat(
                        state,
                        "fluxprof2D",
                        data,
                        species=[sp],
                        header=[f"{var_names2[iflux]},{sp_name}"],
                        append=True,
                    )


def _plot_2d_contour(
    data: np.ndarray,
    xaxis: np.ndarray,
    yaxis: np.ndarray,
    *,
    xtitle: str = "",
    ytitle: str = "",
    title: str = "",
) -> Any:
    """Create a 2D contour plot of flux data.

    Transpiled from IDL fluxprof2D_plot2D.

    Parameters
    ----------
    data : 2D array (n_x, n_t)
    xaxis : radial coordinate array
    yaxis : time array
    xtitle : x-axis label
    ytitle : y-axis label
    title : plot title

    Returns
    -------
    matplotlib Figure
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 6))

    vmax = np.max(data)
    vmin = np.min(data)

    # Symmetric colormap around zero if data spans both signs
    if vmin < 0 < vmax:
        vabs = max(abs(vmin), abs(vmax))
        vmin, vmax = -vabs, vabs
        cmap = "RdBu_r"
    else:
        cmap = "viridis"

    c = ax.pcolormesh(
        xaxis,
        yaxis,
        data.T,
        shading="auto",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )
    fig.colorbar(c, ax=ax)

    ax.set_xlabel(xtitle)
    ax.set_ylabel(ytitle)
    ax.set_title(title, fontsize=12)
    fig.tight_layout()
    return fig
