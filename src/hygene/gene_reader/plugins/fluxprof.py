"""Flux profile (nonlocal) diagnostic plugin.

Transpiled from IDL prog/fluxprof.pro (522 lines).

Plots radial profiles of particle and heat fluxes for global (nonlocal) GENE
simulations.  Computes electrostatic and electromagnetic fluxes as functions of radial
position x, averaged over the field-line coordinate z, and the corresponding ky spectra
averaged over the selected x range.
"""

from __future__ import annotations

import math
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
    write_h5,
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


# ---------------------------------------------------------------------------
# Reduction helpers
# ---------------------------------------------------------------------------


def _calc_x_prof(
    var1: np.ndarray,
    var2: np.ndarray,
    xind: np.ndarray,
    jac_fac: np.ndarray,
    nky0: int,
    x_local: bool,
) -> np.ndarray:
    """Compute x-profile from cross-spectrum of two sxky fields.

    Transpiled from IDL fluxprof_calc_x_prof.
    Sums Re(var1 * conj(var2)) over ky with Hermitian symmetry
    (factor 2 for ky > 0), weights by Jacobian, and sums over z.

    Parameters
    ----------
    var1, var2 : complex (nx, nky0, nz0) in sxky representation
    xind : 1-D int array of selected x indices
    jac_fac : normalised Jacobian -- (nz0,) or (nx, nz0)
    nky0 : number of ky modes
    x_local : True for flux-tube

    Returns
    -------
    1-D real array of length n_xi
    """
    n_xi = len(xind)
    nz0 = var1.shape[2]
    tmp = np.zeros((n_xi, nz0))

    for nx in range(n_xi):
        xi = xind[nx]
        # ky = 0
        tmp[nx, :] = np.real(var1[xi, 0, :] * np.conj(var2[xi, 0, :]))
        # ky > 0 (Hermitian factor 2)
        if nky0 > 1:
            cross = np.conj(var1[xi, 1:nky0, :]) * var2[xi, 1:nky0, :]
            tmp[nx, :] += 2.0 * np.sum(np.real(cross), axis=0)

    # Weight by Jacobian
    if x_local:
        tmp *= jac_fac[np.newaxis, :]
    else:
        tmp *= jac_fac[xind, :]

    return np.sum(tmp, axis=1)  # sum over z


def _calc_y_spect(
    var1: np.ndarray,
    var2: np.ndarray,
    xind: np.ndarray,
    jac_fac: np.ndarray,
    nky0: int,
    x_local: bool,
) -> np.ndarray:
    """Compute ky spectrum from cross-spectrum of two sxky fields.

    Transpiled from IDL fluxprof_calc_y_spect.
    For each ky, sums cross-spectrum over selected x range
    and z, weighted by Jacobian.

    Returns
    -------
    1-D real array of length nky0
    """
    n_xi = len(xind)
    ximin = xind[0]
    ximax = xind[-1]
    sl = slice(ximin, ximax + 1)

    result = np.zeros(nky0)

    for iky in range(nky0):
        cross = np.real(np.conj(var1[sl, iky, :]) * var2[sl, iky, :])
        if x_local:
            result[iky] = np.sum(cross * jac_fac)
        else:
            result[iky] = np.sum(cross * jac_fac[sl, :])

    return 2.0 * result / n_xi


# ---------------------------------------------------------------------------
# Plotting helper
# ---------------------------------------------------------------------------


def _fluxprof_plot(
    xind: np.ndarray,
    arrin: np.ndarray,
    xtitle: str,
    var_names: list[str],
    timeline: str,
    *,
    plot_type: int = 1,
    titleline: str = "",
    k_mult: int = 0,
    no_legend: bool = False,
) -> Any:
    """Create a fluxprof figure.

    Transpiled from IDL fluxprof_plot.

    Parameters
    ----------
    plot_type : 1 = x profile (lin-lin only), 2 = ky spectra (all three)
    """
    import matplotlib.pyplot as plt

    if arrin.ndim == 1:
        arrin = arrin[:, np.newaxis]

    n_vars = arrin.shape[1]
    colors = ["C0", "C2", "C1", "C3", "C4", "C5"]  # match IDL colorarr

    if plot_type == 1:
        modes = [("lin-lin", False, False)]
    else:
        modes = [
            ("log-log", True, True),
            ("log-lin", True, False),
            ("lin-lin", False, False),
        ]

    fig, axes = plt.subplots(len(modes), 1, figsize=(8, 4 * len(modes)), squeeze=False)

    for ax_idx, (ptype, xlog, ylog) in enumerate(modes):
        ax = axes[ax_idx, 0]

        for v in range(n_vars):
            c = colors[v % len(colors)]
            lbl = var_names[v] if v < len(var_names) else f"flux {v}"

            if ylog:
                ax.plot(xind, np.abs(arrin[:, v]), color=c, linestyle=":", alpha=0.7)
                pos = arrin[:, v] > 0
                if np.any(pos):
                    ax.plot(xind[pos], arrin[pos, v], color=c, label=lbl)
            else:
                ax.plot(xind, arrin[:, v], color=c, label=lbl)

            if k_mult and (xlog or ylog):
                ks = xind * arrin[:, v]
                mx_o = np.max(np.abs(arrin[:, v]))
                mx_k = np.max(np.abs(ks))
                if mx_k > 0:
                    ax.plot(
                        xind, (mx_o / mx_k) * ks, color=c, linestyle="--", alpha=0.5
                    )

        if xlog:
            ax.set_xscale("log")
            if len(xind) > 1 and xind[0] == 0:
                ax.set_xlim(left=xind[1])
        if ylog:
            ax.set_yscale("log")
            mx = np.max(np.abs(arrin))
            if mx > 0:
                ax.set_ylim(bottom=mx * 1e-5)
        if not (xlog or ylog):
            ax.axhline(0, color="black", linewidth=0.5)

        ax.set_xlabel(xtitle)
        if titleline:
            ax.set_title(titleline)
        if not no_legend:
            ax.legend(fontsize="small")

    fig.text(0.15, 0.02, timeline, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


# ---------------------------------------------------------------------------
# Plugin
# ---------------------------------------------------------------------------


class FluxprofPlugin(DiagnosticPlugin):
    """Radial flux profiles for global (nonlocal) simulations."""

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.MOM_GLOBAL,
            title="Flux Profile (nonlocal)",
            help_text="Plot radial profiles of particle and heat fluxes",
            ext_vars=[
                ExternalVar(
                    "xind",
                    "indices of x grid points (default: all)",
                    "0",
                ),
                ExternalVar(
                    "norm_projection",
                    "use normalised contravariant radial unit vector",
                    "0",
                ),
            ],
        )

    # -----------------------------------------------------------------------
    def init(self) -> None:
        par = self.state.par
        series = self.state.series
        geom = series.geom

        # --- external variables ---
        xind_raw = self.ext_vars.get("xind", 0)
        if isinstance(xind_raw, int) and xind_raw == 0:
            xind = np.arange(par.nx0)
        else:
            xind = np.array(_parse_int_list(xind_raw))

        norm_proj = int(self.ext_vars.get("norm_projection", 0))

        # --- x grid ---
        if par.x_local or par.lilo:
            xgrid = -series.lx / 2.0 + xind * series.dx
        else:
            xgrid = par.x0 + (-series.lx / 2.0 + xind * series.dx) * par.rhostar

        nf = par.n_fields
        with_em = nf > 1 and par.beta > 1e-5

        # --- flux channels & requested variables ---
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

        # --- projection factor ---
        proj_fac: Any = 1.0
        if norm_proj and geom is not None and geom.gxx is not None:
            sg = np.sqrt(geom.gxx)
            if par.x_local:
                proj_fac = 1.0 / sg[np.newaxis, np.newaxis, :]
            else:
                proj_fac = 1.0 / sg[:, np.newaxis, :]

        if geom is not None:
            cxy = geom.C_xy if geom.C_xy != 0 else 1.0
            if par.x_local:
                proj_fac = proj_fac * (1.0 / cxy)
            else:
                if isinstance(cxy, np.ndarray):
                    proj_fac = proj_fac * (1.0 / cxy[:, np.newaxis, np.newaxis])
                else:
                    proj_fac = proj_fac * (1.0 / cxy)

        # --- Jacobian weighting ---
        if geom is not None and geom.jacobian is not None:
            jac_fac = geom.jacobian.copy().astype(float)
            if par.x_local:
                s = np.sum(jac_fac)
                jac_fac = jac_fac / s if s != 0 else jac_fac
            else:
                rs = np.sum(jac_fac, axis=1, keepdims=True)
                rs = np.where(rs == 0, 1.0, rs)
                jac_fac /= rs
        else:
            nz = par.nz0 if par.nz0 > 0 else 1
            jac_fac = np.ones(nz) / nz

        # --- flux surface area ---
        # NOTE: IDL original multiplied by n_pol here, but the flux surface
        # area should not depend on n_pol (the number of poloidal turns in
        # the parallel domain).
        area: Any = (2.0 * np.pi) ** 2
        if geom is not None and geom.jacobian is not None:
            if par.x_local:
                if norm_proj and geom.gxx is not None:
                    area *= np.sum(geom.jacobian * np.sqrt(geom.gxx)) / par.nz0
                else:
                    area *= np.sum(geom.jacobian) / par.nz0
            else:
                if norm_proj and geom.gxx is not None:
                    area = (
                        area
                        * np.sum(geom.jacobian * np.sqrt(geom.gxx), axis=1)
                        / par.nz0
                    )
                else:
                    area = area * np.sum(geom.jacobian, axis=1) / par.nz0
            cy = abs(geom.C_y) if hasattr(geom, "C_y") else 1.0
            area = area * cy

        kyind = series.ky if series.ky is not None else np.arange(par.nky0)

        self.internal_vars.update(
            {
                "xind": xind,
                "xgrid": xgrid,
                "kyind": kyind,
                "norm_proj": norm_proj,
                "n_fluxes": n_fluxes,
                "with_em": with_em,
                "k_mult": 0,
                "proj_fac": proj_fac,
                "jac_fac": jac_fac,
                "area": area,
                "avprofx_avg": TimeAverage(),
                "avspecty_avg": TimeAverage(),
            }
        )

        fft_format(self.state, sxky=vars_)

    # -----------------------------------------------------------------------
    def loop(self) -> None:
        state = self.state
        par = state.par
        series = state.series
        mom = state.mom_struct
        if mom is None:
            return

        i = self.internal_vars
        xind = i["xind"]
        n_xi = len(xind)
        nf = par.n_fields
        nky0 = par.nky0
        with_em = i["with_em"]
        n_fluxes = i["n_fluxes"]
        pf = i["proj_fac"]
        jf = i["jac_fac"]
        n_spec = state.n_spec_sel
        spec_sel = state.spec_select or list(range(par.n_spec))
        n_notrap = 2 + 2 * int(with_em)

        avprofx = np.zeros((n_xi, n_fluxes, n_spec))
        avspecty = np.zeros((nky0, n_fluxes, n_spec))

        ky_3d = (
            series.ky[np.newaxis, :, np.newaxis]
            if series.ky is not None
            else np.zeros((1, nky0, 1))
        )

        # ve_x = -i ky phi / Bref * proj_fac
        phi = mom.sxky.get((0, 0))
        if phi is None:
            return
        Bref = series.Bref if series.Bref != 0 else 1.0
        ve_x = -1j * ky_3d * phi / Bref * pf

        # B_x = i ky Apar / Bref * proj_fac
        B_x = None
        if with_em:
            apar = mom.sxky.get((0, 1))
            if apar is not None:
                B_x = 1j * ky_3d * apar / Bref * pf

        for isp in range(n_spec):
            sp = spec_sel[isp] if isp < len(spec_sel) else isp
            species = state.species[sp] if sp < len(state.species) else None
            if species is None:
                continue

            profx = np.zeros((n_xi, n_fluxes))
            specy = np.zeros((nky0, n_fluxes))

            for j in range(par.n_moms // 6):
                jm = nf + 6 * j
                fo = n_notrap * j

                n1 = mom.sxky.get((isp, jm))
                Tp = mom.sxky.get((isp, jm + 1))
                Tpp = mom.sxky.get((isp, jm + 2))
                qp = mom.sxky.get((isp, jm + 3))
                qpp = mom.sxky.get((isp, jm + 4))
                up = mom.sxky.get((isp, jm + 5))

                # Gamma_es = <n ve_x> dens
                if n1 is not None:
                    profx[:, fo] = (
                        _calc_x_prof(n1, ve_x, xind, jf, nky0, par.x_local)
                        * species.dens
                    )
                    specy[:, fo] = (
                        _calc_y_spect(n1, ve_x, xind, jf, nky0, par.x_local)
                        * species.dens
                    )

                # Q_es = <(0.5*Tpar + Tperp)/nref + 1.5*n/(Tref*Qref)) ve_x>
                #        * dens * temp
                if n1 is not None and Tp is not None and Tpp is not None:
                    if par.x_local:
                        v1 = (0.5 * Tp + Tpp) / series.nref + 1.5 * n1 / (
                            series.Tref * series.Qref
                        )
                    else:
                        pd = (
                            species.prof_dens
                            if species.prof_dens is not None
                            else np.full(par.nx0, species.dens)
                        )
                        pt = (
                            species.prof_temp
                            if species.prof_temp is not None
                            else np.full(par.nx0, species.temp)
                        )
                        v1 = np.empty_like(Tp)
                        for ix in range(par.nkx0):
                            v1[ix] = (0.5 * Tp[ix] + Tpp[ix]) * pd[
                                ix
                            ] / series.nref + 1.5 * n1[ix] * pt[ix] / (
                                series.Tref * series.Qref
                            )

                    profx[:, fo + 1] = (
                        _calc_x_prof(v1, ve_x, xind, jf, nky0, par.x_local)
                        * species.dens
                        * species.temp
                    )
                    specy[:, fo + 1] = (
                        _calc_y_spect(v1, ve_x, xind, jf, nky0, par.x_local)
                        * species.dens
                        * species.temp
                    )

                if with_em and B_x is not None:
                    # Gamma_em = <upar B_x> dens
                    if up is not None:
                        if par.x_local:
                            v1_em = up
                        else:
                            pd = (
                                species.prof_dens
                                if species.prof_dens is not None
                                else np.full(par.nx0, species.dens)
                            )
                            v1_em = np.empty_like(up)
                            for ix in range(par.nkx0):
                                v1_em[ix] = up[ix] * pd[ix]

                        specy[:, fo + 2] = (
                            _calc_y_spect(v1_em, B_x, xind, jf, nky0, par.x_local)
                            * species.dens
                        )
                        profx[:, fo + 2] = (
                            _calc_x_prof(v1_em, B_x, xind, jf, nky0, par.x_local)
                            * species.dens
                        )

                    # Q_em = <(qpar+qperp) B_x> dens temp
                    if qp is not None and qpp is not None:
                        specy[:, fo + 3] = (
                            _calc_y_spect(qp + qpp, B_x, xind, jf, nky0, par.x_local)
                            * species.dens
                            * species.temp
                        )
                        profx[:, fo + 3] = (
                            _calc_x_prof(qp + qpp, B_x, xind, jf, nky0, par.x_local)
                            * species.dens
                            * species.temp
                        )

            avprofx[:, :, isp] = profx
            avspecty[:, :, isp] = specy

            # Print loop diagnostics
            print("--- fluxprof ---")
            G_es = Q_es = G_em = Q_em = 0.0
            for j in range(par.n_moms // 6):
                G_es += np.sum(specy[:, n_notrap * j])
                Q_es += np.sum(specy[:, n_notrap * j + 1])
                if with_em:
                    G_em += np.sum(specy[:, n_notrap * j + 2])
                    Q_em += np.sum(specy[:, n_notrap * j + 3])
            print(species.name)
            print(f"G_es = {G_es:12.4e}  {np.sum(profx[:, 0]) / par.nx0:12.4e}")
            print(f"Q_es = {Q_es:12.4e}  {np.sum(profx[:, 1]) / par.nx0:12.4e}")
            if with_em:
                print(f"G_em = {G_em:12.4e}  {np.sum(profx[:, 2]) / par.nx0:12.4e}")
                print(f"Q_em = {Q_em:12.4e}  {np.sum(profx[:, 3]) / par.nx0:12.4e}")

        i["avprofx_avg"].add(state.mom_time, avprofx)
        i["avspecty_avg"].add(state.mom_time, avspecty)

    # -----------------------------------------------------------------------
    def output(self) -> None:
        state = self.state
        par = state.par
        i = self.internal_vars

        avg_px: TimeAverage = i["avprofx_avg"]
        avg_sy: TimeAverage = i["avspecty_avg"]

        if avg_px.n_steps < 1:
            print("fluxprof: no data collected")
            return

        xind = i["xind"]
        xgrid = i["xgrid"]
        kyind = i["kyind"]
        norm_proj = i["norm_proj"]
        n_fluxes = i["n_fluxes"]
        with_em = i["with_em"]
        k_mult = i["k_mult"]
        area = i["area"]
        n_xi = len(xind)
        n_notrap = 2 + 2 * int(with_em)

        proj_str = "A" if norm_proj else "dVdx"

        # gyroBohm reference values
        mref = par.mref if par.mref > 0 else 1.0
        Lref = par.Lref if par.Lref > 0 else 1.0
        Bref = par.Bref if par.Bref > 0 else 1.0
        v_ref = math.sqrt(par.Tref * par.Qref / mref)
        rho_ref = math.sqrt(mref * par.Tref / par.Qref) / Bref
        D_gb = v_ref * rho_ref**2 / Lref
        Q_gb = D_gb * par.nref * par.Tref * par.Qref / Lref

        # Time average or time-resolved
        if state.res_steps:
            times, profx_all = avg_px.get_time_series()
            _, specty_all = avg_sy.get_time_series()
            n_frames = len(times)
        else:
            profx_all = avg_px.get_average()[np.newaxis, ...]
            specty_all = avg_sy.get_average()[np.newaxis, ...]
            n_frames = 1
            times = None

        # Variable names
        var_names_fancy = [""] * n_notrap
        var_names_plain = [""] * n_notrap
        var_names_fancy[0] = r"$\Gamma_\mathrm{es}$"
        var_names_fancy[1] = r"$Q_\mathrm{es}$"
        var_names_plain[0] = "G_es"
        var_names_plain[1] = "Q_es"
        if with_em:
            var_names_fancy[2] = r"$\Gamma_\mathrm{em}$"
            var_names_fancy[3] = r"$Q_\mathrm{em}$"
            var_names_plain[2] = "G_em"
            var_names_plain[3] = "Q_em"

        # Header for data files
        n_blocks = par.n_moms // 6 if par.n_moms >= 6 else 1
        header: list[str] = []
        for j in range(n_blocks):
            if n_blocks == 1:
                suffix = ""
            elif j == 0:
                suffix = ",p"
            elif j == n_blocks - 1:
                suffix = ",flr"
            else:
                suffix = f",t{n_blocks - 2 - j}"
            for v in range(n_notrap):
                header.append(var_names_plain[v] + suffix)

        rho_str = get_var_string(state, 0, rhostr=True)

        # Area selection helper
        if isinstance(area, np.ndarray) and area.ndim == 1:
            area_sel = area[xind]
        else:
            area_sel = area

        spec_sel = state.spec_select or list(range(par.n_spec))
        n_spec = state.n_spec_sel

        import matplotlib.pyplot as plt

        for isp in range(n_spec):
            sp = spec_sel[isp] if isp < len(spec_sel) else isp
            species = state.species[sp] if sp < len(state.species) else None
            sp_name = species.name if species is not None else f"sp{sp}"

            # Collect all figures across frames for multi-page PS/PDF
            all_species_figs: list = []

            for t in range(n_frames):
                avprofx = profx_all[t, :, :, isp]  # (n_xi, n_fluxes)
                avspecty = specty_all[t, :, :, isp]  # (nky0, n_fluxes)

                if state.res_steps and times is not None:
                    tl = (
                        f"t={rm0es(times[t])} "
                        + get_var_string(state, 1, time=True, ounit=True)
                        + f", {sp_name}"
                    )
                else:
                    tl = (
                        f"t={rm0es(state.start_t)}-{rm0es(state.end_t)} "
                        + get_var_string(state, 1, time=True, ounit=True)
                        + f", {avg_px.n_steps} steps, {sp_name}"
                    )

                figs: list[tuple[Any, str]] = []

                if n_fluxes == n_notrap:
                    self._output_simple(
                        avprofx,
                        avspecty,
                        xgrid,
                        kyind,
                        area_sel,
                        var_names_fancy,
                        rho_str,
                        tl,
                        k_mult,
                        proj_str,
                        Q_gb,
                        with_em,
                        n_xi,
                        sp_name,
                        figs,
                    )
                else:
                    self._output_decomposed(
                        avprofx,
                        avspecty,
                        xgrid,
                        kyind,
                        area_sel,
                        var_names_fancy,
                        var_names_plain,
                        rho_str,
                        tl,
                        k_mult,
                        proj_str,
                        Q_gb,
                        with_em,
                        n_notrap,
                        n_blocks,
                        n_xi,
                        sp_name,
                        figs,
                    )

                # Save PNGs per-frame (with frame_nr for time-resolved)
                fr = t if n_frames > 1 else None
                if state.out_format[2]:
                    for fig, suffix in figs:
                        save_figure(
                            state,
                            fig,
                            "fluxprof",
                            species=[sp],
                            suffix=suffix,
                            fmt="png",
                            frame_nr=fr,
                        )

                # Collect figures for PS/PDF (deferred until after frame loop)
                all_species_figs.extend([fig for fig, _ in figs])

                # --- data output ---
                # SI heat flux for data file
                avprofx_A = avprofx * (
                    area_sel[:, np.newaxis]
                    if isinstance(area_sel, np.ndarray) and area_sel.ndim == 1
                    else area_sel
                )
                si_hf = avprofx_A[:, 1].copy()
                if with_em and avprofx_A.shape[1] > 3:
                    si_hf += avprofx_A[:, 3]
                si_hf *= Q_gb * par.Lref**2 * 1e-6

                frame_time = times[t] if times is not None else None
                append = t > 0

                if dat_output_enabled(state):
                    dat_x = np.column_stack([xgrid, avprofx, si_hf])
                    write_dat(
                        state,
                        "fluxprof",
                        dat_x,
                        species=[sp],
                        header=["x/a"] + header + [f"Q*{proj_str}/MW"],
                        append=append,
                        time=frame_time,
                    )
                    dat_ky = np.column_stack([kyind, avspecty])
                    write_dat(
                        state,
                        "fluxprof",
                        dat_ky,
                        species=[sp],
                        header=["ky"] + header,
                        append=True,
                    )

                if state.out_format[1]:
                    dat_x = np.column_stack([xgrid, avprofx, si_hf])
                    write_h5(
                        state,
                        "fluxprof",
                        dat_x,
                        species=[sp],
                        header=["x/a"] + header + [f"Q*{proj_str}/MW"],
                        append=append,
                        time=frame_time,
                    )
                    dat_ky = np.column_stack([kyind, avspecty])
                    write_h5(
                        state,
                        "fluxprof",
                        dat_ky,
                        species=[sp],
                        header=["ky"] + header,
                        append=True,
                    )

            # --- After frame loop: save all figures to PS/PDF ---
            if state.out_format[3] and all_species_figs:
                ps_path = save_multipage_ps(
                    state, all_species_figs, "fluxprof", species=[sp]
                )
                if ps_path:
                    state.series.recent_ps = [ps_path]
                save_multipage_pdf(state, all_species_figs, "fluxprof", species=[sp])

            for fig in all_species_figs:
                plt.close(fig)

    # -----------------------------------------------------------------------
    # Output sub-routines
    # -----------------------------------------------------------------------

    def _output_simple(
        self,
        avprofx: np.ndarray,
        avspecty: np.ndarray,
        xgrid: np.ndarray,
        kyind: np.ndarray,
        area_sel: Any,
        var_names: list[str],
        rho_str: str,
        timeline: str,
        k_mult: int,
        proj_str: str,
        Q_gb: float,
        with_em: bool,
        n_xi: int,
        sp_name: str,
        figs: list[tuple[Any, str]],
    ) -> None:
        """Output for simple case (no trapped/passing decomposition)."""
        par = self.state.par

        # ky spectra
        fig = _fluxprof_plot(
            kyind,
            avspecty,
            f"$k_y$ {rho_str}",
            var_names,
            timeline,
            plot_type=2,
            k_mult=k_mult,
        )
        figs.append((fig, "_ky"))

        # x profile
        fig = _fluxprof_plot(
            xgrid,
            avprofx,
            "x/a",
            var_names,
            timeline,
            plot_type=1,
            k_mult=k_mult,
        )
        figs.append((fig, "_x"))

        # Flux * area
        avprofx_A = avprofx * (
            area_sel[:, np.newaxis]
            if isinstance(area_sel, np.ndarray) and area_sel.ndim == 1
            else area_sel
        )
        fig = _fluxprof_plot(
            xgrid,
            avprofx_A,
            "x/a",
            var_names,
            timeline,
            plot_type=1,
            titleline=f"Flux * {proj_str}",
            k_mult=k_mult,
        )
        figs.append((fig, "_xA"))

        # SI heat flux in MW
        si_hf = avprofx_A[:, 1].copy()
        if with_em and avprofx_A.shape[1] > 3:
            si_hf += avprofx_A[:, 3]
        si_hf *= Q_gb * par.Lref**2 * 1e-6

        fig = _fluxprof_plot(
            xgrid,
            si_hf,
            "x/a",
            [r"$Q_\mathrm{tot}$"],
            timeline,
            plot_type=1,
            titleline=f"Heat flux * {proj_str} in MW",
            no_legend=True,
        )
        figs.append((fig, "_xMW"))

        # Print x-averaged quantities
        q_tot_xavg = np.sum(avprofx[:, 1]) / n_xi
        if with_em and avprofx.shape[1] > 3:
            q_tot_xavg += np.sum(avprofx[:, 3]) / n_xi
        print(
            f"Q{sp_name}, avgd in x = "
            f"[{rm0es(xgrid[0], prec=2)},{rm0es(xgrid[-1], prec=2)}]: "
            f"{rm0es(q_tot_xavg)} Q_gb"
        )
        print(
            f"Q{sp_name}*{proj_str} avgd in x = "
            f"[{rm0es(xgrid[0], prec=2)},{rm0es(xgrid[-1], prec=2)}]: "
            f"{rm0es(np.sum(si_hf) / n_xi)} MW"
        )

    def _output_decomposed(
        self,
        avprofx: np.ndarray,
        avspecty: np.ndarray,
        xgrid: np.ndarray,
        kyind: np.ndarray,
        area_sel: Any,
        var_names_fancy: list[str],
        var_names_plain: list[str],
        rho_str: str,
        timeline: str,
        k_mult: int,
        proj_str: str,
        Q_gb: float,
        with_em: bool,
        n_notrap: int,
        n_blocks: int,
        n_xi: int,
        sp_name: str,
        figs: list[tuple[Any, str]],
    ) -> None:
        """Output with trapped/passing/FLR decomposition."""
        par = self.state.par
        nky0 = par.nky0

        print(f"flux: transport fractions ({sp_name})")

        for v in range(n_notrap):
            n_decomp = 1 + n_blocks
            vnames = [""] * n_decomp
            data_y = np.zeros((nky0, n_decomp))
            data_x = np.zeros((n_xi, n_decomp))

            vnames[0] = var_names_fancy[v]
            vnames[1] = var_names_fancy[v] + ",pass"

            # Total (sum over all blocks)
            for j in range(n_blocks):
                data_y[:, 0] += avspecty[:, j * n_notrap + v]
                data_x[:, 0] += avprofx[:, j * n_notrap + v]

            # Passing
            data_y[:, 1] = avspecty[:, v]
            data_x[:, 1] = avprofx[:, v]

            total_y = np.sum(data_y[:, 0])
            if total_y > 1e-16:
                print(
                    f"{var_names_plain[v]},pass/"
                    f"{var_names_plain[v]},total = "
                    f"{rm0es(np.sum(data_y[:, 1]) / total_y)}"
                )

            # Trapped levels
            for j in range(1, n_blocks - 1):
                vnames[j + 1] = var_names_fancy[v] + f",trp{n_blocks - 2 - j}"
                data_y[:, j + 1] = avspecty[:, j * n_notrap + v]
                data_x[:, j + 1] = avprofx[:, j * n_notrap + v]
                if total_y > 1e-16:
                    print(
                        f"{var_names_plain[v]},trp{n_blocks - 2 - j}/"
                        f"{var_names_plain[v]},total = "
                        f"{rm0es(np.sum(data_y[:, j + 1]) / total_y)}"
                    )

            # FLR
            vnames[n_blocks] = var_names_fancy[v] + ",flr"
            data_y[:, n_blocks] = avspecty[:, (n_blocks - 1) * n_notrap + v]
            data_x[:, n_blocks] = avprofx[:, (n_blocks - 1) * n_notrap + v]
            if total_y > 1e-16:
                print(
                    f"{var_names_plain[v]},flr/"
                    f"{var_names_plain[v]},total = "
                    f"{rm0es(np.sum(data_y[:, n_blocks]) / total_y)}"
                )

            # ky spectra plot
            fig = _fluxprof_plot(
                kyind,
                data_y,
                f"$k_y$ {rho_str}",
                vnames,
                timeline,
                plot_type=2,
                k_mult=k_mult,
            )
            figs.append((fig, f"_ky_{var_names_plain[v]}"))

            # x profile plot
            fig = _fluxprof_plot(
                xgrid,
                data_x,
                "x/a",
                vnames,
                timeline,
                plot_type=1,
                k_mult=k_mult,
            )
            figs.append((fig, f"_x_{var_names_plain[v]}"))

            # Flux * area
            data_x_A = data_x.copy()
            if isinstance(area_sel, np.ndarray) and area_sel.ndim == 1:
                data_x_A *= area_sel[:, np.newaxis]
            else:
                data_x_A *= area_sel

            fig = _fluxprof_plot(
                xgrid,
                data_x_A,
                "x/a",
                vnames,
                timeline,
                plot_type=1,
                titleline="Flux * total flux surface area",
                k_mult=k_mult,
            )
            figs.append((fig, f"_xA_{var_names_plain[v]}"))

            # MW
            fig = _fluxprof_plot(
                xgrid,
                data_x_A * Q_gb * par.Lref**2 * 1e-6,
                "x/a",
                vnames,
                timeline,
                plot_type=1,
                titleline="Flux * A in MW",
                k_mult=k_mult,
            )
            figs.append((fig, f"_xMW_{var_names_plain[v]}"))
