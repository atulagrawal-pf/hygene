"""Parallel flux profile diagnostic plugin.

Transpiled from IDL prog/fluxzprofile.pro (~319 lines).

Plots parallel (z) profiles of transport fluxes (particle, heat, and optionally
momentum), averaged over perpendicular coordinates and time. Includes electrostatic and
electromagnetic channels.
"""

from __future__ import annotations

import numpy as np
from hygene.gene_reader.lib.mom_lib import fft_format
from hygene.gene_reader.output.device import save_all_figures, write_dat
from hygene.gene_reader.plugins.base import (
    DiagInfo,
    DiagnosticPlugin,
    DiagType,
    ExternalVar,
)


def _calc_zflux(var1: np.ndarray, var2: np.ndarray | None = None) -> np.ndarray:
    """Compute z-resolved flux: 2 * sum_kx sum_ky Re(conj(var1)*var2).

    Transpiled from IDL CalcZflux.

    Returns 1D array of shape (nz0,) as float32 to match IDL FLTARR precision.
    """
    if var2 is None:
        cross = var1
    else:
        cross = np.conj(var1) * var2
    # IDL TOTAL returns same precision as input; use float32 to match
    result = 2.0 * np.real(np.sum(np.sum(cross, axis=0), axis=0))
    return result.astype(np.float32)


class FluxzprofilePlugin(DiagnosticPlugin):
    """Parallel (z) flux profile diagnostic.

    Computes electrostatic and electromagnetic particle, heat, and optionally momentum
    flux profiles along z.
    """

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.MOM_UNI,
            title="Parallel flux profiles",
            help_text=(
                "Plots parallel (z) profiles of transport fluxes, "
                "averaged over the remaining spatial coordinates and time."
            ),
            ext_vars=[
                ExternalVar("momentum", "toggle momentum transport", "0"),
            ],
        )

    def init(self) -> None:
        par = self.state.par

        momentum = int(self.ext_vars.get("momentum", 0))

        if par.kx_center != 0:
            print(f"Skipping {self.name}: kx_center shifts not possible")
            self.selected = False
            return

        nf = par.n_fields
        with_em = nf > 1 and par.beta > 1e-5
        with_bpar = nf > 2 and par.beta > 1e-5 and par.n_moms > 6
        nm0 = 9 if with_bpar else 6

        if with_em:
            n_fluxes = (4 + 2 * momentum + 2 * int(with_bpar)) * (par.n_moms // nm0)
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

        self.internal_vars.update(
            {
                "with_em": with_em,
                "with_bpar": with_bpar,
                "nm0": nm0,
                "momentum": momentum,
                "n_fluxes": n_fluxes,
                "sumzprof_list": [],
                "time_list": [],
            }
        )

        fft_format(self.state, kxky=vars_)

    def loop(self) -> None:
        par = self.state.par
        series = self.state.series
        geom = series.geom
        mom = self.state.mom_struct
        if mom is None or geom is None:
            return

        i = self.internal_vars
        nf = par.n_fields
        nm0 = i["nm0"]
        n_fluxes = i["n_fluxes"]
        with_em = i["with_em"]
        with_bpar = i["with_bpar"]
        momentum = i["momentum"]
        n_spec = self.state.n_spec_sel
        spec_select = self.state.spec_select or list(range(par.n_spec))

        nky0 = par.nky0
        nz0 = par.nz0

        # Projection factor: 1/sqrt(gxx)
        gxx = geom.gxx if geom.gxx is not None else np.ones(nz0)
        if par.x_local:
            sqrtgxx_inv = 1.0 / np.sqrt(gxx)[np.newaxis, np.newaxis, :]
        else:
            sqrtgxx_inv = 1.0 / np.sqrt(gxx)[:, np.newaxis, :]

        ky_3d = (
            series.ky[np.newaxis, :, np.newaxis]
            if series.ky is not None
            else np.zeros((1, nky0, 1))
        )

        # ve_x = -i * ky * phi / sqrt(gxx)
        phi = mom.kxky.get((0, 0))
        if phi is None:
            return

        C_xy_fac = (
            -1.0
            if par.x_local
            else (
                -1.0 / geom.C_xy if hasattr(geom, "C_xy") and geom.C_xy != 0 else -1.0
            )
        )

        ve_x = 1j * C_xy_fac * ky_3d * phi * sqrtgxx_inv

        # B_x = i * ky * Apar / sqrt(gxx)
        B_x = None
        if with_em:
            apar = mom.kxky.get((0, 1))
            if apar is not None:
                C_xy_em = (
                    1.0
                    if par.x_local
                    else (
                        1.0 / geom.C_xy
                        if hasattr(geom, "C_xy") and geom.C_xy != 0
                        else 1.0
                    )
                )
                B_x = 1j * C_xy_em * ky_3d * apar * sqrtgxx_inv

        # dBpar_dy / B0
        dBpar_dy = None
        if with_bpar:
            bpar = mom.kxky.get((0, 2))
            if bpar is not None and geom.Bfield is not None:
                dBpar_dy = (
                    1j
                    * ky_3d
                    / series.Bref
                    * bpar
                    * sqrtgxx_inv
                    / geom.Bfield[np.newaxis, np.newaxis, :]
                )

        sumzprof = np.zeros((nz0, n_fluxes, n_spec), dtype=np.float32)

        for isp in range(n_spec):
            sp = spec_select[isp] if isp < len(spec_select) else isp
            species = self.state.species[sp] if sp < len(self.state.species) else None
            if species is None:
                continue

            n_notrap = (
                2 + 2 * (int(with_em) + int(with_bpar)) + (1 + int(with_em)) * momentum
            )

            for j in range(par.n_moms // nm0):
                jmod = nf + nm0 * j
                off = n_notrap * j

                n1 = mom.kxky.get((isp, jmod))
                Tpar1 = mom.kxky.get((isp, jmod + 1))
                Tperp1 = mom.kxky.get((isp, jmod + 2))
                qpar1 = mom.kxky.get((isp, jmod + 3))
                qperp1 = mom.kxky.get((isp, jmod + 4))
                upar1 = mom.kxky.get((isp, jmod + 5))

                # Gamma_es = <n * ve_x>
                if n1 is not None:
                    sumzprof[:, off + 0, isp] = _calc_zflux(n1, ve_x) * species.dens

                # Q_es = <(0.5*Tpar + Tperp + 1.5*n) * ve_x>
                if n1 is not None and Tpar1 is not None and Tperp1 is not None:
                    q_content = (
                        0.5 * Tpar1 / series.nref
                        + Tperp1 / series.nref
                        + 1.5 * n1 / series.Tref
                    )
                    sumzprof[:, off + 1, isp] = (
                        _calc_zflux(q_content, ve_x) * species.dens * species.temp
                    )

                # P_es = <upar * ve_x>
                if momentum and upar1 is not None:
                    p_idx = off + 2 + 2 * int(with_em) + 2 * int(with_bpar)
                    sumzprof[:, p_idx, isp] = (
                        _calc_zflux(upar1, ve_x) * species.dens * species.mass
                    )

                if with_em and B_x is not None:
                    if not with_bpar:
                        # Gamma_em = <upar * B_x>
                        if upar1 is not None:
                            sumzprof[:, off + 2, isp] = (
                                _calc_zflux(upar1, B_x) * species.dens
                            )
                        # Q_em = <(qpar + qperp) * B_x>
                        if qpar1 is not None and qperp1 is not None:
                            sumzprof[:, off + 3, isp] = (
                                _calc_zflux(qpar1 + qperp1, B_x)
                                * species.dens
                                * species.temp
                            )
                    else:
                        densI1 = mom.kxky.get((isp, jmod + 6))
                        TparI1 = mom.kxky.get((isp, jmod + 7))
                        TperpI1 = mom.kxky.get((isp, jmod + 8))

                        # Gamma_em contributions
                        if upar1 is not None:
                            sumzprof[:, off + 2, isp] = _calc_zflux(
                                np.conj(upar1) * B_x * species.dens
                            )
                        if densI1 is not None and dBpar_dy is not None:
                            sumzprof[:, off + 4, isp] = _calc_zflux(
                                -np.conj(densI1)
                                * dBpar_dy
                                * (species.temp * species.dens / species.charge)
                            )
                        # Q_em contributions
                        if qpar1 is not None and qperp1 is not None:
                            sumzprof[:, off + 3, isp] = _calc_zflux(
                                np.conj(qpar1 + qperp1)
                                * B_x
                                * (species.dens * species.temp)
                            )
                        if (
                            TparI1 is not None
                            and TperpI1 is not None
                            and dBpar_dy is not None
                        ):
                            sumzprof[:, off + 5, isp] = _calc_zflux(
                                -np.conj(TparI1 + TperpI1)
                                * dBpar_dy
                                * (species.temp**2 * species.dens / species.charge)
                            )

                    # P_em = <(Tpar*nref + n*Tref) * B_x>
                    if momentum and Tpar1 is not None and n1 is not None:
                        p_idx = off + 3 + 2 * int(with_em) + 2 * int(with_bpar)
                        sumzprof[:, p_idx, isp] = (
                            _calc_zflux(Tpar1 * series.nref + n1 * series.Tref, B_x)
                            * species.dens
                            * species.temp
                        )

        i["sumzprof_list"].append(sumzprof)
        i["time_list"].append(self.state.mom_time)

    def output(self) -> None:
        import matplotlib.pyplot as plt

        state = self.state
        par = state.par
        i = self.internal_vars

        n_steps = len(i["time_list"])
        if n_steps < 1:
            print(f"{self.name}: no data collected")
            return

        with_em = i["with_em"]
        with_bpar = i["with_bpar"]
        momentum = i["momentum"]
        nm0 = i["nm0"]
        n_fluxes = i["n_fluxes"]

        # Time-average
        szp_all = np.array(i["sumzprof_list"])
        sumzprof = np.mean(szp_all, axis=0)

        z_axis = (
            par.z
            if par.z is not None
            else np.linspace(-np.pi * par.n_pol, np.pi * par.n_pol, par.nz0)
        )

        n_notrap = (
            2 + 2 * (int(with_em) + int(with_bpar)) + (1 + int(with_em)) * momentum
        )

        # Flux labels
        var_names = [""] * n_notrap
        var_names[0] = r"$\Gamma_\mathrm{es}$"
        var_names[1] = r"$Q_\mathrm{es}$"
        if with_em:
            var_names[2] = r"$\Gamma_\mathrm{em}$"
            var_names[3] = r"$Q_\mathrm{em}$"
        if with_bpar:
            var_names[4] = r"$\Gamma_\mathrm{em,B_\parallel}$"
            var_names[5] = r"$Q_\mathrm{em,B_\parallel}$"
        if momentum:
            idx_p = 2 * (1 + int(with_em) + int(with_bpar))
            var_names[idx_p] = r"$\Pi_\mathrm{es}$"
            if with_em and idx_p + 1 < n_notrap:
                var_names[idx_p + 1] = r"$\Pi_\mathrm{em}$"

        colors = ["C0", "C1", "C2", "C3", "C4", "C5", "C6", "C7"]

        spec_select = state.spec_select or list(range(par.n_spec))

        for isp in range(state.n_spec_sel):
            sp = spec_select[isp] if isp < len(spec_select) else isp

            n_blocks = par.n_moms // nm0 if nm0 > 0 else 1
            species_figs = []

            if n_fluxes == n_notrap:
                # No trapdiag: single plot
                fig, ax = plt.subplots(1, 1, figsize=(8, 6))
                fprof = sumzprof[:, :n_notrap, isp]

                for v in range(n_notrap):
                    if var_names[v]:
                        ax.plot(
                            z_axis,
                            fprof[:, v],
                            color=colors[v % len(colors)],
                            label=var_names[v],
                        )

                ax.axhline(0, color="black", linewidth=0.5)
                ax.set_xlabel(r"$z / q_0 R$")
                ax.set_title("Fluxes")
                ax.legend(fontsize="small")
                fig.tight_layout()

                species_figs.append((fig, ""))
            else:
                # Decomposed plots: passing, trapped, total
                for block_name, block_range in [
                    ("pass", (0, n_notrap)),
                    ("trap", (n_notrap, 2 * n_notrap)),
                    ("total", None),
                ]:
                    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
                    if block_range is not None:
                        fprof = sumzprof[:, block_range[0] : block_range[1], isp]
                    else:
                        fprof = np.zeros((par.nz0, n_notrap))
                        for j in range(n_blocks):
                            fprof += sumzprof[:, j * n_notrap : (j + 1) * n_notrap, isp]

                    for v in range(n_notrap):
                        if var_names[v]:
                            ax.plot(
                                z_axis,
                                fprof[:, v],
                                color=colors[v % len(colors)],
                                label=f"{var_names[v]},{block_name}",
                            )

                    ax.axhline(0, color="black", linewidth=0.5)
                    ax.set_xlabel(r"$z / q_0 R$")
                    ax.set_title(f"Fluxes ({block_name})")
                    ax.legend(fontsize="small")
                    fig.tight_layout()

                    species_figs.append((fig, f"_{block_name}"))

            save_all_figures(state, species_figs, self.name, species=[sp])

            # Data output
            dat = np.column_stack([z_axis, sumzprof[:, :, isp]])
            plain_names = ["z"] + [f"flux_{j}" for j in range(n_fluxes)]
            write_dat(
                state,
                self.name,
                dat,
                species=[sp],
                header=plain_names,
            )
