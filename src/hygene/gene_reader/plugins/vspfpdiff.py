"""Fast particle diffusivity diagnostic plugin.

Transpiled from IDL prog/vspfpdiff.pro (~297 lines).

Computes the energy-dependent diffusion coefficient from velocity space transport fluxes
at fixed pitch angles. Useful for analyzing fast particle transport scalings with energy
E.
"""

from __future__ import annotations

from typing import Any

import numpy as np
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


def _parse_float_list(value: Any, default: list[float] | None = None) -> list[float]:
    """Parse external variable into a list of floats."""
    if value is None or value == "":
        return default if default is not None else []
    if isinstance(value, (list, np.ndarray)):
        return [float(v) for v in value]
    if isinstance(value, str):
        parts = value.replace("[", "").replace("]", "").split(",")
        result = []
        for v in parts:
            v = v.strip()
            if v:
                result.append(float(v))
        return result if result else (default if default is not None else [])
    return [float(value)]


class VspfpdiffPlugin(DiagnosticPlugin):
    """Fast particle diffusivity diagnostic.

    Computes the energy-dependent diffusion coefficient D(E) at fixed pitch angles eta =
    v_parallel / v_total. The diagnostic transforms from (v_par, mu) to (E, eta)
    coordinates and normalizes by the inverse Maxwellian to extract the diffusivity.
    """

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.VSP,
            title="Fast particle diffusivity",
            help_text=(
                "Energy-dependent diffusivity D(E) at fixed pitch angles. "
                "Shows scalings with energy for ES and EM channels."
            ),
            ext_vars=[
                ExternalVar(
                    "zind",
                    "z indices for average; -1 for all",
                    "-1",
                ),
                ExternalVar(
                    "eta",
                    "pitch angles; default: [0.3, 0.9]",
                    "0.3,0.9",
                ),
                ExternalVar(
                    "plot_range",
                    "plot range [E_min,E_max,D_min,D_max]; -1 for auto",
                    "-1,-1,-1,-1",
                ),
                ExternalVar(
                    "posneg",
                    "separate +/- v_par contributions (0/1)",
                    "1",
                ),
            ],
        )

    def init(self) -> None:
        par = self.state.par
        series = self.state.series
        geom = series.geom

        zind_raw = self.ext_vars.get("zind", -1)
        zind = _parse_int_list(zind_raw, [-1])
        if zind and zind[0] == -1:
            zind = list(range(par.nz0))

        eta = _parse_float_list(self.ext_vars.get("eta", ""), [0.3, 0.9])
        plot_range = _parse_float_list(
            self.ext_vars.get("plot_range", ""), [-1, -1, -1, -1]
        )
        if len(plot_range) == 2:
            plot_range = plot_range + [-1, -1]
        elif len(plot_range) != 4:
            plot_range = [-1, -1, -1, -1]

        posneg_raw = self.ext_vars.get("posneg", 1)
        posneg = int(posneg_raw) if posneg_raw not in (None, "") else 1

        nz = len(zind)
        nv = par.nv0 // 2
        n_eta = len(eta)

        if geom is None or geom.Bfield is None:
            print(f"Skipping {self.name}: geometry data not available")
            self.selected = False
            return

        bfield = geom.Bfield
        if bfield.ndim > 1:
            bfield = bfield[:, 0]
        b_field = bfield[zind]

        dv = 2 * par.lv / (par.nv0 - 1.0)
        v_par = (np.arange(nv) + 0.5) * dv
        mu_weights, mu = get_mu_weights_and_knots(self.state)

        # Build interpolation arrays for (vpar, mu) -> (E, eta) transform
        # eta = vpar / sqrt(vpar^2 + mu*B)
        # E = vpar^2 / eta^2
        # mu = vpar^2 * (eta^-2 - 1) / B
        eta_arr = np.array(eta)
        mu_mod = np.zeros((nz, nv, n_eta))
        for z in range(nz):
            for iv in range(nv):
                for ie in range(n_eta):
                    mu_mod[z, iv, ie] = (
                        v_par[iv] ** 2 * (eta_arr[ie] ** (-2) - 1) / b_field[z]
                    )

        # Find interpolation indices
        mu_ind_lo = np.clip(np.searchsorted(mu, mu_mod) - 1, 0, par.nw0 - 2)
        mu_ind_hi = mu_ind_lo + 1
        dmu_inv = 1.0 / np.maximum(mu[mu_ind_hi] - mu[mu_ind_lo], 1e-30)
        dmu_lo = (mu_mod - mu[mu_ind_lo]) * dmu_inv
        dmu_hi = (mu[mu_ind_hi] - mu_mod) * dmu_inv

        # Inverse Maxwellian for normalization
        f_maxwell_inv = np.zeros((nz, nv, par.nw0, 2))
        vpar_sqd = v_par**2
        for w in range(par.nw0):
            for z in range(nz):
                f_maxwell_inv[z, :, w, 0] = np.exp(vpar_sqd + mu[w] * b_field[z])
                f_maxwell_inv[z, :, w, 1] = f_maxwell_inv[z, :, w, 0]

        f_maxwell_inv *= 0.5 * (1 + posneg) * np.pi**1.5

        # Add d3v factor
        dv_arr = np.full(nv, par.lv / (nv - 1.0))
        # Boundary corrections (from GENE integration scheme)
        if nv >= 4:
            dv_arr[nv - 4 : nv] *= np.array([49, 43, 59, 17]) / 48.0

        for z in range(nz):
            for w in range(par.nw0):
                d3v_inv = 1.0 / (mu_weights[w] * dv_arr * np.pi * b_field[z])
                f_maxwell_inv[z, :, w, :] *= d3v_inv[:, np.newaxis]

        self.internal_vars.update(
            {
                "zind": zind,
                "nz": nz,
                "nv": nv,
                "plot_range": plot_range,
                "posneg": posneg,
                "eta": eta_arr,
                "n_eta": n_eta,
                "v_par": v_par,
                "mu": mu,
                "b_field": b_field,
                "mu_ind_lo": mu_ind_lo,
                "mu_ind_hi": mu_ind_hi,
                "dmu_lo": dmu_lo,
                "dmu_hi": dmu_hi,
                "f_maxwell_inv": f_maxwell_inv,
                "vdat_list": [],
                "vneg_list": [],
                "time_list": [],
            }
        )

    def loop(self) -> None:
        par = self.state.par
        vsp = self.state.vsp
        if vsp is None:
            return

        i = self.internal_vars
        nv = i["nv"]
        zind = i["zind"]
        posneg = i["posneg"]

        # vsp shape: (nz0, nv0, nw0, n_spec, 5)
        # Extract ES (0) and EM (1) flux components
        # Positive v_par: indices nv to nv0-1
        # Negative v_par: indices nv-1 to 0 (reversed)

        vdat = vsp[np.ix_(zind, np.arange(nv, par.nv0), range(par.nw0))][:, :, :, :, :2]

        if posneg:
            vneg = vsp[np.ix_(zind, np.arange(nv - 1, -1, -1), range(par.nw0))][
                :, :, :, :, :2
            ]
            i["vneg_list"].append(vneg.copy())
        else:
            # Average positive and negative
            vneg = vsp[np.ix_(zind, np.arange(nv - 1, -1, -1), range(par.nw0))][
                :, :, :, :, :2
            ]
            vdat = vdat + vneg

        i["vdat_list"].append(vdat.copy())
        i["time_list"].append(self.state.vsp_time)

    def output(self) -> None:
        import matplotlib.pyplot as plt

        state = self.state
        par = state.par
        i = self.internal_vars

        n_steps = len(i["time_list"])
        if n_steps < 1:
            print(f"{self.name}: no data collected")
            return

        nz = i["nz"]
        nv = i["nv"]
        n_eta = i["n_eta"]
        eta = i["eta"]
        v_par = i["v_par"]
        i["mu"]
        i["b_field"]
        plot_range = i["plot_range"]
        posneg = i["posneg"]
        f_maxwell_inv = i["f_maxwell_inv"]
        mu_ind_lo = i["mu_ind_lo"]
        mu_ind_hi = i["mu_ind_hi"]
        dmu_lo = i["dmu_lo"]
        dmu_hi = i["dmu_hi"]

        # Time-average data
        vsp_data = np.mean(np.array(i["vdat_list"]), axis=0)
        if posneg and i["vneg_list"]:
            np.mean(np.array(i["vneg_list"]), axis=0)

        geom = state.series.geom
        _gxx_raw = (
            geom.gxx if geom is not None and geom.gxx is not None else np.ones(par.nz0)
        )
        gxx: np.ndarray = _gxx_raw
        if gxx.ndim > 1:
            gxx = gxx[:, 0]
        gxx_inv = 1.0 / gxx[i["zind"]]
        gxx_inv[:, np.newaxis, np.newaxis]

        _jac_raw = (
            geom.jac_norm
            if geom is not None and geom.jac_norm is not None
            else np.ones(par.nz0)
        )
        jac_norm: np.ndarray = _jac_raw
        if jac_norm.ndim > 1:
            jac_norm = jac_norm[:, 0]
        jac = jac_norm[i["zind"]] / nz

        spec_select = state.spec_select or list(range(par.n_spec))

        for isp in range(state.n_spec_sel):
            sp = spec_select[isp] if isp < len(spec_select) else isp
            species = state.species[sp] if sp < len(state.species) else None
            sp_name = species.name if species else f"spec{sp}"
            omn_inv = 1.0 / species.omn if species and species.omn != 0 else 1.0
            temp = species.temp if species else 1.0

            fig, axes = plt.subplots(n_eta, 1, figsize=(8, 5 * n_eta), squeeze=False)

            diff_E_es: np.ndarray = np.zeros((nv,))
            diff_E_em: np.ndarray = np.zeros((nv,))
            for ip, eta_val in enumerate(eta):
                ax = axes[ip, 0]

                # Compute diffusivity in (E, eta) coordinates
                # D = Gamma * f_M^{-1} / omn
                diff_es = np.zeros((nz, nv, par.nw0))
                diff_em = np.zeros((nz, nv, par.nw0))

                diff_es[:, :, :] = (
                    omn_inv * f_maxwell_inv[:, :, :, 0] * vsp_data[:, :, :, isp, 0]
                )
                diff_em[:, :, :] = (
                    omn_inv * f_maxwell_inv[:, :, :, 1] * vsp_data[:, :, :, isp, 1]
                )

                # Interpolate to (E, eta) grid
                diff_E_es = np.zeros((nv,))
                diff_E_em = np.zeros((nv,))

                for iv in range(nv):
                    for z in range(nz):
                        lo = mu_ind_lo[z, iv, ip]
                        hi = mu_ind_hi[z, iv, ip]
                        d_lo = dmu_lo[z, iv, ip]
                        d_hi = dmu_hi[z, iv, ip]

                        val_es = d_hi * diff_es[z, iv, lo] + d_lo * diff_es[z, iv, hi]
                        val_em = d_hi * diff_em[z, iv, lo] + d_lo * diff_em[z, iv, hi]

                        diff_E_es[iv] += val_es * gxx_inv[z] * jac[z]
                        diff_E_em[iv] += val_em * gxx_inv[z] * jac[z]

                # Energy axis: E = vpar^2 / eta^2 * T
                E_tot = v_par**2 * temp / eta_val**2

                # Plot
                valid_es = np.abs(diff_E_es) > 0
                valid_em = np.abs(diff_E_em) > 0

                if np.any(valid_es):
                    ax.loglog(
                        E_tot[valid_es],
                        np.abs(diff_E_es[valid_es]),
                        "b-",
                        label=r"$D_\mathrm{es}$",
                    )
                    # Mark negative values
                    neg_es = diff_E_es < 0
                    if np.any(neg_es & valid_es):
                        ax.scatter(
                            E_tot[neg_es],
                            -diff_E_es[neg_es],
                            c="orange",
                            marker="d",
                            s=20,
                            label="D < 0",
                        )

                if np.any(valid_em):
                    ax.loglog(
                        E_tot[valid_em],
                        np.abs(diff_E_em[valid_em]),
                        "b--",
                        label=r"$D_\mathrm{em}$",
                    )
                    neg_em = diff_E_em < 0
                    if np.any(neg_em & valid_em):
                        ax.scatter(
                            E_tot[neg_em],
                            -diff_E_em[neg_em],
                            c="orange",
                            marker="d",
                            s=20,
                        )

                # Reference slopes
                if np.any(valid_es) or np.any(valid_em):
                    E_ref = E_tot[E_tot > 0]
                    if len(E_ref) > 0:
                        E_norm_inv = E_ref[0] / E_ref
                        D_max = max(
                            np.max(np.abs(diff_E_es[valid_es]))
                            if np.any(valid_es)
                            else 0,
                            np.max(np.abs(diff_E_em[valid_em]))
                            if np.any(valid_em)
                            else 0,
                        )
                        ax.loglog(
                            E_ref,
                            D_max * E_norm_inv,
                            "r:",
                            alpha=0.5,
                            label=r"$E^{-1}$",
                        )
                        ax.loglog(
                            E_ref,
                            D_max * E_norm_inv**1.5,
                            "g:",
                            alpha=0.5,
                            label=r"$E^{-3/2}$",
                        )
                        ax.loglog(
                            E_ref,
                            D_max * np.sqrt(E_norm_inv),
                            "m:",
                            alpha=0.5,
                            label=r"$E^{-1/2}$",
                        )

                ax.set_xlabel(r"$E / T_\mathrm{ref}$")
                ax.set_ylabel(r"$D(E)$")
                ax.set_title(rf"$D(\eta={eta_val:.2f})$ - {sp_name}")
                ax.legend(fontsize="small")

                if plot_range[0] > 0:
                    ax.set_xlim(left=plot_range[0])
                if plot_range[1] > 0:
                    ax.set_xlim(right=plot_range[1])
                if plot_range[2] > 0:
                    ax.set_ylim(bottom=plot_range[2])
                if plot_range[3] > 0:
                    ax.set_ylim(top=plot_range[3])

            fig.tight_layout()
            # Data output
            for ip, eta_val in enumerate(eta):
                E_tot = v_par**2 * temp / eta_val**2
                write_dat(
                    state,
                    self.name,
                    np.column_stack([E_tot, diff_E_es, diff_E_em]),
                    species=[sp],
                    header=["E/Tref", "D_es", "D_em"],
                    comment_lines=[f"eta = {eta_val}, species: {sp_name}"],
                    append=(ip > 0),
                )

            save_all_figures(state, fig, self.name, species=[sp])
