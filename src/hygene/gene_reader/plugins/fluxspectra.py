"""Flux spectra (ky/kx) diagnostic plugin.

Transpiled from IDL prog/fluxspectra.pro (604 lines).

Plots flux spectra in ky/kx space, averaged over the remaining coordinates and time.
Computes electrostatic and electromagnetic particle, heat, and momentum fluxes
decomposed by kx and ky wavenumber. Supports trapped/passing decomposition when
available.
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
# Spectrum reduction helpers
# ---------------------------------------------------------------------------


def _calc_x_spectrum(
    par: Any,
    var: np.ndarray,
    geom: Any,
    x_local: bool,
) -> np.ndarray:
    """Reduce 3D (kx, ky, z) cross-spectrum to 1D kx spectrum.

    Transpiled from IDL fluxspectra_CalcXspectrum. Sums over ky modes
    accounting for Hermitian symmetry, weights by Jacobian, and averages
    over z. Returns the real part (flux).

    Parameters
    ----------
    par : GeneParameters
    var : complex array shape (nkx0, nky0, nz0)
    geom : GeometryData with jac_norm
    x_local : True for flux-tube, False for global

    Returns
    -------
    1D real array of shape (nkx0//2+1,)
    """
    nkx0 = par.nkx0
    nkx0o2 = nkx0 // 2
    nky0 = par.nky0
    nz0 = par.nz0

    tempspecx = np.zeros((nkx0o2 + 1, nz0), dtype=complex)

    # kx = 0: ky=0 contributes once, ky>0 contributes twice
    tempspecx[0, :] = var[0, 0, :]
    if nky0 > 1:
        tempspecx[0, :] += 2.0 * np.sum(var[0, 1:nky0, :], axis=0)

    # Interior kx modes: combine +kx and -kx
    for x in range(1, nkx0o2):
        tempspecx[x, :] = 2.0 * var[x, 0, :]
        if nky0 > 1:
            tempspecx[x, :] += 2.0 * np.sum(
                var[x, 1:nky0, :] + var[nkx0 - x, 1:nky0, :], axis=0
            )

    # Nyquist kx mode
    tempspecx[nkx0o2, :] = var[nkx0o2, 0, :]
    if nky0 > 1:
        tempspecx[nkx0o2, :] += 2.0 * np.sum(var[nkx0o2, 1:nky0, :], axis=0)

    # Weight by Jacobian
    jac = geom.jac_norm
    if jac is not None:
        if x_local:
            # jac_norm shape (nz0,) -> broadcast over kx
            tempspecx *= jac[np.newaxis, :]
        else:
            # jac_norm shape (nx0, nz0), use first nkx0o2+1 rows
            tempspecx *= jac[: nkx0o2 + 1, :]

    # Average over z, return real part
    if nz0 > 1:
        return np.real(np.sum(tempspecx, axis=1)) / nz0
    return np.real(tempspecx[:, 0])


def _calc_y_spectrum(
    par: Any,
    var: np.ndarray,
    geom: Any,
    x_local: bool,
) -> np.ndarray:
    """Reduce 3D (kx, ky, z) cross-spectrum to 1D ky spectrum.

    Transpiled from IDL fluxspectra_CalcYspectrum.

    Returns
    -------
    1D real array of shape (nky0,)
    """
    nkx0 = par.nkx0
    nkx0o2 = nkx0 // 2
    nky0 = par.nky0
    nz0 = par.nz0

    tempspecy = np.zeros((nky0, nz0), dtype=complex)

    if x_local:
        # ky = 0: sum over all kx
        tempspecy[0, :] = var[0, 0, :] + var[nkx0o2, 0, :]
        if nkx0o2 > 1:
            tempspecy[0, :] += 2.0 * np.sum(var[1:nkx0o2, 0, :], axis=0)

        # ky > 0: sum over all kx with factor 2
        if nky0 > 1:
            tempspecy[1:nky0, :] = 2.0 * np.sum(var[:, 1:nky0, :], axis=0)

        # Weight by Jacobian
        jac = geom.jac_norm
        if jac is not None:
            tempspecy *= jac[np.newaxis, :]
    else:
        # Global case: jac_norm is 2D (nx0, nz0)
        jac = geom.jac_norm if geom.jac_norm is not None else np.ones((nkx0, nz0))

        # ky = 0
        tempspecy[0, :] = var[0, 0, :] + var[nkx0o2, 0, :]
        if nkx0o2 > 1:
            tempspecy[0, :] += 2.0 * np.sum(
                var[1:nkx0o2, 0, :] * jac[1:nkx0o2, :], axis=0
            )

        # ky > 0
        if nky0 > 1:
            jac_3d = jac[:nkx0, np.newaxis, :]  # (nkx0, 1, nz0)
            tempspecy[1:nky0, :] = 2.0 * np.sum(var[:, 1:nky0, :] * jac_3d, axis=0)

    # Average over z, return real part
    if nz0 > 1:
        return np.real(np.sum(tempspecy, axis=1)) / nz0
    return np.real(tempspecy[:, 0])


def _calc_xy_spectrum(
    par: Any,
    var: np.ndarray,
    geom: Any,
    x_local: bool,
) -> np.ndarray:
    """Reduce 3D (kx, ky, z) cross-spectrum to 2D (kx, ky) spectrum.

    Folds negative-kx modes onto positive-kx, accounts for Hermitian
    symmetry in ky, weights by Jacobian, and averages over z.
    Consistent with _calc_x_spectrum and _calc_y_spectrum: summing
    the result over ky reproduces _calc_x_spectrum, and summing over
    kx reproduces _calc_y_spectrum (in the local case).

    Returns
    -------
    2D real array of shape (nkx0//2+1, nky0)
    """
    nkx0 = par.nkx0
    nkx0o2 = nkx0 // 2
    nky0 = par.nky0
    nz0 = par.nz0

    temp = np.zeros((nkx0o2 + 1, nky0, nz0), dtype=complex)

    # kx = 0: ky=0 unique, ky>0 doubled for Hermitian symmetry
    temp[0, 0, :] = var[0, 0, :]
    if nky0 > 1:
        temp[0, 1:nky0, :] = 2.0 * var[0, 1:nky0, :]

    # Interior kx: combine +kx and -kx
    for x in range(1, nkx0o2):
        temp[x, 0, :] = 2.0 * var[x, 0, :]
        if nky0 > 1:
            temp[x, 1:nky0, :] = 2.0 * (var[x, 1:nky0, :] + var[nkx0 - x, 1:nky0, :])

    # Nyquist kx
    temp[nkx0o2, 0, :] = var[nkx0o2, 0, :]
    if nky0 > 1:
        temp[nkx0o2, 1:nky0, :] = 2.0 * var[nkx0o2, 1:nky0, :]

    # Weight by Jacobian
    jac = geom.jac_norm
    if jac is not None:
        if x_local:
            temp *= jac[np.newaxis, np.newaxis, :]
        else:
            temp *= jac[: nkx0o2 + 1, np.newaxis, :]

    # Average over z, return real part
    if nz0 > 1:
        return np.real(np.sum(temp, axis=2)) / nz0
    return np.real(temp[:, :, 0])


# ---------------------------------------------------------------------------
# Plugin class
# ---------------------------------------------------------------------------


class FluxspectraPlugin(DiagnosticPlugin):
    """Flux spectra in ky and kx space.

    Computes electrostatic and (if beta > 0) electromagnetic particle, heat, and
    optionally momentum flux spectra. Supports trapped/passing/FLR decomposition when
    diag_trap_levels > 0.
    """

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.MOM_UNI,
            title="Flux spectra (ky/kx)",
            help_text=(
                "Plots flux spectra in ky/kx space, averaged over the remaining "
                "coordinates and time. Dotted lines in the log/log plot indicate "
                "negative values."
            ),
            ext_vars=[
                ExternalVar(
                    "pages", "select plot pages; default: all ([1,1,1,1,1,1])", "0"
                ),
                ExternalVar(
                    "norm_projection",
                    "use normalized contravariant radial unit vector",
                    "0",
                ),
                ExternalVar(
                    "k_mult",
                    "show k-multiplied spectra as dashed lines in log plots",
                    "0",
                ),
                ExternalVar(
                    "momentum",
                    "include parallel momentum flux "
                    "(default: auto based on ExBrate/pfsrate)",
                    "",
                ),
                ExternalVar(
                    "spectrum_2d",
                    "compute 2D flux spectra Q(kx,ky) (0=off, 1=on)",
                    "0",
                ),
            ],
        )

    def init(self) -> None:
        par = self.state.par
        series = self.state.series
        geom = series.geom

        # Parse external variables
        pages_raw = self.ext_vars.get("pages", 0)
        if isinstance(pages_raw, int) and pages_raw == 0:
            pages = [1, 1, 1, 1, 1, 1]
        elif isinstance(pages_raw, int) and pages_raw == -1:
            pages = [0, 0, 1, 0, 0, 1]
        else:
            pages = _parse_int_list(pages_raw)
        # Pad to 6 elements
        while len(pages) < 6:
            pages.append(0)
        pages = pages[:6]

        norm_proj = int(self.ext_vars.get("norm_projection", 0))
        k_mult = int(self.ext_vars.get("k_mult", 0))
        spectrum_2d = int(self.ext_vars.get("spectrum_2d", 0))

        # Momentum default: on if ExB shear or PFS present (matching IDL)
        momentum_str = self.ext_vars.get("momentum")
        if momentum_str is None or momentum_str == "":
            momentum = int(par.ExBrate > 0 or par.pfsrate > 0)
        else:
            momentum = int(momentum_str)

        # Disable momentum with trapdiag
        if momentum and par.n_moms > 12:
            print(
                "fluxspectra: momentum analysis with trapdiag not implemented"
                " - switching off"
            )
            momentum = 0

        # Check lx
        if par.lx == 0:
            print("Skipping fluxspectra: ky-dependent lx not supported")
            self.selected = False
            return

        nf = par.n_fields
        n_moms_base = 9 if nf > 2 else 6
        with_em = nf > 1 and par.beta > 1e-5

        # Number of flux channels
        if with_em:
            n_fluxes = (4 + 2 * momentum) * (par.n_moms // n_moms_base)
            vars_ = list(range(nf + par.n_moms))
        else:
            n_fluxes = (2 + momentum) * (par.n_moms // n_moms_base)
            if par.n_moms == 6:
                vars_ = [0, nf, nf + 1, nf + 2]
                if momentum:
                    vars_.append(nf + 5)
            else:
                vars_ = [0]
                for j in range(par.n_moms // n_moms_base):
                    base = nf + n_moms_base * j
                    vars_.extend([base, base + 1, base + 2])
                    if momentum:
                        vars_.append(base + 5)

        # Projection factor
        if norm_proj and geom is not None and geom.gxx is not None:
            # Clip gxx to small positive value to avoid sqrt(negative) and div by zero
            gxx_safe = np.maximum(geom.gxx, 1e-30)
            sqrt_gxx = np.sqrt(gxx_safe)
            if par.x_local:
                # 1D (nz0,) -> broadcast to (nkx0, nky0, nz0)
                proj_fac = 1.0 / sqrt_gxx[np.newaxis, np.newaxis, :]
            else:
                # 2D (nx0, nz0) -> broadcast to (nx0, nky0, nz0)
                proj_fac = 1.0 / sqrt_gxx[:, np.newaxis, :]
        else:
            proj_fac = 1.0

        # kx/ky index arrays - use series.ky and series.lx to match IDL exactly
        # IDL: kyind = (*series.ky), kxind = 2.0*!PI*(INDGEN(par.nkx0/2+1))/series.lx
        nkx0o2 = par.nkx0 // 2
        kxind = (
            2.0 * np.pi * np.arange(nkx0o2 + 1) / series.lx
            if series.lx > 0
            else np.arange(nkx0o2 + 1)
        )
        kyind = series.ky if series.ky is not None else np.arange(par.nky0)

        self.internal_vars.update(
            {
                "kyind": kyind,
                "kxind": kxind,
                "pages": pages,
                "norm_projection": norm_proj,
                "proj_fac": proj_fac,
                "k_mult": k_mult,
                "momentum": momentum,
                "n_fluxes": n_fluxes,
                "n_moms_base": n_moms_base,
                "with_em": with_em,
                # Accumulators - use TimeAverage for proper weighted averaging
                "time_avg_x": None,  # Will be TimeAverage for each species
                "time_avg_y": None,  # Will be TimeAverage for each species
                # Also keep raw data for time-resolved mode
                "sumspectx_data": [],
                "sumspecty_data": [],
                "time_data": [],
                "spectrum_2d": spectrum_2d,
                "time_avg_xy": None,
                "sumspectxy_data": [],
            }
        )

        fft_format(self.state, kxky=vars_)

    def loop(self) -> None:
        state = self.state
        par = state.par
        series = state.series
        geom = series.geom
        mom = state.mom_struct
        if mom is None or geom is None:
            return

        i = self.internal_vars
        nf = par.n_fields
        nmb = i["n_moms_base"]
        n_fluxes = i["n_fluxes"]
        with_em = i["with_em"]
        with_Bpar_moms = with_em and nf > 2 and par.n_moms > 6
        momentum = i["momentum"]
        proj_fac = i["proj_fac"]
        n_spec = state.n_spec_sel

        nkx0o2 = par.nkx0 // 2
        spectrum_2d = i["spectrum_2d"]

        # Allocate step spectra
        sumspectx = np.zeros((nkx0o2 + 1, n_fluxes, n_spec))
        sumspecty = np.zeros((par.nky0, n_fluxes, n_spec))
        sumspectxy: np.ndarray | None = None
        spectrumxy: np.ndarray | None = None
        if spectrum_2d:
            sumspectxy = np.zeros((nkx0o2 + 1, par.nky0, n_fluxes, n_spec))

        # Compute ExB velocity: ve_x = -i * ky * phi * proj_fac
        # Use series.ky to match IDL exactly
        # (IDL line 192: REBIN(REFORM((*series.ky),...)
        ky_3d = (
            series.ky[np.newaxis, :, np.newaxis]
            if series.ky is not None
            else np.zeros((1, par.nky0, 1))
        )

        phi = mom.kxky.get((0, 0))
        if phi is None:
            return

        C_xy: float | np.ndarray = 1.0
        if par.x_local:
            C_xy_fac = -1.0
        else:
            C_xy = geom.C_xy if hasattr(geom, "C_xy") and geom.C_xy != 0 else 1.0
            C_xy_fac = -1.0 / C_xy
            if isinstance(C_xy_fac, np.ndarray):
                C_xy_fac = C_xy_fac.reshape(par.nkx0, 1, 1) * np.ones(
                    (par.nkx0, par.nky0, par.nz0)
                )

        ve_x = 1j * C_xy_fac * ky_3d * phi * proj_fac

        # Electromagnetic: B_x = i * ky * Apar * proj_fac
        B_x = None
        if with_em:
            apar = mom.kxky.get((0, 1))
            if apar is not None:
                if par.x_local:
                    C_xy_fac_em = 1.0
                else:
                    C_xy_fac_em = (
                        1.0 / C_xy if isinstance(C_xy, (int, float)) else 1.0 / C_xy
                    )
                    if isinstance(C_xy_fac_em, np.ndarray):
                        C_xy_fac_em = C_xy_fac_em.reshape(par.nkx0, 1, 1) * np.ones(
                            (par.nkx0, par.nky0, par.nz0)
                        )
                B_x = 1j * C_xy_fac_em * ky_3d * apar * proj_fac

        # Bpar contributions
        # IDL lines 206-212:
        # dBpar_dy = i * (1/series.Bref) * series.ky * Bpar * (1/geom.Bfield) * proj_fac
        dBpar_dy = None
        if with_Bpar_moms:
            bpar = mom.kxky.get((0, 2))
            if bpar is not None and geom.Bfield is not None:
                dBpar_dy = (
                    1j
                    * ky_3d
                    * bpar
                    / series.Bref
                    / geom.Bfield[np.newaxis, np.newaxis, :]
                    * proj_fac
                )

        # Species loop
        spec_select = state.spec_select or list(range(par.n_spec))
        n_notrap = (2 + momentum) * (1 + int(with_em))

        for isp in range(n_spec):
            sp = spec_select[isp] if isp < len(spec_select) else isp
            species = state.species[sp] if sp < len(state.species) else None
            if species is None:
                continue

            spectrumx = np.zeros((nkx0o2 + 1, n_fluxes))
            spectrumy = np.zeros((par.nky0, n_fluxes))
            spectrumxy = np.zeros((nkx0o2 + 1, par.nky0, n_fluxes))

            for j in range(par.n_moms // nmb):
                jmod = nf + nmb * j
                flux_off = n_notrap * j

                # Get moment data for this species
                n1 = mom.kxky.get((isp, jmod))
                Tpar1 = mom.kxky.get((isp, jmod + 1))
                Tperp1 = mom.kxky.get((isp, jmod + 2))
                qpar1 = mom.kxky.get((isp, jmod + 3))
                qperp1 = mom.kxky.get((isp, jmod + 4))
                upar1 = mom.kxky.get((isp, jmod + 5))

                # Gamma_es = <n* ve_x> * n0
                if n1 is not None:
                    cross = np.conj(n1) * ve_x
                    spectrumy[:, flux_off] = (
                        _calc_y_spectrum(par, cross, geom, par.x_local) * species.dens
                    )
                    spectrumx[:, flux_off] = (
                        _calc_x_spectrum(par, cross, geom, par.x_local) * species.dens
                    )
                    if spectrum_2d:
                        spectrumxy[:, :, flux_off] = (
                            _calc_xy_spectrum(par, cross, geom, par.x_local)
                            * species.dens
                        )

                # Q_es = <(0.5*Tpar*nref + Tperp*nref + 1.5*n*Tref) * ve_x> * n0*T0*Qref
                # IDL lines 230-234: includes explicit series.nref, series.Tref,
                # series.Qref multipliers
                if n1 is not None and Tpar1 is not None and Tperp1 is not None:
                    q_content = (
                        0.5 * Tpar1 * series.nref
                        + Tperp1 * series.nref
                        + 1.5 * n1 * series.Tref
                    )
                    cross = np.conj(q_content) * ve_x
                    q_fac = species.dens * species.temp * series.Qref
                    spectrumy[:, flux_off + 1] = (
                        _calc_y_spectrum(par, cross, geom, par.x_local) * q_fac
                    )
                    spectrumx[:, flux_off + 1] = (
                        _calc_x_spectrum(par, cross, geom, par.x_local) * q_fac
                    )
                    if spectrum_2d:
                        spectrumxy[:, :, flux_off + 1] = (
                            _calc_xy_spectrum(par, cross, geom, par.x_local) * q_fac
                        )

                # P_es = <upar* ve_x> * n0*m (if momentum)
                if momentum and upar1 is not None:
                    p_off = flux_off + 2 * (1 + int(with_em))
                    cross = np.conj(upar1) * ve_x
                    p_fac = species.dens * species.mass
                    spectrumy[:, p_off] = (
                        _calc_y_spectrum(par, cross, geom, par.x_local) * p_fac
                    )
                    spectrumx[:, p_off] = (
                        _calc_x_spectrum(par, cross, geom, par.x_local) * p_fac
                    )
                    if spectrum_2d:
                        spectrumxy[:, :, p_off] = (
                            _calc_xy_spectrum(par, cross, geom, par.x_local) * p_fac
                        )

                if with_em and B_x is not None:
                    if not with_Bpar_moms:
                        # Gamma_em = <upar* B_x> * n0
                        if upar1 is not None:
                            cross = np.conj(upar1) * B_x
                            spectrumy[:, flux_off + 2] = (
                                _calc_y_spectrum(par, cross, geom, par.x_local)
                                * species.dens
                            )
                            spectrumx[:, flux_off + 2] = (
                                _calc_x_spectrum(par, cross, geom, par.x_local)
                                * species.dens
                            )
                            if spectrum_2d:
                                spectrumxy[:, :, flux_off + 2] = (
                                    _calc_xy_spectrum(par, cross, geom, par.x_local)
                                    * species.dens
                                )

                        # Q_em = <(qpar + qperp)* B_x> * n0*T0
                        if qpar1 is not None and qperp1 is not None:
                            cross = np.conj(qpar1 + qperp1) * B_x
                            q_fac = species.dens * species.temp
                            spectrumy[:, flux_off + 3] = (
                                _calc_y_spectrum(par, cross, geom, par.x_local) * q_fac
                            )
                            spectrumx[:, flux_off + 3] = (
                                _calc_x_spectrum(par, cross, geom, par.x_local) * q_fac
                            )
                            if spectrum_2d:
                                spectrumxy[:, :, flux_off + 3] = (
                                    _calc_xy_spectrum(par, cross, geom, par.x_local)
                                    * q_fac
                                )
                    else:
                        # Bpar contributions
                        densI1 = mom.kxky.get((isp, jmod + 6))
                        TparI1 = mom.kxky.get((isp, jmod + 7))
                        TperpI1 = mom.kxky.get((isp, jmod + 8))

                        # Gamma_em = <upar* B_x * n0 - densI1* dBpar_dy * T0*n0/q>
                        if (
                            upar1 is not None
                            and densI1 is not None
                            and dBpar_dy is not None
                        ):
                            cross = np.conj(upar1) * B_x * species.dens - np.conj(
                                densI1
                            ) * dBpar_dy * (
                                species.temp * species.dens / species.charge
                            )
                            spectrumy[:, flux_off + 2] = _calc_y_spectrum(
                                par, cross, geom, par.x_local
                            )
                            spectrumx[:, flux_off + 2] = _calc_x_spectrum(
                                par, cross, geom, par.x_local
                            )
                            if spectrum_2d:
                                spectrumxy[:, :, flux_off + 2] = _calc_xy_spectrum(
                                    par, cross, geom, par.x_local
                                )

                        # Q_em = <(qpar+qperp)* B_x * n0*T0
                        # - (TparI1+TperpI1)* dBpar_dy * T0^2*n0/q>
                        if (
                            qpar1 is not None
                            and qperp1 is not None
                            and TparI1 is not None
                            and TperpI1 is not None
                            and dBpar_dy is not None
                        ):
                            cross = np.conj(qpar1 + qperp1) * B_x * (
                                species.dens * species.temp
                            ) - np.conj(TparI1 + TperpI1) * dBpar_dy * (
                                species.temp**2 * species.dens / species.charge
                            )
                            spectrumy[:, flux_off + 3] = _calc_y_spectrum(
                                par, cross, geom, par.x_local
                            )
                            spectrumx[:, flux_off + 3] = _calc_x_spectrum(
                                par, cross, geom, par.x_local
                            )
                            if spectrum_2d:
                                spectrumxy[:, :, flux_off + 3] = _calc_xy_spectrum(
                                    par, cross, geom, par.x_local
                                )

                    # P_em = <(Tpar*nref + n*Tref)* B_x> * n0*T0 (if momentum)
                    # IDL lines 293-301: includes explicit series.nref and
                    # series.Tref multipliers
                    if momentum and Tpar1 is not None and n1 is not None:
                        cross = np.conj(Tpar1 * series.nref + n1 * series.Tref) * B_x
                        p_fac = species.dens * species.temp
                        spectrumy[:, flux_off + 5] = (
                            _calc_y_spectrum(par, cross, geom, par.x_local) * p_fac
                        )
                        spectrumx[:, flux_off + 5] = (
                            _calc_x_spectrum(par, cross, geom, par.x_local) * p_fac
                        )
                        if spectrum_2d:
                            spectrumxy[:, :, flux_off + 5] = (
                                _calc_xy_spectrum(par, cross, geom, par.x_local) * p_fac
                            )

            sumspectx[:, :, isp] = spectrumx
            sumspecty[:, :, isp] = spectrumy
            if spectrum_2d and sumspectxy is not None:
                sumspectxy[:, :, :, isp] = spectrumxy

        # Accumulate for time averaging
        # Initialize TimeAverage accumulators if needed
        n_spec = state.n_spec_sel
        if i["time_avg_x"] is None:
            i["time_avg_x"] = [TimeAverage() for _ in range(n_spec)]
            i["time_avg_y"] = [TimeAverage() for _ in range(n_spec)]
            if spectrum_2d:
                i["time_avg_xy"] = [TimeAverage() for _ in range(n_spec)]

        # Add to weighted time average accumulators
        for isp in range(n_spec):
            i["time_avg_x"][isp].add(state.mom_time, sumspectx[:, :, isp])
            i["time_avg_y"][isp].add(state.mom_time, sumspecty[:, :, isp])
            if spectrum_2d and sumspectxy is not None:
                i["time_avg_xy"][isp].add(state.mom_time, sumspectxy[:, :, :, isp])

        # Also keep raw data for time-resolved mode
        i["sumspectx_data"].append(sumspectx)
        i["sumspecty_data"].append(sumspecty)
        if spectrum_2d:
            i["sumspectxy_data"].append(sumspectxy)
        i["time_data"].append(state.mom_time)

    def output(self) -> None:
        state = self.state
        par = state.par
        i = self.internal_vars

        n_steps = len(i["time_data"])
        if n_steps < 1:
            print("fluxspectra: no data collected")
            return

        n_fluxes = i["n_fluxes"]
        nmb = i["n_moms_base"]
        with_em = i["with_em"]
        momentum = i["momentum"]
        norm_proj = i["norm_projection"]
        pages = i["pages"]
        k_mult = i["k_mult"]
        kxind = i["kxind"]
        kyind = i["kyind"]

        n_notrap = (2 + momentum) * (1 + int(with_em))

        # Time-average the spectra using weighted time averaging (matching IDL time_avg)
        spectx_all = np.array(i["sumspectx_data"])  # (n_steps, nkx, n_fluxes, n_spec)
        specty_all = np.array(i["sumspecty_data"])  # (n_steps, nky, n_fluxes, n_spec)
        spectrum_2d = i["spectrum_2d"]
        spectxy_all: np.ndarray | None = None
        if spectrum_2d:
            spectxy_all = np.array(
                i["sumspectxy_data"]
            )  # (n_steps, nkx, nky, n_fluxes, n_spec)

        sumspectxy: np.ndarray | None = None
        if state.res_steps and n_steps > 1:
            # Time-resolved mode - use raw data
            sumspectx = spectx_all
            sumspecty = specty_all
            if spectrum_2d:
                sumspectxy = spectxy_all
            n_frames = n_steps
        else:
            # Time-averaged mode using weighted averaging (like IDL time_avg)
            n_spec = state.n_spec_sel
            nkx_out = spectx_all.shape[1]
            nky_out = specty_all.shape[1]

            sumspectx = np.zeros((1, nkx_out, n_fluxes, n_spec))
            sumspecty = np.zeros((1, nky_out, n_fluxes, n_spec))

            time_avg_x = i.get("time_avg_x")
            time_avg_y = i.get("time_avg_y")

            if time_avg_x is not None and time_avg_y is not None:
                for isp in range(n_spec):
                    sumspectx[0, :, :, isp] = time_avg_x[isp].get_average()
                    sumspecty[0, :, :, isp] = time_avg_y[isp].get_average()
            else:
                # Fallback to simple mean if TimeAverage not available
                sumspectx = np.mean(spectx_all, axis=0, keepdims=True)
                sumspecty = np.mean(specty_all, axis=0, keepdims=True)

            if spectrum_2d:
                sumspectxy = np.zeros((1, nkx_out, nky_out, n_fluxes, n_spec))
                time_avg_xy = i.get("time_avg_xy")
                if time_avg_xy is not None:
                    for isp in range(n_spec):
                        sumspectxy[0, :, :, :, isp] = time_avg_xy[isp].get_average()
                elif spectxy_all is not None:
                    sumspectxy = np.mean(spectxy_all, axis=0, keepdims=True)

            n_frames = 1

        # Projection string
        proj_str = "A" if norm_proj else "dVdx"

        # Compute reference area
        area_ref = _compute_area_ref(state, norm_proj)

        # Normalization factors
        norm_Gamma_Q, norm_Gamma_Q_A = _compute_norm_factors(state, area_ref, momentum)

        # Flux label names
        var_names_fancy = [""] * n_notrap
        var_names_plain = [""] * n_notrap
        var_names_fancy[0] = r"$\Gamma_\mathrm{es}$"
        var_names_fancy[1] = r"$Q_\mathrm{es}$"
        var_names_plain[0] = "G_es"
        var_names_plain[1] = "Q_es"
        if momentum:
            idx_p_es = 2 * (1 + int(with_em))
            var_names_fancy[idx_p_es] = r"$\Pi_\mathrm{es}$"
            var_names_plain[idx_p_es] = "P_es"
        if with_em:
            var_names_fancy[2] = r"$\Gamma_\mathrm{em}$"
            var_names_fancy[3] = r"$Q_\mathrm{em}$"
            var_names_plain[2] = "G_em"
            var_names_plain[3] = "Q_em"
            if momentum:
                var_names_fancy[5] = r"$\Pi_\mathrm{em}$"
                var_names_plain[5] = "P_em"

        # Build header for data output (matching IDL format)
        n_blocks = par.n_moms // nmb if nmb > 0 else 1
        header = []
        for j in range(n_blocks):
            # IDL always uses ",p" for first block (passing particles)
            if j == 0:
                suffix = ",p"
            elif j == n_blocks - 1:
                suffix = ",flr"
            else:
                suffix = f",t{n_blocks - 2 - j}"
            for v in range(n_notrap):
                header.append(var_names_plain[v] + suffix)

        rho_str = get_var_string(state, 0, rhostr=True)

        print("--- fluxspectra ---")
        if norm_proj:
            print("using projection <Q grad x/|grad x|>_FS")
        else:
            print("using projection <Q grad x>_FS")
        print(f"{proj_str} = {area_ref:.4e} m^2")

        # Species loop
        spec_select = state.spec_select or list(range(par.n_spec))
        n_spec = state.n_spec_sel

        import matplotlib.pyplot as plt

        for isp in range(n_spec):
            sp = spec_select[isp] if isp < len(spec_select) else isp
            species = state.species[sp] if sp < len(state.species) else None
            sp_name = species.name if species is not None else f"sp{sp}"

            # Collect all figures across frames for multi-page PS/PDF
            all_species_figs: list = []

            for n_frame in range(n_frames):
                frame_time = i["time_data"][n_frame] if n_frames > 1 else None
                sx = sumspectx[n_frame, :, :, isp]  # (nkx, n_fluxes)
                sy = sumspecty[n_frame, :, :, isp]  # (nky, n_fluxes)

                # Create plots
                if n_fluxes == n_notrap:
                    # Simple case: no trapped/passing decomposition
                    figs = _fluxspectra_plot_set(
                        state,
                        kyind,
                        kxind,
                        sy,
                        sx,
                        var_names_fancy,
                        rho_str,
                        pages,
                        k_mult,
                        species_name=sp_name,
                    )
                else:
                    # Decomposed case: sum trapped/passing/FLR for total
                    figs = _fluxspectra_plot_decomposed(
                        state,
                        kyind,
                        kxind,
                        sy,
                        sx,
                        var_names_fancy,
                        var_names_plain,
                        rho_str,
                        pages,
                        k_mult,
                        n_notrap,
                        n_blocks,
                        nmb,
                        species_name=sp_name,
                    )

                figs_only = [fig for fig, _ in figs]

                # Save PNGs per-frame (with frame_nr for time-resolved)
                if state.out_format[2]:
                    fr = n_frame if n_frames > 1 else None
                    for fig, suffix in figs:
                        save_figure(
                            state,
                            fig,
                            "fluxspectra",
                            species=[sp],
                            suffix=suffix,
                            fmt="png",
                            frame_nr=fr,
                        )

                # Collect 1D figures for PS/PDF (deferred until after frame loop)
                all_species_figs.extend(figs_only)

                # Print total fluxes
                print(f"--- total fluxes {sp_name} ---")
                G_es = Q_es = P_es = 0.0
                G_em = Q_em = P_em = 0.0
                for j in range(n_blocks):
                    G_es += np.sum(sy[:, n_notrap * j])
                    Q_es += np.sum(sy[:, n_notrap * j + 1])
                    if momentum:
                        P_es += np.sum(sy[:, n_notrap * j + 2 * (1 + int(with_em))])
                    if with_em:
                        G_em += np.sum(sy[:, n_notrap * j + 2])
                        Q_em += np.sum(sy[:, n_notrap * j + 3])
                        if momentum:
                            P_em += np.sum(sy[:, n_notrap * j + 5])

                print(f"G_es = {G_es:12.4e} G_gb")
                print(f"G_em = {G_em:12.4e} G_gb")
                print(f"Q_es = {Q_es:12.4e} Q_gb")
                print(f"Q_em = {Q_em:12.4e} Q_gb")
                if momentum:
                    print(f"P_es = {P_es:12.4e} P_gb")
                    print(f"P_em = {P_em:12.4e} P_gb")

                # SI unit output (use uppercase E to match IDL format)
                if len(norm_Gamma_Q_A) >= 2:
                    Q_MW = (Q_es + Q_em) * norm_Gamma_Q_A[1]
                    G_MW_keV = (G_es + G_em) * norm_Gamma_Q_A[0]
                    comment_lines = [
                        f"Q*{proj_str} = {Q_MW:12.4E} MW",
                        f"G*{proj_str} = {G_MW_keV:12.4E} MW/keV",
                    ]
                    if momentum and len(norm_Gamma_Q_A) >= 3:
                        P_J = (P_es + P_em) * norm_Gamma_Q_A[2]
                        comment_lines.append(f"P*{proj_str} = {P_J:12.4E} J")
                    for cl in comment_lines:
                        print(cl)
                else:
                    comment_lines = []

                # Data output
                append = n_frame > 0
                dat_kx = np.column_stack([kxind, sx])
                dat_ky = np.column_stack([kyind, sy])

                if dat_output_enabled(state):
                    write_dat(
                        state,
                        "fluxspectra",
                        dat_kx,
                        species=[sp],
                        header=["kx"] + header,
                        comment_lines=comment_lines,
                        append=append,
                        time=frame_time,
                    )
                    write_dat(
                        state,
                        "fluxspectra",
                        dat_ky,
                        species=[sp],
                        header=["ky"] + header,
                        append=True,
                    )

                if state.out_format[1]:
                    write_h5(
                        state,
                        "fluxspectra",
                        dat_kx,
                        species=[sp],
                        header=["kx"] + header,
                        comment_lines=comment_lines,
                        append=append,
                        time=frame_time,
                    )
                    write_h5(
                        state,
                        "fluxspectra",
                        dat_ky,
                        species=[sp],
                        header=["ky"] + header,
                        append=True,
                    )

                # 2D spectrum output
                if spectrum_2d and sumspectxy is not None:
                    sxy = sumspectxy[n_frame, :, :, :, isp]  # (nkx, nky, n_fluxes)

                    # Sum trapped/passing blocks for total 2D spectrum
                    ky_header = [f"{k:.6g}" for k in kyind]

                    for v in range(n_notrap):
                        if not var_names_plain[v]:
                            continue
                        total_xy = np.zeros((sxy.shape[0], sxy.shape[1]))
                        for j in range(n_blocks):
                            total_xy += sxy[:, :, n_notrap * j + v]

                        dat_xy = np.column_stack([kxind, total_xy])
                        xy_header = ["kx"] + [
                            f"{var_names_plain[v]}(ky={k})" for k in ky_header
                        ]

                        if dat_output_enabled(state):
                            write_dat(
                                state,
                                "fluxspectra",
                                dat_xy,
                                species=[sp],
                                header=xy_header,
                                comment_lines=[
                                    f"2D spectrum: {var_names_plain[v]}(kx,ky)"
                                ],
                                append=True,
                                time=frame_time,
                            )
                        if state.out_format[1]:
                            write_h5(
                                state,
                                "fluxspectra",
                                dat_xy,
                                species=[sp],
                                header=xy_header,
                                append=True,
                                time=frame_time,
                            )

                    # 2D plots: one pcolormesh per flux channel
                    figs_2d = _fluxspectra_plot_2d(
                        kxind,
                        kyind,
                        sxy,
                        n_notrap,
                        n_blocks,
                        var_names_fancy,
                        var_names_plain,
                        rho_str,
                        species_name=sp_name,
                    )

                    # Save 2D PNGs per-frame
                    if state.out_format[2]:
                        fr = n_frame if n_frames > 1 else None
                        for fig, suffix in figs_2d:
                            save_figure(
                                state,
                                fig,
                                "fluxspectra",
                                species=[sp],
                                suffix=suffix,
                                fmt="png",
                                frame_nr=fr,
                            )

                    # Collect 2D figures for PS/PDF
                    all_species_figs.extend([fig for fig, _ in figs_2d])

            # --- After frame loop: save all figures for this species to PS/PDF ---
            if state.out_format[3]:
                ps_path = save_multipage_ps(
                    state, all_species_figs, "fluxspectra", species=[sp]
                )
                if ps_path:
                    state.series.recent_ps = [ps_path]
                save_multipage_pdf(state, all_species_figs, "fluxspectra", species=[sp])

            for fig in all_species_figs:
                plt.close(fig)


# ---------------------------------------------------------------------------
# Normalization helpers
# ---------------------------------------------------------------------------


def _compute_area_ref(state: Any, norm_proj: int) -> float:
    """Compute reference area for SI unit conversion.

    Transpiled from IDL fluxspectra_output normalization block.
    """
    par = state.par
    series = state.series
    geom = series.geom

    # NOTE: IDL original multiplied by n_pol here, but the flux surface area
    # should not depend on n_pol (the number of poloidal turns in the
    # parallel domain).  The (2*pi)^2 factor already accounts for the full
    # poloidal and toroidal integration range.
    area_ref = (2.0 * np.pi) ** 2 * (par.Lref / series.Lref) ** 2
    if geom is not None:
        C_y = abs(geom.C_y) if hasattr(geom, "C_y") else 1.0
        area_ref *= C_y
        if geom.jacobian is not None:
            if norm_proj and geom.gxx is not None:
                gxx_safe = np.maximum(geom.gxx, 1e-30)
                area_ref *= np.mean(geom.jacobian * np.sqrt(gxx_safe))
            else:
                area_ref *= np.mean(geom.jacobian)

    return float(area_ref)


def _compute_norm_factors(
    state: Any, area_ref: float, momentum: int
) -> tuple[np.ndarray, np.ndarray]:
    """Compute gyroBohm normalization factors for SI fluxes.

    Returns (norm_Gamma_Q, norm_Gamma_Q_A).
    """
    par = state.par
    series = state.series
    eps_r = np.finfo(np.float64).eps

    # Determine mref
    if par.mref == 0.0:
        # Try to identify electron mass from species
        mref = 2.0 * 1.6726231e-27  # Default: deuterium mass
        for sp in state.species:
            if abs(sp.charge + 1.0) < eps_r:
                mref = 1.0 / sp.mass * 9.1e-31
                break
    else:
        mref = par.mref

    series_mref = series.mref if series.mref != 0.0 else 1.0

    v_norm = math.sqrt(par.Tref * par.Qref / mref) / math.sqrt(
        series.Tref * series.Qref / series_mref
    )
    rho_norm = (
        math.sqrt(mref * par.Tref / par.Qref)
        / par.Bref
        / math.sqrt(series_mref * series.Tref / series.Qref)
        * series.Bref
    )
    D_gb_norm = v_norm * rho_norm**2 / (par.Lref / series.Lref)

    norm_GQ = D_gb_norm * par.nref / series.nref * series.Lref / par.Lref
    norm_Gamma_Q = np.array(
        [
            norm_GQ,
            norm_GQ * par.Tref / series.Tref * par.Qref / series.Qref,
            norm_GQ * mref * v_norm,
        ]
    )

    norm_Gamma_Q_A = (
        norm_Gamma_Q
        * area_ref
        * np.array(
            [
                1e-3 * par.Qref / series.Qref,  # MW/keV
                1e-6,  # MW
                1.0,  # J
            ]
        )
    )

    return norm_Gamma_Q, norm_Gamma_Q_A


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------


def _fluxspectra_plot_set(
    state: Any,
    kyind: np.ndarray,
    kxind: np.ndarray,
    spectra_y: np.ndarray,
    spectra_x: np.ndarray,
    var_names: list[str],
    rho_str: str,
    pages: list[int],
    k_mult: int,
    species_name: str = "",
) -> list[tuple[Any, str]]:
    """Create flux spectra plot pages (simple, no decomposition).

    IDL creates one page per plot type (6 total: 3 for ky, 3 for kx). Returns list of
    (figure, suffix) tuples.
    """
    figs = []

    # ky spectra - separate figure for each plot type (pages[0:3])
    ky_figs = _fluxspectra_plot_pages(
        kyind,
        spectra_y,
        f"$k_y$ {rho_str}",
        var_names,
        pages[:3],
        k_mult,
        species_name=species_name,
        ytitle="flux (gyroBohm)",
        suffix_base="_ky",
    )
    figs.extend(ky_figs)

    # kx spectra - separate figure for each plot type (pages[3:6])
    kx_figs = _fluxspectra_plot_pages(
        kxind,
        spectra_x,
        f"$k_x$ {rho_str}",
        var_names,
        pages[3:],
        k_mult,
        species_name=species_name,
        ytitle="flux (gyroBohm)",
        suffix_base="_kx",
    )
    figs.extend(kx_figs)

    return figs


def _fluxspectra_plot_decomposed(
    state: Any,
    kyind: np.ndarray,
    kxind: np.ndarray,
    spectra_y: np.ndarray,
    spectra_x: np.ndarray,
    var_names_fancy: list[str],
    var_names_plain: list[str],
    rho_str: str,
    pages: list[int],
    k_mult: int,
    n_notrap: int,
    n_blocks: int,
    nmb: int,
    species_name: str = "",
) -> list[tuple[Any, str]]:
    """Create flux spectra plots with trapped/passing decomposition.

    IDL creates one page per plot type (6 total per flux type). Returns list of (figure,
    suffix) tuples.
    """
    figs = []

    # Print transport fractions
    print("fluxspectra: transport fractions")

    for v in range(n_notrap):
        # Sum all blocks for total
        total_y = np.zeros(spectra_y.shape[0])
        total_x = np.zeros(spectra_x.shape[0])
        for j in range(n_blocks):
            total_y += spectra_y[:, n_notrap * j + v]
            total_x += spectra_x[:, n_notrap * j + v]

        # Build decomposition data
        labels = [var_names_fancy[v]]
        data_y = [total_y]
        data_x = [total_x]

        for j in range(n_blocks):
            if j == 0 and n_blocks > 1:
                suffix = ",pass"
            elif j == n_blocks - 1 and n_blocks > 1:
                suffix = ",flr"
            else:
                suffix = f",trp{n_blocks - 2 - j}" if n_blocks > 2 else ""

            labels.append(var_names_fancy[v] + suffix)
            data_y.append(spectra_y[:, n_notrap * j + v])
            data_x.append(spectra_x[:, n_notrap * j + v])

            # Print fraction
            total_sum = np.sum(total_y)
            if abs(total_sum) > 1e-16:
                frac = np.sum(spectra_y[:, n_notrap * j + v]) / total_sum
                print(
                    f"  {var_names_plain[v]}{suffix}/{var_names_plain[v]},"
                    f"total = {rm0es(frac)}"
                )

        # Plot this flux type - separate figure for each plot type
        data_y_arr = np.column_stack(data_y)
        data_x_arr = np.column_stack(data_x)

        # ky spectra - separate figure for each plot type
        ky_figs = _fluxspectra_plot_pages(
            kyind,
            data_y_arr,
            f"$k_y$ {rho_str}",
            labels,
            pages[:3],
            k_mult,
            species_name=species_name,
            ytitle="flux (gyroBohm)",
            suffix_base=f"_ky_{var_names_plain[v]}",
        )
        figs.extend(ky_figs)

        # kx spectra - separate figure for each plot type
        kx_figs = _fluxspectra_plot_pages(
            kxind,
            data_x_arr,
            f"$k_x$ {rho_str}",
            labels,
            pages[3:],
            k_mult,
            species_name=species_name,
            ytitle="flux (gyroBohm)",
            suffix_base=f"_kx_{var_names_plain[v]}",
        )
        figs.extend(kx_figs)

    return figs


def _fluxspectra_plot_pages(
    xind: np.ndarray,
    spectra: np.ndarray,
    xtitle: str,
    var_names: list[str],
    pages: list[int],
    k_mult: int,
    species_name: str = "",
    ytitle: str = "flux (gyroBohm)",
    suffix_base: str = "",
) -> list[tuple[Any, str]]:
    """Create separate figures for each plot type (matching IDL behavior).

    IDL creates one page per plot type. This function creates:
    - pages[0]: log-log plot (if enabled)
    - pages[1]: log-lin plot (if enabled)
    - pages[2]: lin-lin plot (if enabled)

    Parameters
    ----------
    xind : wavenumber array (kx or ky)
    spectra : 2D array (n_k, n_flux_types)
    xtitle : x-axis label
    var_names : flux names for legend
    pages : [log-log, log-lin, lin-lin] flags
    k_mult : show k-multiplied spectra
    species_name : species name for figure title
    ytitle : y-axis label
    suffix_base : base suffix for figure names (e.g., "_ky" or "_kx")

    Returns
    -------
    List of (figure, suffix) tuples, one per enabled page
    """
    import matplotlib.pyplot as plt

    if spectra.ndim == 1:
        spectra = spectra[:, np.newaxis]

    n_spectra = spectra.shape[1]
    figs = []

    colors = ["C0", "C1", "C2", "C3", "C4", "C5"]

    plot_types = [
        ("log-log", True, True, "_loglog"),
        ("log-lin", True, False, "_loglin"),
        ("lin-lin", False, False, "_linlin"),
    ]

    for j, (ptype, xlog, ylog, type_suffix) in enumerate(plot_types):
        if not pages[j]:
            continue

        # Create a separate figure for this plot type
        fig, ax = plt.subplots(figsize=(8, 6))

        for v in range(n_spectra):
            label = var_names[v] if v < len(var_names) else f"flux {v}"
            color = colors[v % len(colors)]

            if ylog:
                # Log-log: plot absolute values, dotted for actual data
                ax.plot(
                    xind, np.abs(spectra[:, v]), color=color, linestyle=":", alpha=0.7
                )
                # Solid only where positive
                pos = spectra[:, v] > 0
                if np.any(pos):
                    ax.plot(xind[pos], spectra[pos, v], color=color, label=label)
            else:
                ax.plot(xind, spectra[:, v], color=color, label=label)

            # k-multiplied spectra (dashed) for log plots
            if k_mult and (xlog or ylog):
                k_spec = xind * spectra[:, v]
                max_orig = np.max(np.abs(spectra[:, v]))
                max_k = np.max(np.abs(k_spec))
                if max_k > 0:
                    scale = max_orig / max_k
                    ax.plot(
                        xind, scale * k_spec, color=color, linestyle="--", alpha=0.5
                    )

        # Set x-axis range to match IDL: [xind[0], xind[-1]]
        # For log plots, shift left edge to xind[1] if xind[0]==0 to avoid log(0)
        if xlog:
            ax.set_xscale("log")
            if xind[0] == 0 and len(xind) > 1:
                ax.set_xlim(xind[1], xind[-1])
            else:
                ax.set_xlim(xind[0], xind[-1])
        else:
            ax.set_xlim(xind[0], xind[-1])

        if ylog:
            max_val = np.max(np.abs(spectra))
            if max_val > 0:
                ax.set_yscale("log")
                ax.set_ylim(bottom=max_val * 1e-5)
            # If no positive values, skip log scale (keep linear)

        if not (xlog or ylog):
            ax.axhline(0, color="black", linewidth=0.5)

        ax.set_xlabel(xtitle)
        ax.set_ylabel(ytitle)
        ax.set_title(f"{species_name} - {ptype}" if species_name else ptype)
        ax.legend(fontsize="small")

        fig.tight_layout()
        figs.append((fig, f"{suffix_base}{type_suffix}"))

    return figs


def _fluxspectra_plot_2d(
    kxind: np.ndarray,
    kyind: np.ndarray,
    sxy: np.ndarray,
    n_notrap: int,
    n_blocks: int,
    var_names_fancy: list[str],
    var_names_plain: list[str],
    rho_str: str,
    species_name: str = "",
) -> list[tuple[Any, str]]:
    """Create 2D pcolormesh plots for each flux channel.

    Parameters
    ----------
    kxind : 1D array (nkx0//2+1,)
    kyind : 1D array (nky0,)
    sxy : 3D array (nkx0//2+1, nky0, n_fluxes)
    n_notrap : number of flux types per block
    n_blocks : number of trapped/passing blocks
    var_names_fancy : LaTeX flux names
    var_names_plain : plain flux names
    rho_str : rho string for labels
    species_name : species name for title

    Returns
    -------
    List of (figure, suffix) tuples
    """
    import matplotlib.pyplot as plt

    figs = []

    for v in range(n_notrap):
        if not var_names_plain[v]:
            continue

        # Sum trapped/passing blocks for total
        total_xy = np.zeros((sxy.shape[0], sxy.shape[1]))
        for j in range(n_blocks):
            total_xy += sxy[:, :, n_notrap * j + v]

        fig, ax = plt.subplots(figsize=(8, 6))
        pcm = ax.pcolormesh(
            kyind,
            kxind,
            total_xy,
            shading="nearest",
            cmap="RdBu_r",
        )
        fig.colorbar(pcm, ax=ax, label="flux (gyroBohm)")
        ax.set_xlabel(f"$k_y$ {rho_str}")
        ax.set_ylabel(f"$k_x$ {rho_str}")
        title = f"{var_names_fancy[v]}($k_x$, $k_y$)"
        if species_name:
            title = f"{species_name} - {title}"
        ax.set_title(title)
        fig.tight_layout()

        figs.append((fig, f"_2d_{var_names_plain[v]}"))

    return figs
