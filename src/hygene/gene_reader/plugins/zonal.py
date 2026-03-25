"""Zonal flow diagnostic plugin.

Transpiled from IDL prog/zonal.pro (~460 lines).

Plots time traces of the ExB shearing rate and (if beta > 0) magnetic shear
fluctuations, kx spectra of zonal potential/field and shearing rates, optional windowed
FFT contour for GAM frequency identification, and optional shearing rate correction
using a decorrelation time (cf. Phys. Plasmas, Vol. 6, p. 923).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from hygene.gene_reader.lib.mom_lib import fft_format
from hygene.gene_reader.lib.tools import get_var_string, int_tabulated, rm0es
from hygene.gene_reader.output.device import save_all_figures, write_dat
from hygene.gene_reader.plugins.base import (
    DiagInfo,
    DiagnosticPlugin,
    DiagType,
    ExternalVar,
)


def _parse_int(val: Any) -> int:
    try:
        return int(float(val))
    except (ValueError, TypeError):
        return 0


def _parse_int_list(val: Any) -> list[int]:
    if isinstance(val, (list, np.ndarray)):
        return [int(v) for v in val]
    if isinstance(val, str):
        parts = val.replace("[", "").replace("]", "").split(",")
        return [int(v.strip()) for v in parts if v.strip()]
    return [int(float(val))]


def _parse_float(val: Any) -> float:
    try:
        return float(val)
    except (ValueError, TypeError):
        return 0.0


def _parse_fft_range(val: Any) -> list[float]:
    """Parse fft_range into [neg_limit, pos_limit]."""
    if isinstance(val, (list, np.ndarray)) and len(val) >= 2:
        return [float(val[0]), float(val[1])]
    if isinstance(val, str):
        parts = val.replace("[", "").replace("]", "").split(",")
        if len(parts) >= 2:
            try:
                return [float(parts[0].strip()), float(parts[1].strip())]
            except ValueError:
                pass
    v = _parse_float(val)
    if v == -1:
        return [-1.0, -1.0]
    return [0.0, 0.0]


class ZonalPlugin(DiagnosticPlugin):
    """Zonal flow diagnostic.

    Computes flux-surface-averaged zonal potential phi_zonal(kx), the ExB shearing rate
    Omega = -kx^2/C_xy * phi_zonal, and optionally magnetic shear fluctuations from
    A_parallel.
    """

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.MOM_NL,
            title="Zonal flow diagnostic",
            help_text=(
                "Plots time traces of shearing rate and, if beta>0, of "
                "magn. shear fluctuations. Also, kx spectra of zonal "
                "potential/field and of shearing/magn. shear fluct. rates "
                "are shown. If an fft_range is provided, a contour of "
                "FFT(phi_zonal)(kx,omega) is presented (e.g. to identify "
                "GAM freqs.)."
            ),
            ext_vars=[
                ExternalVar(
                    "var",
                    "variable to be analyzed; default: -1 (phi and "
                    "additionally shearing rate if beta is finite)",
                    "0",
                ),
                ExternalVar(
                    "kxind",
                    "array of phi_zonal kx-modes to be plotted; "
                    "default: [1,..,nx0/2-1]",
                    "0",
                ),
                ExternalVar(
                    "zind",
                    "index of specific z position; default: -1 "
                    "(averaging over z for zonal mode)",
                    "0",
                ),
                ExternalVar(
                    "fft_range",
                    "2d array containing neg. and pos. freq. limit for "
                    "(windowed) FFT data; default: 0 (no FFT); -1 for auto",
                    "0",
                ),
                ExternalVar(
                    "corrtime",
                    "insert a decorrelation time for shearing rate "
                    "correction; default: -1 (off)",
                    "0",
                ),
            ],
        )

    def init(self) -> None:
        state = self.state
        par = state.par
        ev = self.ext_vars

        var_raw = ev.get("var", 0)
        var = _parse_int(var_raw)
        apar = False
        if var < 1:
            if par.n_fields >= 2:
                apar = True
            var = 0

        if par.lx == 0:
            print(f"Skipping {self.name}: ky dependent lx not allowed")
            self.selected = False
            return

        # kx indices
        kxind_raw = ev.get("kxind", 0)
        if isinstance(kxind_raw, (int, float)) and int(kxind_raw) == 0:
            if par.nkx0 > 4:
                kxind = list(range(1, par.nkx0 // 2))
            else:
                kxind = [1]
        else:
            kxind = _parse_int_list(kxind_raw)
            # Validate
            if not all(k < par.nkx0 for k in kxind):
                kxind = list(range(1, par.nkx0 // 2)) if par.nkx0 > 4 else [1]

        zind_raw = ev.get("zind", 0)
        zind = (
            _parse_int(zind_raw)
            if not (isinstance(zind_raw, (int, float)) and int(zind_raw) == 0)
            else -1
        )

        fft_range = _parse_fft_range(ev.get("fft_range", 0))
        corrtime = _parse_float(ev.get("corrtime", 0))
        if corrtime == 0:
            corrtime = -1.0  # off by default

        if corrtime >= 0:
            print(
                "Need to use all kx modes for shearing rate correction "
                "(will be done automatically)"
            )
            kxind = list(range(par.nkx0 // 2 + 1, par.nkx0)) + list(
                range(par.nkx0 // 2)
            )

        self.internal_vars.update(
            {
                "var": var,
                "apar": apar,
                "kxind": kxind,
                "zind": zind,
                "fft_range": fft_range,
                "corrtime": corrtime,
                "time_steps": [],
                "shear_steps": [],
                "shear_fluc_steps": [],
                "phi_zfl_steps": [],
                "apar_zfl_steps": [],
            }
        )

        vars_req = [var, 1] if apar else [var]
        if par.y_local:
            fft_format(state, kxky=vars_req)
        else:
            fft_format(state, kxsy=vars_req)

    def loop(self) -> None:
        state = self.state
        par = state.par
        mom = state.mom_struct
        if mom is None:
            return

        i = self.internal_vars
        series = state.series
        geom = series.geom
        if geom is None:
            return

        nkx0 = par.nkx0
        nz0 = par.nz0
        kxind = i["kxind"]
        zind = i["zind"]
        n_spec = state.n_spec_sel

        kx_1d = (
            series.kx[:, 0]
            if series.kx is not None and series.kx.ndim > 1
            else (series.kx if series.kx is not None else np.arange(nkx0, dtype=float))
        )
        jac_norm = geom.jac_norm if geom.jac_norm is not None else np.ones(nz0)
        C_xy = geom.C_xy if hasattr(geom, "C_xy") and geom.C_xy is not None else 1.0

        phi_zfl_temp = np.zeros(nkx0, dtype=complex)
        phi_zfl_kxind = np.zeros((len(kxind), n_spec), dtype=complex)
        shear = np.zeros(n_spec)

        for isp in range(n_spec):
            # Compute flux-surface-averaged zonal potential
            if par.y_local:
                data = mom.kxky.get((isp, i["var"]))
                if data is None:
                    continue
                # phi_zonal(kx) = <phi(kx, ky=0, z)>_z
                if zind >= 0:
                    phi_zfl_temp[:] = data[:, 0, zind]
                else:
                    # Jacobian-weighted z-average
                    phi_ky0 = data[:, 0, :]  # (nkx0, nz0)
                    jac_2d = np.broadcast_to(jac_norm[np.newaxis, :], phi_ky0.shape)
                    phi_zfl_temp[:] = np.sum(phi_ky0 * jac_2d, axis=1) / nz0
            else:
                data = mom.kxsy.get((isp, i["var"]))
                if data is None:
                    continue
                nkx = data.shape[0]
                ny0 = par.ny0
                if zind >= 0:
                    # Average over y
                    slice_yz = data[:, :, zind]  # (nkx, ny0)
                    jac_y = jac_norm[:, zind] if jac_norm.ndim > 1 else jac_norm
                    jac_y_2d = np.broadcast_to(jac_y[np.newaxis, :ny0], (nkx, ny0))
                    phi_zfl_temp[:nkx] = np.sum(slice_yz * jac_y_2d, axis=1) / ny0
                else:
                    # Average over y and z
                    jac_3d = np.broadcast_to(
                        jac_norm[np.newaxis, :ny0, :nz0]
                        if jac_norm.ndim > 1
                        else jac_norm[np.newaxis, np.newaxis, :],
                        data.shape,
                    )
                    phi_zfl_temp[:nkx] = np.sum(
                        np.sum(data * jac_3d, axis=2), axis=1
                    ) / (ny0 * nz0)
                # Compute negative kx from conjugate symmetry
                if nkx0 > 2:
                    phi_zfl_temp[nkx0 // 2 + 1 : nkx0] = np.conj(
                        phi_zfl_temp[1 : nkx0 // 2][::-1]
                    )

            # ExB shearing rate: Omega = -kx^2/C_xy * phi_zonal
            Omega = -(kx_1d[:nkx0] ** 2) / C_xy * phi_zfl_temp

            phi_zfl_kxind[:, isp] = phi_zfl_temp[kxind]
            shear[isp] = np.sqrt(np.sum(np.abs(Omega) ** 2))

        i["phi_zfl_steps"].append(phi_zfl_kxind.copy())
        i["shear_steps"].append(shear.copy())
        i["time_steps"].append(state.mom_time)

        # Magnetic shear fluctuations
        if i["apar"] and i["var"] == 0:
            if par.y_local:
                apar_data = mom.kxky.get((0, 1))
            else:
                apar_data = mom.kxsy.get((0, 1))

            if apar_data is not None:
                apar_zfl = np.zeros(nkx0, dtype=complex)
                if par.y_local:
                    if zind >= 0:
                        apar_zfl[:] = apar_data[:, 0, zind]
                    else:
                        a_ky0 = apar_data[:, 0, :]
                        jac_2d = np.broadcast_to(jac_norm[np.newaxis, :], a_ky0.shape)
                        apar_zfl[:] = np.sum(a_ky0 * jac_2d, axis=1) / nz0
                else:
                    ny0 = par.ny0
                    nkx = apar_data.shape[0]
                    if zind >= 0:
                        jac_y = jac_norm[:, zind] if jac_norm.ndim > 1 else jac_norm
                        jac_y_2d = np.broadcast_to(jac_y[np.newaxis, :ny0], (nkx, ny0))
                        apar_zfl[:nkx] = (
                            np.sum(apar_data[:, :, zind] * jac_y_2d, axis=1) / ny0
                        )
                    else:
                        jac_3d = np.broadcast_to(
                            jac_norm[np.newaxis, :ny0, :nz0]
                            if jac_norm.ndim > 1
                            else jac_norm[np.newaxis, np.newaxis, :],
                            apar_data.shape,
                        )
                        apar_zfl[:nkx] = np.sum(
                            np.sum(apar_data * jac_3d, axis=2), axis=1
                        ) / (ny0 * nz0)
                    if nkx0 > 2:
                        apar_zfl[nkx0 // 2 + 1 : nkx0] = np.conj(
                            apar_zfl[1 : nkx0 // 2][::-1]
                        )

                i["apar_zfl_steps"].append(apar_zfl[kxind].copy())
                shfl = kx_1d[:nkx0] ** 2 / C_xy * apar_zfl
                shear_fluc = par.q0 * np.sqrt(np.sum(np.abs(shfl) ** 2))
                i["shear_fluc_steps"].append(float(shear_fluc))

    def output(self) -> None:
        import matplotlib.pyplot as plt

        state = self.state
        par = state.par
        series = state.series
        i = self.internal_vars

        if not i["time_steps"]:
            print(f"{self.name}: no data collected")
            return

        time = np.array(i["time_steps"])
        n_steps = len(time)
        T_ = time[-1] - time[0]
        if T_ <= 0:
            print(f"{self.name}: zero time span")
            return

        kxind = i["kxind"]
        nkxind = len(kxind)
        apar = i["apar"] and len(i["shear_fluc_steps"]) > 0

        shear_rate = np.array(i["shear_steps"])  # (n_steps, n_spec)
        phi_zfl = np.array(i["phi_zfl_steps"])  # (n_steps, nkxind, n_spec)

        kx_1d = (
            series.kx[:, 0]
            if series.kx is not None and series.kx.ndim > 1
            else (
                series.kx if series.kx is not None else np.arange(par.nkx0, dtype=float)
            )
        )
        kx_axis = np.array([kx_1d[k] if k < len(kx_1d) else float(k) for k in kxind])
        _geom_out = state.series.geom
        C_xy = (
            _geom_out.C_xy
            if _geom_out is not None and _geom_out.C_xy is not None
            else 1.0
        )

        rho_str = get_var_string(state, 0, rhostr=True)
        time_unit = get_var_string(state, 0, time=True, units=True)
        time_ounit = get_var_string(state, -1, time=True, ounit=True)

        spec_select = state.spec_select or list(range(state.n_spec_sel))

        for isp_idx, sp in enumerate(spec_select):
            species_figs = []
            shear_avg = float(np.mean(shear_rate[:, isp_idx]))
            state.species[sp].name if sp < len(state.species) else f"sp{sp}"

            # Number of plot rows
            n_rows = 2  # time trace + spectra
            if apar:
                n_rows += 1  # magnetic shear fluct trace
            if sum(abs(v) for v in i["fft_range"]) > 0:
                n_rows += 1  # FFT contour

            fig, axes = plt.subplots(n_rows, 1, figsize=(10, 4 * n_rows))
            if n_rows == 1:
                axes = [axes]
            row = 0

            # --- Shearing rate time trace ---
            ax = axes[row]
            row += 1
            ax.plot(time, shear_rate[:, isp_idx], "C0")
            ax.axhline(shear_avg, color="C3", linestyle="--", alpha=0.7)
            ax.text(
                0.02,
                0.1,
                f"<shear>_t = {rm0es(shear_avg, prec=3)} {time_ounit}",
                transform=ax.transAxes,
                color="C3",
                fontsize=10,
            )
            ax.set_xlabel(time_unit)
            ax.set_ylabel(r"$\langle\omega_E^2\rangle_{k_x}^{1/2}$")
            var_label = get_var_string(state, i["var"], fancy=True)
            ax.set_title(f"{var_label} shearing rate")

            shear_fluc_avg: float = 0.0
            shfl_kx: np.ndarray = np.zeros(nkxind)
            # --- Magnetic shear fluctuations ---
            if apar:
                shear_fluc = np.array(i["shear_fluc_steps"])
                shear_fluc_avg = float(np.mean(shear_fluc))

                ax = axes[row]
                row += 1
                ax.plot(time, shear_fluc, "C0")
                ax.axhline(shear_fluc_avg, color="C3", linestyle="--", alpha=0.7)
                ax.text(
                    0.02,
                    0.1,
                    f"<shear_fluc>_t = {rm0es(shear_fluc_avg, prec=3)} {time_ounit}",
                    transform=ax.transAxes,
                    color="C3",
                    fontsize=10,
                )
                ax.set_xlabel(time_unit)
                ax.set_ylabel(r"$\langle s^2\rangle_{k_x}^{1/2}$")
                ax.set_title(r"Magnetic shear fluctuations $s = qR \partial_x B_y$")

                print(
                    f"Zonal: shearing rate: {rm0es(shear_avg)}, "
                    f"magn. shearing fluctuation: {rm0es(shear_fluc_avg)}"
                )
            else:
                print(f"Zonal: shearing rate: {rm0es(shear_avg)}")

            # --- kx spectra ---
            ax = axes[row]
            row += 1

            # Time-averaged |phi_zonal(kx)|
            phi_zfl_kx = np.zeros(nkxind)
            for ikx in range(nkxind):
                phi_zfl_kx[ikx] = (
                    int_tabulated(
                        time,
                        np.abs(phi_zfl[:, ikx, isp_idx]),
                    )
                    / T_
                )

            # Shearing rate kx spectrum
            shear_kx = np.zeros(nkxind)
            for ikx in range(nkxind):
                kx_val = (
                    kx_1d[kxind[ikx]] if kxind[ikx] < len(kx_1d) else float(kxind[ikx])
                )
                shear_t = np.abs(kx_val**2 / C_xy * phi_zfl[:, ikx, isp_idx])
                shear_kx[ikx] = int_tabulated(time, shear_t) / T_

            nonzero = kx_axis != 0
            if np.any(nonzero):
                ax.semilogy(
                    kx_axis[nonzero],
                    phi_zfl_kx[nonzero],
                    "C0",
                    label=f"{var_label} zonal",
                )
                ax.semilogy(
                    kx_axis[nonzero], shear_kx[nonzero], "C1", label=r"$\omega_E(k_x)$"
                )

            if apar:
                apar_zfl = np.array(i["apar_zfl_steps"])  # (n_steps, nkxind)
                apar_zfl_kx = np.zeros(nkxind)
                for ikx in range(nkxind):
                    apar_zfl_kx[ikx] = (
                        int_tabulated(time, np.abs(apar_zfl[:, ikx])) / T_
                    )
                # Magnetic shear fluctuation kx spectrum: |kx^2 * q0 * apar_zfl|
                shfl_kx = np.zeros(nkxind)
                for ikx in range(nkxind):
                    kx_val = (
                        kx_1d[kxind[ikx]]
                        if kxind[ikx] < len(kx_1d)
                        else float(kxind[ikx])
                    )
                    shfl_t = np.abs(kx_val**2 * par.q0 * apar_zfl[:, ikx])
                    shfl_kx[ikx] = int_tabulated(time, shfl_t) / T_
                if np.any(nonzero):
                    ax.semilogy(
                        kx_axis[nonzero],
                        apar_zfl_kx[nonzero],
                        "C3",
                        label=r"$A_{\parallel,\mathrm{zonal}}$",
                    )

            ax.set_xlabel(f"$k_x$ {rho_str}")
            ax.set_ylabel("zonal potential / rate")
            ax.set_title(r"$\langle |\cdot| \rangle_t$ spectra")
            ax.legend(fontsize="small")

            print(f"rms(shear_tavg) = {rm0es(np.sqrt(np.sum(np.abs(shear_kx) ** 2)))}")

            # --- FFT contour ---
            if sum(abs(v) for v in i["fft_range"]) > 0 and n_steps > 2:
                ax = axes[row]
                row += 1

                # Windowed FFT of phi_zonal for each kx
                n_fft = n_steps
                dt_avg = T_ / (n_steps - 1) if n_steps > 1 else 1.0
                freqs = np.fft.fftshift(np.fft.fftfreq(n_fft, d=dt_avg)) * 2 * np.pi

                phi_fft = np.zeros((nkxind, n_fft))
                for ikx in range(nkxind):
                    sig = phi_zfl[:, ikx, isp_idx]
                    # Hanning window
                    window = np.hanning(n_steps)
                    windowed = sig * window
                    spectrum = np.abs(np.fft.fftshift(np.fft.fft(windowed))) ** 2
                    # Normalize per kx mode
                    spec_max = np.max(spectrum)
                    if spec_max > 0:
                        spectrum /= spec_max
                    phi_fft[ikx, :] = spectrum

                # Frequency range
                yrange = [freqs[0], freqs[-1]]
                if i["fft_range"][0] != -1:
                    yrange[0] = i["fft_range"][0]
                if i["fft_range"][1] != -1:
                    yrange[1] = i["fft_range"][1]

                freq_mask = (freqs >= yrange[0]) & (freqs <= yrange[1])
                nonzero_kx = kx_axis != 0
                if np.any(nonzero_kx) and np.sum(freq_mask) > 1:
                    ax.contourf(
                        kx_axis[nonzero_kx],
                        freqs[freq_mask],
                        phi_fft[nonzero_kx][:, freq_mask].T,
                        levels=20,
                        cmap="hot",
                    )
                    ax.set_xlabel(f"$k_x$ {rho_str}")
                    ax.set_ylabel(f"$\\omega$ [{time_ounit}]")
                    ax.set_title(f"Norm. frequency spectrum of {var_label} zonal")

            # --- Corrtime shearing rate correction ---
            # cf. Phys. Plasmas, Vol. 6, p. 923
            shear_corr_kx = None
            shear_corr_avg = None
            if i["corrtime"] >= 0 and n_steps > 3:
                corrtime = i["corrtime"]

                # "Measure" frequency of Re[phi_zonal] by searching for extrema
                om_f_av = np.zeros(nkxind)
                for ikx in range(nkxind):
                    # Time series of real part of phi_zonal
                    temp = np.real(phi_zfl[:, ikx, isp_idx])
                    # Numerical derivative: DERIV(time, temp)
                    datder = np.gradient(temp, time)

                    n_extr = 0
                    t_av = 0.0
                    t_last = 0.0
                    # Search for sign changes in derivative (extrema)
                    for tind in range(1, n_steps - 2):
                        if (datder[tind] >= 0 and datder[tind + 1] < 0) or (
                            datder[tind] <= 0 and datder[tind + 1] > 0
                        ):
                            n_extr += 1
                            if n_extr > 1:
                                t_av += time[tind] - t_last
                            t_last = time[tind]

                    if n_extr > 1:
                        # Average angular frequency = pi / (average half-period)
                        om_f_av[ikx] = np.pi / (t_av / (n_extr - 1))
                    else:
                        om_f_av[ikx] = 0.0

                # Calculate corrected shearing rate kx spectrum
                shear_corr_kx = np.zeros(nkxind)
                for ikx in range(nkxind):
                    F = (om_f_av[ikx] * corrtime) ** 2
                    corr_fac = ((1 + 3 * F) ** 2 + 4 * F**3) ** 0.25 / (
                        (1 + F) * (1 + 4 * F) ** 0.5
                    )
                    kx_val = (
                        kx_1d[kxind[ikx]]
                        if kxind[ikx] < len(kx_1d)
                        else float(kxind[ikx])
                    )
                    shear_corr_t = np.abs(
                        kx_val**2 / C_xy * phi_zfl[:, ikx, isp_idx] * corr_fac
                    )
                    shear_corr_kx[ikx] = int_tabulated(time, shear_corr_t) / T_

                # Calculate time-resolved corrected shearing rate
                shear_corr = np.zeros(n_steps)
                for tind in range(n_steps):
                    temp_kx = np.zeros(nkxind)
                    for ikx in range(nkxind):
                        F = (om_f_av[ikx] * corrtime) ** 2
                        corr_fac = ((1 + 3 * F) ** 2 + 4 * F**3) ** 0.25 / (
                            (1 + F) * (1 + 4 * F) ** 0.5
                        )
                        kx_val = (
                            kx_1d[kxind[ikx]]
                            if kxind[ikx] < len(kx_1d)
                            else float(kxind[ikx])
                        )
                        temp_kx[ikx] = (
                            np.abs(
                                kx_val**2
                                / C_xy
                                * phi_zfl[tind, ikx, isp_idx]
                                * corr_fac
                            )
                            ** 2
                        )
                    shear_corr[tind] = np.sqrt(np.sum(temp_kx))
                shear_corr_avg = int_tabulated(time, shear_corr) / T_

                print(f"shearing rate: {rm0es(shear_avg)}")
                print(f"Corrected shearing rate: {rm0es(shear_corr_avg)}")

                # Create additional figure for corrtime correction plots
                fig_corr, axes_corr = plt.subplots(2, 1, figsize=(10, 8))

                # Plot 1: "Measured" frequencies
                ax_freq = axes_corr[0]
                ax_freq.plot(kx_axis, om_f_av, "o", color="C0")
                ax_freq.axhline(0, color="black", linewidth=0.5)
                ax_freq.set_xlabel(f"$k_x$ {rho_str}")
                ax_freq.set_ylabel(f"$\\omega_f$ / ({time_ounit})")
                ax_freq.set_title('"Measured" freq. for shearing rate correction')
                ax_freq.text(
                    0.02,
                    0.95,
                    f"$t_{{corr}}$ = {rm0es(corrtime, prec=3)} {time_ounit}",
                    transform=ax_freq.transAxes,
                    fontsize=10,
                    va="top",
                )

                # Plot 2: Corrected vs uncorrected shearing rate kx spectrum
                ax_shear = axes_corr[1]
                nonzero = kx_axis != 0
                if np.any(nonzero):
                    ax_shear.semilogy(
                        kx_axis[nonzero],
                        shear_kx[nonzero],
                        "C0",
                        label=r"$|\omega_E|(k_x)$",
                    )
                    ax_shear.semilogy(
                        kx_axis[nonzero],
                        shear_corr_kx[nonzero],
                        "C1",
                        label=r"$|\omega_{E,\mathrm{corr}}|(k_x)$",
                    )
                ax_shear.set_xlabel(f"$k_x$ {rho_str}")
                ax_shear.set_ylabel(f"$|\\omega|$ / ({time_ounit})")
                ax_shear.set_title("Corrected and uncorrected shearing rate")
                ax_shear.legend(fontsize="small")
                ax_shear.text(
                    0.02,
                    0.05,
                    f"$\\langle|\\omega_{{E,corr}}|\\rangle_t$ = "
                    f"{rm0es(shear_corr_avg, prec=3)} {time_ounit}",
                    transform=ax_shear.transAxes,
                    fontsize=10,
                    color="C1",
                )

                fig_corr.tight_layout()
                species_figs.append((fig_corr, "_corrtime"))

            # --- Write data ---
            if apar:
                write_dat(
                    state,
                    self.name,
                    np.column_stack(
                        [time, shear_rate[:, isp_idx], np.array(i["shear_fluc_steps"])]
                    ),
                    species=[sp],
                    header=["t", "shear. rate", "shear fluct."],
                    comment_lines=[
                        "avg. values:",
                        f"{get_var_string(state, i['var'])} "
                        f"shearing rate: {rm0es(shear_avg)}",
                        f"magn. shear fluct: {rm0es(shear_fluc_avg)}",
                    ],
                )
                write_dat(
                    state,
                    self.name,
                    np.column_stack([kx_axis, shear_kx, shfl_kx]),
                    species=[sp],
                    header=["kx", "shear. rate", "shear fluct."],
                    comment_lines=["averaged over time"],
                    append=True,
                )
            else:
                write_dat(
                    state,
                    self.name,
                    np.column_stack([time, shear_rate[:, isp_idx]]),
                    species=[sp],
                    header=["t", "shear. rate"],
                    comment_lines=[
                        "avg. values:",
                        f"shearing rate: {rm0es(shear_avg)}",
                    ],
                )
                write_dat(
                    state,
                    self.name,
                    np.column_stack([kx_axis, shear_kx]),
                    species=[sp],
                    header=["kx", "shear. rate"],
                    comment_lines=["averaged over time"],
                    append=True,
                )

            # Write corrected shearing rate data if corrtime correction was applied
            if shear_corr_kx is not None and shear_corr_avg is not None:
                write_dat(
                    state,
                    self.name,
                    np.column_stack([kx_axis, shear_corr_kx]),
                    species=[sp],
                    header=["kx", "shear. corr."],
                    comment_lines=[
                        f"Used corr. time of {rm0es(i['corrtime'])} for correction",
                        f"New corrected avg. shearing rate: {rm0es(shear_corr_avg)}",
                    ],
                    append=True,
                )

            fig.tight_layout()
            species_figs.append((fig, ""))
            save_all_figures(state, species_figs, self.name, species=[sp])
