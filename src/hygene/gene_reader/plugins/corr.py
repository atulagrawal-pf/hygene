"""Spatial/temporal cross-correlation diagnostic plugin.

Transpiled from IDL prog/corr.pro (~525 lines).

Computes spatial (x, y) or temporal cross-correlation functions for pairs of fluctuating
quantities. For spatial correlations, the result is a 2-D correlation function C(dx, dy)
normalized by the rms of both fields. For temporal correlations, a 1-D correlation
function C(dt) is computed. Both modes report correlation lengths/times at the 1/e decay
point.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from hygene.gene_reader.lib.mom_lib import fft_format
from hygene.gene_reader.lib.tools import TimeAverage, get_var_string, rm0es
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


def _get_var_label(state: Any, var: int, fancy: bool = False) -> str:
    """Get label for a variable index, including special variables.

    Special variables:
        -1: B_x (from Apar)
        -2: B_y (from Apar)
        -3: E_x (from phi)
        -4: E_y (from phi)
    """
    if var == -1:
        return r"$B_x$" if fancy else "B_x"
    elif var == -2:
        return r"$B_y$" if fancy else "B_y"
    elif var == -3:
        return r"$E_x$" if fancy else "E_x"
    elif var == -4:
        return r"$E_y$" if fancy else "E_y"
    else:
        return get_var_string(state, var, fancy=fancy)


def _parse_int_list(value: Any) -> list[int]:
    if isinstance(value, (list, np.ndarray)):
        return [int(v) for v in value]
    if isinstance(value, str):
        parts = value.replace("[", "").replace("]", "").split(",")
        return [int(v.strip()) for v in parts if v.strip()]
    return [int(value)]


class CorrPlugin(DiagnosticPlugin):
    """Spatial/temporal cross-correlation diagnostic.

    Computes the correlation function between two field/moment variables. In spatial
    mode, correlations are evaluated in the x-y plane. In temporal mode, the time-lagged
    correlation function is computed.
    """

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.MOM_NL,
            title="Correlations (x/y,t)",
            help_text=(
                "Computes spatial (x,y) or temporal cross-correlation "
                "functions for pairs of fluctuating quantities."
            ),
            ext_vars=[
                ExternalVar(
                    "var1",
                    "first variable (see variable list; -1 for B_x, "
                    "-2 for B_y, -3 for E_x, -4 for E_y); default: phi",
                    "0",
                ),
                ExternalVar(
                    "var2",
                    "second variable(s) (same options as var1); default: density",
                    "0",
                ),
                ExternalVar(
                    "zind",
                    "index of z plane, -1 for average; default: nz0/2",
                    "0",
                ),
                ExternalVar(
                    "tcorr",
                    "time correlation mode (sets zind=-1); default: 0",
                    "0",
                ),
                ExternalVar(
                    "delzonal",
                    "remove zonal component before correlation; default: 0",
                    "0",
                ),
            ],
        )

    def init(self) -> None:
        par = self.state.par
        ev = self.ext_vars

        var1 = _parse_int(ev.get("var1", 0))

        var2_raw = ev.get("var2", 0)
        if isinstance(var2_raw, (int, float)) and int(var2_raw) == 0:
            var2 = [par.n_fields]
        else:
            var2 = _parse_int_list(var2_raw)

        all_vars = [var1] + var2

        # Check if magnetic field components are requested but Apar unavailable
        needs_bxy = any(v in (-1, -2) for v in all_vars)
        if needs_bxy and par.n_fields < 2:
            print(f"Skipping {self.name}: nonexistent magnetic fields requested")
            self.selected = False
            return

        zind_raw = ev.get("zind", 0)
        if isinstance(zind_raw, (int, float)) and int(zind_raw) == 0:
            zind = [par.nz0 // 2]
        else:
            zind_list = _parse_int_list(zind_raw)
            if zind_list[0] == -1:
                zind = list(range(par.nz0))
            else:
                zind = zind_list

        tcorr = bool(_parse_int(ev.get("tcorr", 0)))
        delzonal = bool(_parse_int(ev.get("delzonal", 0)))

        if tcorr:
            zind = list(range(par.nz0))

        self.internal_vars.update(
            {
                "var1": var1,
                "var2": var2,
                "zind": zind,
                "tcorr": tcorr,
                "delzonal": delzonal,
                "corr_tavg": TimeAverage(),
                "dat1_t_list": [],
                "dat2_t_list": {iv: [] for iv in range(len(var2))},
                "time_list": [],
            }
        )

        # Determine which base field data to request
        # Special vars: -1=B_x (from Apar), -2=B_y (from Apar),
        #               -3=E_x (from phi), -4=E_y (from phi)
        needs_apar = any(v in (-1, -2) for v in all_vars)
        needs_phi_deriv = any(v in (-3, -4) for v in all_vars)

        # Regular vars (non-negative)
        regular_vars = [v for v in all_vars if v >= 0]

        # Always request kxky for special variables (need k-space derivatives)
        if needs_apar or needs_phi_deriv:
            kxky_vars = []
            if needs_apar:
                kxky_vars.append(1)  # Apar
            if needs_phi_deriv:
                kxky_vars.append(0)  # phi
            fft_format(self.state, kxky=kxky_vars)

        # Request data for regular variables
        if regular_vars:
            if delzonal:
                fft_format(self.state, kxky=regular_vars)
            else:
                fft_format(self.state, sxsy=regular_vars)

    def loop(self) -> None:
        state = self.state
        par = state.par
        mom = state.mom_struct
        if mom is None:
            return

        i = self.internal_vars
        var1 = i["var1"]
        var2_list = i["var2"]
        zind = i["zind"]
        tcorr = i["tcorr"]
        delzonal = i["delzonal"]
        nz = len(zind)
        n_spec = state.n_spec_sel
        nvar2 = len(var2_list)
        geom = state.series.geom

        # Jacobian for z-averaging
        if not tcorr and nz > 1 and geom is not None and geom.jac_norm is not None:
            jac = geom.jac_norm[zind]
            jac_3d = jac[np.newaxis, np.newaxis, :]
        else:
            jac_3d = 1.0

        # Per-step correlation array for TimeAverage accumulation
        step_corr_xy: np.ndarray | None = None
        if not tcorr:
            step_corr_xy = np.zeros((par.nx0, par.ny0, nvar2, n_spec))

        for isp in range(n_spec):
            # Get var1 data in real space
            data1 = self._get_real_space_data(mom, isp, var1, zind, delzonal, par, geom)
            if data1 is None:
                continue

            if tcorr:
                if isp == 0:
                    i["dat1_t_list"].append(np.real(data1).copy())

            for iv, v2 in enumerate(var2_list):
                if v2 != var1:
                    data2 = self._get_real_space_data(
                        mom,
                        isp,
                        v2,
                        zind,
                        delzonal,
                        par,
                        geom,
                    )
                    if data2 is None:
                        continue
                else:
                    data2 = data1

                if not tcorr:
                    # Spatial correlation via FFT-based method
                    d1 = np.real(data1)
                    d2 = np.real(data2)

                    # Compute correlation using FFT for efficiency
                    corr_norm = np.sqrt(np.sum(d1**2 * jac_3d) * np.sum(d2**2 * jac_3d))
                    if corr_norm < 1e-30:
                        continue

                    # FFT-based circular correlation
                    d1_weighted = d1 * jac_3d
                    if nz > 1:
                        # Sum over z after shifting
                        d1_2d = np.sum(d1_weighted, axis=2)
                        d2_2d = np.sum(d2, axis=2)
                    else:
                        d1_2d = d1_weighted[:, :, 0]
                        d2_2d = d2[:, :, 0]

                    # FFT-based correlation matching IDL convention:
                    # C(dx,dy) = sum d1(x)*d2(x+dx,y+dy)
                    ft1 = np.fft.fft2(d1_2d)
                    ft2 = np.fft.fft2(d2_2d)
                    corr_xy = np.real(np.fft.ifft2(np.conj(ft1) * ft2))
                    corr_xy = np.fft.fftshift(corr_xy) / corr_norm

                    assert step_corr_xy is not None
                    step_corr_xy[:, :, iv, isp] = corr_xy

                else:
                    # Store data for temporal correlation
                    i["dat2_t_list"][iv].append(np.real(data2).copy())

        i["time_list"].append(state.mom_time)

        if not tcorr:
            assert step_corr_xy is not None
            i["corr_tavg"].add(state.mom_time, step_corr_xy)

    def _get_real_space_data(
        self,
        mom: Any,
        isp: int,
        var: int,
        zind: list[int],
        delzonal: bool,
        par: Any,
        geom: Any,
    ) -> np.ndarray | None:
        """Extract real-space data for a variable at given z indices.

        Special variable codes:
            -1: B_x = i * ky * Apar
            -2: B_y = -i * kx * Apar
            -3: E_x = i * kx * phi
            -4: E_y = i * ky * phi
        """
        series = self.state.series
        nkx = par.nkx0
        nky = par.nky0
        nz = len(zind)

        # Handle special variables (derived fields)
        if var < 0:
            # Get ky and kx arrays
            ky_arr = series.ky if series.ky is not None else np.arange(nky, dtype=float)
            kx_arr = series.kx if series.kx is not None else np.arange(nkx, dtype=float)

            # kx is 2D (nkx0, nky0) or 1D
            if kx_arr.ndim > 1:
                kx_1d = kx_arr[:, 0]
            else:
                kx_1d = kx_arr

            # Build 3D k-arrays for broadcasting
            ky_3d = np.broadcast_to(
                ky_arr[np.newaxis, :nky, np.newaxis], (nkx, nky, nz)
            )
            kx_3d = np.broadcast_to(kx_1d[:nkx, np.newaxis, np.newaxis], (nkx, nky, nz))

            if var == -1:  # B_x = i * ky * Apar
                apar = mom.kxky.get((0, 1))
                if apar is None:
                    return None
                data_kxky = 1j * ky_3d * apar[:, :, zind]

            elif var == -2:  # B_y = -i * kx * Apar
                apar = mom.kxky.get((0, 1))
                if apar is None:
                    return None
                data_kxky = -1j * kx_3d * apar[:, :, zind]

            elif var == -3:  # E_x = i * kx * phi
                phi = mom.kxky.get((0, 0))
                if phi is None:
                    return None
                data_kxky = 1j * kx_3d * phi[:, :, zind]

            elif var == -4:  # E_y = i * ky * phi
                phi = mom.kxky.get((0, 0))
                if phi is None:
                    return None
                data_kxky = 1j * ky_3d * phi[:, :, zind]

            else:
                return None

            d = data_kxky.copy()

            # Remove zonal component if requested
            if delzonal and geom is not None and geom.jac_norm is not None:
                jac_z = geom.jac_norm[zind]
                zonal_avg = np.sum(
                    d[:, 0:1, :] * jac_z[np.newaxis, np.newaxis, :] / nz,
                    axis=2,
                    keepdims=True,
                )
                d[:, 0:1, :] -= zonal_avg

            # Transform to real space via 2D inverse FFT
            temp = np.zeros((nkx, 2 * nky, nz), dtype=complex)
            temp[:, :nky, :] = d[:, :nky, :]
            # Mirror for negative ky (Hermitian symmetry)
            for y in range(1, nky):
                temp[:, 2 * nky - y, :] = np.conj(d[:, y, :])

            result = np.fft.ifft2(temp, axes=(0, 1))
            return result[: par.nx0, : par.ny0, :]

        # Handle regular variables (var >= 0)
        if delzonal:
            data_kxky = mom.kxky.get((isp, var))
            if data_kxky is None:
                return None

            d = data_kxky[:, :, zind].copy()

            # Remove zonal component (ky=0 mode averaged over z)
            if geom is not None and geom.jac_norm is not None:
                jac_z = geom.jac_norm[zind]
                zonal_avg = np.sum(
                    d[:, 0:1, :] * jac_z[np.newaxis, np.newaxis, :] / nz,
                    axis=2,
                    keepdims=True,
                )
                d[:, 0:1, :] -= zonal_avg

            # Transform to real space via 2D inverse FFT
            temp = np.zeros((nkx, 2 * nky, nz), dtype=complex)
            temp[:, :nky, :] = d[:, :nky, :]
            # Mirror for negative ky
            for y in range(1, nky):
                temp[:, 2 * nky - y, :] = np.conj(d[:, y, :])

            result = np.fft.ifft2(temp, axes=(0, 1))
            return result[: par.nx0, : par.ny0, :]
        else:
            data_sxsy = mom.sxsy.get((isp, var))
            if data_sxsy is None:
                return None
            return data_sxsy[:, :, zind]

    def output(self) -> None:
        import matplotlib.pyplot as plt

        state = self.state
        par = state.par
        series = state.series
        i = self.internal_vars

        var1 = i["var1"]
        var2_list = i["var2"]
        len(var2_list)
        tcorr = i["tcorr"]

        if not i["time_list"]:
            print(f"{self.name}: no data collected")
            return

        var1_label = _get_var_label(state, var1, fancy=True)
        var1_plain = _get_var_label(state, var1, fancy=False)
        rho_str = get_var_string(state, 0, rhostr=True)

        spec_select = state.spec_select or list(range(par.n_spec))
        n_steps = len(i["time_list"])
        time = np.array(i["time_list"])

        if not tcorr:
            # Spatial correlation
            if i["corr_tavg"].n_steps < 1:
                print(f"{self.name}: no spatial correlation data")
                return

            corr_xy = i["corr_tavg"].get_average()

            xaxis = (np.arange(par.nx0) - par.nx0 // 2) * par.dx
            yaxis = (np.arange(par.ny0) - par.ny0 // 2) * par.dy

            zstr = (
                "z avg."
                if len(i["zind"]) == par.nz0
                else (
                    f"z={rm0es(par.z[i['zind'][0]], prec=3)}"
                    if par.z is not None
                    else f"z={i['zind'][0]}"
                )
            )

            for isp in range(state.n_spec_sel):
                sp = spec_select[isp] if isp < len(spec_select) else isp
                species_figs = []

                fig, axes = plt.subplots(2, 1, figsize=(8, 10))

                # x-cut at y=0
                ax_x = axes[0]
                ax_x.axhline(0, color="gray", linewidth=0.5)
                ax_x.axvline(0, color="gray", linewidth=0.5)

                for iv, v2 in enumerate(var2_list):
                    v2_label = _get_var_label(state, v2, fancy=True)
                    v2_plain = _get_var_label(state, v2, fancy=False)
                    corr_x = corr_xy[:, par.ny0 // 2, iv, isp]
                    ax_x.plot(xaxis, corr_x, label=f"{var1_label} x {v2_label}")

                    # Compute correlation length in x
                    lam_x = _correlation_length(
                        corr_x,
                        par.nx0 // 2,
                        par.lx / par.nx0,
                    )
                    if np.isfinite(lam_x):
                        ax_x.axhline(
                            1.0 / np.e,
                            color="gray",
                            linewidth=0.5,
                            linestyle="--",
                        )
                        ax_x.axvline(
                            lam_x,
                            color=f"C{iv}",
                            linewidth=0.5,
                            linestyle="--",
                        )

                ax_x.set_xlabel(r"$\Delta x$")
                ax_x.set_ylabel(r"$C(\Delta x, 0)$")
                ax_x.set_title(f"Spatial correlation ({zstr})")
                ax_x.legend(fontsize="small")

                # y-cut at x=0
                ax_y = axes[1]
                ax_y.axhline(0, color="gray", linewidth=0.5)
                ax_y.axvline(0, color="gray", linewidth=0.5)

                for iv, v2 in enumerate(var2_list):
                    v2_label = _get_var_label(state, v2, fancy=True)
                    corr_y = corr_xy[par.nx0 // 2, :, iv, isp]
                    ax_y.plot(yaxis, corr_y, label=f"{var1_label} x {v2_label}")

                    lam_y = _correlation_length(
                        corr_y,
                        par.ny0 // 2,
                        par.ly / par.ny0,
                    )
                    if np.isfinite(lam_y):
                        ax_y.axhline(
                            1.0 / np.e,
                            color="gray",
                            linewidth=0.5,
                            linestyle="--",
                        )
                        ax_y.axvline(
                            lam_y,
                            color=f"C{iv}",
                            linewidth=0.5,
                            linestyle="--",
                        )

                    lam_x = _correlation_length(
                        corr_xy[:, par.ny0 // 2, iv, isp],
                        par.nx0 // 2,
                        par.lx / par.nx0,
                    )
                    print(f"lambda_x,y = {rm0es(lam_x)},{rm0es(lam_y)} {rho_str}")

                ax_y.set_xlabel(r"$\Delta y$")
                ax_y.set_ylabel(r"$C(0, \Delta y)$")
                ax_y.legend(fontsize="small")

                fig.tight_layout()
                species_figs.append((fig, ""))

                # Data output — full 2D correlation matrix (matches IDL)
                for iv, v2 in enumerate(var2_list):
                    v2_plain = _get_var_label(state, v2, fancy=False)
                    dat = np.column_stack([xaxis, corr_xy[:, :, iv, isp]])
                    header = ["corr/y="] + [rm0es(y) for y in yaxis]
                    write_dat(
                        state,
                        self.name,
                        dat,
                        species=[sp],
                        header=header,
                        comment_lines=[
                            f"corr_xy: {var1_plain} x {v2_plain}",
                        ],
                        append=(iv > 0),
                    )

                save_all_figures(state, species_figs, self.name, species=[sp])

        else:
            # Temporal correlation
            if not i["dat1_t_list"] or n_steps < 2:
                print(f"{self.name}: insufficient data for temporal correlation")
                return

            dat1_all = np.array(i["dat1_t_list"])  # (n_steps, nx, ny, nz)

            nz = len(i["zind"])
            geom = series.geom
            jac_rebin = (
                geom.jac_norm[i["zind"]] / nz
                if geom is not None and geom.jac_norm is not None
                else np.ones(nz) / nz
            )

            for isp in range(state.n_spec_sel):
                sp = spec_select[isp] if isp < len(spec_select) else isp
                species_figs = []

                fig, ax = plt.subplots(figsize=(8, 5))

                dt_arr: np.ndarray = np.zeros(n_steps)
                corr_t: np.ndarray = np.zeros(n_steps)
                for iv, v2 in enumerate(var2_list):
                    v2_label = _get_var_label(state, v2, fancy=True)
                    v2_plain = _get_var_label(state, v2, fancy=False)

                    dat2_all = np.array(i["dat2_t_list"][iv])

                    # Compute temporal correlation
                    corr_t = np.zeros(n_steps)
                    for t in range(n_steps):
                        shifted_idx = (np.arange(n_steps) + t) % n_steps
                        corr_sum = 0.0
                        for s in range(n_steps):
                            d1 = dat1_all[s]
                            d2 = dat2_all[shifted_idx[s]]
                            # Sum over x, y, then weighted sum over z
                            for iz in range(nz):
                                corr_sum += (
                                    np.sum(d1[:, :, iz] * d2[:, :, iz]) * jac_rebin[iz]
                                )
                        corr_t[t] = corr_sum

                    # Normalize
                    norm1 = 0.0
                    norm2 = 0.0
                    for s in range(n_steps):
                        for iz in range(nz):
                            norm1 += np.sum(dat1_all[s, :, :, iz] ** 2) * jac_rebin[iz]
                            norm2 += np.sum(dat2_all[s, :, :, iz] ** 2) * jac_rebin[iz]
                    corr_norm = np.sqrt(norm1 * norm2)
                    if corr_norm > 0:
                        corr_t /= corr_norm

                    dt_arr = time - time[0]
                    ax.plot(dt_arr, corr_t, label=f"{var1_label} x {v2_label}")

                    # Find correlation time (1/e decay)
                    if v2 == var1:
                        tcorr_val = _correlation_time_1d(corr_t, dt_arr)
                        if np.isfinite(tcorr_val):
                            print(
                                f"The correlation function has decayed to "
                                f"the e-th part at t = {rm0es(tcorr_val)}"
                            )
                            ax.axhline(
                                1.0 / np.e,
                                color="gray",
                                linewidth=0.5,
                                linestyle="--",
                            )
                            ax.axvline(
                                tcorr_val,
                                color=f"C{iv}",
                                linewidth=0.5,
                                linestyle="--",
                            )

                ax.axhline(0, color="gray", linewidth=0.5)
                ax.set_xlabel(r"$\Delta t$")
                ax.set_ylabel(r"$C(\Delta t)$")
                ax.set_ylim(0, 1)
                ax.set_title("Temporal correlation")
                ax.legend(fontsize="small")

                fig.tight_layout()
                species_figs.append((fig, ""))

                write_dat(
                    state,
                    self.name,
                    np.column_stack([dt_arr, corr_t]),
                    species=[sp],
                    header=["dt", "C(dt)"],
                    append=(isp > 0),
                )

                save_all_figures(state, species_figs, self.name, species=[sp])


def _correlation_length(
    corr_1d: np.ndarray,
    center: int,
    dx: float,
) -> float:
    """Find 1/e correlation length from the center of a 1-D correlation."""
    eth = 1.0 / np.e
    # Search from center outward
    for x in range(center, len(corr_1d)):
        if corr_1d[x] <= eth * corr_1d[center]:
            # Linear interpolation
            if x > center and corr_1d[x - 1] != corr_1d[x]:
                frac = (eth * corr_1d[center] - corr_1d[x]) / (
                    corr_1d[x - 1] - corr_1d[x]
                )
                return (x - center - frac) * dx
            return float(x - center) * dx
    return float("inf")


def _correlation_time_1d(
    corr_t: np.ndarray,
    dt_arr: np.ndarray,
) -> float:
    """Find the 1/e decay time of a temporal correlation function."""
    eth = 1.0 / np.e
    for t in range(1, len(corr_t)):
        if corr_t[t] <= eth:
            if corr_t[t - 1] != corr_t[t]:
                frac = (eth - corr_t[t]) / (corr_t[t - 1] - corr_t[t])
                return dt_arr[t] - frac * (dt_arr[t] - dt_arr[t - 1])
            return dt_arr[t]
    return float("inf")
