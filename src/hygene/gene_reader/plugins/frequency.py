"""Frequency diagnostic plugin.

Transpiled from IDL prog/frequency.pro (772 lines).

Computes frequencies and growth rates from GENE simulation data using
two methods:
  - Phase mode: dphase/dt = log(phi(t)/phi(t-dt)) gives gamma + i*omega
  - FFT mode: Fourier transform of phi(t) to extract dominant frequencies

Results are plotted as a function of ky (and optionally kx-resolved).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from hygene.gene_reader.core.state import DiagState
from hygene.gene_reader.lib.mom_lib import fft_format
from hygene.gene_reader.lib.tools import get_var_string, rm0es
from hygene.gene_reader.plugins.base import (
    DiagInfo,
    DiagnosticPlugin,
    DiagType,
    ExternalVar,
)


def _idl_median(arr: np.ndarray) -> float:
    """IDL-compatible median: for even N, return sorted[N//2] (upper middle).

    IDL's MEDIAN without /EVEN returns the upper of the two central values
    for even-length arrays, while numpy returns their average.
    """
    clean = arr[~np.isnan(arr)]
    if len(clean) == 0:
        return np.nan
    s = np.sort(clean)
    return float(s[len(s) // 2])


def _idl_median_axis(arr: np.ndarray, axis: int = -1) -> np.ndarray:
    """IDL-compatible median along an axis."""
    return np.apply_along_axis(
        lambda x: _idl_median(x),
        axis,
        arr,
    )


class FrequencyPlugin(DiagnosticPlugin):
    """Frequency and growth rate diagnostic.

    In phase mode, omega and gamma are evaluated using dphase = log(phi(t)/phi(t-dt)).
    Error bars denote one standard deviation. In FFT mode, a direct as well as a
    windowed FFT are used to extract dominant/subdominant frequencies.
    """

    def __init__(self, state: DiagState) -> None:
        super().__init__(state)

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.MOM_LIN,
            title="Frequencies",
            help_text=(
                "In standard mode, frequency and growth rate are "
                "evaluated using dphase = log(phi(t)/phi(t-dt)). "
                "Error bars denote one standard deviation. "
                "In FFT mode (e.g., for nonlinear runs), a direct "
                "as well as a windowed FFT are used to extract "
                "dominant/subdominant frequencies."
            ),
            ext_vars=[
                ExternalVar(
                    "kxind",
                    "kxind",
                    "0",
                ),
                ExternalVar(
                    "kyind",
                    "kyind",
                    "0",
                ),
                ExternalVar(
                    "zind",
                    "zind",
                    "0",
                ),
                ExternalVar(
                    "Gaussian",
                    "Gaussian",
                    "0",
                ),
                ExternalVar(
                    "fftmode",
                    "fftmode",
                    "0",
                ),
                ExternalVar(
                    "weight",
                    "weight",
                    "0",
                ),
            ],
        )

    def init(self) -> None:
        """Initialize the diagnostic.

        Transpiled from IDL frequency_init (lines 33-95).
        """
        par = self.state.par
        i = self.internal_vars
        ev = self.ext_vars

        # Parse external variables
        # In GENE diagnostics, ext_vars default '0' means "use default".
        # For kxind/kyind/zind, the effective default is -1 (all modes/average).
        kxind_raw = ev.get("kxind", 0)
        kyind_raw = ev.get("kyind", 0)
        zind_raw = ev.get("zind", 0)
        kxind = _parse_int_or_list(kxind_raw)
        kyind = _parse_int_or_list(kyind_raw)
        if isinstance(kxind, int) and kxind == 0:
            kxind = -1
        if isinstance(kyind, int) and kyind == 0:
            kyind = -1
        zind = _parse_int_val(zind_raw)
        if zind == 0:
            zind = -1
        fftmode = _parse_int_val(ev.get("fftmode", 0))
        weight = _parse_int_val(ev.get("weight", 0))

        # Gaussian fitting parameters (optional)
        gauss_raw = ev.get("Gaussian", 0)
        gmode, gwidth, grange = _parse_gaussian(gauss_raw)

        # Default kyind: all non-zero ky modes
        show_zonal = False
        if isinstance(kyind, list) and len(kyind) == 1 and kyind[0] < 0:
            kyind_val = kyind[0]
        elif isinstance(kyind, int) and kyind < 0:
            kyind_val = kyind
        else:
            kyind_val = None

        if kyind_val is not None and kyind_val < 0:
            show_zonal = (par.ky0_ind == 0) and par.x_local
            start = max(par.ky0_ind, 1)
            kyind = list(range(start, par.nky0))
        else:
            show_zonal = False
            if isinstance(kyind, int):
                kyind = [kyind]

        # Default kxind
        if isinstance(kxind, int):
            kxind = [kxind]

        resolve_kx = False
        if len(kxind) == 1 and kxind[0] == -3:
            # x-resolved plotting of all modes
            if par.x_local:
                kxind = list(range(par.nkx0 // 2 + 1, par.nkx0)) + list(
                    range(par.nkx0 // 2)
                )
            else:
                kxind = list(range(par.nkx0))
            resolve_kx = True

        manual_kx = all(k >= 0 for k in kxind)

        # Connected mode logic
        connect = False
        if len(kxind) == 1 and kxind[0] == -1 and len(kyind) > 1:
            if par.adapt_lx:
                print(
                    f"{self.name}: cannot plot kx/ky contours if "
                    "adapt_lx is set; averaging over connected modes"
                )
            elif par.x_local:
                connect = True

        if len(kxind) == 1 and kxind[0] in (-1, -2):
            kxind = list(range(par.nkx0))

        # Store internal variables
        i["connect"] = connect
        i["gmode"] = gmode
        i["gwidth"] = gwidth
        i["grange"] = grange
        i["resolve_kx"] = resolve_kx
        i["manual_kx"] = manual_kx
        i["kxind"] = np.array(kxind, dtype=int)
        i["kyind"] = np.array(kyind, dtype=int)
        i["zind"] = zind
        i["fftmode"] = fftmode
        i["weight"] = weight
        i["show_zonal"] = show_zonal
        i["time_data"] = []
        i["data_list"] = []
        i["zon_data_list"] = []

        # Request data: variable 0 = phi
        if par.x_local:
            fft_format(self.state, kxky=[0])
        else:
            fft_format(self.state, sxky=[0])

    def loop(self) -> None:
        """Accumulate phi data at each time step.

        Transpiled from IDL frequency_loop (lines 99-121).
        """
        par = self.state.par
        i = self.internal_vars
        mom_struct = self.state.mom_struct

        if mom_struct is None:
            return

        kxind = i["kxind"]
        kyind = i["kyind"]
        zind = i["zind"]

        # Get phi data (species 0, variable 0)
        key = (0, 0)
        if par.x_local:
            arr = mom_struct.kxky.get(key)
        else:
            arr = mom_struct.sxky.get(key)

        if arr is None:
            return

        # Extract data at selected indices
        if zind == -1:
            # All z points (for later averaging)
            data = arr[np.ix_(kxind, kyind, np.arange(par.nz0))].copy()
        else:
            data = arr[np.ix_(kxind, kyind, [zind])].copy()

        i["time_data"].append(float(self.state.mom_time))
        i["data_list"].append(data.astype(np.complex128))

        # Zonal mode data
        if i["show_zonal"]:
            zon_dat = arr[1 : par.nx0 // 2, 0, :].copy()
            i["zon_data_list"].append(zon_dat)

    def output(self) -> None:
        """Produce frequency / growth rate output.

        Transpiled from IDL frequency_output (lines 125-771).
        """

        i = self.internal_vars
        par = self.state.par
        series = self.state.series

        step_count = self.state.series.step_count
        if step_count <= 2:
            print(
                f"{self.name}: < 3 time points is insufficient "
                "for calculation of time derivatives"
            )
            return

        kxind = i["kxind"]
        kyind = i["kyind"]
        nkxind = len(kxind)
        nkyind = len(kyind)
        nzind = 1 if i["zind"] != -1 else par.nz0

        # Stack accumulated data
        time = np.array(i["time_data"])
        # data shape: (n_steps, nkxind, nkyind, nzind)
        data = np.stack(i["data_list"], axis=-1)
        # data is (nkxind, nkyind, nzind, n_steps) from stack
        data.shape[-1]

        # Connected mode parameter
        if i["connect"]:
            if par.n_conn > 0:
                bigN = par.n_conn
            elif abs(par.shat) > 1e-3:
                geom = series.geom
                C_y = geom.C_y if geom is not None else 1.0
                x0 = par.x0
                scale = C_y * par.q0 / x0 if x0 != 0.0 else 1.0
                bigN = round(float(abs(par.shat) * par.lx * par.kymin * scale))
            else:
                bigN = 1
        else:
            bigN = 1

        if not i["fftmode"]:
            self._output_phase(
                time,
                data,
                kxind,
                kyind,
                nkxind,
                nkyind,
                nzind,
                bigN,
                step_count,
            )
        else:
            self._output_fft(
                time,
                data,
                kxind,
                kyind,
                nkxind,
                nkyind,
                nzind,
                bigN,
                step_count,
            )

    def _output_phase(
        self,
        time: np.ndarray,
        data: np.ndarray,
        kxind: np.ndarray,
        kyind: np.ndarray,
        nkxind: int,
        nkyind: int,
        nzind: int,
        bigN: int,
        step_count: int,
    ) -> None:
        """Phase derivative method for omega/gamma.

        Transpiled from IDL frequency_output phase mode (lines 156-427).
        """

        par = self.state.par
        series = self.state.series
        i = self.internal_vars
        geom = series.geom

        n_steps = step_count - 1

        # Get Jacobian weights for z-averaging
        if nzind > 1 and geom is not None and geom.jac_norm is not None:
            jac_norm = geom.jac_norm  # shape (nz0,) or (nkx0, nz0)
        else:
            jac_norm = None

        omega_all = np.full((n_steps, nkyind), np.nan)
        gamma_all = np.full((n_steps, nkyind), np.nan)
        omega_err = np.full(nkyind, np.nan)
        gamma_err = np.full(nkyind, np.nan)
        if i["resolve_kx"]:
            omega_avg = np.full((nkxind, nkyind), np.nan)
            gamma_avg = np.full((nkxind, nkyind), np.nan)
        else:
            omega_avg = np.full(nkyind, np.nan)
            gamma_avg = np.full(nkyind, np.nan)

        dt = time[1:] - time[:-1]

        kx_data_idx: np.ndarray = np.array([], dtype=int)
        kx_conn: np.ndarray = np.array([], dtype=int)
        for y in range(nkyind):
            # Determine kx indices for this ky (connected modes)
            if i["connect"]:
                ky_idx = kyind[y]
                step = abs(bigN) * ky_idx
                if step == 0:
                    step = 1
                n_pos = (par.nkx0 - par.nkx0 // 2 - 1) // step + 1
                kx_pos = np.arange(n_pos) * step
                if len(kx_pos) >= 2:
                    kx_neg = par.nkx0 - kx_pos[1:]
                    kx_conn = np.concatenate([kx_pos, kx_neg[::-1]])
                else:
                    kx_conn = kx_pos
                nkx_eff = len(kx_conn)
            elif not i["resolve_kx"]:
                kx_conn = kxind.copy()
                # Remove Nyquist mode if nkx0 is even
                if par.nkx0 % 2 == 0:
                    kx_conn = kx_conn[kx_conn != par.nkx0 // 2]
                nkx_eff = len(kx_conn)
            else:
                kx_conn = np.roll(kxind, par.nkx0 // 2 - 1) if par.x_local else kxind
                nkx_eff = len(kx_conn)

            if i["manual_kx"]:
                kx_conn = np.arange(nkx_eff)

            # Extract data for this ky: need to map kx_conn indices
            # data shape: (nkxind, nkyind, nzind, n_steps_total)
            # kxind maps the data's first axis to physical kx indices
            # We need to find which data indices correspond to kx_conn
            if i["connect"] or not i["resolve_kx"]:
                kx_data_idx_list: list[int] = []
                for kx in kx_conn:
                    where = np.where(kxind == kx)[0]
                    if len(where) > 0:
                        kx_data_idx_list.append(where[0])
                kx_data_idx = np.array(kx_data_idx_list, dtype=int)
                if len(kx_data_idx) == 0:
                    continue
                nkx_eff = len(kx_data_idx)
                data_ky = data[kx_data_idx, y, :, :]  # (nkx_eff, nzind, n_steps)
            else:
                data_ky = data[:, y, :, :]  # (nkxind, nzind, n_steps)

            # Compute dphase/dt = log(phi(t)/phi(t-dt)) / dt
            data_old = data_ky[:, :, :-1]  # (nkx, nz, n_steps)
            data_new = data_ky[:, :, 1:]

            with np.errstate(divide="ignore", invalid="ignore"):
                log_ratio = np.log(data_new / data_old)

            if i["weight"]:
                # Amplitude-weighted average
                weights = np.abs(data_old)
                if i["resolve_kx"]:
                    # Average over z, keep kx
                    numer = np.nansum(log_ratio * weights, axis=1)
                    denom = np.nansum(weights, axis=1)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        dphase = numer / denom / dt[np.newaxis, :]
                else:
                    numer = np.nansum(np.nansum(log_ratio * weights, axis=0), axis=0)
                    denom = np.nansum(np.nansum(weights, axis=0), axis=0)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        dphase = numer / denom / dt
            else:
                # Unweighted with Jacobian
                if nzind > 1 and jac_norm is not None:
                    if jac_norm.ndim == 1:
                        jac_w = jac_norm[np.newaxis, :, np.newaxis] / par.nz0
                    else:
                        jac_w = (
                            jac_norm[
                                kx_data_idx if not i["resolve_kx"] else slice(None),
                                :,
                                np.newaxis,
                            ]
                            / par.nz0
                        )
                else:
                    jac_w = 1.0

                if i["resolve_kx"]:
                    # Average over z, keep kx resolved
                    dphase = np.nansum(log_ratio * jac_w, axis=1) / dt[np.newaxis, :]
                else:
                    # Average over kx and z
                    dphase = np.nansum(np.nansum(log_ratio * jac_w, axis=0), axis=0) / (
                        dt * nkx_eff
                    )

            if i["resolve_kx"]:
                omega_avg[:, y] = _idl_median_axis(np.imag(dphase), axis=-1)
                gamma_avg[:, y] = _idl_median_axis(np.real(dphase), axis=-1)
            else:
                omega_t = np.imag(dphase)
                gamma_t = np.real(dphase)

                # Skip amplitude rescalings (large negative gamma spikes)
                rescale_mask = gamma_t * dt < -10
                if np.any(rescale_mask):
                    print(f"{self.name}: skipped rescaled amplitudes for gamma")
                    gamma_t[rescale_mask] = np.nan

                omega_all[:, y] = omega_t
                gamma_all[:, y] = gamma_t
                omega_avg[y] = _idl_median(omega_t)
                gamma_avg[y] = _idl_median(gamma_t)
                omega_err[y] = np.nanstd(omega_t, ddof=1) / np.sqrt(nzind * nkx_eff)
                gamma_err[y] = np.nanstd(gamma_t, ddof=1) / np.sqrt(nzind * nkx_eff)

        # --- Plotting ---
        title = self.info().title
        time_unit = get_var_string(self.state, -1, time=True, ounit=True)
        rhostr = get_var_string(self.state, 0, rhostr=True)

        # Nyquist frequency limit
        dt_max = np.max(time[1:] - time[:-1])
        limit = np.pi / dt_max

        if i["resolve_kx"]:
            self._plot_phase_resolved(
                omega_avg,
                gamma_avg,
                time_unit,
                rhostr,
                title,
                limit,
            )
        else:
            self._plot_phase_averaged(
                time,
                omega_all,
                gamma_all,
                omega_avg,
                gamma_avg,
                omega_err,
                gamma_err,
                kyind,
                nkyind,
                time_unit,
                rhostr,
                title,
                limit,
            )

    def _plot_phase_averaged(
        self,
        time: np.ndarray,
        omega_all: np.ndarray,
        gamma_all: np.ndarray,
        omega_avg: np.ndarray,
        gamma_avg: np.ndarray,
        omega_err: np.ndarray,
        gamma_err: np.ndarray,
        kyind: np.ndarray,
        nkyind: int,
        time_unit: str,
        rhostr: str,
        title: str,
        limit: float,
    ) -> None:
        """Plot phase mode results averaged over kx."""
        import matplotlib.pyplot as plt
        from hygene.gene_reader.output.device import save_all_figures, write_dat

        series = self.state.series
        ky_vals = series.ky[kyind] if series.ky is not None else kyind.astype(float)

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        n_steps = omega_all.shape[0]
        time_plot = time[:n_steps]

        # Top-left: omega time trace
        ax = axes[0, 0]
        for y in range(nkyind):
            ax.plot(time_plot, omega_all[:, y], label=f"ky={rm0es(ky_vals[y])}")
        ax.axhline(0, color="gray", linewidth=0.5)
        ax.axhline(limit, color="red", linewidth=2, alpha=0.4, label="Nyquist")
        ax.axhline(-limit, color="red", linewidth=2, alpha=0.4)
        ax.set_xlabel(f"t [{time_unit}]")
        ax.set_ylabel(f"$\\omega$ [{time_unit}$^{{-1}}$]")
        ax.set_title(title)
        if nkyind <= 10:
            ax.legend(fontsize="x-small", loc="best")

        # Top-right: omega vs ky (median + error bars)
        ax = axes[0, 1]
        if nkyind > 1:
            ax.errorbar(
                ky_vals,
                omega_avg,
                yerr=omega_err,
                fmt="o-",
                capsize=3,
                color="C0",
                markersize=4,
            )
            ax.axhline(0, color="gray", linewidth=0.5)
            ax.axhline(limit, color="red", linewidth=2, alpha=0.4)
            ax.axhline(-limit, color="red", linewidth=2, alpha=0.4)
            ax.set_xlabel(f"$k_y$ {rhostr}")
            ax.set_ylabel(f"$\\omega$ [{time_unit}$^{{-1}}$]")
            ax.set_title(title)

        # Bottom-left: gamma time trace
        ax = axes[1, 0]
        for y in range(nkyind):
            ax.plot(time_plot, gamma_all[:, y], label=f"ky={rm0es(ky_vals[y])}")
        ax.axhline(0, color="gray", linewidth=0.5)
        ax.set_xlabel(f"t [{time_unit}]")
        ax.set_ylabel(f"$\\gamma$ [{time_unit}$^{{-1}}$]")
        ax.set_title(title)
        if nkyind <= 10:
            ax.legend(fontsize="x-small", loc="best")

        # Bottom-right: gamma vs ky (median + error bars)
        ax = axes[1, 1]
        if nkyind > 1:
            ax.errorbar(
                ky_vals,
                gamma_avg,
                yerr=gamma_err,
                fmt="o-",
                capsize=3,
                color="C1",
                markersize=4,
            )
            ax.axhline(0, color="gray", linewidth=0.5)
            ax.set_xlabel(f"$k_y$ {rhostr}")
            ax.set_ylabel(f"$\\gamma$ [{time_unit}$^{{-1}}$]")
            ax.set_title(title)

        fig.tight_layout()

        # Print summary
        print(f"{self.name}: median (gamma,omega):")
        print(f"{'ky':>7s} {'gamma':>9s} {'omega':>9s}")
        for y in range(nkyind):
            print(f"{ky_vals[y]:7.3f} {gamma_avg[y]:9.3f} {omega_avg[y]:9.3f}")

        # Write .dat file
        commentline = f"Nyquist frequency: {rm0es(limit)}"
        if self.internal_vars["weight"]:
            commentline += ", amplitude weighted"
        dat = np.column_stack(
            [
                ky_vals,
                gamma_avg,
                omega_avg,
                gamma_err,
                omega_err,
            ]
        )
        write_dat(
            self.state,
            self.name,
            dat,
            header=["ky", "gamma", "omega", "g_err", "o_err"],
            comment_lines=[commentline],
        )

        save_all_figures(self.state, fig, self.name)

    def _plot_phase_resolved(
        self,
        omega_avg: np.ndarray,
        gamma_avg: np.ndarray,
        time_unit: str,
        rhostr: str,
        title: str,
        limit: float,
    ) -> None:
        """Plot phase mode results with kx resolution."""
        import matplotlib.pyplot as plt
        from hygene.gene_reader.output.device import save_all_figures, write_dat

        par = self.state.par
        series = self.state.series
        i = self.internal_vars
        kxind = i["kxind"]
        kyind = i["kyind"]
        nkyind = len(kyind)
        ky_vals = series.ky[kyind] if series.ky is not None else kyind.astype(float)

        # Build x-axis (kx or x)
        if par.x_local:
            if series.kx is not None:
                xaxis = series.kx[: 2 * par.nkx0 - par.nkx0 // 2 * 2 - 1, kyind[0]]
            else:
                xaxis = np.arange(len(kxind), dtype=float)
            xlabel = f"$k_x$ {rhostr}"
        else:
            xaxis = np.arange(par.nkx0) * series.dx - 0.5 * series.lx
            xlabel = f"x / {rhostr}"

        sort_idx = np.argsort(xaxis)
        xaxis = xaxis[sort_idx]

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        if nkyind == 1:
            axes[0].plot(xaxis, omega_avg[sort_idx, 0], "o-", markersize=3)
            axes[0].set_xlabel(xlabel)
            axes[0].set_ylabel(f"$\\omega$ [{time_unit}$^{{-1}}$]")
            axes[0].set_title(title)

            axes[1].plot(xaxis, gamma_avg[sort_idx, 0], "o-", markersize=3)
            axes[1].set_xlabel(xlabel)
            axes[1].set_ylabel(f"$\\gamma$ [{time_unit}$^{{-1}}$]")
            axes[1].set_title(title)
        else:
            # Contour plots
            for ax_idx, (field, ylabel) in enumerate(
                [
                    (omega_avg[sort_idx, :], f"$\\omega$ [{time_unit}$^{{-1}}$]"),
                    (gamma_avg[sort_idx, :], f"$\\gamma$ [{time_unit}$^{{-1}}$]"),
                ]
            ):
                ax = axes[ax_idx]
                cf = ax.contourf(xaxis, ky_vals, field.T, levels=20, cmap="RdBu_r")
                fig.colorbar(cf, ax=ax, label=ylabel)
                ax.set_xlabel(xlabel)
                ax.set_ylabel(f"$k_y$ {rhostr}")
                ax.set_title(ylabel)

        fig.tight_layout()

        # Write .dat file
        commentline = f"kx average; Nyquist frequency: {rm0es(limit)}"
        dat = np.column_stack(
            [
                ky_vals,
                np.nansum(gamma_avg, axis=0),
                np.nansum(omega_avg, axis=0),
            ]
        )
        write_dat(
            self.state,
            self.name,
            dat,
            header=["ky", "gamma", "omega"],
            comment_lines=[commentline],
        )

        # Per-ky kx-resolved output
        if series.kx is not None:
            kx_vals = series.kx[kxind, 0]
        else:
            kx_vals = kxind.astype(float)
        for j in range(nkyind):
            dat_kx = np.column_stack(
                [
                    kx_vals,
                    gamma_avg[:, j],
                    omega_avg[:, j],
                ]
            )
            write_dat(
                self.state,
                self.name,
                dat_kx,
                header=["kx", "gamma", "omega"],
                comment_lines=[f"kx resolved for ky={rm0es(ky_vals[j])}"],
                append=True,
            )

        save_all_figures(self.state, fig, self.name)

    def _output_fft(
        self,
        time: np.ndarray,
        data: np.ndarray,
        kxind: np.ndarray,
        kyind: np.ndarray,
        nkxind: int,
        nkyind: int,
        nzind: int,
        bigN: int,
        step_count: int,
    ) -> None:
        """FFT method for frequency extraction.

        Transpiled from IDL frequency_output FFT mode (lines 428-767).
        """
        from typing import Any as _Any
        from typing import cast as _cast

        import matplotlib.pyplot as plt
        from hygene.gene_reader.output.device import save_all_figures, write_dat
        from scipy.interpolate import interp1d

        par = self.state.par
        series = self.state.series
        i = self.internal_vars
        geom = series.geom

        n_freqs = 2  # max number of frequencies to find
        twin_frac = 0.25  # window fraction
        twin_overlap = 0.5

        rhostr = get_var_string(self.state, 0, rhostr=True)
        time_unit = get_var_string(self.state, -1, time=True, ounit=True)
        phi_label = get_var_string(self.state, 0, fancy=True)

        # Prepare equidistant time interpolation
        time_range = time[-1] - time[0]
        n_steps_new = round(1.5 * step_count)
        # Round up to next power of 2
        base2 = 2
        while n_steps_new > base2:
            base2 *= 2
        n_steps_new = base2

        time_new = time[0] + np.arange(n_steps_new) * (time_range / (n_steps_new - 1.0))
        n_steps_win = int(n_steps_new * twin_frac)
        if n_steps_win < 4:
            n_steps_win = 4
        window_range = time_new[n_steps_win - 1] - time_new[0]

        # Frequency axes
        omega = (
            2.0 * np.pi / time_range * (-n_steps_new // 2 + 1 + np.arange(n_steps_new))
        )
        omega_win = (
            2.0
            * np.pi
            / window_range
            * (-n_steps_win // 2 + 1 + np.arange(n_steps_win))
        )

        print(
            f"{self.name}: min/max omega for direct FFT: "
            f"{rm0es(omega[n_steps_new // 2])}, {rm0es(omega[-1])}"
        )
        print(
            f"{self.name}: min/max omega for windowed FFT: "
            f"{rm0es(omega_win[n_steps_win // 2])}, {rm0es(omega_win[-1])}"
        )

        1 if i["resolve_kx"] else nkxind
        fftdata_win = np.zeros((nkxind, nkyind, n_steps_win))
        omega_max = np.zeros((2, n_freqs, nkxind, nkyind))
        omega_moms = np.zeros((nkxind, nkyind))

        # Jacobian weights
        if nzind > 1 and geom is not None and geom.jac_norm is not None:
            jac_norm = geom.jac_norm
        else:
            jac_norm = None

        # Hanning window
        hanning = np.hanning(n_steps_win)

        # Per-(kx, ky) FFT plots
        n_spectra = 0
        kx_conn: np.ndarray = np.array([], dtype=int)

        for iky in range(nkyind):
            # Connected mode indices
            if i["connect"]:
                ky_idx = kyind[iky]
                step = abs(bigN) * ky_idx
                if step == 0:
                    step = 1
                n_pos = (par.nkx0 - par.nkx0 // 2 - 1) // step + 1
                kx_pos = np.arange(n_pos) * step
                if len(kx_pos) >= 2:
                    kx_neg = par.nkx0 - kx_pos[1:]
                    kx_conn = np.concatenate([kx_pos, kx_neg[::-1]])
                else:
                    kx_conn = kx_pos
                len(kx_conn)

            kx_loop_end = nkxind if i["resolve_kx"] else 1

            for ikx in range(kx_loop_end):
                # Extract and interpolate data
                if i["connect"]:
                    kx_data_idx = []
                    for kx in kx_conn:
                        where = np.where(kxind == kx)[0]
                        if len(where) > 0:
                            kx_data_idx.append(where[0])
                    kx_data_idx = np.array(kx_data_idx, dtype=int)
                    raw = data[kx_data_idx, iky, :, :]  # (nkx, nz, n_steps)
                elif i["resolve_kx"]:
                    raw = data[ikx : ikx + 1, iky, :, :]
                else:
                    raw = data[:, iky, :, :]  # (nkxind, nz, n_steps)

                nkx_eff = raw.shape[0]

                # Interpolate to equidistant time grid
                data_ip = np.zeros((nkx_eff, nzind, n_steps_new), dtype=np.complex128)
                for jkx in range(nkx_eff):
                    for jz in range(nzind):
                        f_re = interp1d(
                            time,
                            np.real(raw[jkx, jz, :]),
                            kind="linear",
                            fill_value=_cast(_Any, "extrapolate"),
                        )
                        f_im = interp1d(
                            time,
                            np.imag(raw[jkx, jz, :]),
                            kind="linear",
                            fill_value=_cast(_Any, "extrapolate"),
                        )
                        data_ip[jkx, jz, :] = f_re(time_new) + 1j * f_im(time_new)

                # Direct FFT: |FFT(phi)|^2, averaged over kx and z
                fft_raw = np.fft.fft(data_ip, axis=2)
                power = np.abs(fft_raw) ** 2

                jac_w: np.ndarray | None = None
                if nzind > 1 and jac_norm is not None:
                    if jac_norm.ndim == 1:
                        jac_w = jac_norm[np.newaxis, :, np.newaxis]
                    else:
                        jac_w = np.ones((nkx_eff, nzind, 1))
                    power = power * jac_w

                fftdata = np.fft.fftshift(np.sum(np.sum(power, axis=0), axis=0))
                fftdata /= nkx_eff * nzind

                # Windowed FFT with Hanning window
                step_start = 0
                step_end = n_steps_win
                n_windows = 0

                fftdata_win_local = np.zeros(n_steps_win)

                while step_end <= n_steps_new:
                    windowed = (
                        data_ip[:, :, step_start:step_end]
                        * hanning[np.newaxis, np.newaxis, :]
                    )
                    fft_win = np.fft.fft(windowed, axis=2)
                    power_win = np.abs(fft_win) ** 2

                    if nzind > 1 and jac_norm is not None and jac_w is not None:
                        power_win = power_win * jac_w

                    fftdata_win_local += np.fft.fftshift(
                        np.sum(np.sum(power_win, axis=0), axis=0)
                    )

                    step_shift = int(n_steps_win * (1.0 - twin_overlap))
                    if step_shift < 1:
                        step_shift = 1
                    step_start += step_shift
                    step_end += step_shift
                    n_windows += 1

                if n_windows > 0:
                    fftdata_win_local /= nkx_eff * nzind * n_windows

                fftdata_win[ikx, iky, :] = fftdata_win_local

                # Find dominant frequencies via spline interpolation
                try:
                    from scipy.interpolate import make_interp_spline

                    n_spline = max(200, n_steps_win * 2)
                    omega_spline = np.linspace(omega_win[0], omega_win[-1], n_spline)
                    spl = make_interp_spline(omega_win, fftdata_win_local, k=3)
                    fft_spline = spl(omega_spline)
                    fft_spline = np.maximum(fft_spline, 0)

                    # Find local maxima
                    dt1 = fft_spline[1:-1] - fft_spline[:-2]
                    dt2 = fft_spline[1:-1] - fft_spline[2:]
                    max_locs = np.where((dt1 > 0) & (dt2 > 0))[0] + 1
                    if len(max_locs) > 0:
                        max_vals = fft_spline[max_locs]
                        max_omegas = omega_spline[max_locs]
                        # Filter small maxima
                        big_enough = max_vals >= 0.05 * np.max(max_vals)
                        max_vals = max_vals[big_enough]
                        max_omegas = max_omegas[big_enough]
                        # Sort by amplitude
                        sort_idx = np.argsort(-max_vals)
                        max_vals = max_vals[sort_idx]
                        max_omegas = max_omegas[sort_idx]
                        n_max = min(len(max_vals), n_freqs)
                        omega_max[0, :n_max, ikx, iky] = max_omegas[:n_max]
                        omega_max[1, :n_max, ikx, iky] = max_vals[:n_max]

                    # First moment
                    total_power = np.trapezoid(fft_spline, omega_spline)
                    if total_power > 0:
                        omega_moms[ikx, iky] = (
                            np.trapezoid(omega_spline * fft_spline, omega_spline)
                            / total_power
                        )
                except Exception:
                    pass

                # Print dominant frequencies
                ky_val = (
                    series.ky[kyind[iky]]
                    if series.ky is not None
                    else float(kyind[iky])
                )
                for jf in range(n_freqs):
                    if omega_max[1, jf, ikx, iky] > 0:
                        kx_str = ""
                        if i["resolve_kx"] and series.kx is not None:
                            kx_str = f", kx={rm0es(series.kx[kxind[ikx], 0])}"
                        print(
                            f"   {jf + 1}. frequency (windowed FFT, "
                            f"ky={rm0es(ky_val)}{kx_str}): "
                            f"{rm0es(omega_max[0, jf, ikx, iky])}"
                        )

                # Spectrum plot for each (kx, ky)
                n_spectra += 1

        # --- Summary plots ---
        ky_vals = series.ky[kyind] if series.ky is not None else kyind.astype(float)

        # Per-(kx/ky) spectrum plot: show a representative subset
        n_show = min(nkyind, 6)
        ky_show_idx = np.linspace(0, nkyind - 1, n_show, dtype=int)
        fig_spec, axes_spec = plt.subplots(
            n_show,
            1,
            figsize=(8, 3 * n_show),
            squeeze=False,
            sharex=False,
        )
        for plot_idx, iky in enumerate(ky_show_idx):
            ax = axes_spec[plot_idx, 0]
            ikx = 0  # representative kx
            ax.plot(
                omega_win, fftdata_win[ikx, iky, :], color="C1", label="Windowed FFT"
            )
            ax.axvline(0, color="gray", linewidth=0.5)
            for jf in range(n_freqs):
                if omega_max[1, jf, ikx, iky] > 0:
                    ax.axvline(
                        omega_max[0, jf, ikx, iky],
                        color="C3",
                        linestyle="--",
                        alpha=0.7,
                    )
            if omega_moms[ikx, iky] != 0:
                ax.axvline(
                    omega_moms[ikx, iky],
                    color="C4",
                    alpha=0.7,
                    label="1st moment",
                )
            ax.set_ylabel("|$\\phi$|$^2$")
            ax.set_title(f"$k_y$ {rhostr}={rm0es(ky_vals[iky])}")
            ax.legend(fontsize="x-small")
        axes_spec[-1, 0].set_xlabel(f"$\\omega$ [{time_unit}$^{{-1}}$]")
        fig_spec.tight_layout()
        save_all_figures(self.state, [(fig_spec, "_spectra")], self.name)

        # Omega vs ky summary plot
        if nkyind > 1:
            fig_sum, axes_sum = plt.subplots(1, 2, figsize=(12, 5))

            # Left: dominant frequencies vs ky
            ax = axes_sum[0]
            for jf in range(n_freqs):
                om_vals = omega_max[0, jf, 0, :]
                mask = omega_max[1, jf, 0, :] > 0
                if np.any(mask):
                    ax.plot(
                        ky_vals[mask],
                        om_vals[mask],
                        "o-",
                        markersize=4,
                        label=f"{jf + 1}. mode",
                    )
            om_mom = omega_moms[0, :]
            mask_mom = om_mom != 0
            if np.any(mask_mom):
                ax.plot(
                    ky_vals[mask_mom],
                    om_mom[mask_mom],
                    "s--",
                    markersize=4,
                    label="1st moment",
                )
            ax.axhline(0, color="gray", linewidth=0.5)
            ax.set_xlabel(f"$k_y$ {rhostr}")
            ax.set_ylabel(f"$\\omega$ [{time_unit}$^{{-1}}$]")
            ax.set_title(self.info().title)
            ax.legend(fontsize="small")

            # Right: contour plot of spectral energy
            ax = axes_sum[1]
            # Normalize each ky column by its maximum
            fft_plot = fftdata_win[0, :, :].copy()
            for iky in range(nkyind):
                win_max = np.max(fft_plot[iky, :])
                if win_max > 0:
                    fft_plot[iky, :] /= win_max

            ky_vals[ky_vals > 0] if np.any(ky_vals > 0) else ky_vals
            ky_mask = ky_vals > 0
            if np.sum(ky_mask) >= 2:
                cf = ax.contourf(
                    ky_vals[ky_mask],
                    omega_win,
                    fft_plot[ky_mask, :].T,
                    levels=20,
                    cmap="hot_r",
                )
                fig_sum.colorbar(cf, ax=ax)
                ax.axhline(0, color="white", linewidth=0.5)
                ax.set_xlabel(f"$k_y$ {rhostr}")
                ax.set_ylabel(f"$\\omega$ [{time_unit}$^{{-1}}$]")
                ax.set_title(f"$\\langle|{phi_label}|^2\\rangle$")

            fig_sum.tight_layout()
            save_all_figures(self.state, [(fig_sum, "_summary")], self.name)

        # Write .dat file with dominant frequencies
        if not i["resolve_kx"]:
            headers = ["ky"]
            cols = [ky_vals]
            for jf in range(n_freqs):
                headers.append(f"{jf + 1}._mode")
                cols.append(omega_max[0, jf, 0, :])
            headers.append("first_moment")
            cols.append(omega_moms[0, :])
            dat = np.column_stack(cols)
            write_dat(
                self.state,
                self.name,
                dat,
                header=headers,
                comment_lines=[f"kxind = {' '.join(str(k) for k in kxind)}"],
                append=True,
            )

        # Write 2D data (ky, omega) for contour reproduction
        if nkyind > 1:
            write_dat(
                self.state,
                self.name,
                np.column_stack([ky_vals]),
                header=["ky"],
                comment_lines=["Axes for 2D plot of phi**2: ky and omega"],
                append=True,
            )
            write_dat(
                self.state,
                self.name,
                np.column_stack([omega_win]),
                header=["omega"],
                append=True,
            )
            write_dat(
                self.state,
                self.name,
                fftdata_win[0, :, :].T,
                header=[f"ky={rm0es(ky_vals[j])}" for j in range(nkyind)],
                comment_lines=["Data for 2D plot: phi(omega)**2 for given ky"],
                append=True,
            )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parse_int_val(val: Any) -> int:
    """Parse a value to integer."""
    if isinstance(val, (list, np.ndarray)):
        return int(val[0]) if len(val) > 0 else 0
    try:
        return int(val)
    except (ValueError, TypeError):
        return 0


def _parse_int_or_list(val: Any) -> list[int] | int:
    """Parse a value to int or list of ints."""
    if isinstance(val, (list, np.ndarray)):
        return [int(v) for v in val]
    if isinstance(val, str):
        val = val.strip()
        if "," in val:
            return [int(v.strip()) for v in val.split(",")]
        if ":" in val:
            parts = val.split(":")
            return list(range(int(parts[0]), int(parts[1]) + 1))
        try:
            return int(val)
        except ValueError:
            return -1
    try:
        return int(val)
    except (ValueError, TypeError):
        return -1


def _parse_gaussian(val: Any) -> tuple[int, float, list[float]]:
    """Parse Gaussian fitting parameter.

    Returns (gmode, gwidth, grange) where:
    - gmode=0: off
    - gmode=1: plot Gaussian with given width
    - gmode=2: fit Gaussian in given [min,max] range
    """
    if isinstance(val, (list, np.ndarray)):
        if len(val) == 1:
            v = float(val[0])
            if v == 0:
                return 0, 0.0, [0.0, 0.0]
            return 1, v, [0.0, 0.0]
        elif len(val) == 2:
            return 2, 0.0, [float(val[0]), float(val[1])]
        return 0, 0.0, [0.0, 0.0]
    try:
        scalar = float(val)
        if scalar == 0:
            return 0, 0.0, [0.0, 0.0]
        return 1, scalar, [0.0, 0.0]
    except (ValueError, TypeError):
        return 0, 0.0, [0.0, 0.0]
