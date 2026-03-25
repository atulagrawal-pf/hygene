"""Amplitude spectra (ky/kx) diagnostic plugin for y-global runs.

Transpiled from IDL prog/spectra_y.pro.

Plots amplitude spectra in ky/kx space, averaged over the remaining spatial coordinates
and time. Computes |A(ky)|^2 and |A(kx)|^2 power spectra from kxsy-format data. Supports
power-law fitting in a user-specified wavenumber range.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from hygene.gene_reader.lib.mom_lib import fft_format
from hygene.gene_reader.lib.tools import TimeAverage, get_var_string, rm0es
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


def _parse_value(value: Any) -> Any:
    """Parse an external variable value into a list or scalar."""
    if isinstance(value, (list, np.ndarray)):
        return list(value)
    if isinstance(value, str):
        parts = value.replace("[", "").replace("]", "").split(",")
        vals = []
        for v in parts:
            v = v.strip()
            if not v:
                continue
            try:
                vals.append(int(v))
            except ValueError:
                try:
                    vals.append(float(v))
                except ValueError:
                    vals.append(v)
        return vals if len(vals) != 1 else vals[0]
    return value


def _parse_int_list(value: Any) -> list[int]:
    """Parse an external variable value into a list of ints."""
    if isinstance(value, (list, np.ndarray)):
        return [int(v) for v in value]
    if isinstance(value, str):
        parts = value.replace("[", "").replace("]", "").split(",")
        return [int(v.strip()) for v in parts if v.strip()]
    return [int(value)]


class SpectraYPlugin(DiagnosticPlugin):
    """Amplitude spectra (ky/kx) for y-global runs.

    Computes and plots |A(ky)|^2 and |A(kx)|^2 power spectra from kxsy-format data,
    averaged over the remaining coordinates and time. Supports optional power-law
    fitting in a user-specified wavenumber range.
    """

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.MOM_GLOBAL,
            title="Amplitude spectra (ky/kx) (y-global)",
            help_text=(
                "Plots amplitude spectra in ky/kx space, averaged over the "
                "remaining spatial coordinates and time."
            ),
            ext_vars=[
                ExternalVar(
                    "vars",
                    "index of the fluctuating quantity to be plotted; "
                    "default: all; negative values for multiplication "
                    "of variable (-var-1) with k",
                    "0",
                ),
                ExternalVar(
                    "kxind",
                    "kx index at which to evaluate ky spectrum; default: average (-1)",
                    "0",
                ),
                ExternalVar(
                    "kyind",
                    "ky index at which to evaluate kx spectrum; default: average (-1)",
                    "0",
                ),
                ExternalVar(
                    "minmax",
                    "plot range; default: [1e-4, 1e12]",
                    "0",
                ),
                ExternalVar(
                    "fit",
                    "relative fit range (2d array); default: no fit",
                    "0",
                ),
            ],
        )

    def init(self) -> None:
        par = self.state.par

        # Parse external variables
        vars_raw = self.ext_vars.get("vars", 0)
        if isinstance(vars_raw, int) and vars_raw == 0:
            vars_raw = None
        else:
            vars_raw = _parse_int_list(vars_raw) if vars_raw else None

        if vars_raw is None or len(vars_raw) < 1:
            if par.beta > 0:
                vars_ = list(range(par.n_moms + par.n_fields))
            else:
                vars_ = [0] + list(range(par.n_fields, par.n_fields + par.n_moms))
        else:
            vars_ = list(vars_raw)

        # Detect negative variables (k-multiplication flag)
        kmult_var = np.zeros(len(vars_), dtype=bool)
        for idx, v in enumerate(vars_):
            if v < 0:
                vars_[idx] = -v - 1
                kmult_var[idx] = True

        # Parse kxind
        kxind_raw = self.ext_vars.get("kxind", 0)
        if isinstance(kxind_raw, (list, np.ndarray)) and len(kxind_raw) >= 1:
            kxind = _parse_int_list(kxind_raw)
        elif isinstance(kxind_raw, int) and kxind_raw != 0:
            kxind = [kxind_raw]
        else:
            kxind = [-1] if par.kx0_ind == 0 else [0]

        # Parse kyind
        kyind_raw = self.ext_vars.get("kyind", 0)
        if isinstance(kyind_raw, (list, np.ndarray)) and len(kyind_raw) >= 1:
            kyind = _parse_int_list(kyind_raw)
        elif isinstance(kyind_raw, int) and kyind_raw != 0:
            kyind = [kyind_raw]
        else:
            kyind = [par.ky0_ind] if par.adapt_lx else [-1]

        if par.adapt_lx:
            print(
                "spectra_y warning: using only kx=0 mode "
                "(without conn.) for ky spectrum"
            )
            kxind = [0]

        # Parse minmax
        minmax_raw = self.ext_vars.get("minmax", 0)
        if isinstance(minmax_raw, (list, np.ndarray)) and len(minmax_raw) >= 2:
            minmax = [float(minmax_raw[0]), float(minmax_raw[1])]
        else:
            minmax = [1e-4, 1e12]

        # Parse fit range
        fit_raw = self.ext_vars.get("fit", 0)
        if isinstance(fit_raw, (list, np.ndarray)) and len(fit_raw) == 2:
            fit = [float(fit_raw[0]), float(fit_raw[1])]
        else:
            fit = [0.0, 0.0]

        self.internal_vars.update(
            {
                "vars": vars_,
                "kmult_var": kmult_var,
                "kxind": kxind,
                "kyind": kyind,
                "fit": fit,
                "minmax": minmax,
                "xsumspec_avg": TimeAverage(),
                "ysumspec_avg": TimeAverage(),
            }
        )

        fft_format(self.state, kxsy=vars_)

    def loop(self) -> None:
        state = self.state
        par = state.par
        mom = state.mom_struct
        if mom is None:
            return

        i = self.internal_vars
        vars_ = i["vars"]
        kxind = i["kxind"]
        kyind = i["kyind"]

        nkxind = len(kxind)
        nkyind = len(kyind)
        nkxpos = max(par.nkx0 // 2 + 1, 1)
        nvars = len(vars_)
        n_spec = state.n_spec_sel
        spec_sel = state.spec_select or list(range(par.n_spec))

        xsumspec = np.zeros((nkxpos, nkyind, nvars, n_spec))
        ysumspec = np.zeros((par.nky0, nkxind, nvars, n_spec))

        for isp in range(n_spec):
            spec_sel[isp] if isp < len(spec_sel) else isp

            for ivar in range(nvars):
                var = vars_[ivar]
                kxsy_data = mom.kxsy.get((isp, var))
                if kxsy_data is None:
                    continue

                # ky spectrum: FFT along y dimension of kxsy data
                # kxsy data shape: (nkx_half*2, ny0, nz0) or similar
                # Take FFT along y (axis=1) to get back to ky representation
                yfftdata = np.fft.fft(kxsy_data[:nkxpos, :, : par.nz0], axis=1)

                # Compute ky power spectrum
                ytempdata = np.zeros(par.nky0)

                # ky=0: kx=0 contributes once, kx>0 contributes twice
                ytempdata[0] = 2.0 * np.sum(
                    np.abs(yfftdata[0, 1 : par.nky0, :]) ** 2
                ) + np.sum(np.abs(yfftdata[0, 0, :]) ** 2)

                # ky>0: sum over all kx and z, combine +ky and -ky
                for iy in range(1, par.nky0):
                    ytempdata[iy] = np.sum(np.abs(yfftdata[:, iy, :]) ** 2) + np.sum(
                        np.abs(yfftdata[:, par.ny0 - iy, :]) ** 2
                    )

                for ikx in range(nkxind):
                    ysumspec[:, ikx, ivar, isp] = ytempdata

                # kx spectrum: sum |data|^2 over ky, average over z
                for iky in range(nkyind):
                    if kyind[iky] == -1:
                        # Average over all ky
                        xtempdata = np.sum(
                            np.abs(kxsy_data[:nkxpos, :, : par.nz0]) ** 2,
                            axis=1,
                        )
                    else:
                        ky_idx = kyind[iky]
                        xtempdata = np.abs(kxsy_data[:nkxpos, ky_idx, : par.nz0]) ** 2

                    xsumspec[:, iky, ivar, isp] = np.sum(xtempdata, axis=1) / par.nz0

        i["xsumspec_avg"].add(state.mom_time, xsumspec)
        i["ysumspec_avg"].add(state.mom_time, ysumspec)

    def output(self) -> None:
        state = self.state
        par = state.par
        series = state.series
        i = self.internal_vars

        xavg: TimeAverage = i["xsumspec_avg"]
        yavg: TimeAverage = i["ysumspec_avg"]

        if xavg.n_steps < 1:
            print("spectra_y: no data collected")
            return

        vars_ = i["vars"]
        kxind = i["kxind"]
        kyind = i["kyind"]
        kmult_var = i["kmult_var"]
        fit = i["fit"]
        minmax = i["minmax"]

        nkxind = len(kxind)
        nkyind = len(kyind)
        len(vars_)
        nkxpos = max(par.nkx0 // 2 + 1, 1)
        n_spec = state.n_spec_sel
        spec_sel = state.spec_select or list(range(par.n_spec))

        # Get time-averaged or time-resolved spectra
        if state.res_steps:
            times_x, xsumspec_all = xavg.get_time_series()
            times_y, ysumspec_all = yavg.get_time_series()
            n_res_steps = len(times_x)
        else:
            xsumspec_all = xavg.get_average()[np.newaxis, ...]
            ysumspec_all = yavg.get_average()[np.newaxis, ...]
            n_res_steps = 1
            times_x = None

        # Color and linestyle arrays (matching IDL convention)
        n_all = par.n_moms + par.n_fields
        colorarr_all = np.arange(n_all) + 1
        linestyle_all = np.zeros(n_all, dtype=int)
        for v in range(6, par.n_moms):
            colorarr_all[v + par.n_fields] = colorarr_all[par.n_fields + (v % 6)]
            linestyle_all[v + par.n_fields] = v // 6

        colorarr_all[vars_]
        linestyle_all[vars_]

        # ky and kx wavenumber arrays
        ky = series.ky if series.ky is not None else np.arange(par.nky0)
        kx_2d = series.kx if series.kx is not None else np.zeros((par.nkx0, 1))
        if kx_2d.ndim == 2:
            kx = kx_2d[: par.nkx0 // 2, 0]
        else:
            kx = kx_2d[: par.nkx0 // 2]

        rho_str = get_var_string(state, 0, rhostr=True)
        var_labels = get_var_string(state, vars_, fancy=True)
        if isinstance(var_labels, str):
            var_labels = [var_labels]

        import matplotlib.pyplot as plt

        for isp in range(n_spec):
            sp = spec_sel[isp] if isp < len(spec_sel) else isp
            state.species[sp] if sp < len(state.species) else None

            # Collect all figures for this species
            all_figs = []

            # ky spectra plots
            for ikx in range(nkxind):
                kx_label = (
                    r"$k_x$ avg."
                    if kxind[ikx] == -1
                    else f"$k_x$ {rho_str}={rm0es(kx[kxind[ikx]], prec=3)}"
                    if kxind[ikx] < len(kx)
                    else f"$k_x$ idx={kxind[ikx]}"
                )

                for n in range(n_res_steps):
                    ydata = ysumspec_all[n, :, ikx, :, isp]  # (nky0, nvars)

                    # Logarithmic ky spectrum
                    if par.nky0 > (1 + int(par.ky0_ind == 0)):
                        fig = _spectra_plot(
                            ky,
                            ydata,
                            var_labels,
                            kmult_var,
                            log=True,
                            title=f"$k_y$ spectrum ({kx_label})",
                            xtitle=f"$k_y$ {rho_str}",
                            ytitle=r"$\langle|A|^2\rangle$",
                            minmax=minmax,
                            fit=fit,
                            xname="ky",
                        )
                        all_figs.append((fig, f"_ky_log_kx{ikx}"))

                    # Linear ky spectrum
                    if par.nky0 > 1:
                        fig = _spectra_plot(
                            ky,
                            ydata,
                            var_labels,
                            kmult_var,
                            log=False,
                            title=f"$k_y$ spectrum ({kx_label})",
                            xtitle=f"$k_y$ {rho_str}",
                            ytitle=r"$\langle|A|^2\rangle$",
                            minmax=minmax,
                            fit=[0.0, 0.0],
                            xname="ky",
                        )
                        all_figs.append((fig, f"_ky_lin_kx{ikx}"))

            # kx spectra plots
            for iky in range(nkyind):
                if kx_2d.ndim == 2 and kyind[iky] >= 0 and kyind[iky] < kx_2d.shape[1]:
                    kx = kx_2d[: par.nkx0 // 2, kyind[iky]]

                ky_label = (
                    r"$k_y$ avg."
                    if kyind[iky] == -1
                    else f"$k_y$ {rho_str}={rm0es(ky[kyind[iky]], prec=3)}"
                    if kyind[iky] < len(ky)
                    else f"$k_y$ idx={kyind[iky]}"
                )

                for n in range(n_res_steps):
                    xdata = xsumspec_all[n, :, iky, :, isp]  # (nkxpos, nvars)

                    # Logarithmic kx spectrum
                    if par.nkx0 // 2 > 1:
                        fig = _spectra_plot(
                            kx,
                            xdata[: len(kx), :],
                            var_labels,
                            kmult_var,
                            log=True,
                            title=f"$k_x$ spectrum ({ky_label})",
                            xtitle=f"$k_x$ {rho_str}",
                            ytitle=r"$\langle|A|^2\rangle$",
                            minmax=minmax,
                            fit=fit,
                            xname="kx",
                        )
                        all_figs.append((fig, f"_kx_log_ky{iky}"))

                    # Linear kx spectrum
                    if par.nkx0 // 2 > 1:
                        fig = _spectra_plot(
                            kx,
                            xdata[: len(kx), :],
                            var_labels,
                            kmult_var,
                            log=False,
                            title=f"$k_x$ spectrum ({ky_label})",
                            xtitle=f"$k_x$ {rho_str}",
                            ytitle=r"$\langle|A|^2\rangle$",
                            minmax=minmax,
                            fit=[0.0, 0.0],
                            xname="kx",
                        )
                        all_figs.append((fig, f"_kx_lin_ky{iky}"))

            # Save all figures for this species
            figs_only = [fig for fig, _ in all_figs]

            # Multi-page PS for PS output
            if state.out_format[3] and figs_only:
                ps_path = save_multipage_ps(state, figs_only, "spectra_y", species=[sp])
                if ps_path:
                    state.series.recent_ps = [ps_path]

            # Individual PNGs if enabled
            if state.out_format[2]:
                for fig, suffix in all_figs:
                    save_figure(
                        state, fig, "spectra_y", species=[sp], suffix=suffix, fmt="png"
                    )

            # Close all figures
            for fig, _ in all_figs:
                plt.close(fig)

            # Data file output
            if dat_output_enabled(state):
                first_block = True
                for n in range(n_res_steps):
                    frame_time = times_x[n] if times_x is not None else None
                    for iky in range(nkyind):
                        xdata = xsumspec_all[n, :, iky, :, isp]
                        dat = np.column_stack([kx[:nkxpos], xdata[: len(kx)]])
                        var_hdr = get_var_string(state, vars_)
                        if isinstance(var_hdr, str):
                            var_hdr = [var_hdr]
                        write_dat(
                            state,
                            "spectra_y",
                            dat,
                            species=[sp],
                            header=["kx"] + var_hdr,
                            comment_lines=[f"kyind = {kyind[iky]}"],
                            append=not first_block,
                            time=frame_time,
                        )
                        first_block = False
                    for ikx in range(nkxind):
                        ydata = ysumspec_all[n, :, ikx, :, isp]
                        dat = np.column_stack([ky, ydata])
                        var_hdr = get_var_string(state, vars_)
                        if isinstance(var_hdr, str):
                            var_hdr = [var_hdr]
                        write_dat(
                            state,
                            "spectra_y",
                            dat,
                            species=[sp],
                            header=["ky"] + var_hdr,
                            comment_lines=[f"kxind = {kxind[ikx]}"],
                            append=True,
                            time=frame_time,
                        )


def _spectra_plot(
    xdata: np.ndarray,
    ydata: np.ndarray,
    var_labels: list[str],
    kmult: np.ndarray,
    *,
    log: bool,
    title: str,
    xtitle: str,
    ytitle: str,
    minmax: list[float],
    fit: list[float],
    xname: str,
) -> Any:
    """Create a single spectrum plot (log or linear).

    Transpiled from IDL spectra_y_plot.

    Parameters
    ----------
    xdata : wavenumber array
    ydata : 2D array (n_k, n_vars)
    var_labels : variable labels for legend
    kmult : boolean array, whether to show k-multiplied spectra
    log : use log-log scaling
    title : plot title
    xtitle : x-axis label
    ytitle : y-axis label
    minmax : [min, max] plot range for log plots
    fit : [low, high] relative fit range (0.0-1.0)
    xname : 'kx' or 'ky' (for fit output)

    Returns
    -------
    matplotlib Figure
    """
    import matplotlib.pyplot as plt

    if ydata.ndim == 1:
        ydata = ydata[:, np.newaxis]

    n_vars = ydata.shape[1]
    ndata = len(xdata)
    colors = [f"C{i % 10}" for i in range(n_vars)]

    fig, ax = plt.subplots(figsize=(8, 5))

    ymax = np.max(ydata)
    ymin = np.min(ydata)

    if ymax > minmax[1]:
        ymax = minmax[1]
    if log and ymin < minmax[0]:
        ymin = minmax[0]

    if log:
        posv = xdata > 0
    else:
        posv = np.ones(ndata, dtype=bool)

    for ivar in range(n_vars):
        label = var_labels[ivar] if ivar < len(var_labels) else f"var {ivar}"
        color = colors[ivar]

        if kmult[ivar]:
            y_plot = xdata[posv] ** 2 * ydata[posv, ivar]
        else:
            y_plot = ydata[posv, ivar]

        ax.plot(
            xdata[posv],
            y_plot,
            color=color,
            label=label,
            marker="o" if kmult[ivar] else None,
            markersize=3 if kmult[ivar] else None,
        )

    if log:
        ax.set_xscale("log")
        ax.set_yscale("log")
        if ymax > 0 and ymin > 0:
            ax.set_ylim(ymin, ymax)

        # Power-law fitting
        if fit[0] != 0.0 or fit[1] != 0.0:
            i_lo = max(0, int(fit[0] * ndata))
            i_hi = min(ndata - 1, int(fit[1] * ndata))
            if i_hi > i_lo:
                print(
                    f"fit results for {title} in range "
                    f"{xname}=[{rm0es(xdata[i_lo])},{rm0es(xdata[i_hi])}]:"
                )
                for ivar in range(n_vars):
                    xfit = xdata[i_lo : i_hi + 1]
                    yfit = ydata[i_lo : i_hi + 1, ivar]
                    mask = (xfit > 0) & (yfit > 0)
                    if np.sum(mask) < 2:
                        continue
                    coeffs = np.polyfit(
                        np.log10(xfit[mask]),
                        np.log10(yfit[mask]),
                        1,
                    )
                    slope = coeffs[0]
                    intercept = coeffs[1]
                    label_str = (
                        var_labels[ivar] if ivar < len(var_labels) else f"var {ivar}"
                    )
                    print(f"<|{label_str}|^2> ~ {xname}^{rm0es(slope, prec=2)}")

                    # Plot fit line
                    i_lo2 = max(0, int(0.75 * fit[0] * ndata))
                    i_hi2 = min(ndata - 1, int(min(1.25 * fit[1], 1.0) * ndata))
                    xfit_ext = xdata[i_lo2 : i_hi2 + 1]
                    mask_ext = xfit_ext > 0
                    if np.any(mask_ext):
                        yfit_line = 10**intercept * xfit_ext[mask_ext] ** slope
                        ax.plot(
                            xfit_ext[mask_ext],
                            yfit_line,
                            color=colors[ivar],
                            linestyle="--",
                            alpha=0.7,
                        )
    else:
        ax.axhline(0, color="black", linewidth=0.5)

    ax.set_xlabel(xtitle)
    ax.set_ylabel(ytitle)
    ax.set_title(title)
    ax.legend(fontsize="small")
    fig.tight_layout()
    return fig
