"""Time trace diagnostic plugin.

Transpiled from IDL prog/timetrace.pro (353 lines).

Draws linear-linear and log-linear plots of the time trace of the real, imaginary, and
absolute value of selected modes and variables. The corresponding kx, ky, and z values
appear in the legend. Data output is produced for the first choice of var, kxind, kyind,
and zind.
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


def _parse_int_list(value: Any) -> list[int]:
    """Parse an external variable value into a list of ints.

    Handles:
        int -> [int]
        "0,1,3" -> [0, 1, 3]
        [0, 1, 3] -> [0, 1, 3]
    """
    if isinstance(value, (list, np.ndarray)):
        return [int(v) for v in value]
    if isinstance(value, str):
        return [int(v.strip()) for v in value.split(",") if v.strip()]
    return [int(value)]


class TimetracePlugin(DiagnosticPlugin):
    """Time trace of selected Fourier modes.

    Plots time traces of the real, imaginary, and absolute value of selected
    field/moment variables at specified (kx, ky, z) modes.
    """

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.MOM_UNI,
            title="Time trace",
            help_text=(
                "Draws a linear-linear and a log-linear plot of the time trace "
                "of the real, imaginary and absolute value of selected modes "
                "and variable. The corresponding kx, ky and z values can be "
                "found in the legend. Data output will only be done for first "
                "choice of var, kxind, kyind and zind."
            ),
            ext_vars=[
                ExternalVar(
                    "var", "index of the fluctuating quantity to be plotted", "0"
                ),
                ExternalVar(
                    "kxind", "index of kx modes to be plotted (0 to nkx0-1)", "0"
                ),
                ExternalVar(
                    "kyind", "index of ky modes to be plotted (0 to nky0-1)", "0"
                ),
                ExternalVar(
                    "zind", "index of z-value to be plotted (-1 = average)", "0"
                ),
                ExternalVar("wsmooth", "smooth window width (0 = off)", "0"),
            ],
        )

    def init(self) -> None:
        par = self.state.par

        # Parse external variable values into lists
        vars_ = _parse_int_list(self.ext_vars.get("var", 0))
        kxind = _parse_int_list(self.ext_vars.get("kxind", 0))
        kyind = _parse_int_list(self.ext_vars.get("kyind", 0))
        zind = _parse_int_list(self.ext_vars.get("zind", 0))
        wsmooth = int(self.ext_vars.get("wsmooth", 0))

        # Default kyind: 1 if ky0_ind is 0 (skip ky=0 zonal mode), else 0
        if not self.ext_vars.get("kyind"):
            kyind = [1 if par.ky0_ind == 0 else 0]

        # Default zind: -1 (z-average)
        if not self.ext_vars.get("zind"):
            zind = [-1]

        self.internal_vars["vars"] = vars_
        self.internal_vars["kxind"] = kxind
        self.internal_vars["kyind"] = kyind
        self.internal_vars["zind"] = zind
        self.internal_vars["wsmooth"] = wsmooth
        self.internal_vars["time_data"] = []
        self.internal_vars["tt_data"] = []

        # Register required FFT format
        if par.x_local:
            fft_format(self.state, kxky=vars_)
        else:
            fft_format(self.state, sxky=vars_)

    def loop(self) -> None:
        par = self.state.par
        mom_struct = self.state.mom_struct
        if mom_struct is None:
            return

        i = self.internal_vars
        vars_ = i["vars"]
        kxind = i["kxind"]
        kyind = i["kyind"]
        zind = i["zind"]

        n_kxind = len(kxind)
        n_kyind = len(kyind)
        n_zind = len(zind)
        n_vars = len(vars_)
        n_spec = self.state.n_spec_sel

        # Allocate step data: shape (n_kxind, n_kyind, n_zind, n_vars, n_spec)
        tt_data = np.zeros((n_kxind, n_kyind, n_zind, n_vars, n_spec), dtype=complex)

        use_kxky = par.x_local
        geom = self.state.series.geom

        for isp in range(n_spec):
            for ivar in range(n_vars):
                key = (isp, vars_[ivar])
                if use_kxky:
                    arr = mom_struct.kxky.get(key)
                else:
                    arr = mom_struct.sxky.get(key)

                if arr is None:
                    continue

                for ikx in range(n_kxind):
                    for iky in range(n_kyind):
                        for ins in range(n_zind):
                            if zind[ins] == -1:
                                # Z-average weighted by jacobian
                                val = complex(0.0, 0.0)
                                for nsi in range(par.nz0):
                                    jac_w = (
                                        geom.jac_norm[nsi]
                                        if geom is not None
                                        and geom.jac_norm is not None
                                        else 1.0
                                    )
                                    val += arr[kxind[ikx], kyind[iky], nsi] * jac_w
                                val /= par.nz0
                                tt_data[ikx, iky, ins, ivar, isp] = val
                            else:
                                tt_data[ikx, iky, ins, ivar, isp] = arr[
                                    kxind[ikx], kyind[iky], zind[ins]
                                ]

        i["time_data"].append(self.state.mom_time)
        i["tt_data"].append(tt_data)

    def output(self) -> None:
        i = self.internal_vars
        state = self.state
        par = state.par

        time_arr = np.array(i["time_data"])
        n_steps = len(time_arr)

        if n_steps < 1:
            print("timetrace: no data collected")
            return

        vars_ = i["vars"]
        kxind = i["kxind"]
        kyind = i["kyind"]
        zind = i["zind"]
        wsmooth = i["wsmooth"]

        n_kxind = len(kxind)
        n_kyind = len(kyind)
        n_zind = len(zind)
        n_vars = len(vars_)
        n_spec = state.n_spec_sel

        # Stack step data: shape (n_kxind, n_kyind, n_zind, n_vars, n_spec, n_steps)
        tt_data = np.stack(i["tt_data"], axis=-1)

        # Optional smoothing
        if wsmooth > 1:
            from scipy.ndimage import uniform_filter1d

            # Smooth along the time axis (last axis)
            tt_data = uniform_filter1d(tt_data, size=wsmooth, axis=-1)

        # Build legend strings
        legend_str = []
        for ivar in range(n_vars):
            for ikx in range(n_kxind):
                for iky in range(n_kyind):
                    for ins in range(n_zind):
                        entry = ""
                        if n_vars > 1:
                            entry = get_var_string(state, vars_[ivar], fancy=True) + ","
                        if par.x_local:
                            kx_val = (
                                state.series.kx[kxind[ikx], kyind[iky]]
                                if state.series.kx is not None
                                and state.series.kx.ndim > 1
                                else (
                                    state.series.kx[kxind[ikx]]
                                    if state.series.kx is not None
                                    else 0
                                )
                            )
                            ky_val = (
                                state.series.ky[kyind[iky]]
                                if state.series.ky is not None
                                else 0
                            )
                            entry += f"({rm0es(kx_val, prec=3)},{rm0es(ky_val, prec=3)}"
                        else:
                            lx_val = (
                                state.series.lxarr[kyind[iky]]
                                * (-0.5 + kxind[ikx] / par.nx0)
                                if state.series.lxarr is not None
                                else 0
                            )
                            ky_val = (
                                state.series.ky[kyind[iky]]
                                if state.series.ky is not None
                                else 0
                            )
                            entry += f"({rm0es(lx_val, prec=3)},{rm0es(ky_val, prec=3)}"

                        if zind[ins] == -1:
                            entry += ")"
                        else:
                            z_val = par.z[zind[ins]] if par.z is not None else 0
                            entry += f",{rm0es(z_val, prec=2)})"
                        legend_str.append(entry)

        # Species loop
        spec_select = state.spec_select or list(range(par.n_spec))
        for isp in range(n_spec):
            sp = spec_select[isp] if isp < len(spec_select) else isp

            if n_steps > 1:
                # Create the three plot pages: Re, Im, Abs
                _plot_pages = []
                for part_name, extract_fn in [
                    ("Re", lambda d: np.real(d)),
                    ("Im", lambda d: np.imag(d)),
                    ("Abs", lambda d: np.abs(d)),
                ]:
                    if n_vars == 1:
                        var_label_fancy = get_var_string(state, vars_[0], fancy=True)
                        var_label_plain = get_var_string(state, vars_[0])
                        if part_name == "Abs":
                            title = f"|{var_label_fancy}|"
                            text_tit = f"Abs [{var_label_plain}]"
                        else:
                            title = f"{part_name} [{var_label_fancy}]"
                            text_tit = f"{part_name} [{var_label_plain}]"
                    else:
                        if part_name == "Abs":
                            title = "| ... |"
                        else:
                            title = f"{part_name} [ ... ]"
                        text_tit = title

                    # Extract component: sum over species dim (index 4, just take isp)
                    plot_data = extract_fn(tt_data[:, :, :, :, isp, :])

                    fig = _timetrace_plot(
                        state,
                        time_arr,
                        plot_data,
                        title,
                        legend_str,
                        text_tit,
                        kxind,
                        kyind,
                        zind,
                        vars_,
                    )
                    _plot_pages.append((fig, part_name))

                # Save figures
                import matplotlib.pyplot as plt

                figs_only = [fig for fig, _ in _plot_pages]

                # Multi-page PS for PS output
                if state.out_format[3]:
                    ps_path = save_multipage_ps(
                        state, figs_only, "timetrace", species=[sp]
                    )
                    if ps_path:
                        state.series.recent_ps = [ps_path]

                # Individual PNGs if enabled
                if state.out_format[2]:
                    for fig, part_name in _plot_pages:
                        save_figure(
                            state,
                            fig,
                            "timetrace",
                            species=[sp],
                            suffix=f"_{part_name}",
                            fmt="png",
                        )

                for fig, _ in _plot_pages:
                    plt.close(fig)
            else:
                print("timetrace: cannot create plots with one time step")

            # Data output: only for first var, kx, ky, z
            real_temp = np.real(tt_data[0, 0, 0, 0, isp, :])
            imag_temp = np.imag(tt_data[0, 0, 0, 0, isp, :])
            var_label = get_var_string(state, vars_[0])

            dat = np.column_stack([time_arr, real_temp, imag_temp])

            if dat_output_enabled(state):
                write_dat(
                    state,
                    "timetrace",
                    dat,
                    species=[sp],
                    header=["t", f"Re[{var_label}]", f"Im[{var_label}]"],
                )
            if state.out_format[1]:  # HDF5
                write_h5(
                    state,
                    "timetrace",
                    dat,
                    species=[sp],
                    header=["t", f"Re[{var_label}]", f"Im[{var_label}]"],
                )


def _timetrace_plot(
    state: Any,
    time: np.ndarray,
    tt_data: np.ndarray,
    title: str,
    legend_str: list[str],
    text_tit: str,
    kxind: list[int],
    kyind: list[int],
    zind: list[int],
    vars_: list[int],
) -> Any:
    """Create a timetrace figure with lin-lin and log-lin subplots.

    Mirrors IDL timetrace_plot_data.

    Parameters
    ----------
    state : DiagState
    time : 1D time array
    tt_data : shape (n_kxind, n_kyind, n_zind, n_vars, n_steps)
    title : plot title
    legend_str : legend entries
    text_tit : text-format title for console output
    kxind, kyind, zind, vars_ : index arrays

    Returns
    -------
    matplotlib Figure
    """
    import matplotlib.pyplot as plt

    par = state.par
    n_kxind, n_kyind, n_zind, n_vars, n_steps = tt_data.shape

    fig, (ax_lin, ax_log) = plt.subplots(2, 1, figsize=(8, 8), sharex=True)

    maxval = np.max(tt_data)
    minval = np.min(tt_data)

    # Lin-lin plot (top)
    ax_lin.set_title(title)
    ax_lin.set_xlim(time[0], time[-1])
    if maxval != minval:
        ax_lin.set_ylim(minval, maxval)

    # Log-lin plot (bottom)
    time_label = get_var_string(state, 0, time=True, units=True)
    ax_log.set_xlabel(time_label)
    log_minval = max(minval, 1e-3) if minval < 1e-3 else minval
    if maxval > 0 and log_minval > 0:
        ax_log.set_yscale("log")
        ax_log.set_ylim(log_minval, maxval)

    count = 0
    print(f"timetrace: {text_tit}")

    for ivar in range(n_vars):
        for ikx in range(n_kxind):
            for iky in range(n_kyind):
                for ins in range(n_zind):
                    trace = tt_data[ikx, iky, ins, ivar, :]
                    label = legend_str[count] if count < len(legend_str) else ""

                    ax_lin.plot(time, trace, label=label)
                    ax_log.plot(time, trace, label=label)

                    # Build description line for console
                    if par.x_local:
                        kx_val = (
                            state.series.kx[kxind[ikx], kyind[iky]]
                            if state.series.kx is not None and state.series.kx.ndim > 1
                            else (
                                state.series.kx[kxind[ikx]]
                                if state.series.kx is not None
                                else 0
                            )
                        )
                        ky_val = (
                            state.series.ky[kyind[iky]]
                            if state.series.ky is not None
                            else 0
                        )
                        line = (
                            f"kx={rm0es(kx_val, prec=3)}, ky= {rm0es(ky_val, prec=3)}"
                        )
                    else:
                        lx_val = (
                            state.series.lxarr[kyind[iky]]
                            * (-0.5 + kxind[ikx] / par.nx0)
                            if state.series.lxarr is not None
                            else 0
                        )
                        ky_val = (
                            state.series.ky[kyind[iky]]
                            if state.series.ky is not None
                            else 0
                        )
                        line = f"x={rm0es(lx_val, prec=3)}, ky= {rm0es(ky_val, prec=3)}"

                    if zind[ins] == -1:
                        line += ", z avg."
                    else:
                        z_val = par.z[zind[ins]] if par.z is not None else 0
                        line += f",z= {rm0es(z_val)}"

                    # Linear fit on log data for growth rate estimate
                    abs_trace = np.abs(trace)
                    valid = abs_trace > 0
                    if np.sum(valid) > 1:
                        try:
                            coeffs = np.polyfit(
                                time[valid], np.log(abs_trace[valid]), 1
                            )
                            print(
                                f"  {line}: fit f(x) = exp({rm0es(coeffs[0])}x "
                                f"+ {rm0es(coeffs[1])})"
                            )
                        except (ValueError, np.linalg.LinAlgError):
                            pass

                    if len(trace) > 0:
                        median_val = float(np.median(trace))
                        max_val = float(np.max(np.abs(trace)))
                        avg_val = float(np.mean(trace))
                        norm_median = median_val / max_val if max_val != 0 else 0
                        print(
                            f"  {line}: median = {rm0es(median_val, prec=3)} "
                            f"({rm0es(norm_median, prec=3)} norm. to max.)"
                        )
                        print(f"  {line}: avg = {rm0es(avg_val, prec=3)}")

                    count += 1

    # Add baseline to lin-lin plot
    if minval <= 0 <= maxval:
        ax_lin.axhline(0, color="black", linewidth=0.5)

    # Legend
    if len(legend_str) <= 20:
        ax_lin.legend(fontsize="small", loc="best")

    fig.tight_layout()
    return fig
