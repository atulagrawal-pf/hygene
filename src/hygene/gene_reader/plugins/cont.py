"""Contour plot diagnostic plugin.

Transpiled from IDL prog/cont.pro (~385 lines).

Draws a time series of color-coded contour plots of a fluctuating quantity in a chosen
x-y plane. Supports Fourier/real-space selection for both x and y directions, and
z-averaging.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from hygene.gene_reader.lib.mom_lib import fft_format
from hygene.gene_reader.lib.tools import TimeAverage, get_var_string, rm0es, rm_idl_fmt
from hygene.gene_reader.output.device import (
    save_figure,
    save_multipage_pdf,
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
    if isinstance(value, (list, np.ndarray)):
        return [int(v) for v in value]
    if isinstance(value, str):
        parts = value.replace("[", "").replace("]", "").split(",")
        return [int(v.strip()) for v in parts if v.strip()]
    return [int(value)]


class ContPlugin(DiagnosticPlugin):
    """Contour plot diagnostic.

    Produces contour plots of field/moment variables in the x-y plane at a chosen z
    index, with optional z-averaging and FFT mode selection.
    """

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.MOM_UNI,
            title="Contour plots",
            help_text=(
                "Draws a time series of color-coded contour plots "
                "of a fluctuating quantity in a chosen x-y plane."
            ),
            ext_vars=[
                ExternalVar("vars", "quantities to be plotted", "0"),
                ExternalVar(
                    "zind",
                    "parallel (z) index of x-y plane; -1 for average",
                    "0",
                ),
                ExternalVar("kx2x", "toggle x: Fourier to real space", "1"),
                ExternalVar("ky2y", "toggle y: Fourier to real space", "1"),
            ],
        )

    def init(self) -> None:
        par = self.state.par
        series = self.state.series

        vars_ = _parse_int_list(self.ext_vars.get("vars", 0))
        if not vars_:
            vars_ = [0, par.n_fields]

        zind_raw = self.ext_vars.get("zind", 0)
        zind = int(zind_raw) if zind_raw else par.nz0 // 2
        if zind == -1:
            if not par.x_local or not par.y_local:
                print(f"Skipping {self.name}: z average only for local runs")
                self.selected = False
                return
            nz = par.nz0
            zind_arr = list(range(nz))
        else:
            nz = 1
            zind_arr = [zind]

        kx2x = int(self.ext_vars.get("kx2x", 0))
        ky2y = int(self.ext_vars.get("ky2y", 0))

        if par.lx == 0:
            print(f"Skipping {self.name}: ky dependent lx not allowed")
            self.selected = False
            return

        # Compute boundary point adjustments (transpiled from IDL)
        # x direction: 0/+1 in real space (local/global BC),
        # 0/-1 in Fourier (odd/even nkx0)
        add_x_pt = 0
        if not kx2x and (par.nkx0 % 2 == 0):
            add_x_pt = -1
        if kx2x and par.x_local and (par.nkx0 % 2 == 0):
            add_x_pt = 1

        # y direction: +1 in real space (BC), -1 in Fourier (zero mode)
        add_y_pt = 1 if ky2y else -1

        # Compute FFT mode: 0=sxsy, 1=kxsy, 2=sxky, 3=kxky
        fft_mode = 3 - kx2x - 2 * ky2y

        # Build axis arrays with boundary adjustments
        nkx0 = par.nkx0
        nky0 = par.nky0
        nx_pts = nkx0 + add_x_pt
        ny_pts = 2 * nky0 + add_y_pt

        if fft_mode == 0:  # x, y (real space)
            fft_format(self.state, sxsy=vars_)
            x_axis = np.arange(nx_pts) * series.dx - 0.5 * series.lx
            y_axis = np.arange(ny_pts) * series.dy - 0.5 * series.ly
        elif fft_mode == 1:  # kx, y
            fft_format(self.state, kxsy=vars_)
            x_axis = (np.arange(nx_pts) - nkx0 + nkx0 // 2 + 1) * (
                2.0 * np.pi / series.lx
            )
            y_axis = np.arange(ny_pts) * series.dy - 0.5 * series.ly
        elif fft_mode == 2:  # x, ky
            fft_format(self.state, sxky=vars_)
            x_axis = np.arange(nx_pts) * series.dx - 0.5 * series.lx
            y_axis = (np.arange(ny_pts) - nky0 + 1) * (2.0 * np.pi / series.ly)
        else:  # kx, ky (Fourier space)
            fft_format(self.state, kxky=vars_)
            x_axis = (np.arange(nx_pts) - nkx0 + nkx0 // 2 + 1) * (
                2.0 * np.pi / series.lx
            )
            y_axis = (np.arange(ny_pts) - nky0 + 1) * (2.0 * np.pi / series.ly)

        self.internal_vars.update(
            {
                "vars": vars_,
                "zind": zind,
                "zind_arr": zind_arr,
                "nz": nz,
                "fft_mode": fft_mode,
                "kx2x": kx2x,
                "ky2y": ky2y,
                "add_x_pt": add_x_pt,
                "add_y_pt": add_y_pt,
                "nx_pts": nx_pts,
                "ny_pts": ny_pts,
                "x_axis": x_axis,
                "y_axis": y_axis,
                "tavg": TimeAverage(),
            }
        )

    def loop(self) -> None:
        par = self.state.par
        mom = self.state.mom_struct
        if mom is None:
            return

        i = self.internal_vars
        vars_ = i["vars"]
        fft_mode = i["fft_mode"]
        zind = i["zind"]
        i["zind_arr"]
        nz = i["nz"]
        add_x_pt = i["add_x_pt"]
        nx_pts = i["nx_pts"]
        ny_pts = i["ny_pts"]

        nkx0 = par.nkx0
        nky0 = par.nky0
        n_vars = len(vars_)
        n_spec = self.state.n_spec_sel
        geom = self.state.series.geom

        # Result array with boundary adjustments
        data = np.zeros((nx_pts, ny_pts, n_vars, n_spec))

        for isp in range(n_spec):
            for v_idx in range(n_vars):
                key = (isp, vars_[v_idx])
                if fft_mode == 0:
                    arr = mom.sxsy.get(key)
                elif fft_mode == 1:
                    arr = mom.kxsy.get(key)
                elif fft_mode == 2:
                    arr = mom.sxky.get(key)
                else:
                    arr = mom.kxky.get(key)

                if arr is None:
                    continue

                # z handling
                if nz > 1:
                    # z-average with Jacobian
                    jac = geom.jac_norm if geom is not None else None
                    if jac is not None:
                        jac_3d = jac[np.newaxis, np.newaxis, : par.nz0] / par.nz0
                        dat_z = np.real(np.sum(arr * jac_3d, axis=2))
                    else:
                        dat_z = np.real(np.mean(arr, axis=2))
                else:
                    dat_z = np.real(arr[:, :, zind])

                # Mirror to fill the full 2D array
                if fft_mode == 0:  # sxsy (real space x, y)
                    # sxsy has shape (nkx0, 2*nky0) after Hermitian-padded IFFT
                    data[:nkx0, : 2 * nky0, v_idx, isp] = dat_z[:nkx0, : 2 * nky0]
                    # Periodic BC in x (if add_x_pt > 0)
                    if add_x_pt > 0:
                        data[nkx0, :, v_idx, isp] = data[0, :, v_idx, isp]
                    # Periodic BC in y
                    if ny_pts > 2 * nky0:
                        data[:, 2 * nky0 : ny_pts, v_idx, isp] = data[
                            :, : ny_pts - 2 * nky0, v_idx, isp
                        ]

                elif fft_mode == 1:  # kxsy (Fourier x, real y)
                    nkx_half = nkx0 // 2
                    # kxsy has shape (nkx0/2+1, 2*nky0) — only positive kx
                    # Take abs for Fourier display
                    dat_abs = np.abs(dat_z)
                    # Zero and positive kx: fill right part of x-axis
                    n_pos = min(nkx_half + 1, nx_pts)
                    x_start = nkx0 - nkx_half - 1
                    data[x_start : x_start + n_pos, : 2 * nky0, v_idx, isp] = dat_abs[
                        :n_pos, : 2 * nky0
                    ]
                    # Negative kx -> mirror from positive (reverse x)
                    if x_start > 0:
                        data[:x_start, : 2 * nky0, v_idx, isp] = data[
                            x_start + 1 : 2 * x_start + 1, : 2 * nky0, v_idx, isp
                        ][::-1, :]
                    # Periodic BC in y
                    if ny_pts > 2 * nky0:
                        data[:, 2 * nky0 : ny_pts, v_idx, isp] = data[
                            :, : ny_pts - 2 * nky0, v_idx, isp
                        ]

                elif fft_mode == 2:  # sxky (real x, Fourier y)
                    dat_abs = np.abs(dat_z)
                    # Zero and positive ky
                    data[:nkx0, nky0 - 1 : nky0 - 1 + nky0, v_idx, isp] = dat_abs[
                        :nkx0, :nky0
                    ]
                    # Negative ky -> mirror
                    for y in range(nky0 - 1):
                        data[:nkx0, y, v_idx, isp] = data[
                            :nkx0, 2 * nky0 - 2 - y, v_idx, isp
                        ]
                    # Periodic BC in x (if add_x_pt > 0)
                    if add_x_pt > 0:
                        data[nkx0, :, v_idx, isp] = data[0, :, v_idx, isp]

                else:  # fft_mode == 3: kxky (Fourier x, y)
                    nkx_half = nkx0 // 2
                    dat_abs = np.abs(dat_z)
                    # Zero and positive kx, zero and positive ky
                    data[
                        nkx0 - nkx_half - 1 : nx_pts,
                        nky0 - 1 : nky0 - 1 + nky0,
                        v_idx,
                        isp,
                    ] = dat_abs[: nkx_half + 1 + add_x_pt, :nky0]
                    # Negative kx, positive ky
                    if nkx_half > 0:
                        data[
                            : nkx0 - nkx_half - 1,
                            nky0 - 1 : nky0 - 1 + nky0,
                            v_idx,
                            isp,
                        ] = dat_abs[nkx_half + 1 : nkx0, :nky0]
                    # Negative ky -> mirror both axes
                    data[:, : nky0 - 1, v_idx, isp] = data[
                        ::-1, 2 * nky0 - 2 : nky0 - 1 : -1, v_idx, isp
                    ]

        i["tavg"].add(self.state.mom_time, data)

    def output(self) -> None:
        import matplotlib.pyplot as plt

        state = self.state
        par = state.par
        i = self.internal_vars
        tavg: TimeAverage = i["tavg"]

        if tavg._step_count < 1:
            print(f"{self.name}: no data collected")
            return

        vars_ = i["vars"]
        fft_mode = i["fft_mode"]
        x_axis = i["x_axis"]
        y_axis = i["y_axis"]
        n_vars = len(vars_)

        # Resolve time steps vs time average (matching IDL res_steps logic)
        if state.res_steps:
            times, data_steps = tavg.get_time_series()
            n_res_steps = len(times)
        else:
            data_steps = [tavg.get_average()]
            times = None
            n_res_steps = 1

        # Axis labels (mathtext for plots, plain for dat files)
        x_label = (
            r"$x / \rho_\mathrm{ref}$"
            if fft_mode in (0, 2)
            else r"$k_x \rho_\mathrm{ref}$"
        )
        y_label = (
            r"$y / \rho_\mathrm{ref}$"
            if fft_mode in (0, 1)
            else r"$k_y \rho_\mathrm{ref}$"
        )

        # Plain text axis labels for dat comment lines (matching IDL rm_idl_fmt)
        rhostr = get_var_string(state, 0, rhostr=True)
        x_plain = "x/" if fft_mode in (0, 2) else "k_x "
        y_plain = "y/" if fft_mode in (0, 1) else "k_y "
        rho_plain = rm_idl_fmt(rhostr)
        xtitle_plain = x_plain + rho_plain
        ytitle_plain = y_plain + rho_plain

        spec_select = state.spec_select or list(range(par.n_spec))

        for isp_idx in range(state.n_spec_sel):
            sp = spec_select[isp_idx] if isp_idx < len(spec_select) else isp_idx

            # Collect all figures across frames for multi-page PS/PDF
            all_species_figs: list = []

            # --- Plotting ---
            for n_t in range(n_res_steps):
                data = data_steps[n_t]
                if state.res_steps and times is not None:
                    timestr = f"time = {rm0es(times[n_t])}"
                else:
                    timestr = "time avg"

                fig, axes_arr = plt.subplots(
                    n_vars,
                    1,
                    figsize=(8, 5 * n_vars),
                    squeeze=False,
                )

                for v_idx in range(n_vars):
                    ax = axes_arr[v_idx, 0]
                    var_label = get_var_string(state, vars_[v_idx], fancy=True)

                    plot_data = data[: len(x_axis), : len(y_axis), v_idx, isp_idx]
                    pcm = ax.pcolormesh(
                        x_axis,
                        y_axis,
                        plot_data.T,
                        shading="auto",
                        cmap="RdBu_r",
                    )
                    fig.colorbar(pcm, ax=ax, label=var_label)
                    ax.set_xlabel(x_label)
                    ax.set_ylabel(y_label)
                    ax.set_title(f"{var_label} ({timestr})")

                fig.tight_layout()

                # Save PNGs per-frame (with frame_nr for time-resolved)
                fr = n_t if n_res_steps > 1 else None
                if state.out_format[2]:
                    save_figure(
                        state, fig, self.name, species=[sp], fmt="png", frame_nr=fr
                    )

                all_species_figs.append(fig)

            # --- After frame loop: save all figures to PS/PDF ---
            if state.out_format[3] and all_species_figs:
                save_multipage_ps(state, all_species_figs, self.name, species=[sp])
                save_multipage_pdf(state, all_species_figs, self.name, species=[sp])

            for fig in all_species_figs:
                plt.close(fig)

            # --- ASCII data output (matching IDL set_output format) ---
            # 1. x-axis (new file)
            write_dat(
                state,
                self.name,
                x_axis.reshape(-1, 1),
                header=["x / rho"],
                species=[sp],
            )

            # 2. y-axis (append)
            write_dat(
                state,
                self.name,
                y_axis.reshape(-1, 1),
                header=["y / rho"],
                species=[sp],
                append=True,
            )

            # 3. Time array (only when res_steps, matching IDL line 327)
            if state.res_steps and times is not None:
                time_arr = np.array(times).reshape(-1, 1)
                write_dat(
                    state,
                    self.name,
                    time_arr,
                    header=["time[Lref/vref]"],
                    species=[sp],
                    append=True,
                )

            # 4. Data blocks: for each time step, for each variable
            for n_t in range(n_res_steps):
                data = data_steps[n_t]
                frame_time = times[n_t] if times is not None else None

                for v_idx in range(n_vars):
                    var_name = get_var_string(state, vars_[v_idx])
                    comment = f"variable: {var_name}({xtitle_plain},{ytitle_plain})"
                    data_2d = data[: len(x_axis), : len(y_axis), v_idx, isp_idx]
                    write_dat(
                        state,
                        self.name,
                        data_2d,
                        header=[var_name],
                        comment_lines=[comment],
                        species=[sp],
                        append=True,
                        time=frame_time,
                    )
