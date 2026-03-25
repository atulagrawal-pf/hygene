"""Slice diagnostic plugin.

Transpiled from IDL prog/slice.pro (~490 lines).

Averages over |variable|^2 and plots the result in 0D, 1D, or 2D, depending on how many
spatial dimensions remain after averaging. Supports Fourier/real-space selection for x
and y.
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


def _parse_int_list(value: Any) -> list[int]:
    if isinstance(value, (list, np.ndarray)):
        return [int(v) for v in value]
    if isinstance(value, str):
        parts = value.replace("[", "").replace("]", "").split(",")
        return [int(v.strip()) for v in parts if v.strip()]
    return [int(value)]


class SlicePlugin(DiagnosticPlugin):
    """Spatial slice / average diagnostic.

    Computes |A|^2 averaged over selected spatial dimensions and plots the result as 0D
    value, 1D profile, or 2D contour.
    """

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.MOM_UNI,
            title="Slices",
            help_text=(
                "Averages over squared absolute of a variable and plots "
                "the result in 1D or 2D (or prints the resulting 0D value)"
            ),
            ext_vars=[
                ExternalVar("var", "variable index", "0"),
                ExternalVar(
                    "xind",
                    "kx or x index; -1=average, -2=all",
                    "0",
                ),
                ExternalVar(
                    "yind",
                    "ky or y index; -1=average, -2=all",
                    "0",
                ),
                ExternalVar(
                    "zind",
                    "z index; default: nz0/2; -1=average, -2=all",
                    "0",
                ),
                ExternalVar("kx2x", "toggle x: real space / Fourier", "1"),
                ExternalVar("ky2y", "toggle y: real space / Fourier", "1"),
            ],
        )

    def init(self) -> None:
        par = self.state.par

        # Parse external variables
        var = _parse_int_list(self.ext_vars.get("var", 0))
        kx2x = int(self.ext_vars.get("kx2x", 0))
        ky2y = int(self.ext_vars.get("ky2y", 0))

        xind_raw = self.ext_vars.get("xind", 0)
        yind_raw = self.ext_vars.get("yind", 0)
        zind_raw = self.ext_vars.get("zind", 0)

        # Defaults (IDL: N_ELEMENTS check)
        xind_val = _parse_int_list(xind_raw) if xind_raw != 0 else [-1]
        yind_val = _parse_int_list(yind_raw) if yind_raw != 0 else [-1]
        zind_val = _parse_int_list(zind_raw) if zind_raw != 0 else [par.nz0 // 2]

        # IDL: Warning for radial FFT in nonlocal
        if not kx2x and not par.x_local:
            print("Warning: radial FFT is not recommended for nonlocal version")

        # IDL: Warning for y global with Fourier y-z averages
        if (
            (not par.y_local)
            and (yind_val[0] == -1 or zind_val[0] == -1)
            and (not ky2y)
        ):
            print(
                "WARNING: FFT to ky in y global: "
                "y-z averages are performed without Jacobian!"
            )

        # Expand -2 to all indices (IDL logic for global runs)
        if xind_val[0] == -2:
            if (not par.y_local) and ky2y:
                # IDL: nkx0 = par.nx0/2+par.nx0/2 mod 2; positive kx only
                nkx0_eff = par.nx0 // 2 + (par.nx0 // 2) % 2
                if kx2x:
                    xind_val = list(range(par.nx0))
                else:
                    xind_val = list(range(nkx0_eff))
            else:
                # IDL: SHIFT(INDGEN(par.nx0),par.nx0/2-1) for Fourier mode
                if kx2x:
                    xind_val = list(range(par.nx0))
                else:
                    # Shift indices: [nx0/2-1, nx0/2, ..., nx0-1, 0, 1, ..., nx0/2-2]
                    inds = np.arange(par.nx0)
                    xind_val = list(np.roll(inds, par.nx0 // 2 - 1))

        if yind_val[0] == -2:
            if ky2y:
                yind_val = list(range(par.ny0))
            else:
                yind_val = list(range(par.nky0))

        if zind_val[0] == -2:
            zind_val = list(range(par.nz0))

        self.internal_vars.update(
            {
                "var": var,
                "xind": xind_val,
                "yind": yind_val,
                "zind": zind_val,
                "kx2x": kx2x,
                "ky2y": ky2y,
                "tavg": TimeAverage(),
            }
        )

        # Register FFT format based on kx2x / ky2y
        fft_stat = 2 * kx2x + ky2y
        if fft_stat == 0:
            fft_format(self.state, kxky=var)
        elif fft_stat == 1:
            fft_format(self.state, kxsy=var)
        elif fft_stat == 2:
            fft_format(self.state, sxky=var)
        else:
            fft_format(self.state, sxsy=var)

    def loop(self) -> None:
        par = self.state.par
        mom = self.state.mom_struct
        if mom is None:
            return

        i = self.internal_vars
        var = i["var"]
        xind = i["xind"]
        yind = i["yind"]
        zind = i["zind"]
        kx2x = i["kx2x"]
        ky2y = i["ky2y"]

        fft_stat = 2 * kx2x + ky2y
        xavg = xind[0] == -1
        yavg = yind[0] == -1
        zavg = zind[0] == -1

        # IDL: add_kx = par.nx0/2 mod 2
        add_kx = (par.nx0 // 2) % 2

        # Resolve averaging index ranges (IDL logic)
        if xavg:
            # IDL: For y global with ky2y (fft_stat==1), use positive kx only
            if (not par.y_local) and (fft_stat == 1):
                xind_use = list(range(par.nx0 // 2 + add_kx))
            else:
                xind_use = list(range(par.nx0))
        else:
            xind_use = xind

        if yavg:
            if ky2y:
                yind_use = list(range(par.ny0))
            else:
                yind_use = list(range(par.nky0))
        else:
            yind_use = yind

        if zavg:
            zind_use = list(range(par.nz0))
        else:
            zind_use = zind

        xdim = len(xind_use)
        ydim = len(yind_use)
        zdim = len(zind_use)
        n_vars = len(var)
        n_spec = self.state.n_spec_sel

        geom = self.state.series.geom

        data_out: np.ndarray = np.zeros((xdim, ydim, zdim, n_vars, n_spec))
        for isp in range(n_spec):
            for ivar in range(n_vars):
                key = (isp, var[ivar])
                if fft_stat == 0:
                    arr = mom.kxky.get(key)
                elif fft_stat == 1:
                    arr = mom.kxsy.get(key)
                elif fft_stat == 2:
                    arr = mom.sxky.get(key)
                else:
                    arr = mom.sxsy.get(key)

                if arr is None:
                    continue

                # Extract and apply |A|^2 (IDL: data_modifier with modifier=3)
                data_sp = np.abs(arr[np.ix_(xind_use, yind_use, zind_use)]) ** 2

                # IDL: x-z Jacobian for x global runs
                if (not par.x_local) and (zavg or xavg) and geom is not None:
                    jac_norm = geom.jac_norm
                    if jac_norm is not None and jac_norm.ndim >= 2:
                        # jac_norm[xind, zind] -> broadcast to (xdim, ydim, zdim)
                        jac_xz = jac_norm[np.ix_(xind_use, zind_use)]
                        data_sp = data_sp * jac_xz[:, np.newaxis, :]

                # IDL: y-z Jacobian for y global runs (only if ky2y)
                if (not par.y_local) and (zavg or yavg) and geom is not None:
                    if ky2y:
                        jac_norm = geom.jac_norm
                        if jac_norm is not None and jac_norm.ndim >= 2:
                            # jac_norm[yind, zind] -> broadcast to (xdim, ydim, zdim)
                            jac_yz = jac_norm[np.ix_(yind_use, zind_use)]
                            data_sp = data_sp * jac_yz[np.newaxis, :, :]
                    # else: warning already printed in init

                # IDL: z Jacobian for local runs (only if both x_local and y_local)
                if zavg and par.x_local and par.y_local and geom is not None:
                    jac_norm = geom.jac_norm
                    if jac_norm is not None:
                        if jac_norm.ndim == 1:
                            jac_z = jac_norm[zind_use]
                            data_sp = data_sp * jac_z[np.newaxis, np.newaxis, :]

                # Store before averaging (need to handle per var/spec)
                # We'll store in a temporary and then average

                # --- Averaging (applied per data_sp) ---
                result_sp = data_sp.copy()

                # IDL: z averaging
                if zavg:
                    result_sp = np.sum(result_sp, axis=2, keepdims=True) / par.nz0
                    zdim_out = 1
                else:
                    zdim_out = zdim

                # IDL: y averaging
                if yavg:
                    if ky2y:
                        result_sp = np.sum(result_sp, axis=1, keepdims=True) / par.ny0
                    else:
                        # IDL: data_sp[*,0,*] *= 0.5; data_sp = 2 * TOTAL(data_sp,2)
                        result_sp[:, 0:1, :] *= 0.5
                        result_sp = 2.0 * np.sum(result_sp, axis=1, keepdims=True)
                    ydim_out = 1
                else:
                    ydim_out = ydim

                # IDL: x averaging
                if xavg:
                    if kx2x:
                        # IDL: x real space integration
                        result_sp = np.sum(result_sp, axis=0, keepdims=True) / par.nx0
                    else:
                        # IDL: Fourier x averaging
                        if (not par.y_local) and ky2y:
                            # IDL: mirror positive kx to negative kx
                            # data_sp[0,*,*] *= 0.5; data_sp = 2.0*TOTAL(data_sp,1)
                            result_sp[0:1, :, :] *= 0.5
                            result_sp = 2.0 * np.sum(result_sp, axis=0, keepdims=True)
                        else:
                            # IDL: sum up amplitudes for negative and positive kx
                            result_sp = np.sum(result_sp, axis=0, keepdims=True)
                    xdim_out = 1
                else:
                    xdim_out = xdim

                # Initialize output array on first iteration
                if isp == 0 and ivar == 0:
                    data_out = np.zeros((xdim_out, ydim_out, zdim_out, n_vars, n_spec))

                data_out[:, :, :, ivar, isp] = result_sp.squeeze().reshape(
                    xdim_out, ydim_out, zdim_out
                )

        i["tavg"].add(self.state.mom_time, data_out.squeeze())

    def output(self) -> None:
        import matplotlib.pyplot as plt

        state = self.state
        par = state.par
        series = state.series
        i = self.internal_vars

        tavg: TimeAverage = i["tavg"]
        if tavg.n_steps < 1:
            print(f"{self.name}: no data collected")
            return

        var = i["var"]
        xind = i["xind"]
        yind = i["yind"]
        zind = i["zind"]
        kx2x = i["kx2x"]
        ky2y = i["ky2y"]

        xavg = xind[0] == -1
        yavg = yind[0] == -1
        zavg = zind[0] == -1

        # Time-weighted average (matching IDL time_avg)
        data = tavg.get_average()

        nxind = 1 if xavg else len(xind)
        nyind = 1 if yavg else len(yind)
        nzind = 1 if zavg else len(zind)

        # Build axis arrays
        if kx2x:
            x_axis = np.arange(par.nx0) * series.dx - series.lx / 2
        else:
            x_axis = (
                series.kx[:, 0]
                if series.kx is not None and series.kx.ndim > 1
                else (
                    series.kx
                    if series.kx is not None
                    else np.arange(par.nkx0, dtype=float)
                )
            )

        if ky2y:
            y_axis = -series.ly / 2 + np.arange(par.ny0) * series.dy
        else:
            y_axis = (
                series.ky if series.ky is not None else np.arange(par.nky0, dtype=float)
            )

        z_axis = par.z if par.z is not None else np.linspace(-np.pi, np.pi, par.nz0)

        # Determine number of non-trivial dimensions
        dim_sizes = [nxind, nyind, nzind]
        free_dims = [j for j in range(3) if dim_sizes[j] > 1]
        ndims = len(free_dims)

        # Info string
        info_parts = []
        if kx2x:
            info_parts.append("x")
        else:
            info_parts.append("$k_x$")
        if xavg:
            info_parts[-1] += " avg."
        elif nxind == 1:
            xv = x_axis[xind[0]] if xind[0] < len(x_axis) else xind[0]
            info_parts[-1] += f"={rm0es(xv, prec=3)}"

        if ky2y:
            info_parts.append("y")
        else:
            info_parts.append("$k_y$")
        if yavg:
            info_parts[-1] += " avg."
        elif nyind == 1:
            yv = y_axis[yind[0]] if yind[0] < len(y_axis) else yind[0]
            info_parts[-1] += f"={rm0es(yv, prec=3)}"

        if zavg:
            info_parts.append("z avg.")
        elif nzind == 1:
            zv = z_axis[zind[0]] if zind[0] < len(z_axis) else zind[0]
            info_parts.append(f"z={rm0es(zv, prec=3)}")

        info = ", ".join(info_parts)

        n_vars = len(var)
        spec_select = state.spec_select or list(range(par.n_spec))
        n_spec = state.n_spec_sel

        # Build axis/label for free dimensions
        axes = []
        labels = []
        for d in free_dims:
            if d == 0:
                sel = xind if not xavg else list(range(len(x_axis)))
                axes.append(
                    x_axis[sel] if len(sel) <= len(x_axis) else np.arange(nxind)
                )
                labels.append(
                    r"$x / \rho_\mathrm{ref}$" if kx2x else r"$k_x \rho_\mathrm{ref}$"
                )
            elif d == 1:
                sel = yind if not yavg else list(range(len(y_axis)))
                axes.append(
                    y_axis[sel] if len(sel) <= len(y_axis) else np.arange(nyind)
                )
                labels.append(
                    r"$y / \rho_\mathrm{ref}$" if ky2y else r"$k_y \rho_\mathrm{ref}$"
                )
            elif d == 2:
                sel = zind if not zavg else list(range(len(z_axis)))
                axes.append(
                    z_axis[sel] if len(sel) <= len(z_axis) else np.arange(nzind)
                )
                labels.append(r"$z / L_\mathrm{ref}$")

        for isp in range(n_spec):
            sp = spec_select[isp] if isp < len(spec_select) else isp
            species_figs = []

            for ivar in range(n_vars):
                var_label = get_var_string(state, var[ivar], fancy=True)
                title = f"$|{var_label}|^2$"

                # Extract data for this var/spec
                if data.ndim == 0:
                    val = float(data)
                elif n_vars == 1 and n_spec == 1:
                    val = data
                elif n_vars > 1 and n_spec > 1:
                    val = data[..., ivar, isp]
                elif n_vars > 1:
                    val = data[..., ivar]
                elif n_spec > 1:
                    val = data[..., isp]
                else:
                    val = data

                val = np.squeeze(val)

                if ndims == 0:
                    # Print scalar value
                    print(f"{self.name}: {title} = {rm0es(float(val))}")

                elif ndims == 1:
                    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
                    ax.plot(axes[0], val)
                    ax.set_xlabel(labels[0])
                    ax.set_ylabel(title)
                    ax.set_title(f"{title} ({info})")
                    fig.tight_layout()

                    species_figs.append((fig, f"_var{var[ivar]}"))

                    # Data output
                    dat = np.column_stack([axes[0], val])
                    write_dat(
                        state,
                        self.name,
                        dat,
                        species=[sp],
                        header=[labels[0].replace("$", ""), "value"],
                        comment_lines=[info],
                    )

                elif ndims == 2:
                    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
                    pcm = ax.pcolormesh(
                        axes[0],
                        axes[1],
                        val.T,
                        shading="auto",
                        cmap="RdBu_r",
                    )
                    fig.colorbar(pcm, ax=ax, label=title)
                    ax.set_xlabel(labels[0])
                    ax.set_ylabel(labels[1])
                    ax.set_title(f"{title} ({info})")
                    fig.tight_layout()

                    species_figs.append((fig, f"_var{var[ivar]}"))

                    dat = val
                    write_dat(
                        state,
                        self.name,
                        dat,
                        species=[sp],
                        comment_lines=[
                            info,
                            f"2D array {title}({labels[0]},{labels[1]})",
                        ],
                    )

                else:
                    print(f"{self.name}: 3D output not supported, skipping")

            save_all_figures(state, species_figs, self.name, species=[sp])
