"""Amplitude spectra (ky/kx) diagnostic plugin.

Transpiled from IDL prog/spectra.pro (456 lines).

Plots amplitude spectra |A|^2 in ky/kx space, averaged over the remaining spatial
coordinates and time. Supports power-law fitting, k-multiplication of selected
variables, and selection of specific kx/ky/z indices.
"""

from __future__ import annotations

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


def _parse_float_list(value: Any) -> list[float]:
    """Parse an external variable value into a list of floats."""
    if isinstance(value, (list, np.ndarray)):
        return [float(v) for v in value]
    if isinstance(value, str):
        parts = value.replace("[", "").replace("]", "").split(",")
        return [float(v.strip()) for v in parts if v.strip()]
    return [float(value)]


class SpectraPlugin(DiagnosticPlugin):
    """Amplitude spectra |A|^2 in ky and kx space.

    Computes the squared amplitude of selected field/moment variables, decomposed by
    wavenumber and averaged over remaining coordinates and time.
    """

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.MOM_UNI,
            title="Amplitude spectra (ky/kx)",
            help_text=(
                "Plots amplitude spectra in ky/kx space, averaged over "
                "the remaining spatial coordinates and time."
            ),
            ext_vars=[
                ExternalVar(
                    "vars",
                    "index of fluctuating quantity (see variable list); "
                    "default: all; negative values for k-multiplication",
                    "0",
                ),
                ExternalVar(
                    "kxind",
                    "kx index for ky spectrum; default: average (-1)",
                    "0",
                ),
                ExternalVar(
                    "kyind",
                    "ky index for kx spectrum; default: average (-1)",
                    "0",
                ),
                ExternalVar(
                    "zind",
                    "z index for spectra; default: average (-1)",
                    "0",
                ),
                ExternalVar(
                    "fit",
                    "relative fit range (2 values); default: no fit",
                    "0",
                ),
                ExternalVar(
                    "spectrum_2d",
                    "compute 2D amplitude spectra |A|^2(kx,ky) (0=off, 1=on)",
                    "0",
                ),
            ],
        )

    def init(self) -> None:
        par = self.state.par

        # Parse external variables
        vars_raw = self.ext_vars.get("vars", 0)
        if (
            isinstance(vars_raw, int)
            and vars_raw == 0
            and not self.ext_vars.get("vars")
        ):
            # Default: all fields + moments
            if par.beta > 0:
                vars_ = list(range(par.n_moms + par.n_fields))
            else:
                vars_ = [0] + list(range(par.n_fields, par.n_fields + par.n_moms))
        else:
            vars_ = _parse_int_list(vars_raw)

        # Handle negative variables -> k-multiplication
        kmult_var = [False] * len(vars_)
        for idx in range(len(vars_)):
            if vars_[idx] < 0:
                vars_[idx] = -vars_[idx] - 1
                kmult_var[idx] = True

        # Default kxind
        kxind_raw = self.ext_vars.get("kxind", 0)
        if (
            isinstance(kxind_raw, int)
            and kxind_raw == 0
            and not self.ext_vars.get("kxind")
        ):
            kxind = [-1] if par.kx0_ind == 0 else [0]
        else:
            kxind = _parse_int_list(kxind_raw)

        # Default kyind
        kyind_raw = self.ext_vars.get("kyind", 0)
        if (
            isinstance(kyind_raw, int)
            and kyind_raw == 0
            and not self.ext_vars.get("kyind")
        ):
            kyind = [par.ky0_ind] if par.adapt_lx else [-1]
        else:
            kyind = _parse_int_list(kyind_raw)

        # Default zind
        zind_raw = self.ext_vars.get("zind", 0)
        if (
            isinstance(zind_raw, int)
            and zind_raw == 0
            and not self.ext_vars.get("zind")
        ):
            zind = -1
        else:
            zind_list = _parse_int_list(zind_raw)
            zind = zind_list[0] if zind_list else -1

        # Global restriction
        if not par.x_local and zind != -1:
            print(
                "spectra: zind != -1 not supported for x_global; switching to zind=-1"
            )
            zind = -1

        if par.adapt_lx:
            print(f"{self.name} warning: using only kx=0 mode for ky spectrum")
            kxind = [0]

        # Fit range
        fit_raw = self.ext_vars.get("fit", 0)
        if isinstance(fit_raw, (int, float)) and fit_raw == 0:
            fit = [0.0, 0.0]
        else:
            fit = _parse_float_list(fit_raw)
            if len(fit) != 2:
                fit = [0.0, 0.0]

        spectrum_2d = int(self.ext_vars.get("spectrum_2d", 0))

        ivars = {
            "vars": vars_,
            "kmult_var": kmult_var,
            "kxind": kxind,
            "kyind": kyind,
            "zind": zind,
            "fit": fit,
            "spectrum_2d": spectrum_2d,
            "minmax": [1e-4, 1e12],
            "tavg_kx": TimeAverage(),
            "tavg_ky": TimeAverage(),
        }
        if spectrum_2d:
            ivars["tavg_kxy"] = TimeAverage()
        self.internal_vars.update(ivars)

        fft_format(self.state, kxky=vars_)

    def loop(self) -> None:
        state = self.state
        par = state.par
        series = state.series
        geom = series.geom
        mom = state.mom_struct
        if mom is None:
            return

        i = self.internal_vars
        vars_ = i["vars"]
        kxind = i["kxind"]
        kyind = i["kyind"]
        zind = i["zind"]

        nvars = len(vars_)
        nkxind = len(kxind)
        nkyind = len(kyind)
        nkxpos = max(par.nkx0 // 2, 1)
        nky0 = par.nky0
        nz0 = par.nz0
        n_spec = state.n_spec_sel

        # z-index handling
        if zind == -1:
            zslice = slice(None)  # all z
            nzind = nz0
        else:
            zslice = zind
            nzind = 1

        jac = geom.jac_norm if geom is not None else None

        spectrum_2d = i["spectrum_2d"]

        xsumspec = np.zeros((nkxpos, nkyind, nvars, n_spec))
        ysumspec = np.zeros((nky0, nkxind, nvars, n_spec))
        xysumspec: np.ndarray = np.zeros((nkxpos, nky0, nvars, n_spec))
        if spectrum_2d:
            xysumspec = np.zeros((nkxpos, nky0, nvars, n_spec))

        for isp in range(n_spec):
            for ivar in range(nvars):
                key = (isp, vars_[ivar])
                data = mom.kxky.get(key)
                if data is None:
                    continue

                # --- kx spectra (for each kyind) ---
                for iky_idx in range(nkyind):
                    ky_sel = kyind[iky_idx]
                    xspec = _calc_kx_amplitude(
                        data,
                        par,
                        ky_sel,
                        zslice,
                        nzind,
                        nkxpos,
                        jac,
                        par.x_local and par.y_local,
                    )
                    xsumspec[:, iky_idx, ivar, isp] = xspec

                # --- ky spectra (for each kxind) ---
                for ikx_idx in range(nkxind):
                    kx_sel = kxind[ikx_idx]
                    yspec = _calc_ky_amplitude(
                        data,
                        par,
                        kx_sel,
                        zslice,
                        nzind,
                        jac,
                        par.x_local and par.y_local,
                    )
                    ysumspec[:, ikx_idx, ivar, isp] = yspec

                # --- 2D spectra |A(kx,ky)|^2 ---
                if spectrum_2d:
                    xyspec = _calc_kxy_amplitude(
                        data,
                        par,
                        zslice,
                        nzind,
                        nkxpos,
                        jac,
                        par.x_local and par.y_local,
                    )
                    xysumspec[:, :, ivar, isp] = xyspec

        i["tavg_kx"].add(state.mom_time, xsumspec)
        i["tavg_ky"].add(state.mom_time, ysumspec)
        if spectrum_2d:
            i["tavg_kxy"].add(state.mom_time, xysumspec)

    def output(self) -> None:
        state = self.state
        par = state.par
        series = state.series
        i = self.internal_vars

        tavg_kx: TimeAverage = i["tavg_kx"]
        tavg_ky: TimeAverage = i["tavg_ky"]
        n_steps = tavg_kx.n_steps
        if n_steps < 1:
            print("spectra: no data collected")
            return

        vars_ = i["vars"]
        kxind = i["kxind"]
        kyind = i["kyind"]
        zind = i["zind"]
        fit = i["fit"]
        kmult_var = i["kmult_var"]
        minmax = i["minmax"]
        spectrum_2d = i["spectrum_2d"]

        nvars = len(vars_)
        nkxpos = max(par.nkx0 // 2, 1)

        # Time-weighted average or resolve (matching IDL time_avg with fwd=res_steps)
        xysumspec: np.ndarray = np.zeros((1, nkxpos, par.nky0, nvars, par.n_spec))
        if state.res_steps and n_steps > 1:
            frame_times, xsumspec = tavg_kx.get_time_series()
            _, ysumspec = tavg_ky.get_time_series()
            n_frames = n_steps
            if spectrum_2d:
                _, xysumspec = i["tavg_kxy"].get_time_series()
        else:
            xsumspec = tavg_kx.get_average()[np.newaxis, ...]
            ysumspec = tavg_ky.get_average()[np.newaxis, ...]
            n_frames = 1
            frame_times = None
            if spectrum_2d:
                xysumspec = i["tavg_kxy"].get_average()[np.newaxis, ...]

        # Wavenumber arrays
        ky_axes = (
            series.ky if series.ky is not None else np.arange(par.nky0, dtype=float)
        )
        kx_arr = (
            series.kx[:nkxpos, 0]
            if series.kx is not None and series.kx.ndim > 1
            else (
                series.kx[:nkxpos]
                if series.kx is not None
                else np.arange(nkxpos, dtype=float)
            )
        )

        rho_str = get_var_string(state, 0, rhostr=True)
        zstr = (
            "z avg."
            if zind == -1
            else f"z = {rm0es(par.z[zind], prec=3) if par.z is not None else zind}"
        )

        # Variable labels
        var_labels_plain = get_var_string(state, vars_)
        if isinstance(var_labels_plain, str):
            var_labels_plain = [var_labels_plain]
        var_labels_fancy = get_var_string(state, vars_, fancy=True)
        if isinstance(var_labels_fancy, str):
            var_labels_fancy = [var_labels_fancy]

        spec_select = state.spec_select or list(range(par.n_spec))

        for isp in range(state.n_spec_sel):
            sp = spec_select[isp] if isp < len(spec_select) else isp
            species = state.species[sp] if sp < len(state.species) else None
            sp_name = species.name if species is not None else f"sp{sp}"

            # Collect all figures across frames for multi-page PS/PDF
            import matplotlib.pyplot as plt

            all_species_figs: list = []

            for n_frame in range(n_frames):
                frame_time = frame_times[n_frame] if frame_times is not None else None
                figs = []

                # --- ky spectra ---
                for ikx_idx in range(len(kxind)):
                    kx_sel = kxind[ikx_idx]
                    if kx_sel == -1:
                        kx_label = r"$k_x$ avg."
                    else:
                        kx_val = kx_arr[kx_sel] if kx_sel < len(kx_arr) else kx_sel
                        kx_label = f"$k_x$ {rho_str}={rm0es(kx_val, prec=3)}"

                    ydata = ysumspec[n_frame, :, ikx_idx, :, isp]  # (nky0, nvars)
                    title = f"$k_y$ spectrum ({kx_label}, {zstr})"

                    fig = _spectra_plot(
                        ky_axes,
                        ydata,
                        title,
                        f"$k_y$ {rho_str}",
                        var_labels_fancy,
                        var_labels_plain,
                        fit,
                        kmult_var,
                        minmax,
                        vars_,
                        "ky",
                        state,
                    )
                    if fig is not None:
                        figs.append((fig, f"_ky_kx{kx_sel}"))

                    # Data output
                    comment = [
                        f"kxind = {kx_sel}, {zstr}",
                        "sqrt(sum(<|"
                        + ",".join(var_labels_plain)
                        + "|^2>)) values in data columns",
                    ]
                    dat = np.column_stack([ky_axes, ydata])
                    if dat_output_enabled(state):
                        write_dat(
                            state,
                            "spectra",
                            dat,
                            species=[sp],
                            header=["ky"] + var_labels_plain,
                            comment_lines=comment,
                            append=(ikx_idx + n_frame > 0),
                            time=frame_time,
                        )
                    if state.out_format[1]:
                        write_h5(
                            state,
                            "spectra",
                            dat,
                            species=[sp],
                            header=["ky"] + var_labels_plain,
                            comment_lines=comment,
                            append=(ikx_idx + n_frame > 0),
                            time=frame_time,
                        )

                # --- kx spectra ---
                for iky_idx in range(len(kyind)):
                    ky_sel = kyind[iky_idx]
                    if ky_sel == -1:
                        ky_label = r"$k_y$ avg."
                    else:
                        ky_val = ky_axes[ky_sel] if ky_sel < len(ky_axes) else ky_sel
                        ky_label = f"$k_y$ {rho_str}={rm0es(ky_val, prec=3)}"

                    xdata = xsumspec[n_frame, :, iky_idx, :, isp]  # (nkxpos, nvars)
                    title = f"$k_x$ spectrum ({ky_label}, {zstr})"

                    fig = _spectra_plot(
                        kx_arr,
                        xdata,
                        title,
                        f"$k_x$ {rho_str}",
                        var_labels_fancy,
                        var_labels_plain,
                        fit,
                        kmult_var,
                        minmax,
                        vars_,
                        "kx",
                        state,
                    )
                    if fig is not None:
                        figs.append((fig, f"_kx_ky{ky_sel}"))

                    # Data output
                    comment = [f"kyind = {ky_sel}, {zstr}"]
                    dat = np.column_stack([kx_arr, xdata])
                    if dat_output_enabled(state):
                        write_dat(
                            state,
                            "spectra",
                            dat,
                            species=[sp],
                            header=["kx"] + var_labels_plain,
                            comment_lines=comment,
                            append=True,
                            time=frame_time,
                        )
                    if state.out_format[1]:
                        write_h5(
                            state,
                            "spectra",
                            dat,
                            species=[sp],
                            header=["kx"] + var_labels_plain,
                            comment_lines=comment,
                            append=True,
                            time=frame_time,
                        )

                # 2D spectrum output
                figs_2d: list[tuple] = []
                if spectrum_2d:
                    xydata = xysumspec[n_frame, :, :, :, isp]  # (nkxpos, nky0, nvars)

                    ky_header = [f"{k:.6g}" for k in ky_axes]
                    for ivar in range(nvars):
                        vl = var_labels_plain[ivar]
                        dat_xy = np.column_stack([kx_arr, xydata[:, :, ivar]])
                        xy_header = ["kx"] + [f"{vl}(ky={k})" for k in ky_header]

                        if dat_output_enabled(state):
                            write_dat(
                                state,
                                "spectra",
                                dat_xy,
                                species=[sp],
                                header=xy_header,
                                comment_lines=[f"2D spectrum: |{vl}|^2(kx,ky), {zstr}"],
                                append=True,
                                time=frame_time,
                            )
                        if state.out_format[1]:
                            write_h5(
                                state,
                                "spectra",
                                dat_xy,
                                species=[sp],
                                header=xy_header,
                                append=True,
                                time=frame_time,
                            )

                    # 2D plots
                    figs_2d = _spectra_plot_2d(
                        kx_arr,
                        ky_axes,
                        xydata,
                        var_labels_fancy,
                        var_labels_plain,
                        rho_str,
                        zstr,
                        species_name=sp_name,
                    )

                # Save PNGs per-frame (with frame_nr for time-resolved)
                fr = n_frame if n_frames > 1 else None
                if state.out_format[2]:
                    for fig, suffix in figs:
                        save_figure(
                            state,
                            fig,
                            "spectra",
                            species=[sp],
                            suffix=suffix,
                            fmt="png",
                            frame_nr=fr,
                        )
                    if spectrum_2d:
                        for fig, suffix in figs_2d:
                            save_figure(
                                state,
                                fig,
                                "spectra",
                                species=[sp],
                                suffix=suffix,
                                fmt="png",
                                frame_nr=fr,
                            )

                # Collect figures for PS/PDF (deferred until after frame loop)
                all_species_figs.extend([fig for fig, _ in figs])
                if spectrum_2d:
                    all_species_figs.extend([fig for fig, _ in figs_2d])

            # --- After frame loop: save all figures for this species to PS/PDF ---
            if state.out_format[3] and all_species_figs:
                ps_path = save_multipage_ps(
                    state, all_species_figs, "spectra", species=[sp]
                )
                if ps_path:
                    state.series.recent_ps = [ps_path]
                save_multipage_pdf(state, all_species_figs, "spectra", species=[sp])

            for fig in all_species_figs:
                plt.close(fig)


# ---------------------------------------------------------------------------
# Spectrum computation helpers
# ---------------------------------------------------------------------------


def _calc_kx_amplitude(
    data: np.ndarray,
    par: Any,
    ky_sel: int,
    zslice: Any,
    nzind: int,
    nkxpos: int,
    jac: np.ndarray | None,
    local: bool,
) -> np.ndarray:
    """Compute kx amplitude spectrum |A(kx)|^2.

    Parameters
    ----------
    data : complex 3D array (nkx0, nky0, nz0)
    par : GeneParameters
    ky_sel : ky index (-1 for average over all ky)
    zslice : z-index or slice(None) for all z
    nzind : number of z points in the slice
    nkxpos : number of positive kx modes (nkx0//2)
    jac : jacobian normalization array
    local : True for flux-tube

    Returns
    -------
    1D array of shape (nkxpos,)
    """
    nkx0 = par.nkx0
    nky0 = par.nky0

    # Work array: (nkxpos, nzind)
    if nzind == 1 and not isinstance(zslice, slice):
        d = data[:, :, zslice : zslice + 1]
    else:
        d = (
            data[:, :, zslice]
            if isinstance(zslice, slice)
            else data[:, :, zslice : zslice + 1]
        )

    # Ensure 3D
    if d.ndim == 2:
        d = d[:, :, np.newaxis]

    nz_actual = d.shape[2]
    xtmp = np.zeros((nkxpos, nz_actual))

    if ky_sel == -1:
        # Average over all ky modes
        # kx = 0
        xtmp[0, :] = np.abs(d[0, 0, :]) ** 2
        if nky0 > 1:
            xtmp[0, :] += 2.0 * np.sum(np.abs(d[0, 1:nky0, :]) ** 2, axis=0)

        # Interior kx: combine +kx and -kx
        if nkxpos > 1:
            pos_kx = (
                np.abs(d[1:nkxpos, 1:nky0, :]) ** 2
                if nky0 > 1
                else np.zeros((nkxpos - 1, 0, nz_actual))
            )
            neg_kx = (
                np.abs(d[nkx0 - nkxpos + 1 : nkx0, 1:nky0, :]) ** 2
                if nky0 > 1
                else np.zeros((nkxpos - 1, 0, nz_actual))
            )
            # Reverse the neg_kx along kx axis to align with pos_kx
            neg_kx = neg_kx[::-1, :, :]

            ky0_contrib = np.abs(d[1:nkxpos, 0:1, :]) ** 2
            xtmp[1:nkxpos, :] = np.sum(ky0_contrib, axis=1)
            if nky0 > 1:
                xtmp[1:nkxpos, :] += np.sum(pos_kx + neg_kx, axis=1)
    else:
        # Specific ky mode
        if par.ky0_ind == 0 and ky_sel == 0:
            # Zero ky mode: no -kx pairing
            xtmp[0, :] = np.abs(d[0, 0, :]) ** 2
            if nkxpos > 1:
                xtmp[1:nkxpos, :] = np.abs(d[1:nkxpos, 0, :]) ** 2
        else:
            xtmp[0, :] = np.abs(d[0, ky_sel, :]) ** 2
            if nkxpos > 1:
                xtmp[1:nkxpos, :] = (
                    np.abs(d[1:nkxpos, ky_sel, :]) ** 2
                    + np.abs(d[nkx0 - nkxpos + 1 : nkx0, ky_sel, :]) ** 2
                )[::-1, :]  # reversed to match +kx ordering

    # Weight by Jacobian if z-averaging
    if nzind > 1 and jac is not None:
        if local:
            # jac shape (nz0,), or for the z-slice
            j = jac[zslice] if isinstance(zslice, slice) else jac[zslice : zslice + 1]
            if j.ndim == 1:
                xtmp *= j[np.newaxis, :]
        else:
            j = jac[0, zslice] if jac.ndim > 1 else jac[zslice]
            if isinstance(j, np.ndarray):
                xtmp *= j[np.newaxis, :] if j.ndim == 1 else j[:nkxpos, :]

    # Average over z
    if nz_actual > 1:
        return np.sum(xtmp, axis=1) / par.nz0
    return xtmp[:, 0]


def _calc_ky_amplitude(
    data: np.ndarray,
    par: Any,
    kx_sel: int,
    zslice: Any,
    nzind: int,
    jac: np.ndarray | None,
    local: bool,
) -> np.ndarray:
    """Compute ky amplitude spectrum |A(ky)|^2.

    Parameters
    ----------
    data : complex 3D array (nkx0, nky0, nz0)
    par : GeneParameters
    kx_sel : kx index (-1 for average over all kx)
    zslice : z-index or slice(None) for all z
    nzind : number of z points in the slice
    jac : jacobian normalization array
    local : True for flux-tube

    Returns
    -------
    1D array of shape (nky0,)
    """
    nky0 = par.nky0

    if nzind == 1 and not isinstance(zslice, slice):
        d = data[:, :, zslice : zslice + 1]
    else:
        d = (
            data[:, :, zslice]
            if isinstance(zslice, slice)
            else data[:, :, zslice : zslice + 1]
        )

    if d.ndim == 2:
        d = d[:, :, np.newaxis]

    nz_actual = d.shape[2]
    ytmp = np.zeros((nky0, nz_actual))

    if kx_sel == -1:
        # Sum |A|^2 over all kx modes
        ytmp[:, :] = np.sum(np.abs(d) ** 2, axis=0)
    else:
        # Specific kx mode
        ytmp[:, :] = np.abs(d[kx_sel, :, :]) ** 2

    # Weight by Jacobian if z-averaging
    if nzind > 1 and jac is not None:
        if local:
            j = jac[zslice] if isinstance(zslice, slice) else jac[zslice : zslice + 1]
            if j.ndim == 1:
                ytmp *= j[np.newaxis, :]
        else:
            j = jac[0, zslice] if jac.ndim > 1 else jac[zslice]
            if isinstance(j, np.ndarray):
                ytmp *= j[np.newaxis, :] if j.ndim == 1 else j

    # Average over z
    if nz_actual > 1:
        return np.sum(ytmp, axis=1) / par.nz0
    return ytmp[:, 0]


def _calc_kxy_amplitude(
    data: np.ndarray,
    par: Any,
    zslice: Any,
    nzind: int,
    nkxpos: int,
    jac: np.ndarray | None,
    local: bool,
) -> np.ndarray:
    """Compute 2D amplitude spectrum |A(kx,ky)|^2.

    Folds negative-kx modes onto positive kx, weights by Jacobian,
    and averages over z. Consistent with _calc_kx_amplitude: summing
    the result over ky reproduces the kx spectrum (with ky_sel=-1).

    Parameters
    ----------
    data : complex 3D array (nkx0, nky0, nz0)
    par : GeneParameters
    zslice : z-index or slice(None) for all z
    nzind : number of z points in the slice
    nkxpos : number of positive kx modes (nkx0//2)
    jac : jacobian normalization array
    local : True for flux-tube

    Returns
    -------
    2D array of shape (nkxpos, nky0)
    """
    nkx0 = par.nkx0
    nky0 = par.nky0

    if nzind == 1 and not isinstance(zslice, slice):
        d = data[:, :, zslice : zslice + 1]
    else:
        d = (
            data[:, :, zslice]
            if isinstance(zslice, slice)
            else data[:, :, zslice : zslice + 1]
        )

    if d.ndim == 2:
        d = d[:, :, np.newaxis]

    nz_actual = d.shape[2]
    xytmp = np.zeros((nkxpos, nky0, nz_actual))

    # kx = 0
    xytmp[0, 0, :] = np.abs(d[0, 0, :]) ** 2
    if nky0 > 1:
        xytmp[0, 1:nky0, :] = 2.0 * np.abs(d[0, 1:nky0, :]) ** 2

    # Interior kx: fold -kx onto +kx
    if nkxpos > 1:
        # ky=0: just +kx (matching _calc_kx_amplitude convention)
        xytmp[1:nkxpos, 0, :] = np.abs(d[1:nkxpos, 0, :]) ** 2
        # ky>0: |A(+kx)|^2 + |A(-kx)|^2
        if nky0 > 1:
            pos_kx = np.abs(d[1:nkxpos, 1:nky0, :]) ** 2
            neg_kx = np.abs(d[nkx0 - nkxpos + 1 : nkx0, 1:nky0, :]) ** 2
            neg_kx = neg_kx[::-1, :, :]  # align with positive kx ordering
            xytmp[1:nkxpos, 1:nky0, :] = pos_kx + neg_kx

    # Weight by Jacobian if z-averaging
    if nzind > 1 and jac is not None:
        if local:
            j = jac[zslice] if isinstance(zslice, slice) else jac[zslice : zslice + 1]
            if j.ndim == 1:
                xytmp *= j[np.newaxis, np.newaxis, :]
        else:
            j = jac[0, zslice] if jac.ndim > 1 else jac[zslice]
            if isinstance(j, np.ndarray):
                if j.ndim == 1:
                    xytmp *= j[np.newaxis, np.newaxis, :]
                else:
                    xytmp *= j[:nkxpos, np.newaxis, :]

    # Average over z
    if nz_actual > 1:
        return np.sum(xytmp, axis=2) / par.nz0
    return xytmp[:, :, 0]


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def _spectra_plot(
    k_arr: np.ndarray,
    spectra: np.ndarray,
    title: str,
    xtitle: str,
    var_labels_fancy: list[str],
    var_labels_plain: list[str],
    fit: list[float],
    kmult_var: list[bool],
    minmax: list[float],
    vars_: list[int],
    xname: str,
    state: Any,
) -> Any:
    """Create amplitude spectra figure with log and linear subplots.

    Transpiled from IDL spectra_plot.

    Returns matplotlib Figure or None.
    """
    import matplotlib.pyplot as plt

    if spectra.ndim == 1:
        spectra = spectra[:, np.newaxis]

    nvars = spectra.shape[1]
    nk = len(k_arr)
    if nk < 2:
        return None

    fig, (ax_log, ax_lin) = plt.subplots(2, 1, figsize=(8, 8))

    # Color cycling consistent with IDL
    colors = [f"C{j % 10}" for j in range(nvars)]

    max_val = np.max(spectra)
    min_val = np.min(spectra[spectra > 0]) if np.any(spectra > 0) else minmax[0]
    max_val = min(max_val, minmax[1])
    min_val = max(min_val, minmax[0])

    # --- Log-log plot ---
    ax_log.set_title(title)
    ax_log.set_xlabel(xtitle)
    ax_log.set_ylabel(r"$\langle |A|^2 \rangle$")

    posv = k_arr > 0
    for ivar in range(nvars):
        label = (
            var_labels_fancy[ivar]
            if ivar < len(var_labels_fancy)
            else f"var {vars_[ivar]}"
        )
        ydata = spectra[:, ivar].copy()
        if kmult_var[ivar] if ivar < len(kmult_var) else False:
            ydata = k_arr**2 * ydata
            label += r" $\times k^2$"

        if np.any(posv) and np.any(ydata[posv] > 0):
            ax_log.plot(k_arr[posv], ydata[posv], color=colors[ivar], label=label)

    ax_log.set_xscale("log")
    ax_log.set_yscale("log")
    if min_val > 0 and max_val > min_val:
        ax_log.set_ylim(min_val, max_val)
    ax_log.legend(fontsize="small")

    # Power-law fit
    if sum(fit) > 0 and nk > 2:
        i_start = max(0, int(fit[0] * nk))
        i_end = min(nk - 1, int(fit[1] * nk))
        if i_end > i_start:
            for ivar in range(nvars):
                yf = spectra[i_start : i_end + 1, ivar]
                xf = k_arr[i_start : i_end + 1]
                valid = (xf > 0) & (yf > 0)
                if np.sum(valid) > 1:
                    try:
                        coeffs = np.polyfit(np.log10(xf[valid]), np.log10(yf[valid]), 1)
                        slope = coeffs[0]
                        intercept = coeffs[1]
                        vl = (
                            var_labels_plain[ivar]
                            if ivar < len(var_labels_plain)
                            else f"var{vars_[ivar]}"
                        )
                        print(f"  <|{vl}|^2> ~ {xname}^{rm0es(slope, prec=2)}")
                        # Plot fit line
                        fit_x = k_arr[
                            max(0, int(0.75 * fit[0] * nk)) : min(
                                nk, int(1.25 * fit[1] * nk) + 1
                            )
                        ]
                        fit_valid = fit_x > 0
                        if np.any(fit_valid):
                            fit_y = 10**intercept * fit_x[fit_valid] ** slope
                            ax_log.plot(
                                fit_x[fit_valid],
                                fit_y,
                                color=colors[ivar],
                                linestyle=":",
                                alpha=0.7,
                            )
                    except (ValueError, np.linalg.LinAlgError):
                        pass

    # --- Linear plot ---
    ax_lin.set_xlabel(xtitle)
    ax_lin.set_ylabel(r"$\langle |A|^2 \rangle$")
    for ivar in range(nvars):
        label = (
            var_labels_fancy[ivar]
            if ivar < len(var_labels_fancy)
            else f"var {vars_[ivar]}"
        )
        ydata = spectra[:, ivar].copy()
        if kmult_var[ivar] if ivar < len(kmult_var) else False:
            ydata = k_arr**2 * ydata
        ax_lin.plot(k_arr, ydata, color=colors[ivar], label=label)

    ax_lin.legend(fontsize="small")

    fig.tight_layout()
    return fig


def _spectra_plot_2d(
    kx_arr: np.ndarray,
    ky_arr: np.ndarray,
    xydata: np.ndarray,
    var_labels_fancy: list[str],
    var_labels_plain: list[str],
    rho_str: str,
    zstr: str,
    species_name: str = "",
) -> list[tuple[Any, str]]:
    """Create 2D pcolormesh plots of |A(kx,ky)|^2 for each variable.

    Parameters
    ----------
    kx_arr : 1D array (nkxpos,)
    ky_arr : 1D array (nky0,)
    xydata : 3D array (nkxpos, nky0, nvars)
    var_labels_fancy : LaTeX variable names
    var_labels_plain : plain variable names
    rho_str : rho string for axis labels
    zstr : z-index string for title
    species_name : species name for title

    Returns
    -------
    List of (figure, suffix) tuples
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    figs = []
    nvars = xydata.shape[2]

    for ivar in range(nvars):
        spec2d = xydata[:, :, ivar]
        vl_fancy = (
            var_labels_fancy[ivar] if ivar < len(var_labels_fancy) else f"var {ivar}"
        )
        vl_plain = (
            var_labels_plain[ivar] if ivar < len(var_labels_plain) else f"var{ivar}"
        )

        fig, ax = plt.subplots(figsize=(8, 6))

        vmin = np.min(spec2d[spec2d > 0]) if np.any(spec2d > 0) else 1e-30
        vmax = np.max(spec2d) if np.max(spec2d) > 0 else 1.0

        pcm = ax.pcolormesh(
            ky_arr,
            kx_arr,
            spec2d,
            shading="nearest",
            cmap="viridis",
            norm=LogNorm(vmin=vmin, vmax=vmax),
        )
        fig.colorbar(pcm, ax=ax, label=r"$\langle |A|^2 \rangle$")
        ax.set_xlabel(f"$k_y$ {rho_str}")
        ax.set_ylabel(f"$k_x$ {rho_str}")
        title = rf"$|{vl_fancy}|^2$($k_x$, $k_y$), {zstr}"
        if species_name:
            title = f"{species_name} - {title}"
        ax.set_title(title)
        fig.tight_layout()

        figs.append((fig, f"_2d_{vl_plain}"))

    return figs
