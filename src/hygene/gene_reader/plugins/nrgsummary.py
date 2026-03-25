"""Nrg summary diagnostic plugin.

Transpiled from IDL prog/nrgsummary.pro + internal/nrg_lib.pro plot_nrg_data (lines
376-1032).

Plots all nrg data time traces, computes growth rates via log-linear fitting, saturation
averages with statistical errors, and optionally converts to SI units. Also computes
diffusivities D and chi from particle and heat fluxes.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from hygene.gene_reader.core.state import DiagState
from hygene.gene_reader.lib.nrg_lib import (
    NRG_FANCY,
    NRG_LABELS,
    compute_correlation_time,
    stat_avg_err,
)
from hygene.gene_reader.lib.tools import get_var_string, rm0es, rm_idl_fmt
from hygene.gene_reader.plugins.base import (
    DiagInfo,
    DiagnosticPlugin,
    DiagType,
    ExternalVar,
)


class NrgSummaryPlugin(DiagnosticPlugin):
    """Summary of all nrg data with growth rates and saturation levels.

    Plots time traces of nrg fields for each species, computes growth rates via linear
    fitting of log(data), time-averaged saturation values with statistical errors, and
    diffusivity coefficients. Optionally outputs SI unit conversions.
    """

    def __init__(self, state: DiagState) -> None:
        super().__init__(state)

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.NRG,
            title="summary",
            help_text=("Plots all nrg data, lists growth rates and saturation levels"),
            ext_vars=[
                ExternalVar(
                    "t_corr",
                    "t_corr",
                    "0",
                ),
                ExternalVar(
                    "show_SI",
                    "show_SI",
                    "1",
                ),
                ExternalVar(
                    "show_sdev",
                    "show_sdev",
                    "1",
                ),
            ],
        )

    def init(self) -> None:
        """Empty init -- nrg data is read by nrg_loop."""
        pass

    def loop(self) -> None:
        """Empty loop -- nrg data is read all at once by nrg_loop."""
        pass

    def output(self) -> None:
        """Produce nrg summary: time traces, growth rates, saturation values.

        Transpiled from IDL plot_nrg_data (nrg_lib.pro lines 376-1032).
        Creates separate PS pages for time traces, growth rate table,
        saturation table, and SI table.
        """
        import matplotlib.pyplot as plt
        from hygene.gene_reader.output.device import (
            save_figure,
            save_multipage_ps,
            write_dat,
            write_h5,
        )

        state = self.state
        par = state.par
        series = state.series
        ev = self.ext_vars

        # Parse external variables
        t_corr_in = _parse_float(ev.get("t_corr", 0))
        if t_corr_in == 0 and not par.nonlinear:
            t_corr_in = 0  # no errors for linear
        elif t_corr_in == 0 and par.nonlinear:
            t_corr_in = -1  # auto for nonlinear

        show_SI = bool(_parse_int(ev.get("show_SI", 1)))
        show_sdev = bool(_parse_int(ev.get("show_sdev", 1)))

        nrg = state.nrg
        if nrg is None:
            print("nrgsummary: no nrg data found")
            return

        nrg_time = nrg["time"]
        nrg_data = nrg["data"]
        nrg_steps = len(nrg_time)

        if nrg_steps <= 1:
            print("nrgsummary: too few time points in nrg file")
            return

        nrgcols = par.nrgcols
        nfluxes = nrgcols - 4
        n_spec = par.n_spec if par.n_spec > 0 else nrg_data.shape[1] // nrgcols
        log_plot = not par.nonlinear

        # Time window
        step_start = max(0, 1 if par.comp_type not in ("'EV'", "EV") else 0)
        step_end = nrg_steps - 1

        if state.start_t > 0 or state.end_t > 0:
            for t in range(nrg_steps):
                if nrg_time[t] >= state.start_t:
                    step_start = t
                    break
            for t in range(step_start, nrg_steps):
                if nrg_time[t] >= state.end_t:
                    step_end = t
                    break

        if step_start >= step_end:
            print("nrgsummary: chosen nrg time window too small or out of range")
            return

        step_end - step_start
        fit_start = step_start
        fit_end = step_end

        # --- Compute growth rates and saturation values ---
        gr_vals = np.zeros(n_spec * nrgcols)
        sat_vals = np.zeros(n_spec * nrgcols)
        sat_err_vals = np.zeros(n_spec * nrgcols)
        sat_sdev_vals = np.zeros(n_spec * nrgcols)

        # Compute correlation times if requested
        if t_corr_in < 0:
            # Auto-compute per field
            t_corr = np.zeros(n_spec * nrgcols)
            for c in range(n_spec * nrgcols):
                field_data = nrg_data[fit_start : fit_end + 1, c]
                field_time = nrg_time[fit_start : fit_end + 1]
                tc = compute_correlation_time(field_time, field_data)
                t_corr[c] = tc
                if tc > 0:
                    print(f"nrg correlation time: {rm0es(tc)} for nrg/spec field {c}")
        elif t_corr_in > 0:
            t_corr = np.full(n_spec * nrgcols, t_corr_in)
        else:
            t_corr = np.zeros(n_spec * nrgcols)

        for sf in range(n_spec * nrgcols):
            fit_data = nrg_data[fit_start : fit_end + 1, sf]
            fit_time = nrg_time[fit_start : fit_end + 1]

            # Growth rate: linear fit of log(|data|) vs time
            valid = np.abs(fit_data) > 1e-15
            if np.any(valid):
                log_data = np.log(np.abs(fit_data[valid]))
                t_valid = fit_time[valid]
                if len(t_valid) >= 2:
                    coeffs = np.polyfit(t_valid, log_data, 1)
                    gr_vals[sf] = coeffs[0]  # slope = growth rate
                else:
                    gr_vals[sf] = 0.0
            else:
                gr_vals[sf] = 0.0

            # Saturation average with errors
            tc = t_corr[sf] if len(t_corr) > sf else 0.0
            avg, err, sdev = stat_avg_err(fit_time, fit_data, t_corr=tc)
            sat_vals[sf] = avg
            sat_err_vals[sf] = err
            sat_sdev_vals[sf] = sdev

        # Overall growth rate from first 4 columns of first species
        gr_max = np.max(gr_vals[:4])
        gr_min = np.min(gr_vals[:4])
        if gr_max > 0 and gr_min / gr_max > 0.98:
            gr_str_tot = (
                f"series growth rate: {rm0es(gr_vals[0] / 2.0, prec=4)} "
                + get_var_string(state, -1, time=True, ounit=True)
            )
        else:
            gr_str_tot = "series growth rate: not converged"

        if not par.nonlinear:
            print(gr_str_tot)

        # --- Geometry factor for diffusivities ---
        geom = series.geom
        if geom is not None and geom.gxx is not None and geom.jac_norm is not None:
            if par.norm_flux_projection:
                geo_fac = float(np.mean(np.sqrt(geom.gxx) * geom.jac_norm))
            else:
                geo_fac = float(np.mean(geom.gxx * geom.jac_norm))
        else:
            geo_fac = 1.0

        # --- Diffusivity coefficients D and Chi ---
        sat_vals2 = np.full(n_spec * 4, np.nan)
        sat_err_vals2 = np.full(n_spec * 4, np.nan)
        sat_sdev_vals2 = np.full(n_spec * 4, np.nan)

        counter = 0
        for sf in range(n_spec * nrgcols):
            sp_nr = sf // nrgcols
            col = sf % nrgcols
            if sp_nr >= len(state.species):
                continue
            sp = state.species[sp_nr]

            if col == 4:  # G_es
                if sp.omn != 0.0:
                    dfac = series.Lref / (sp.omn * sp.dens * series.nref * geo_fac)
                    sat_vals2[counter] = sat_vals[sf] * dfac
                    sat_err_vals2[counter] = sat_err_vals[sf] * dfac
                    sat_sdev_vals2[counter] = sat_sdev_vals[sf] * dfac
                counter += 1
            elif col == 5:  # G_em
                if sp.omn != 0.0:
                    dfac = series.Lref / (sp.omn * sp.dens * series.nref * geo_fac)
                    sat_vals2[counter] = sat_vals[sf] * dfac
                    sat_err_vals2[counter] = sat_err_vals[sf] * dfac
                    sat_sdev_vals2[counter] = sat_sdev_vals[sf] * dfac
                counter += 1
            elif col == 6:  # Q_es
                if sp.omt != 0.0:
                    dfac = series.Lref / (
                        sp.omt
                        * sp.dens
                        * series.nref
                        * sp.temp
                        * series.Tref
                        * series.Qref
                        * geo_fac
                    )
                    sat_vals2[counter] = sat_vals[sf] * dfac
                    sat_err_vals2[counter] = sat_err_vals[sf] * dfac
                    sat_sdev_vals2[counter] = sat_sdev_vals[sf] * dfac
                counter += 1
            elif col == 7:  # Q_em
                if sp.omt != 0.0:
                    dfac = series.Lref / (
                        sp.omt
                        * sp.dens
                        * series.nref
                        * sp.temp
                        * series.Tref
                        * series.Qref
                        * geo_fac
                    )
                    sat_vals2[counter] = sat_vals[sf] * dfac
                    sat_err_vals2[counter] = sat_err_vals[sf] * dfac
                    sat_sdev_vals2[counter] = sat_sdev_vals[sf] * dfac
                counter += 1

        # === PLOTTING ===

        time_unit = get_var_string(state, 0, time=True, units=True)
        time_ounit = get_var_string(state, -1, time=True, ounit=True)
        time_range_str = (
            f"[{rm0es(nrg_time[fit_start])}, "
            f"{rm0es(nrg_time[fit_end])}] {time_ounit} "
            f"({fit_end - fit_start + 1} nrg steps)"
        )

        # --- Time trace plots: one page per species for moments, one for fluxes ---
        # IDL structure: separate page for each species' moments and fluxes
        colors_mom = ["C0", "C1", "C2", "C3"]
        colors_flux = ["C0", "C1", "C2", "C3", "C4", "C5"]

        t_plot = nrg_time[step_start : step_end + 1]
        has_fluxes = nrgcols > 4

        # Collect all time trace figures
        trace_figures = []

        for sp in range(n_spec):
            sp_name = state.species[sp].name if sp < len(state.species) else f"sp{sp}"

            # --- Moments figure (one per species) ---
            # Size to better fill letter page (8.5x11 in)
            fig_mom, ax_mom = plt.subplots(figsize=(7.5, 5.5))
            for f in range(min(4, nrgcols)):
                col_idx = sp * nrgcols + f
                y_data = nrg_data[step_start : step_end + 1, col_idx]
                label = NRG_FANCY[f] if f < len(NRG_FANCY) else f"col{f}"
                ax_mom.plot(t_plot, y_data, color=colors_mom[f % 4], label=label)
            if log_plot:
                ax_mom.set_yscale("log")
            ax_mom.set_xlabel(time_unit)
            ax_mom.set_ylabel("nrg")
            ax_mom.set_title(sp_name)
            ax_mom.legend(fontsize="small", loc="best")
            ax_mom.set_xlim(t_plot[0], t_plot[-1])
            # Time window markers (only if within data range)
            if state.start_t > t_plot[0] and state.start_t < t_plot[-1]:
                ax_mom.axvline(state.start_t, color="r", linewidth=2, alpha=0.5)
            if state.end_t > t_plot[0] and state.end_t < t_plot[-1]:
                ax_mom.axvline(state.end_t, color="r", linewidth=2, alpha=0.5)
            fig_mom.tight_layout()
            trace_figures.append(fig_mom)

            # --- Fluxes figure (one per species, if nrgcols > 4) ---
            if has_fluxes:
                fig_flux, ax_flux = plt.subplots(figsize=(7.5, 5.5))
                for f in range(4, nrgcols):
                    col_idx = sp * nrgcols + f
                    y_data = nrg_data[step_start : step_end + 1, col_idx]
                    label = NRG_FANCY[f] if f < len(NRG_FANCY) else f"col{f}"
                    ax_flux.plot(
                        t_plot,
                        y_data,
                        color=colors_flux[(f - 4) % 6],
                        label=label,
                    )
                ax_flux.axhline(0, color="gray", linewidth=0.5)
                ax_flux.set_xlabel(time_unit)
                ax_flux.set_ylabel("flux")
                ax_flux.set_title(sp_name + " fluxes")
                ax_flux.legend(fontsize="small", loc="best")
                ax_flux.set_xlim(t_plot[0], t_plot[-1])
                if state.start_t > t_plot[0] and state.start_t < t_plot[-1]:
                    ax_flux.axvline(state.start_t, color="r", linewidth=2, alpha=0.5)
                if state.end_t > t_plot[0] and state.end_t < t_plot[-1]:
                    ax_flux.axvline(state.end_t, color="r", linewidth=2, alpha=0.5)
                fig_flux.tight_layout()
                trace_figures.append(fig_flux)

        # --- Write total flux .dat files per species ---
        for isp in range(
            min(n_spec, len(state.spec_select) if state.spec_select else n_spec)
        ):
            sp = state.spec_select[isp] if state.spec_select else isp
            t_out = nrg_time - nrg_time[0]
            g_tot = nrg_data[:, sp * nrgcols + 4] + nrg_data[:, sp * nrgcols + 5]
            q_tot = nrg_data[:, sp * nrgcols + 6] + nrg_data[:, sp * nrgcols + 7]
            if nrgcols >= 10:
                p_tot = nrg_data[:, sp * nrgcols + 8] + nrg_data[:, sp * nrgcols + 9]
                dat = np.column_stack([t_out, g_tot, q_tot, p_tot])
                headers = ["t", "G_tot", "Q_tot", "P_tot"]
            else:
                dat = np.column_stack([t_out, g_tot, q_tot])
                headers = ["t", "G_tot", "Q_tot"]

            write_dat(state, self.name, dat, species=[sp], header=headers)
            write_h5(state, self.name, dat, species=[sp], header=headers)

        # --- Page 2: Growth rate table ---
        fig_gr = _make_growth_rate_figure(
            state,
            par,
            n_spec,
            nrgcols,
            gr_vals,
            gr_str_tot,
            nrg_time,
            fit_start,
            fit_end,
            time_ounit,
            time_range_str,
        )

        # --- Page 3: Saturation averages table (code units) ---
        fig_sat = _make_saturation_figure(
            state,
            par,
            n_spec,
            nrgcols,
            nfluxes,
            sat_vals,
            sat_err_vals,
            sat_sdev_vals,
            sat_vals2,
            sat_err_vals2,
            sat_sdev_vals2,
            nrg_time,
            fit_start,
            fit_end,
            show_sdev,
            time_range_str,
        )

        # --- Page 4: SI units table (optional) ---
        fig_si = None
        if show_SI:
            fig_si = _make_si_figure(
                state,
                par,
                series,
                n_spec,
                nrgcols,
                nfluxes,
                geo_fac,
                sat_vals,
                sat_err_vals,
                sat_sdev_vals,
                sat_vals2,
                sat_err_vals2,
                sat_sdev_vals2,
                nrg_time,
                fit_start,
                fit_end,
                show_sdev,
                time_range_str,
            )

        # --- Collect all figures and save ---
        # IDL order: trace plots (moments/fluxes per species), growth rates,
        # saturation, SI
        all_figures = trace_figures + [fig_gr, fig_sat]
        if fig_si is not None:
            all_figures.append(fig_si)

        # Check output format settings
        out_format = (
            state.out_format if state.out_format else [True, False, False, False]
        )
        ps_enabled = len(out_format) > 3 and out_format[3]
        png_enabled = len(out_format) > 2 and out_format[2]

        if ps_enabled:
            # Save single multi-page PS file (like IDL)
            ps_path = save_multipage_ps(state, all_figures, self.name)
            if ps_path:
                state.series.recent_ps = [ps_path]

        # Only save individual PNG files if PNG output is explicitly enabled
        if png_enabled:
            for i, fig in enumerate(trace_figures):
                save_figure(state, fig, self.name, suffix=f"_traces_{i}", fmt="png")
            save_figure(state, fig_gr, self.name, suffix="_growthrates", fmt="png")
            save_figure(state, fig_sat, self.name, suffix="_saturation", fmt="png")
            if fig_si is not None:
                save_figure(state, fig_si, self.name, suffix="_SI", fmt="png")

        # --- Close all figures ---
        for fig in trace_figures:
            plt.close(fig)
        plt.close(fig_gr)
        plt.close(fig_sat)
        if fig_si is not None:
            plt.close(fig_si)

        # --- Console output ---
        _print_console_tables(
            state,
            par,
            series,
            n_spec,
            nrgcols,
            nfluxes,
            geo_fac,
            gr_vals,
            gr_str_tot,
            sat_vals,
            sat_err_vals,
            sat_sdev_vals,
            sat_vals2,
            sat_err_vals2,
            sat_sdev_vals2,
            nrg_time,
            fit_start,
            fit_end,
            show_SI,
            show_sdev,
            time_ounit,
            time_range_str,
        )


def _make_growth_rate_figure(
    state: DiagState,
    par: Any,
    n_spec: int,
    nrgcols: int,
    gr_vals: np.ndarray,
    gr_str_tot: str,
    nrg_time: np.ndarray,
    fit_start: int,
    fit_end: int,
    time_ounit: str,
    time_range_str: str,
) -> Any:
    """Create a matplotlib figure with growth rate table (separate PS page).

    IDL: rm0es(gr_vals[...]) without prec - uses default precision.
    """
    import matplotlib.pyplot as plt

    sp_names = [
        state.species[sp].name if sp < len(state.species) else f"sp{sp}"
        for sp in range(n_spec)
    ]

    # Build table data - IDL format: γ(fancy_label) | species values
    # Use prec=4 for growth rates (reasonable precision)
    gr_rows = []
    for j in range(nrgcols):
        fancy = NRG_FANCY[j] if j < len(NRG_FANCY) else f"col{j}"
        row = [r"$\gamma$(" + fancy + ")"]
        for sp in range(n_spec):
            row.append(rm0es(gr_vals[j + nrgcols * sp], prec=4))
        gr_rows.append(row)

    col_labels = [r"$\gamma$ / (" + time_ounit + ")"] + sp_names

    # Use figure size that better fills letter page
    fig, ax = plt.subplots(figsize=(7.5, 9.0))
    ax.axis("off")

    table = ax.table(
        cellText=gr_rows,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.6)

    # Header row styling
    for j in range(len(col_labels)):
        cell = table[(0, j)]
        cell.set_facecolor("#e6e6e6")
        cell.set_text_props(weight="bold")

    fig.suptitle(
        f"{gr_str_tot}\ncalculated in time range {time_range_str}",
        fontsize=9,
        y=0.95,
    )
    fig.tight_layout(rect=(0, 0.02, 1, 0.92))

    return fig


def _make_saturation_figure(
    state: DiagState,
    par: Any,
    n_spec: int,
    nrgcols: int,
    nfluxes: int,
    sat_vals: np.ndarray,
    sat_err_vals: np.ndarray,
    sat_sdev_vals: np.ndarray,
    sat_vals2: np.ndarray,
    sat_err_vals2: np.ndarray,
    sat_sdev_vals2: np.ndarray,
    nrg_time: np.ndarray,
    fit_start: int,
    fit_end: int,
    show_sdev: bool,
    time_range_str: str,
) -> Any:
    """Create a matplotlib figure with saturation averages table (code units).

    IDL: get_nrg_string(j,/units) for row labels, rm0es(...,prec=2) for values.
    """
    import matplotlib.pyplot as plt

    sp_names = [
        state.species[sp].name if sp < len(state.species) else f"sp{sp}"
        for sp in range(n_spec)
    ]

    # Get normalization strings for units
    rho_str, vel_str = _get_nrg_norm_strings_simple(state)
    Lref_str = (
        rm_idl_fmt(state.series.Lref_str) if hasattr(state.series, "Lref_str") else "L"
    )

    # Build saturation table with IDL format: get_nrg_string(j,/units)
    sat_rows = []

    for j in range(nrgcols):
        fancy = NRG_FANCY[j] if j < len(NRG_FANCY) else f"col{j}"
        unit = _get_nrg_unit_string_full(state, j, rho_str, vel_str, Lref_str)
        row = [fancy + " / " + unit]
        for sp in range(n_spec):
            idx = j + nrgcols * sp
            # IDL: rm0es(sat_vals[...],prec=2)
            val_str = rm0es(sat_vals[idx], prec=2)
            if sat_err_vals[idx] != 0:
                # IDL: '!9+!6' = ± symbol
                val_str += r"$\pm$" + rm0es(sat_err_vals[idx], prec=2)
            if show_sdev and sat_sdev_vals[idx] != 0:
                # IDL: '(!7r!6=' = (σ=
                val_str += r" ($\sigma$=" + rm0es(sat_sdev_vals[idx], prec=2) + ")"
            row.append(val_str)
        sat_rows.append(row)

    # Add diffusivity rows (D_es, D_em, Chi_es, Chi_em) - indices 10-13
    diff_fancy = [
        r"$\langle D_\mathrm{es}\rangle$",
        r"$\langle D_\mathrm{em}\rangle$",
        r"$\langle\chi_\mathrm{es}\rangle$",
        r"$\langle\chi_\mathrm{em}\rangle$",
    ]
    diff_unit = f"({vel_str}{rho_str}$^2$/{Lref_str})"

    for j, dlabel in enumerate(diff_fancy):
        row = [dlabel + " / " + diff_unit]
        for sp in range(n_spec):
            idx = j + 4 * sp
            if idx < len(sat_vals2) and np.isfinite(sat_vals2[idx]):
                val_str = rm0es(sat_vals2[idx], prec=2)
                if np.isfinite(sat_err_vals2[idx]) and sat_err_vals2[idx] != 0:
                    val_str += r"$\pm$" + rm0es(sat_err_vals2[idx], prec=2)
                if (
                    show_sdev
                    and np.isfinite(sat_sdev_vals2[idx])
                    and sat_sdev_vals2[idx] != 0
                ):
                    val_str += r" ($\sigma$=" + rm0es(sat_sdev_vals2[idx], prec=2) + ")"
            else:
                val_str = "NaN"
            row.append(val_str)
        sat_rows.append(row)

    col_labels = ["average"] + sp_names

    # Use figure size that better fills letter page
    fig, ax = plt.subplots(figsize=(7.5, 10.0))
    ax.axis("off")

    table = ax.table(
        cellText=sat_rows,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 1.5)

    # Header row styling
    for j in range(len(col_labels)):
        cell = table[(0, j)]
        cell.set_facecolor("#e6e6e6")
        cell.set_text_props(weight="bold")

    # Section separators (IDL draws lines after row 4 and after fluxes)
    # Row indices: 0=header, 1-4=moments, 5-nrgcols=fluxes, then diffusivities
    for row_idx in [5, 5 + nfluxes]:
        if row_idx <= len(sat_rows):
            for col_idx in range(len(col_labels)):
                cell = table[(row_idx, col_idx)]
                cell.set_edgecolor("black")
                cell.set_linewidth(1.5)

    fig.suptitle(
        f"Saturation averages (code units)\ncalculated in time range {time_range_str}",
        fontsize=9,
        y=0.95,
    )
    fig.tight_layout(rect=(0, 0.02, 1, 0.92))

    return fig


def _make_si_figure(
    state: DiagState,
    par: Any,
    series: Any,
    n_spec: int,
    nrgcols: int,
    nfluxes: int,
    geo_fac: float,
    sat_vals: np.ndarray,
    sat_err_vals: np.ndarray,
    sat_sdev_vals: np.ndarray,
    sat_vals2: np.ndarray,
    sat_err_vals2: np.ndarray,
    sat_sdev_vals2: np.ndarray,
    nrg_time: np.ndarray,
    fit_start: int,
    fit_end: int,
    show_sdev: bool,
    time_range_str: str,
) -> Any:
    """Create a matplotlib figure with SI units table (separate PS page).

    IDL structure:
    - Moments (0-3): sqrt of values, prec=3
    - Fluxes (4-nrgcols-1): values, prec=2
    - Fluxes × area (nrgcols to nrgcols+nfluxes-1): values × area_ref, prec=2
    - Diffusivities: prec=2
    """
    import matplotlib.pyplot as plt

    eps_r = np.finfo(np.float64).eps

    # Determine reference mass
    mref: float = 2.0 * 1.6726231e-27  # deuterium default
    if par.mref == 0.0:
        has_electron = False
        for sp in state.species:
            if abs(sp.charge + 1.0) < eps_r:
                mref = 1.0 / sp.mass * 9.1e-31
                has_electron = True
                break
        if not has_electron:
            mref = 2.0 * 1.6726231e-27  # deuterium
    else:
        mref = par.mref

    series_mref = series.mref if series.mref != 0.0 else 1.0

    # Reference area
    geom = series.geom
    # NOTE: IDL original multiplied by n_pol here, but the flux surface area
    # should not depend on n_pol (the number of poloidal turns in the
    # parallel domain).  The (2*pi)^2 factor already accounts for the full
    # poloidal and toroidal integration range.
    area_ref = (2.0 * np.pi) ** 2 * (par.Lref / series.Lref) ** 2
    if geom is not None and geom.jacobian is not None:
        if par.x_local:
            if par.norm_flux_projection and geom.gxx is not None:
                area_ref *= np.sum(geom.jacobian * np.sqrt(geom.gxx))
            else:
                area_ref *= np.sum(geom.jacobian)
            area_ref *= abs(geom.C_y) / par.nz0
        else:
            mid = par.nx0 // 2
            if geom.jacobian.ndim > 1:
                if par.norm_flux_projection and geom.gxx is not None:
                    area_ref *= np.sum(
                        geom.jacobian[mid, :] * np.sqrt(geom.gxx[mid, :])
                    )
                else:
                    area_ref *= np.sum(geom.jacobian[mid, :])
                C_y_mid = geom.C_y[mid] if hasattr(geom.C_y, "__len__") else geom.C_y
                area_ref *= abs(C_y_mid) / par.nz0

    # Area string
    area_str = r"$A_\mathrm{ref}$" if par.norm_flux_projection else r"$V'$"

    # Compute SI normalization factors
    v_norm = math.sqrt(par.Tref * par.Qref / mref) / math.sqrt(
        series.Tref * series.Qref / series_mref
    )
    rho_norm = (
        math.sqrt(mref * par.Tref / par.Qref)
        / par.Bref
        / math.sqrt(series_mref * series.Tref / series.Qref)
        * series.Bref
    )
    rho_Lref = rho_norm / (par.Lref / series.Lref)

    D_gb_norm = v_norm * rho_norm**2 / (par.Lref / series.Lref)
    norm_Gamma = D_gb_norm * par.nref / series.nref * series.Lref / par.Lref
    norm_D = norm_Gamma / (par.nref / series.nref * series.Lref / par.Lref)
    norm_Gamma *= par.Qref / series.Qref  # W/(eV m^2)
    norm_Q = (
        D_gb_norm
        * par.nref
        / series.nref
        * series.Lref
        / par.Lref
        * par.Tref
        / series.Tref
        * par.Qref
        / series.Qref
    )
    norm_chi = norm_Q / (
        par.nref
        / series.nref
        * series.Lref
        / par.Lref
        * par.Tref
        / series.Tref
        * par.Qref
        / series.Qref
    )
    norm_Pi = (
        par.nref
        / series.nref
        * par.Tref
        / series.Tref
        * par.Qref
        / series.Qref
        * rho_Lref**2
    )

    # IDL si_units_str array (20 entries)
    # [0-3]: moments, [4-9]: fluxes, [10-15]: fluxes*area, [16-19]: diffusivities
    si_units = [
        # Moments (0-3)
        r"$^{1/2}$ / $n_{j0}$",
        r"$^{1/2}$ / $(T_{j0}/m_j)^{1/2}$",
        r"$^{1/2}$ / $T_{j0}$",
        r"$^{1/2}$ / $T_{j0}$",
        # Fluxes (4-9)
        r" / (W/(eV m$^2$))",
        r" / (W/(eV m$^2$))",
        r" / (kW/m$^2$)",
        r" / (kW/m$^2$)",
        r" / (N/cm)",
        r" / (N/cm)",
        # Fluxes * area (10-15)
        f" {area_str} / (MW/keV)",
        f" {area_str} / (MW/keV)",
        f" {area_str} / MW",
        f" {area_str} / MW",
        f" {area_str} / Nm",
        f" {area_str} / Nm",
        # Diffusivities (16-19)
        r" / (m$^2$/s)",
        r" / (m$^2$/s)",
        r" / (m$^2$/s)",
        r" / (m$^2$/s)",
    ]

    # IDL si_units_fac array (20 entries)
    si_fac = [
        # Moments (0-3)
        rho_Lref,
        rho_Lref,
        rho_Lref,
        rho_Lref,
        # Fluxes (4-9)
        norm_Gamma,
        norm_Gamma,
        norm_Q * 1e-3,
        norm_Q * 1e-3,
        norm_Pi * 100,
        norm_Pi * 100,
        # Fluxes * area (10-15)
        norm_Gamma * area_ref * 1e-3,
        norm_Gamma * area_ref * 1e-3,
        norm_Q * area_ref * 1e-6,
        norm_Q * area_ref * 1e-6,
        norm_Pi * area_ref,
        norm_Pi * area_ref,
        # Diffusivities (16-19)
        norm_D,
        norm_D,
        norm_chi,
        norm_chi,
    ]

    sp_names = [
        state.species[sp].name if sp < len(state.species) else f"sp{sp}"
        for sp in range(n_spec)
    ]

    si_rows = []

    # --- Moments (0-3): sqrt of values, prec=3 ---
    for j in range(4):
        fancy = NRG_FANCY[j] if j < len(NRG_FANCY) else f"col{j}"
        row = [fancy + si_units[j]]
        for sp in range(n_spec):
            idx = j + nrgcols * sp
            # IDL: SQRT(sat_vals[...])*si_units_fac[j], prec=3
            val = math.sqrt(abs(sat_vals[idx])) * si_fac[j]
            val_str = rm0es(val, prec=3)
            if sat_err_vals[idx] != 0:
                err = math.sqrt(abs(sat_err_vals[idx])) * si_fac[j]
                val_str += r"$\pm$" + rm0es(err, prec=3)
            if show_sdev and sat_sdev_vals[idx] != 0:
                sdev = math.sqrt(abs(sat_sdev_vals[idx])) * si_fac[j]
                val_str += r" ($\sigma$=" + rm0es(sdev, prec=3) + ")"
            row.append(val_str)
        si_rows.append(row)

    # --- Fluxes (4-nrgcols-1): values, prec=2 ---
    for j in range(4, nrgcols):
        fancy = NRG_FANCY[j] if j < len(NRG_FANCY) else f"col{j}"
        row = [fancy + si_units[j]]
        for sp in range(n_spec):
            idx = j + nrgcols * sp
            # IDL: sat_vals[...]*si_units_fac[j], prec=2
            val = sat_vals[idx] * si_fac[j]
            val_str = rm0es(val, prec=2)
            if sat_err_vals[idx] != 0:
                err = sat_err_vals[idx] * si_fac[j]
                val_str += r"$\pm$" + rm0es(err, prec=2)
            if show_sdev and sat_sdev_vals[idx] != 0:
                sdev = sat_sdev_vals[idx] * si_fac[j]
                val_str += r" ($\sigma$=" + rm0es(sdev, prec=2) + ")"
            row.append(val_str)
        si_rows.append(row)

    # --- Fluxes × area (IDL: j=nrgcols to nrgcols+nfluxes-1) ---
    for j in range(nfluxes):
        fl_j = j + 10  # IDL: fl_j = j-nrgcols+10
        nrg_j_base = j + 4  # IDL: j-nrgcols+4
        fancy = (
            NRG_FANCY[nrg_j_base] if nrg_j_base < len(NRG_FANCY) else f"col{nrg_j_base}"
        )
        row = [fancy + si_units[fl_j]]
        for sp in range(n_spec):
            idx = nrg_j_base + nrgcols * sp
            val = sat_vals[idx] * si_fac[fl_j]
            val_str = rm0es(val, prec=2)
            if sat_err_vals[idx] != 0:
                err = sat_err_vals[idx] * si_fac[fl_j]
                val_str += r"$\pm$" + rm0es(err, prec=2)
            if show_sdev and sat_sdev_vals[idx] != 0:
                sdev = sat_sdev_vals[idx] * si_fac[fl_j]
                val_str += r" ($\sigma$=" + rm0es(sdev, prec=2) + ")"
            row.append(val_str)
        si_rows.append(row)

    # --- Diffusivities (IDL: j=nrgcols+nfluxes to nrgcols+nfluxes+3) ---
    diff_fancy = [
        r"$\langle D_\mathrm{es}\rangle$",
        r"$\langle D_\mathrm{em}\rangle$",
        r"$\langle\chi_\mathrm{es}\rangle$",
        r"$\langle\chi_\mathrm{em}\rangle$",
    ]
    for j in range(4):
        diff_j = j + 16  # IDL: diff_j = j - nrgcols - nfluxes + 16
        row = [diff_fancy[j] + si_units[diff_j]]
        for sp in range(n_spec):
            idx = j + 4 * sp
            if idx < len(sat_vals2) and np.isfinite(sat_vals2[idx]):
                val = sat_vals2[idx] * si_fac[diff_j]
                val_str = rm0es(val, prec=2)
                if np.isfinite(sat_err_vals2[idx]) and sat_err_vals2[idx] != 0:
                    err = sat_err_vals2[idx] * si_fac[diff_j]
                    val_str += r"$\pm$" + rm0es(err, prec=2)
                if (
                    show_sdev
                    and np.isfinite(sat_sdev_vals2[idx])
                    and sat_sdev_vals2[idx] != 0
                ):
                    sdev = sat_sdev_vals2[idx] * si_fac[diff_j]
                    val_str += r" ($\sigma$=" + rm0es(sdev, prec=2) + ")"
            else:
                val_str = "NaN"
            row.append(val_str)
        si_rows.append(row)

    col_labels = ["average (SI)"] + sp_names

    # Use figure size that better fills letter page
    fig, ax = plt.subplots(figsize=(7.5, 10.5))
    ax.axis("off")

    table = ax.table(
        cellText=si_rows,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.2, 1.4)

    # Header row styling
    for j in range(len(col_labels)):
        cell = table[(0, j)]
        cell.set_facecolor("#e6e6e6")
        cell.set_text_props(weight="bold")

    # Section separators (after moments, after fluxes, after fluxes*area)
    for row_idx in [5, 5 + nfluxes, 5 + 2 * nfluxes]:
        if row_idx <= len(si_rows):
            for col_idx in range(len(col_labels)):
                cell = table[(row_idx, col_idx)]
                cell.set_edgecolor("black")
                cell.set_linewidth(1.5)

    # Reference values text (IDL lines 1005-1016)
    ref_text = (
        f"SI ref. values: m={rm0es(mref, prec=2)} kg, T={rm0es(par.Tref, prec=2)} eV, "
        f"Q={rm0es(par.Qref, prec=2)} C, B={rm0es(par.Bref, prec=2)} T, "
        f"L={rm0es(par.Lref, prec=3)} m, n={rm0es(par.nref, prec=2)} m$^{{-3}}$"
    )

    # Get rho and velocity strings
    rho_str, vel_str = _get_nrg_norm_strings_simple(state)
    derived_text = (
        f"Derived: {rho_str}={rm0es(1000 * rho_norm, prec=3)} mm, "
        f"{vel_str}={rm0es(0.001 * v_norm, prec=3)} km/s, "
        f"Q$_{{gB}}$={rm0es(norm_Q * 1e-3, prec=3)} kW/m$^2$, "
        f"{area_str}={rm0es(area_ref, prec=3)} m$^2$"
    )

    fig.suptitle(
        f"Saturation averages (SI units)\ncalculated in time range {time_range_str}",
        fontsize=8,
        y=0.97,
    )
    fig.text(0.5, 0.05, ref_text, ha="center", fontsize=6, color="blue")
    fig.text(0.5, 0.02, derived_text, ha="center", fontsize=6, color="blue")
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))

    return fig


def _get_nrg_unit_string_full(
    state: DiagState,
    var_index: int,
    rho_str: str,
    vel_str: str,
    Lref_str: str,
) -> str:
    """Get the full normalization unit string for an nrg variable.

    Mirrors IDL vu array in get_nrg_string.
    """
    if var_index < 4:
        # Moments: (n_j0 * rho/L)^2, (v_Tj * rho/L)^2 / 2, (T_j0 * rho/L)^2
        if var_index == 0:
            return f"($n_{{j0}}${rho_str}/{Lref_str})$^2$"
        elif var_index == 1:
            return f"({vel_str}{rho_str}/{Lref_str})$^2$/2"
        else:
            return f"($T_{{j0}}${rho_str}/{Lref_str})$^2$"
    elif var_index < 8:
        # Fluxes Gamma, Q: v * rho^2 * n_e0 / L^2 or v * rho^2 * p_ref0 / L^2
        if var_index < 6:
            return f"({vel_str}{rho_str}$^2$$n_{{e0}}$/{Lref_str}$^2$)"
        else:
            return f"({vel_str}{rho_str}$^2$$p_{{ref0}}$/{Lref_str}$^2$)"
    elif var_index < 10:
        # Momentum flux Pi: m * v^2 * rho^2 * n_ref0 / L^2
        return f"($m${vel_str}$^2${rho_str}$^2$$n_{{ref0}}$/{Lref_str}$^2$)"
    else:
        # Diffusivities: v * rho^2 / L
        return f"({vel_str}{rho_str}$^2$/{Lref_str})"


def _get_nrg_norm_strings_simple(state: DiagState) -> tuple[str, str]:
    """Get simple normalization strings for table labels."""
    species = state.species
    series = state.series
    eps_r = np.finfo(np.float64).eps

    for sp in species:
        if (
            abs(sp.charge + 1.0) < eps_r
            and sp.temp / series.Tref == 1.0
            and sp.mass / series.mref == 1.0
        ):
            return r"$\rho_e$", r"$v_{te}$"
        if (
            abs(sp.charge - 1.0) < eps_r
            and sp.temp / series.Tref == 1.0
            and sp.mass / series.mref == 1.0
        ):
            return r"$\rho_i$", r"$v_{ti}$"
        if (
            abs(sp.charge - 1.0) < eps_r
            and sp.temp / series.Tref != 1.0
            and sp.mass / series.mref == 1.0
        ):
            return r"$\rho_s$", r"$c_s$"
        if (
            abs(sp.charge + 1.0) < eps_r
            and sp.temp / series.Tref != 1.0
            and sp.mass / series.mref == 1.0
        ):
            return r"$\rho_e$", r"$(T_i/m_e)^{1/2}$"

    return r"$\rho_\mathrm{ref}$", r"$v_{t,\mathrm{ref}}$"


def _print_console_tables(
    state: DiagState,
    par: Any,
    series: Any,
    n_spec: int,
    nrgcols: int,
    nfluxes: int,
    geo_fac: float,
    gr_vals: np.ndarray,
    gr_str_tot: str,
    sat_vals: np.ndarray,
    sat_err_vals: np.ndarray,
    sat_sdev_vals: np.ndarray,
    sat_vals2: np.ndarray,
    sat_err_vals2: np.ndarray,
    sat_sdev_vals2: np.ndarray,
    nrg_time: np.ndarray,
    fit_start: int,
    fit_end: int,
    show_SI: bool,
    show_sdev: bool,
    time_ounit: str,
    time_range_str: str,
) -> None:
    """Print summary tables to console."""
    sp_names = [
        state.species[sp].name if sp < len(state.species) else f"sp{sp}"
        for sp in range(n_spec)
    ]

    # Header row
    header_line = f"{'':>20s}"
    for name in sp_names:
        header_line += f"  {name:>12s}"

    # --- Growth rate table ---
    print()
    print("=" * 70)
    print(f"  Growth rates [{time_ounit}]")
    print("-" * 70)
    print(header_line)
    print("-" * 70)

    for j in range(nrgcols):
        label = NRG_LABELS[j] if j < len(NRG_LABELS) else f"col{j}"
        row = f"  gamma({label:>12s})"
        for sp in range(n_spec):
            row += f"  {rm0es(gr_vals[j + nrgcols * sp], prec=4):>12s}"
        print(row)

    print()
    print(f"  {gr_str_tot}")
    print(f"  (computed in time range {time_range_str})")

    # --- Saturation averages table ---
    print()
    print("=" * 70)
    print("  Saturation averages (code units)")
    print("-" * 70)
    print(header_line)
    print("-" * 70)

    for j in range(nrgcols):
        label = NRG_LABELS[j] if j < len(NRG_LABELS) else f"col{j}"
        row = f"  {label:>20s}"
        for sp in range(n_spec):
            idx = j + nrgcols * sp
            val_str = rm0es(sat_vals[idx], prec=2)
            if sat_err_vals[idx] != 0:
                val_str += f"+/-{rm0es(sat_err_vals[idx], prec=2)}"
            row += f"  {val_str:>12s}"
        print(row)

    # Diffusivities
    diff_labels = ["D_es", "D_em", "Chi_es", "Chi_em"]
    for j, dlabel in enumerate(diff_labels):
        row = f"  {dlabel:>20s}"
        for sp in range(n_spec):
            idx = j + 4 * sp
            if idx < len(sat_vals2) and np.isfinite(sat_vals2[idx]):
                val_str = rm0es(sat_vals2[idx], prec=2)
            else:
                val_str = "NaN"
            row += f"  {val_str:>12s}"
        print(row)

    print("=" * 70)


def _parse_float(val: Any) -> float:
    try:
        return float(val)
    except (ValueError, TypeError):
        return 0.0


def _parse_int(val: Any) -> int:
    try:
        return int(float(val))
    except (ValueError, TypeError):
        return 0
