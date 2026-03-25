"""Cross-phase PDF diagnostic plugin.

Transpiled from IDL prog/phases.pro (~322 lines).

Plots probability distribution functions (PDFs) of cross phases between pairs of
field/moment variables as a function of ky. Supports optional amplitude weighting and
logarithmic ky axis. Cross-phase angles are computed from the complex ratio of two
quantities in (x, ky) space.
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
    """Parse an external variable value into a list of ints."""
    if isinstance(value, (list, np.ndarray)):
        return [int(v) for v in value]
    if isinstance(value, str):
        parts = value.replace("[", "").replace("]", "").split(",")
        return [int(v.strip()) for v in parts if v.strip()]
    return [int(value)]


class PhasesPlugin(DiagnosticPlugin):
    """Cross-phase PDF diagnostic.

    Computes the cross-phase angle between pairs of field/moment variables (e.g. phi x
    n, phi x Tpar) at each ky mode, accumulates histograms of the phase angle
    distribution over time, and plots the result as surface or line plots.
    """

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.MOM_UNI,
            title="Cross phases",
            help_text=(
                "Plots cross-phase PDFs between pairs of variables in ky space."
            ),
            ext_vars=[
                ExternalVar(
                    "vars",
                    "variable pairs for cross phase calculation, e.g. "
                    "[0,nf,0,nf+1]; default: depends on n_fields/n_moms",
                    "0",
                ),
                ExternalVar(
                    "xind",
                    "x indices for cross phase calculation; "
                    "default: -1 (average over all x)",
                    "0",
                ),
                ExternalVar(
                    "zind",
                    "z point for cross phase calculation; default: -1 (average over z)",
                    "0",
                ),
                ExternalVar(
                    "log",
                    "toggle logarithmic scale in ky; default: 0",
                    "0",
                ),
                ExternalVar(
                    "weight",
                    "toggle amplitude weighting in ky direction; default: 0",
                    "0",
                ),
            ],
        )

    def init(self) -> None:
        par = self.state.par
        ev = self.ext_vars

        # Parse weight and log toggles
        weight = int(ev.get("weight", 1))
        log_ky = int(ev.get("log", 1))

        # Parse x indices
        xind_raw = ev.get("xind", 0)
        if isinstance(xind_raw, (int, float)) and int(xind_raw) == 0:
            xind = list(range(par.nkx0))  # default: all x
        else:
            xind_list = _parse_int_list(xind_raw)
            if xind_list[0] == -1:
                xind = list(range(par.nkx0))
            else:
                xind = xind_list

        # Check for non-zero ky modes
        if par.nky0 == 1 and par.ky0_ind == 0:
            print(f"Skipping {self.name}: no non-zero ky modes")
            self.selected = False
            return

        ky_start = max(par.ky0_ind, 1)
        kyind = list(range(ky_start, par.nky0))

        # Parse z indices
        zind_raw = ev.get("zind", 0)
        if isinstance(zind_raw, (int, float)) and int(zind_raw) == 0:
            zinds = list(range(par.nz0))  # default: all z
        else:
            zind_list = _parse_int_list(zind_raw)
            if zind_list[0] == -1:
                zinds = list(range(par.nz0))
            elif zind_list[0] == -2:
                zinds = [par.nz0 // 2]
            else:
                zinds = zind_list

        # Bin parameters
        binsize = 0.1
        nbins = int(2 * np.pi / binsize)

        # Build correlation pairs
        nf = par.n_fields
        vars_raw = ev.get("vars", 0)
        if isinstance(vars_raw, (int, float)) and int(vars_raw) == 0:
            # Default pairs based on n_fields
            if nf == 1:
                corr = [[0, nf], [0, nf + 1], [0, nf + 2]]
                all_vars = [0, nf, nf + 1, nf + 2]
            elif nf == 2:
                if par.beta > 1e-5:
                    corr = [
                        [0, nf],
                        [0, nf + 1],
                        [0, nf + 2],
                        [1, nf + 5],
                        [1, nf + 3],
                        [1, nf + 4],
                    ]
                    all_vars = [0, 1, nf, nf + 1, nf + 2, nf + 3, nf + 4, nf + 5]
                else:
                    corr = [[0, nf], [0, nf + 1], [0, nf + 2]]
                    all_vars = [0, nf, nf + 1, nf + 2]
            else:
                corr = [
                    [0, nf],
                    [0, nf + 1],
                    [0, nf + 2],
                    [1, nf + 5],
                    [1, nf + 3],
                    [1, nf + 4],
                    [2, 1],
                    [2, nf + 3],
                    [2, nf + 4],
                ]
                all_vars = [0, 1, 2, nf, nf + 1, nf + 2, nf + 3, nf + 4, nf + 5]
        else:
            vars_list = _parse_int_list(vars_raw)
            n_pairs = len(vars_list) // 2
            corr = [[vars_list[2 * v], vars_list[2 * v + 1]] for v in range(n_pairs)]
            all_vars = list(set(vars_list))

        if weight:
            print(f"{self.name}: weighing by amplitude")
        else:
            print(f"{self.name}: no weighing")

        print(
            f"{self.name}: using binsize = {rm0es(binsize)}, "
            f"resulting in {rm0es(nbins)} bins"
        )

        # Bin edges matching IDL: HISTOGRAM(BINSIZE=0.1, MIN=-PI, MAX=PI)
        bin_edges = -np.pi + np.arange(nbins + 2) * binsize
        bin_edges[-1] = np.pi  # Cap last edge at PI to match IDL MAX=PI

        self.internal_vars.update(
            {
                "weight": weight,
                "log_ky": log_ky,
                "xind": xind,
                "kyind": kyind,
                "zinds": zinds,
                "nbins": nbins,
                "binsize": binsize,
                "bin_edges": bin_edges,
                "corr": corr,
                "tavg": None,  # TimeAverage, initialized on first loop
            }
        )

        fft_format(self.state, sxky=all_vars)

    def loop(self) -> None:
        state = self.state
        mom = state.mom_struct
        if mom is None:
            return

        i = self.internal_vars

        n_corrs = len(i["corr"])
        xind = i["xind"]
        kyind = i["kyind"]
        zinds = i["zinds"]
        nxind = len(xind)
        nkyind = len(kyind)
        nzind = len(zinds)
        nbins = i["nbins"]
        binsize = i["binsize"]
        weight = i["weight"]
        n_spec = state.n_spec_sel

        sumhist = np.zeros((nbins + 1, nkyind, n_corrs, n_spec))

        for isp in range(n_spec):
            for cv in range(n_corrs):
                var1 = i["corr"][cv][0]
                var2 = i["corr"][cv][1]

                data1 = mom.sxky.get((isp, var1))
                data2 = mom.sxky.get((isp, var2))
                if data1 is None or data2 is None:
                    continue

                # Extract subarray: (nxind, nkyind, nzind)
                tempdata1 = data1[np.ix_(xind, kyind, zinds)]
                tempdata2 = data2[np.ix_(xind, kyind, zinds)]

                if weight:
                    # Compute cross-phase angle
                    ratio = tempdata1 / np.where(
                        np.abs(tempdata2) > 1e-30, tempdata2, 1e-30
                    )
                    angle = np.angle(ratio)

                    # Amplitude weighting: product of normalized abs values
                    abs1 = np.abs(tempdata1)
                    abs2 = np.abs(tempdata2)

                    # Normalize per ky mode (sum over x and z)
                    norm1 = np.sum(abs1, axis=(0, 2), keepdims=True)
                    norm1 = np.where(norm1 > 0, norm1, 1.0)
                    norm2 = np.sum(abs2, axis=(0, 2), keepdims=True)
                    norm2 = np.where(norm2 > 0, norm2, 1.0)
                    absval = (abs1 / norm1) * (abs2 / norm2)

                    for j in range(nkyind):
                        bin_idx = np.clip(
                            ((angle[:, j, :] + np.pi) / binsize).astype(int),
                            0,
                            nbins,
                        )
                        for b in range(nbins + 1):
                            mask = bin_idx == b
                            if np.any(mask):
                                sumhist[b, j, cv, isp] = np.sum(absval[:, j, :][mask])
                else:
                    # Simple histogram without weighting
                    ratio = tempdata1 / np.where(
                        np.abs(tempdata2) > 1e-30, tempdata2, 1e-30
                    )
                    angle = np.angle(ratio)

                    for j in range(nkyind):
                        hist, _ = np.histogram(
                            angle[:, j, :].ravel(),
                            bins=i["bin_edges"],
                        )
                        sumhist[:, j, cv, isp] = hist.astype(float)

                # Normalize by number of x and z points
                sumhist[:, :, cv, isp] /= float(nxind * nzind)

        if i["tavg"] is None:
            i["tavg"] = TimeAverage()
        i["tavg"].add(state.mom_time, sumhist)

    def output(self) -> None:
        import matplotlib.pyplot as plt

        state = self.state
        par = state.par
        series = state.series
        i = self.internal_vars

        tavg: TimeAverage | None = i["tavg"]
        if tavg is None or tavg.n_steps < 1:
            print(f"{self.name}: no data collected")
            return

        # Time-weighted average of accumulated histograms (matches IDL time_avg)
        sumhist = tavg.get_average()

        n_corrs = len(i["corr"])
        kyind = i["kyind"]
        nkyind = len(kyind)
        nbins = i["nbins"]
        log_ky = i["log_ky"]

        winkind = -np.pi + np.arange(nbins + 1) * 2.0 * np.pi / nbins

        rho_str = get_var_string(state, 0, rhostr=True)
        ky_arr = (
            series.ky if series.ky is not None else np.arange(par.nky0, dtype=float)
        )
        ky_vals = (
            ky_arr[kyind]
            if len(ky_arr) > max(kyind)
            else np.arange(nkyind, dtype=float)
        )

        spec_select = state.spec_select or list(range(par.n_spec))

        for isp in range(state.n_spec_sel):
            sp = spec_select[isp] if isp < len(spec_select) else isp

            figs = []

            # Data output — IDL format: axes first, then data matrices
            # Section 1: phase angles as single column
            write_dat(
                state,
                self.name,
                winkind.reshape(-1, 1),
                species=[sp],
                header=["phase"],
                comment_lines=["x axis"],
            )
            # Section 2: ky values as single column
            write_dat(
                state,
                self.name,
                ky_vals.reshape(-1, 1),
                species=[sp],
                header=["ky"],
                comment_lines=["y axis"],
                append=True,
            )

            for cv in range(n_corrs):
                var1 = i["corr"][cv][0]
                var2 = i["corr"][cv][1]
                var1_label = get_var_string(state, var1, fancy=True)
                var2_label = get_var_string(state, var2, fancy=True)
                var1_plain = get_var_string(state, var1)
                var2_plain = get_var_string(state, var2)

                title = f"{var1_label} x {var2_label}"
                data_cv = sumhist[:, :, cv, isp]

                if nkyind > 1:
                    # Surface/contour plot
                    fig, (ax_surf, ax_cont) = plt.subplots(
                        1,
                        2,
                        figsize=(14, 5),
                    )

                    # Line plot for each ky (left panel)
                    for j in range(min(nkyind, 10)):
                        ky_val = ky_vals[j] if j < len(ky_vals) else j
                        ax_surf.plot(
                            winkind,
                            data_cv[:, j],
                            label=f"$k_y$={rm0es(ky_val, prec=3)}",
                        )
                    ax_surf.set_xlabel(r"$\alpha$")
                    ax_surf.set_ylabel("PDF")
                    ax_surf.set_title(title)
                    ax_surf.set_xlim(-np.pi, np.pi)
                    ax_surf.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
                    ax_surf.set_xticklabels(
                        [r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"]
                    )
                    if nkyind <= 10:
                        ax_surf.legend(fontsize="x-small")

                    # Contour plot (right panel)
                    if log_ky:
                        ky_plot = np.maximum(ky_vals, 1e-10)
                        pcm = ax_cont.pcolormesh(
                            winkind,
                            ky_plot,
                            data_cv.T,
                            shading="auto",
                            cmap="hot",
                        )
                        ax_cont.set_yscale("log")
                    else:
                        pcm = ax_cont.pcolormesh(
                            winkind,
                            ky_vals,
                            data_cv.T,
                            shading="auto",
                            cmap="hot",
                        )
                    fig.colorbar(pcm, ax=ax_cont, label="PDF")
                    ax_cont.set_xlabel(r"$\alpha$")
                    ax_cont.set_ylabel(f"$k_y$ {rho_str}")
                    ax_cont.set_title(title)
                    ax_cont.set_xlim(-np.pi, np.pi)
                    ax_cont.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
                    ax_cont.set_xticklabels(
                        [r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"]
                    )
                    # Overlay zero-phase line
                    ax_cont.axvline(0, color="gray", linewidth=0.5, linestyle="--")

                else:
                    # Single ky mode: simple line plot
                    fig, ax = plt.subplots(figsize=(8, 5))

                    ky_val = ky_vals[0] if len(ky_vals) > 0 else 0
                    ax.plot(winkind, data_cv[:, 0], color="C0")
                    ax.set_xlabel(r"$\alpha$")
                    ax.set_ylabel("PDF")
                    ax.set_title(f"{title} at $k_y$ {rho_str}={rm0es(ky_val, prec=3)}")
                    ax.set_xlim(-np.pi, np.pi)
                    ax.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
                    ax.set_xticklabels(
                        [r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"]
                    )

                    # Find and mark dominant phase angle
                    _mark_dominant_phase(ax, winkind, data_cv[:, 0])

                fig.tight_layout()
                figs.append((fig, f"_{var1_plain}_x_{var2_plain}"))

                # Section 3+: data matrix per correlation pair
                write_dat(
                    state,
                    self.name,
                    data_cv,
                    species=[sp],
                    header=[f"{var1_plain}_x_{var2_plain}"],
                    comment_lines=["time avg"],
                    append=True,
                )

            # Save all figures
            save_all_figures(state, figs, self.name, species=[sp])


def _mark_dominant_phase(ax: Any, angles: np.ndarray, pdf: np.ndarray) -> None:
    """Find the dominant phase angle (minimizing circular distance) and mark it.

    Mirrors the IDL avang computation in phases_output.
    """
    # Find the angle that minimizes the weighted circular distance
    best_sum = np.inf
    best_ang = angles[0]
    for iav in range(len(angles)):
        dist = np.minimum(
            np.abs(angles[iav] - angles),
            2 * np.pi - np.abs(angles[iav] - angles),
        )
        s = np.sum(pdf * dist)
        if s < best_sum:
            best_sum = s
            best_ang = angles[iav]

    max_pdf = np.max(pdf)
    if max_pdf > 0:
        ax.axvline(best_ang, color="C1", linewidth=1.0, linestyle="-", alpha=0.7)
