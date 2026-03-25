"""Probability distribution diagnostic plugin.

Transpiled from IDL prog/probdist.pro (~130 lines).

Plots probability distribution functions (PDFs) of one or two field/moment variables in
real space (sxsy representation). Supports 1-D histograms (single variable) and 2-D
histograms (pair of variables).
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


def _parse_range(val: Any) -> list[float]:
    """Parse a range external variable into [min, max]."""
    if isinstance(val, (list, np.ndarray)) and len(val) >= 2:
        return [float(val[0]), float(val[1])]
    if isinstance(val, str):
        parts = val.replace("[", "").replace("]", "").split(",")
        if len(parts) >= 2:
            try:
                return [float(parts[0].strip()), float(parts[1].strip())]
            except ValueError:
                pass
    return [-30.0, 30.0]


class ProbdistPlugin(DiagnosticPlugin):
    """Probability distribution functions of field/moment quantities.

    Computes 1-D or 2-D histograms of data in real space (sxsy) accumulated over time
    steps, then plots the result.
    """

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.MOM_UNI,
            title="Probability distributions",
            help_text=(
                "Plots the probability distribution function of "
                "either a single variable or of a pair of quantities"
            ),
            ext_vars=[
                ExternalVar(
                    "var1",
                    "first variable; default: phi",
                    "0",
                ),
                ExternalVar(
                    "var2",
                    "second variable; default: none",
                    "0",
                ),
                ExternalVar(
                    "range1",
                    "amplitude range of the first variable ([min,max]); "
                    "default: [-30,30]",
                    "0",
                ),
                ExternalVar(
                    "range2",
                    "amplitude range of the second variable ([min,max]); "
                    "default: [-30,30]",
                    "0",
                ),
            ],
        )

    def init(self) -> None:
        ev = self.ext_vars

        var1 = _parse_int(ev.get("var1", 0))
        var2_raw = ev.get("var2", 0)
        # If var2 is explicitly set (not default 0), use 2D mode
        use_2d = False
        if isinstance(var2_raw, (list, np.ndarray)):
            use_2d = True
            var2 = _parse_int(var2_raw[0] if len(var2_raw) > 0 else 0)
        elif isinstance(var2_raw, str) and var2_raw.strip() not in ("0", ""):
            use_2d = True
            var2 = _parse_int(var2_raw)
        elif isinstance(var2_raw, (int, float)) and int(var2_raw) != 0:
            use_2d = True
            var2 = _parse_int(var2_raw)
        else:
            var2 = 0

        range1 = _parse_range(ev.get("range1", 0))
        range2 = _parse_range(ev.get("range2", 0))

        bin_size = 1.0
        bin_count_1 = int((range1[1] - range1[0]) / bin_size) + 1
        bin_count_2 = int((range2[1] - range2[0]) / bin_size) + 1

        # Bin edges matching IDL HISTOGRAM(BINSIZE=1, MIN=range[0], NBINS=count)
        # Each bin has width exactly bin_size; x_axis holds left edges.
        bin_edges_1 = range1[0] + np.arange(bin_count_1 + 1) * bin_size
        bin_edges_2 = range2[0] + np.arange(bin_count_2 + 1) * bin_size
        x_axis = bin_edges_1[:-1]  # left edges = -30, -29, ..., 30
        y_axis = bin_edges_2[:-1]

        self.internal_vars.update(
            {
                "use_2d": use_2d,
                "var1": var1,
                "var2": var2,
                "bin_size": bin_size,
                "bin_count_1": bin_count_1,
                "bin_count_2": bin_count_2,
                "bin_edges_1": bin_edges_1,
                "bin_edges_2": bin_edges_2,
                "x_axis": x_axis,
                "y_axis": y_axis,
                "range1": range1,
                "range2": range2,
                "tavg": TimeAverage(),
                "abs_min_1": [],
                "abs_max_1": [],
                "abs_min_2": [],
                "abs_max_2": [],
            }
        )

        var_req = [var1, var2] if use_2d else [var1]
        fft_format(self.state, sxsy=var_req)

    def loop(self) -> None:
        state = self.state
        mom = state.mom_struct
        if mom is None:
            return

        i = self.internal_vars
        n_spec = state.n_spec_sel

        if i["use_2d"]:
            z_values = np.zeros((i["bin_count_1"], i["bin_count_2"], n_spec))

            for isp in range(n_spec):
                key1 = (isp, i["var1"])
                key2 = (isp, i["var2"])
                data1 = mom.sxsy.get(key1)
                data2 = mom.sxsy.get(key2)
                if data1 is None or data2 is None:
                    continue

                d1 = np.real(data1).ravel()
                d2 = np.real(data2).ravel()

                # 2-D histogram with explicit bin edges (match IDL BINSIZE)
                hist, _, _ = np.histogram2d(
                    d1,
                    d2,
                    bins=[i["bin_edges_1"], i["bin_edges_2"]],
                )
                z_values[:, :, isp] += hist

                i["abs_min_1"].append(float(np.min(d1)))
                i["abs_max_1"].append(float(np.max(d1)))
                i["abs_min_2"].append(float(np.min(d2)))
                i["abs_max_2"].append(float(np.max(d2)))
        else:
            z_values = np.zeros((i["bin_count_1"], n_spec))

            for isp in range(n_spec):
                key = (isp, i["var1"])
                data = mom.sxsy.get(key)
                if data is None:
                    continue

                d = np.real(data).ravel()
                hist, _ = np.histogram(d, bins=i["bin_edges_1"])
                z_values[:, isp] += hist

                i["abs_min_1"].append(float(np.min(d)))
                i["abs_max_1"].append(float(np.max(d)))

        i["tavg"].add(state.mom_time, z_values)

    def output(self) -> None:
        import matplotlib.pyplot as plt

        state = self.state
        i = self.internal_vars

        tavg: TimeAverage = i["tavg"]
        if tavg.n_steps < 1:
            print("probdist: no data collected")
            return

        # Time-weighted average of accumulated histograms
        z_avg = tavg.get_average()

        spec_select = state.spec_select or list(range(state.n_spec_sel))
        x_axis = i["x_axis"]
        y_axis = i["y_axis"]
        var1_label = get_var_string(state, i["var1"], fancy=True)
        var1_plain = get_var_string(state, i["var1"])

        for isp_idx, sp in enumerate(spec_select):
            sp_name = state.species[sp].name if sp < len(state.species) else f"sp{sp}"

            if i["use_2d"]:
                var2_label = get_var_string(state, i["var2"], fancy=True)
                var2_plain = get_var_string(state, i["var2"])

                fig = plt.figure(figsize=(8, 6))
                ax = fig.add_subplot(111)
                z_data = (
                    z_avg[:, :, isp_idx]
                    if isp_idx < z_avg.shape[-1]
                    else z_avg[:, :, 0]
                )

                if np.max(z_data) > 0:
                    ax.contourf(x_axis, y_axis, z_data.T, levels=20, cmap="viridis")
                    fig.colorbar(
                        ax.contourf(
                            x_axis, y_axis, z_data.T, levels=20, cmap="viridis"
                        ),
                        ax=ax,
                        label="count",
                    )
                ax.set_xlabel(var1_label)
                ax.set_ylabel(var2_label)
                ax.set_title(f"Density function — {sp_name}")

                # Print amplitude ranges
                if i["abs_min_1"]:
                    print(f"{self.name} info: (species {sp_name})")
                    print(
                        f"Absolute amplitude range {var1_plain}: "
                        f"[{rm0es(min(i['abs_min_1']))},{rm0es(max(i['abs_max_1']))}]"
                    )
                    print(
                        f"Absolute amplitude range {var2_plain}: "
                        f"[{rm0es(min(i['abs_min_2']))},{rm0es(max(i['abs_max_2']))}]"
                    )

                # Write data
                write_dat(
                    state,
                    self.name,
                    z_data,
                    species=[sp],
                    header=[var1_plain, var2_plain, "count"],
                )
            else:
                fig, ax = plt.subplots(figsize=(8, 5))
                z_data = z_avg[:, isp_idx] if isp_idx < z_avg.shape[-1] else z_avg[:, 0]

                ax.step(x_axis, z_data, where="mid", color="C0")
                ax.set_xlabel(var1_label)
                ax.set_ylabel("count")
                ax.set_title(f"Density function of {var1_label} — {sp_name}")

                if i["abs_min_1"]:
                    print(
                        f"{self.name}: species {sp_name}, "
                        f"absolute amplitude range {var1_plain}: "
                        f"[{rm0es(min(i['abs_min_1']))},{rm0es(max(i['abs_max_1']))}]"
                    )

                write_dat(
                    state,
                    self.name,
                    np.column_stack([x_axis, z_data]),
                    species=[sp],
                    header=[var1_plain, "count"],
                )

            fig.tight_layout()
            save_all_figures(state, fig, self.name, species=[sp])
