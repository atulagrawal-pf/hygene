"""Triplet summary diagnostic plugin.

Transpiled from IDL prog/tripletsummary.pro.

Summarizes triplet interaction data from nonlinear GENE simulations. Plots time traces
of triplet energy transfer rates for dominant three-wave interactions.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from hygene.gene_reader.lib.tools import get_var_string
from hygene.gene_reader.output.device import save_all_figures, write_dat
from hygene.gene_reader.plugins.base import (
    DiagInfo,
    DiagnosticPlugin,
    DiagType,
    ExternalVar,
)


def _parse_int_list(value: Any) -> list[int]:
    if value is None or value == "" or value == "0":
        return []
    if isinstance(value, (list, np.ndarray)):
        return [int(v) for v in value]
    if isinstance(value, str):
        parts = value.replace("[", "").replace("]", "").split(",")
        return [int(v.strip()) for v in parts if v.strip()]
    return [int(value)]


class TripletsummaryPlugin(DiagnosticPlugin):
    """Triplet summary diagnostic.

    Computes and displays summary statistics of three-wave (triplet) interactions in the
    nonlinear simulation, including dominant triplet contributions and their transfer
    rates.
    """

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.TRIPLET,
            title="Triplet summary",
            help_text="Summary of triplet interactions",
            ext_vars=[
                ExternalVar(
                    "pods",
                    "POD mode indices to display (0=all)",
                    "0",
                ),
                ExternalVar(
                    "triplets",
                    "triplet indices to display (0=all)",
                    "0",
                ),
                ExternalVar(
                    "fields",
                    "field indices to display (0=all)",
                    "0",
                ),
            ],
        )

    def init(self) -> None:
        par = self.state.par

        pods_raw = self.ext_vars.get("pods", "0")
        triplets_raw = self.ext_vars.get("triplets", "0")
        fields_raw = self.ext_vars.get("fields", "0")

        pods = _parse_int_list(pods_raw)
        triplets = _parse_int_list(triplets_raw)
        fields = _parse_int_list(fields_raw)

        # Default: all indices
        n_pod = par.n_pod_triplets if par.n_pod_triplets > 0 else 1
        n_triplets = par.n_triplets if par.n_triplets > 0 else 1
        n_fields = par.n_fields if par.n_fields > 0 else 1

        if not pods:
            pods = list(range(n_pod))
        if not triplets:
            triplets = list(range(n_triplets))
        if not fields:
            fields = list(range(n_fields))

        self.internal_vars.update(
            {
                "pods": pods,
                "triplets": triplets,
                "fields": fields,
            }
        )

    def loop(self) -> None:
        """No per-step processing; triplet data is read in one shot."""
        pass

    def output(self) -> None:
        from typing import cast as _cast

        import matplotlib
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap

        state = self.state
        i = self.internal_vars

        triplet_time = state.triplet_time
        triplet_data = state.triplet_data

        if triplet_time is None or triplet_data is None:
            print(f"{self.name}: no triplet data available")
            return

        if len(triplet_time) < 1:
            print(f"{self.name}: no triplet time steps")
            return

        pods = i["pods"]
        triplets = i["triplets"]
        fields = i["fields"]

        time_label = get_var_string(state, 0, time=True, fancy=True)

        # triplet_data has shape (n_pod, n_triplets, n_fields, n_steps)
        n_pod, n_triplets, n_fields, n_steps = triplet_data.shape

        # Limit selections to available data
        pods = [p for p in pods if p < n_pod]
        triplets = [t for t in triplets if t < n_triplets]
        fields = [f for f in fields if f < n_fields]

        if not pods or not triplets or not fields:
            print(f"{self.name}: no valid pod/triplet/field selection")
            return

        # Create summary plot: one subplot per field
        n_plot_fields = len(fields)
        fig, axes = plt.subplots(
            n_plot_fields,
            1,
            figsize=(10, 4 * n_plot_fields),
            squeeze=False,
        )

        colors = list(
            np.asarray(_cast(ListedColormap, matplotlib.colormaps["tab10"]).colors)
        )

        for fi, field in enumerate(fields):
            ax = axes[fi, 0]

            # Sum over selected pods and triplets for this field
            for pi, pod in enumerate(pods):
                for ti, trip in enumerate(triplets):
                    data = triplet_data[pod, trip, field, :]
                    label = f"POD {pod}, trip {trip}"
                    color_idx = (pi * len(triplets) + ti) % len(colors)
                    ax.plot(triplet_time, data, color=colors[color_idx], label=label)

            ax.set_xlabel(time_label)
            ax.set_ylabel(r"$dE/dt|_{\mathrm{triplet}}$")
            ax.set_title(f"Triplet interactions (field {field})")
            ax.axhline(0, color="black", linewidth=0.5)

            # Only show legend if not too many lines
            if len(pods) * len(triplets) <= 10:
                ax.legend(loc="upper right", fontsize=8)

        fig.suptitle("Triplet Summary", fontsize=12)
        fig.tight_layout()

        # Data output: time-averaged summary
        mean_data = np.mean(triplet_data, axis=-1)  # (n_pod, n_triplets, n_fields)

        # Write summary table
        header = ["pod", "triplet", "field", "mean_dEdt"]
        rows = []
        for pod in pods:
            for trip in triplets:
                for field in fields:
                    rows.append([pod, trip, field, mean_data[pod, trip, field]])

        if rows:
            write_dat(
                state,
                self.name,
                np.array(rows),
                header=header,
                comment_lines=["Time-averaged triplet energy transfer rates"],
            )

        save_all_figures(state, fig, self.name)
