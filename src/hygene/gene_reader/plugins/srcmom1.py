"""Source moments diagnostic plugin.

Transpiled from IDL prog/srcmom1.pro.

Plots source moment quantities from the GENE source terms output. Source moments include
heat source, particle source, and momentum source profiles as a function of radial
position.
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


# Source moment labels (3 components per moment)
SRCMOM_LABELS = [
    (r"$\Gamma$ (particle flux)", r"$Q$ (heat flux)", r"$\Pi$ (momentum flux)"),
]


class Srcmom1Plugin(DiagnosticPlugin):
    """Source moments diagnostic.

    Reads and plots source moment data (heat source, particle source, momentum source
    profiles) from the GENE srcmom output files. Data is stored as (nx0, 3) arrays per
    moment and species.
    """

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.SRCMOM,
            title="Source moments",
            help_text="Plots source moment quantities",
            ext_vars=[
                ExternalVar(
                    "moms",
                    "source moment indices to plot (0=all)",
                    "0",
                ),
                ExternalVar(
                    "spec",
                    "species index to plot (0=first selected)",
                    "0",
                ),
            ],
        )

    def init(self) -> None:
        par = self.state.par
        series = self.state.series

        moms_raw = self.ext_vars.get("moms", "0")
        spec = int(self.ext_vars.get("spec", 0))

        moms = _parse_int_list(moms_raw)
        if not moms:
            moms = list(range(par.n_srcmoms))

        # Ensure we don't exceed available moments
        moms = [m for m in moms if m < par.n_srcmoms]
        if not moms and par.n_srcmoms > 0:
            moms = [0]

        # Register srcmom request
        if series.request_srcmom is None:
            series.request_srcmom = np.zeros(par.n_srcmoms, dtype=int)
        for m in moms:
            if m < len(series.request_srcmom):
                series.request_srcmom[m] = 1

        self.internal_vars.update(
            {
                "moms": moms,
                "spec": spec,
                "data_list": [],
                "time_list": [],
            }
        )

    def loop(self) -> None:
        """Process one srcmom time step.

        Extracts data from state.srcmom which contains per-species, per-moment arrays of
        shape (nx0, 3).
        """
        state = self.state
        i = self.internal_vars

        srcmom = state.srcmom
        if srcmom is None:
            return

        moms = i["moms"]
        spec = i["spec"]

        # srcmom is a list: srcmom[species][mom_idx] -> (nx0, 3) or None
        if spec >= len(srcmom):
            spec = 0

        species_data = srcmom[spec] if spec < len(srcmom) else []

        # Extract data for selected moments
        step_data = {}
        for mom in moms:
            if mom < len(species_data) and species_data[mom] is not None:
                step_data[mom] = species_data[mom].copy()

        if step_data:
            i["data_list"].append(step_data)
            i["time_list"].append(state.srcmom_time)

    def output(self) -> None:
        import matplotlib.pyplot as plt

        state = self.state
        par = state.par
        series = state.series
        i = self.internal_vars

        n_steps = len(i["time_list"])
        if n_steps < 1:
            print(f"{self.name}: no srcmom data collected")
            return

        moms = i["moms"]
        spec = i["spec"]
        time_arr = np.array(i["time_list"])
        data_list = i["data_list"]

        # Build radial axis
        if series.lx > 0 and series.dx > 0:
            x_axis = np.arange(par.nx0) * series.dx - series.lx / 2
        else:
            x_axis = np.arange(par.nx0)

        rho_str = get_var_string(state, 0, rhostr=True)
        get_var_string(state, 0, time=True, fancy=True)

        # Create plots: one row per moment, 3 columns for components
        n_moms = len(moms)
        fig, axes = plt.subplots(
            n_moms,
            3,
            figsize=(15, 4 * n_moms),
            squeeze=False,
        )

        comp_labels = [r"$\Gamma$", r"$Q$", r"$\Pi$"]

        for mi, mom in enumerate(moms):
            # Time-average the data for this moment
            mom_data_all = []
            for step_data in data_list:
                if mom in step_data:
                    mom_data_all.append(step_data[mom])

            if not mom_data_all:
                for ci in range(3):
                    axes[mi, ci].text(
                        0.5,
                        0.5,
                        "No data",
                        ha="center",
                        va="center",
                        transform=axes[mi, ci].transAxes,
                    )
                continue

            mom_data_avg = np.mean(mom_data_all, axis=0)  # (nx0, 3)

            for ci in range(3):
                ax = axes[mi, ci]
                ax.plot(x_axis, mom_data_avg[:, ci], "-", color="C0")
                ax.set_xlabel(f"$x$ {rho_str}")
                ax.set_ylabel(comp_labels[ci])
                ax.set_title(f"Srcmom {mom}, {comp_labels[ci]} (species {spec})")
                ax.axhline(0, color="black", linewidth=0.5)

        tmin, tmax = time_arr[0], time_arr[-1]
        fig.suptitle(
            f"Source Moments (t=[{tmin:.2f},{tmax:.2f}])",
            fontsize=12,
        )
        fig.tight_layout()
        # Data output: time-averaged profiles
        for mi, mom in enumerate(moms):
            mom_data_all = []
            for step_data in data_list:
                if mom in step_data:
                    mom_data_all.append(step_data[mom])

            if not mom_data_all:
                continue

            mom_data_avg = np.mean(mom_data_all, axis=0)

            write_dat(
                state,
                self.name,
                np.column_stack([x_axis, mom_data_avg]),
                header=["x", "Gamma", "Q", "Pi"],
                comment_lines=[
                    f"Source moment {mom}, species {spec}",
                    f"Time average: [{tmin:.4f}, {tmax:.4f}]",
                ],
                append=(mi > 0),
            )

        save_all_figures(state, fig, self.name)
