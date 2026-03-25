"""Checkpoint diagnostic plugin.

Transpiled from IDL prog/checkpoint.pro.

Analyses checkpoint files, providing insight into the simulation state at restart
points. Plots slices and statistics of the distribution function stored in checkpoint
files.
"""

from __future__ import annotations

from typing import Any

import numpy as np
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


class CheckpointPlugin(DiagnosticPlugin):
    """Checkpoint diagnostic.

    Reads and analyses GENE checkpoint files, allowing inspection of the full simulation
    state (distribution function, fields) at saved restart points.

    The checkpoint contains the distribution function g1 with shape (ni0, nkj0, nz0,
    nv0, nw0, n_spec).
    """

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.CHPT,
            title="Checkpoint",
            help_text="Checkpoint file analysis",
            ext_vars=[
                ExternalVar(
                    "spec",
                    "species index to analyze (0=first)",
                    "0",
                ),
                ExternalVar(
                    "zind",
                    "z index for velocity space plots (-1=average)",
                    "0",
                ),
                ExternalVar(
                    "kyind",
                    "ky index for real-space plots (0=first)",
                    "0",
                ),
            ],
        )

    def init(self) -> None:
        par = self.state.par

        spec = int(self.ext_vars.get("spec", 0))
        zind = int(self.ext_vars.get("zind", 0))
        kyind = int(self.ext_vars.get("kyind", 0))

        # Validate indices
        if spec >= par.n_spec:
            spec = 0
        if zind >= par.nz0:
            zind = 0
        if kyind >= par.nky0:
            kyind = 0

        self.internal_vars.update(
            {
                "spec": spec,
                "zind": zind,
                "kyind": kyind,
                "chpt_data": None,
                "chpt_time": None,
            }
        )

    def loop(self) -> None:
        """Process checkpoint data.

        Extracts statistics and slices from the distribution function stored in
        state.chpt.
        """
        state = self.state
        i = self.internal_vars

        chpt = state.chpt
        if chpt is None:
            return

        # Store a copy of the checkpoint data
        # chpt has shape (ni0, nkj0, nz0, nv0, nw0, n_spec_sel)
        i["chpt_data"] = chpt.copy()
        i["chpt_time"] = getattr(state, "chpt_time", 0.0)

    def output(self) -> None:
        import matplotlib.pyplot as plt

        state = self.state
        par = state.par
        i = self.internal_vars

        chpt_data = i["chpt_data"]
        chpt_time = i["chpt_time"]

        if chpt_data is None:
            print(f"{self.name}: no checkpoint data available")
            return

        spec = i["spec"]
        zind = i["zind"]
        kyind = i["kyind"]

        # chpt_data has shape (ni0, nkj0, nz0, nv0, nw0, n_spec_sel)
        ni0, nkj0, nz0, nv0, nw0, n_spec = chpt_data.shape

        if spec >= n_spec:
            spec = 0

        # Extract data for selected species
        g1 = chpt_data[:, :, :, :, :, spec]

        # Build velocity grids
        vpar = np.linspace(-par.lv, par.lv, nv0) if par.lv > 0 else np.arange(nv0)
        mu = np.linspace(0, par.lw, nw0) if par.lw > 0 else np.arange(nw0)

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # Plot 1: |g|^2 in (v_parallel, mu) space at fixed z, kx=0, ky
        ax = axes[0, 0]
        if zind == -1:
            # Average over z
            g_vmu = np.mean(np.abs(g1[0, kyind, :, :, :]) ** 2, axis=0)
        else:
            g_vmu = np.abs(g1[0, kyind, zind, :, :]) ** 2

        vmax = np.max(g_vmu)
        if vmax == 0:
            vmax = 1.0

        pcm = ax.pcolormesh(
            vpar,
            mu,
            g_vmu.T,
            shading="auto",
            cmap="viridis",
        )
        fig.colorbar(pcm, ax=ax, label=r"$|g|^2$")
        ax.set_xlabel(r"$v_\parallel / v_{th}$")
        ax.set_ylabel(r"$\mu B_{ref} / T_{ref}$")
        z_label = "z-avg" if zind == -1 else f"z={zind}"
        ax.set_title(f"Distribution at kx=0, ky={kyind}, {z_label}")

        # Plot 2: |g|^2 vs z (summed over v_par, mu)
        ax = axes[0, 1]
        g_z = np.sum(np.abs(g1[0, kyind, :, :, :]) ** 2, axis=(1, 2))
        z_axis = np.linspace(-np.pi, np.pi, nz0)
        ax.plot(z_axis, g_z, "-", color="C0")
        ax.set_xlabel(r"$z$")
        ax.set_ylabel(r"$\sum_{v,\mu} |g|^2$")
        ax.set_title(f"Parallel structure (kx=0, ky={kyind})")

        # Plot 3: |g|^2 in (kx, ky) space (summed over z, v, mu)
        ax = axes[1, 0]
        g_kxky = np.sum(np.abs(g1[:, :, :, :, :]) ** 2, axis=(2, 3, 4))
        pcm = ax.pcolormesh(
            np.arange(ni0),
            np.arange(nkj0),
            g_kxky.T,
            shading="auto",
            cmap="viridis",
        )
        fig.colorbar(pcm, ax=ax, label=r"$\sum |g|^2$")
        ax.set_xlabel("kx index")
        ax.set_ylabel("ky index")
        ax.set_title("Wavenumber spectrum")

        # Plot 4: Summary statistics
        ax = axes[1, 1]
        ax.axis("off")

        total_energy = np.sum(np.abs(g1) ** 2)
        max_g = np.max(np.abs(g1))
        mean_g = np.mean(np.abs(g1))

        stats_text = (
            f"Checkpoint Statistics (species {spec})\n"
            f"{'=' * 40}\n"
            f"Time: {chpt_time:.6g}\n"
            f"Shape: {g1.shape}\n"
            f"Total |g|²: {total_energy:.6g}\n"
            f"Max |g|: {max_g:.6g}\n"
            f"Mean |g|: {mean_g:.6g}\n"
        )

        ax.text(
            0.1,
            0.9,
            stats_text,
            transform=ax.transAxes,
            fontsize=10,
            verticalalignment="top",
            fontfamily="monospace",
        )

        fig.suptitle(f"Checkpoint Analysis (t={chpt_time:.4g})", fontsize=12)
        fig.tight_layout()
        # Data output
        write_dat(
            state,
            self.name,
            np.column_stack([z_axis, g_z]),
            header=["z", "sum_g2"],
            comment_lines=[
                f"Checkpoint time: {chpt_time}",
                f"Species: {spec}, ky index: {kyind}",
            ],
        )

        save_all_figures(state, fig, self.name)
