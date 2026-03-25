"""Energy slice diagnostic plugin.

Transpiled from IDL prog/energyslice.pro.

Averages over an energy variable and plots the result in 1D or 2D. This is an energy-
type diagnostic that extracts slices during the energy data loop and accumulates them
for final plotting.
"""

from __future__ import annotations

import numpy as np
from hygene.gene_reader.lib.energy_lib import fft_format_en
from hygene.gene_reader.lib.tools import get_var_string
from hygene.gene_reader.output.device import save_all_figures, write_dat
from hygene.gene_reader.plugins.base import (
    DiagInfo,
    DiagnosticPlugin,
    DiagType,
    ExternalVar,
)

# Energy variable labels
EN_VAR_LABELS = [
    r"$E_\mathrm{tot}$",
    r"$dE/dt|_\mathrm{NC}$",
    r"$Q = dE/dt|_\mathrm{drive}$",
    r"$C = dE/dt|_\mathrm{coll}$",
    r"$D$ (hyp z,v,x,y)",
    r"$dE/dt|_\mathrm{NL}$",
    r"$\frac{1}{E} dE/dt|_\mathrm{NL}$",
]

EN_VAR_PLAIN = [
    "E_tot",
    "dEdt_NC",
    "Q_drive",
    "C_coll",
    "D_hyp",
    "dEdt_NL",
    "1_E_dEdt_NL",
]


class EnergyslicePlugin(DiagnosticPlugin):
    """Energy slice diagnostic.

    Extracts 1D or 2D slices from the energy balance data by averaging or selecting
    along spatial dimensions. Supports Fourier-to-real space transforms for x and y
    directions.
    """

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.ENERGY,
            title="Energy slices",
            help_text=("Averages over an energy variable and plots result in 1D/2D"),
            ext_vars=[
                ExternalVar("var", "energy quantity index", "0"),
                ExternalVar("xind", "kx index (-1: average over kx)", "-1"),
                ExternalVar("yind", "ky index (-1: average over ky)", "-1"),
                ExternalVar("zind", "z index (0: z=0 plane)", "0"),
                ExternalVar("kx2x", "toggle x: Fourier to real space", "1"),
                ExternalVar("ky2y", "toggle y: Fourier to real space", "1"),
            ],
        )

    def init(self) -> None:
        par = self.state.par

        var = int(self.ext_vars.get("var", 0))
        xind = int(self.ext_vars.get("xind", -1))
        yind = int(self.ext_vars.get("yind", -1))
        zind = int(self.ext_vars.get("zind", 0))
        kx2x = int(self.ext_vars.get("kx2x", 1))
        ky2y = int(self.ext_vars.get("ky2y", 1))

        if xind >= par.nkx0:
            xind = -1
        if yind >= par.nky0:
            yind = -1
        if zind >= par.nz0:
            zind = 0

        fft_mode = 3 - kx2x - 2 * ky2y

        # Register FFT requests based on mode
        if fft_mode == 0:
            fft_format_en(self.state, sxsy=[var])
        elif fft_mode == 1:
            fft_format_en(self.state, kxsy=[var])
        elif fft_mode == 2:
            fft_format_en(self.state, sxky=[var])
        else:
            fft_format_en(self.state, kxky=[var])

        self.internal_vars.update(
            {
                "var": var,
                "xind": xind,
                "yind": yind,
                "zind": zind,
                "fft_mode": fft_mode,
                "slice_list": [],
                "time_list": [],
            }
        )

    def loop(self) -> None:
        """Extract slice and accumulate.

        Extracts 1D or 2D slices from energy fields based on xind, yind, zind. Uses the
        appropriate FFT representation based on fft_mode.
        """
        state = self.state
        par = state.par
        i = self.internal_vars

        energy_fields = getattr(state, "_energy_fields", None)
        if energy_fields is None:
            return

        var = i["var"]
        xind = i["xind"]
        yind = i["yind"]
        zind = i["zind"]
        fft_mode = i["fft_mode"]

        if var >= len(energy_fields):
            return

        md = energy_fields[var]

        # Get data in the appropriate representation
        # fft_mode: 0=sxsy, 1=kxsy, 2=sxky, 3=kxky
        if fft_mode == 0:
            data_3d = md.sxsy
        elif fft_mode == 1:
            data_3d = md.kxsy
        elif fft_mode == 2:
            data_3d = md.sxky
        else:
            data_3d = md.kxky

        if data_3d is None:
            return

        geom = state.series.geom

        # Get Jacobian for z-averaging
        if geom is not None and geom.jacobian is not None:
            jac = geom.jacobian
            if jac.ndim > 1:
                jac = jac[:, 0]
            jac / np.sum(jac)
        else:
            np.ones(par.nz0) / par.nz0

        # Extract slice at z index (or z-average if needed)
        data_z = data_3d[:, :, zind]

        # Now apply x and y slicing/averaging
        if xind == -1 and yind == -1:
            # Average over both x and y -> scalar
            slice_val = np.mean(data_z)
        elif xind == -1:
            # Average over x -> 1D in y
            slice_val = np.mean(data_z, axis=0)
            if yind != -1:
                slice_val = slice_val[yind]
        elif yind == -1:
            # Average over y -> 1D in x
            slice_val = np.mean(data_z, axis=1)
            if xind != -1:
                slice_val = slice_val[xind]
        else:
            # Extract at specific x, y
            slice_val = data_z[xind, yind]

        i["slice_list"].append(np.atleast_1d(slice_val).copy())
        i["time_list"].append(state.energy_time)

    def output(self) -> None:
        import matplotlib.pyplot as plt

        state = self.state
        i = self.internal_vars

        n_steps = len(i["time_list"])
        if n_steps < 1:
            print(f"{self.name}: no data collected")
            return

        var = i["var"]
        xind = i["xind"]
        yind = i["yind"]
        i["fft_mode"]

        label = EN_VAR_LABELS[var] if var < len(EN_VAR_LABELS) else f"var {var}"
        plain = EN_VAR_PLAIN[var] if var < len(EN_VAR_PLAIN) else f"var{var}"

        slice_data = np.mean(np.array(i["slice_list"]), axis=0)

        fig, ax = plt.subplots(figsize=(8, 6))

        # Determine plot type based on which indices are averaged
        if xind == -1 and yind == -1:
            # Both averaged: single value time trace
            time_arr = np.array(i["time_list"])
            time_label = get_var_string(state, 0, time=True, fancy=True)
            ax.plot(time_arr, slice_data, "-", color="C0")
            ax.set_xlabel(time_label)
            ax.set_ylabel(label)
            ax.set_title(f"{label} (x,y averaged)")
        elif xind == -1 or yind == -1:
            # 1D slice
            ax.plot(slice_data, "-", color="C0")
            dim_label = "ky" if xind == -1 else "kx"
            ax.set_xlabel(dim_label)
            ax.set_ylabel(label)
            ax.set_title(f"{label} ({dim_label} slice)")
        else:
            # 2D slice
            pcm = ax.pcolormesh(slice_data.T, shading="auto", cmap="RdBu_r")
            fig.colorbar(pcm, ax=ax, label=label)
            ax.set_title(f"{label} slice")

        fig.tight_layout()

        write_dat(
            state,
            self.name,
            slice_data,
            comment_lines=[f"variable: {plain}, xind={xind}, yind={yind}"],
        )

        save_all_figures(state, fig, self.name)
