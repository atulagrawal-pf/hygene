"""Velocity space slice diagnostic plugin.

Transpiled from IDL prog/vspslice.pro (~377 lines).

Produces slices or averages through velocity space data in the (z, vpar, mu) dimensions.
Supports averaging over any dimension(s) and outputs 0D values, 1D line plots, or 2D
contour plots.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from hygene.gene_reader.lib.tools import rm0es
from hygene.gene_reader.lib.vsp_lib import get_mu_weights_and_knots
from hygene.gene_reader.output.device import save_all_figures, write_dat
from hygene.gene_reader.plugins.base import (
    DiagInfo,
    DiagnosticPlugin,
    DiagType,
    ExternalVar,
)


def _parse_int_list(value: Any, default: list[int] | None = None) -> list[int]:
    """Parse external variable into a list of integers."""
    if value is None or value == "":
        return default if default is not None else []
    if isinstance(value, (list, np.ndarray)):
        return [int(v) for v in value]
    if isinstance(value, str):
        parts = value.replace("[", "").replace("]", "").split(",")
        result = []
        for v in parts:
            v = v.strip()
            if v:
                result.append(int(v))
        return result if result else (default if default is not None else [])
    return [int(value)]


class VspslicePlugin(DiagnosticPlugin):
    """Velocity space slice diagnostic.

    Extracts slices or averages from velocity space data in the (z, vpar, mu)
    dimensions. Can average over any combination of dimensions, producing 0D (scalar),
    1D (line), or 2D (contour) output.
    """

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.VSP,
            title="Vsp slices",
            help_text=(
                "Averages/slices through velocity space. "
                "Index values: -2=all indices, -1=average over dimension. "
                "var: 0=G_es, 1=G_em, 2=Q_es, 3=Q_em, 4=sqrt(|f|^2)"
            ),
            ext_vars=[
                ExternalVar(
                    "var",
                    "variable index (0-4); default: 4",
                    "4",
                ),
                ExternalVar(
                    "zind",
                    "z indices; -2=all, -1=average",
                    "-2",
                ),
                ExternalVar(
                    "vpind",
                    "vpar indices; -2=all, -1=average",
                    "-2",
                ),
                ExternalVar(
                    "muind",
                    "mu indices; -2=all, -1=average",
                    "",
                ),
            ],
        )

    def init(self) -> None:
        par = self.state.par

        var_raw = self.ext_vars.get("var", 4)
        var = _parse_int_list(var_raw, [4])

        # Parse index selections (-2 = all, -1 = average, other = specific)
        zind_raw = self.ext_vars.get("zind", -2)
        zind = _parse_int_list(zind_raw, [-2])
        if zind and zind[0] == -2:
            zind = list(range(par.nz0))

        vpind_raw = self.ext_vars.get("vpind", -2)
        vpind = _parse_int_list(vpind_raw, [-2])
        if vpind and vpind[0] == -2:
            vpind = list(range(par.nv0))

        muind_raw = self.ext_vars.get("muind", "")
        if muind_raw in (None, "", "0"):
            muind = [par.nw0 // 2]
        else:
            muind = _parse_int_list(muind_raw)
            if muind and muind[0] == -2:
                muind = list(range(par.nw0))

        self.internal_vars.update(
            {
                "var": var,
                "zind": zind,
                "vpind": vpind,
                "muind": muind,
                "data_list": [],
                "time_list": [],
            }
        )

    def loop(self) -> None:
        par = self.state.par
        vsp = self.state.vsp
        if vsp is None:
            return

        i = self.internal_vars
        var = i["var"]
        zind = i["zind"]
        vpind = i["vpind"]
        muind = i["muind"]

        # Flags for averaging vs slicing
        zavg = len(zind) == 1 and zind[0] == -1
        vpavg = len(vpind) == 1 and vpind[0] == -1
        muavg = len(muind) == 1 and muind[0] == -1

        # Get actual indices
        z_idx = list(range(par.nz0)) if zavg else zind
        vp_idx = list(range(par.nv0)) if vpavg else vpind
        mu_idx = list(range(par.nw0)) if muavg else muind

        zdim = 1 if zavg else len(z_idx)
        vpdim = 1 if vpavg else len(vp_idx)
        mudim = 1 if muavg else len(mu_idx)

        n_vars = len(var)
        n_spec = self.state.n_spec_sel
        spec_select = self.state.spec_select or list(range(par.n_spec))

        # Output shape
        data = np.zeros((zdim, vpdim, mudim, n_vars, n_spec), dtype=np.float64)

        for isp in range(n_spec):
            sp = spec_select[isp] if isp < len(spec_select) else isp

            for ivar in range(n_vars):
                # Extract data: vsp shape is (nz0, nv0, nw0, n_spec, 5)
                # Use meshgrid indexing for proper extraction
                z_slice = np.array(z_idx)
                vp_slice = np.array(vp_idx)
                mu_slice = np.array(mu_idx)

                # Get the data subset
                data_sp = vsp[
                    np.ix_(
                        z_slice,
                        vp_slice,
                        mu_slice,
                        np.array([sp]),
                        np.array([var[ivar]]),
                    )
                ]
                data_sp = data_sp[:, :, :, 0, 0]  # Remove singleton dims

                # Apply averages
                if muavg:
                    # Weighted average over mu
                    mu_weights, _ = get_mu_weights_and_knots(self.state)
                    weights = mu_weights[mu_slice]
                    weights_3d = weights[np.newaxis, np.newaxis, :]
                    data_sp = np.sum(data_sp * weights_3d, axis=2, keepdims=True)
                    mudim_out = 1
                else:
                    mudim_out = len(mu_slice)

                if vpavg:
                    data_sp = np.mean(data_sp, axis=1, keepdims=True)
                    vpdim_out = 1
                else:
                    vpdim_out = len(vp_slice)

                if zavg:
                    data_sp = np.mean(data_sp, axis=0, keepdims=True)
                    zdim_out = 1
                else:
                    zdim_out = len(z_slice)

                data[:zdim_out, :vpdim_out, :mudim_out, ivar, isp] = data_sp.squeeze()

        i["data_list"].append(data.copy())
        i["time_list"].append(self.state.vsp_time)

    def output(self) -> None:
        from typing import cast as _cast

        import matplotlib
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap

        state = self.state
        par = state.par
        i = self.internal_vars

        n_steps = len(i["time_list"])
        if n_steps < 1:
            print(f"{self.name}: no data collected")
            return

        var = i["var"]
        zind = i["zind"]
        vpind = i["vpind"]
        muind = i["muind"]

        zavg = len(zind) == 1 and zind[0] == -1
        vpavg = len(vpind) == 1 and vpind[0] == -1
        muavg = len(muind) == 1 and muind[0] == -1

        nzind = 1 if zavg else len(zind)
        nvpind = 1 if vpavg else len(vpind)
        nmuind = 1 if muavg else len(muind)

        # Time-average data
        data_all = np.array(i["data_list"])  # (n_steps, nz, nvp, nmu, nvar, nsp)
        data = np.mean(data_all, axis=0)

        # Build axis arrays
        vpar = -par.lv + np.arange(par.nv0) * 2.0 * par.lv / (par.nv0 - 1.0)
        mu_weights, mu = get_mu_weights_and_knots(state)
        z_arr = (
            par.z
            if par.z is not None
            else np.linspace(-np.pi * par.n_pol, np.pi * par.n_pol, par.nz0)
        )

        var_str = ["G_es", "G_em", "Q_es", "Q_em", "sqrt(|f|^2)"]

        # Determine number of output dimensions
        tmparr = [nzind, nvpind, nmuind]
        ndims = sum(1 for t in tmparr if t > 1)

        # Build axes for non-singleton dimensions
        choice = [j for j, t in enumerate(tmparr) if t > 1]

        axis_labels = []
        axis_values = []
        for j in choice:
            if j == 0:
                axis_values.append(z_arr[zind if not zavg else list(range(par.nz0))])
                axis_labels.append(r"$z / L_\mathrm{ref}$")
            elif j == 1:
                axis_values.append(vpar[vpind if not vpavg else list(range(par.nv0))])
                axis_labels.append(r"$v_\parallel$")
            elif j == 2:
                axis_values.append(mu[muind if not muavg else list(range(par.nw0))])
                axis_labels.append(r"$\mu$")

        # Build info string
        info = "z"
        if zavg:
            info += " avg."
        elif nzind == 1:
            info += f" = {rm0es(z_arr[zind[0]], prec=3)}"

        if vpavg:
            info += r", $v_\parallel$ avg."
        elif nvpind == 1:
            info += f", vpar = {rm0es(vpar[vpind[0]], prec=3)}"

        if muavg:
            info += r", $\mu$ avg."
        elif nmuind == 1:
            info += f", mu = {rm0es(mu[muind[0]], prec=3)}"

        n_vars = len(var)
        spec_select = state.spec_select or list(range(par.n_spec))
        n_spec = state.n_spec_sel

        for isp in range(n_spec):
            sp = spec_select[isp] if isp < len(spec_select) else isp
            species = state.species[sp] if sp < len(state.species) else None
            sp_name = species.name if species else f"spec{sp}"
            species_figs = []

            if ndims == 0:
                # 0D: Print scalar values
                print(f"Species: {sp_name}, time avg.")
                for ivar in range(n_vars):
                    val = data[0, 0, 0, ivar, isp]
                    print(f"  {var_str[var[ivar]]}: {rm0es(val)}")

            elif ndims == 1:
                # 1D: Line plot
                fig, ax = plt.subplots(figsize=(8, 6))

                x_axis = axis_values[0]
                x_label = axis_labels[0]

                colors = list(
                    np.asarray(
                        _cast(ListedColormap, matplotlib.colormaps["tab10"]).colors
                    )
                )

                for ivar in range(n_vars):
                    # Extract 1D data
                    if nzind > 1:
                        y_data = data[:, 0, 0, ivar, isp]
                    elif nvpind > 1:
                        y_data = data[0, :, 0, ivar, isp]
                    else:
                        y_data = data[0, 0, :, ivar, isp]

                    # Normalize for overlay
                    y_max = np.max(np.abs(y_data))
                    if y_max > 0:
                        y_norm = y_data / y_max
                    else:
                        y_norm = y_data

                    ax.plot(
                        x_axis,
                        y_norm,
                        color=colors[ivar % len(colors)],
                        label=var_str[var[ivar]],
                    )

                ax.axhline(0, color="black", linewidth=0.5)
                ax.set_xlabel(x_label)
                ax.set_ylabel("Normalized value")
                ax.set_title(f"{sp_name}, {info}")
                ax.legend()
                fig.tight_layout()

                species_figs.append((fig, ""))

                # Data output
                dat_out = np.column_stack(
                    [x_axis]
                    + [
                        data[:, 0, 0, ivar, isp]
                        if nzind > 1
                        else data[0, :, 0, ivar, isp]
                        if nvpind > 1
                        else data[0, 0, :, ivar, isp]
                        for ivar in range(n_vars)
                    ]
                )
                header = [axis_labels[0].replace("$", "").replace("\\", "")]
                header += [var_str[var[ivar]] for ivar in range(n_vars)]

                write_dat(
                    state,
                    self.name,
                    dat_out,
                    species=[sp],
                    header=header,
                    comment_lines=[f"species: {sp_name}, time avg., {info}"],
                )

                save_all_figures(state, species_figs, self.name, species=[sp])

            elif ndims == 2:
                # 2D: Contour plot
                x_axis = axis_values[0]
                y_axis = axis_values[1]
                x_label = axis_labels[0]
                y_label = axis_labels[1]

                fig, axes = plt.subplots(
                    n_vars,
                    1,
                    figsize=(8, 5 * n_vars),
                    squeeze=False,
                )

                for ivar in range(n_vars):
                    ax = axes[ivar, 0]

                    # Extract 2D data
                    if nzind > 1 and nvpind > 1:
                        plot_data = data[:, :, 0, ivar, isp]
                    elif nzind > 1 and nmuind > 1:
                        plot_data = data[:, 0, :, ivar, isp]
                    else:
                        plot_data = data[0, :, :, ivar, isp]

                    pcm = ax.pcolormesh(
                        x_axis,
                        y_axis,
                        plot_data.T,
                        shading="auto",
                        cmap="RdBu_r",
                    )
                    fig.colorbar(pcm, ax=ax, label=var_str[var[ivar]])
                    ax.set_xlabel(x_label)
                    ax.set_ylabel(y_label)
                    ax.set_title(f"{var_str[var[ivar]]} ({sp_name}), {info}")

                fig.tight_layout()
                species_figs.append((fig, ""))

                # Data output
                for ivar in range(n_vars):
                    if nzind > 1 and nvpind > 1:
                        dat_2d = data[:, :, 0, ivar, isp]
                    elif nzind > 1 and nmuind > 1:
                        dat_2d = data[:, 0, :, ivar, isp]
                    else:
                        dat_2d = data[0, :, :, ivar, isp]

                    write_dat(
                        state,
                        self.name,
                        dat_2d,
                        species=[sp],
                        comment_lines=[
                            f"species: {sp_name}, time avg.",
                            f"2D array {var_str[var[ivar]]}"
                            f"({x_label},{y_label}) at {info}",
                        ],
                        append=(ivar > 0),
                    )

                save_all_figures(state, species_figs, self.name, species=[sp])

            else:
                # 3D: Not easily visualized, just output data
                print(f"{self.name}: 3D output, saving data only")

                for ivar in range(n_vars):
                    write_dat(
                        state,
                        self.name,
                        data[:, :, :, ivar, isp].flatten(),
                        species=[sp],
                        comment_lines=[
                            f"species: {sp_name}, time avg.",
                            f"3D array {var_str[var[ivar]]}(z,vpar,mu) at {info}",
                        ],
                        append=(ivar > 0),
                    )
