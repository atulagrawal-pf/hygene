"""Parallel (z) profile diagnostic plugin.

Transpiled from IDL prog/zprofile.pro (~274 lines).

Plots time-averaged parallel (z) profiles of field/moment amplitudes.
In averaging mode: <|A|>, sqrt(<|A|^2>), and variance profiles.
In mode-resolved mode: |A(kx,ky,z)| for specific kx/ky selections.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from hygene.gene_reader.lib.mom_lib import fft_format
from hygene.gene_reader.lib.tools import get_var_string, rm0es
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


class ZprofilePlugin(DiagnosticPlugin):
    """Parallel (z) amplitude profile diagnostic.

    Two modes:
    - Averaging mode (calc_av=True): computes <|A|>, sqrt(<|A|^2>),
      and the standard deviation profile.
    - Mode-resolved (calc_av=False): shows |A| at specific (kx,ky) pairs.
    """

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.MOM_UNI,
            title="Amplitude profiles (z)",
            help_text=(
                "Plots the time averaged parallel (z) profiles. "
                "If kxind and kyind are undefined, the output contains "
                "the absolute amplitude, the squared amplitude, and variance."
            ),
            ext_vars=[
                ExternalVar("vars", "index of the fluctuating quantity", "0"),
                ExternalVar("kxind", "kx mode index", "0"),
                ExternalVar("kyind", "ky mode index", "0"),
                ExternalVar("log", "switch on/off logarithmic ordinate", "1"),
                ExternalVar("calc_av", "switch to average plot", "1"),
            ],
        )

    def init(self) -> None:
        par = self.state.par

        # Parse vars
        vars_raw = self.ext_vars.get("vars", 0)
        if (
            isinstance(vars_raw, int)
            and vars_raw == 0
            and not self.ext_vars.get("vars")
        ):
            if par.beta > 0:
                vars_ = list(range(par.n_moms + par.n_fields))
            else:
                vars_ = [0] + list(range(par.n_fields, par.n_fields + par.n_moms))
        else:
            vars_ = _parse_int_list(vars_raw)

        # Determine calc_av mode
        kxind_raw = self.ext_vars.get("kxind", 0)
        kyind_raw = self.ext_vars.get("kyind", 0)
        kxind_given = bool(kxind_raw) and kxind_raw != 0
        kyind_given = bool(kyind_raw) and kyind_raw != 0

        calc_av = (
            (not kxind_given)
            and (not kyind_given)
            and (par.kx0_ind == 0)
            and (par.lx != 0)
        )
        calc_av_ext = self.ext_vars.get("calc_av", 0)
        if calc_av_ext and int(calc_av_ext):
            calc_av = True
        calc_av = calc_av and (par.nkx0 > 1 or par.nky0 > 1)

        kxind = _parse_int_list(kxind_raw) if kxind_given else [0]
        kyind = (
            _parse_int_list(kyind_raw)
            if kyind_given
            else ([1] if par.ky0_ind == 0 and par.nky0 > 1 else [0])
        )
        log_plot = bool(int(self.ext_vars.get("log", 0)))

        self.internal_vars.update(
            {
                "vars": vars_,
                "kxind": kxind,
                "kyind": kyind,
                "log": log_plot,
                "calc_av": calc_av,
                "zprofile_list": [],
                "time_list": [],
            }
        )

        if par.x_local:
            fft_format(self.state, kxky=vars_)
        else:
            fft_format(self.state, sxky=vars_)

    def loop(self) -> None:
        par = self.state.par
        mom = self.state.mom_struct
        if mom is None:
            return

        i = self.internal_vars
        vars_ = i["vars"]
        kxind = i["kxind"]
        kyind = i["kyind"]
        calc_av = i["calc_av"]

        facnx = 1.0 if par.x_local else 1.0 / par.nx0

        if calc_av:
            n_profs = 3  # <|A|>, sqrt(<|A|^2>), variance
        else:
            n_profs = len(kxind) * len(kyind)

        n_vars = len(vars_)
        n_spec = self.state.n_spec_sel
        z_profile = np.zeros((par.nz0, n_vars, n_spec, n_profs), dtype=np.float32)

        for isp in range(n_spec):
            for ivar in range(n_vars):
                key = (isp, vars_[ivar])
                if par.x_local:
                    arr = mom.kxky.get(key)
                else:
                    arr = mom.sxky.get(key)

                if arr is None:
                    continue

                if calc_av:
                    # <|A|>: absolute value of (0,0) mode (or x-summed)
                    if par.x_local:
                        z_profile[:, ivar, isp, 0] = np.abs(arr[0, 0, :])
                    else:
                        z_profile[:, ivar, isp, 0] = (
                            np.sum(np.abs(arr[:, 0, :]), axis=0) * facnx
                        )

                    # <|A|^2>: sum over all modes
                    zprof_sqd = np.sum(np.abs(arr[:, 0, :]) ** 2, axis=0)
                    if par.nky0 > 1:
                        zprof_sqd += 2.0 * np.sum(
                            np.sum(np.abs(arr[:, 1 : par.nky0, :]) ** 2, axis=0),
                            axis=0,
                        )
                    zprof_sqd *= facnx

                    # variance = sqrt(<|A|^2> - <|A|>^2)
                    mean_sq = z_profile[:, ivar, isp, 0] ** 2
                    variance = np.maximum(zprof_sqd - mean_sq, 0.0)
                    z_profile[:, ivar, isp, 2] = np.sqrt(variance)
                    z_profile[:, ivar, isp, 1] = np.sqrt(zprof_sqd)
                else:
                    # Mode-resolved profiles
                    iprof = 0
                    for ikx in kxind:
                        for iky in kyind:
                            z_profile[:, ivar, isp, iprof] = np.abs(arr[ikx, iky, :])
                            iprof += 1

        i["zprofile_list"].append(z_profile)
        i["time_list"].append(self.state.mom_time)

    def output(self) -> None:
        import matplotlib.pyplot as plt

        state = self.state
        par = state.par
        series = state.series
        i = self.internal_vars

        n_steps = len(i["time_list"])
        if n_steps < 1:
            print(f"{self.name}: no data collected")
            return

        vars_ = i["vars"]
        kxind = i["kxind"]
        kyind = i["kyind"]
        calc_av = i["calc_av"]
        log_plot = i["log"]

        # Time-average
        zprof_all = np.array(i["zprofile_list"])
        z_profile = np.mean(zprof_all, axis=0)

        z_axis = (
            par.z
            if par.z is not None
            else np.linspace(-np.pi * par.n_pol, np.pi * par.n_pol, par.nz0)
        )

        # Variable labels
        var_labels_fancy = [get_var_string(state, v, fancy=True) for v in vars_]
        var_labels_plain = [get_var_string(state, v) for v in vars_]

        # Color assignment
        n_vars = len(vars_)
        colors = [f"C{j % 10}" for j in range(n_vars)]

        spec_select = state.spec_select or list(range(par.n_spec))

        for isp in range(state.n_spec_sel):
            sp = spec_select[isp] if isp < len(spec_select) else isp
            species_figs = []

            if calc_av:
                # Three profile types
                profile_titles = [
                    r"$\langle |A(z)| \rangle$",
                    r"$\langle |A(z)|^2 \rangle^{1/2}$",
                    r"$\langle |A(z) - \langle A(z) \rangle|^2 \rangle^{1/2}$",
                ]
                dtitle = ["<|A|>", "<|A^2|>^1/2", "<|A-<A>|^2>^1/2"]

                for j in range(3):
                    fig, ax = plt.subplots(1, 1, figsize=(8, 5))

                    for ivar in range(n_vars):
                        ax.plot(
                            z_axis,
                            z_profile[:, ivar, isp, j],
                            color=colors[ivar],
                            label=var_labels_fancy[ivar],
                        )

                    ax.set_xlabel(r"$z / q_0 R$")
                    ax.set_ylabel(profile_titles[j])
                    if log_plot:
                        ax.set_yscale("log")
                    ax.legend(fontsize="small")
                    fig.tight_layout()

                    species_figs.append((fig, f"_{dtitle[j].replace(' ', '_')}"))

                # Data output
                for ivar in range(n_vars):
                    dat = np.column_stack(
                        [
                            z_axis,
                            z_profile[:, ivar, isp, 0],
                            z_profile[:, ivar, isp, 1],
                            z_profile[:, ivar, isp, 2],
                        ]
                    )
                    write_dat(
                        state,
                        self.name,
                        dat,
                        species=[sp],
                        header=["z/qR"] + dtitle,
                        comment_lines=[f"variable A = {var_labels_plain[ivar]}"],
                        append=(ivar > 0),
                    )
            else:
                # Mode-resolved profiles
                iprof = 0
                for ikx_val in kxind:
                    for iky_val in kyind:
                        if par.x_local:
                            kx_val = (
                                series.kx[ikx_val, iky_val]
                                if series.kx is not None and series.kx.ndim > 1
                                else (
                                    series.kx[ikx_val]
                                    if series.kx is not None
                                    else ikx_val
                                )
                            )
                            ky_val = (
                                series.ky[iky_val] if series.ky is not None else iky_val
                            )
                            title = (
                                f"$k_x$={rm0es(kx_val, prec=3)}, "
                                f"$k_y$={rm0es(ky_val, prec=3)}"
                            )
                        else:
                            x_val = ikx_val * series.dx - series.lx / 2
                            ky_val = (
                                series.ky[iky_val] if series.ky is not None else iky_val
                            )
                            title = (
                                f"x={rm0es(x_val, prec=3)}, "
                                f"$k_y$={rm0es(ky_val, prec=3)}"
                            )

                        fig, ax = plt.subplots(1, 1, figsize=(8, 5))

                        for ivar in range(n_vars):
                            ax.plot(
                                z_axis,
                                z_profile[:, ivar, isp, iprof],
                                color=colors[ivar],
                                label=var_labels_fancy[ivar],
                            )

                        ax.set_xlabel(r"$z / q_0 R$")
                        ax.set_ylabel(r"$\langle |A(z)| \rangle$")
                        ax.set_title(title)
                        if log_plot:
                            ax.set_yscale("log")
                        ax.legend(fontsize="small")
                        fig.tight_layout()

                        species_figs.append((fig, f"_kx{ikx_val}_ky{iky_val}"))

                        iprof += 1

                # Data output
                for ivar in range(n_vars):
                    cols = [z_axis]
                    hdr = ["z/qR"]
                    for ikx_val in kxind:
                        for iky_val in kyind:
                            cols.append(z_profile[:, ivar, isp, len(hdr) - 1])
                            hdr.append(f"kx={ikx_val},ky={iky_val}")
                    dat = np.column_stack(cols)
                    write_dat(
                        state,
                        self.name,
                        dat,
                        species=[sp],
                        header=hdr,
                        comment_lines=[f"variable A = {var_labels_plain[ivar]}"],
                        append=(ivar > 0),
                    )

            save_all_figures(state, species_figs, self.name, species=[sp])
