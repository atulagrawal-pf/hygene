"""Velocity space resolution diagnostic plugin.

Transpiled from IDL prog/vspresolve.pro (~202 lines).

Checks velocity space resolution by examining:
1. FFT spectra in v_parallel and mu directions (for unphysical high-k modes)
2. Convergence of velocity space integrals at reduced resolutions

Helps determine if simulations are adequately or over-resolved.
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


class VspresolvePlugin(DiagnosticPlugin):
    """Velocity space resolution diagnostic.

    Checks whether the velocity space grid adequately resolves the
    distribution function by:
    1. Plotting FFT spectra along v_parallel and mu
    2. Comparing integrals at reduced resolutions to full resolution
    """

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.VSP,
            title="V-space resolution check",
            help_text=(
                "Velocity space resolution diagnostics. "
                "FFT plots show spectral content; integral plots show convergence."
            ),
            ext_vars=[
                ExternalVar(
                    "zind",
                    "z-slice index; -1 for average; default: nz0/2",
                    "",
                ),
                ExternalVar(
                    "log",
                    "logarithmic color scale for FFT contours (0/1)",
                    "0",
                ),
            ],
        )

    def init(self) -> None:
        par = self.state.par

        zind_raw = self.ext_vars.get("zind", "")
        if zind_raw in (None, "", "0"):
            zind = [par.nz0 // 2]
        elif zind_raw == "-1":
            zind = list(range(par.nz0))
        else:
            zind = _parse_int_list(zind_raw)

        log_raw = self.ext_vars.get("log", 0)
        use_log = int(log_raw) if log_raw not in (None, "") else 0

        self.internal_vars.update(
            {
                "zind": zind,
                "log": use_log,
                "data_list": [],
                "time_list": [],
            }
        )

    def loop(self) -> None:
        par = self.state.par
        vsp = self.state.vsp
        geom = self.state.series.geom
        if vsp is None:
            return

        i = self.internal_vars
        zind = i["zind"]

        # vsp shape: (nz0, nv0, nw0, n_spec, 5)
        # Variable 4 is sqrt(<|f|^2>)

        if len(zind) > 1 and geom is not None:
            # z-average with Jacobian weighting
            jac = geom.jac_norm if geom.jac_norm is not None else np.ones(par.nz0)
            if jac.ndim > 1:
                jac = jac[:, 0]
            jac_norm = jac[zind] / par.nz0

            data = np.zeros((par.nv0, par.nw0, self.state.n_spec_sel))
            for isp in range(self.state.n_spec_sel):
                for iz, z_idx in enumerate(zind):
                    data[:, :, isp] += vsp[z_idx, :, :, isp, 4] * jac_norm[iz]
        else:
            data = vsp[zind[0], :, :, :, 4]

        i["data_list"].append(data.copy())
        i["time_list"].append(self.state.vsp_time)

    def output(self) -> None:
        import matplotlib
        import matplotlib.pyplot as plt
        from matplotlib.colors import LogNorm

        state = self.state
        par = state.par
        i = self.internal_vars

        n_steps = len(i["time_list"])
        if n_steps < 1:
            print(f"{self.name}: no data collected")
            return

        zind = i["zind"]
        use_log = i["log"]

        # Time-average data
        data_all = np.array(i["data_list"])  # (n_steps, nv0, nw0, n_spec)
        data = np.mean(data_all, axis=0)

        # Build grids
        vpar = -par.lv + np.arange(par.nv0) * 2.0 * par.lv / (par.nv0 - 1.0)
        mu_weights, mu = get_mu_weights_and_knots(state)

        # Extended mu grid (mirrored for FFT)
        mumod = np.zeros(2 * par.nw0)
        mumod[: par.nw0] = -mu[::-1]
        mumod[par.nw0 :] = mu

        # Get z info for title
        z_arr = (
            par.z
            if par.z is not None
            else np.linspace(-np.pi * par.n_pol, np.pi * par.n_pol, par.nz0)
        )
        if len(zind) > 1:
            z_info = "avg."
        else:
            z_info = rm0es(z_arr[zind[0]], prec=3)

        spec_select = state.spec_select or list(range(par.n_spec))

        for isp in range(state.n_spec_sel):
            sp = spec_select[isp] if isp < len(spec_select) else isp

            fig, axes = plt.subplots(2, 2, figsize=(12, 10))

            sp_data = data[:, :, isp]  # (nv0, nw0)

            # ---- Top left: v_par FFT ----
            ax = axes[0, 0]
            vfft = np.abs(np.fft.fft(sp_data, axis=0))
            vfft = np.fft.fftshift(vfft, axes=0)

            if use_log:
                vmin = max(np.min(vfft[vfft > 0]), 1e-10) if np.any(vfft > 0) else 1e-10
                norm = LogNorm(vmin=vmin, vmax=np.max(vfft))
                pcm = ax.pcolormesh(
                    vpar, mu, vfft.T, shading="auto", cmap="hot", norm=norm
                )
            else:
                pcm = ax.pcolormesh(vpar, mu, vfft.T, shading="auto", cmap="hot")
            fig.colorbar(pcm, ax=ax)
            ax.set_xlabel(r"FFT($v_\parallel$)")
            ax.set_ylabel(r"$\mu$")
            ax.set_title(r"$v_\parallel$ FFT")

            # ---- Top right: mu FFT ----
            ax = axes[0, 1]
            # Mirror data for mu FFT
            wfft_data = np.zeros((par.nv0, 2 * par.nw0))
            wfft_data[:, : par.nw0] = sp_data[:, ::-1]
            wfft_data[:, par.nw0 :] = sp_data
            wfft = np.abs(np.fft.fft(wfft_data, axis=1))
            wfft = np.fft.fftshift(wfft, axes=1)

            if use_log:
                vmin = max(np.min(wfft[wfft > 0]), 1e-10) if np.any(wfft > 0) else 1e-10
                norm = LogNorm(vmin=vmin, vmax=np.max(wfft))
                pcm = ax.pcolormesh(
                    vpar, mumod, wfft.T, shading="auto", cmap="hot", norm=norm
                )
            else:
                pcm = ax.pcolormesh(vpar, mumod, wfft.T, shading="auto", cmap="hot")
            fig.colorbar(pcm, ax=ax)
            ax.set_xlabel(r"$v_\parallel$")
            ax.set_ylabel(r"FFT($\mu$)")
            ax.set_title(r"$\mu$ FFT")

            # ---- Bottom left: v_par integral convergence ----
            ax = axes[1, 0]
            vint_full = np.mean(sp_data, axis=0)  # Average over v_par

            colors = matplotlib.colormaps["viridis"](
                np.linspace(0, 1, par.nv0 // 2 - 2)
            )

            for v in range(min(par.nv0 // 2 - 2, 10)):
                vmod = 2 * v + 4
                # Interpolate to reduced resolution
                vpar_red = np.linspace(vpar[0], vpar[-1], vmod)
                vint_red = np.zeros(par.nw0)
                for w in range(par.nw0):
                    vint_red[w] = np.mean(np.interp(vpar_red, vpar, sp_data[:, w]))

                ax.plot(mu, vint_red, color=colors[v], label=f"Nv={vmod}")

            ax.plot(mu, vint_full, "k--", linewidth=2, label=f"Nv={par.nv0}")
            ax.set_xlabel(r"$\mu$")
            ax.set_ylabel("Integral")
            ax.set_title(r"$v_\parallel$ integration convergence")
            ax.legend(fontsize="small", loc="upper right")

            # ---- Bottom right: mu integral convergence ----
            ax = axes[1, 1]
            wint_full = np.sum(sp_data * mu_weights[np.newaxis, :], axis=1)

            # Test reduced mu resolutions
            nwarr = [4, 6, 8, 10, 16, 24, 36]
            nwarr = [n for n in nwarr if n < par.nw0]

            if nwarr:
                colors = matplotlib.colormaps["viridis"](np.linspace(0, 1, len(nwarr)))

                for iw, nw_red in enumerate(nwarr):
                    # Get weights for reduced resolution
                    try:
                        w_mu, k_mu = get_mu_weights_and_knots(
                            state, nw0=nw_red, lw=float(par.lw)
                        )
                        wint_red = np.zeros(par.nv0)
                        for v in range(par.nv0):
                            # Interpolate to reduced mu grid
                            f_interp = np.interp(k_mu, mu, sp_data[v, :])
                            wint_red[v] = np.sum(f_interp * w_mu)

                        ax.plot(vpar, wint_red, color=colors[iw], label=f"Nmu={nw_red}")
                    except Exception:
                        pass

            ax.plot(vpar, wint_full, "k--", linewidth=2, label=f"Nmu={par.nw0}")
            ax.set_xlabel(r"$v_\parallel$")
            ax.set_ylabel("Integral")
            ax.set_title(r"$\mu$ integration convergence")
            ax.legend(fontsize="small", loc="upper right")

            fig.suptitle(f"V-space resolution, z/qR = {z_info}")
            fig.tight_layout()
            # Data output
            write_dat(
                state,
                self.name,
                np.column_stack([mu, vint_full]),
                species=[sp],
                header=["mu", "vpar_integral"],
                comment_lines=["v_par integration at full resolution"],
            )
            write_dat(
                state,
                self.name,
                np.column_stack([vpar, wint_full]),
                species=[sp],
                header=["vpar", "mu_integral"],
                comment_lines=["mu integration at full resolution"],
                append=True,
            )

            save_all_figures(state, fig, self.name, species=[sp])
