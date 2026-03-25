"""Parallel electric field diagnostic plugin.

Transpiled from IDL prog/epar.pro (~430 lines).

Computes parallel electric field components: the electrostatic
contribution -dPhi/dz, the flutter (B_perp . E_perp) contribution,
and the inductive -dA_par/dt contribution. Plots rms time traces
of each component and optionally contour plots at the outboard
midplane.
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


def _parse_int(val: Any) -> int:
    try:
        return int(float(val))
    except (ValueError, TypeError):
        return 0


class EparPlugin(DiagnosticPlugin):
    """Parallel electric field diagnostic.

    Computes E_par from:
      - Static (electrostatic): -dPhi/dz
      - Flutter (B_perp contribution): B_x * E_x + B_y * E_y
      - Inductive: -dA_par/dt

    Requires nonlinear local runs. The electromagnetic contributions
    require n_fields >= 2.
    """

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.MOM_NL,
            title="E parallel",
            help_text=(
                "Computes parallel electric field components: "
                "dPhi/dz (electrostatic), B_perp.E_perp (flutter), "
                "and dA_par/dt (inductive)."
            ),
            ext_vars=[
                ExternalVar(
                    "n_levels",
                    "number of contour levels for 2D plots "
                    "(0 for rms time traces); default: 0",
                    "0",
                ),
                ExternalVar(
                    "sparse_plot",
                    "plot contours every n-th step; default: 1",
                    "1",
                ),
                ExternalVar(
                    "show_heating",
                    "show j_par E_par heating data; default: 1",
                    "1",
                ),
            ],
        )

    def init(self) -> None:
        par = self.state.par
        ev = self.ext_vars

        if not par.nonlinear or not par.x_local:
            print(f"{self.name} error: requires local nonlinear runs")
            self.selected = False
            return

        show_static = par.nz0 >= 3
        with_em = par.n_fields >= 2

        if not show_static and not with_em:
            print(f"{self.name} skipped: neither es nor em contributions to E_par")
            self.selected = False
            return

        n_levels = _parse_int(ev.get("n_levels", 0))
        sparse_plot = max(1, _parse_int(ev.get("sparse_plot", 1)))
        show_heating = bool(_parse_int(ev.get("show_heating", 1)))

        if show_heating and self.state.n_spec_sel != par.n_spec:
            print(f"{self.name} warning: not all species used for j_par evaluation!")

        self.internal_vars.update(
            {
                "n_levels": n_levels,
                "sparse_plot": sparse_plot,
                "show_static": show_static,
                "with_em": with_em,
                "show_heating": show_heating,
                "time_steps": [],
                "static_steps": [],
                "flutter_steps": [],
                "Apar_steps": [],
                "jpar_steps": [],
            }
        )

        # Request data
        if show_static:
            fft_format(self.state, sxsy=[0])
        if with_em:
            fft_format(self.state, kxky=[0, 1], sxsy=[1])
        if show_heating:
            fft_format(self.state, sxsy=[par.n_fields + 5])

    def loop(self) -> None:
        state = self.state
        par = state.par
        mom = state.mom_struct
        if mom is None:
            return

        i = self.internal_vars
        series = state.series
        geom = series.geom

        # Determine z range
        if i["n_levels"] == 0:
            zarr = list(range(par.nz0))
        else:
            zarr = [par.nz0 // 2]
        nz = len(zarr)

        # --- Electrostatic: -dPhi/dz ---
        if i["show_static"]:
            phi_sxsy = mom.sxsy.get((0, 0))
            if phi_sxsy is not None:
                phi = np.real(phi_sxsy)
                if i["n_levels"] > 0:
                    # Single z-plane derivative
                    z_arr = (
                        par.z
                        if par.z is not None
                        else np.linspace(-np.pi, np.pi, par.nz0)
                    )
                    zp1 = min(zarr[0] + 1, par.nz0 - 1)
                    zm1 = max(zarr[0] - 1, 0)
                    dz = z_arr[zp1] - z_arr[zm1]
                    if abs(dz) > 1e-30:
                        dPhi_dz = (phi[:, :, zp1] - phi[:, :, zm1]) / dz
                    else:
                        dPhi_dz = np.zeros((par.nx0, par.ny0))
                    static = -dPhi_dz
                    static = static[:, :, np.newaxis]
                else:
                    # Central differencing for all z
                    z_arr = (
                        par.z
                        if par.z is not None
                        else np.linspace(-np.pi, np.pi, par.nz0)
                    )
                    dPhi_dz = np.zeros((par.nx0, par.ny0, nz))
                    for iz in range(nz):
                        if iz == 0:
                            dz = z_arr[1] - z_arr[0]
                            dPhi_dz[:, :, iz] = (
                                (phi[:, :, 1] - phi[:, :, 0]) / dz
                                if abs(dz) > 1e-30
                                else 0.0
                            )
                        elif iz == nz - 1:
                            dz = z_arr[nz - 1] - z_arr[nz - 2]
                            dPhi_dz[:, :, iz] = (
                                (phi[:, :, nz - 1] - phi[:, :, nz - 2]) / dz
                                if abs(dz) > 1e-30
                                else 0.0
                            )
                        else:
                            dz = z_arr[iz + 1] - z_arr[iz - 1]
                            dPhi_dz[:, :, iz] = (
                                (phi[:, :, iz + 1] - phi[:, :, iz - 1]) / dz
                                if abs(dz) > 1e-30
                                else 0.0
                            )
                    static = -dPhi_dz

                i["static_steps"].append(static.copy())

        # --- Electromagnetic flutter: B_perp . E_perp ---
        if i["with_em"]:
            phi_kxky = mom.kxky.get((0, 0))
            apar_kxky = mom.kxky.get((0, 1))

            if phi_kxky is not None and apar_kxky is not None:
                ky_arr = (
                    series.ky
                    if series.ky is not None
                    else np.arange(par.nky0, dtype=float)
                )
                kx_arr = (
                    series.kx
                    if series.kx is not None
                    else np.arange(par.nkx0, dtype=float)
                )

                # Normalize A_par by B_0
                B0 = (
                    geom.Bfield[zarr]
                    if geom is not None and geom.Bfield is not None
                    else np.ones(nz)
                )
                B0_inv = 1.0 / np.where(np.abs(B0) > 1e-30, B0, 1.0)
                Apar_norm = apar_kxky[:, :, zarr] * B0_inv[np.newaxis, np.newaxis, :]

                # B_x = i*ky * A_par/B_0 (in kx,ky space)
                ky_3d = ky_arr[np.newaxis, : par.nky0, np.newaxis]
                B_x_kxky = 1j * ky_3d * Apar_norm

                # B_y = -i*kx * A_par/B_0
                if kx_arr.ndim > 1:
                    kx_1d = kx_arr[:, 0]
                else:
                    kx_1d = kx_arr
                kx_3d = kx_1d[: par.nkx0, np.newaxis, np.newaxis]
                B_y_kxky = -1j * kx_3d * Apar_norm

                # E_x = -i*kx * phi, E_y = -i*ky * phi
                phi_z = phi_kxky[:, :, zarr]
                E_x_kxky = -1j * kx_3d * phi_z
                E_y_kxky = -1j * ky_3d * phi_z

                # Transform to real space
                B_x = _kxky_to_sxsy(B_x_kxky, par)
                B_y = _kxky_to_sxsy(B_y_kxky, par)
                E_x = _kxky_to_sxsy(E_x_kxky, par)
                E_y = _kxky_to_sxsy(E_y_kxky, par)

                flutter = B_x * E_x + B_y * E_y
                i["flutter_steps"].append(flutter.copy())

            # Store A_par in real space for dA_par/dt
            apar_sxsy = mom.sxsy.get((0, 1))
            if apar_sxsy is not None:
                i["Apar_steps"].append(np.real(apar_sxsy[:, :, zarr]).copy())

        # --- j_par for heating ---
        if i["show_heating"]:
            j_par = np.zeros((par.nx0, par.ny0, nz))
            spec_select = state.spec_select or list(range(par.n_spec))
            for n in range(state.n_spec_sel):
                sp = spec_select[n] if n < len(spec_select) else n
                upar_data = mom.sxsy.get((n, par.n_fields + 5))
                if upar_data is not None and sp < len(state.species):
                    charge = state.species[sp].charge
                    dens = state.species[sp].dens
                    j_par += charge * dens * np.real(upar_data[:, :, zarr])
            i["jpar_steps"].append(j_par.copy())

        i["time_steps"].append(state.mom_time)

    def output(self) -> None:
        import matplotlib.pyplot as plt

        state = self.state
        par = state.par
        series = state.series
        i = self.internal_vars
        geom = series.geom

        n_steps = len(i["time_steps"])
        if n_steps < 1:
            print(f"{self.name}: no data collected")
            return

        time = np.array(i["time_steps"])
        nz = par.nz0 if i["n_levels"] == 0 else 1

        # Jacobian for z-weighted rms
        jac = (
            geom.jac_norm
            if geom is not None and geom.jac_norm is not None
            else np.ones(par.nz0)
        )
        if i["n_levels"] == 0:
            jac_z = jac[:nz]
        else:
            jac_z = np.ones(1)

        norm_fac = 1.0 / (par.nx0 * par.ny0 * nz)

        # Assemble E_par from components
        has_static = i["show_static"] and len(i["static_steps"]) == n_steps
        has_flutter = i["with_em"] and len(i["flutter_steps"]) == n_steps
        has_inductive = (
            i["with_em"] and len(i["Apar_steps"]) == n_steps and n_steps >= 2
        )

        # Compute rms traces
        def _rms_trace(field_steps: list[np.ndarray]) -> np.ndarray:
            rms = np.zeros(len(field_steps))
            for n, field in enumerate(field_steps):
                weighted = field**2 * jac_z[np.newaxis, np.newaxis, :nz] * norm_fac
                rms[n] = np.sqrt(np.sum(weighted))
            return rms

        # Build total E_par
        E_par_steps = [
            np.zeros_like(
                i["static_steps"][0] if has_static else np.zeros((par.nx0, par.ny0, nz))
            )
        ] * n_steps
        E_par_steps = [np.zeros((par.nx0, par.ny0, nz)) for _ in range(n_steps)]

        if has_static:
            for n in range(n_steps):
                E_par_steps[n] += i["static_steps"][n][:, :, :nz]

        if has_flutter:
            for n in range(n_steps):
                E_par_steps[n] += i["flutter_steps"][n][:, :, :nz]

        # Inductive: -dA_par/dt
        inductive_steps = None
        if has_inductive:
            inductive_steps = [np.zeros((par.nx0, par.ny0, nz)) for _ in range(n_steps)]
            for n in range(1, n_steps):
                dt = time[n] - time[n - 1]
                if abs(dt) > 1e-30:
                    inductive_steps[n] = (
                        -(
                            i["Apar_steps"][n][:, :, :nz]
                            - i["Apar_steps"][n - 1][:, :, :nz]
                        )
                        / dt
                    )
            # First step: copy from second
            if n_steps > 1:
                inductive_steps[0] = inductive_steps[1].copy()

            for n in range(n_steps):
                E_par_steps[n] += inductive_steps[n]

        # Compute rms time traces
        epar_rms = _rms_trace(E_par_steps)
        static_rms = _rms_trace(i["static_steps"]) if has_static else np.zeros(n_steps)
        flutter_rms = (
            _rms_trace(i["flutter_steps"]) if has_flutter else np.zeros(n_steps)
        )
        inductive_rms = (
            _rms_trace(inductive_steps)
            if inductive_steps is not None
            else np.zeros(n_steps)
        )

        # Time averages
        epar_avg = float(np.mean(epar_rms)) if n_steps > 0 else 0.0
        static_avg = float(np.mean(static_rms)) if has_static else 0.0
        flutter_avg = float(np.mean(flutter_rms)) if has_flutter else 0.0
        inductive_avg = (
            float(np.mean(inductive_rms)) if inductive_steps is not None else 0.0
        )

        print(f"{self.name}: <E_par,total^2>^(1/2) = {rm0es(epar_avg, prec=4)}")
        print(f"{self.name}: <E_par,static^2>^(1/2) = {rm0es(static_avg, prec=4)}")
        print(f"{self.name}: <E_par,flutter^2>^(1/2) = {rm0es(flutter_avg, prec=4)}")
        print(
            f"{self.name}: <E_par,inductive^2>^(1/2) = {rm0es(inductive_avg, prec=4)}"
        )

        time_label = get_var_string(state, 0, time=True, units=True)

        # Heating
        has_heating = i["show_heating"] and len(i["jpar_steps"]) == n_steps
        heating_rms: np.ndarray = np.zeros(n_steps)
        heating_avg: float = 0.0
        if has_heating:
            heating_steps = [
                i["jpar_steps"][n] * E_par_steps[n][:, :, :nz] for n in range(n_steps)
            ]
            heating_rms = _rms_trace(heating_steps)
            heating_avg = float(np.mean(heating_rms))
            print(
                f"{self.name}: <(j_par E_par)^2>^(1/2) = {rm0es(heating_avg, prec=4)}"
            )

        # --- Plot ---
        n_panels = 1 + (1 if has_heating else 0)
        fig, axes = plt.subplots(n_panels, 1, figsize=(10, 5 * n_panels))
        if n_panels == 1:
            axes = [axes]

        ax = axes[0]
        ymax = max(
            float(np.max(epar_rms)) if len(epar_rms) > 0 else 0.0,
            float(np.max(static_rms)) if has_static else 0.0,
            float(np.max(flutter_rms)) if has_flutter else 0.0,
            float(np.max(inductive_rms)) if inductive_steps is not None else 0.0,
        )

        ax.plot(time, epar_rms, "C0", label="total")
        ax.axhline(epar_avg, color="C0", linestyle="--", alpha=0.5)
        if has_static:
            ax.plot(time, static_rms, "C1", label="static")
            ax.axhline(static_avg, color="C1", linestyle="--", alpha=0.5)
        if has_flutter:
            ax.plot(time, flutter_rms, "C2", label="flutter")
            ax.axhline(flutter_avg, color="C2", linestyle="--", alpha=0.5)
        if inductive_steps is not None:
            ax.plot(time, inductive_rms, "C3", label="inductive")
            ax.axhline(inductive_avg, color="C3", linestyle="--", alpha=0.5)
        ax.set_xlabel(time_label)
        ax.set_ylabel(r"$E_\parallel$")
        ax.set_ylim(0, ymax * 1.1 if ymax > 0 else 1)
        ax.set_title(r"$E_\parallel$ components (rms)")
        ax.legend(fontsize="small")

        if has_heating:
            ax_h = axes[1]
            ax_h.plot(time, heating_rms, "C0")
            ax_h.axhline(heating_avg, color="C0", linestyle="--", alpha=0.5)
            ax_h.set_xlabel(time_label)
            ax_h.set_ylabel(r"$j_\parallel E_\parallel$")
            ax_h.set_title(r"$j_\parallel E_\parallel$ heating (rms)")

        fig.tight_layout()

        # Data output
        cols = [time, epar_rms]
        headers = ["t", "E_par_total"]
        if has_static:
            cols.append(static_rms)
            headers.append("E_par_static")
        if has_flutter:
            cols.append(flutter_rms)
            headers.append("E_par_flutter")
        if inductive_steps is not None:
            cols.append(inductive_rms)
            headers.append("E_par_inductive")
        if has_heating:
            cols.append(heating_rms)
            headers.append("j_par_E_par")

        write_dat(
            state,
            self.name,
            np.column_stack(cols),
            header=headers,
            comment_lines=[
                f"<E_par_total> = {rm0es(epar_avg, prec=4)}",
                f"<E_par_static> = {rm0es(static_avg, prec=4)}",
                f"<E_par_flutter> = {rm0es(flutter_avg, prec=4)}",
                f"<E_par_inductive> = {rm0es(inductive_avg, prec=4)}",
            ],
        )

        save_all_figures(state, fig, self.name)


def _kxky_to_sxsy(
    data_kxky: np.ndarray,
    par: Any,
) -> np.ndarray:
    """Transform (kx, ky, z) complex data to real-space (x, y, z).

    Handles the ky mirroring for negative frequencies and returns a real-valued array.
    """
    nkx = data_kxky.shape[0]
    nky = data_kxky.shape[1]
    nz = data_kxky.shape[2]
    ny0 = par.ny0

    # Build full ky array with negative frequencies
    temp = np.zeros((nkx, ny0, nz), dtype=complex)
    temp[:, :nky, :] = data_kxky
    # Nyquist mode
    if ny0 > nky:
        temp[:, nky, :] = 0.0
    # Negative ky from conjugate symmetry
    for y in range(1, nky):
        if ny0 - y < ny0:
            temp[:, ny0 - y, :] = np.conj(data_kxky[:, y, :])

    # 2D inverse FFT along kx and ky
    sxky = np.fft.ifft(temp, axis=0) * nkx
    result = np.fft.ifft(sxky, axis=1) * ny0

    return np.real(result[: par.nx0, : par.ny0, :])
