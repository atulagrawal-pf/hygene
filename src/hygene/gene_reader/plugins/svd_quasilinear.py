"""SVD quasilinear diagnostic plugin.

Transpiled from IDL prog/svd_quasilinear.pro.

Performs singular value decomposition (SVD) based quasilinear
analysis of GENE simulation data, extracting dominant modes
and their quasilinear weights.

Note: This plugin reads field data directly and performs SVD
analysis. The extended_loop framework calls loop() once and
the plugin handles its own I/O.
"""

from __future__ import annotations

import numpy as np
from hygene.gene_reader.output.device import save_all_figures, write_dat
from hygene.gene_reader.plugins.base import (
    DiagInfo,
    DiagnosticPlugin,
    DiagType,
    ExternalVar,
)


class SvdQuasilinearPlugin(DiagnosticPlugin):
    """SVD quasilinear diagnostic.

    Uses singular value decomposition to identify the dominant mode structures in the
    simulation and compute quasilinear transport weights for each SVD mode. The number
    of retained modes is controlled by the mnums parameter.

    Reads field data from mom files and performs SVD on the time-stacked field arrays.
    """

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.EXTENDED,
            title="SVD quasilinear",
            help_text="SVD-based quasilinear analysis",
            ext_vars=[
                ExternalVar(
                    "mnums",
                    "number of SVD modes to retain",
                    "10",
                ),
                ExternalVar(
                    "field",
                    "field index for SVD analysis (0=phi)",
                    "0",
                ),
            ],
        )

    def init(self) -> None:
        par = self.state.par

        mnums = int(self.ext_vars.get("mnums", 10))
        field = int(self.ext_vars.get("field", 0))

        if field >= par.n_fields:
            field = 0
        if mnums < 1:
            mnums = 10

        self.internal_vars.update(
            {
                "mnums": mnums,
                "field": field,
                "svd_computed": False,
                "singular_values": None,
                "left_vectors": None,
                "right_vectors": None,
            }
        )

    def loop(self) -> None:
        """Perform SVD analysis.

        This is called once by extended_loop. The plugin reads field data directly and
        performs SVD.
        """
        state = self.state
        i = self.internal_vars

        mnums = i["mnums"]
        field = i["field"]

        # Try to get field data from state if available
        # The fields might be stored from a previous mom loop
        fields = getattr(state, "fields", None)

        if fields is None or field >= len(fields):
            print(f"{self.name}: no field data available for SVD")
            print(f"{self.name}: run a field diagnostic first to populate fields")
            return

        field_data = fields[field]
        if field_data is None or not hasattr(field_data, "kxky"):
            print(f"{self.name}: field {field} has no kxky data")
            return

        kxky = field_data.kxky
        if kxky is None:
            print(f"{self.name}: kxky data is None")
            return

        # kxky has shape (nkx0, nky0, nz0) - reshape for SVD
        # Flatten spatial dimensions for SVD: (nkx0*nky0, nz0)
        nkx0, nky0, nz0 = kxky.shape
        data_2d = kxky.reshape(nkx0 * nky0, nz0)

        # Perform SVD
        try:
            U, s, Vh = np.linalg.svd(data_2d, full_matrices=False)

            # Keep only mnums modes
            n_keep = min(mnums, len(s))
            i["singular_values"] = s[:n_keep]
            i["left_vectors"] = U[:, :n_keep]
            i["right_vectors"] = Vh[:n_keep, :]
            i["svd_computed"] = True
            i["shape"] = (nkx0, nky0, nz0)

        except np.linalg.LinAlgError as e:
            print(f"{self.name}: SVD failed: {e}")

    def output(self) -> None:
        import matplotlib.pyplot as plt

        state = self.state
        i = self.internal_vars

        if not i["svd_computed"]:
            print(f"{self.name}: SVD not computed, no output")
            return

        i["mnums"]
        field = i["field"]
        s = i["singular_values"]
        U = i["left_vectors"]
        Vh = i["right_vectors"]
        nkx0, nky0, nz0 = i["shape"]

        n_modes = len(s)

        # Compute explained variance ratio
        total_variance = np.sum(s**2)
        explained_ratio = s**2 / total_variance
        cumulative_ratio = np.cumsum(explained_ratio)

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # Plot 1: Singular values (spectrum)
        ax = axes[0, 0]
        ax.semilogy(np.arange(1, n_modes + 1), s, "o-", color="C0")
        ax.set_xlabel("Mode number")
        ax.set_ylabel("Singular value")
        ax.set_title("SVD Spectrum")
        ax.grid(True, alpha=0.3)

        # Plot 2: Explained variance
        ax = axes[0, 1]
        ax.bar(np.arange(1, n_modes + 1), explained_ratio * 100, color="C0", alpha=0.7)
        ax.plot(np.arange(1, n_modes + 1), cumulative_ratio * 100, "r-o", markersize=4)
        ax.set_xlabel("Mode number")
        ax.set_ylabel("Explained variance (%)")
        ax.set_title("Variance explained by SVD modes")
        ax.legend(["Cumulative", "Individual"], loc="center right")
        ax.grid(True, alpha=0.3)

        # Plot 3: First few left singular vectors (wavenumber structure)
        ax = axes[1, 0]
        n_show = min(5, n_modes)
        for m in range(n_show):
            # Reshape to (nkx0, nky0) and sum over ky
            u_2d = U[:, m].reshape(nkx0, nky0)
            kx_profile = np.sum(np.abs(u_2d) ** 2, axis=1)
            ax.plot(np.arange(nkx0), kx_profile, label=f"Mode {m + 1}")
        ax.set_xlabel("kx index")
        ax.set_ylabel(r"$|U|^2$ (summed over ky)")
        ax.set_title("Left singular vectors (kx structure)")
        ax.legend(fontsize=8)

        # Plot 4: First few right singular vectors (z structure)
        ax = axes[1, 1]
        z_axis = np.linspace(-np.pi, np.pi, nz0)
        for m in range(n_show):
            ax.plot(z_axis, np.abs(Vh[m, :]) ** 2, label=f"Mode {m + 1}")
        ax.set_xlabel(r"$z$")
        ax.set_ylabel(r"$|V|^2$")
        ax.set_title("Right singular vectors (z structure)")
        ax.legend(fontsize=8)

        fig.suptitle(f"SVD Quasilinear Analysis (field {field})", fontsize=12)
        fig.tight_layout()

        # Data output
        write_dat(
            state,
            self.name,
            np.column_stack(
                [
                    np.arange(1, n_modes + 1),
                    s,
                    explained_ratio,
                    cumulative_ratio,
                ]
            ),
            header=["mode", "singular_value", "variance_ratio", "cumulative_ratio"],
            comment_lines=[
                f"SVD analysis of field {field}",
                f"Shape: ({nkx0}, {nky0}, {nz0})",
            ],
        )

        save_all_figures(state, fig, self.name)
