"""Magnetic field line tracing diagnostic plugin.

Transpiled from IDL prog/magfline.pro.

Computes Poincare sections of perturbed magnetic field lines from electromagnetic
simulation data. Requires n_fields > 1 (electromagnetic runs).
"""

from __future__ import annotations

from hygene.gene_reader.plugins.base import (
    DiagInfo,
    DiagnosticPlugin,
    DiagType,
    ExternalVar,
)


class MagflinePlugin(DiagnosticPlugin):
    """Magnetic field line tracing via Poincare sections.

    Traces perturbed magnetic field lines through the simulation domain and plots
    Poincare sections at specified toroidal positions. Requires electromagnetic runs
    (n_fields > 1).
    """

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.MOM_NL,
            title="Magnetic field lines",
            help_text=("Computes Poincare sections of perturbed magnetic field lines"),
            ext_vars=[
                ExternalVar(
                    "n_lin",
                    "number of field lines [n_start, n_turns]; default: [1,1]",
                    "[1,1]",
                ),
                ExternalVar(
                    "n_pol",
                    "number of poloidal steps per turn; default: 100",
                    "100",
                ),
                ExternalVar(
                    "kyarr",
                    "ky modes to include; default: -1 (all)",
                    "-1",
                ),
                ExternalVar(
                    "plot_mode",
                    "plot mode (0: line, 1: points); default: 1",
                    "1",
                ),
                ExternalVar(
                    "res",
                    "resolution enhancement factor; default: 0 (auto)",
                    "0",
                ),
            ],
        )

    def init(self) -> None:
        par = self.state.par

        if par.n_fields <= 1:
            print(f"{self.name}: requires electromagnetic runs (n_fields > 1)")
            self.selected = False
            return

        print("magfline: not yet fully implemented")

    def loop(self) -> None:
        print("magfline: not yet fully implemented")

    def output(self) -> None:
        print("magfline: not yet fully implemented")
