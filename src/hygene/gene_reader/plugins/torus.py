"""Toroidal representation diagnostic plugin.

Transpiled from IDL prog/torus.pro.

Transforms data from the field-aligned coordinate grid onto the torus and produces
toroidal visualizations at specified phi cuts.
"""

from __future__ import annotations

from hygene.gene_reader.plugins.base import (
    DiagInfo,
    DiagnosticPlugin,
    DiagType,
    ExternalVar,
)


class TorusPlugin(DiagnosticPlugin):
    """Toroidal representation of simulation data.

    Transforms field/moment data from the field-aligned grid onto the torus geometry,
    producing visualizations at specified toroidal angle cuts.
    """

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.MOM_UNI,
            title="Toroidal representation",
            help_text=("Transforms data from the field aligned grid onto the torus"),
            ext_vars=[
                ExternalVar(
                    "mode",
                    "display mode; default: 0",
                    "0",
                ),
                ExternalVar(
                    "var",
                    "variable index to display; default: 0 (phi)",
                    "0",
                ),
                ExternalVar(
                    "phi_cut",
                    "toroidal angle for the cut; default: 0",
                    "0",
                ),
                ExternalVar(
                    "res",
                    "resolution enhancement factor; default: 0 (auto)",
                    "0",
                ),
                ExternalVar(
                    "ps2png",
                    "convert PS output to PNG; default: 1",
                    "1",
                ),
            ],
        )

    def init(self) -> None:
        print("torus: not yet fully implemented")

    def loop(self) -> None:
        print("torus: not yet fully implemented")

    def output(self) -> None:
        print("torus: not yet fully implemented")
