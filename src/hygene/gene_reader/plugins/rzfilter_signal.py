"""RZ Gaussian filter diagnostic plugin.

Transpiled from IDL prog/rzfilter_signal.pro.

Applies Gaussian spot filters in the RZ plane to simulation data for synthetic
diagnostic applications. Each spot is centered at a user-specified (R, Z) position with
configurable width.
"""

from __future__ import annotations

from hygene.gene_reader.plugins.base import (
    DiagInfo,
    DiagnosticPlugin,
    DiagType,
    ExternalVar,
)


class RzfilterSignalPlugin(DiagnosticPlugin):
    """RZ Gaussian filter for synthetic diagnostics.

    Applies Gaussian-weighted spatial filters at specified (R, Z) positions to produce
    synthetic diagnostic signals from the simulation data.
    """

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.MOM_NL,
            title="RZ Gaussian filter",
            help_text=("Apply Gaussian spots to RZ data (for synthetic diagnostics)"),
            ext_vars=[
                ExternalVar(
                    "var",
                    "variable index to filter; default: 0 (phi)",
                    "0",
                ),
                ExternalVar(
                    "rpos",
                    "R position of the Gaussian spot center; default: 0",
                    "0",
                ),
                ExternalVar(
                    "zpos",
                    "Z position of the Gaussian spot center; default: 0",
                    "0",
                ),
                ExternalVar(
                    "res",
                    "resolution enhancement factor; default: 0 (auto)",
                    "0",
                ),
                ExternalVar(
                    "tintrp",
                    "time interpolation factor; default: 5",
                    "5",
                ),
            ],
        )

    def init(self) -> None:
        print("rzfilter_signal: not yet fully implemented")

    def loop(self) -> None:
        print("rzfilter_signal: not yet fully implemented")

    def output(self) -> None:
        print("rzfilter_signal: not yet fully implemented")
