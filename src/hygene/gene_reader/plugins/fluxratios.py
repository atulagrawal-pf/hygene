"""Flux ratios diagnostic plugin.

Transpiled from IDL prog/fluxratios.pro.

Plots ratios of different nrg fluxes across scan parameters.
This is a scan-type diagnostic: init/loop are no-ops and all
data is read from the scanlog in the output stage.
"""

from __future__ import annotations

from hygene.gene_reader.core.state import DiagState
from hygene.gene_reader.io.scanlog_reader import ScanLog
from hygene.gene_reader.plugins.base import (
    DiagInfo,
    DiagnosticPlugin,
    DiagType,
    ExternalVar,
)


class FluxratiosPlugin(DiagnosticPlugin):
    """Flux ratios diagnostic.

    Computes and plots ratios of different nrg flux quantities (e.g. Q_em/Q_es,
    Gamma_em/Gamma_es) as a function of scan parameters. All data comes from the scanlog
    nrg fields.
    """

    def __init__(self, state: DiagState) -> None:
        super().__init__(state)

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.SCAN,
            title="Flux ratios",
            help_text=("Plots ratios of different nrg fluxes across scan parameters"),
            ext_vars=[
                ExternalVar(
                    "nrgind",
                    "nrg column index for ratio numerator",
                    "0",
                ),
                ExternalVar(
                    "mode",
                    "ratio mode (0: auto selection)",
                    "0",
                ),
            ],
        )

    def init(self) -> None:
        """Initialize -- scan diagnostics read data in output."""
        pass

    def loop(self) -> None:
        """No per-step processing for scan diagnostics."""
        pass

    def output(self) -> None:
        """Read scan data, compute flux ratios, and plot."""
        from hygene.gene_reader.lib.scan_lib import scan_plot

        state = self.state
        scanlog = state.scanlog

        if not isinstance(scanlog, ScanLog):
            print(f"{self.name}: no scanlog data available")
            return

        nrgind = int(self.ext_vars.get("nrgind", 0))
        mode = int(self.ext_vars.get("mode", 0))

        # Compute flux ratios from eigenfield
        eigenfield = scanlog.eigenfield
        if eigenfield is None or eigenfield.size == 0:
            print(f"{self.name}: no eigenfield data in scanlog")
            return

        title = f"Flux ratios (nrgind={nrgind}, mode={mode})"

        scan_plot(
            state,
            self.name,
            title,
            eigenfield,
            scanlog,
            eigenvalues="*",
            outset=2,
        )
