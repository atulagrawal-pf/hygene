"""Transport model scan diagnostic plugin.

Transpiled from IDL prog/transmodscan.pro.

Quasilinear transport model analysis of scan data.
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


class TransmodscanPlugin(DiagnosticPlugin):
    """Transport model scan diagnostic.

    Computes quasilinear transport model quantities from scan data and plots transport
    ratios across scan parameters. Supports different quasilinear kernel formulations.
    """

    def __init__(self, state: DiagState) -> None:
        super().__init__(state)

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.SCAN,
            title="Transport model scan",
            help_text=("Quasilinear transport model analysis of scan data"),
            ext_vars=[
                ExternalVar(
                    "nrgind",
                    "nrg column index for transport quantity",
                    "0",
                ),
                ExternalVar(
                    "qlkernel",
                    "quasilinear kernel type (0: default)",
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
        """Compute quasilinear kernel and plot transport ratios."""
        from hygene.gene_reader.lib.scan_lib import scan_plot

        state = self.state
        scanlog = state.scanlog

        if not isinstance(scanlog, ScanLog):
            print(f"{self.name}: no scanlog data available")
            return

        nrgind = int(self.ext_vars.get("nrgind", 0))
        qlkernel = int(self.ext_vars.get("qlkernel", 0))

        eigenfield = scanlog.eigenfield
        if eigenfield is None or eigenfield.size == 0:
            print(f"{self.name}: no eigenfield data in scanlog")
            return

        title = f"QL transport model (nrgind={nrgind}, kernel={qlkernel})"

        scan_plot(
            state,
            self.name,
            title,
            eigenfield,
            scanlog,
            eigenvalues="*",
            outset=2,
        )
