"""Show scan data diagnostic plugin.

Transpiled from IDL prog/showscan.pro.

Displays scan parameter values and growth rates.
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


class ShowscanPlugin(DiagnosticPlugin):
    """Show scan data diagnostic.

    Reads and displays scan parameter values and the associated growth rates from the
    scanlog. Supports selection of specific variables and modes for plotting.
    """

    def __init__(self, state: DiagState) -> None:
        super().__init__(state)

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.SCAN,
            title="Show scan data",
            help_text="Displays scan parameter values and growth rates",
            ext_vars=[
                ExternalVar(
                    "vars",
                    "scan variables to display (0: all)",
                    "0",
                ),
                ExternalVar(
                    "mode",
                    "eigenvalue mode index (0: dominant)",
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
        """Read scan data and plot selected quantities."""
        from hygene.gene_reader.lib.scan_lib import scan_plot

        state = self.state
        scanlog = state.scanlog

        if not isinstance(scanlog, ScanLog):
            print(f"{self.name}: no scanlog data available")
            return

        int(self.ext_vars.get("vars", 0))
        mode = int(self.ext_vars.get("mode", 0))

        eigenfield = scanlog.eigenfield
        if eigenfield is None or eigenfield.size == 0:
            print(f"{self.name}: no eigenfield data in scanlog")
            return

        title = "Scan data overview"

        scan_plot(
            state,
            self.name,
            title,
            eigenfield,
            scanlog,
            eigenvalues="*" if mode == 0 else str(mode),
            outset=2,
        )
