"""Nrg scan diagnostic plugin.

Transpiled from IDL prog/nrgscan.pro (~176 lines).

Plots the structure of a chosen nrg column over scan parameters. Uses the scanlog
infrastructure to map scan runs to nrg values and produces 1D or 2D plots via scan_plot.
"""

from __future__ import annotations

import numpy as np
from hygene.gene_reader.core.state import DiagState
from hygene.gene_reader.io.scanlog_reader import ScanLog
from hygene.gene_reader.lib.nrg_lib import get_nrg_string
from hygene.gene_reader.plugins.base import (
    DiagInfo,
    DiagnosticPlugin,
    DiagType,
    ExternalVar,
)


class NrgscanPlugin(DiagnosticPlugin):
    """Nrg scan diagnostic.

    Plots nrg quantities (particle flux, heat flux, etc.) as a function of scan
    parameters. Builds a multi-dimensional nrg field indexed by scan dimensions and
    plots via scan_plot.
    """

    def __init__(self, state: DiagState) -> None:
        super().__init__(state)

    @classmethod
    def info(cls) -> DiagInfo:
        return DiagInfo(
            diag_type=DiagType.SCAN,
            title="nrg scan diagnostic",
            help_text=(
                "Plots the structure of the chosen column of the nrg "
                "over the specified parameters. Columns 0-7: "
                "n, upar, Tpar, Tperp, Gamma_es, Gamma_em, Q_es, Q_em. "
                "Column 8: <|phi|^2>, column 9: phi*n."
            ),
            ext_vars=[
                ExternalVar(
                    "column",
                    "nrg column number to plot (default: 4)",
                    "4",
                ),
                ExternalVar(
                    "norm_column",
                    "nrg column for normalization (default: 0, none)",
                    "0",
                ),
                ExternalVar(
                    "eigenvalues",
                    "eigenvalue index or * for all",
                    "*",
                ),
            ],
        )

    def _build_ext_vars_from_scanlog(self) -> list[ExternalVar]:
        """Build ext_vars from scanlog dimensions (like growthrates)."""
        scanlog = self.state.scanlog
        if not isinstance(scanlog, ScanLog):
            return []

        ext_vars = []
        for dim in range(1, len(scanlog.dimarr)):
            dim_name = scanlog.dimarr[dim]
            int(scanlog.dsize[dim])
            ext_vars.append(
                ExternalVar(
                    name=dim_name,
                    label=dim_name,
                    default="*",
                )
            )
        return ext_vars

    def init(self) -> None:
        scanlog = self.state.scanlog
        if not isinstance(scanlog, ScanLog):
            print(f"Skipping {self.name}: no scanlog data")
            self.selected = False
            return

        # Build full ext_vars from scanlog
        full_evs = self._build_ext_vars_from_scanlog()
        for ev in full_evs:
            if ev.name not in self.ext_vars:
                self.ext_vars[ev.name] = ev.value

        nrgpar = int(self.ext_vars.get("column", 4)) % 8
        nrgnormpar = int(self.ext_vars.get("norm_column", 0)) % 10
        eigenvalues = str(self.ext_vars.get("eigenvalues", "*"))

        # Parse scan parameter selections
        plotparA = []
        for dim in range(1, len(scanlog.dimarr)):
            dim_name = scanlog.dimarr[dim]
            val = str(self.ext_vars.get(dim_name, "*"))
            plotparA.append(val)

        # Build nrg field array matching scanlog dimensions
        nrgfield = np.zeros(scanlog.dsize)

        self.internal_vars.update(
            {
                "nrgpar": nrgpar,
                "nrgnormpar": nrgnormpar,
                "eigenvalues": eigenvalues,
                "plotparA": plotparA,
                "nrgfield": nrgfield,
            }
        )

        # Request nrg data in the scan loop
        self.state.series.request_nrg = True

    def loop(self) -> None:
        """Process one scan run.

        In the full implementation, this reads the nrg value for the current scan run
        and stores it in the nrgfield array. Currently, the per-run nrg reading in the
        scan loop is not yet implemented, so this is called once for bookkeeping.
        """
        pass

    def output(self) -> None:
        """Produce nrg scan plots.

        Calls scan_plot with the nrgfield constructed during the loop. Since per-run nrg
        reading is not yet in the scan loop, this falls back to plotting the eigenfield
        from the scanlog with nrg column labels.
        """
        from hygene.gene_reader.lib.scan_lib import scan_plot

        state = self.state
        scanlog = state.scanlog

        if not isinstance(scanlog, ScanLog):
            print(f"{self.name}: no scanlog data available")
            return

        i = self.internal_vars
        nrgpar = i["nrgpar"]
        nrgnormpar = i["nrgnormpar"]
        nrgfield = i["nrgfield"]

        # Build title
        nrg_labels = [get_nrg_string(state, j, fancy=True) for j in range(8)]
        if nrgpar < len(nrg_labels):
            title = f"({nrg_labels[nrgpar]}) / ({nrg_labels[min(nrgnormpar, 7)]})"
        else:
            title = f"nrg col {nrgpar}"

        # If nrgfield is all zeros (loop didn't populate it),
        # fall back to eigenfield with a warning
        if np.all(nrgfield == 0):
            print(f"{self.name}: per-run nrg reading not yet implemented in scan loop")
            print(f"{self.name}: plotting eigenfield growth rates instead")
            data = scanlog.eigenfield
        else:
            data = nrgfield

        scan_plot(
            state,
            self.name,
            title,
            data,
            scanlog,
            plotparA=i.get("plotparA"),
            eigenvalues=i.get("eigenvalues", "*"),
            outset=2,
        )
