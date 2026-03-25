"""Growth rates / Frequency diagnostic plugin.

Transpiled from IDL prog/growthrates.pro (82 lines).

Plots eigenvalue growth rates (gamma) and frequencies (omega) from GENE parameter scans.
This is a scan-type diagnostic with an empty loop stage -- all data comes from the
scan.log file parsed by the scanlog reader, and plotting is handled by scan_plot in
scan_lib.
"""

from __future__ import annotations

from hygene.gene_reader.core.state import DiagState
from hygene.gene_reader.io.scanlog_reader import ScanLog
from hygene.gene_reader.lib.tools import rm0es
from hygene.gene_reader.plugins.base import (
    DiagInfo,
    DiagnosticPlugin,
    DiagType,
    ExternalVar,
)


class GrowthRatesPlugin(DiagnosticPlugin):
    """Growth rates / Frequency diagnostic.

    Plots growth rates and frequencies from scan.log eigenvalue data vs chosen scan
    parameters. Supports multi-mode eigenvalue selection.
    """

    def __init__(self, state: DiagState) -> None:
        super().__init__(state)

    @classmethod
    def info(cls) -> DiagInfo:
        """Return diagnostic metadata.

        Transpiled from IDL growthrates_info.

        The ext_vars are dynamically populated from the scanlog when available. The
        first ext_var is always 'eigenvalues' for mode selection; the rest are scan
        parameter dimension selections.
        """
        return DiagInfo(
            diag_type=DiagType.SCAN,
            title="Growth rates / Freq.",
            help_text="plots out the growth rates over chosen scanparams",
            ext_vars=[
                ExternalVar(
                    name="eigenvalues",
                    label="eigenvalues",
                    default="*",
                ),
            ],
        )

    def _build_ext_vars_from_scanlog(self) -> list[ExternalVar]:
        """Build extended variable list from loaded scanlog dimensions.

        In IDL, growthrates_info reads ext_vars from the scanlog. Since the scanlog may
        not be loaded at info() time (class method), we build the full ext_vars list at
        init() time when state is available.
        """
        scanlog = self.state.scanlog
        if not isinstance(scanlog, ScanLog):
            return []

        ext_vars = []
        n_dims = len(scanlog.dimarr)

        # First entry: eigenvalue selection
        n_ev = int(scanlog.dsize[0])
        f"eigenvalue index 0..{n_ev - 1} or range 0:{n_ev - 1} or * for all"
        ext_vars.append(
            ExternalVar(
                name="eigenvalues",
                label="eigenvalues",
                default="*",
            )
        )

        # Remaining entries: one per scan dimension
        for dim in range(1, n_dims):
            dim_name = scanlog.dimarr[dim]
            dim_size = int(scanlog.dsize[dim])
            dim_start = scanlog.axxis[dim - 1, 0] if dim_size > 0 else 0.0
            dim_end = float(scanlog.rd[dim - 1]) if dim - 1 < len(scanlog.rd) else 0.0
            (
                f"index 0..{dim_size - 1} "
                f"({rm0es(dim_start)}..{rm0es(dim_end)}) or * for all"
            )
            ext_vars.append(
                ExternalVar(
                    name=dim_name,
                    label=dim_name,
                    default="*",
                )
            )

        return ext_vars

    def init(self) -> None:
        """Initialize the diagnostic.

        Transpiled from IDL growthrates_init.

        Parses the eigenvalue selection and scan parameter selections from the external
        variables.
        """
        # Build full ext_vars from scanlog if available
        scanlog = self.state.scanlog
        if isinstance(scanlog, ScanLog):
            full_evs = self._build_ext_vars_from_scanlog()
            for ev in full_evs:
                if ev.name not in self.ext_vars:
                    self.ext_vars[ev.name] = ev.value

        # Parse eigenvalue selection
        eigenvalues = str(self.ext_vars.get("eigenvalues", "*"))
        self.internal_vars["eigenvalues"] = eigenvalues

        # Parse scan parameter selections (plotparA)
        plotparA = []
        if isinstance(scanlog, ScanLog):
            for dim in range(1, len(scanlog.dimarr)):
                dim_name = scanlog.dimarr[dim]
                val = str(self.ext_vars.get(dim_name, "*"))
                plotparA.append(val)
        self.internal_vars["plotparA"] = plotparA

        # reimabs='' means plot both gamma and omega
        self.internal_vars["reimabs"] = ""

    def loop(self) -> None:
        """Process one time step -- empty for scan diagnostics.

        Transpiled from IDL growthrates_loop (empty procedure).
        """
        pass

    def output(self) -> None:
        """Produce growth rate / frequency plots.

        Transpiled from IDL growthrates_output. Calls scan_plot with the eigenfield from
        the scanlog.
        """
        from hygene.gene_reader.lib.scan_lib import scan_plot

        scanlog = self.state.scanlog
        if not isinstance(scanlog, ScanLog):
            print("growthrates: no scanlog data available")
            return

        print("growthrates_output")

        scan_plot(
            self.state,
            self.name,
            " growth rate / frequency",
            scanlog.eigenfield,
            scanlog,
            reimabs=self.internal_vars.get("reimabs", ""),
            plotparA=self.internal_vars.get("plotparA"),
            eigenvalues=self.internal_vars.get("eigenvalues", "*"),
            outset=2,
        )
