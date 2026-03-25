"""Extended diagnostics loop library.

Transpiled from IDL extended_lib.pro.

The extended loop is minimal -- it simply calls the plugin loop stage once and sets
step_count = 1. Each extended diagnostic (svd_quasilinear, svd_time) reads its own data
files directly from within its loop() method.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from hygene.gene_reader.core.state import DiagState
    from hygene.gene_reader.plugins.base import DiagnosticPlugin


def extended_loop(
    state: DiagState,
    plugins: list[DiagnosticPlugin],
) -> None:
    """Extended diagnostics loop.

    Mirrors IDL extended_loop.  The extended plugins handle their own file I/O, so the
    loop merely invokes the plugin loop stage once.
    """
    from hygene.gene_reader.lib.data_loop import call_diags

    state.series.step_count = 1
    call_diags(plugins, "loop")
