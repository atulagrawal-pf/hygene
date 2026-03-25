"""Base classes for GENE diagnostic plugins.

Transpiled from IDL diag_struct.pro. Each diagnostic plugin is a subclass
of DiagnosticPlugin that implements the four lifecycle stages:
info, init, loop, output.

IDL pattern:
    PRO timetrace_info   -> DiagnosticPlugin.info()   (class method)
    PRO timetrace_init   -> DiagnosticPlugin.init()
    PRO timetrace_loop   -> DiagnosticPlugin.loop()
    PRO timetrace_output -> DiagnosticPlugin.output()
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from hygene.gene_reader.core.state import DiagState


class DiagType(Enum):
    """Diagnostic type, determines which data loop drives this plugin.

    Maps to IDL diag_info.type strings.
    """

    MOM_LIN = "mom_lin"  # Linear momentum/field diagnostics
    MOM_NL = "mom_nl"  # Nonlinear momentum/field diagnostics
    MOM_UNI = "mom_uni"  # Works for both linear and nonlinear
    NRG = "nrg"  # Energy (nrg file) diagnostics
    SCAN = "scan"  # Parameter scan diagnostics
    ENERGY = "energy"  # Energy balance diagnostics
    VSP = "vsp"  # Velocity space diagnostics
    SRCMOM = "srcmom"  # Source moment diagnostics
    NLT = "nlt"  # Nonlinear transfer diagnostics
    CHPT = "chpt"  # Checkpoint diagnostics
    TRIPLET = "triplet"  # Triplet diagnostics
    EXTENDED = "extended"  # Extended diagnostics
    MOM_GLOBAL = "mom_global"  # Global momentum diagnostics


@dataclass
class ExternalVar:
    """An external variable (user-configurable parameter) for a diagnostic.

    In IDL these are the ext_vars entries shown in the GUI table:
    ext_vars = [['name', 'label', 'default'], ...]
    """

    name: str
    label: str
    default: str
    value: Any = None

    def __post_init__(self) -> None:
        if self.value is None:
            self.value = _convert_table_entry(self.default)


@dataclass
class DiagInfo:
    """Diagnostic metadata returned by the info() class method.

    Maps to the IDL diag_info structure returned by <name>_info().
    """

    diag_type: DiagType
    title: str
    help_text: str
    ext_vars: list[ExternalVar] = field(default_factory=list)


class DiagnosticPlugin(ABC):
    """Abstract base class for all GENE diagnostics.

    Lifecycle:
        1. info() - Return metadata (type, title, help, ext_vars)
        2. init() - Called once before the data loop
        3. loop() - Called for each time step in the data loop
        4. output() - Called once after the data loop completes

    Each plugin receives the full DiagState and its own internal_vars dict
    for storing intermediate results between loop iterations.
    """

    def __init__(self, state: DiagState) -> None:
        self.state = state
        self.internal_vars: dict[str, Any] = {}
        self.ext_vars: dict[str, Any] = {}
        self.selected: bool = False

    @classmethod
    @abstractmethod
    def info(cls) -> DiagInfo:
        """Return diagnostic metadata.

        Called during plugin discovery to populate the diagnostic table.
        """
        ...

    @abstractmethod
    def init(self) -> None:
        """Initialize the diagnostic before the data loop.

        Set up internal variables, request required data fields via fft_format, etc.
        """
        ...

    @abstractmethod
    def loop(self) -> None:
        """Process one time step of data.

        Called for each time step within the data loop. Accumulate results in
        self.internal_vars.
        """
        ...

    @abstractmethod
    def output(self) -> None:
        """Produce final output after the data loop.

        Generate plots, write data files, etc.
        """
        ...

    @property
    def name(self) -> str:
        """Plugin name derived from the module name (lowercase to avoid overwriting IDL
        output)."""
        mod = type(self).__module__
        if mod and "." in mod:
            return mod.rsplit(".", 1)[-1]
        return type(self).__name__.lower()

    @property
    def diag_type(self) -> DiagType:
        """Convenience accessor for the diagnostic type."""
        return self.info().diag_type

    @property
    def tab_types(self) -> list[str]:
        """Tab categories this diagnostic appears under.

        All MOM_* types map to a single 'mom' tab.
        """
        dt = self.info().diag_type
        if dt in (DiagType.MOM_UNI, DiagType.MOM_LIN, DiagType.MOM_NL):
            return ["mom"]
        return [dt.value.replace("_", " ")]

    def set_external_vars(self) -> None:
        """Populate ext_vars from the DiagInfo defaults."""
        for ev in self.info().ext_vars:
            self.ext_vars[ev.name] = ev.value

    def clear_external_vars(self) -> None:
        """Clear external variable values."""
        self.ext_vars.clear()

    def reset(self) -> None:
        """Reset internal state between runs."""
        self.internal_vars.clear()


def _convert_table_entry(value_str: str) -> Any:
    """Convert a table entry string to a typed value.

    Mirrors IDL convert_table_entry().
    """
    if not value_str:
        return ""
    # Try integer
    try:
        return int(value_str)
    except ValueError:
        pass
    # Try float
    try:
        return float(value_str)
    except ValueError:
        pass
    return value_str
