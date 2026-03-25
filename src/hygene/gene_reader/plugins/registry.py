"""Plugin discovery and registration for GENE diagnostics.

Transpiled from IDL diag_struct.pro (create_diag_struct). Scans the plugins/ directory
for DiagnosticPlugin subclasses and organises them into tab categories (mom, nrg, scan,
etc.).
"""

from __future__ import annotations

import importlib
import pkgutil
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from hygene.gene_reader.plugins.base import DiagnosticPlugin, DiagType

if TYPE_CHECKING:
    from hygene.gene_reader.core.state import DiagState


@dataclass
class DiagEntry:
    """A registered diagnostic with its metadata.

    Maps to the IDL diag_struc linked-list node.
    """

    plugin_class: type[DiagnosticPlugin]
    name: str
    title: str
    help_text: str
    tab_types: list[str]
    n_ext_vars: int


@dataclass
class TabCategory:
    """A diagnostic tab category (e.g. 'mom', 'nrg').

    Maps to the IDL table_arr structure.
    """

    name: str
    diagnostics: list[DiagEntry] = field(default_factory=list)
    max_params: int = 0

    @property
    def n_diags(self) -> int:
        return len(self.diagnostics)


class PluginRegistry:
    """Discovers and manages diagnostic plugins.

    Mirrors IDL create_diag_struct + get_diag_ptr + get_sel_diags.
    """

    def __init__(self, show_global: bool = True) -> None:
        self._plugin_classes: list[type[DiagnosticPlugin]] = []
        self._entries: list[DiagEntry] = []
        self._tabs: dict[str, TabCategory] = {}
        self._show_global = show_global
        # Tab types that require show_global flag
        self._global_tabs = {"mom_global", "srcmom"}

    def discover(self) -> None:
        """Scan the plugins package for DiagnosticPlugin subclasses.

        Mirrors IDL FILE_SEARCH('prog/*.pro') + CALL_FUNCTION(name+'_info').
        """
        import hygene.gene_reader.plugins as plugins_pkg

        self._plugin_classes.clear()
        self._entries.clear()
        self._tabs.clear()

        for importer, modname, ispkg in pkgutil.iter_modules(
            plugins_pkg.__path__, plugins_pkg.__name__ + "."
        ):
            if modname.endswith(".base") or modname.endswith(".registry"):
                continue
            try:
                mod = importlib.import_module(modname)
            except Exception:
                continue

            for attr_name in dir(mod):
                attr = getattr(mod, attr_name)
                if (
                    isinstance(attr, type)
                    and issubclass(attr, DiagnosticPlugin)
                    and attr is not DiagnosticPlugin
                ):
                    self._register_plugin(attr)

    def _register_plugin(self, cls: type[DiagnosticPlugin]) -> None:
        """Register a single plugin class."""
        info = cls.info()

        # Skip global-only diagnostics unless show_global is set
        if info.diag_type.value in self._global_tabs and not self._show_global:
            return

        # Determine tab categories — all MOM_* types go under 'mom'
        if info.diag_type in (DiagType.MOM_UNI, DiagType.MOM_LIN, DiagType.MOM_NL):
            tab_types = ["mom"]
        else:
            tab_types = [info.diag_type.value.replace("_", " ")]

        entry = DiagEntry(
            plugin_class=cls,
            name=cls.__module__.rsplit(".", 1)[-1] if cls.__module__ else cls.__name__,
            title=info.title,
            help_text=info.help_text,
            tab_types=tab_types,
            n_ext_vars=len(info.ext_vars),
        )

        self._plugin_classes.append(cls)
        self._entries.append(entry)

        # Add to tab categories
        for tab_type in tab_types:
            if tab_type not in self._tabs:
                self._tabs[tab_type] = TabCategory(name=tab_type)
            tab = self._tabs[tab_type]
            tab.diagnostics.append(entry)
            if entry.n_ext_vars > tab.max_params:
                tab.max_params = entry.n_ext_vars

    @property
    def tabs(self) -> dict[str, TabCategory]:
        """All tab categories with their diagnostics."""
        return self._tabs

    @property
    def entries(self) -> list[DiagEntry]:
        """All registered diagnostic entries."""
        return self._entries

    def get_tab(self, name: str) -> TabCategory | None:
        """Get a tab category by name."""
        return self._tabs.get(name)

    def get_entry(self, name: str) -> DiagEntry | None:
        """Get a diagnostic entry by plugin name."""
        for entry in self._entries:
            if entry.name == name:
                return entry
        return None

    def instantiate_selected(
        self, state: DiagState, tab_name: str
    ) -> list[DiagnosticPlugin]:
        """Create plugin instances for all selected diagnostics in a tab.

        Mirrors IDL get_sel_diags + iteration over selected diagnostics.
        """
        tab = self._tabs.get(tab_name)
        if tab is None:
            return []
        instances: list[DiagnosticPlugin] = []
        for entry in tab.diagnostics:
            plugin = entry.plugin_class(state)
            if plugin.selected:
                plugin.set_external_vars()
                instances.append(plugin)
        return instances

    def instantiate_by_names(
        self, state: DiagState, names: list[str]
    ) -> list[DiagnosticPlugin]:
        """Create plugin instances for diagnostics specified by name.

        Used by the CLI runner for batch mode.
        """
        instances: list[DiagnosticPlugin] = []
        for name in names:
            entry = self.get_entry(name)
            if entry is None:
                print(f"Warning: diagnostic '{name}' not found, skipping")
                continue
            plugin = entry.plugin_class(state)
            plugin.selected = True
            plugin.set_external_vars()
            instances.append(plugin)
        return instances
