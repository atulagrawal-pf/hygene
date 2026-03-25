"""Configuration file (diag.cfg) parsing.

The diag.cfg file customizes the diagnostics tool behavior (viewer settings, GUI
options, plot parameters).
"""

from __future__ import annotations

from pathlib import Path

from hygene.gene_reader.core.state import DiagConfig
from hygene.gene_reader.io.parameter_parser import parse_value


def read_config(filepath: str | Path | None = None) -> DiagConfig:
    """Read a diag.cfg configuration file.

    Parameters
    ----------
    filepath : path to diag.cfg. If None, uses defaults.

    Returns
    -------
    DiagConfig with parsed values
    """
    cfg = DiagConfig()

    if filepath is None:
        return cfg

    filepath = Path(filepath)
    if not filepath.exists():
        return cfg

    for line in filepath.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("!"):
            continue

        if "=" not in line:
            continue

        key, _, value = line.partition("=")
        key = key.strip().lower()
        value = value.strip()

        # Strip inline comments
        for comment_char in ("#", "!"):
            if comment_char in value:
                value = value[: value.index(comment_char)].strip()

        parsed = parse_value(value)

        if key == "ps_viewer":
            cfg.ps_viewer = str(parsed)
        elif key == "vm_lowcase":
            cfg.vm_lowcase = bool(parsed)
        elif key == "short_gui":
            cfg.short_gui = bool(parsed)
        elif key == "speedup_gui":
            cfg.speedup_gui = bool(parsed)
        elif key == "always_refresh":
            cfg.always_refresh = bool(parsed)
        elif key == "scanlog_repair":
            cfg.scanlog_repair = bool(parsed)
        elif key == "info_str":
            cfg.info_str = int(parsed)
        elif key == "charsize":
            cfg.charsize = float(parsed)
        elif key == "charthick":
            cfg.charthick = float(parsed)
        elif key == "linethick":
            cfg.linethick = float(parsed)
        elif key == "bg_color":
            cfg.bg_color = str(parsed)
        elif key == "fg_color":
            cfg.fg_color = str(parsed)
        elif key == "kpar_filter":
            cfg.kpar_filter = int(parsed)

    return cfg
