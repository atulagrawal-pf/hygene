"""Low-level parser for GENE parameter files.

GENE parameter files use Fortran namelist-like syntax:
    &section_name
    key = value
    /

Values can be integers, floats, booleans (.true./.false./T/F), strings ('quoted'),
or space-separated arrays.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def parse_value(raw: str) -> Any:
    """Parse a single value string into a Python type.

    Handles:
    - Fortran booleans: .true., .false., T, F
    - Integers (no decimal point, no exponent)
    - Floats (with decimal or exponent)
    - Quoted strings: 'value' or "value"
    - Unquoted strings (fallback)
    """
    s = raw.strip()
    if not s:
        return ""

    # Fortran booleans
    if s.lower() in (".true.", "t"):
        return True
    if s.lower() in (".false.", "f"):
        return False

    # Quoted strings
    if (s.startswith("'") and s.endswith("'")) or (
        s.startswith('"') and s.endswith('"')
    ):
        return s[1:-1]

    # Try integer
    try:
        return int(s)
    except ValueError:
        pass

    # Try float (handles scientific notation like 1.0e-3, 1.0d-3)
    try:
        return float(s.replace("d", "e").replace("D", "E"))
    except ValueError:
        pass

    # Fallback: string
    return s


def parse_array_value(raw: str) -> list[Any] | Any:
    """Parse a value that might be a space-separated array."""
    parts = raw.split()
    if len(parts) > 1:
        return [parse_value(p) for p in parts]
    return parse_value(raw)


def parse_parameter_file(filepath: str | Path) -> dict[str, dict[str, Any]]:
    """Parse a GENE parameter file into a nested dict.

    Returns a dict keyed by section name (e.g., 'parallelization', 'box',
    'species1', 'geometry', etc.). The special key '_global' holds any
    key=value pairs outside named sections. Section names from '&name'
    headers are lowercased.

    Each section maps parameter names to parsed values.

    Parameters
    ----------
    filepath : path to the parameter file

    Returns
    -------
    dict[str, dict[str, Any]]
        Nested dict: sections -> parameters -> values
    """
    filepath = Path(filepath)
    lines = filepath.read_text().splitlines()

    sections: dict[str, dict[str, Any]] = {"_global": {}}
    current_section = "_global"
    species_counter = 0

    for line in lines:
        # Strip comments (! is the Fortran comment character)
        if "!" in line:
            # But don't strip ! inside quoted strings
            in_quote = False
            comment_pos = -1
            for i, ch in enumerate(line):
                if ch in ("'", '"'):
                    in_quote = not in_quote
                elif ch == "!" and not in_quote:
                    comment_pos = i
                    break
            if comment_pos >= 0:
                line = line[:comment_pos]

        line = line.strip()
        if not line:
            continue

        # Section start: &section_name
        if line.startswith("&"):
            section_name = line[1:].strip().lower()
            if section_name == "species":
                species_counter += 1
                section_name = f"species{species_counter}"
            if section_name not in sections:
                sections[section_name] = {}
            current_section = section_name
            continue

        # Section end: / or \
        if line in ("/", "\\"):
            current_section = "_global"
            continue

        # Key = value pair
        if "=" in line:
            key, _, value = line.partition("=")
            key = key.strip().lower()
            value = value.strip()

            # Remove trailing comments after values
            # (already handled above, but be safe)
            if not value:
                sections[current_section][key] = ""
                continue

            # Check for space-separated arrays
            parsed = parse_array_value(value)
            sections[current_section][key] = parsed
            continue

        # Lines without = that aren't section markers (e.g., version headers)
        # Store as metadata
        if current_section == "_global":
            # Could be a version string like "SVN_REV = xxx"
            # or bare key like "PRECISION SINGLE"
            parts = line.split()
            if len(parts) >= 2:
                sections["_global"][parts[0].lower()] = parse_value(" ".join(parts[1:]))

    return sections


def get_param(
    sections: dict[str, dict[str, Any]],
    key: str,
    default: Any = None,
    section: str | None = None,
) -> Any:
    """Look up a parameter, optionally in a specific section.

    If section is None, searches all sections (first match wins, with _global searched
    last).
    """
    if section is not None:
        return sections.get(section, {}).get(key, default)

    # Search non-global sections first
    for sec_name, sec_dict in sections.items():
        if sec_name == "_global":
            continue
        if key in sec_dict:
            return sec_dict[key]

    # Then global
    return sections.get("_global", {}).get(key, default)
