"""Scan log parsing for GENE parameter scans.

Transpiled from IDL scan_lib.pro read_scanlog (lines 232-542).

Reads scan.log files that record eigenvalue results from GENE parameter
scans. The scan.log format is pipe-delimited with:
  Header: run_label | param1 | param2 | ... | ev_dim_label / ev1_label / ...
  Data:   run_num   | val1   | val2   | ... | gamma1 omega1 | gamma2 omega2 | ...
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class ScanLogEntry:
    """A single scan log entry (legacy simple format)."""

    run_label: str
    parameters: dict[str, float]
    converged: bool = True


@dataclass
class ScanLog:
    """Parsed GENE scan log with multi-dimensional eigenvalue data.

    Mirrors the IDL scanlog pointer structure from scan_lib.pro.

    Attributes
    ----------
    dimarr : list of dimension names. dimarr[0] is the eigenvalue dimension
        label (typically 'eigenvalues'), dimarr[1:] are scan parameter names.
    dsize : array where dsize[0] = number of eigenvalues, dsize[i] = number
        of steps in scan dimension i.
    deltad : step sizes per scan dimension (len = n_scan_dims).
    rd : largest parameter value per scan dimension.
    n_scans : total number of scan runs.
    eigenfield : complex array of shape ``dsize``. Real part = growth rate
        (gamma), imaginary part = frequency (omega). NaN for failed runs.
    sortfield : integer array of shape ``dsize``. 0 = negative eigenvalue,
        1 = NaN/missing, negative = valid (encodes original column).
    scanpars : scan parameter values, shape (n_scan_dims, n_scans).
    axxis : axis values for plots, shape (n_scan_dims, max_dsize).
    """

    dimarr: list[str]
    dsize: np.ndarray
    deltad: np.ndarray
    rd: np.ndarray
    n_scans: int
    eigenfield: np.ndarray
    sortfield: np.ndarray
    scanpars: np.ndarray
    axxis: np.ndarray


def read_scanlog(filepath: str | Path) -> ScanLog | list[ScanLogEntry]:
    """Read a GENE scan log file.

    Attempts the full multi-dimensional eigenvalue format first. Falls back
    to the simple key-value format if parsing fails.

    Parameters
    ----------
    filepath : path to scan.log file

    Returns
    -------
    ScanLog for the full format, or list of ScanLogEntry for the simple format.
    """
    filepath = Path(filepath)
    if not filepath.exists():
        return []

    try:
        return _read_scanlog_full(filepath)
    except Exception:
        return _read_scanlog_simple(filepath)


def _read_scanlog_full(filepath: Path) -> ScanLog:
    """Read scan.log in the full GENE eigenvalue format.

    Transpiled from IDL read_scanlog in scan_lib.pro.
    """
    lines = filepath.read_text().splitlines()

    # Skip comment lines to find header
    header_line = None
    data_start = 0
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        header_line = stripped
        data_start = idx + 1
        break

    if header_line is None:
        raise ValueError("No header line found")

    # Parse header: fields separated by |
    header_fields = [f.strip() for f in header_line.split("|")]
    n_header_fields = len(header_fields)
    if n_header_fields < 2:
        raise ValueError("Header must have at least 2 pipe-delimited fields")

    # The last header field contains eigenvalue labels separated by /
    ev_field = header_fields[-1]
    ev_labels = [s.strip() for s in ev_field.split("/")]
    n_eigenvalues = max(1, len(ev_labels) - 1)

    # Dimension names: first field is run label, rest are parameter names
    # The last field is replaced by its first /-split element
    n_scan_dims = n_header_fields - 2  # exclude run label and eigenvalue field
    dimarr = [header_fields[0]]  # index 0
    for i in range(1, n_header_fields - 1):
        name = header_fields[i].strip()
        # Handle species-specific parameters like "omt 1" -> "omt_species"
        parts = name.split()
        dimarr.append(parts[0] if len(parts) == 1 else "_".join(parts))
    dimarr.append(ev_labels[0] if ev_labels else "eigenvalues")

    # Collect all data lines
    data_lines: list[list[str]] = []
    for idx in range(data_start, len(lines)):
        stripped = lines[idx].strip()
        if not stripped or stripped.startswith("#"):
            continue
        fields = [f.strip() for f in stripped.split("|")]
        if len(fields) >= 2:
            data_lines.append(fields)

    n_runs = len(data_lines)
    if n_runs == 0:
        raise ValueError("No data lines found")

    # Parse parameter values and eigenvalues from data lines
    param_values = np.zeros((n_runs, n_scan_dims))
    raw_eigenvalues: list[list[complex]] = []

    for i, fields in enumerate(data_lines):
        # Parameter values: fields[1] through fields[n_scan_dims]
        for j in range(n_scan_dims):
            if j + 1 < len(fields):
                try:
                    # Take first number if field has multiple values
                    param_values[i, j] = float(fields[j + 1].split()[0])
                except (ValueError, IndexError):
                    param_values[i, j] = np.nan

        # Eigenvalue entries: fields after the parameter columns
        evs: list[complex] = []
        ev_start = 1 + n_scan_dims
        for k in range(ev_start, len(fields)):
            parts = fields[k].split()
            if len(parts) >= 2:
                try:
                    gamma = float(parts[0])
                    omega = float(parts[1])
                    evs.append(complex(gamma, omega))
                except ValueError:
                    evs.append(complex(np.nan, np.nan))
            elif len(parts) == 1:
                try:
                    val = float(parts[0])
                    evs.append(complex(val, np.nan))
                except ValueError:
                    evs.append(complex(np.nan, np.nan))
        raw_eigenvalues.append(evs)

    # Update n_eigenvalues from actual data if header count was wrong
    max_evs = max(len(evs) for evs in raw_eigenvalues) if raw_eigenvalues else 0
    if max_evs > 0:
        n_eigenvalues = max(n_eigenvalues, max_evs)

    # Determine dimension sizes from parameter values
    dsize_list = [n_eigenvalues]
    deltad = np.zeros(n_scan_dims)
    rd = np.zeros(n_scan_dims)
    axxis_lists: list[list[float]] = [[] for _ in range(n_scan_dims)]

    for dim in range(n_scan_dims):
        vals = param_values[:, dim]
        unique_vals = _find_unique_ordered(vals)
        dsize_list.append(len(unique_vals))
        axxis_lists[dim] = unique_vals
        if len(unique_vals) > 1:
            deltad[dim] = unique_vals[1] - unique_vals[0]
            rd[dim] = unique_vals[-1]
        elif len(unique_vals) == 1:
            rd[dim] = unique_vals[0]

    dsize = np.array(dsize_list, dtype=int)

    # Build axis array
    max_dim_size = max(dsize[1:]) if len(dsize) > 1 else 1
    axxis = np.full((n_scan_dims, max_dim_size), np.nan)
    for dim in range(n_scan_dims):
        n = len(axxis_lists[dim])
        axxis[dim, :n] = axxis_lists[dim]

    # Build eigenfield and sortfield
    eigenfield = np.full(dsize, complex(np.nan, np.nan), dtype=complex)
    sortfield = np.ones(dsize, dtype=int)  # 1 = NaN/missing

    # Map each run to its multi-dimensional index
    for i, fields in enumerate(data_lines):
        # Find the multi-dimensional index from parameter values
        indices = [0] * n_scan_dims
        for dim in range(n_scan_dims):
            val = param_values[i, dim]
            for idx, aval in enumerate(axxis_lists[dim]):
                if abs(val - aval) < abs(deltad[dim]) * 0.01 + 1e-15:
                    indices[dim] = idx
                    break

        # Store eigenvalues
        evs = raw_eigenvalues[i]
        for k in range(min(n_eigenvalues, len(evs))):
            ev = evs[k]
            multi_idx = tuple([k] + indices)
            eigenfield[multi_idx] = ev
            if np.isnan(ev.real) and np.isnan(ev.imag):
                sortfield[multi_idx] = 1  # NaN
            elif ev.real < 1e-4:
                sortfield[multi_idx] = 0  # negative/zero eigenvalue
            else:
                sortfield[multi_idx] = -(k + 1)  # valid

    # Sort eigenvalues by growth rate (largest first) within each scan point
    _sort_eigenvalues(eigenfield, sortfield, dsize)

    # Scan parameters array
    scanpars = param_values.T  # (n_scan_dims, n_runs)

    return ScanLog(
        dimarr=dimarr,
        dsize=dsize,
        deltad=deltad,
        rd=rd,
        n_scans=n_runs,
        eigenfield=eigenfield,
        sortfield=sortfield,
        scanpars=scanpars,
        axxis=axxis,
    )


def _find_unique_ordered(vals: np.ndarray) -> list[float]:
    """Find unique values preserving first-occurrence order."""
    seen: set[float] = set()
    result: list[float] = []
    for v in vals:
        if np.isnan(v):
            continue
        # Round to avoid floating-point duplicates
        vr = round(v, 10)
        if vr not in seen:
            seen.add(vr)
            result.append(float(v))
    return result


def _sort_eigenvalues(
    eigenfield: np.ndarray,
    sortfield: np.ndarray,
    dsize: np.ndarray,
) -> None:
    """Sort eigenvalues by growth rate (largest first) at each scan point.

    Transpiled from IDL sortevs logic in scan_lib.pro.
    """
    n_ev = dsize[0]
    if n_ev <= 1:
        return

    # Iterate over all scan points
    scan_shape = tuple(dsize[1:])
    for idx in np.ndindex(*scan_shape):
        # Get eigenvalues at this scan point
        full_idx = (slice(None),) + idx
        evs = eigenfield[full_idx].copy()
        sorts = sortfield[full_idx].copy()

        # Sort by real part (growth rate), largest first
        valid = np.isfinite(evs.real)
        if np.sum(valid) <= 1:
            continue

        order = np.argsort(-evs.real)
        eigenfield[full_idx] = evs[order]
        sortfield[full_idx] = sorts[order]


def _read_scanlog_simple(filepath: Path) -> list[ScanLogEntry]:
    """Read scan.log in simple key-value format (fallback)."""
    entries = []
    lines = filepath.read_text().splitlines()

    header = None
    for line in lines:
        line = line.strip()
        if line.startswith("#"):
            header = line[1:].split()
            continue
        if not line:
            continue

        parts = line.split()
        if not parts:
            continue

        entry = ScanLogEntry(run_label=parts[0], parameters={})
        if header and len(parts) > 1:
            for i, val in enumerate(parts[1:], 1):
                if i < len(header):
                    try:
                        entry.parameters[header[i]] = float(val)
                    except ValueError:
                        entry.parameters[header[i]] = float("nan")
        entries.append(entry)

    return entries
