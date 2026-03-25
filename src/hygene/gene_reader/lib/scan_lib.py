"""Scan analysis library for GENE parameter scan diagnostics.

Transpiled from IDL scan_lib.pro. Handles plotting and analysis of
eigenvalue data from GENE parameter scans.

Key IDL functions transpiled:
  scan_plot      (lines 1235-1500)  -> scan_plot()
  scan_plotprep  (lines 702-764)    -> _parse_scan_axes()
  scan_plotsetup (lines 768-785)    -> _parse_ev_selection()
  scan_genplotfield (lines 1153-1231) -> _extract_slice()
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from hygene.gene_reader.core.state import DiagState
    from hygene.gene_reader.io.scanlog_reader import ScanLog


# Color palette for eigenvalue modes (RGB normalized to [0,1]).
# Mirrors the IDL CASE colrun colors in scan_plot.
_MODE_COLORS = [
    (0.882, 0.722, 0.0),  # gold
    (0.0, 0.882, 0.722),  # cyan-green
    (0.722, 0.0, 0.882),  # purple
    (0.722, 0.882, 0.0),  # lime
    (0.0, 0.722, 0.882),  # sky blue
    (0.882, 0.0, 0.722),  # magenta
    (0.0, 0.0, 1.0),  # blue (fallback)
]

# Mode marker styles
_MODE_MARKERS = ["o", "s", "^", "D", "v", "<", ">"]


def _parse_ev_selection(eigenvalues: str, n_ev: int) -> tuple[int, int]:
    """Parse eigenvalue selection string to (start, end) inclusive range.

    Transpiled from IDL scan_plotsetup.

    Examples: '*' -> (0, n_ev-1), '0' -> (0, 0), '0:2' -> (0, 2)
    """
    eigenvalues = eigenvalues.strip()
    if eigenvalues == "*" or eigenvalues == "":
        return 0, n_ev - 1
    if ":" in eigenvalues:
        parts = eigenvalues.split(":")
        start = int(parts[0].strip())
        end = int(parts[1].strip())
        return start, min(end, n_ev - 1)
    idx = int(eigenvalues)
    return idx, idx


def _parse_scan_axes(
    plotparA: list[str],
    scanlog: ScanLog,
) -> tuple[list[tuple[int, int, int]], dict[int, int], str]:
    """Parse scan dimension selections to identify free axes and fixed dims.

    Transpiled from IDL scan_plotprep (lines 702-764).

    Parameters
    ----------
    plotparA : user selections per scan dimension ('*', '0', '0:4', etc.)
    scanlog : parsed scan log

    Returns
    -------
    axes : list of (dim_index, start, end) for free (plottable) dimensions.
        dim_index is 1-based (matching scanlog.dsize indexing, where 0 is
        the eigenvalue dimension).
    fixed : dict mapping dim_index -> fixed index value
    extra_title : string to append to title showing fixed parameter values
    """
    from hygene.gene_reader.lib.tools import rm0es

    axes: list[tuple[int, int, int]] = []
    fixed: dict[int, int] = {}
    extra_title = ""

    n_scan_dims = len(scanlog.dsize) - 1

    for par_idx in range(n_scan_dims):
        dim_idx = par_idx + 1  # 1-based (0 is eigenvalue dim)
        dim_size = int(scanlog.dsize[dim_idx])

        # Get user selection for this dimension
        sel = plotparA[par_idx].strip() if par_idx < len(plotparA) else "*"

        # Degenerate dimension (size 1)
        if dim_size == 1:
            sel = "0:0"

        # Wildcard -> full range
        if sel == "" or sel == "*":
            sel = f"0:{dim_size - 1}"

        # Parse range
        if ":" in sel:
            parts = sel.split(":")
            start, end = int(parts[0].strip()), int(parts[1].strip())
        else:
            start = end = int(sel)

        if start == end:
            # Fixed dimension -> add to title
            fixed[dim_idx] = start
            param_name = (
                scanlog.dimarr[dim_idx]
                if dim_idx < len(scanlog.dimarr)
                else f"dim{dim_idx}"
            )
            param_val = (
                scanlog.axxis[par_idx, start] if start < scanlog.axxis.shape[1] else 0.0
            )
            extra_title += f" ({param_name}={rm0es(param_val)})"
        else:
            # Free axis
            if len(axes) < 3:
                axes.append((dim_idx, start, end))
            else:
                # Too many free dims, fix at 0
                fixed[dim_idx] = 0
                param_name = (
                    scanlog.dimarr[dim_idx]
                    if dim_idx < len(scanlog.dimarr)
                    else f"dim{dim_idx}"
                )
                param_val = scanlog.axxis[par_idx, 0]
                extra_title += f" ({param_name}={rm0es(param_val)})"

    return axes, fixed, extra_title


def _extract_slice(
    eigenfield: np.ndarray,
    ev_idx: int,
    axes: list[tuple[int, int, int]],
    fixed: dict[int, int],
    n_dims: int,
) -> np.ndarray:
    """Extract a sub-array from the multi-dimensional eigenfield.

    Transpiled from IDL scan_genplotfield (lines 1153-1231).

    Parameters
    ----------
    eigenfield : complex array of shape ``scanlog.dsize``
    ev_idx : eigenvalue mode index (0-based)
    axes : free axes from _parse_scan_axes
    fixed : fixed dimensions from _parse_scan_axes
    n_dims : total number of dimensions in eigenfield
    """
    idx: list[Any] = [None] * n_dims
    idx[0] = ev_idx

    for dim in range(1, n_dims):
        if dim in fixed:
            idx[dim] = fixed[dim]
        else:
            for ax_dim, ax_start, ax_end in axes:
                if ax_dim == dim:
                    idx[dim] = slice(ax_start, ax_end + 1)
                    break
            if idx[dim] is None:
                idx[dim] = slice(None)

    return eigenfield[tuple(idx)]


def scan_plot(
    state: DiagState,
    diag_name: str,
    title: str,
    eigenfield: np.ndarray,
    scanlog: ScanLog,
    reimabs: str = "",
    plotparA: list[str] | None = None,
    eigenvalues: str = "*",
    outset: int = 2,
    species: list[int] | None = None,
    suffix: str = "",
) -> None:
    """Plot eigenvalue data from a parameter scan.

    Transpiled from IDL scan_plot in scan_lib.pro (lines 1235-1500).

    For 1D scans: line plots of growth rate (gamma) and/or frequency (omega)
    vs the scan parameter, with one line per eigenvalue mode.

    Parameters
    ----------
    state : DiagState
    diag_name : diagnostic name for output files
    title : plot title
    eigenfield : complex array of shape ``scanlog.dsize``.
        Real part = growth rate (gamma), imaginary part = frequency (omega).
    scanlog : parsed scan log data
    reimabs : component selection:
        '' (empty) = plot both gamma and omega (default for growthrates)
        'abs' = plot absolute value |gamma_complex|
        'non' = plot real part only
    plotparA : list of parameter selections per scan dimension
    eigenvalues : eigenvalue selection ('*' for all, '0', '0:2', etc.)
    outset : output set mode (2=complete)
    species : species indices for output
    suffix : filename suffix
    """
    import matplotlib.pyplot as plt
    from hygene.gene_reader.lib.tools import rm_idl_fmt
    from hygene.gene_reader.output.device import save_figure, write_dat

    n_ev = int(scanlog.dsize[0])
    n_scan_dims = len(scanlog.dsize) - 1
    n_dims = len(scanlog.dsize)

    if n_ev == 1:
        eigenvalues = "0"

    # Parse eigenvalue selection
    ev_start, ev_end = _parse_ev_selection(eigenvalues, n_ev)
    n_modes = ev_end - ev_start + 1

    # Parse plot parameter selections
    if plotparA is None:
        plotparA = ["*"] * n_scan_dims

    axes, fixed, extra_title = _parse_scan_axes(plotparA, scanlog)
    full_title = title + extra_title

    if not axes:
        print("scan_plot: no free dimensions to plot")
        return

    n_free = len(axes)

    if n_free >= 2:
        print("scan_plot: 2D surface plots not yet implemented")
        return

    # --- 1D line plot ---
    ax_dim, ax_start, ax_end = axes[0]
    par_idx = ax_dim - 1  # 0-based index into axxis
    xvals = scanlog.axxis[par_idx, ax_start : ax_end + 1]
    xlabel = scanlog.dimarr[ax_dim]

    # Determine components to plot
    reimabs_lower = reimabs.strip().lower()
    if reimabs_lower.startswith("abs"):
        components = [("abs", r"$|\gamma_{\rm complex}|$")]
    elif reimabs_lower.startswith("non"):
        components = [("real", r"$\gamma$")]
    else:
        components = [
            ("real", r"$\gamma$ [$c_s/L_{\rm ref}$]"),
            ("imag", r"$\omega$ [$c_s/L_{\rm ref}$]"),
        ]

    n_components = len(components)
    fig, axarr = plt.subplots(
        n_components,
        1,
        figsize=(8, 4 * n_components),
        squeeze=False,
        sharex=True,
    )

    # Accumulate data for .dat output
    file_data = [xvals]
    file_headers = [xlabel]

    for comp_idx, (comp_type, ylabel) in enumerate(components):
        ax = axarr[comp_idx, 0]

        for mode_offset in range(n_modes):
            ev_idx = ev_start + mode_offset

            # Extract 1D complex slice for this mode
            field_slice = _extract_slice(eigenfield, ev_idx, axes, fixed, n_dims)

            if comp_type == "real":
                yvals = np.real(field_slice)
            elif comp_type == "imag":
                yvals = np.imag(field_slice)
            else:  # abs
                yvals = np.abs(field_slice)

            color = _MODE_COLORS[mode_offset % len(_MODE_COLORS)]
            marker = _MODE_MARKERS[mode_offset % len(_MODE_MARKERS)]
            label = f"mode {ev_idx}"

            ax.plot(
                xvals,
                yvals,
                linestyle="-",
                marker=marker,
                color=color,
                label=label,
                markersize=4,
            )

            comp_label = {"real": "gamma", "imag": "omega", "abs": "abs"}[comp_type]
            file_data.append(yvals)
            file_headers.append(f"mode{ev_idx}_{comp_label}")

        ax.axhline(0, color="gray", linewidth=0.5)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if comp_idx == 0:
            ax.set_title(full_title)
        if n_modes > 1:
            ax.legend(fontsize="small", loc="best")

    fig.tight_layout()

    # Save outputs
    save_figure(state, fig, diag_name, species=species, suffix=suffix)

    data_arr = np.column_stack(file_data)
    write_dat(
        state,
        diag_name,
        data_arr,
        species=species,
        suffix=suffix,
        header=file_headers,
        comment_lines=[rm_idl_fmt(full_title)],
    )

    plt.close(fig)
