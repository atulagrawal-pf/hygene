"""Output device for GENE diagnostics.

Transpiled from IDL out_device.pro (set_output, write_to_z_device).
Handles writing diagnostic output in multiple formats:
- ASCII (.dat) data files
- HDF5 (.h5) data files
- PNG image files (via matplotlib)
- PS/EPS (via matplotlib)

In the Python version, matplotlib replaces the IDL plotting subsystem,
so PostScript and raster output go through matplotlib's savefig.
"""

from __future__ import annotations

import json
import os
import time as _time_module
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from hygene.gene_reader.core.state import DiagState
from hygene.gene_reader.lib.tools import rm0es, rm_idl_fmt


class OutputFormat:
    """Output format flags, mirrors IDL gui.out.out_format."""

    ASCII = 0
    HDF5 = 1
    PNG = 2
    PS = 3
    JSON = 4


@dataclass
class OutputState:
    """Tracks output device state for a single diagnostic invocation."""

    filename_base: str = ""
    active_formats: list[int] = field(default_factory=list)
    current_figure: Any = None  # matplotlib Figure
    h5_file: Any = None  # h5py File handle
    h5_recent: list[str] = field(default_factory=list)
    ps_recent: list[str] = field(default_factory=list)


def configure_ps_output() -> None:
    """Configure matplotlib for proper PostScript output matching IDL.

    Sets font types, sizes, and mathtext configuration for high-quality PostScript
    rendering with proper mathematical symbols.
    """
    import matplotlib.pyplot as plt

    # Use Type 42 (TrueType) fonts in PS - renders as proper text, not paths
    plt.rcParams["ps.fonttype"] = 42

    # Use standard fonts that exist in PostScript
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Helvetica", "Arial"]

    # Mathtext configuration - use STIX for comprehensive math symbol coverage
    plt.rcParams["mathtext.fontset"] = "stix"

    # Font sizes matching IDL charsize ~1.5
    plt.rcParams["font.size"] = 10
    plt.rcParams["axes.titlesize"] = 11
    plt.rcParams["axes.labelsize"] = 10
    plt.rcParams["xtick.labelsize"] = 9
    plt.rcParams["ytick.labelsize"] = 9
    plt.rcParams["legend.fontsize"] = 8


# IDL page size: 17x25 cm = 6.7x9.8 inches
PS_PAGE_WIDTH = 6.7  # inches
PS_PAGE_HEIGHT = 9.8  # inches

# Letter page size in points (for document bounding box)
PS_DOC_WIDTH = 612  # pts (8.5 inches)
PS_DOC_HEIGHT = 792  # pts (11 inches)


def build_filename(
    state: DiagState,
    diag_name: str,
    species: list[int] | None = None,
    suffix: str = "",
) -> str:
    """Build the output filename base (without extension).

    Mirrors the IDL filename construction in set_output.
    """
    spec_str = ""
    if species is not None:
        for sp_idx in species:
            if sp_idx < len(state.species):
                spec_str += state.species[sp_idx].name

    run_labels = state.series.run_labels.split(",")
    file_ext = spec_str + suffix + "_" + run_labels[0]
    if len(run_labels) > 1:
        file_ext += "_" + run_labels[-1]

    kpar_ext = ""
    if state.cfg.kpar_filter >= 0:
        kpar_ext = "_kpar" + rm0es(state.cfg.kpar_filter)

    return os.path.join(state.out_path, diag_name + file_ext + kpar_ext)


def _write_ascii_header(
    f,
    state: DiagState,
    diag_name: str,
    spec_str: str,
) -> None:
    """Write the standard ASCII file header."""
    cwd = os.getcwd()
    f.write(
        f"# CREATED BY GENE DIAGNOSTICS TOOL (Python) on "
        f"{_time_module.strftime('%c')} {cwd}\n"
    )
    run_labels = state.series.run_labels.split(",")
    line = f"# diag: {diag_name}, run(s): {run_labels[0]}"
    if len(run_labels) > 1:
        line += f"-{run_labels[-1]}"
    line += (
        f", time window: {rm0es(state.start_t)}-{rm0es(state.end_t)}"
        f"({rm0es(state.series.step_count)} steps)"
    )
    if spec_str:
        line += f", species: {spec_str}"
    f.write(line + "\n")

    f.write(f"# original data path: {state.data_path}\n")

    line = f"# normalization: {rm_idl_fmt(state.series.Lref_str)}"
    if state.series.Lref == 1.0:
        line += f"={rm0es(state.par.Lref, prec=4)}m"
    if state.add_norm:
        line += f", {rm_idl_fmt(state.series.mref_str)}"
        if state.series.mref == 1.0:
            line += f"={rm0es(state.par.mref, prec=4)}kg"
        line += f", {rm_idl_fmt(state.series.Tref_str)}"
        if state.series.Tref == 1.0:
            line += f"={rm0es(state.par.Tref, prec=4)}eV"
        if state.series.nref == 1.0:
            line += f", n_ref={rm0es(state.par.nref, prec=4)}/m^3"
        if state.par.omegatorref != 0.0:
            line += f", omega_tor,ref={rm0es(state.par.omegatorref, prec=4)}/(rad/s)"
    f.write(line + "\n")

    if state.series.doppler_corr_mom != 0.0:
        f.write(
            f"# mom data shifted by omega_tor "
            f"{rm0es(state.series.doppler_corr_mom)} cref/Lref\n"
        )
    f.write("#\n")


def dat_output_enabled(state: DiagState) -> bool:
    """Check if write_dat() should be called (ASCII or JSON output enabled)."""
    out_format = (
        state.out_format if state.out_format else [True, False, False, False, False]
    )
    return out_format[0] or (len(out_format) > 4 and out_format[4])


def _write_json(
    state: DiagState,
    diag_name: str,
    data: np.ndarray,
    species: list[int] | None = None,
    suffix: str = "",
    header: list[str] | None = None,
    comment_lines: list[str] | None = None,
    append: bool = False,
) -> str | None:
    """Write data to a JSON file alongside the ASCII .dat output.

    Called automatically from write_dat() when JSON output is enabled.

    The JSON structure uses a consistent format with a list of data sections, supporting
    both single-write and multi-section (append) diagnostics.
    """
    filename = build_filename(state, diag_name, species, suffix)
    jsonfile = filename + ".json"

    out_dir = os.path.dirname(jsonfile)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    data = np.atleast_2d(data)

    section = {
        "header": list(header) if header else [],
        "values": data.tolist(),
    }
    if comment_lines:
        section["comment"] = "; ".join(comment_lines)

    if append and os.path.exists(jsonfile):
        with open(jsonfile, "r") as f:
            doc = json.load(f)
        doc["data"].append(section)
    else:
        spec_str = ""
        if species is not None:
            for sp_idx in species:
                if sp_idx < len(state.species):
                    spec_str += state.species[sp_idx].name

        run_labels = state.series.run_labels.split(",")
        run_str = run_labels[0]
        if len(run_labels) > 1:
            run_str += f"-{run_labels[-1]}"

        doc = {
            "diagnostic": diag_name,
            "metadata": {
                "created": _time_module.strftime("%c"),
                "data_path": state.data_path,
                "runs": run_str,
                "time_window": f"{rm0es(state.start_t)}-{rm0es(state.end_t)}",
                "step_count": int(state.series.step_count),
                "species": spec_str,
                "normalization": {
                    "Lref_m": state.par.Lref,
                    "Tref_eV": state.par.Tref,
                    "nref_m-3": state.par.nref,
                    "mref_kg": state.par.mref,
                    "Bref_T": state.par.Bref,
                },
            },
            "data": [section],
        }
        print(f"writing JSON data file {jsonfile}")

    with open(jsonfile, "w") as f:
        json.dump(doc, f, indent=2)

    return jsonfile


def write_dat(
    state: DiagState,
    diag_name: str,
    data: np.ndarray,
    species: list[int] | None = None,
    suffix: str = "",
    header: list[str] | None = None,
    comment_lines: list[str] | None = None,
    append: bool = False,
    time: float | None = None,
) -> str | None:
    """Write data to an ASCII .dat file.

    Mirrors the ASCII portion of IDL set_output with dat keyword.
    Only writes if ASCII output is enabled in state.out_format[0].

    Parameters
    ----------
    state : DiagState
    diag_name : diagnostic name for filename
    data : 2D array of shape (n_rows, n_cols) to write
    species : species indices for filename labeling
    suffix : additional filename suffix
    header : column header labels
    comment_lines : additional comment lines
    append : whether to append to existing file
    time : if provided, prepend a ``# t = ...`` comment line to the block

    Returns
    -------
    Path to written file, or None if ASCII output disabled or on failure.
    """
    if time is not None:
        time_comment = f"t = {time:.6E}"
        if comment_lines is not None:
            comment_lines = [time_comment] + list(comment_lines)
        else:
            comment_lines = [time_comment]
    # Check if ASCII output is enabled (like IDL's set_output)
    out_format = (
        state.out_format if state.out_format else [True, False, False, False, False]
    )

    # JSON-only mode: skip ASCII but still write JSON
    json_enabled = len(out_format) > 4 and out_format[4]
    if not out_format[0] and not json_enabled:
        return None

    datfile = None

    # Write ASCII .dat file if enabled
    if out_format[0]:
        filename = build_filename(state, diag_name, species, suffix)
        datfile = filename + ".dat"

        out_dir = os.path.dirname(datfile)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        spec_str = ""
        if species is not None:
            for sp_idx in species:
                if sp_idx < len(state.species):
                    spec_str += state.species[sp_idx].name

        mode = "a" if append else "w"
        try:
            with open(datfile, mode) as f:
                if append:
                    f.write("\n\n")
                else:
                    print(f"writing ASCII data file {datfile}")
                    _write_ascii_header(f, state, diag_name, spec_str)

                if comment_lines:
                    for line in comment_lines:
                        f.write(f"# {line}\n")

                data_2d = np.atleast_2d(data)
                n_cols = data_2d.shape[1] if data_2d.ndim > 1 else 1

                if header:
                    headerstr = ["  " + h for h in header]
                    headerstr[0] = "#" + headerstr[0]
                    for line_start in range(0, len(headerstr), n_cols):
                        chunk = headerstr[line_start : line_start + n_cols]
                        hdr = "".join(f"{h:<12s}" for h in chunk)
                        f.write(hdr + "\n")

                for row in data_2d:
                    line = "".join(f"{v:12.4E}" for v in np.atleast_1d(row))
                    f.write(line + "\n")

        except OSError as e:
            print(f"unable to write data file: {e}")
            datfile = None

    # Write JSON file if enabled
    if json_enabled:
        _write_json(
            state, diag_name, data, species, suffix, header, comment_lines, append
        )

    return datfile


def write_h5(
    state: DiagState,
    diag_name: str,
    data: np.ndarray,
    species: list[int] | None = None,
    suffix: str = "",
    header: list[str] | None = None,
    comment_lines: list[str] | None = None,
    append: bool = False,
    frame_nr: int | None = None,
    gzip: int = 0,
    shuffle: bool = False,
    create_group: bool = False,
    time: float | None = None,
) -> str | None:
    """Write data to an HDF5 .h5 file.

    Mirrors the HDF5 portion of IDL set_output with dat keyword.
    Only writes if HDF5 output is enabled in state.out_format[1].

    Parameters
    ----------
    state : DiagState
    diag_name : diagnostic name for filename
    data : data array to write
    species : species indices for filename labeling
    suffix : additional filename suffix
    header : dataset name(s) for the data
    comment_lines : additional comment lines
    append : whether to append to existing file
    frame_nr : frame number for time-resolved output
    gzip : GZIP compression level (0=none)
    shuffle : enable shuffle filter
    create_group : force group creation even with append
    time : if provided, prepend a ``# t = ...`` comment line to the block

    Returns
    -------
    Path to written file, or None if HDF5 output disabled or on failure.
    """
    # Check if HDF5 output is enabled (like IDL's set_output)
    out_format = (
        state.out_format if state.out_format else [True, False, False, False, False]
    )
    if len(out_format) < 2 or not out_format[1]:
        return None

    try:
        import h5py
    except ImportError:
        print("h5py not available, skipping HDF5 output")
        return None

    filename = build_filename(state, diag_name, species, suffix)
    h5file = filename + ".h5"

    out_dir = os.path.dirname(h5file)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    spec_str = ""
    if species is not None:
        for sp_idx in species:
            if sp_idx < len(state.species):
                spec_str += state.species[sp_idx].name

    frame_str = ""
    if frame_nr is not None:
        n_digits = max(4, len(str(state.series.step_count)))
        frame_str = str(frame_nr).zfill(n_digits)

    try:
        if not append:
            if os.path.exists(h5file):
                os.remove(h5file)
            print(f"writing HDF5 data file {h5file}")

        mode = "a" if append else "w"
        with h5py.File(h5file, mode) as f:
            # Write general information (only on first write)
            if not append:
                info_grp = f.create_group("general information")
                run_labels = state.series.run_labels.split(",")
                run_str = run_labels[0]
                if len(run_labels) > 1:
                    run_str += f"-{run_labels[-1]}"

                info_items = {
                    "created by": "GENE Diagnostics Tool (Python)",
                    "creation time": _time_module.strftime("%c"),
                    "diagnostic name": diag_name,
                    "data path": state.data_path,
                    "run(s)": run_str,
                    "time window": f"{rm0es(state.start_t)}-{rm0es(state.end_t)}",
                    "step count": rm0es(state.series.step_count),
                    "species": spec_str,
                    "normalization L_ref": rm_idl_fmt(state.series.Lref_str),
                    "Tref/eV": rm0es(state.par.Tref),
                    "nref/m^-3": rm0es(state.par.nref),
                    "mref/kg": rm0es(state.par.mref),
                    "Lref/m": rm0es(state.par.Lref),
                    "Bref/T": rm0es(state.par.Bref),
                    "omegatorref/(rad/s)": rm0es(state.par.omegatorref),
                }
                for key, val in info_items.items():
                    info_grp.create_dataset(key, data=val)

            # Write comment lines
            if comment_lines:
                _h5_add_comments(f, comment_lines)

            # Write data
            kwargs: dict[str, Any] = {}
            if gzip > 0:
                kwargs["compression"] = "gzip"
                kwargs["compression_opts"] = gzip
            if shuffle:
                kwargs["shuffle"] = True

            if header is None or len(header) == 0:
                dset_name = f"data_{frame_str}" if frame_str else "data"
                if dset_name not in f:
                    f.create_dataset(dset_name, data=data, **kwargs)
            elif len(header) == 1:
                grp_name = _str_h5proof(header[0])
                if frame_str:
                    if append and not create_group and grp_name in f:
                        grp_obj = f[grp_name]
                        assert isinstance(grp_obj, h5py.Group)
                        grp: h5py.Group = grp_obj
                    else:
                        grp = f.create_group(grp_name)
                    grp.create_dataset(_str_h5proof(frame_str), data=data, **kwargs)
                else:
                    f.create_dataset(grp_name, data=data, **kwargs)
            else:
                for j, h in enumerate(header):
                    dset_name = _str_h5proof(h + frame_str)
                    if j > 0:
                        dset_name += "," + _str_h5proof(header[0] + frame_str)
                    col_data = data[:, j] if data.ndim > 1 else data
                    f.create_dataset(dset_name, data=col_data, **kwargs)

    except OSError as e:
        print(f"unable to write HDF5 file: {e}")
        return None

    return h5file


def save_figure(
    state: DiagState,
    fig: Any,
    diag_name: str,
    species: list[int] | None = None,
    suffix: str = "",
    fmt: str = "png",
    dpi: int = 150,
    frame_nr: int | None = None,
) -> str | None:
    """Save a matplotlib figure to file.

    Replaces IDL PostScript/Z-buffer device output with matplotlib savefig.

    PNG files are placed in a per-diagnostic subdirectory
    (e.g. ``output/fluxspectra/fluxspectra_electrons_0001.png``)
    to keep the output directory clean.

    Parameters
    ----------
    state : DiagState
    fig : matplotlib Figure
    diag_name : diagnostic name for filename
    species : species indices for filename labeling
    suffix : additional filename suffix
    fmt : output format ('png', 'pdf', 'ps', 'eps', 'svg')
    dpi : resolution for raster formats
    frame_nr : frame number for time-resolved output

    Returns
    -------
    Path to written file, or None on failure.
    """
    filename = build_filename(state, diag_name, species, suffix)

    # Put PNGs in a per-diagnostic subdirectory to avoid clutter
    if fmt == "png":
        base_dir = os.path.dirname(filename)
        base_name = os.path.basename(filename)
        filename = os.path.join(base_dir, diag_name, base_name)

    if frame_nr is not None:
        n_digits = max(4, len(str(state.series.step_count)))
        filename += f"_{str(frame_nr).zfill(n_digits)}"

    filepath = filename + "." + fmt

    out_dir = os.path.dirname(filepath)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    try:
        fig.savefig(filepath, format=fmt, dpi=dpi, bbox_inches="tight")
        print(f"wrote file: {filepath}")
    except Exception as e:
        print(f"unable to write figure: {e}")
        return None

    return filepath


def save_figure_all_formats(
    state: DiagState,
    fig: Any,
    diag_name: str,
    species: list[int] | None = None,
    suffix: str = "",
    dpi: int = 150,
    frame_nr: int | None = None,
    skip_ps: bool = False,
) -> list[str]:
    """Save a matplotlib figure in all selected output formats.

    Checks state.out_format to determine which formats to use:
    - out_format[2] (PNG) -> save as PNG
    - out_format[3] (PS) -> save as EPS (unless skip_ps=True)

    Generated PS/EPS files are tracked in state.series.recent_ps for
    the "Recent PS" button.

    Parameters
    ----------
    state : DiagState
    fig : matplotlib Figure
    diag_name : diagnostic name for filename
    species : species indices for filename labeling
    suffix : additional filename suffix
    dpi : resolution for raster formats
    frame_nr : frame number for time-resolved output
    skip_ps : if True, skip individual PS/EPS output (use when a
        multi-page PDF has already been created)

    Returns
    -------
    List of paths to written files.
    """
    out_format = (
        state.out_format if state.out_format else [True, False, False, False, False]
    )
    saved = []

    # PNG format
    if len(out_format) > 2 and out_format[2]:
        path = save_figure(state, fig, diag_name, species, suffix, "png", dpi, frame_nr)
        if path:
            saved.append(path)

    # PostScript/EPS format (skip if multi-page PDF was created)
    if not skip_ps and len(out_format) > 3 and out_format[3]:
        path = save_figure(state, fig, diag_name, species, suffix, "eps", dpi, frame_nr)
        if path:
            saved.append(path)
            # Track for "Recent PS" button
            if not hasattr(state.series, "recent_ps"):
                state.series.recent_ps = []
            state.series.recent_ps.append(path)

    # Default to PNG if neither is selected
    if not saved:
        path = save_figure(state, fig, diag_name, species, suffix, "png", dpi, frame_nr)
        if path:
            saved.append(path)

    return saved


def save_all_figures(
    state: DiagState,
    figs: Any,
    diag_name: str,
    species: list[int] | None = None,
    frame_nr: int | None = None,
    close: bool = True,
) -> None:
    """Save figure(s) in all enabled output formats and close them.

    Checks ``state.out_format`` to determine which formats to produce:

    - ``out_format[2]`` (PNG): individual files in per-diagnostic subdirectory
    - ``out_format[3]`` (PS): multi-page PostScript **and** PDF

    Parameters
    ----------
    figs : single Figure, list of Figures, or list of (Figure, suffix) tuples
    diag_name : diagnostic name for filename
    species : species indices for filename labeling
    frame_nr : frame number for time-resolved PNG output
    close : if True (default), close all figures after saving
    """
    import matplotlib.pyplot as plt

    # Normalize input to list of (fig, suffix) tuples
    if not isinstance(figs, list):
        figs_list: list[tuple[Any, str]] = [(figs, "")]
    elif figs and isinstance(figs[0], tuple):
        figs_list = figs
    else:
        figs_list = [(fig, "") for fig in figs]

    figs_only = [fig for fig, _ in figs_list]

    # PNG output
    if state.out_format[2]:
        for fig, suffix in figs_list:
            save_figure(
                state,
                fig,
                diag_name,
                species=species,
                suffix=suffix,
                fmt="png",
                frame_nr=frame_nr,
            )

    # PostScript + PDF output
    if state.out_format[3] and figs_only:
        ps_path = save_multipage_ps(state, figs_only, diag_name, species=species)
        if ps_path:
            state.series.recent_ps = [ps_path]
        save_multipage_pdf(state, figs_only, diag_name, species=species)

    if close:
        for fig in figs_only:
            plt.close(fig)


def save_multipage_ps(
    state: DiagState,
    figures: list[Any],
    diag_name: str,
    species: list[int] | None = None,
    suffix: str = "",
    dpi: int = 300,
) -> str | None:
    """Save multiple matplotlib figures to a single multi-page PostScript file.

    Creates a proper multi-page PS file by combining individual page outputs.
    Each page includes its own font definitions to ensure all glyphs are available.
    Figures are resized to fit on the page before saving.

    Parameters
    ----------
    state : DiagState
    figures : list of matplotlib Figure objects (None entries are skipped)
    diag_name : diagnostic name for filename
    species : species indices for filename labeling
    suffix : additional filename suffix
    dpi : resolution (default 300 for print quality)

    Returns
    -------
    Path to written file, or None on failure.
    """
    import io
    import re

    # Configure matplotlib for PS output
    configure_ps_output()

    # Filter out None figures
    valid_figures = [f for f in figures if f is not None]
    if not valid_figures:
        print("save_multipage_ps: no valid figures to save")
        return None

    filename = build_filename(state, diag_name, species, suffix)
    filepath = filename + ".ps"

    out_dir = os.path.dirname(filepath)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    # Page size in points (72 points per inch)
    int(PS_PAGE_WIDTH * 72)  # ~482 pts
    int(PS_PAGE_HEIGHT * 72)  # ~706 pts

    try:
        # Collect full PS content from each figure (including fonts)
        page_ps_contents = []

        for fig in valid_figures:
            # Save original figure size
            orig_size = fig.get_size_inches()

            # Check if figure needs to be resized to fit on page
            fig_w, fig_h = orig_size
            needs_resize = fig_w > PS_PAGE_WIDTH or fig_h > PS_PAGE_HEIGHT

            if needs_resize:
                # Resize figure to fit on page while maintaining aspect ratio
                scale_w = PS_PAGE_WIDTH / fig_w
                scale_h = PS_PAGE_HEIGHT / fig_h
                scale = min(scale_w, scale_h)

                new_w = fig_w * scale
                new_h = fig_h * scale
                fig.set_size_inches(new_w, new_h)

                # Only call tight_layout for figures with axes (not table-only figures)
                if fig.get_axes() and any(ax.has_data() for ax in fig.get_axes()):
                    try:
                        fig.tight_layout(pad=0.5)
                    except Exception:
                        pass

            # Save to buffer with tight bounding box to minimize whitespace
            buf = io.BytesIO()
            fig.savefig(buf, format="ps", dpi=dpi, bbox_inches="tight", pad_inches=0.1)
            buf.seek(0)
            ps_content = buf.read().decode("latin-1")
            buf.close()

            # Restore original size for potential PNG output
            if needs_resize:
                fig.set_size_inches(*orig_size)

            # Extract font definitions from prolog (without DSC comments)
            # We need to keep each page's font definitions
            prolog_match = re.search(
                r"%%BeginProlog\s*(.*?)\s*%%EndProlog", ps_content, re.DOTALL
            )
            # Strip DSC comments from prolog - they should only appear at document level
            prolog = prolog_match.group(1).strip() if prolog_match else ""

            # Extract page content (after EndProlog, before end/showpage)
            # matplotlib PS ends with: end\nshowpage\n%%EOF
            content_match = re.search(
                r"%%EndProlog\s*(.*?)\s*end\s*\n\s*showpage", ps_content, re.DOTALL
            )
            if content_match:
                content = content_match.group(1).strip()
            else:
                # Fallback: try simpler pattern
                content_match = re.search(
                    r"%%EndProlog\s*(.*?)\s*showpage", ps_content, re.DOTALL
                )
                content = content_match.group(1).strip() if content_match else ""

            # Strip out any embedded %%Page: markers
            content = re.sub(r"%%Page:\s*\d+\s+\d+\s*\n?", "", content)

            page_ps_contents.append((prolog, content))

        # Write combined multi-page PS file
        with open(filepath, "w", encoding="latin-1") as f:
            # DSC header - use letter page size for document bounding box
            # to ensure content isn't clipped regardless of figure positioning
            f.write("%!PS-Adobe-3.0\n")
            f.write(f"%%Pages: {len(page_ps_contents)}\n")
            f.write(f"%%BoundingBox: 0 0 {PS_DOC_WIDTH} {PS_DOC_HEIGHT}\n")
            f.write("%%Creator: GENE Diagnostics Tool (Python/matplotlib)\n")
            f.write(f"%%Title: {diag_name}\n")
            f.write("%%EndComments\n")

            # Empty prolog section (each page has its own)
            f.write("%%BeginProlog\n%%EndProlog\n")

            # Pages - each page includes its own font definitions
            # Note: We don't use save/restore around pages because font definitions
            # would be lost on restore (invalidrestore error). Each page's fonts
            # persist until the interpreter is done with the document.
            for i, (prolog, content) in enumerate(page_ps_contents, 1):
                f.write(f"%%Page: {i} {i}\n")
                # Include this page's font definitions (must be before gsave)
                if prolog:
                    f.write(prolog + "\n")
                # Shift content to the left (matplotlib adds some left margin)
                f.write("gsave\n")
                f.write("-36 0 translate\n")  # Move 0.5 inch (36 pts) to the left
                f.write(content)
                f.write("\ngrestore\n")
                f.write("showpage\n")

            # Trailer
            f.write("%%Trailer\n")
            f.write("%%EOF\n")

        print(f"wrote multi-page PS file: {filepath} ({len(page_ps_contents)} pages)")

    except Exception as e:
        print(f"unable to write multi-page PS file: {e}")
        import traceback

        traceback.print_exc()
        return None

    return filepath


def save_multipage_pdf(
    state: DiagState,
    figures: list[Any],
    diag_name: str,
    species: list[int] | None = None,
    suffix: str = "",
    dpi: int = 150,
) -> str | None:
    """Save multiple matplotlib figures to a single multi-page PDF file.

    Parameters
    ----------
    state : DiagState
    figures : list of matplotlib Figure objects
    diag_name : diagnostic name for filename
    species : species indices for filename labeling
    suffix : additional filename suffix
    dpi : resolution

    Returns
    -------
    Path to written file, or None on failure.
    """
    from matplotlib.backends.backend_pdf import PdfPages

    filename = build_filename(state, diag_name, species, suffix)
    filepath = filename + ".pdf"

    out_dir = os.path.dirname(filepath)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    try:
        with PdfPages(filepath) as pdf:
            for fig in figures:
                pdf.savefig(fig, dpi=dpi, bbox_inches="tight")
        print(f"wrote multi-page PDF: {filepath}")
    except Exception as e:
        print(f"unable to write multi-page PDF: {e}")
        return None

    return filepath


def _str_h5proof(s: str) -> str:
    """Make a string safe for use as an HDF5 dataset name.

    Mirrors IDL str_h5proof.
    """
    result = s.strip()
    # Replace characters that are problematic in HDF5 paths
    result = result.replace("/", "_")
    return result


def _h5_add_comments(h5file: Any, comment_lines: list[str]) -> None:
    """Add or extend comment lines in an HDF5 file.

    Mirrors IDL h5_add_commentlines.
    """
    if "comments" in h5file:
        existing = list(h5file["comments"][()])
        if isinstance(existing[0], bytes):
            existing = [c.decode() for c in existing]
        all_comments = existing + list(comment_lines)
        del h5file["comments"]
    else:
        all_comments = list(comment_lines)

    h5file.create_dataset("comments", data=all_comments)
