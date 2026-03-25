"""File path resolution for GENE data files.

Transpiled from IDL get_file_path in tools.pro.

GENE uses several naming conventions for data files depending on the code version and
run configuration. This module detects the convention from the parameter files and
resolves paths for any data type.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

from hygene.gene_reader.core.state import DiagState


class FileNameFormat(IntEnum):
    """File naming convention detected from parameter file layout."""

    UNKNOWN = -1
    DAT_SUFFIX = 0  # parameters.dat -> {name}.dat
    NAME_RUN = 1  # parameters_{run} -> {name}_{run}
    RUN_NAME = 2  # {run}_parameters -> {run}_{name}
    PARNEW_RUN = 3  # parnew_{run} -> {name1}{name2}_{run}
    SUBDIR = 4  # run_{run}/parameters.dat -> run_{run}/{name}.dat
    PARNEW_DAT = 5  # parnew.dat -> {name1}{name2}.dat
    CONTINUATION = 6  # no parameter file; {name}_{label} continuation files


@dataclass
class FilePath:
    """Resolved file path with existence check."""

    exist: bool
    path: list[str]


def detect_filename_format(
    data_path: str, run_labels: list[str]
) -> list[FileNameFormat]:
    """Detect the file naming convention for each run.

    Looks for parameter files in various naming patterns to determine
    which convention was used.

    Parameters
    ----------
    data_path : path to data directory (with trailing /)
    run_labels : list of run label strings

    Returns
    -------
    list of FileNameFormat, one per run
    """
    dp = Path(data_path)
    formats = []

    for label in run_labels:
        fmt = FileNameFormat.UNKNOWN

        if label not in ("act", "dat"):
            candidates = [
                (dp / f"parameters_{label}", FileNameFormat.NAME_RUN),
                (dp / f"{label}_parameters", FileNameFormat.RUN_NAME),
                (dp / f"parnew_{label}", FileNameFormat.PARNEW_RUN),
                (dp / f"run_{label}" / "parameters.dat", FileNameFormat.SUBDIR),
            ]
            for path, candidate_fmt in candidates:
                if path.exists() and path.stat().st_size > 0:
                    fmt = candidate_fmt
                    break

            if fmt == FileNameFormat.UNKNOWN:
                # Continuation labels (e.g. "01", "02") have no parameter file;
                # probe nrg_{label} as a reliable indicator.
                nrg_path = dp / f"nrg_{label}"
                if nrg_path.exists() and nrg_path.stat().st_size > 0:
                    fmt = FileNameFormat.CONTINUATION
        else:
            candidates = [
                (dp / "parameters.dat", FileNameFormat.DAT_SUFFIX),
                (dp / "parameters", FileNameFormat.DAT_SUFFIX),  # no extension
                (dp / "parnew.dat", FileNameFormat.PARNEW_DAT),
            ]
            for path, candidate_fmt in candidates:
                if path.exists() and path.stat().st_size > 0:
                    fmt = candidate_fmt
                    break

        formats.append(fmt)

    return formats


def get_file_path(
    name: str | list[str],
    state: DiagState,
    run: list[int] | None = None,
    set_fmt: bool = False,
) -> FilePath | list[FilePath]:
    """Resolve file path(s) for a given data type.

    Parameters
    ----------
    name : data file type name, e.g. 'field', 'mom_ions', 'nrg'
           Can be a list for multiple file types.
    state : DiagState with series info
    run : optional list of run indices. If None, uses all runs.
    set_fmt : if True, detect format from parameter files (first call)

    Returns
    -------
    FilePath or list[FilePath]
    """
    series = state.series
    run_labels = series.run_labels.split(",") if series.run_labels else []

    if not run_labels:
        if isinstance(name, list):
            return [FilePath(exist=False, path=[]) for _ in name]
        return FilePath(exist=False, path=[])

    data_path = state.data_path
    if not data_path.endswith("/"):
        data_path += "/"

    if run is None:
        run = list(range(len(run_labels)))

    run_strs = [run_labels[r] for r in run]
    len(run_strs)

    if set_fmt:
        detected_fmts = detect_filename_format(data_path, run_labels)
        series.filename_fmt = detected_fmts
        # For set_fmt mode, resolve parameter file paths
        paths = []
        for j, label in enumerate(run_strs):
            fmt = (
                detected_fmts[run[j]]
                if j < len(detected_fmts)
                else FileNameFormat.UNKNOWN
            )
            path = _resolve_path(data_path, "parameters", label, fmt, False)
            # For DAT_SUFFIX format with "act" label, also check "parameters"
            # (no extension)
            if (
                not Path(path).exists()
                and label == "act"
                and fmt == FileNameFormat.DAT_SUFFIX
            ):
                alt_path = f"{data_path}parameters"
                if Path(alt_path).exists():
                    path = alt_path
            paths.append(path)
        all_exist = all(Path(p).exists() for p in paths)
        result = FilePath(exist=all_exist, path=paths)
        state.file_par.path = paths
        state.file_par.exist = all_exist
        return result

    # Determine h5 extension
    h5_names = {"fie", "mom", "vsp", "che", "pro", "s_c"}
    if state.par.geomfile:
        h5_names.add(state.par.geomfile[:3])
    if state.par.magn_geometry:
        h5_names.add(state.par.magn_geometry[:3])

    names = [name] if isinstance(name, str) else name
    results = []

    for nm in names:
        use_h5 = state.par.write_h5 and nm[:3] in h5_names
        paths = []
        for j, label in enumerate(run_strs):
            fmt_idx = run[j]
            stored_fmts = series.filename_fmt
            if stored_fmts and fmt_idx < len(stored_fmts):
                fmt = FileNameFormat(stored_fmts[fmt_idx])
            else:
                fmt = FileNameFormat.DAT_SUFFIX
            path = _resolve_path(data_path, nm, label, fmt, use_h5)
            paths.append(path)

        all_exist = all(Path(p).exists() and Path(p).stat().st_size > 0 for p in paths)
        results.append(FilePath(exist=all_exist, path=paths))

    if isinstance(name, str):
        return results[0]
    return results


def _resolve_path(
    data_path: str,
    name: str,
    run_label: str,
    fmt: FileNameFormat,
    use_h5: bool,
) -> str:
    """Resolve a single file path based on naming convention."""
    h5ext = ".h5" if use_h5 else ""

    if fmt == FileNameFormat.DAT_SUFFIX:
        return f"{data_path}{name}.dat{h5ext}"
    elif fmt == FileNameFormat.NAME_RUN:
        return f"{data_path}{name}_{run_label}{h5ext}"
    elif fmt == FileNameFormat.RUN_NAME:
        return f"{data_path}{run_label}_{name}{h5ext}"
    elif fmt == FileNameFormat.PARNEW_RUN:
        # For old format: split name on underscore and join
        parts = name.split("_")
        if len(parts) == 2:
            return f"{data_path}{parts[0]}{parts[1]}_{run_label}{h5ext}"
        return f"{data_path}{name}_{run_label}{h5ext}"
    elif fmt == FileNameFormat.SUBDIR:
        return f"{data_path}run_{run_label}/{name}.dat{h5ext}"
    elif fmt == FileNameFormat.PARNEW_DAT:
        parts = name.split("_")
        if len(parts) == 2:
            return f"{data_path}{parts[0]}{parts[1]}.dat{h5ext}"
        return f"{data_path}{name}.dat{h5ext}"
    elif fmt == FileNameFormat.CONTINUATION:
        return f"{data_path}{name}_{run_label}{h5ext}"
    else:
        return f"{data_path}{name}.dat{h5ext}"
