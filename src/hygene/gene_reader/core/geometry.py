"""Geometry I/O for GENE diagnostics.

Transpiled from IDL data_struct.pro: read_geometry, read_tracer_ff,
read_tracer_df, set_s_alpha, read_stell_dat, check_gridpoints.

Supports:
- s-alpha analytic geometry
- TRACER format (flux-tube and full-flux-surface)
- Old stell.dat format
- HDF5 and ASCII geometry files
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from hygene.gene_reader.core.state import DiagState, GeometryData


def set_s_alpha(state: DiagState, geom: GeometryData) -> None:
    """Set s-alpha model geometry coefficients.

    Transpiled from IDL set_s_alpha in data_struct.pro.
    """
    par = state.par

    theta = -math.pi * par.n_pol + np.arange(par.nz0) * par.dz
    arg = theta * par.shat - par.amhd * np.sin(theta)

    nz = par.nz0
    geom.gxx = np.ones(nz)
    geom.gxz = np.zeros(nz)
    geom.gxy = arg.copy()
    geom.gyy = arg**2 + 1.0
    geom.Bfield = 1.0 / (1.0 + par.trpeps * np.cos(theta))

    if par.trpeps != 0:
        geom.gyz = np.full(nz, 1.0 / (par.trpeps * par.major_R))
        geom.gzz = np.full(nz, 1.0 / (par.trpeps * par.major_R) ** 2)
    else:
        geom.gyz = np.zeros(nz)
        geom.gzz = np.zeros(nz)

    geom.dBdx = (
        -np.cos(theta) * geom.Bfield**2 / par.major_R
        if par.major_R != 0
        else np.zeros(nz)
    )
    geom.dBdy = np.zeros(nz)
    geom.dBdz = par.trpeps * np.sin(theta) / ((par.trpeps * np.cos(theta)) ** 2 + 1.0)

    geom.jacobian = 1.0 / geom.Bfield
    if par.norm08:
        if par.magn_geometry == "slab":
            geom.jacobian *= par.parscale
        else:
            geom.jacobian *= par.q0

    geom.R = np.zeros(nz)
    geom.Z = np.zeros(nz)
    geom.phi = np.zeros(nz)
    geom.c1 = np.zeros(nz)
    geom.c2 = np.zeros(nz)


def _read_tracer_ff_h5(h5file, par, geom: GeometryData) -> None:
    """Read flux-tube (kxky) geometry from HDF5 file."""
    import h5py

    with h5py.File(h5file, "r") as f:
        # Detect caret vs underscore naming
        metric_group = f["metric"]
        assert isinstance(metric_group, h5py.Group)
        metric_names = list(metric_group.keys())
        use_caret = any("^" in n for n in metric_names)
        sep = "^" if use_caret else "_"

        geom.gxx = np.asarray(f[f"metric/g{sep}xx"])
        geom.gxy = np.asarray(f[f"metric/g{sep}xy"])
        geom.gxz = np.asarray(f[f"metric/g{sep}xz"])
        geom.gyy = np.asarray(f[f"metric/g{sep}yy"])
        geom.gyz = np.asarray(f[f"metric/g{sep}yz"])
        geom.gzz = np.asarray(f[f"metric/g{sep}zz"])

        geom.Bfield = np.asarray(f["Bfield_terms/Bfield"])
        geom.dBdx = np.asarray(f["Bfield_terms/dBdx"])
        if "Bfield_terms/dBdy" in f:
            geom.dBdy = np.asarray(f["Bfield_terms/dBdy"])
        else:
            geom.dBdy = np.zeros_like(geom.Bfield)
        geom.dBdz = np.asarray(f["Bfield_terms/dBdz"])
        geom.jacobian = np.asarray(f["Bfield_terms/Jacobian"])

        if use_caret:
            shape_prefix = "shape/"
            geom.R = np.asarray(f[f"{shape_prefix}R"])
            geom.Z = np.asarray(f[f"{shape_prefix}Z"])
            geom.c1 = np.asarray(f[f"{shape_prefix}dxdR"])
            geom.c2 = np.asarray(f[f"{shape_prefix}dxdZ"])
        else:
            geom.R = (
                np.asarray(f["shape/g_R"])
                if "shape/g_R" in f
                else np.zeros_like(geom.Bfield)
            )
            geom.Z = (
                np.asarray(f["shape/g_Z"])
                if "shape/g_Z" in f
                else np.zeros_like(geom.Bfield)
            )
            geom.c1 = (
                np.asarray(f["shape/c_1"])
                if "shape/c_1" in f
                else np.zeros_like(geom.Bfield)
            )
            geom.c2 = (
                np.asarray(f["shape/c_2"])
                if "shape/c_2" in f
                else np.zeros_like(geom.Bfield)
            )

        geom.phi = (
            np.asarray(f["shape/phi"])
            if "shape/phi" in f
            else np.zeros_like(geom.Bfield)
        )

        if "metric/C_y" in f:
            geom.C_y = float(np.asarray(f["metric/C_y"]))
        if "metric/C_xy" in f:
            geom.C_xy = float(np.asarray(f["metric/C_xy"]))


def _read_tracer_ff_ascii(filepath: str, par, geom: GeometryData) -> None:
    """Read flux-tube geometry from ASCII TRACER file."""
    with open(filepath, "r") as fh:
        # Read all lines up to and including the namelist terminator
        # (``/`` or ``\``).  The IDL code does the same: it reads from
        # the beginning, extracts Cy/Cxy, and stops at the terminator.
        # Lines may or may not start with ``&``; extra key=value lines
        # like ``sign_Ip_CW`` are simply skipped.
        line = ""
        while True:
            line = fh.readline()
            if not line:
                break
            line = line.strip()
            if line.startswith("/") or line.startswith("\\"):
                break
            kv = line.split("=")
            if len(kv) == 2:
                key = kv[0].strip()
                val = kv[1].strip()
                if key == "Cy":
                    geom.C_y = float(val)
                elif key == "Cxy":
                    geom.C_xy = float(val)

        if par.norm08:
            # File has nz0 rows with 16 columns each: (gxx, gxy, gxz, gyy, ...)
            data = np.loadtxt(fh).reshape(par.nz0, 16).T  # Transpose to (16, nz0)
            geom.gxx = data[0]
            geom.gxy = data[1]
            geom.gxz = data[2]
            geom.gyy = data[3]
            geom.gyz = data[4]
            geom.gzz = data[5]
            geom.Bfield = data[6]
            geom.dBdx = data[7]
            geom.dBdy = data[8]
            geom.dBdz = data[9]
            geom.jacobian = data[10]
            geom.R = data[11]
            geom.phi = data[12]
            geom.Z = data[13]
            geom.c1 = data[14]
            geom.c2 = data[15]
        else:
            # File has nz0 rows with 8 columns each
            data = np.loadtxt(fh).reshape(par.nz0, 8).T  # Transpose to (8, nz0)
            geom.gxx = data[0]
            geom.gxy = data[1]
            geom.Bfield = data[3]
            geom.jacobian = data[6]


def _read_tracer_df_h5(h5file, par, geom: GeometryData) -> None:
    """Read full-flux-surface (sxky/sykx) geometry from HDF5."""
    import h5py

    with h5py.File(h5file, "r") as f:
        metric_group = f["metric"]
        assert isinstance(metric_group, h5py.Group)
        metric_names = list(metric_group.keys())
        use_caret = any("^" in n for n in metric_names)
        sep = "^" if use_caret else "_"

        geom.q = np.asarray(f["profile/q_prof"])
        geom.gxx = np.asarray(f[f"metric/g{sep}xx"])
        geom.gxy = np.asarray(f[f"metric/g{sep}xy"])
        geom.gxz = np.asarray(f[f"metric/g{sep}xz"])
        geom.gyy = np.asarray(f[f"metric/g{sep}yy"])
        geom.gyz = np.asarray(f[f"metric/g{sep}yz"])
        geom.gzz = np.asarray(f[f"metric/g{sep}zz"])
        geom.C_y = float(np.asarray(f["metric/C_y"]))
        geom.C_xy = float(np.asarray(f["metric/C_xy"]))
        geom.Bfield = np.asarray(f["Bfield_terms/Bfield"])
        geom.dBdx = np.asarray(f["Bfield_terms/dBdx"])
        if "Bfield_terms/dBdy" in f:
            geom.dBdy = np.asarray(f["Bfield_terms/dBdy"])
        else:
            geom.dBdy = np.zeros_like(geom.Bfield)
        geom.dBdz = np.asarray(f["Bfield_terms/dBdz"])
        geom.jacobian = np.asarray(f["Bfield_terms/Jacobian"])

        if par.magn_geometry != "circular":
            if use_caret:
                geom.R = np.asarray(f["shape/R"])
                geom.Z = np.asarray(f["shape/Z"])
                geom.c1 = np.asarray(f["shape/dxdR"])
                geom.c2 = np.asarray(f["shape/dxdZ"])
            else:
                geom.R = np.asarray(f["shape/geo_R"])
                geom.Z = np.asarray(f["shape/geo_Z"])
                geom.c1 = np.asarray(f["shape/c_1"])
                geom.c2 = np.asarray(f["shape/c_2"])


def _check_gridpoints_h5(h5file: str, nz0: int) -> bool:
    """Check if HDF5 geometry file has matching gridpoints."""
    import h5py

    with h5py.File(h5file, "r") as f:
        gridpoints = int(np.asarray(f["parameters/gridpoints"]))
    return gridpoints == nz0


def _check_gridpoints_ascii(filepath: str, nz0: int) -> bool:
    """Check if ASCII geometry file has matching gridpoints."""
    with open(filepath, "r") as fh:
        line = fh.readline().strip()
        if line.startswith("&"):
            # Namelist format: look for gridpoints key
            while line:
                if "gridpoints" in line:
                    parts = line.split("=")
                    if len(parts) >= 2:
                        gridpoints = int(parts[1].strip())
                        return gridpoints == nz0
                line = fh.readline().strip()
                if line.startswith("/") or line.startswith("\\"):
                    break
            return False
        else:
            # Old format: estimate from file size
            fh.seek(0, 2)
            size = fh.tell()
            gridpoints = size // 161
            return gridpoints == nz0


def read_geometry(state: DiagState) -> None:
    """Read geometry data and populate state.series.geom.

    Transpiled from IDL read_geometry in data_struct.pro.

    This function:
    1. Allocates geometry arrays based on local/global mode
    2. Reads geometry from file (or uses s-alpha analytic model)
    3. Normalizes the Jacobian
    4. Scales B-field by Bref
    """
    par = state.par

    # Allocate geometry structure
    geom = GeometryData()
    geom.q = par.q0

    if par.x_local and par.y_local:
        nz = par.nz0
        geom.gxx = np.zeros(nz)
        geom.gxy = np.zeros(nz)
        geom.gxz = np.zeros(nz)
        geom.gyy = np.zeros(nz)
        geom.gyz = np.zeros(nz)
        geom.gzz = np.zeros(nz)
        geom.Bfield = np.zeros(nz)
        geom.dBdx = np.zeros(nz)
        geom.dBdy = np.zeros(nz)
        geom.dBdz = np.zeros(nz)
        geom.jacobian = np.zeros(nz)
        geom.jac_norm = np.zeros(nz)
        geom.R = np.zeros(nz)
        geom.Z = np.zeros(nz)
        geom.phi = np.zeros(nz)
        geom.c1 = np.zeros(nz)
        geom.c2 = np.zeros(nz)
        if par.minor_r * par.x0 > 0:
            geom.C_y = par.x0 * par.minor_r / par.q0 if par.q0 != 0 else 1.0
        else:
            geom.C_y = 1.0
        geom.C_xy = 1.0
    elif not par.x_local:
        shape = (par.nx0, par.nz0)
        geom.q = np.full(par.nx0, par.q0)
        geom.gxx = np.zeros(shape)
        geom.gxy = np.zeros(shape)
        geom.gxz = np.zeros(shape)
        geom.gyy = np.zeros(shape)
        geom.gyz = np.zeros(shape)
        geom.gzz = np.zeros(shape)
        geom.Bfield = np.zeros(shape)
        geom.dBdx = np.zeros(shape)
        geom.dBdy = np.zeros(shape)
        geom.dBdz = np.zeros(shape)
        geom.jacobian = np.zeros(shape)
        geom.jac_norm = np.zeros(shape)
        geom.C_y = np.zeros(par.nx0)
        geom.C_xy = np.zeros(par.nx0)
        geom.R = np.zeros(shape)
        geom.Z = np.zeros(shape)
        geom.phi = np.zeros(shape)
        geom.c1 = np.zeros(shape)
        geom.c2 = np.zeros(shape)
    elif not par.y_local:
        shape = (par.ny0, par.nz0)
        geom.gxx = np.zeros(shape)
        geom.gxy = np.zeros(shape)
        geom.gxz = np.zeros(shape)
        geom.gyy = np.zeros(shape)
        geom.gyz = np.zeros(shape)
        geom.gzz = np.zeros(shape)
        geom.Bfield = np.zeros(shape)
        geom.dBdx = np.zeros(shape)
        geom.dBdy = np.zeros(shape)
        geom.dBdz = np.zeros(shape)
        geom.jacobian = np.zeros(shape)
        geom.jac_norm = np.zeros(shape)
        geom.R = np.zeros(shape)
        geom.Z = np.zeros(shape)
        geom.phi = np.zeros(shape)
        geom.c1 = np.zeros(shape)
        geom.c2 = np.zeros(shape)

    # Determine geometry file
    use_s_alpha = False
    geo_file = None

    if par.magn_geometry in ("s_alpha", "s-alpha", ""):
        use_s_alpha = True
    else:
        # Resolve geometry file using get_file_path (handles run suffixes).
        # IDL: get_file_path(STRSPLIT(par.magn_geometry,'.dat',/EXTRACT)[0], 0)
        # For 'tracer', use par.geomfile instead of magn_geometry.
        geo_name = par.geomfile if par.magn_geometry == "tracer" else par.magn_geometry
        geo_name = geo_name.replace(".dat", "")

        from hygene.gene_reader.io.file_path import FilePath
        from hygene.gene_reader.io.file_path import get_file_path as _get_fp

        geo_fp_result = _get_fp(geo_name, state, run=[0])
        geo_fp = (
            geo_fp_result if isinstance(geo_fp_result, FilePath) else geo_fp_result[0]
        )
        if geo_fp.exist:
            geo_file = geo_fp.path[0]
        else:
            # Fallback: try plain name without run suffix
            data_path = state.data_path
            if not data_path.endswith("/"):
                data_path += "/"
            candidates = [
                Path(data_path + geo_name + ".h5"),
                Path(data_path + geo_name),
                Path(data_path + geo_name + ".dat"),
            ]
            for candidate in candidates:
                if candidate.exists():
                    geo_file = str(candidate)
                    break

        if geo_file is None:
            print(f"Geometry file not found for {geo_name}, using s-alpha")
            use_s_alpha = True

    if use_s_alpha:
        set_s_alpha(state, geom)
    else:
        # Read geometry file
        assert geo_file is not None
        is_h5 = geo_file.endswith(".h5")

        if is_h5:
            gridpoints_ok = _check_gridpoints_h5(geo_file, par.nz0)
        else:
            gridpoints_ok = _check_gridpoints_ascii(geo_file, par.nz0)

        if not gridpoints_ok:
            print(f"Gridpoint mismatch in {geo_file}, using s-alpha")
            set_s_alpha(state, geom)
        else:
            if par.in_data == "kxky":
                if is_h5:
                    _read_tracer_ff_h5(geo_file, par, geom)
                else:
                    _read_tracer_ff_ascii(geo_file, par, geom)
            else:
                if is_h5:
                    _read_tracer_df_h5(geo_file, par, geom)
                else:
                    # ASCII full-flux-surface reading not implemented yet
                    print("ASCII full-flux-surface geometry not yet supported")
                    set_s_alpha(state, geom)

    # Normalize Jacobian
    if geom.jacobian is not None:
        jac_total = np.sum(geom.jacobian)
        n_elements = geom.jacobian.size
        if jac_total != 0:
            geom.jac_norm = geom.jacobian / jac_total * n_elements
        else:
            geom.jac_norm = np.ones_like(geom.jacobian)

    # Scale B-field by Bref
    if geom.Bfield is not None:
        geom.Bfield = geom.Bfield * state.series.Bref

    state.series.geom = geom
