"""Checkpoint (distribution function) reading library.

Transpiled from IDL chpt_lib.pro (322 lines). Contains functions for reading GENE
checkpoint files, which store the full distribution function g1 as a complex array of
shape (ni0, nkj0, nz0, nv0, nw0, n_spec).

Supports both legacy Fortran binary and HDF5 checkpoint formats.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from hygene.gene_reader.core.state import DiagState
from hygene.gene_reader.io.binary_reader import FortranBinaryReader
from hygene.gene_reader.io.file_path import FilePath, get_file_path
from hygene.gene_reader.lib.data_loop import call_diags
from hygene.gene_reader.lib.nrg_lib import time_renorm
from hygene.gene_reader.lib.tools import rm0es

# ---------------------------------------------------------------------------
# Renormalization
# ---------------------------------------------------------------------------


def chpt_renorm(state: DiagState, prec_single: bool = False) -> float:
    """Renormalization factor for checkpoint distribution function.

    Mirrors IDL chpt_renorm:
        rho_ref = sqrt(mref * Tref / Qref) / Bref
        v_ref = sqrt(Tref * Qref / mref)
        return 1.0 / (nref / v_ref^3 * rho_ref / Lref)

    Parameters
    ----------
    state : DiagState
    prec_single : if True, return as single precision

    Returns
    -------
    Multiplicative factor to convert code units -> physical.
    """
    s = state.series
    Lref = s.Lref
    mref = s.mref
    Tref = s.Tref  # eV
    nref = s.nref
    Qref = s.Qref
    Bref = s.Bref

    rho_ref = math.sqrt(mref * Tref / Qref) / Bref
    v_ref = math.sqrt(Tref * Qref / mref)

    value = 1.0 / (nref / v_ref**3 * rho_ref / Lref)

    if prec_single:
        value = float(np.float32(value))

    return value


# ---------------------------------------------------------------------------
# Checkpoint file path resolution
# ---------------------------------------------------------------------------


def get_chpt_filename(
    state: DiagState,
    run: list[int] | None = None,
) -> FilePath:
    """Resolve the checkpoint file path, with fallback to s_checkpoint.

    Mirrors IDL get_chpt_filename. Tries the standard 'checkpoint' name
    first (with run extension for scans), falls back to 's_checkpoint',
    and checks for empty files (size <= 6 bytes).

    Parameters
    ----------
    state : DiagState
    run : optional list of run indices

    Returns
    -------
    FilePath with resolved checkpoint path(s) and existence flag.
    """
    par = state.par
    h5_ext = ".h5" if par.chpt_h5 else ""

    file_chpt_result = get_file_path("checkpoint", state, run=run)
    file_chpt = (
        file_chpt_result
        if isinstance(file_chpt_result, FilePath)
        else file_chpt_result[0]
    )
    n_runs = len(file_chpt.path) if file_chpt.path else 0

    if file_chpt.exist:
        # Check for empty checkpoints and try s_checkpoint instead
        for irun in range(n_runs):
            chpt_path = Path(file_chpt.path[irun])
            if chpt_path.exists() and chpt_path.stat().st_size <= 6:
                temp_result = get_file_path("s_checkpoint", state, run=run)
                temp = (
                    temp_result if isinstance(temp_result, FilePath) else temp_result[0]
                )
                if temp.exist:
                    print("no valid checkpoint found; using s_checkpoint instead")
                    file_chpt.path[irun] = temp.path[0]
    else:
        # Try without run extension (default for non-scan runs)
        file_chpt.exist = True
        data_path = state.data_path
        if not data_path.endswith("/"):
            data_path += "/"

        for irun in range(n_runs):
            chpt_path = Path(file_chpt.path[irun])
            if not chpt_path.exists():
                # Try plain 'checkpoint' (no run label)
                plain_path = data_path + "checkpoint" + h5_ext
                plain = Path(plain_path)
                if not plain.exists() or plain.stat().st_size <= 6:
                    # Try s_checkpoint
                    s_path = data_path + "s_checkpoint" + h5_ext
                    s_plain = Path(s_path)
                    if s_plain.exists():
                        print("no valid checkpoint found; using s_checkpoint instead")
                        file_chpt.path[irun] = s_path
                    else:
                        file_chpt.path[irun] = plain_path
                else:
                    file_chpt.path[irun] = plain_path

                final_path = Path(file_chpt.path[irun])
                path_valid = final_path.exists() and final_path.stat().st_size > 6
                if par.chpt_h5 and path_valid:
                    try:
                        import h5py

                        path_valid = path_valid and h5py.is_hdf5(file_chpt.path[irun])
                    except ImportError:
                        pass
                file_chpt.exist = file_chpt.exist and path_valid

    return file_chpt


# ---------------------------------------------------------------------------
# Checkpoint time reading
# ---------------------------------------------------------------------------


def get_chpt_time(
    state: DiagState,
    run: int,
    get_n_steps: bool = False,
    first: bool = False,
    last: bool = False,
) -> float:
    """Read time from checkpoint file.

    Mirrors IDL get_chpt_time. Supports both binary (precision string +
    time array) and HDF5 (/dist/g_ with time attribute) formats.

    Parameters
    ----------
    state : DiagState
    run : run index
    get_n_steps : unused (checkpoints have 1 step)
    first : unused
    last : unused

    Returns
    -------
    Physical time value, or 0.0 on failure.
    """
    par = state.par
    series = state.series

    file_chpt = get_chpt_filename(state, run=[run])
    if not file_chpt.exist:
        print("no valid checkpoint file found")
        return 0.0

    t_renorm = time_renorm(state)
    chpt_path = file_chpt.path[0]

    # HDF5 path
    if par.chpt_h5:
        try:
            import h5py

            if not h5py.is_hdf5(chpt_path):
                print("no checkpoint file found")
                return 0.0

            with h5py.File(chpt_path, "r") as h5f:
                dset = h5f["dist/g_"]
                chpt_time = float(np.asarray(dset.attrs["time"]).flat[0])
                return chpt_time * t_renorm
        except Exception as exc:
            print(f"no checkpoint file found: {exc}")
            return 0.0

    # Binary path
    if not Path(chpt_path).exists():
        print("no checkpoint file found")
        return 0.0

    with open(chpt_path, "rb") as f:
        # Read precision string (6 bytes, wrapped in Fortran record markers)
        # Record: [4-byte marker][6 bytes 'SINGLE' or 'DOUBLE'][4-byte marker]
        marker_bytes = f.read(4)
        if len(marker_bytes) < 4:
            return 0.0
        leading = np.frombuffer(marker_bytes, dtype="<i4")[0]
        if series.swap_endian:
            leading = np.frombuffer(marker_bytes, dtype=">i4")[0]
        prec_str_bytes = f.read(int(leading))
        f.read(4)  # trailing marker

        chpt_prec = prec_str_bytes.decode("ascii", errors="replace").strip()
        print(f"checkpoint precision: {chpt_prec}")

        is_single = chpt_prec == "SINGLE"

        # Read time array (2 elements)
        # Fortran record: [marker][data][marker]
        marker_bytes = f.read(4)
        if len(marker_bytes) < 4:
            return 0.0
        endian = ">" if series.swap_endian else "<"
        leading = np.frombuffer(marker_bytes, dtype=f"{endian}i4")[0]

        dtype = f"{endian}f4" if is_single else f"{endian}f8"
        raw = f.read(int(leading))
        f.read(4)  # trailing marker

        time_arr = np.frombuffer(raw, dtype=dtype)
        if len(time_arr) < 1:
            return 0.0

        return float(time_arr[0]) * t_renorm


# ---------------------------------------------------------------------------
# chpt loop
# ---------------------------------------------------------------------------


def chpt_loop(
    state: DiagState,
    plugins: list,
) -> None:
    """Execute the checkpoint data loop.

    Mirrors IDL chpt_loop. Per run:
    1. Open checkpoint file (binary or HDF5)
    2. Read precision string (6 bytes: 'SINGLE' or 'DOUBLE')
    3. Read time, check if in [start_t, end_t]
    4. Read resolution: [ni0, nkj0, nz0, nv0, nw0, n_spec]
    5. Validate dimensions against parameters
    6. Read the full distribution g1 as complex array
    7. Apply chpt_renorm, store in state.chpt
    8. Call plugin loop, free, increment step_count

    Parameters
    ----------
    state : DiagState
    plugins : list of DiagnosticPlugin instances
    """
    par = state.par
    series = state.series

    # Free previous checkpoint data
    state.chpt = None

    run_labels = series.run_labels.split(",") if series.run_labels else []
    if not run_labels:
        print("Skipping chpt loop due to missing run labels")
        return

    file_chpt = get_chpt_filename(state)
    if not file_chpt.exist:
        print("Skipping chpt loop due to missing checkpoint file")
        return

    n_spec_sel = state.n_spec_sel
    spec_select = (
        state.spec_select if state.spec_select is not None else list(range(par.n_spec))
    )

    t_renorm = time_renorm(state)
    eps = np.finfo(np.float32).eps

    for run in range(len(run_labels)):
        run_label = run_labels[run]
        chpt_path = file_chpt.path[run]
        bool(par.prec_single[run]) if par.prec_single is not None else False

        # Open file
        h5f = None
        reader = None

        if par.chpt_h5:
            try:
                import h5py

                if not h5py.is_hdf5(chpt_path):
                    print(f"{chpt_path} does not exist")
                    return
                h5f = h5py.File(chpt_path, "r")
            except Exception:
                print(f"{chpt_path} does not exist")
                return
        else:
            if not Path(chpt_path).exists():
                print(f"{chpt_path} does not exist")
                return
            reader = FortranBinaryReader(chpt_path, swap_endian=series.swap_endian)
            reader.open()

        print(f"reading run {run_label}: chpt" + (" (HDF5)" if par.chpt_h5 else ""))

        chpt_prec_single = False
        chpt_time: float = 0.0

        # Read time and precision
        if par.chpt_h5 and h5f is not None:
            dset = h5f["dist/g_"]
            chpt_time = float(np.asarray(dset.attrs["time"]).flat[0])

            chpt_prec_str = str(dset.attrs.get("precision", "DOUBLE"))
            chpt_prec_single = chpt_prec_str.strip() == "SINGLE"
        elif reader is not None:
            # Read precision string record
            prec_raw = reader.read_record("S1")
            chpt_prec_str = prec_raw.tobytes().decode("ascii", errors="replace").strip()
            print(f"checkpoint precision: {chpt_prec_str}")
            chpt_prec_single = chpt_prec_str == "SINGLE"

            # Read time array
            time_arr = reader.read_real_record(single=chpt_prec_single)
            chpt_time = float(time_arr[0]) * t_renorm

        state.chpt_prec_single = chpt_prec_single

        # Check time range
        if chpt_time >= state.start_t * (1.0 - eps) and chpt_time <= state.end_t * (
            1.0 + eps
        ):
            print(f"time: {rm0es(chpt_time)}")

            # Read resolution
            ni0: int = par.nx0
            nkj0: int = par.nky0
            nz0: int = par.nz0
            nv0: int = par.nv0
            nw0: int = par.nw0
            n_spec: int = par.n_spec
            if par.chpt_h5 and h5f is not None:
                dset = h5f["dist/g_"]
                ni0 = int(np.asarray(dset.attrs["nx0"]).flat[0])
                nkj0 = int(np.asarray(dset.attrs["nky0"]).flat[0])
                nz0 = int(np.asarray(dset.attrs["nz0"]).flat[0])
                nv0 = int(np.asarray(dset.attrs["nv0"]).flat[0])
                nw0 = int(np.asarray(dset.attrs["nw0"]).flat[0])
                n_spec = int(np.asarray(dset.attrs["n_spec"]).flat[0])
            elif reader is not None:
                resolution = reader.read_int_record()
                if len(resolution) < 6:
                    print("invalid resolution record in checkpoint")
                    if reader is not None:
                        reader.close()
                    return
                ni0 = int(resolution[0])
                nkj0 = int(resolution[1])
                nz0 = int(resolution[2])
                nv0 = int(resolution[3])
                nw0 = int(resolution[4])
                n_spec = int(resolution[5])

            # Validate dimensions
            expected_ni0 = par.nx0 if par.y_local else par.ny0
            expected_nkj0 = par.nky0 if par.y_local else par.nkx0 // 2
            if ni0 != expected_ni0:
                print(
                    "WARNING: inconsistent 1st dim. size in checkpoint and parameters!"
                )
            if nkj0 != expected_nkj0:
                print(
                    "WARNING: inconsistent 2nd dim. size in checkpoint and parameters!"
                )
            if nz0 != par.nz0:
                print("WARNING: inconsistent nz0 in checkpoint and parameters!")
            if nv0 != par.nv0:
                print("WARNING: inconsistent nv0 in checkpoint and parameters!")
            if nw0 != par.nw0:
                print("WARNING: inconsistent nw0 in checkpoint and parameters!")
            if n_spec != par.n_spec:
                print("WARNING: inconsistent n_spec in checkpoint and parameters!")

            # Read the distribution function
            cdtype = np.complex64 if chpt_prec_single else np.complex128

            if n_spec_sel < n_spec:
                # Species selection: read selectively
                g1_dist = np.zeros((ni0, nkj0, nz0, nv0, nw0, n_spec_sel), dtype=cdtype)

                if par.chpt_h5 and h5f is not None:
                    dset = h5f["dist/g_"]
                    content = np.asarray(dset)  # compound or structured array

                    # h5py reads compound types as structured array with
                    # 'real' and 'imaginary' fields, or as complex directly
                    if np.iscomplexobj(content):
                        for isp_out, sp in enumerate(spec_select):
                            g1_dist[:, :, :, :, :, isp_out] = content[:, :, :, :, :, sp]
                    else:
                        # Compound type with real/imaginary fields
                        for isp_out, sp in enumerate(spec_select):
                            re = content["real"][:, :, :, :, :, sp]
                            im = content["imaginary"][:, :, :, :, :, sp]
                            g1_dist[:, :, :, :, :, isp_out] = (re + 1j * im).astype(
                                cdtype
                            )

                elif reader is not None:
                    # Binary: read species one at a time
                    prec_bytes = 4 if chpt_prec_single else 8
                    content_byte_size = 2 * prec_bytes * ni0 * nkj0 * nz0 * nv0 * nw0
                    # Fortran record size: 2 markers + data
                    content_byte_size + 2 * 4

                    isp_out = 0
                    for sp in range(n_spec):
                        if sp in spec_select:
                            # Read complex record for this species
                            raw = reader.read_complex_record(single=chpt_prec_single)
                            species_data = raw.reshape(
                                (ni0, nkj0, nz0, nv0, nw0), order="F"
                            )
                            g1_dist[:, :, :, :, :, isp_out] = species_data
                            isp_out += 1
                        else:
                            # Skip this species
                            reader.skip_record()

            else:
                # Read all species
                g1_dist = np.zeros((ni0, nkj0, nz0, nv0, nw0, n_spec), dtype=cdtype)

                if par.chpt_h5 and h5f is not None:
                    dset = h5f["dist/g_"]
                    content = np.asarray(dset)

                    if np.iscomplexobj(content):
                        g1_dist[:] = content
                    else:
                        g1_dist[:] = (
                            content["real"] + 1j * content["imaginary"]
                        ).astype(cdtype)

                elif reader is not None:
                    raw = reader.read_complex_record(single=chpt_prec_single)
                    total = ni0 * nkj0 * nz0 * nv0 * nw0 * n_spec
                    if raw.size == total:
                        g1_dist = raw.reshape(
                            (ni0, nkj0, nz0, nv0, nw0, n_spec), order="F"
                        )
                    else:
                        print(
                            f"checkpoint data size mismatch: expected {total}, "
                            f"got {raw.size}"
                        )

            # Apply renormalization
            g1_dist *= chpt_renorm(state, prec_single=chpt_prec_single)

            # Store on state
            state.chpt = g1_dist
            state.chpt_time = chpt_time

            call_diags(plugins, "loop")

            # Free checkpoint data
            state.chpt = None

            series.step_count += 1
            if state.progress_callback is not None:
                state.progress_callback(series.step_count, 0, "")

        # Close file
        if par.chpt_h5 and h5f is not None:
            h5f.close()
        elif reader is not None:
            reader.close()
