"""HDF5 data reading for GENE diagnostics.

Reads field, momentum, energy, and other diagnostic data from GENE HDF5 output files.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def read_h5_dataset(filepath: str | Path, dataset_path: str) -> np.ndarray:
    """Read a single dataset from an HDF5 file.

    Parameters
    ----------
    filepath : path to .h5 file
    dataset_path : HDF5 internal path, e.g. 'field/phi'

    Returns
    -------
    numpy array with dataset contents
    """
    import h5py

    with h5py.File(filepath, "r") as f:
        return np.asarray(f[dataset_path])


def read_h5_attribute(filepath: str | Path, path: str, attr_name: str) -> Any:
    """Read an attribute from an HDF5 file."""
    import h5py

    with h5py.File(filepath, "r") as f:
        obj = f[path]
        return obj.attrs[attr_name]


def list_h5_datasets(filepath: str | Path, group: str = "/") -> list[str]:
    """List all dataset names in an HDF5 group."""
    import h5py

    datasets = []
    with h5py.File(filepath, "r") as f:

        def _visitor(name, obj):
            if isinstance(obj, h5py.Dataset):
                datasets.append(name)

        group_obj = f[group]
        assert isinstance(group_obj, h5py.Group)
        group_obj.visititems(_visitor)
    return datasets


def get_h5_timesteps(filepath: str | Path, data_type: str = "field") -> int:
    """Get the number of time steps in an HDF5 diagnostic file.

    Parameters
    ----------
    filepath : path to .h5 file
    data_type : 'field', 'mom', 'vsp', etc.

    Returns
    -------
    Number of time steps stored
    """
    import h5py

    with h5py.File(filepath, "r") as f:
        if f"{data_type}/time" in f:
            time_ds = f[f"{data_type}/time"]
            assert isinstance(time_ds, h5py.Dataset)
            return time_ds.shape[0]
        # Try counting numbered datasets
        count = 0
        while f"{data_type}/{count}" in f:
            count += 1
        return count


def read_h5_field_step(
    filepath: str | Path,
    step: int,
    field_name: str = "phi",
) -> tuple[np.ndarray, float]:
    """Read a single field time step from HDF5.

    Parameters
    ----------
    filepath : path to field .h5 file
    step : time step index
    field_name : 'phi', 'apar', 'bpar'

    Returns
    -------
    (data, time) tuple
    """
    import h5py

    with h5py.File(filepath, "r") as f:
        time_ds = f["field/time"]
        time = float(np.asarray(time_ds)[step])

        # Data layout: field/{step}/{field_name} or field/phi[step,...]
        step_key = f"field/{step}/{field_name}"
        if step_key in f:
            data = np.asarray(f[step_key])
        else:
            # Alternative: single dataset with step as first index
            data = np.asarray(f[f"field/{field_name}"])[step]

        return data, time


def read_h5_mom_step(
    filepath: str | Path,
    step: int,
    species_name: str,
    mom_name: str = "density",
) -> tuple[np.ndarray, float]:
    """Read a single moment time step from HDF5.

    Parameters
    ----------
    filepath : path to mom .h5 file
    step : time step index
    species_name : species name string
    mom_name : moment name ('density', 'velocity', etc.)

    Returns
    -------
    (data, time) tuple
    """
    import h5py

    with h5py.File(filepath, "r") as f:
        prefix = f"mom_{species_name}"
        time = float(np.asarray(f[f"{prefix}/time"])[step])

        step_key = f"{prefix}/{step}/{mom_name}"
        if step_key in f:
            data = np.asarray(f[step_key])
        else:
            data = np.asarray(f[f"{prefix}/{mom_name}"])[step]

        return data, time


def is_hdf5(filepath: str | Path) -> bool:
    """Check if a file is valid HDF5."""
    import h5py

    try:
        return h5py.is_hdf5(filepath)
    except Exception:
        return False
