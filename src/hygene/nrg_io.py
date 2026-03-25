"""Utilities for reading GENE nrg files and computing autocorrelation times."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from hygene._types import NpOrJaxArray, ScalarFloat
from hygene.gene_types import (
    FluxSpectrumTimeSeries,
    GeneProcessedData,
    GeneSpeciesData,
    MomentSpectrumTimeSeries,
    ScalarTimeSeries,
)


def find_nearest(array: NpOrJaxArray, value: ScalarFloat) -> int:
    return int(np.abs(np.asarray(array) - value).argmin())


def read_nrgfile(filename: Path) -> NpOrJaxArray:
    r"""Reads a GENE nrg file and returns it as array of dimension
    (n_species,n_timesteps,11).

    The last index represents the following
    (normalised, volume-averaged) quantities:
    0: time of the time trace
    1: squared density fluctuations
    2: squared parallel velocity fluctuations
    3: squared parallel temperature fluctuations
    4: squared perpendicular temperature fluctuations
    5: electrostatic particle flux
    6: electromagnetic particle flux
    7: electrostatic heat flux
    8: electromagnetic heat flux
    9: electrostatic momentum flux
    10: electromagnetic momentum flux
    """
    lines = Path(filename).read_text().splitlines()
    splits = [line.split() for line in lines]

    nspec = next(
        i for i, toks in enumerate(splits[1:], start=1) if len(toks) == 1
    ) - 1

    time_indices = [i for i, toks in enumerate(splits) if len(toks) == 1]

    blocks = []
    for ti in time_indices:
        t = float(splits[ti][0])
        data = np.array([list(map(float, splits[ti + 1 + j])) for j in range(nspec)])
        tcol = np.full((nspec, 1), t)
        blocks.append(np.hstack((tcol, data)))

    arr = np.stack(blocks, axis=0).transpose(1, 0, 2)
    return arr


def merge_nrgfiles(nrg1: NpOrJaxArray, nrg2: NpOrJaxArray) -> NpOrJaxArray:
    r"""Merge two nrg files into one.

    If they have overlapping times, the values of the second file will be used in the
    merged timetrace.
    """
    if nrg1[0, 0, 0] >= nrg2[0, -1, 0]:
        tmpnrg1 = np.transpose(np.copy(nrg2), (1, 2, 0))
        tmpnrg2 = np.transpose(np.copy(nrg1), (1, 2, 0))
    else:
        tmpnrg1 = np.transpose(np.copy(nrg1), (1, 2, 0))
        tmpnrg2 = np.transpose(np.copy(nrg2), (1, 2, 0))

    tstart2 = tmpnrg2[0, 0, 0]
    tind = find_nearest(tmpnrg1[:, 0, 0], tstart2)
    mergednrg = np.transpose(np.vstack((tmpnrg1[:tind, :, :], tmpnrg2)), (2, 0, 1))
    return mergednrg


def mytrapz(y: NpOrJaxArray, t: NpOrJaxArray) -> float:
    """Integrate y(t) over normalized time between 0 and 1 via the trapezoid rule."""
    y = np.real_if_close(y)
    t = np.asarray(t)
    if t.size == 1:
        return float(y.squeeze(0))
    if y.shape[0] != t.size:
        raise ValueError("y and t must have the same length along axis=0")
    return np.trapezoid(y, x=t, axis=0) / (t[-1] - t[0])


def autocorrelation_time_1d(data: NpOrJaxArray, time: NpOrJaxArray) -> float:
    r"""Computes the autocorrelation time of a 1d array.

    Args:
        data: The correlated input data.
        time: The sample times over which the data is sampled.
    Returns:
        Correlation time.
    """
    meanvar = mytrapz(data, time)
    datacopy = data - meanvar
    result = np.correlate(datacopy, datacopy, mode="full")
    result = result[int(result.size / 2) :]
    overe = np.squeeze(np.where(result > np.exp(-1) * result[0]))
    if overe.size <= 1:
        corrtime = 0
    else:
        cort_ind = np.array_split(overe, np.where(np.diff(overe) != 1)[0] + 1)[0][-1]
        corrtime = time[cort_ind] - time[0]
    return float(corrtime * np.exp(1))


def nrg_species_to_scalar_time_series(
    nrg_species: NpOrJaxArray,
) -> ScalarTimeSeries:
    """Convert a single-species nrg array to a ScalarTimeSeries.

    Args:
        nrg_species: Array of shape (n_timesteps, 11) from read_nrgfile.
    """
    return ScalarTimeSeries(
        times=np.asarray(nrg_species[:, 0]),
        squared_density_fluctuations=np.asarray(nrg_species[:, 1]),
        squared_parallel_velocity_fluctuations=np.asarray(nrg_species[:, 2]),
        squared_parallel_temperature_fluctuations=np.asarray(nrg_species[:, 3]),
        squared_perpendicular_temperature_fluctuations=np.asarray(nrg_species[:, 4]),
        electrostatic_particle_flux=np.asarray(nrg_species[:, 5]),
        electromagnetic_particle_flux=np.asarray(nrg_species[:, 6]),
        electrostatic_heat_flux=np.asarray(nrg_species[:, 7]),
        electromagnetic_heat_flux=np.asarray(nrg_species[:, 8]),
        electrostatic_momentum_flux=np.asarray(nrg_species[:, 9]),
        electromagnetic_momentum_flux=np.asarray(nrg_species[:, 10]),
    )


def load_merged_nrg(gene_output_dir: Path) -> NpOrJaxArray:
    """Load and merge all nrg segments from a GENE output directory.

    Reads continuation files (``nrg_01``, ``nrg_02``, …) followed by the
    primary ``nrg.dat`` file, then merges them in ascending time order.
    """
    continuation_files = sorted(
        (f for f in gene_output_dir.glob("nrg_*") if f.name[len("nrg_") :].isdigit()),
        key=lambda p: int(p.name[len("nrg_") :]),
    )
    dat_file = gene_output_dir / "nrg.dat"
    all_files = continuation_files + ([dat_file] if dat_file.exists() else [])
    if not all_files:
        raise FileNotFoundError(f"No nrg file found in {gene_output_dir}")
    merged = read_nrgfile(all_files[0])
    for f in all_files[1:]:
        merged = merge_nrgfiles(merged, read_nrgfile(f))
    return merged


def load_gene_data_from_nrg(
    gene_output_dir: Path,
    species_names: list[str] | None = None,
) -> GeneProcessedData:
    """Load GENE data from nrg.dat files only.

    This is a lightweight loader that reads only nrg files. For full spectra
    processing (flux, moment, field spectra), use gene_processing.process_raw_gene_outputs.

    Args:
        gene_output_dir: Path to the GENE output directory.
        species_names: Optional species names. If None, uses generic labels.
    """
    nrg_data = load_merged_nrg(gene_output_dir)
    n_species = nrg_data.shape[0]

    if species_names is None:
        species_names = [f"species_{i}" for i in range(n_species)]

    species_data = []
    for i in range(n_species):
        scalar_ts = nrg_species_to_scalar_time_series(nrg_data[i])
        species_data.append(
            GeneSpeciesData(
                name=species_names[i],
                scalar_time_series=scalar_ts,
                flux_spectrum_time_series=FluxSpectrumTimeSeries(
                    simulation_times=[], flux_spectra=[]
                ),
                moment_spectrum_time_series=MomentSpectrumTimeSeries(
                    simulation_times=[], moment_spectra=[]
                ),
            )
        )

    return GeneProcessedData(species_data=species_data)
