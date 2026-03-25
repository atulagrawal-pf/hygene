"""Processing of raw GENE simulation outputs into structured diagnostics."""

from __future__ import annotations

import contextlib
import io
from pathlib import Path

import numpy as np
from hygene import gene_types
from hygene.gene_reader.cli.runner import setup_state
from hygene.gene_reader.core.geometry import read_geometry
from hygene.gene_reader.core.grids import set_series_lengths
from hygene.gene_reader.core.normalization import set_reference_values
from hygene.gene_reader.core.parameters import read_par, read_species
from hygene.gene_reader.io.parameter_parser import parse_parameter_file
from hygene.gene_reader.lib.data_loop import call_diags
from hygene.gene_reader.lib.mom_lib import mom_loop
from hygene.gene_reader.plugins.base import DiagnosticPlugin, _convert_table_entry
from hygene.gene_reader.plugins.fluxspectra import FluxspectraPlugin
from hygene.nrg_io import (
    load_merged_nrg,
    merge_nrgfiles,
    nrg_species_to_scalar_time_series,
    read_nrgfile,
)


def _run_flux_spectra_diagnostic(
    data_path: Path,
    start_t: float = 0.0,
    end_t: float = 1e20,
    process_every_n_time_steps: int = 1,
    quiet: bool = True,
) -> list[tuple[str, gene_types.FluxSpectrumTimeSeries]]:
    """Run the fluxspectra diagnostic and return in-memory results."""
    state = setup_state(data_path=str(data_path), start_t=start_t, end_t=end_t)
    state.out_format = [False, False, False, False, False]
    state.res_steps = 1
    state.sparsefac = process_every_n_time_steps

    plugin = FluxspectraPlugin(state)
    plugin.selected = True
    plugin.set_external_vars()
    plugin.ext_vars["spectrum_2d"] = _convert_table_entry("1")
    plugins: list[DiagnosticPlugin] = [plugin]

    read_par(state, state.file_par.path)
    set_reference_values(state)
    read_geometry(state)
    set_series_lengths(state)

    if state.spec_select is None:
        state.spec_select = list(range(state.par.n_spec))
        state.n_spec_sel = state.par.n_spec
    elif state.n_spec_sel == 0:
        state.n_spec_sel = len(state.spec_select)

    selected = [p for p in plugins if p.selected]
    call_diags(selected, "init", quiet=True)
    state.series.step_count = 0
    redirect = (
        contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext()
    )
    with redirect:
        mom_loop(state, selected)

    plugin = plugins[0]
    iv = plugin.internal_vars

    time_data: list[float] = iv["time_data"]
    kxind: np.ndarray = iv["kxind"]
    kyind: np.ndarray = iv["kyind"]
    n_moms_base: int = iv["n_moms_base"]
    with_em: bool = iv["with_em"]
    momentum: int = iv["momentum"]
    spectrum_2d: int = iv.get("spectrum_2d", 0)

    n_notrap = (2 + momentum) * (1 + int(with_em))
    n_blocks = state.par.n_moms // n_moms_base if n_moms_base > 0 else 1

    spectx_all = np.array(iv["sumspectx_data"])
    specty_all = np.array(iv["sumspecty_data"])
    spectxy_all: np.ndarray | None = None
    if spectrum_2d and iv.get("sumspectxy_data"):
        spectxy_all = np.array(iv["sumspectxy_data"])

    spec_select = state.spec_select or list(range(state.par.n_spec))

    results: list[tuple[str, gene_types.FluxSpectrumTimeSeries]] = []
    for isp, sp in enumerate(spec_select):
        species = state.species[sp] if sp < len(state.species) else None
        sp_name = species.name if species else f"sp{sp}"

        simulation_times: list[float] = []
        flux_spectra: list[gene_types.FluxSpectrumData] = []

        for n_frame in range(len(time_data)):
            simulation_times.append(time_data[n_frame])

            sx = spectx_all[n_frame, :, :, isp]
            sy = specty_all[n_frame, :, :, isp]

            g_es_kx = np.zeros(sx.shape[0])
            q_es_kx = np.zeros(sx.shape[0])
            g_em_kx = np.zeros(sx.shape[0])
            q_em_kx = np.zeros(sx.shape[0])
            g_es_ky = np.zeros(sy.shape[0])
            q_es_ky = np.zeros(sy.shape[0])
            g_em_ky = np.zeros(sy.shape[0])
            q_em_ky = np.zeros(sy.shape[0])
            for j in range(n_blocks):
                g_es_kx += sx[:, n_notrap * j]
                q_es_kx += sx[:, n_notrap * j + 1]
                g_es_ky += sy[:, n_notrap * j]
                q_es_ky += sy[:, n_notrap * j + 1]
                if with_em:
                    g_em_kx += sx[:, n_notrap * j + 2]
                    q_em_kx += sx[:, n_notrap * j + 3]
                    g_em_ky += sy[:, n_notrap * j + 2]
                    q_em_ky += sy[:, n_notrap * j + 3]

            es_particle_2d = np.zeros((len(kxind), len(kyind)))
            es_heat_2d = np.zeros((len(kxind), len(kyind)))
            em_particle_2d = np.zeros((len(kxind), len(kyind)))
            em_heat_2d = np.zeros((len(kxind), len(kyind)))
            if spectxy_all is not None:
                sxy = spectxy_all[n_frame, :, :, :, isp]
                for j in range(n_blocks):
                    es_particle_2d += sxy[:, :, n_notrap * j]
                    es_heat_2d += sxy[:, :, n_notrap * j + 1]
                    if with_em:
                        em_particle_2d += sxy[:, :, n_notrap * j + 2]
                        em_heat_2d += sxy[:, :, n_notrap * j + 3]

            flux_spectra.append(
                gene_types.FluxSpectrumData(
                    radial_wave_number_grid=kxind,
                    radial_electrostatic_particle_flux=g_es_kx,
                    radial_electrostatic_heat_flux=q_es_kx,
                    binormal_wave_number_grid=kyind,
                    binormal_electrostatic_particle_flux=g_es_ky,
                    binormal_electrostatic_heat_flux=q_es_ky,
                    two_dim_electrostatic_particle_flux=es_particle_2d,
                    two_dim_electrostatic_heat_flux=es_heat_2d,
                    radial_electromagnetic_particle_flux=g_em_kx,
                    radial_electromagnetic_heat_flux=q_em_kx,
                    binormal_electromagnetic_particle_flux=g_em_ky,
                    binormal_electromagnetic_heat_flux=q_em_ky,
                    two_dim_electromagnetic_particle_flux=em_particle_2d,
                    two_dim_electromagnetic_heat_flux=em_heat_2d,
                )
            )

        results.append(
            (
                sp_name,
                gene_types.FluxSpectrumTimeSeries(
                    simulation_times=simulation_times,
                    flux_spectra=flux_spectra,
                ),
            )
        )

    return results


def _run_moment_spectra_diagnostic(
    data_path: Path,
    start_t: float = 0.0,
    end_t: float = 1e20,
    process_every_n_time_steps: int = 1,
) -> list[tuple[str, gene_types.MomentSpectrumTimeSeries]]:
    """Run the moment spectra diagnostic and return in-memory results."""
    from hygene.gene_reader.standalone import momspectra

    result = momspectra.compute_moment_spectra(
        data_path,
        start_t=start_t,
        end_t=end_t,
        sparsefac=process_every_n_time_steps,
    )

    species_results: list[tuple[str, gene_types.MomentSpectrumTimeSeries]] = []

    if not result.steps:
        return species_results

    n_species = len(result.steps[0].species)
    for isp in range(n_species):
        sp_name = result.steps[0].species[isp].name
        simulation_times: list[float] = []
        moment_spectra_list: list[gene_types.MomentSpectrumData] = []

        for step in result.steps:
            simulation_times.append(step.time)
            sp = step.species[isp]

            moment_spectra_list.append(
                gene_types.MomentSpectrumData(
                    radial_wave_number_grid=result.kx,
                    binormal_wave_number_grid=result.ky,
                    radial_squared_density=sp.spectra_kx["n"],
                    radial_squared_parallel_velocity=sp.spectra_kx["u_par"],
                    radial_squared_parallel_temperature=sp.spectra_kx["T_par"],
                    radial_squared_perpendicular_temperature=sp.spectra_kx["T_perp"],
                    binormal_squared_density=sp.spectra_ky["n"],
                    binormal_squared_parallel_velocity=sp.spectra_ky["u_par"],
                    binormal_squared_parallel_temperature=sp.spectra_ky["T_par"],
                    binormal_squared_perpendicular_temperature=sp.spectra_ky["T_perp"],
                    two_dim_squared_density=sp.spectra_kxy["n"],
                    two_dim_squared_parallel_velocity=sp.spectra_kxy["u_par"],
                    two_dim_squared_parallel_temperature=sp.spectra_kxy["T_par"],
                    two_dim_squared_perpendicular_temperature=sp.spectra_kxy["T_perp"],
                )
            )

        species_results.append(
            (
                sp_name,
                gene_types.MomentSpectrumTimeSeries(
                    simulation_times=simulation_times,
                    moment_spectra=moment_spectra_list,
                ),
            )
        )

    return species_results


def _run_field_spectra_diagnostic(
    data_path: Path,
    start_t: float = 0.0,
    end_t: float = 1e20,
    process_every_n_time_steps: int = 1,
) -> gene_types.FieldSpectrumTimeSeries | None:
    """Run the field spectra diagnostic and return in-memory results."""
    from hygene.gene_reader.standalone import fieldspectra

    result = fieldspectra.compute_field_spectra(
        data_path,
        start_t=start_t,
        end_t=end_t,
        sparsefac=process_every_n_time_steps,
    )

    if not result.steps:
        return None

    simulation_times: list[float] = []
    field_spectra_list: list[gene_types.FieldSpectrumData] = []

    for step in result.steps:
        simulation_times.append(step.time)

        apar_kx = step.spectra_kx.get("Apar")
        apar_ky = step.spectra_ky.get("Apar")
        apar_kxy = step.spectra_kxy.get("Apar")
        bpar_kx = step.spectra_kx.get("Bpar")
        bpar_ky = step.spectra_ky.get("Bpar")
        bpar_kxy = step.spectra_kxy.get("Bpar")

        field_spectra_list.append(
            gene_types.FieldSpectrumData(
                available_fields=result.available_fields,
                radial_wave_number_grid=result.kx,
                binormal_wave_number_grid=result.ky,
                radial_squared_phi=step.spectra_kx["phi"],
                binormal_squared_phi=step.spectra_ky["phi"],
                two_dim_squared_phi=step.spectra_kxy["phi"],
                radial_squared_apar=apar_kx,
                binormal_squared_apar=apar_ky,
                two_dim_squared_apar=apar_kxy,
                radial_squared_bpar=bpar_kx,
                binormal_squared_bpar=bpar_ky,
                two_dim_squared_bpar=bpar_kxy,
            )
        )

    return gene_types.FieldSpectrumTimeSeries(
        simulation_times=simulation_times,
        field_spectra=field_spectra_list,
    )


def _read_species_names(data_path: Path) -> list[str]:
    """Read species names from the GENE parameter file in a data directory."""
    from hygene.gene_reader.core.parameters import read_species
    from hygene.gene_reader.io.parameter_parser import parse_parameter_file

    for candidate in ["parameters.dat", "parameters"]:
        par_file = data_path / candidate
        if par_file.exists():
            sections = parse_parameter_file(par_file)
            return [sp.name for sp in read_species(sections)]

    raise FileNotFoundError(f"No parameter file found in {data_path}")


def process_raw_gene_outputs(
    gene_output_dir: Path,
    start_t: float = 0.0,
    end_t: float = 1e20,
    process_every_n_time_steps: int = 1,
    quiet: bool = True,
    permanent_storage_link: str | None = None,
) -> gene_types.GeneProcessedData:
    """Process a GENE output directory into structured diagnostic data.

    Reads species information from the GENE parameter file, runs the flux
    spectra diagnostic in-memory via gene_reader, and combines it with the
    nrg file to build a GeneProcessedData object.

    Args:
        gene_output_dir: Path to the GENE output directory.
        start_t: Start of the analysis time window.
        end_t: End of the analysis time window.
        process_every_n_time_steps: Only process every Nth time step.
        quiet: Suppress progress output from the data loop.
        permanent_storage_link: Optional storage link for traceability.
    """
    spectra_results = _run_flux_spectra_diagnostic(
        gene_output_dir,
        start_t=start_t,
        end_t=end_t,
        process_every_n_time_steps=process_every_n_time_steps,
        quiet=quiet,
    )
    moment_results = _run_moment_spectra_diagnostic(
        gene_output_dir,
        start_t=start_t,
        end_t=end_t,
        process_every_n_time_steps=process_every_n_time_steps,
    )
    field_spectrum_ts = _run_field_spectra_diagnostic(
        gene_output_dir,
        start_t=start_t,
        end_t=end_t,
        process_every_n_time_steps=process_every_n_time_steps,
    )
    species_names = _read_species_names(gene_output_dir)

    nrg_data = load_merged_nrg(gene_output_dir)
    n_species = nrg_data.shape[0]

    species_data: list[gene_types.GeneSpeciesData] = []

    for species_idx, (_, flux_spectrum_ts) in enumerate(spectra_results):
        if species_idx >= n_species:
            raise ValueError(
                f"Species index {species_idx} out of range for nrg data "
                f"with {n_species} species"
            )

        species_name = (
            species_names[species_idx]
            if species_idx < len(species_names)
            else f"sp{species_idx}"
        )

        scalar_ts = nrg_species_to_scalar_time_series(nrg_data[species_idx])

        moment_spectrum_ts = (
            moment_results[species_idx][1]
            if species_idx < len(moment_results)
            else gene_types.MomentSpectrumTimeSeries(
                simulation_times=[],
                moment_spectra=[],
            )
        )

        species_data.append(
            gene_types.GeneSpeciesData(
                name=species_name,
                scalar_time_series=scalar_ts,
                flux_spectrum_time_series=flux_spectrum_ts,
                moment_spectrum_time_series=moment_spectrum_ts,
            )
        )

    return gene_types.GeneProcessedData(
        species_data=species_data,
        permanent_storage_link=permanent_storage_link,
        field_spectrum_time_series=field_spectrum_ts,
    )
