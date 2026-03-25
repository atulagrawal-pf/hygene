"""Types for processed GENE gyrokinetic simulation outputs."""

from __future__ import annotations

import pydantic
from jaxtyping import Float

from hygene._types import NpOrJaxArray


class FluxSpectrumData(pydantic.BaseModel):
    """Flux spectra at a single time step for a single species.

    Contains one-dimensional spectra for radial and binormal fluxes, as well as the full
    two-dimensional spectra.

    This class can be used to represent a snapshot of the spectrum in time or it could
    be associated to a time-averaged spectrum.
    """

    model_config = pydantic.ConfigDict(arbitrary_types_allowed=True)

    radial_wave_number_grid: Float[NpOrJaxArray, " n_kx"]
    """The kx values from GENE."""

    binormal_wave_number_grid: Float[NpOrJaxArray, " n_ky"]
    """The ky values from GENE."""

    radial_electrostatic_particle_flux: Float[NpOrJaxArray, " n_kx"]
    """Radial electrostatic particle flux spectrum."""

    radial_electrostatic_heat_flux: Float[NpOrJaxArray, " n_kx"]
    """Radial electrostatic heat flux spectrum."""

    binormal_electrostatic_particle_flux: Float[NpOrJaxArray, " n_ky"]
    """Binormal electrostatic particle flux spectrum."""

    binormal_electrostatic_heat_flux: Float[NpOrJaxArray, " n_ky"]
    """Binormal electrostatic heat flux spectrum."""

    two_dim_electrostatic_particle_flux: Float[NpOrJaxArray, "n_kx n_ky"]
    """Two-dimensional particle flux spectrum."""

    two_dim_electrostatic_heat_flux: Float[NpOrJaxArray, "n_kx n_ky"]
    """Two-dimensional electrostatic heat flux spectrum."""

    radial_electromagnetic_particle_flux: Float[NpOrJaxArray, " n_kx"]
    """Radial electromagnetic particle flux spectrum."""

    radial_electromagnetic_heat_flux: Float[NpOrJaxArray, " n_kx"]
    """Radial electromagnetic heat flux spectrum."""

    binormal_electromagnetic_particle_flux: Float[NpOrJaxArray, " n_ky"]
    """Binormal electromagnetic particle flux spectrum."""

    binormal_electromagnetic_heat_flux: Float[NpOrJaxArray, " n_ky"]
    """Binormal electromagnetic heat flux spectrum."""

    two_dim_electromagnetic_particle_flux: Float[NpOrJaxArray, "n_kx n_ky"]
    """Two-dimensional electromagnetic particle flux spectrum."""

    two_dim_electromagnetic_heat_flux: Float[NpOrJaxArray, "n_kx n_ky"]
    """Two-dimensional electromagnetic heat flux spectrum."""


class FluxSpectrumTimeSeries(pydantic.BaseModel):
    """Time-resolved flux spectra for a single species."""

    model_config = pydantic.ConfigDict(arbitrary_types_allowed=True)

    simulation_times: list[float]
    """The simulation times corresponding to each flux spectrum."""

    flux_spectra: list[FluxSpectrumData]
    """The flux spectra at each time step."""


class MomentSpectrumData(pydantic.BaseModel):
    """Squared moment amplitudes at a single time step for a single species.

    Contains |n|², |u_∥|², |T_∥|², |T_⊥|² decomposed by wavenumber. All values are in
    GENE code units (no renormalization applied). The z-direction is averaged with
    Jacobian weighting.
    """

    model_config = pydantic.ConfigDict(arbitrary_types_allowed=True)

    radial_wave_number_grid: Float[NpOrJaxArray, " n_kx"]
    """The kx values from GENE."""

    binormal_wave_number_grid: Float[NpOrJaxArray, " n_ky"]
    """The ky values from GENE."""

    radial_squared_density: Float[NpOrJaxArray, " n_kx"]
    """Squared density fluctuation amplitude |n|² vs kx."""

    radial_squared_parallel_velocity: Float[NpOrJaxArray, " n_kx"]
    """Squared parallel velocity fluctuation amplitude |u_∥|² vs kx."""

    radial_squared_parallel_temperature: Float[NpOrJaxArray, " n_kx"]
    """Squared parallel temperature fluctuation amplitude |T_∥|² vs kx."""

    radial_squared_perpendicular_temperature: Float[NpOrJaxArray, " n_kx"]
    """Squared perpendicular temperature fluctuation amplitude |T_⊥|² vs kx."""

    binormal_squared_density: Float[NpOrJaxArray, " n_ky"]
    """Squared density fluctuation amplitude |n|² vs ky."""

    binormal_squared_parallel_velocity: Float[NpOrJaxArray, " n_ky"]
    """Squared parallel velocity fluctuation amplitude |u_∥|² vs ky."""

    binormal_squared_parallel_temperature: Float[NpOrJaxArray, " n_ky"]
    """Squared parallel temperature fluctuation amplitude |T_∥|² vs ky."""

    binormal_squared_perpendicular_temperature: Float[NpOrJaxArray, " n_ky"]
    """Squared perpendicular temperature fluctuation amplitude |T_⊥|² vs ky."""

    two_dim_squared_density: Float[NpOrJaxArray, "n_kx n_ky"]
    """Squared density fluctuation amplitude |n|² vs (kx, ky)."""

    two_dim_squared_parallel_velocity: Float[NpOrJaxArray, "n_kx n_ky"]
    """Squared parallel velocity fluctuation amplitude |u_∥|² vs (kx, ky)."""

    two_dim_squared_parallel_temperature: Float[NpOrJaxArray, "n_kx n_ky"]
    """Squared parallel temperature fluctuation amplitude |T_∥|² vs (kx, ky)."""

    two_dim_squared_perpendicular_temperature: Float[NpOrJaxArray, "n_kx n_ky"]
    """Squared perpendicular temperature fluctuation amplitude |T_⊥|² vs (kx, ky)."""


class MomentSpectrumTimeSeries(pydantic.BaseModel):
    """Time-resolved moment amplitude spectra for a single species."""

    model_config = pydantic.ConfigDict(arbitrary_types_allowed=True)

    simulation_times: list[float]
    """The simulation times corresponding to each moment spectrum."""

    moment_spectra: list[MomentSpectrumData]
    """The moment spectra at each time step."""


class FieldSpectrumData(pydantic.BaseModel):
    """Squared field amplitudes at a single time step.

    Contains |phi|², and optionally |Apar|², |Bpar|² decomposed by wavenumber. All
    values are in GENE code units (no renormalization applied). The z-direction is
    averaged with Jacobian weighting. Fields are not species-dependent.
    """

    model_config = pydantic.ConfigDict(arbitrary_types_allowed=True)

    available_fields: list[str]
    """Names of fields present in this data, e.g. ["phi", "Apar", "Bpar"]."""

    radial_wave_number_grid: Float[NpOrJaxArray, " n_kx"]
    """The kx values from GENE."""

    binormal_wave_number_grid: Float[NpOrJaxArray, " n_ky"]
    """The ky values from GENE."""

    radial_squared_phi: Float[NpOrJaxArray, " n_kx"]
    """Squared electrostatic potential amplitude |phi|² vs kx."""

    binormal_squared_phi: Float[NpOrJaxArray, " n_ky"]
    """Squared electrostatic potential amplitude |phi|² vs ky."""

    two_dim_squared_phi: Float[NpOrJaxArray, "n_kx n_ky"]
    """Squared electrostatic potential amplitude |phi|² vs (kx, ky)."""

    radial_squared_apar: Float[NpOrJaxArray, " n_kx"] | None = None
    """Squared parallel vector potential amplitude |Apar|² vs kx."""

    binormal_squared_apar: Float[NpOrJaxArray, " n_ky"] | None = None
    """Squared parallel vector potential amplitude |Apar|² vs ky."""

    two_dim_squared_apar: Float[NpOrJaxArray, "n_kx n_ky"] | None = None
    """Squared parallel vector potential amplitude |Apar|² vs (kx, ky)."""

    radial_squared_bpar: Float[NpOrJaxArray, " n_kx"] | None = None
    """Squared parallel magnetic perturbation amplitude |Bpar|² vs kx."""

    binormal_squared_bpar: Float[NpOrJaxArray, " n_ky"] | None = None
    """Squared parallel magnetic perturbation amplitude |Bpar|² vs ky."""

    two_dim_squared_bpar: Float[NpOrJaxArray, "n_kx n_ky"] | None = None
    """Squared parallel magnetic perturbation amplitude |Bpar|² vs (kx, ky)."""


class FieldSpectrumTimeSeries(pydantic.BaseModel):
    """Time-resolved field amplitude spectra."""

    model_config = pydantic.ConfigDict(arbitrary_types_allowed=True)

    simulation_times: list[float]
    """The simulation times corresponding to each field spectrum."""

    field_spectra: list[FieldSpectrumData]
    """The field spectra at each time step."""


class ScalarTimeSeries(pydantic.BaseModel):
    """Time series of volume-averaged quantities for a single species.

    Corresponds to the columns of a GENE `nrg.dat` file. All quantities are normalised
    and volume-averaged.
    """

    model_config = pydantic.ConfigDict(arbitrary_types_allowed=True)

    times: Float[NpOrJaxArray, " n_timesteps"]
    """The simulation times corresponding to each time step."""

    squared_density_fluctuations: Float[NpOrJaxArray, " n_timesteps"]
    """Volume-averaged squared density fluctuations."""

    squared_parallel_velocity_fluctuations: Float[NpOrJaxArray, " n_timesteps"]
    """Volume-averaged squared parallel velocity fluctuations."""

    squared_parallel_temperature_fluctuations: Float[NpOrJaxArray, " n_timesteps"]
    """Volume-averaged squared parallel temperature fluctuations."""

    squared_perpendicular_temperature_fluctuations: Float[NpOrJaxArray, " n_timesteps"]
    """Volume-averaged squared perpendicular temperature fluctuations."""

    electrostatic_particle_flux: Float[NpOrJaxArray, " n_timesteps"]
    """Volume-averaged electrostatic particle flux."""

    electromagnetic_particle_flux: Float[NpOrJaxArray, " n_timesteps"]
    """Volume-averaged electromagnetic particle flux."""

    electrostatic_heat_flux: Float[NpOrJaxArray, " n_timesteps"]
    """Volume-averaged electrostatic heat flux."""

    electromagnetic_heat_flux: Float[NpOrJaxArray, " n_timesteps"]
    """Volume-averaged electromagnetic heat flux."""

    electrostatic_momentum_flux: Float[NpOrJaxArray, " n_timesteps"]
    """Volume-averaged electrostatic momentum flux."""

    electromagnetic_momentum_flux: Float[NpOrJaxArray, " n_timesteps"]
    """Volume-averaged electromagnetic momentum flux."""


class GeneSpeciesData(pydantic.BaseModel):
    """Processed diagnostic data for a single species."""

    model_config = pydantic.ConfigDict(arbitrary_types_allowed=True)

    name: str
    """Name of the species (e.g. "electrons", "ions")."""

    scalar_time_series: ScalarTimeSeries
    """Time series of volume-averaged quantities for this species."""

    flux_spectrum_time_series: FluxSpectrumTimeSeries
    """Time-resolved flux spectra for this species."""

    moment_spectrum_time_series: MomentSpectrumTimeSeries
    """Time-resolved moment amplitude spectra for this species."""


class GeneProcessedData(pydantic.BaseModel):
    """Processed diagnostic data for an entire GENE simulation."""

    model_config = pydantic.ConfigDict(arbitrary_types_allowed=True)

    species_data: list[GeneSpeciesData]
    """List of per-species diagnostic data."""

    permanent_storage_link: str | None = None
    """Optional link to the permanent storage location of the raw GENE outputs."""

    field_spectrum_time_series: FieldSpectrumTimeSeries | None = None
    """Time-resolved field amplitude spectra. Not species-dependent."""
