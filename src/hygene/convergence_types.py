"""Types for GENE convergence analysis results.

Defines structured DapperData classes for convergence metrics, replacing untyped nested
dicts with proper typed objects that support attribute access and JSON serialization.

Field names match the ScalarTimeSeries attributes from gene_diagnostics so that data can
be accessed with a plain getattr(scalar_ts, field_name).
"""

from collections.abc import Iterator
from enum import Enum

from pydantic import BaseModel, ConfigDict


class ConvergenceStatus(Enum):
    """Convergence status of a GENE simulation run."""

    CONVERGED = "converged"
    NOT_CONVERGED = "not_converged"
    UNCERTAIN = "uncertain"


class FieldImportance(str, Enum):
    """Importance level of a field for convergence assessment."""

    CRITICAL = "critical"
    """Must converge for overall convergence."""

    NICE_TO_HAVE = "nice_to_have"
    """Good but not essential."""


class FieldWeights(BaseModel):
    """Configurable weights for different field importance levels.

    Attributes:
        critical_weight: Weight for critical fields (default: 3.0)
        nice_to_have_weight: Weight for nice-to-have fields (default: 1.0)
    """

    critical_weight: float = 3.0
    nice_to_have_weight: float = 1.0


# Field names matching ScalarTimeSeries attributes (gene_diagnostics).
FIELD_NAMES = [
    "times",
    "squared_density_fluctuations",
    "squared_parallel_velocity_fluctuations",
    "squared_parallel_temperature_fluctuations",
    "squared_perpendicular_temperature_fluctuations",
    "electrostatic_particle_flux",
    "electromagnetic_particle_flux",
    "electrostatic_heat_flux",
    "electromagnetic_heat_flux",
    "electrostatic_momentum_flux",
    "electromagnetic_momentum_flux",
]

# All analyzable field names (excluding "times")
ANALYZABLE_FIELD_NAMES = [f for f in FIELD_NAMES if f != "times"]


class FieldConvergenceMetrics(BaseModel):
    """Convergence metrics for a single field.

    Stores the main measured quantity and pass/fail status from each of the
    three convergence tests, plus the overall field status. Does not store
    settings/thresholds — those belong in ConvergenceSettings.

    Attributes:
        field_name: Name of the analyzed field
        status: Overall convergence status for this field
        is_stationary: Whether the field passed the stationarity test
        trend_pvalue: P-value from linear regression trend test
        has_enough_correlation_times: Whether the simulation ran long enough
        correlation_time: Autocorrelation time in a/c_s
        n_correlation_times: Number of autocorrelation times in the run
        is_statistically_stable: Whether the mean is well-determined
        mean: Time-averaged mean of the field
        relative_std: SEM/RMS — fractional uncertainty in the mean
    """

    model_config = ConfigDict(ser_json_inf_nan="strings")

    field_name: str
    status: ConvergenceStatus = ConvergenceStatus.NOT_CONVERGED

    # Stationarity test: is the signal drifting?
    is_stationary: bool = False
    trend_pvalue: float = 1.0

    # Autocorrelation test: enough independent samples?
    has_enough_correlation_times: bool = False
    correlation_time: float = 0.0
    n_correlation_times: int = 0

    # Statistical stability test: is the mean well-determined?
    is_statistically_stable: bool = False
    mean: float = 0.0
    relative_std: float = float("inf")


class SpeciesConvergenceMetrics(BaseModel):
    """Convergence metrics for all fields of one species.

    Each field is an explicit optional attribute matching ScalarTimeSeries names.
    Fields that were not analyzed (not selected or insufficient data) remain None.

    Attributes:
        species_label: Human-readable label (e.g. "Electrons")
        species_index: Integer index in the species list
    """

    species_label: str
    species_index: int

    squared_density_fluctuations: FieldConvergenceMetrics | None = None
    squared_parallel_velocity_fluctuations: FieldConvergenceMetrics | None = None
    squared_parallel_temperature_fluctuations: FieldConvergenceMetrics | None = None
    squared_perpendicular_temperature_fluctuations: FieldConvergenceMetrics | None = (
        None
    )
    electrostatic_particle_flux: FieldConvergenceMetrics | None = None
    electromagnetic_particle_flux: FieldConvergenceMetrics | None = None
    electrostatic_heat_flux: FieldConvergenceMetrics | None = None
    electromagnetic_heat_flux: FieldConvergenceMetrics | None = None
    electrostatic_momentum_flux: FieldConvergenceMetrics | None = None
    electromagnetic_momentum_flux: FieldConvergenceMetrics | None = None

    def iter_fields(self) -> Iterator[tuple[str, FieldConvergenceMetrics]]:
        """Iterate over populated fields in GENE nrg column order.

        Yields:
            Tuples of (field_name, metrics) for fields that were analyzed.
        """
        for field_name in ANALYZABLE_FIELD_NAMES:
            value = getattr(self, field_name, None)
            if value is not None:
                yield field_name, value


class SaturationResult(BaseModel):
    """Saturation detection result for a single field of one species.

    Attributes:
        field_name: Name of the analyzed field
        saturation_time: Detected saturation onset time in a/c_s
        saturation_index: Index into the original time array
        peak_growth_rate: Maximum growth rate during exponential phase in c_s/R
        is_saturated: Whether saturation was detected within the simulation
    """

    field_name: str
    saturation_time: float
    saturation_index: int
    peak_growth_rate: float
    is_saturated: bool


class RunConvergenceResult(BaseModel):
    """Complete convergence result for a GENE run.

    Attributes:
        status: Overall convergence status
        weighted_score: Expert-weighted convergence score (0-1), None if
            expert scoring was not used
        exclude_initial_time: Transient exclusion / saturation onset time in a/c_s
        species: Mapping of species label (lowercase) to per-species metrics
    """

    model_config = ConfigDict(ser_json_inf_nan="strings")

    status: ConvergenceStatus
    weighted_score: float | None = None
    exclude_initial_time: float | None = None
    species: dict[str, SpeciesConvergenceMetrics]
