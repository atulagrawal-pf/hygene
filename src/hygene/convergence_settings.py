"""Settings for GENE convergence analysis.

All defaults for convergence scoring (field importance, weights, thresholds) live here
so that a physicist sees every tunable in one place. The types ``FieldImportance`` and
``FieldWeights`` are defined in ``convergence_types``.
"""

from __future__ import annotations

from pathlib import Path

from hygene.convergence_types import FieldImportance, FieldWeights
from hygene.wavelet_settings import WaveletSettings
from pydantic import BaseModel, ConfigDict


class ConvergenceSettings(BaseModel):
    """Settings for GENE convergence analysis.

    Attributes:
        min_correlation_times: Minimum number of autocorrelation times required
            for convergence (default: 10)
        max_relative_std: Maximum acceptable relative SEM (= SEM/RMS). Controls
            how precisely the mean must be determined. (default: 0.20 = 20%)
        p_value_threshold: P-value threshold for stationarity test. Higher values
            are more lenient (accept more data as stationary). For turbulent systems
            with natural fluctuations, consider 0.10-0.15. (default: 0.05)
        exclude_initial_time: Amount of initial time to exclude as transient phase
            in a/c_s units. When None, auto-detects via GMM mean stabilization
            (falls back to 200.0 a/c_s). When a float, uses that value directly.
            (default: None)
        species: Dictionary mapping species indices to labels, e.g., {0: "Electrons",
        1: "Ions"}
            If None, analyzes all species with default labels "Species 0", "Species 1",
            etc.
        fields: List of field names to analyze (None = all fields)
        save_plot: Whether to save the plot (default: True)
        output_dir: Output directory for plots and reports (can be a directory or
        file path).
            If directory: uses it directly. If file path: extracts parent directory.
            Plot saved as: <dir>/fields_time_evolution_<nrg_name>.png
            Report saved as: <dir>/convergence_report_<nrg_name>.txt
            If None, uses nrg file's directory. (default: None)
        show_plot: Whether to display the plot (default: False)
        print_report: Whether to print the convergence report and scoring report
            (default: True)
        field_importance: Mapping of field names to importance levels
            (see FieldImportance in convergence_types). Fields not in this map are
            excluded from expert scoring. Use an empty dict to disable scoring.
        field_weights: Configurable weights for different field importance levels
            (see FieldWeights in convergence_types).
        converged_threshold: Score threshold for overall CONVERGED status
            (default: 0.60)
        uncertain_threshold: Score below this is NOT_CONVERGED (default: 0.40)
        use_visual_verification: Whether to use Claude vision API for visual
            verification of critical fields. Requires ANTHROPIC_API_KEY
            environment variable. (default: False)
        save_results: Whether to save the convergence report to a text file and
            the structured result to a JSON file (default: True)
        wavelet: Wavelet analysis settings. If not None, wavelet spectrograms
            (with FFT panel) are generated alongside convergence plots. Shared
            fields (species, fields, save_plot, output_dir, show_plot) are
            propagated from ConvergenceSettings automatically. Set to None to
            disable wavelet analysis.
    """

    min_correlation_times: int = 10
    max_relative_std: float = 0.20  # 20% — max relative SEM (uncertainty in the mean)
    p_value_threshold: float = 0.05  # P-value threshold for stationarity test
    exclude_initial_time: float | None = None  # None = auto-detect via GMM, else a/c_s
    species: dict[int, str] | None = None  # {0: "Electrons", 1: "Ions"}
    fields: list[str] | None = None
    save_plot: bool = True
    output_dir: Path | None = None
    show_plot: bool = False
    print_report: bool = True

    # Scoring defaults — see FieldImportance and FieldWeights in convergence_types.py
    # TODO(aagrawal): field_importance should change based on run type, which one can
    #  infer from parameters.dat (adiabatic/kinetic, electrostatic/magnetic, linear/NL).
    field_importance: dict[str, FieldImportance] = {
        "electrostatic_particle_flux": FieldImportance.CRITICAL,
        "electrostatic_heat_flux": FieldImportance.CRITICAL,
        "squared_parallel_velocity_fluctuations": FieldImportance.NICE_TO_HAVE,
        "squared_parallel_temperature_fluctuations": FieldImportance.NICE_TO_HAVE,
        "squared_perpendicular_temperature_fluctuations": FieldImportance.NICE_TO_HAVE,
    }
    field_weights: FieldWeights = FieldWeights()
    converged_threshold: float = 0.60
    uncertain_threshold: float = 0.40

    use_visual_verification: bool = (
        False  # Enable AI visual analysis (requires ANTHROPIC_API_KEY)
    )
    save_results: bool = True  # Save convergence report and structured result
    wavelet: WaveletSettings | None = WaveletSettings()
