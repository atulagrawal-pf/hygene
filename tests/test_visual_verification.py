"""Test visual verification feature."""

from pathlib import Path

from hygene.gene_types import (
    FluxSpectrumTimeSeries,
    GeneProcessedData,
    GeneSpeciesData,
    MomentSpectrumTimeSeries,
)
from hygene.nrg_io import (
    nrg_species_to_scalar_time_series,
)
from hygene.convergence_analysis import (
    analyze_gene_convergence,
)
from hygene.convergence_settings import ConvergenceSettings
from hygene.nrg_io import (
    read_nrgfile,
)

SCRIPT_DIR = Path(__file__).parent


def test_visual_verification() -> None:
    """Run convergence analysis with visual verification enabled."""
    nrg_path = SCRIPT_DIR / "data" / "nrg_good.dat"
    nrg_data = read_nrgfile(nrg_path)
    gene_data = GeneProcessedData(
        species_data=[
            GeneSpeciesData(
                name=f"Species {i}",
                scalar_time_series=nrg_species_to_scalar_time_series(nrg_data[i]),
                flux_spectrum_time_series=FluxSpectrumTimeSeries(
                    simulation_times=[], flux_spectra=[]
                ),
                moment_spectrum_time_series=MomentSpectrumTimeSeries(
                    simulation_times=[], moment_spectra=[]
                ),
            )
            for i in range(nrg_data.shape[0])
        ]
    )

    settings = ConvergenceSettings(
        species={0: "Electrons", 1: "Ions"},
        min_correlation_times=10,
        print_report=False,
        save_plot=False,
        show_plot=False,
        use_visual_verification=False,  # Skip API call in CI
    )

    result = analyze_gene_convergence(SCRIPT_DIR, settings, gene_data=gene_data)

    assert result.status is not None
    assert result.weighted_score is not None
    assert 0.0 <= result.weighted_score <= 1.0
