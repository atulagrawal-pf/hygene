"""Example usage of hyGENE convergence analysis.

This example demonstrates two ways to use hyGENE:
1. From a GENE output directory (requires full GENE outputs with parameter files)
2. From just an nrg.dat file (lightweight, no gene_reader needed)
"""

from pathlib import Path

from hygene.convergence_analysis import analyze_gene_convergence
from hygene.convergence_settings import ConvergenceSettings
from hygene.gene_types import (
    FluxSpectrumTimeSeries,
    GeneProcessedData,
    GeneSpeciesData,
    MomentSpectrumTimeSeries,
)
from hygene.nrg_io import (
    load_gene_data_from_nrg,
    nrg_species_to_scalar_time_series,
    read_nrgfile,
)


def example_from_nrg_file(nrg_file: Path) -> None:
    """Run convergence analysis from a single nrg file."""
    print("=" * 70)
    print("Example: Convergence analysis from nrg file")
    print("=" * 70)

    # Load data directly from an nrg file
    nrg_data = read_nrgfile(nrg_file)
    n_species = nrg_data.shape[0]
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
            for i in range(n_species)
        ]
    )
    print(f"Loaded {len(gene_data.species_data)} species")

    # Configure analysis
    settings = ConvergenceSettings(
        species={i: sp.name for i, sp in enumerate(gene_data.species_data)},
        print_report=True,
        save_plot=False,
        show_plot=False,
        save_results=False,
    )

    # Run analysis, passing pre-loaded data
    result = analyze_gene_convergence(
        nrg_file.parent, settings, gene_data=gene_data
    )
    print(f"\nResult: {result.status.value.upper()}")
    if result.weighted_score is not None:
        print(f"Score: {result.weighted_score:.1%}")

    # Access individual field metrics
    for label, species_metrics in result.species.items():
        print(f"\n--- {label} ---")
        for field_name, metrics in species_metrics.iter_fields():
            print(
                f"  {field_name}: {metrics.status.value} "
                f"(stationary={metrics.is_stationary}, "
                f"corr_times={metrics.n_correlation_times})"
            )


def example_full_processing(gene_output_dir: Path) -> None:
    """Run full convergence analysis from a GENE output directory.

    This requires the full GENE output directory with parameter files,
    moment files, and field files for flux/moment spectra processing.
    """
    print("=" * 70)
    print("Example: Full convergence analysis with spectra")
    print("=" * 70)

    settings = ConvergenceSettings(
        species={0: "Electrons", 1: "Ions"},
        min_correlation_times=10,
        print_report=True,
        save_plot=True,
        show_plot=False,
        save_results=True,
    )

    result = analyze_gene_convergence(gene_output_dir, settings)
    print(f"\nResult: {result.status.value.upper()}")
    if result.weighted_score is not None:
        print(f"Score: {result.weighted_score:.1%}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
        if path.is_dir() and (
            (path / "parameters.dat").exists() or (path / "parameters").exists()
        ):
            example_full_processing(path)
        elif path.is_dir():
            # Directory with nrg.dat
            example_from_nrg_file(path / "nrg.dat")
        else:
            # Direct path to nrg file
            example_from_nrg_file(path)
    else:
        # Default: use the test nrg file
        test_data_dir = Path(__file__).parent.parent / "tests" / "data"
        nrg_file = test_data_dir / "nrg_good.dat"
        if nrg_file.exists():
            example_from_nrg_file(nrg_file)
        else:
            print("Usage: python example_usage.py <gene_output_dir>")
            print("  or place nrg_good.dat in tests/data/ for the default example")
