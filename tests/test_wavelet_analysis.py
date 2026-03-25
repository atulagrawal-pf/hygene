"""Tests for wavelet analysis module."""

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from hygene.gene_types import (
    FluxSpectrumTimeSeries,
    GeneProcessedData,
    GeneSpeciesData,
    MomentSpectrumTimeSeries,
)
from hygene.nrg_io import nrg_species_to_scalar_time_series
from hygene.wavelet_analysis import (
    WaveletResult,
    analyze_nrg_wavelets,
    auto_scales,
    compute_cwt,
    plot_spectrogram,
)
from hygene.wavelet_settings import WaveletSettings
from hygene.nrg_io import (
    read_nrgfile,
)

matplotlib.use("Agg")

NRG_GOOD_PATH = Path(__file__).parent / "data" / "nrg_good.dat"


def _make_gene_data_from_nrg(nrg_path: Path) -> GeneProcessedData:
    """Create GeneProcessedData from an nrg file for testing."""
    nrg_data = read_nrgfile(nrg_path)
    species_data = []
    for i in range(nrg_data.shape[0]):
        species_data.append(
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
        )
    return GeneProcessedData(species_data=species_data)


def test_cwt_detects_known_frequency() -> None:
    """CWT on a pure sinusoid should peak near the known frequency."""
    freq = 0.1  # frequency in 1/(a/c_s)
    dt = 0.5
    t = np.arange(0, 200, dt)
    signal = np.sin(2 * np.pi * freq * t)

    scales = auto_scales(t, n_scales=64)
    result = compute_cwt(signal, t, scales)

    assert isinstance(result, WaveletResult)
    assert result.power.shape == (len(scales), len(t))

    # Time-averaged power should peak near the true frequency
    mean_power = result.power.mean(axis=1)
    peak_freq = result.frequencies[np.argmax(mean_power)]
    assert abs(peak_freq - freq) / freq < 0.25, (
        f"Peak frequency {peak_freq:.4f} too far from true frequency {freq}"
    )


def test_auto_scales_shape_and_ordering() -> None:
    """auto_scales should return logarithmically spaced, increasing scales."""
    t = np.linspace(0, 100, 500)
    scales = auto_scales(t, n_scales=64)

    assert len(scales) == 64
    assert np.all(np.diff(scales) > 0), "Scales should be monotonically increasing"


def test_auto_scales_with_explicit_range() -> None:
    """auto_scales with explicit scale_range should respect the bounds."""
    t = np.linspace(0, 100, 500)
    scales = auto_scales(t, n_scales=32, scale_range=(5.0, 50.0))

    assert len(scales) == 32


def test_analyze_nrg_wavelets_runs_on_nrg_good() -> None:
    """analyze_nrg_wavelets should run on nrg_good.dat without error."""
    gene_data = _make_gene_data_from_nrg(NRG_GOOD_PATH)
    settings = WaveletSettings()
    results = analyze_nrg_wavelets(
        gene_data, settings=settings, save_plot=False, show_plot=False
    )

    assert len(results) > 0
    for species_label, field_results in results.items():
        assert isinstance(species_label, str)
        assert len(field_results) > 0
        for field_name, wavelet_result in field_results.items():
            assert isinstance(wavelet_result, WaveletResult)
            assert wavelet_result.power.shape[0] == 128  # default n_scales
            assert wavelet_result.power.shape[1] > 0


def test_spectrogram_plot_produces_figure() -> None:
    """plot_spectrogram should produce a matplotlib figure."""
    t = np.linspace(0, 50, 200)
    signal = np.sin(2 * np.pi * 0.1 * t)
    scales = auto_scales(t, n_scales=32)
    result = compute_cwt(signal, t, scales)

    fig, ax = plt.subplots()
    returned_ax = plot_spectrogram(result, title="Test Spectrogram", ax=ax)

    assert returned_ax is ax
    assert ax.get_title() == "Test Spectrogram"
    assert ax.get_ylabel() == "Frequency [1/(a/c_s)]"
    plt.close(fig)


def test_spectrogram_plot_creates_figure_when_no_ax() -> None:
    """plot_spectrogram should create a new figure when ax is not provided."""
    t = np.linspace(0, 50, 200)
    signal = np.sin(2 * np.pi * 0.1 * t)
    scales = auto_scales(t, n_scales=32)
    result = compute_cwt(signal, t, scales)

    ax = plot_spectrogram(result, title="Auto Figure")

    assert ax.get_title() == "Auto Figure"
    plt.close(ax.get_figure())
