"""Wavelet analysis for GENE turbulence simulations.

Provides continuous wavelet transform (CWT) analysis and spectrograms for nrg time
series data. The core CWT functions operate on 1D signals and can be reused for future
multi-dimensional data like Q(kx, ky, t) by calling them per slice.
"""

from pathlib import Path
from typing import Literal

import jaxtyping as jt
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pywt
from hygene.gene_types import GeneProcessedData
from hygene import convergence_types
from hygene.wavelet_settings import WaveletSettings
from pydantic import BaseModel, ConfigDict
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from hygene._types import NpOrJaxArray

# ============================================================================
# CWT defaults
# ============================================================================

_WAVELET_NAME = "cmor1.5-1.0"
_N_SCALES = 128
_COLORBAR_RANGE_DB = 20.0

# ============================================================================
# Low-level CWT (reusable for any 1D signal)
# ============================================================================


class WaveletResult(BaseModel):
    """Result of a continuous wavelet transform.

    Attributes:
        coefficients: Complex CWT coefficients, shape (n_scales, n_times).
        power: Squared modulus of coefficients, shape (n_scales, n_times).
        scales: Wavelet scales used.
        frequencies: Pseudo-frequencies corresponding to scales (in 1/R c_s).
        time: Time array of the analyzed signal.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    coefficients: jt.Complex[NpOrJaxArray, "n_scales n_times"]
    power: jt.Float[NpOrJaxArray, "n_scales n_times"]
    scales: jt.Float[NpOrJaxArray, " n_scales"]
    frequencies: jt.Float[NpOrJaxArray, " n_scales"]
    time: jt.Float[NpOrJaxArray, " n_times"]


def auto_scales(
    time: NpOrJaxArray,
    n_scales: int,
    scale_range: tuple[float, float] | None = None,
) -> NpOrJaxArray:
    """Generate logarithmically spaced CWT scales from a time array.

    Args:
        time: Time array in a/c_s.
        n_scales: Number of scales to generate.
        scale_range: (min_period, max_period) in a/c_s. If None, derived from
            the sampling interval and total duration.

    Returns:
        Array of scales, logarithmically spaced.
    """
    time = np.asarray(time, dtype=float)
    dt = float(np.median(np.diff(time)))
    total_duration = float(time[-1] - time[0])

    if scale_range is not None:
        min_period, max_period = scale_range
    else:
        # Nyquist-limited minimum period; cap at 1/3 of duration so the
        # lowest frequency has at least ~1.5 cycles for a meaningful estimate.
        min_period = 2.0 * dt
        max_period = total_duration / 3.0

    min_scale = min_period / dt
    max_scale = max_period / dt

    # Ensure sensible bounds
    min_scale = max(min_scale, 1.0)
    max_scale = max(max_scale, min_scale + 1.0)

    return np.geomspace(min_scale, max_scale, num=n_scales)


def compute_cwt(
    signal: NpOrJaxArray,
    time: NpOrJaxArray,
    scales: NpOrJaxArray,
) -> WaveletResult:
    """Compute the continuous wavelet transform of a 1D signal.

    Appends a mirrored tail (length = largest scale) before the CWT to reduce
    edge effects, then crops back to the original length.

    Args:
        signal: 1D time series.
        time: Corresponding time array in a/c_s.
        scales: Array of wavelet scales.

    Returns:
        WaveletResult containing coefficients, power, scales, frequencies, and
        time.
    """
    signal = np.asarray(signal, dtype=float)
    time = np.asarray(time, dtype=float)
    dt = float(np.median(np.diff(time)))
    n_orig = len(signal)

    # Mirror-pad the right edge to reduce boundary effects
    pad_len = min(int(np.max(scales)), n_orig)
    tail = signal[-pad_len:][::-1]
    cwt_signal = np.concatenate([signal, tail])

    coefficients, frequencies = pywt.cwt(
        cwt_signal, scales, _WAVELET_NAME, sampling_period=dt
    )
    coefficients = coefficients[:, :n_orig]

    power = np.abs(coefficients) ** 2
    frequencies = np.asarray(frequencies, dtype=float)

    return WaveletResult(
        coefficients=coefficients,
        power=power,
        scales=np.asarray(scales, dtype=float),
        frequencies=frequencies,
        time=time,
    )


# ============================================================================
# Plotting
# ============================================================================


def _normalize_power(
    power: NpOrJaxArray,
    scales: NpOrJaxArray,
    normalization: Literal["none", "by_scale", "by_scale_mean"],
) -> NpOrJaxArray:
    """Apply normalization to CWT power matrix.

    Args:
        power: Raw power array, shape (n_scales, n_times).
        scales: Wavelet scales, shape (n_scales,).
        normalization: Normalization mode.

    Returns:
        Normalized power array, same shape as input.
    """
    if normalization == "by_scale":
        return power / scales[:, np.newaxis]
    if normalization == "by_scale_mean":
        scale_mean = power.mean(axis=1, keepdims=True)
        return power / (scale_mean + 1e-30)
    return power


def _compute_fft_spectrum(
    signal: NpOrJaxArray,
    dt: float,
) -> tuple[NpOrJaxArray, NpOrJaxArray]:
    """Compute one-sided FFT power spectrum in dB.

    The signal is mirrored (concatenated with its time-reverse) before the FFT
    to ensure periodicity and eliminate spectral leakage from edge
    discontinuities. Frequencies are derived from the mirrored length so the
    resolution matches the original window.

    Args:
        signal: 1D time series.
        dt: Sampling interval.

    Returns:
        (fft_freqs, fft_power_db) arrays including DC.
    """
    # Mirror to enforce periodicity
    periodic_signal = np.concatenate([signal, signal[::-1]])
    fft_vals = np.fft.rfft(periodic_signal)
    fft_power = np.abs(fft_vals) ** 2
    fft_freqs = np.fft.rfftfreq(len(periodic_signal), d=dt)
    fft_power_db = 10.0 * np.log10(fft_power + 1e-20)
    return fft_freqs, fft_power_db


def plot_spectrogram(
    result: WaveletResult,
    title: str = "Wavelet Power Spectrogram",
    ax: Axes | None = None,
) -> Axes:
    """Plot a wavelet power spectrogram.

    Uses 1/s normalization (Torrence & Compo 1998) to correct the CWT's
    intrinsic energy bias.

    Args:
        result: WaveletResult from compute_cwt.
        title: Plot title.
        ax: Matplotlib axes. If None, a new figure is created.

    Returns:
        The matplotlib Axes with the spectrogram.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 5))

    power = _normalize_power(result.power, result.scales, "by_scale")
    power_db = 10.0 * np.log10(power + 1e-20)
    vmax = float(np.percentile(power_db, 99))
    vmin = vmax - _COLORBAR_RANGE_DB
    im = ax.pcolormesh(
        result.time,
        result.frequencies,
        power_db,
        shading="auto",
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
    )
    ax.set_yscale("log")
    ax.set_ylabel("Frequency [1/(a/c_s)]")
    ax.set_xlabel("Time [a/c_s]")
    ax.set_title(title)
    plt.colorbar(im, ax=ax, label="Normalised Power [dB]")

    return ax


def plot_combined_spectrogram(
    gene_data: GeneProcessedData,
    settings: WaveletSettings | None = None,
    fields: list[str] | None = None,
    species: dict[int, str] | None = None,
    save_plot: bool = True,
    output_dir: Path | None = None,
    show_plot: bool = False,
    field_importance: dict[str, convergence_types.FieldImportance] | None = None,
) -> dict[str, Figure]:
    """Plot spectrogram + time series for each species and critical field.

    For each species, creates a figure with paired rows: wavelet spectrogram on
    top, raw time series below, with a shared x-axis. The CWT is computed on
    the full signal (no transient exclusion) so both panels cover the same time
    range.

    Args:
        gene_data: Processed GENE diagnostic data.
        settings: Wavelet analysis settings. If None, uses defaults.
        fields: List of nrg field names to analyze. If None, uses the critical
            fields derived from field_importance.
        species: Mapping of species index to label. If None, all species are
            analyzed with default labels.
        save_plot: Whether to save spectrogram plots to disk.
        output_dir: Directory for saved plots. If None, uses current directory.
        show_plot: Whether to display plots interactively.
        field_importance: Mapping of field names to importance levels. If None,
            uses DEFAULT_FIELD_IMPORTANCE to determine critical fields.

    Returns:
        Dict keyed by species label mapping to the matplotlib Figure.
    """
    if settings is None:
        settings = WaveletSettings()

    n_species = len(gene_data.species_data)

    if species is not None:
        species_indices = list(species.keys())
        species_labels = list(species.values())
    else:
        species_indices = list(range(n_species))
        species_labels = [gene_data.species_data[i].name for i in species_indices]

    critical_field_names = _get_critical_field_names(field_importance)
    fields_to_analyze = fields if fields is not None else critical_field_names
    n_fields = len(fields_to_analyze)

    resolved_output_dir = output_dir if output_dir is not None else Path(".")

    figures: dict[str, Figure] = {}

    for idx_pos, species_idx in enumerate(species_indices):
        label = species_labels[idx_pos]
        scalar_ts = gene_data.species_data[species_idx].scalar_time_series
        time = np.asarray(scalar_ts.times, dtype=float)

        # CWT on full signal (no transient exclusion)
        scales = auto_scales(time, _N_SCALES, settings.scale_range)
        dt = float(np.median(np.diff(time)))

        fig = plt.figure(figsize=(18, 5 * n_fields))
        # Outer grid: [spectrogram block | FFT], generous gap before FFT
        outer_gs = gridspec.GridSpec(
            n_fields * 2,
            2,
            figure=fig,
            width_ratios=[1, 0.3],
            height_ratios=[3, 1] * n_fields,
            hspace=0.55,
            wspace=0.3,
        )

        for i, field_name in enumerate(fields_to_analyze):
            signal = np.asarray(getattr(scalar_ts, field_name), dtype=float)

            result = compute_cwt(signal, time, scales)
            display_name = field_name.replace("_", " ").title()

            # Inner grid for spectrogram + colorbar (tight spacing)
            inner_gs = outer_gs[i * 2, 0].subgridspec(
                1, 2, width_ratios=[1, 0.03], wspace=0.05
            )
            ax_spec = fig.add_subplot(inner_gs[0, 0])
            ax_cbar = fig.add_subplot(inner_gs[0, 1])
            ax_fft = fig.add_subplot(outer_gs[i * 2, 1])
            ax_ts = fig.add_subplot(outer_gs[i * 2 + 1, 0], sharex=ax_spec)

            # Spectrogram
            power = _normalize_power(result.power, result.scales, "by_scale")
            power_db = 10.0 * np.log10(power + 1e-20)
            vmax = float(np.percentile(power_db, 99))
            vmin = vmax - _COLORBAR_RANGE_DB
            im = ax_spec.pcolormesh(
                result.time,
                result.frequencies,
                power_db,
                shading="auto",
                cmap="viridis",
                vmin=vmin,
                vmax=vmax,
            )
            ax_spec.set_yscale("log")
            ax_spec.set_ylabel("Frequency [1/(a/c_s)]")
            ax_spec.set_title(f"{label} — {display_name}")
            ax_spec.tick_params(labelbottom=False)
            fig.colorbar(im, cax=ax_cbar, label="Normalised Power [dB]")

            # FFT of trailing 1/3
            n_tail = len(signal) // 3
            fft_freqs, fft_power_db = _compute_fft_spectrum(signal[-n_tail:], dt)
            dc_power_db = float(fft_power_db[0])
            pos = fft_freqs > 0
            ax_fft.semilogx(
                fft_freqs[pos], fft_power_db[pos], color="steelblue", lw=0.8
            )
            ax_fft.axhline(
                dc_power_db,
                color="red",
                linestyle="--",
                lw=1,
                alpha=0.7,
                label="DC (mean)",
            )
            ax_fft.legend(fontsize=7, loc="upper right")
            ax_fft.set_xlabel("Frequency [1/(a/c_s)]")
            ax_fft.set_ylabel("Power [dB]")
            ax_fft.set_title("FFT (last 1/3)")
            ax_fft.grid(True, alpha=0.3, which="both")

            # Time series
            ax_ts.plot(time, signal, color="steelblue", linewidth=0.5)
            ax_ts.set_xlabel("Time [a/c_s]")
            ax_ts.set_ylabel(display_name)
            ax_ts.set_xlim(time[0], time[-1])
            ax_ts.grid(True, alpha=0.3)

            # Hide the FFT column cell for the time series row
            fig.add_subplot(outer_gs[i * 2 + 1, 1]).set_visible(False)

        figures[label] = fig

        if save_plot:
            safe_label = label.lower().replace(" ", "_")
            save_path = resolved_output_dir / f"wavelet_combined_{safe_label}.png"
            fig.savefig(save_path, dpi=150, bbox_inches="tight")

        if show_plot:
            plt.show()
        else:
            plt.close(fig)

    return figures


# ============================================================================
# High-level nrg analysis
# ============================================================================


def _get_critical_field_names(
    field_importance: dict[str, convergence_types.FieldImportance] | None = None,
) -> list[str]:
    """Derive critical field names from a field importance mapping.

    Args:
        field_importance: Mapping of field names to importance levels. If None,
            uses DEFAULT_FIELD_IMPORTANCE.

    Returns:
        List of field names marked as CRITICAL.
    """
    if field_importance is None:
        from hygene.convergence_settings import ConvergenceSettings

        field_importance = ConvergenceSettings().field_importance
    importance = field_importance
    return [
        name
        for name, imp in importance.items()
        if imp == convergence_types.FieldImportance.CRITICAL
    ]


def analyze_nrg_wavelets(
    gene_data: GeneProcessedData,
    settings: WaveletSettings | None = None,
    fields: list[str] | None = None,
    species: dict[int, str] | None = None,
    save_plot: bool = True,
    output_dir: Path | None = None,
    show_plot: bool = False,
    field_importance: dict[str, convergence_types.FieldImportance] | None = None,
) -> dict[str, dict[str, WaveletResult]]:
    """Run wavelet analysis on GENE processed data.

    Extracts the requested fields and species, runs CWT on each, and optionally
    saves spectrograms.

    Args:
        gene_data: Processed GENE diagnostic data.
        settings: Wavelet analysis settings. If None, uses defaults.
        fields: List of nrg field names to analyze. If None, uses critical fields.
        species: Mapping of species index to label. If None, all species.
        save_plot: Whether to save spectrogram plots to disk.
        output_dir: Directory for saved plots. If None, uses current directory.
        show_plot: Whether to display plots interactively.
        field_importance: Mapping of field names to importance levels. If None,
            uses DEFAULT_FIELD_IMPORTANCE.

    Returns:
        Nested dict keyed as {species_label: {field_name: WaveletResult}}.
    """
    if settings is None:
        settings = WaveletSettings()

    n_species = len(gene_data.species_data)

    # Determine species
    if species is not None:
        species_indices = list(species.keys())
        species_labels = list(species.values())
    else:
        species_indices = list(range(n_species))
        species_labels = [gene_data.species_data[i].name for i in species_indices]

    # Determine fields
    critical_field_names = _get_critical_field_names(field_importance)
    fields_to_analyze = fields if fields is not None else critical_field_names

    results: dict[str, dict[str, WaveletResult]] = {}

    for idx_pos, species_idx in enumerate(species_indices):
        label = species_labels[idx_pos]
        scalar_ts = gene_data.species_data[species_idx].scalar_time_series
        time = np.asarray(scalar_ts.times, dtype=float)

        scales = auto_scales(time, _N_SCALES, settings.scale_range)
        field_results: dict[str, WaveletResult] = {}

        for field_name in fields_to_analyze:
            signal = np.asarray(getattr(scalar_ts, field_name), dtype=float)
            wavelet_result = compute_cwt(signal, time, scales)
            field_results[field_name] = wavelet_result

        results[label] = field_results

    # Save spectrograms
    if save_plot or show_plot:
        _save_spectrograms(
            results,
            save_plot=save_plot,
            output_dir=output_dir,
            show_plot=show_plot,
        )

    return results


def _save_spectrograms(
    results: dict[str, dict[str, WaveletResult]],
    save_plot: bool = True,
    output_dir: Path | None = None,
    show_plot: bool = False,
) -> None:
    """Generate and optionally save/show spectrogram plots."""
    resolved_output_dir = output_dir if output_dir is not None else Path(".")

    for species_label, field_results in results.items():
        for field_name, wavelet_result in field_results.items():
            title = f"{species_label} — {field_name.replace('_', ' ').title()}"
            fig, ax = plt.subplots(figsize=(10, 5))
            plot_spectrogram(wavelet_result, title=title, ax=ax)

            if save_plot:
                safe_label = species_label.lower().replace(" ", "_")
                filename = f"wavelet_spectrogram_{safe_label}_{field_name}.png"
                save_path = resolved_output_dir / filename
                fig.savefig(save_path, dpi=150, bbox_inches="tight")

            if show_plot:
                plt.show()
            else:
                plt.close(fig)
