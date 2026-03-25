# hyGENE - Convergence Analysis for GENE Plasma Turbulence Simulations

This module provides tools to assess convergence of GENE turbulence runs and visualize time evolution data.

## Running

```bash
# One-shot analysis on a finished GENE run
hygene analyze /path/to/gene/output

# With custom YAML settings (copy default_settings.yaml as a starting point)
hygene analyze /path/to/gene/output --settings settings.yaml

# Live monitoring of a running simulation (polls nrg file for new data)
hygene monitor /path/to/gene/output

# Monitor with custom settings (polling interval, thresholds, etc.)
hygene monitor /path/to/gene/output --settings settings.yaml
```

- **`analyze`**: Runs convergence analysis once on a finished (or partially finished) GENE output directory. Prints a report, saves plots, and exits.
- **`monitor`**: Polls a live simulation directory. First analysis triggers at `min_simulation_time` a/c_s (default 500), then re-analyzes every `recheck_every_time` a/c_s (default 100). Generates a monitoring summary plot showing convergence score evolution over time.

See `default_settings.yaml` for all available configuration options with comments.

### Python API

```python
from pathlib import Path
from hygene.convergence_analysis import analyze_gene_convergence
from hygene.convergence_settings import ConvergenceSettings

settings = ConvergenceSettings(
    species={0: "Electrons", 1: "Ions"},
    save_plot=True,
    show_plot=False,
)

result = analyze_gene_convergence(
    gene_output_dir=Path("/path/to/gene/output"),
    settings=settings,
)
print(f"Status: {result.status.value}, Score: {result.weighted_score:.1%}")
```

## Workflow Overview

```
GENE output directory        ┌─────────────────────────────────────────────┐           Convergence Results
(nrg.dat, parameters.dat,   │              hyGENE Analysis                │  ───>     - Status (converged/uncertain/not converged)
 field/moment files)   ───>  │                                             │           - Detailed report with test metrics
                             │  1. GMM onset detection (transient removal) │           - Time evolution & wavelet plots
                             │  2. Stationarity test (trend detection)     │           - Flux spectrum plots
                             │  3. Autocorrelation time analysis           │           - GMM eddy energy plots
                             │  4. Statistical stability (SEM) check       │           - convergence_result.json
                             │  5. Domain-expert weighted scoring          │
                             └─────────────────────────────────────────────┘
```

## GMM-Based Saturation Onset Detection

GENE runs start with a linear growth phase (transient) that must be excluded before convergence analysis. hyGENE auto-detects the saturation onset time using a 1D Gaussian Mixture Model approach.

### How it works

1. **Flux spectrum decomposition**: For each time frame, the 2D flux spectrum P(kx, ky) is integrated over kx to get the ky-marginal flux Q(ky) = integral of P(kx, ky) dkx.

2. **GMM fitting**: A Gaussian Mixture Model is fitted to Q(ky) at each time frame, identifying distinct turbulent eddies (modes) at different ky scales. Each component has a mixing weight w_i(t).

3. **Per-eddy energy**: For each GMM component i, the per-eddy energy is computed as:
   ```
   E_i(t) = w_i(t) x Q_total(t)
   ```
   where Q_total = sum of Q(ky). During linear growth, E_i grows exponentially; once saturated, it fluctuates around a constant.

4. **Onset detection**: The rolling standard deviation of log(E_i) is computed over a trailing window (15% of total frames). The last 20% of frames serves as a "saturated reference". Walking backward in time, the onset is the last point where the rolling std exceeds 2x the reference level.

5. **Multi-component**: The overall onset time is the maximum across all active components (last mode to saturate). Components with average weight < 5% are ignored.

6. **Fallback**: Returns 200.0 a/c_s if detection fails (too few frames, no active components, etc.).

### Configuration

In `settings.yaml`:
```yaml
# Auto-detect via GMM (default)
exclude_initial_time: null

# Or set a fixed cutoff in a/c_s
exclude_initial_time: 300.0
```

### Output plots

- `eddy_energy_evolution.png`: Per-eddy energy E_i(t) over time with detected onset marked
- `gmm_fit_verification.png`: GMM fit overlaid on Q(ky) for selected time frames

## Convergence Tests

Three statistical tests are applied to each field after excluding the initial transient. A field passes each test independently.

### 1. Stationarity Test

Detects whether the time series has a significant trend in the saturated phase.

- Fits a linear model y(t) = a + bt via least-squares regression
- **Passes if**: p-value > 0.05 (no significant trend) **OR** total drift < 20% of the mean
- The dual criterion is necessary because with 10,000+ turbulent data points, even tiny practically-meaningless trends can be statistically significant. The drift check ensures we only flag trends that actually matter.

### 2. Autocorrelation Time Test

Checks whether the simulation ran long enough to collect sufficient independent samples.

- Computes the autocorrelation time tau_corr via 1/e decay of the autocorrelation function
- Counts independent samples: n_corr_times = run_length / tau_corr
- **Passes if**: n_corr_times >= min_correlation_times (default: 10)
- Failing this test means the run needs more simulation time.

### 3. Statistical Stability (SEM Test)

Checks whether the uncertainty in the time-averaged mean is acceptably small.

- Effective independent samples: N_eff = T / (2 x tau_corr)
- Standard error of the mean: SEM = sigma / sqrt(N_eff)
- Normalized uncertainty: relative_SEM = SEM / RMS
- **Passes if**: relative_SEM < max_relative_std (default: 20%)
- Based on Barnes et al. (2010), Phys. Rev. Lett. 106, 175004.

## Scoring System

### With Expert Scoring (Default)

The per-field test results are combined into a weighted convergence score:

- Per-field score = tests_passed / 3 (range 0 to 1)
- Fields are weighted by importance:
  - **CRITICAL** (weight 3.0): `electrostatic_particle_flux`, `electrostatic_heat_flux`
  - **NICE-TO-HAVE** (weight 1.0): `squared_parallel_velocity_fluctuations`, `squared_parallel_temperature_fluctuations`, `squared_perpendicular_temperature_fluctuations`
  - Other fields are excluded from scoring
- Weighted average: sum(field_score x weight) / sum(weight)
- Final status:
  - **CONVERGED**: score >= 60%
  - **UNCERTAIN**: 40% <= score < 60%
  - **NOT_CONVERGED**: score < 40%

### Without Expert Scoring

When `use_expert_scoring=False`, simple majority voting across all fields:
- **CONVERGED**: All convergence criteria passed
- **NOT_CONVERGED**: Most convergence criteria failed
- **UNCERTAIN**: Mixed results

## Configuration Options

All options are configured through `ConvergenceSettings` (Python) or a YAML file (CLI). See `default_settings.yaml` for the full template with comments.

Key settings:

| Setting | Default | Description |
|---|---|---|
| `species` | `null` (auto) | Species map, e.g. `{0: "Electrons", 1: "Ions"}` |
| `min_correlation_times` | 10 | Minimum independent samples for autocorrelation test |
| `max_relative_std` | 0.20 | Maximum SEM/RMS for stability test |
| `p_value_threshold` | 0.05 | Stationarity test p-value threshold |
| `exclude_initial_time` | `null` (GMM) | Transient cutoff in a/c_s, or null for auto-detection |
| `fields` | `null` (all) | List of field names to analyze |
| `save_plot` | `true` | Save time evolution and diagnostic plots |
| `save_results` | `true` | Save convergence_result.json |
| `use_visual_verification` | `false` | Enable Claude AI visual inspection |

Monitoring-specific settings (in `monitoring:` YAML section):

| Setting | Default | Description |
|---|---|---|
| `poll_interval_seconds` | 30.0 | How often to check for new data |
| `min_simulation_time` | 500.0 | First analysis trigger (a/c_s) |
| `recheck_every_time` | 100.0 | Re-analysis interval (a/c_s) |
| `stop_on_converged` | `false` | Stop monitoring loop when converged |

## Output Files

All output goes to `<gene_output_dir>/convergence_diagnostics/`:

| File | Description |
|---|---|
| `convergence_result.json` | Machine-readable result with status, score, per-species per-field metrics |
| `convergence_report.txt` | Human-readable report with test results table |
| `fields_time_evolution.png` | Time series plots for all fields and species |
| `eddy_energy_evolution.png` | Per-eddy energy E_i(t) with detected onset |
| `gmm_fit_verification.png` | GMM fit quality on Q(ky) |
| `wavelet_spectrogram.png` | Wavelet spectrograms for critical fields |
| `flux_spectrum_*.png` | Flux spectrum P(k) and P(k,t) plots |

## AI Visual Verification (Optional)

Enable Claude vision API to visually inspect critical fields and provide a second opinion:

```python
settings = ConvergenceSettings(
    use_visual_verification=True,  # Requires ANTHROPIC_API_KEY env var
)
```

Checks whether fields look stationary after the transient, flags concerns about trends or noise, and compares with the statistical assessment. Cost: ~$0.01-0.03 per analysis.

## Visual Diagnostic Guidelines

Beyond the statistical tests, hyGENE generates qualitative plots for manual inspection.

### 1. Saturation in Time (Wavelet Spectrograms)

The wavelet spectrogram shows how the frequency content of each flux evolves over time.

- **Transient phase**: Narrow band of power at the most unstable frequency, growing in amplitude (linear growth).
- **Saturation**: Power spreads across a broad range of frequencies. The spectrogram should show roughly uniform color distribution from that point onward.
- **What to look for**: A clear transition from narrow-band to broadband, then no further changes. If power at certain frequencies keeps growing late in the run, the simulation has not fully saturated.
- **FFT panel** (right side): A smooth, broadband spectrum with no sharp isolated peaks (other than DC) confirms healthy turbulent saturation.

### 2. Resolution Convergence (Flux Spectrum Plots)

**P(k) spectrum (top row)**:
- Should peak at intermediate k, then decay toward high k. No decay at highest k suggests insufficient grid resolution.
- Early half (blue) and late half (red) should overlap with full window (black). Divergence means the spectrum is still evolving.
- Peak at k_min suggests the simulation box is too small.

**P(k, t) heatmap (bottom row)**:
- Power distribution across wavenumbers should be roughly constant after the transient. Sudden shifts indicate the simulation has not reached spectral equilibrium.

**kx vs ky**: In stellarator geometry, kx spectra are typically broader and flatter than ky. Both should show decay at high k.

## Testing

```bash
pytest tests/
```

## References

- Stationarity: Linear regression trend test with practical significance check
- Autocorrelation: Exponential decay (1/e) of autocorrelation function
- Statistical stability: SEM corrected for autocorrelation — Barnes et al. (2010), Phys. Rev. Lett. 106, 175004
- GMM onset detection: Per-eddy energy stabilization via 1D Gaussian Mixture Model decomposition of ky-marginal flux
