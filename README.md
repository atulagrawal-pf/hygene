# hyGENE

Convergence analysis for GENE plasma turbulence simulations.

hyGENE assesses whether a GENE gyrokinetic turbulence simulation has reached a statistically steady state. It applies stationarity, autocorrelation, and SEM-based stability tests to nrg time series data, and produces convergence reports, time evolution plots, wavelet spectrograms, and flux spectrum diagnostics.

## Installation

Requires Python 3.12+.

```bash
# From GitHub
pip install git+https://github.com/proximafusion/hygene.git

# For development
git clone https://github.com/proximafusion/hygene.git
cd hygene
pip install -e ".[dev]"
```

## Quick Start

### Command Line

```bash
# Analyze a finished GENE run
hygene analyze /path/to/gene/output

# With custom settings
hygene analyze /path/to/gene/output --settings settings.yaml

# Monitor a live simulation
hygene monitor /path/to/gene/output
```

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

### Loading from nrg.dat only

If you only have an `nrg.dat` file (no GENE parameter/moment/field files):

```python
from pathlib import Path
from hygene.nrg_io import load_gene_data_from_nrg
from hygene.convergence_analysis import analyze_gene_convergence
from hygene.convergence_settings import ConvergenceSettings

gene_data = load_gene_data_from_nrg(Path("/path/to/gene/output"))

result = analyze_gene_convergence(
    gene_output_dir=Path("/path/to/gene/output"),
    settings=ConvergenceSettings(save_plot=False, save_results=False),
    gene_data=gene_data,
)
```

## Configuration

Copy `examples/default_settings.yaml` as a starting point. Key settings:

| Setting | Default | Description |
|---|---|---|
| `species` | auto-detect | Species map, e.g. `{0: Electrons, 1: Ions}` |
| `min_correlation_times` | 10 | Minimum independent samples required |
| `max_relative_std` | 0.20 | Maximum SEM/RMS for stability test |
| `exclude_initial_time` | `null` | Transient cutoff (a/c_s), or null for auto-detection |
| `save_plot` | `true` | Save diagnostic plots |
| `save_results` | `true` | Save convergence_result.json |
| `output_dir` | `null` | Output directory (default: `<gene_dir>/convergence_diagnostics/`) |

## Output

All output goes to `convergence_diagnostics/` inside the output directory:

- `convergence_result.json` — machine-readable results
- `convergence_report.txt` — human-readable report
- `fields_time_evolution.png` — time series plots
- `eddy_energy_evolution.png` — saturation onset detection
- `wavelet_combined_*.png` — wavelet spectrograms per species
- `flux_spectrum_resolution.png` — wavenumber resolution check
- `gmm_*.png` — GMM mode tracking plots
- `hygene.log` — analysis log

## Documentation

See [docs/TECHNICAL_README.md](docs/TECHNICAL_README.md) for detailed documentation on convergence tests, scoring, GMM onset detection, and visual diagnostic guidelines.

## Testing

```bash
pip install -e ".[dev]"
pytest tests/
```
