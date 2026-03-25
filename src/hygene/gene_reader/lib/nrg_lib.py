"""Energy (nrg) data loop library.

Transpiled from IDL nrg_lib.pro. Contains functions for reading,
renormalizing, and processing GENE nrg files.

The nrg file contains time traces of volume-averaged fluctuation
amplitudes and transport fluxes per species:
  n^2, u_par^2, T_par^2, T_perp^2, Gamma_es, Gamma_em, Q_es, Q_em
  (and optionally P_es, P_em for 10-column format)
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from hygene.gene_reader.core.state import DiagState
from hygene.gene_reader.io.file_path import FilePath, get_file_path

# ---------------------------------------------------------------------------
# Renormalization
# ---------------------------------------------------------------------------


def time_renorm(state: DiagState) -> float:
    """Time renormalization factor.

    GENE files store time in code units (a/c_s). No conversion is applied; diagnostics
    display simulation time directly.
    """
    return 1.0


def nrg_renorm(state: DiagState, var: int) -> float:
    """Renormalization factor for nrg quantity *var*.

    GENE nrg files store data in gyro-Bohm normalized units. No conversion is applied;
    diagnostics display quantities in GENE code units.
    """
    return 1.0


# ---------------------------------------------------------------------------
# Label strings
# ---------------------------------------------------------------------------

# Plain labels for nrg quantities
NRG_LABELS = [
    "<|n|^2>",
    "<|u|^2>",
    "<|T_par|^2>",
    "<|T_perp|^2>",
    "G_es",
    "G_em",
    "Q_es",
    "Q_em",
    "P_es",
    "P_em",
    "D_es",
    "D_em",
    "Chi_es",
    "Chi_em",
]

# Fancy (mathtext) labels for nrg quantities
NRG_FANCY = [
    r"$\langle|n|^2\rangle$",
    r"$\langle|u_\parallel|^2\rangle$",
    r"$\langle|T_\parallel|^2\rangle$",
    r"$\langle|T_\perp|^2\rangle$",
    r"$\langle\Gamma_\mathrm{es}\rangle$",
    r"$\langle\Gamma_\mathrm{em}\rangle$",
    r"$\langle Q_\mathrm{es}\rangle$",
    r"$\langle Q_\mathrm{em}\rangle$",
    r"$\langle\Pi_\mathrm{es}\rangle$",
    r"$\langle\Pi_\mathrm{em}\rangle$",
    r"$\langle D_\mathrm{es}\rangle$",
    r"$\langle D_\mathrm{em}\rangle$",
    r"$\langle\chi_\mathrm{es}\rangle$",
    r"$\langle\chi_\mathrm{em}\rangle$",
]


def get_nrg_string(
    state: DiagState,
    var_index: int,
    fancy: bool = False,
    units: bool = False,
    addspec: bool = False,
) -> str:
    """Get the label string for an nrg variable.

    Mirrors IDL get_nrg_string.

    Parameters
    ----------
    state : DiagState
    var_index : nrg column index (0-13, or species*nrgcols + col)
    fancy : return mathtext label
    units : return label with units
    addspec : include species name in label

    Returns
    -------
    Label string
    """
    par = state.par
    species = state.species

    if addspec and par.n_spec > 0:
        sp_idx = var_index // par.nrgcols
        sp_str = species[sp_idx].name if sp_idx < len(species) else ""
        col = var_index % par.nrgcols
    else:
        sp_str = ""
        col = var_index

    # Determine normalization reference
    rho_str, vel_str = _get_nrg_normalization_strings(state)

    if col < len(NRG_FANCY) and fancy:
        label = NRG_FANCY[col]
        if addspec:
            label += f", {sp_str}"
        return label

    if col < len(NRG_LABELS):
        label = NRG_LABELS[col]
        if addspec:
            label += f", {sp_str}"
        return label

    return f"nrg[{var_index}]"


def _get_nrg_normalization_strings(
    state: DiagState,
) -> tuple[str, str]:
    """Determine rho and velocity reference strings for labeling.

    Mirrors IDL logic at the start of get_nrg_string.
    """
    species = state.species
    series = state.series
    eps_r = np.finfo(np.float64).eps

    for sp in species:
        if (
            abs(sp.charge + 1.0) < eps_r
            and sp.temp / series.Tref == 1.0
            and sp.mass / series.mref == 1.0
        ):
            return r"$\rho_e$", r"$v_{te}$"
        if (
            abs(sp.charge - 1.0) < eps_r
            and sp.temp / series.Tref == 1.0
            and sp.mass / series.mref == 1.0
        ):
            return r"$\rho_i$", r"$v_{ti}$"
        if (
            abs(sp.charge - 1.0) < eps_r
            and sp.temp / series.Tref != 1.0
            and sp.mass / series.mref == 1.0
        ):
            return r"$\rho_s$", r"$c_s$"
        if (
            abs(sp.charge + 1.0) < eps_r
            and sp.temp / series.Tref != 1.0
            and sp.mass / series.mref == 1.0
        ):
            return r"$\rho_e$", r"$(T_i/m_e)^{1/2}$"

    return r"$\rho_\mathrm{ref}$", r"$v_{t,\mathrm{ref}}$"


# ---------------------------------------------------------------------------
# Reading nrg files
# ---------------------------------------------------------------------------


def get_nrg_time(
    state: DiagState,
    run: int,
    get_n_steps: bool = False,
    first: bool = False,
    last: bool = False,
) -> float | int:
    """Read time information from an nrg file.

    Mirrors IDL get_nrg_time.

    Parameters
    ----------
    state : DiagState
    run : run index
    get_n_steps : if True, return number of time steps
    first : if True, return first time stamp
    last : if True, return last time stamp

    Returns
    -------
    Time value, step count, or 0.0 on failure.
    """
    file_nrg_result = get_file_path("nrg", state, run=[run])
    file_nrg = (
        file_nrg_result if isinstance(file_nrg_result, FilePath) else file_nrg_result[0]
    )
    if not file_nrg.exist:
        return 0.0

    nrg_path = Path(file_nrg.path[0])
    if nrg_path.stat().st_size == 0:
        print("empty nrg file")
        return 0.0

    t_renorm = time_renorm(state)

    with open(nrg_path) as f:
        lines = f.readlines()

    if not lines:
        return 0.0

    if first:
        time_val = float(lines[0].split()[0])
        return time_val * t_renorm

    # Determine structure: time lines have 1-2 values, data lines have many.
    # Count consecutive data lines after the first time line.
    n_spec = 0
    for line in lines[1:]:
        parts = line.split()
        if len(parts) >= 3:  # data line (nrgcols values per species)
            n_spec += 1
        else:  # next time line reached
            break

    if n_spec == 0:
        n_spec = state.par.n_spec if state.par.n_spec > 0 else 1

    # Better approach: determine step size from file structure
    # Each "step" = 1 time line + n_spec data lines
    step_size = 1 + n_spec
    nrg_steps = len(lines) // step_size

    if state.par.n_spec > 0 and n_spec != state.par.n_spec:
        print(
            f"Warning: number of species in parameter file ({state.par.n_spec}) "
            f"does not match nrg file ({n_spec})!"
        )

    if get_n_steps:
        return nrg_steps

    if last:
        last_time_line_idx = (nrg_steps - 1) * step_size
        if last_time_line_idx < len(lines):
            time_val = float(lines[last_time_line_idx].split()[0])
            return time_val * t_renorm
        return 0.0

    return 0.0


def read_nrg(
    state: DiagState,
    run_label: str | None = None,
) -> None:
    """Read nrg data from file(s) into state.nrg.

    Mirrors IDL read_nrg. Reads all runs and concatenates the data,
    handling overlapping time windows and optional sparse reading.

    The result is stored as state.nrg with fields:
      state.nrg['time'] : 1D array of times
      state.nrg['data'] : 2D array of shape (n_steps, nrgcols * n_spec)

    Parameters
    ----------
    state : DiagState
    run_label : optional single run label to read
    """
    par = state.par
    series = state.series

    if run_label is not None:
        n_runs = 1
        run_labels = [run_label]
    else:
        n_runs = series.n_runs
        run_labels = series.run_labels.split(",") if series.run_labels else []

    if not run_labels:
        print("no nrg file found")
        state.nrg = None
        return

    # Check existence
    all_run_labels = series.run_labels.split(",") if series.run_labels else []
    run_indices = [
        all_run_labels.index(rl) for rl in run_labels if rl in all_run_labels
    ]

    if not run_indices:
        print("no nrg file found")
        state.nrg = None
        return

    file_nrg_result = get_file_path("nrg", state, run=run_indices)
    file_nrg = (
        file_nrg_result if isinstance(file_nrg_result, FilePath) else file_nrg_result[0]
    )
    if not file_nrg.exist:
        print("no nrg file found")
        state.nrg = None
        return

    # Count total steps for sparse reading
    nrg_steps_all = 0
    for run in range(n_runs):
        run_idx = run_indices[run] if run < len(run_indices) else run
        nrg_steps_all += get_nrg_time(state, run_idx, get_n_steps=True)

    n_steps_sparse = 2000
    interleave = max(1, round(nrg_steps_all / n_steps_sparse))

    t_renorm = time_renorm(state)
    nrgcols = par.nrgcols
    n_spec = par.n_spec if par.n_spec > 0 else 1

    all_times = []
    all_data = []

    for run in range(n_runs):
        run_idx = run_indices[run] if run < len(run_indices) else run
        nrg_steps = get_nrg_time(state, run_idx, get_n_steps=True)
        if nrg_steps == 0:
            continue

        nrg_path = file_nrg.path[run] if run < len(file_nrg.path) else file_nrg.path[0]

        with open(nrg_path) as f:
            lines = f.readlines()

        step_size = 1 + n_spec  # 1 time line + n_spec data lines
        do_sparse = nrg_steps_all >= 20000

        times = []
        data = []
        step = 0
        line_idx = 0

        while line_idx < len(lines) - n_spec:
            # Read time
            time_parts = lines[line_idx].split()
            if not time_parts:
                line_idx += 1
                continue

            t = float(time_parts[0])

            # Read species data
            step_data = np.zeros(nrgcols * n_spec)
            valid = True
            for sp in range(n_spec):
                data_line_idx = line_idx + 1 + sp
                if data_line_idx >= len(lines):
                    valid = False
                    break
                vals = lines[data_line_idx].split()
                n_vals = min(len(vals), nrgcols)
                for j in range(n_vals):
                    step_data[sp * nrgcols + j] = float(vals[j])

            if valid:
                if not do_sparse or step % interleave == 0:
                    times.append(t)
                    data.append(step_data)

            line_idx += step_size
            step += 1

        if not times:
            continue

        times_arr = np.array(times) * t_renorm
        data_arr = np.array(data)

        # Renormalize
        for ivar in range(nrgcols):
            factor = nrg_renorm(state, ivar)
            for sp in range(n_spec):
                data_arr[:, sp * nrgcols + ivar] *= factor

        # Concatenate with previous runs (handle overlapping time windows)
        if not all_times:
            all_times = list(times_arr)
            all_data = list(data_arr)
        else:
            prev_last_t = all_times[-1]
            if times_arr[0] > prev_last_t:
                all_times.extend(times_arr)
                all_data.extend(data_arr)
            elif times_arr[0] == prev_last_t:
                all_times.extend(times_arr[1:])
                all_data.extend(data_arr[1:])
            else:
                # Overlapping: skip older data
                print("overlapping nrg time, skipping older data")
                if all_times[0] >= times_arr[0]:
                    all_times = list(times_arr)
                    all_data = list(data_arr)
                else:
                    mask = np.array(all_times) < times_arr[0]
                    all_times = list(np.array(all_times)[mask])
                    all_data = [all_data[i] for i in range(len(mask)) if mask[i]]
                    all_times.extend(times_arr)
                    all_data.extend(data_arr)

    if not all_times:
        state.nrg = None
        return

    state.nrg = {
        "time": np.array(all_times),
        "data": np.array(all_data),
    }


# ---------------------------------------------------------------------------
# nrg loop
# ---------------------------------------------------------------------------


def nrg_loop(
    state: DiagState,
    plugins: list,
) -> None:
    """Execute the nrg data loop.

    Mirrors IDL nrg_loop. Reads all nrg data then calls plugin loops.

    Parameters
    ----------
    state : DiagState
    plugins : list of DiagnosticPlugin instances
    """
    state.series.step_count = 1
    read_nrg(state)

    # The nrg loop reads all data at once; the loop stage of each
    # plugin is called once with all the data available in state.nrg.
    for plugin in plugins:
        if plugin.selected:
            plugin.loop()


# ---------------------------------------------------------------------------
# Statistical utilities
# ---------------------------------------------------------------------------


def stat_avg_err(
    times: np.ndarray,
    data: np.ndarray,
    t_corr: float = 0.0,
) -> tuple[float, float, float]:
    """Compute time average, statistical error, and standard deviation.

    Mirrors IDL stat_avg_err procedure.

    Parameters
    ----------
    times : time array
    data : data array (same length as times)
    t_corr : correlation time. If <= 0, error is not computed.

    Returns
    -------
    (average, error, std_dev) tuple
    """
    n = len(data)
    if n == 0:
        return 0.0, 0.0, 0.0

    avg = np.mean(data)
    sdev = np.std(data, ddof=1) if n > 1 else 0.0

    if t_corr > 0 and n > 1:
        (times[-1] - times[0]) / (n - 1)
        T_total = times[-1] - times[0]
        # Number of independent samples
        n_eff = max(1.0, T_total / (2.0 * t_corr))
        error = sdev / math.sqrt(n_eff)
    else:
        error = 0.0

    return float(avg), float(error), float(sdev)


def compute_correlation_time(
    times: np.ndarray,
    data: np.ndarray,
) -> float:
    """Estimate correlation time from autocorrelation function.

    Mirrors the IDL t_corr computation in plot_nrg_data.

    Parameters
    ----------
    times : time array
    data : data array

    Returns
    -------
    Estimated correlation time, or 0.0 if estimation fails.
    """
    n = len(data)
    if n < 3:
        return 0.0

    # Zero-mean data
    d = data - np.mean(data)
    var = np.sum(d**2)
    if var == 0:
        return 0.0

    # Compute autocorrelation via circular convolution
    corr = np.zeros(n)
    for t in range(n):
        corr[t] = np.sum(d * np.roll(d, -t))
    corr /= var

    # Find where correlation drops to 1/e
    threshold = 1.0 / math.e  # 0.36788
    idx = np.where(corr <= threshold)[0]
    if len(idx) == 0 or idx[0] == 0:
        return 0.0

    tind = idx[0]
    # Linear interpolation
    frac = (threshold - corr[tind]) / (corr[tind - 1] - corr[tind])
    tind_eth = tind - frac

    dt = times[tind] - times[tind - 1] if tind < n else (times[-1] - times[0]) / n
    return float(tind_eth * dt)
