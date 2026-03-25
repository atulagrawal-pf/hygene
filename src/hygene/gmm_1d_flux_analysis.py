"""1D GMM fitting on ky-marginal flux spectra.

Integrates out kx from 2D flux spectra P(kx, ky) to obtain Q(ky) = sum_kx P(kx, ky),
then fits a 1D Gaussian Mixture Model using flux-weighted EM.  This avoids the broad-
ellipse problem of 2D GMM fitting where one component inflates to absorb diffuse inter-
mode flux spread by magnetic geometry along kx.

Each turbulent mode contributes a bump at its characteristic ky scale, making 1D
Gaussians a natural model for mode identification and tracking.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes

_GMM_COLORS: list[str] = [
    "#e41a1c",
    "#377eb8",
    "#4daf4a",
    "#984ea3",
    "#ff7f00",
    "#a65628",
]

_PEAK_DETECTION_TAIL_FRACTION = 0.30  # Fraction of frames for auto component count


@dataclass(frozen=True)
class GMM1DFrameResult:
    """Result of fitting a 1D GMM to a ky-marginal flux profile.

    Attributes:
        means: Component mean positions in ky, shape (n_comp,).
        variances: Component variances (sigma^2) in ky, shape (n_comp,).
        weights: Component mixing weights summing to 1, shape (n_comp,).
        n_active: Number of components with weight above threshold.
    """

    means: np.ndarray
    variances: np.ndarray
    weights: np.ndarray
    n_active: int


# ============================================================================
# kx integration
# ============================================================================


def integrate_kx(flux_frame_2d: np.ndarray) -> np.ndarray:
    """Integrate out kx from a 2D flux frame to get Q(ky).

    Args:
        flux_frame_2d: 2D flux array, shape (n_kx, n_ky).

    Returns:
        1D flux profile Q(ky), shape (n_ky,).
    """
    return np.sum(flux_frame_2d, axis=0)


# ============================================================================
# 1D peak detection
# ============================================================================


def _find_peaks_1d(
    q_ky: np.ndarray,
    ky: np.ndarray,
    max_peaks: int = 6,
    peak_threshold: float = 0.10,
) -> np.ndarray:
    """Find distinct local maxima in a 1D flux profile Q(ky).

    Uses Gaussian smoothing + local maximum detection, then greedy suppression.

    Returns:
        Peak ky positions, shape (n_found,). At least 1.
    """
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d

    smoothed = gaussian_filter1d(q_ky.astype(float), sigma=1.0)
    local_max_mask = smoothed == maximum_filter1d(smoothed, size=3)
    candidate = smoothed * local_max_mask

    global_max = float(candidate.max())
    if global_max < 1e-30:
        return np.array([ky[len(ky) // 2]])

    threshold = peak_threshold * global_max
    suppression_radius = max(1, len(ky) // 6)

    peaks: list[float] = []
    for _ in range(max_peaks):
        val = float(candidate.max())
        if val < threshold and len(peaks) >= 1:
            break
        idx = int(np.argmax(candidate))
        peaks.append(float(ky[idx]))
        lo = max(0, idx - suppression_radius)
        hi = idx + suppression_radius + 1
        candidate[lo:hi] = 0.0

    return np.array(peaks)


# ============================================================================
# 1D weighted EM
# ============================================================================


def _em_from_initial_means_1d(
    ky_points: np.ndarray,
    weights: np.ndarray,
    init_means: np.ndarray,
    max_iter: int = 200,
    tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run 1D EM starting from given initial means."""
    n = len(ky_points)
    k = len(init_means)
    reg = 1e-6

    means = init_means.copy()
    data_var = float(np.var(ky_points))
    variances = np.full(k, data_var * 0.1 + reg)
    mixing = np.ones(k) / k

    for _ in range(max_iter):
        # E-step
        log_resp = np.empty((n, k))
        for c in range(k):
            diff = ky_points - means[c]
            log_resp[:, c] = (
                np.log(mixing[c] + 1e-300)
                - 0.5 * np.log(2 * np.pi * variances[c])
                - 0.5 * diff**2 / variances[c]
            )
        log_norm = np.logaddexp.reduce(log_resp, axis=1, keepdims=True)
        resp = np.exp(log_resp - log_norm)

        # M-step
        prev_means = means.copy()
        for c in range(k):
            wr = weights * resp[:, c]
            n_c = wr.sum()
            if n_c < 1e-30:
                continue
            means[c] = (wr * ky_points).sum() / n_c
            diff = ky_points - means[c]
            variances[c] = (wr * diff**2).sum() / n_c + reg
            mixing[c] = n_c

        mixing /= mixing.sum()
        if np.max(np.abs(means - prev_means)) < tol:
            break

    return means, variances, mixing


def _weighted_em_fit_1d(
    ky_points: np.ndarray,
    weights: np.ndarray,
    n_components: int,
    max_iter: int = 200,
    tol: float = 1e-6,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit a 1D Gaussian mixture with flux weights via EM (KMeans init)."""
    from sklearn.cluster import KMeans

    n = len(ky_points)
    k = n_components
    reg = 1e-6

    # KMeans initialization
    km = KMeans(n_clusters=k, n_init=5, random_state=random_state)  # type: ignore[arg-type]
    km.fit(ky_points.reshape(-1, 1), sample_weight=weights)
    labels = km.labels_

    means = np.empty(k)
    variances = np.empty(k)
    mixing = np.empty(k)

    for c in range(k):
        mask = labels == c
        w_c = weights[mask]
        n_c = w_c.sum()
        if n_c < 1e-30:
            means[c] = float(km.cluster_centers_[c, 0])
            variances[c] = reg
            mixing[c] = 1e-30
            continue
        means[c] = (w_c * ky_points[mask]).sum() / n_c
        diff = ky_points[mask] - means[c]
        variances[c] = (w_c * diff**2).sum() / n_c + reg
        mixing[c] = n_c

    mixing /= mixing.sum()

    # EM loop
    for _ in range(max_iter):
        # E-step
        log_resp = np.empty((n, k))
        for c in range(k):
            diff = ky_points - means[c]
            log_resp[:, c] = (
                np.log(mixing[c] + 1e-300)
                - 0.5 * np.log(2 * np.pi * variances[c])
                - 0.5 * diff**2 / variances[c]
            )
        log_norm = np.logaddexp.reduce(log_resp, axis=1, keepdims=True)
        resp = np.exp(log_resp - log_norm)

        # M-step
        prev_means = means.copy()
        for c in range(k):
            wr = weights * resp[:, c]
            n_c = wr.sum()
            if n_c < 1e-30:
                continue
            means[c] = (wr * ky_points).sum() / n_c
            diff = ky_points - means[c]
            variances[c] = (wr * diff**2).sum() / n_c + reg
            mixing[c] = n_c

        mixing /= mixing.sum()
        if np.max(np.abs(means - prev_means)) < tol:
            break

    return means, variances, mixing


# ============================================================================
# Single-frame fitting
# ============================================================================


def fit_gmm_1d(
    q_ky: np.ndarray,
    ky: np.ndarray,
    n_components: int = 2,
    weight_threshold: float = 0.10,
) -> GMM1DFrameResult:
    """Fit a 1D GMM to a ky-marginal flux profile Q(ky).

    Args:
        q_ky: 1D flux profile, shape (n_ky,).
        ky: Binormal wavenumber grid, shape (n_ky,).
        n_components: Number of Gaussian components.
        weight_threshold: Minimum weight for a component to be counted as active.

    Returns:
        GMM1DFrameResult with components sorted by descending weight.
    """
    flux = np.maximum(q_ky, 0.0)
    total = float(flux.sum())

    if total < 1e-30:
        return GMM1DFrameResult(
            means=np.array([float(ky[len(ky) // 2])]),
            variances=np.array([float(np.var(ky))]),
            weights=np.array([1.0]),
            n_active=1,
        )

    sample_weights = flux / total

    peak_positions = _find_peaks_1d(q_ky, ky, max_peaks=n_components)
    n_found = len(peak_positions)

    if n_found >= n_components:
        means, variances, mixing = _em_from_initial_means_1d(
            ky, sample_weights, peak_positions[:n_components]
        )
    else:
        means, variances, mixing = _weighted_em_fit_1d(ky, sample_weights, n_components)

    order = np.argsort(-mixing)
    means = means[order]
    variances = variances[order]
    mixing = mixing[order]
    n_active = int((mixing > weight_threshold).sum())

    return GMM1DFrameResult(
        means=means,
        variances=variances,
        weights=mixing,
        n_active=max(n_active, 1),
    )


# ============================================================================
# Component matching
# ============================================================================


def _match_components_1d(
    prev: GMM1DFrameResult,
    curr: GMM1DFrameResult,
) -> GMM1DFrameResult:
    """Reorder *curr* components to best match *prev* by mean proximity."""
    from scipy.optimize import linear_sum_assignment

    cost = np.abs(prev.means[:, None] - curr.means[None, :])
    _, col_ind = linear_sum_assignment(cost)
    return GMM1DFrameResult(
        means=curr.means[col_ind],
        variances=curr.variances[col_ind],
        weights=curr.weights[col_ind],
        n_active=curr.n_active,
    )


# ============================================================================
# Batch fitting across frames
# ============================================================================


def fit_gmm_1d_all_frames(
    all_data: dict[tuple[int, int], np.ndarray],
    kx: np.ndarray,
    ky: np.ndarray,
    max_components: int = 4,
    n_gaussians: int | None = None,
) -> dict[tuple[int, int], list[GMM1DFrameResult]]:
    """Fit 1D GMM to each frame for all (species_row, flux_col) entries.

    Integrates out kx per frame, then fits a 1D GMM on Q(ky).  When *n_gaussians* is
    None, peak detection on the last 30% of frames (time-averaged, kx-integrated)
    determines the component count per subplot.

    Components are reordered frame-to-frame via Hungarian matching for stable tracking.
    """
    results: dict[tuple[int, int], list[GMM1DFrameResult]] = {}
    for key, frames in all_data.items():
        # Integrate kx for all frames: (n_frames, n_kx, n_ky) → (n_frames, n_ky)
        q_ky_all = np.array([integrate_kx(frames[i]) for i in range(frames.shape[0])])

        if n_gaussians is not None:
            n_comp = n_gaussians
        else:
            n_tail = max(1, int(_PEAK_DETECTION_TAIL_FRACTION * q_ky_all.shape[0]))
            avg_q = np.mean(q_ky_all[-n_tail:], axis=0)
            peaks = _find_peaks_1d(avg_q, ky, max_peaks=max_components)
            n_comp = len(peaks)

        frame_results: list[GMM1DFrameResult] = []
        for i in range(q_ky_all.shape[0]):
            result = fit_gmm_1d(q_ky_all[i], ky, n_components=n_comp)
            if frame_results:
                result = _match_components_1d(frame_results[-1], result)
            frame_results.append(result)
        results[key] = frame_results
    return results


# ============================================================================
# Matplotlib plotting helper
# ============================================================================


def plot_gmm_1d_fit(
    ax: Axes,
    q_ky: np.ndarray,
    ky: np.ndarray,
    gmm_result: GMM1DFrameResult,
    weight_threshold: float = 0.10,
) -> None:
    """Overlay fitted 1D Gaussian components on a Q(ky) profile.

    Draws Q(ky) as a black line, each Gaussian component as a colored curve scaled by
    its mixing weight, and the sum of all components as a dashed grey line.
    """
    ax.plot(ky, q_ky, "k-", linewidth=1.5, label="Q(ky)")

    # Evaluate individual Gaussians on a fine grid for smooth curves
    ky_fine = np.linspace(float(ky.min()), float(ky.max()), 200)
    total_fit = np.zeros_like(ky_fine)
    # Scale factor: total area under Q(ky) ≈ sum(Q) * dk
    dk = float(ky[1] - ky[0]) if len(ky) > 1 else 1.0
    q_total = float(np.sum(q_ky)) * dk

    for i in range(len(gmm_result.weights)):
        if gmm_result.weights[i] < weight_threshold:
            continue
        mu = gmm_result.means[i]
        sigma2 = gmm_result.variances[i]
        sigma = np.sqrt(sigma2)
        amp = gmm_result.weights[i] * q_total / (np.sqrt(2 * np.pi) * sigma)
        gaussian = amp * np.exp(-0.5 * (ky_fine - mu) ** 2 / sigma2)
        total_fit += gaussian
        color = _GMM_COLORS[i % len(_GMM_COLORS)]
        ax.plot(ky_fine, gaussian, color=color, linewidth=1.5, alpha=0.8)
        ax.axvline(mu, color=color, linestyle="--", linewidth=0.8, alpha=0.5)

    ax.plot(ky_fine, total_fit, "k--", linewidth=1.0, alpha=0.6, label="GMM sum")
    ax.set_xlabel(r"$k_y \rho_s$")
    ax.set_ylabel(r"$Q(k_y)$")
    ax.legend(fontsize=8)


# ============================================================================
# Saturation onset detection from per-eddy energy stabilization
# ============================================================================

_MIN_ACTIVE_WEIGHT = 0.05  # Minimum average weight for an active component
_LOG_EPS = 1e-30  # Floor for log to avoid -inf


def _rolling_std(trace: np.ndarray, win: int) -> np.ndarray:
    """Compute rolling standard deviation over a trailing window."""
    return np.array(
        [float(np.std(trace[max(0, i - win + 1) : i + 1])) for i in range(len(trace))]
    )


def _detect_onset_from_trace(
    trace: np.ndarray,
    frame_times: list[float],
    win: int,
    fallback_time: float,
) -> float:
    """Find saturation onset in a single log-energy trace.

    Computes rolling std, uses the last 20% as saturated reference, and walks backward
    to find the last time it exceeds 2× reference.
    """
    n = len(trace)
    r_std = _rolling_std(trace, win)

    tail_start = max(0, n - max(1, n // 5))
    ref = float(np.median(r_std[tail_start:]))
    threshold = 2.0 * ref

    if threshold < 1e-30:
        return fallback_time

    for i in range(n - 1, -1, -1):
        if r_std[i] > threshold:
            return float(frame_times[i])

    return fallback_time


def detect_saturation_from_gmm(
    frame_results: list[GMM1DFrameResult],
    frame_times: list[float],
    q_ky_all: np.ndarray,
    window_fraction: float = 0.15,
    fallback_time: float = 200.0,
) -> tuple[float, np.ndarray]:
    """Detect saturation onset from per-eddy energy stabilization.

    For each GMM component i, computes the per-eddy energy
    E_i(t) = w_i(t) × Q_total(t), where w_i is the mixing weight and
    Q_total = sum(Q(ky)).  During the linear growth phase E_i grows
    exponentially; once saturated it fluctuates around a constant.

    Saturation onset is the latest per-component onset across all active
    components (the last mode to saturate).

    Args:
        frame_results: Per-frame GMM fit results (ordered in time).
        frame_times: Physical time in a/c_s for each frame.
        q_ky_all: ky-marginal flux per frame, shape (n_frames, n_ky).
        window_fraction: Fraction of total frames for the rolling window.
        fallback_time: Returned when detection fails (too few frames, etc.).

    Returns:
        Tuple of (onset_time, eddy_energies) where eddy_energies has shape
        (n_components, n_frames).
    """
    n = len(frame_results)
    n_comp = frame_results[0].means.shape[0]
    empty_energies = np.zeros((n_comp, max(n, 1)))

    if n < 10 or len(frame_times) != n:
        return fallback_time, empty_energies

    # Per-frame total flux
    q_total = np.sum(q_ky_all, axis=1)  # shape (n_frames,)

    # Per-eddy energy: E_i(t) = w_i(t) × Q_total(t)
    eddy_energies = np.zeros((n_comp, n))
    avg_weights = np.zeros(n_comp)
    for t, fr in enumerate(frame_results):
        for c in range(min(n_comp, fr.weights.shape[0])):
            eddy_energies[c, t] = fr.weights[c] * q_total[t]
            avg_weights[c] += fr.weights[c]
    avg_weights /= n

    # Detect onset per active component
    win = max(3, int(window_fraction * n))
    onset_times: list[float] = []
    for c in range(n_comp):
        if avg_weights[c] < _MIN_ACTIVE_WEIGHT:
            continue
        log_energy = np.log(eddy_energies[c] + _LOG_EPS)
        onset_c = _detect_onset_from_trace(log_energy, frame_times, win, fallback_time)
        onset_times.append(onset_c)

    if not onset_times:
        return fallback_time, eddy_energies

    # Last mode to saturate determines overall onset
    return max(onset_times), eddy_energies


def plot_eddy_energy_evolution(
    eddy_energies: np.ndarray,
    frame_times: list[float],
    onset_time: float,
    component_means: np.ndarray,
    save_path: Path | None = None,
    show: bool = False,
) -> None:
    """Plot per-eddy energy E_i(t) = w_i(t) × Q_total(t) over time.

    Args:
        eddy_energies: Shape (n_components, n_frames).
        frame_times: Physical time in a/c_s for each frame.
        onset_time: Detected saturation onset time in a/c_s.
        component_means: Time-averaged ky means for legend labels.
        save_path: Path to save the figure. If None, not saved.
        show: Whether to display the plot interactively.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5))
    times = np.asarray(frame_times)
    n_comp = eddy_energies.shape[0]

    for c in range(n_comp):
        energy = eddy_energies[c]
        if np.max(energy) < 1e-30:
            continue
        color = _GMM_COLORS[c % len(_GMM_COLORS)]
        label = f"Eddy {c} ($k_y \\approx {component_means[c]:.2f}$)"
        ax.plot(times, energy, color=color, linewidth=1.5, label=label)

    ax.axvline(
        onset_time,
        color="black",
        linestyle="--",
        linewidth=1.2,
        label=f"Saturation onset ({onset_time:.0f} a/c_s)",
    )
    ax.set_xlabel("Time [a/c_s]")
    ax.set_ylabel(r"$E_i(t) = w_i(t) \times Q_{\mathrm{total}}(t)$")
    ax.set_title("Per-Eddy Energy Evolution")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)


def _evaluate_gmm_on_grid(
    ky: np.ndarray,
    means: np.ndarray,
    variances: np.ndarray,
    weights: np.ndarray,
    q_total_dk: float,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Evaluate GMM components on a ky grid.

    Returns (total_fit, per_component_curves).
    """
    total_fit = np.zeros_like(ky, dtype=float)
    components: list[np.ndarray] = []
    for c in range(len(weights)):
        if weights[c] < _MIN_ACTIVE_WEIGHT:
            components.append(np.zeros_like(ky, dtype=float))
            continue
        sigma = np.sqrt(variances[c])
        amp = weights[c] * q_total_dk / (np.sqrt(2 * np.pi) * sigma)
        g = amp * np.exp(-0.5 * (ky - means[c]) ** 2 / variances[c])
        total_fit += g
        components.append(g)
    return total_fit, components


def compute_gmm_fit_error(
    frame_results: list[GMM1DFrameResult],
    frame_times: list[float],
    q_ky_all: np.ndarray,
    ky: np.ndarray,
    onset_time: float,
) -> float:
    """Compute relative L2 error between averaged Q(ky) and averaged GMM fit.

    Evaluates the GMM sum on the data ky grid in the post-onset window and
    returns ``||Q_avg - GMM_sum||_2 / ||Q_avg||_2``.

    Returns nan if there are fewer than 2 post-onset frames.
    """
    times = np.asarray(frame_times)
    post_onset = times >= onset_time
    if post_onset.sum() < 2:
        return float("nan")

    avg_q = np.mean(q_ky_all[post_onset], axis=0)

    post_results = [fr for fr, m in zip(frame_results, post_onset) if m]
    n_comp = post_results[0].means.shape[0]
    avg_means = np.zeros(n_comp)
    avg_vars = np.zeros(n_comp)
    avg_weights = np.zeros(n_comp)
    for fr in post_results:
        k = min(n_comp, fr.means.shape[0])
        avg_means[:k] += fr.means[:k]
        avg_vars[:k] += fr.variances[:k]
        avg_weights[:k] += fr.weights[:k]
    n_post = len(post_results)
    avg_means /= n_post
    avg_vars /= n_post
    avg_weights /= n_post

    dk = float(ky[1] - ky[0]) if len(ky) > 1 else 1.0
    q_total_dk = float(np.sum(avg_q)) * dk

    gmm_sum, _ = _evaluate_gmm_on_grid(ky, avg_means, avg_vars, avg_weights, q_total_dk)

    norm_q = float(np.linalg.norm(avg_q))
    if norm_q < 1e-30:
        return float("nan")

    return float(np.linalg.norm(avg_q - gmm_sum)) / norm_q


def plot_gmm_fit_verification(
    frame_results: list[GMM1DFrameResult],
    frame_times: list[float],
    q_ky_all: np.ndarray,
    ky: np.ndarray,
    onset_time: float,
    save_path: Path | None = None,
    show: bool = False,
) -> float:
    """Overlay time-averaged Q(ky) with the time-averaged GMM fit.

    Averages both the raw spectrum and the GMM Gaussian components over
    post-onset frames.  Computes and displays the relative L2 error.

    Args:
        frame_results: Per-frame GMM fit results (ordered in time).
        frame_times: Physical time in a/c_s for each frame.
        q_ky_all: ky-marginal flux per frame, shape (n_frames, n_ky).
        ky: Binormal wavenumber grid, shape (n_ky,).
        onset_time: Saturation onset time in a/c_s.
        save_path: Path to save the figure. If None, not saved.
        show: Whether to display the plot interactively.

    Returns:
        Relative L2 error (||Q_avg - GMM_sum||_2 / ||Q_avg||_2), or nan.
    """
    import matplotlib.pyplot as plt

    times = np.asarray(frame_times)
    post_onset = times >= onset_time
    if post_onset.sum() < 2:
        return float("nan")

    # Average Q(ky) over post-onset frames
    avg_q = np.mean(q_ky_all[post_onset], axis=0)

    # Average GMM parameters over post-onset frames
    post_results = [fr for fr, m in zip(frame_results, post_onset) if m]
    n_comp = post_results[0].means.shape[0]
    avg_means = np.zeros(n_comp)
    avg_vars = np.zeros(n_comp)
    avg_weights = np.zeros(n_comp)
    for fr in post_results:
        k = min(n_comp, fr.means.shape[0])
        avg_means[:k] += fr.means[:k]
        avg_vars[:k] += fr.variances[:k]
        avg_weights[:k] += fr.weights[:k]
    n_post = len(post_results)
    avg_means /= n_post
    avg_vars /= n_post
    avg_weights /= n_post

    dk = float(ky[1] - ky[0]) if len(ky) > 1 else 1.0
    q_total_dk = float(np.sum(avg_q)) * dk

    # Evaluate on data grid for L2 error
    gmm_on_data, _ = _evaluate_gmm_on_grid(
        ky, avg_means, avg_vars, avg_weights, q_total_dk
    )
    norm_q = float(np.linalg.norm(avg_q))
    l2_error = (
        float(np.linalg.norm(avg_q - gmm_on_data)) / norm_q
        if norm_q > 1e-30
        else float("nan")
    )

    # Evaluate on fine grid for smooth plot
    ky_fine = np.linspace(float(ky.min()), float(ky.max()), 300)
    total_fit_fine, comp_curves = _evaluate_gmm_on_grid(
        ky_fine, avg_means, avg_vars, avg_weights, q_total_dk
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(ky, avg_q, "k-", linewidth=2.0, label="Avg Q(ky) [data]")

    for c in range(n_comp):
        if avg_weights[c] < _MIN_ACTIVE_WEIGHT:
            continue
        color = _GMM_COLORS[c % len(_GMM_COLORS)]
        ax.plot(
            ky_fine,
            comp_curves[c],
            color=color,
            linewidth=1.5,
            alpha=0.8,
            label=f"Comp {c} ($k_y = {avg_means[c]:.2f}$, w = {avg_weights[c]:.2f})",
        )

    ax.plot(ky_fine, total_fit_fine, "k--", linewidth=1.5, alpha=0.7, label="GMM sum")

    ax.set_xlabel(r"$k_y \rho_s$")
    ax.set_ylabel(r"$Q(k_y)$")
    ax.set_title(
        f"GMM Fit Verification (t > {onset_time:.0f} a/c_s) — L2 error: {l2_error:.1%}"
    )
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return l2_error
