"""GMM-based spectral mode fitting and visualization for 2D flux spectra.

Fits Gaussian Mixture Models to 2D flux spectrum frames (kx, ky) using a weighted
Expectation-Maximization algorithm that directly incorporates flux values as sample
weights.  KMeans (which supports sample_weight) provides the initialization; subsequent
EM iterations use the exact weights in the M-step.

Legacy replication-based helpers (``*_replication``) are retained for comparison but are
no longer called by the default pipeline.

Provides matplotlib ellipse overlays and Plotly contour/tracking trace helpers for
interactive HTML animations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import plotly.graph_objects as go
from matplotlib.axes import Axes

if TYPE_CHECKING:
    from sklearn.mixture import GaussianMixture

_GMM_COLORS: list[str] = [
    "#e41a1c",
    "#377eb8",
    "#4daf4a",
    "#984ea3",
    "#ff7f00",
    "#a65628",
]


@dataclass(frozen=True)
class GMMFrameResult:
    """Result of fitting a GMM to a single 2D flux spectrum frame.

    Attributes:
        means: Component mean positions in (kx, ky) order, shape (n_comp, 2).
        covariances: Component covariance matrices, shape (n_comp, 2, 2).
        weights: Component weights summing to 1, shape (n_comp,).
        n_active: Number of components with weight above threshold.
    """

    means: np.ndarray
    covariances: np.ndarray
    weights: np.ndarray
    n_active: int


# ============================================================================
# GMM fitting
# ============================================================================


def _build_gmm_samples_replication(
    flux_frame: np.ndarray,
    kx: np.ndarray,
    ky: np.ndarray,
    n_effective_samples: int = 5000,
) -> tuple[np.ndarray, int] | None:
    """Build weighted samples from a 2D flux frame using linear flux weights.

    Replicates grid points proportionally to their flux value so that sklearn's
    unweighted GMM approximates a flux-weighted fit.

    Returns:
        Tuple of (samples array of shape (n_samples, 2), number of grid points)
        or None if the flux is too small to fit.
    """
    kx_grid, ky_grid = np.meshgrid(kx, ky, indexing="ij")
    points = np.column_stack([kx_grid.ravel(), ky_grid.ravel()])
    flux_flat = np.maximum(flux_frame.ravel(), 0.0)

    total = float(flux_flat.sum())
    if total < 1e-30:
        return None

    probs = flux_flat / total
    counts = np.round(probs * n_effective_samples).astype(int)
    counts = np.maximum(counts, 0)
    if counts.sum() == 0:
        counts[np.argmax(flux_flat)] = n_effective_samples

    n_grid_points = int((flux_flat > 0).sum())
    return np.repeat(points, counts, axis=0), n_grid_points


def _gmm_bic_corrected_replication(
    gmm: GaussianMixture,
    samples: np.ndarray,
    n_true_samples: int,
) -> float:
    """Compute BIC using the true number of independent samples.

    sklearn's ``gmm.bic()`` uses ``len(samples)`` which is inflated by
    replication. We recompute with ``n_true_samples`` (the number of grid
    points with positive flux) so the complexity penalty is correct.
    """
    log_likelihood = gmm.score(samples) * len(samples)
    n_params = gmm._n_parameters()
    return -2 * log_likelihood + n_params * np.log(n_true_samples)


def _select_n_components_bic_replication(
    samples: np.ndarray,
    n_grid_points: int,
    max_components: int = 4,
) -> int:
    """Select the optimal number of GMM components via BIC on a single frame.

    Uses corrected BIC with the true number of grid points rather than the inflated
    replicated sample count.
    """
    from sklearn.mixture import GaussianMixture

    best_bic = np.inf
    best_n = 1
    for n in range(1, max_components + 1):
        gmm = GaussianMixture(n_components=n, random_state=42, max_iter=200)
        gmm.fit(samples)
        bic = _gmm_bic_corrected_replication(gmm, samples, n_grid_points)
        if bic < best_bic:
            best_bic = bic
            best_n = n
    return best_n


def _fit_gmm_to_2d_flux_replication(
    flux_frame: np.ndarray,
    kx: np.ndarray,
    ky: np.ndarray,
    n_components: int = 2,
    n_effective_samples: int = 5000,
    weight_threshold: float = 0.10,
) -> GMMFrameResult:
    """Fit a GMM to a single 2D flux spectrum frame via sample replication.

    Replicates grid points proportionally to their linear flux value so that
    sklearn's unweighted GMM approximates a flux-weighted fit. The number of
    components should be pre-selected (e.g. via BIC on a representative frame)
    for consistent tracking across timesteps.

    Args:
        flux_frame: 2D flux array, shape (n_kx, n_ky).
        kx: Radial wavenumber grid, shape (n_kx,).
        ky: Binormal wavenumber grid, shape (n_ky,).
        n_components: Number of GMM components to fit.
        n_effective_samples: Total number of replicated samples for fitting.
        weight_threshold: Minimum weight for a component to be counted as active.

    Returns:
        GMMFrameResult with components sorted by descending weight.
    """
    from sklearn.mixture import GaussianMixture

    result = _build_gmm_samples_replication(flux_frame, kx, ky, n_effective_samples)
    if result is None:
        centroid = np.array([[kx.mean(), ky.mean()]])
        cov = np.array([[[np.var(kx), 0.0], [0.0, np.var(ky)]]])
        return GMMFrameResult(
            means=centroid,
            covariances=cov,
            weights=np.array([1.0]),
            n_active=1,
        )

    samples, _ = result
    gmm = GaussianMixture(n_components=n_components, random_state=42, max_iter=200)
    gmm.fit(samples)

    assert gmm.weights_ is not None
    assert gmm.means_ is not None
    assert gmm.covariances_ is not None
    order = np.argsort(-gmm.weights_)
    means = gmm.means_[order]
    covariances = gmm.covariances_[order]
    weights = gmm.weights_[order]
    n_active = int((weights > weight_threshold).sum())

    return GMMFrameResult(
        means=means,
        covariances=covariances,
        weights=weights,
        n_active=max(n_active, 1),
    )


# ============================================================================
# Weighted EM fitting (replaces replication-based approach)
# ============================================================================


def _find_peaks(
    flux_frame: np.ndarray,
    kx: np.ndarray,
    ky: np.ndarray,
    max_peaks: int = 6,
    peak_threshold: float = 0.10,
) -> np.ndarray:
    """Find distinct local maxima in the 2D flux frame.

    Uses a greedy approach: find the global max, zero out a neighbourhood,
    repeat until the next peak is below *peak_threshold* times the global
    maximum or *max_peaks* is reached.

    Returns initial means in (kx, ky) order, shape (n_found, 2).  The number
    of rows is the detected peak count (at least 1).
    """
    from scipy.ndimage import gaussian_filter, maximum_filter

    smoothed = gaussian_filter(flux_frame.astype(float), sigma=1.0)
    local_max_mask = smoothed == maximum_filter(smoothed, size=3)
    candidate = smoothed * local_max_mask

    global_max = float(candidate.max())
    if global_max < 1e-30:
        return np.array([[kx.mean(), ky.mean()]])

    threshold = peak_threshold * global_max
    suppression_radius_kx = max(1, len(kx) // 6)
    suppression_radius_ky = max(1, len(ky) // 6)

    means_list: list[list[float]] = []
    for _ in range(max_peaks):
        val = float(candidate.max())
        if val < threshold and len(means_list) >= 1:
            break
        idx = int(np.argmax(candidate))
        ix, iy = np.unravel_index(idx, candidate.shape)
        ix, iy = int(ix), int(iy)
        means_list.append([kx[ix], ky[iy]])
        r_kx, r_ky = suppression_radius_kx, suppression_radius_ky
        candidate[
            max(0, ix - r_kx) : ix + r_kx + 1,
            max(0, iy - r_ky) : iy + r_ky + 1,
        ] = 0.0

    return np.array(means_list)


def _em_from_initial_means(
    points: np.ndarray,
    weights: np.ndarray,
    init_means: np.ndarray,
    max_iter: int = 200,
    tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run EM starting from given initial means with small isotropic covariances."""
    from scipy.special import logsumexp

    n, d = points.shape
    k = init_means.shape[0]
    reg = 1e-6

    means = init_means.copy()
    # Small initial covariance: fraction of the data range per axis
    data_var = np.var(points, axis=0)
    covariances = np.array([np.diag(data_var * 0.1) + reg * np.eye(d)] * k)
    mixing = np.ones(k) / k

    for _ in range(max_iter):
        # E-step
        log_resp = np.empty((n, k))
        for c in range(k):
            diff = points - means[c]
            cov_inv = np.linalg.inv(covariances[c])
            log_det = np.log(np.linalg.det(covariances[c]) + 1e-300)
            mahal = np.sum(diff @ cov_inv * diff, axis=1)
            log_resp[:, c] = np.log(mixing[c] + 1e-300) - 0.5 * (
                d * np.log(2 * np.pi) + log_det + mahal
            )
        log_norm: np.ndarray = np.asarray(logsumexp(log_resp, axis=1, keepdims=True))
        resp = np.exp(log_resp - log_norm)

        # M-step
        prev_means = means.copy()
        for c in range(k):
            wr = weights * resp[:, c]
            n_c = wr.sum()
            if n_c < 1e-30:
                continue
            means[c] = (wr[:, None] * points).sum(axis=0) / n_c
            diff = points - means[c]
            covariances[c] = (
                wr[:, None, None] * (diff[:, :, None] * diff[:, None, :])
            ).sum(axis=0) / n_c + reg * np.eye(d)
            mixing[c] = n_c

        mixing /= mixing.sum()
        if np.max(np.linalg.norm(means - prev_means, axis=1)) < tol:
            break

    return means, covariances, mixing


def _weighted_em_fit(
    points: np.ndarray,
    weights: np.ndarray,
    n_components: int,
    max_iter: int = 200,
    tol: float = 1e-6,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit a Gaussian mixture to *points* with exact sample *weights* via EM.

    Args:
        points: Data matrix, shape (N, 2).
        weights: Non-negative weights summing to 1, shape (N,).
        n_components: Number of Gaussian components.
        max_iter: Maximum EM iterations.
        tol: Convergence tolerance on max mean shift.
        random_state: Seed for KMeans initialization.

    Returns:
        Tuple of (means (K, 2), covariances (K, 2, 2), mixing_weights (K,)).
    """
    from scipy.special import logsumexp
    from sklearn.cluster import KMeans

    n, d = points.shape
    k = n_components
    reg = 1e-6

    # --- Initialization via weighted KMeans ---
    km = KMeans(n_clusters=k, n_init=5, random_state=random_state)  # type: ignore[arg-type]
    km.fit(points, sample_weight=weights)
    labels = km.labels_

    means = np.empty((k, d))
    covariances = np.empty((k, d, d))
    mixing = np.empty(k)

    for c in range(k):
        mask = labels == c
        w_c = weights[mask]
        n_c = w_c.sum()
        if n_c < 1e-30:
            means[c] = km.cluster_centers_[c]
            covariances[c] = np.eye(d) * reg
            mixing[c] = 1e-30
            continue
        means[c] = (w_c[:, None] * points[mask]).sum(axis=0) / n_c
        diff = points[mask] - means[c]
        covariances[c] = (
            w_c[:, None, None] * (diff[:, :, None] * diff[:, None, :])
        ).sum(axis=0) / n_c + reg * np.eye(d)
        mixing[c] = n_c

    mixing /= mixing.sum()

    # --- EM loop ---
    for _ in range(max_iter):
        # E-step: compute log-responsibilities (N, K)
        log_resp = np.empty((n, k))
        for c in range(k):
            diff = points - means[c]
            cov_inv = np.linalg.inv(covariances[c])
            log_det = np.log(np.linalg.det(covariances[c]) + 1e-300)
            mahal = np.sum(diff @ cov_inv * diff, axis=1)
            log_resp[:, c] = np.log(mixing[c] + 1e-300) - 0.5 * (
                d * np.log(2 * np.pi) + log_det + mahal
            )
        log_norm: np.ndarray = np.asarray(logsumexp(log_resp, axis=1, keepdims=True))
        resp = np.exp(log_resp - log_norm)  # (N, K)

        # M-step: incorporate sample weights
        prev_means = means.copy()
        for c in range(k):
            wr = weights * resp[:, c]  # (N,)
            n_c = wr.sum()
            if n_c < 1e-30:
                continue
            means[c] = (wr[:, None] * points).sum(axis=0) / n_c
            diff = points - means[c]
            covariances[c] = (
                wr[:, None, None] * (diff[:, :, None] * diff[:, None, :])
            ).sum(axis=0) / n_c + reg * np.eye(d)
            mixing[c] = n_c

        mixing /= mixing.sum()

        if np.max(np.linalg.norm(means - prev_means, axis=1)) < tol:
            break

    return means, covariances, mixing


def _weighted_log_likelihood(
    points: np.ndarray,
    weights: np.ndarray,
    means: np.ndarray,
    covariances: np.ndarray,
    mixing: np.ndarray,
) -> float:
    """Compute the weighted log-likelihood of the mixture model."""
    from scipy.special import logsumexp

    n, d = points.shape
    k = means.shape[0]
    log_components = np.empty((n, k))
    for c in range(k):
        diff = points - means[c]
        cov_inv = np.linalg.inv(covariances[c])
        log_det = np.log(np.linalg.det(covariances[c]) + 1e-300)
        mahal = np.sum(diff @ cov_inv * diff, axis=1)
        log_components[:, c] = np.log(mixing[c] + 1e-300) - 0.5 * (
            d * np.log(2 * np.pi) + log_det + mahal
        )
    log_mixture: np.ndarray = np.asarray(logsumexp(log_components, axis=1))
    return float((weights * log_mixture).sum())


def _weighted_bic(
    points: np.ndarray,
    weights: np.ndarray,
    means: np.ndarray,
    covariances: np.ndarray,
    mixing: np.ndarray,
) -> float:
    """BIC for a weighted GMM.

    The weighted log-likelihood ``Σ w_n log p(x_n)`` is an *average* (weights
    sum to 1), so we multiply by ``n_effective`` to obtain a total
    log-likelihood comparable to the ``n_params * log(N)`` penalty, matching
    the standard BIC derivation and the corrected BIC used in the
    replication-based approach.
    """
    ll_avg = _weighted_log_likelihood(points, weights, means, covariances, mixing)
    k = means.shape[0]
    d = means.shape[1]
    # Free parameters: k means*d + k covariances*(d*(d+1)/2) + (k-1) mixing
    n_params = k * d + k * d * (d + 1) // 2 + (k - 1)
    n_effective = int((weights > 0).sum())
    return -2.0 * n_effective * ll_avg + n_params * np.log(max(n_effective, 1))


def _select_n_components_bic(
    flux_frame: np.ndarray,
    kx: np.ndarray,
    ky: np.ndarray,
    max_components: int = 4,
) -> int:
    """Select optimal component count via BIC using weighted EM."""
    kx_grid, ky_grid = np.meshgrid(kx, ky, indexing="ij")
    points = np.column_stack([kx_grid.ravel(), ky_grid.ravel()])
    flux_flat = np.maximum(flux_frame.ravel(), 0.0)
    total = float(flux_flat.sum())
    if total < 1e-30:
        return 1
    weights = flux_flat / total

    best_bic = np.inf
    best_n = 1
    for n in range(1, max_components + 1):
        means, covs, mix = _weighted_em_fit(points, weights, n)
        bic = _weighted_bic(points, weights, means, covs, mix)
        if bic < best_bic:
            best_bic = bic
            best_n = n
    return best_n


def _fit_gmm_to_2d_flux(
    flux_frame: np.ndarray,
    kx: np.ndarray,
    ky: np.ndarray,
    n_components: int = 2,
    weight_threshold: float = 0.10,
) -> GMMFrameResult:
    """Fit a GMM to a single 2D flux spectrum frame using weighted EM.

    Directly uses flux values as sample weights in the EM algorithm, avoiding
    quantization noise from the replication-based approach.

    Args:
        flux_frame: 2D flux array, shape (n_kx, n_ky).
        kx: Radial wavenumber grid, shape (n_kx,).
        ky: Binormal wavenumber grid, shape (n_ky,).
        n_components: Number of GMM components to fit.
        weight_threshold: Minimum weight for a component to be counted as active.

    Returns:
        GMMFrameResult with components sorted by descending weight.
    """
    kx_grid, ky_grid = np.meshgrid(kx, ky, indexing="ij")
    points = np.column_stack([kx_grid.ravel(), ky_grid.ravel()])
    flux_flat = np.maximum(flux_frame.ravel(), 0.0)
    total = float(flux_flat.sum())

    if total < 1e-30:
        centroid = np.array([[kx.mean(), ky.mean()]])
        cov = np.array([[[np.var(kx), 0.0], [0.0, np.var(ky)]]])
        return GMMFrameResult(
            means=centroid,
            covariances=cov,
            weights=np.array([1.0]),
            n_active=1,
        )

    sample_weights = flux_flat / total

    # Peak-initialised EM: seeds each Gaussian on a distinct local maximum
    # found via scipy.ndimage, so components start on separate blobs.
    peak_means = _find_peaks(flux_frame, kx, ky, max_peaks=n_components)
    n_found = peak_means.shape[0]

    if n_found >= n_components:
        # Enough peaks found — use peak-initialised EM
        means, covariances, mixing = _em_from_initial_means(
            points, sample_weights, peak_means[:n_components]
        )
    else:
        # Fewer peaks than requested — fall back to KMeans-initialised EM
        # which handles arbitrary component counts robustly
        means, covariances, mixing = _weighted_em_fit(
            points, sample_weights, n_components
        )

    order = np.argsort(-mixing)
    means = means[order]
    covariances = covariances[order]
    mixing = mixing[order]
    n_active = int((mixing > weight_threshold).sum())

    return GMMFrameResult(
        means=means,
        covariances=covariances,
        weights=mixing,
        n_active=max(n_active, 1),
    )


def _match_components(
    prev: GMMFrameResult,
    curr: GMMFrameResult,
) -> GMMFrameResult:
    """Reorder *curr* components to best match *prev* by mean proximity.

    Uses the Hungarian algorithm so each component in the current frame is assigned to
    the closest component in the previous frame, giving stable colour/label identity
    across time.
    """
    from scipy.optimize import linear_sum_assignment

    cost = np.linalg.norm(prev.means[:, None, :] - curr.means[None, :, :], axis=2)
    _, col_ind = linear_sum_assignment(cost)
    return GMMFrameResult(
        means=curr.means[col_ind],
        covariances=curr.covariances[col_ind],
        weights=curr.weights[col_ind],
        n_active=curr.n_active,
    )


def _fit_gmm_all_frames(
    all_data: dict[tuple[int, int], np.ndarray],
    kx: np.ndarray,
    ky: np.ndarray,
    max_components: int = 4,
    n_gaussians: int | None = None,
) -> dict[tuple[int, int], list[GMMFrameResult]]:
    """Fit GMM to each frame for all (species_row, flux_col) entries.

    When *n_gaussians* is given, that fixed count is used for every subplot.
    Otherwise, peak detection via ``_find_peaks`` on the last 5% of frames
    (time-averaged) determines the component count per subplot so that
    component tracking is consistent over time. Averaging smooths
    single-frame noise and gives more robust peak positions.

    Components are reordered frame-to-frame via Hungarian matching on the means so that
    each component index tracks the same physical mode over time.
    """
    results: dict[tuple[int, int], list[GMMFrameResult]] = {}
    for key, frames in all_data.items():
        if n_gaussians is not None:
            n_comp = n_gaussians
        else:
            # Average last 5% of frames for robust peak detection
            n_tail = max(1, int(0.05 * frames.shape[0]))
            avg_frame = np.mean(frames[-n_tail:], axis=0)
            peaks = _find_peaks(avg_frame, kx, ky, max_peaks=max_components)
            n_comp = peaks.shape[0]

        frame_results: list[GMMFrameResult] = []
        for i in range(frames.shape[0]):
            result = _fit_gmm_to_2d_flux(frames[i], kx, ky, n_components=n_comp)
            if frame_results:
                result = _match_components(frame_results[-1], result)
            frame_results.append(result)
        results[key] = frame_results
    return results


# ============================================================================
# Ellipse / Mahalanobis geometry
# ============================================================================


def _gmm_ellipse_points(
    mean: np.ndarray,
    cov: np.ndarray,
    n_std: float = 2.0,
    n_points: int = 60,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute parametric ellipse boundary in plot coordinates (x=ky, y=kx).

    Args:
        mean: Component mean in (kx, ky) order, shape (2,).
        cov: Component covariance in (kx, ky) space, shape (2, 2).
        n_std: Number of standard deviations for the ellipse radius.
        n_points: Number of points on the boundary.

    Returns:
        (x_pts, y_pts) arrays in plot coordinates (ky, kx).
    """
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    a = n_std * np.sqrt(eigvals[0])
    b = n_std * np.sqrt(eigvals[1])

    t = np.linspace(0, 2 * np.pi, n_points + 1)
    kx_pts = mean[0] + a * np.cos(t) * eigvecs[0, 0] + b * np.sin(t) * eigvecs[0, 1]
    ky_pts = mean[1] + a * np.cos(t) * eigvecs[1, 0] + b * np.sin(t) * eigvecs[1, 1]

    # Plot convention: x = ky, y = kx
    return ky_pts, kx_pts


def _mahalanobis_on_grid(
    mean: np.ndarray,
    cov: np.ndarray,
    kx: np.ndarray,
    ky: np.ndarray,
) -> np.ndarray:
    """Compute Mahalanobis distance from a Gaussian component on the (kx, ky) grid.

    Contouring the result at level ``n_std`` produces the same ellipse as
    ``_gmm_ellipse_points`` without computing the boundary manually.

    Returns:
        Array of shape (n_kx, n_ky).
    """
    kx_grid, ky_grid = np.meshgrid(kx, ky, indexing="ij")
    dx = kx_grid - mean[0]
    dy = ky_grid - mean[1]
    cov_inv = np.linalg.inv(cov)
    return np.sqrt(
        cov_inv[0, 0] * dx**2 + 2 * cov_inv[0, 1] * dx * dy + cov_inv[1, 1] * dy**2
    )


# ============================================================================
# Matplotlib overlay
# ============================================================================


def _draw_gmm_ellipses(
    ax: Axes,
    gmm_result: GMMFrameResult,
    weight_threshold: float = 0.10,
    n_std: float = 2.0,
) -> None:
    """Overlay GMM component ellipses on a 2D heatmap axes.

    Draws one ellipse per active component, sized to ``n_std`` standard
    deviations from the eigendecomposition of each component's covariance.
    Coordinates follow the pcolormesh convention (ky on x-axis, kx on y-axis).
    """
    for i in range(len(gmm_result.weights)):
        if gmm_result.weights[i] < weight_threshold:
            continue
        x_pts, y_pts = _gmm_ellipse_points(
            gmm_result.means[i], gmm_result.covariances[i], n_std
        )
        ax.plot(x_pts, y_pts, color="red", linewidth=1.5, alpha=0.8)


# ============================================================================
# Plotly trace helpers for interactive HTML
# ============================================================================


def add_gmm_contour_traces(
    plotly_fig: go.Figure,
    frame_results: list[GMMFrameResult],
    kx: np.ndarray,
    ky: np.ndarray,
    row: int,
    col: int,
    weight_threshold: float = 0.10,
) -> list[int]:
    """Add per-component Mahalanobis contour traces on a heatmap subplot.

    Uses the first frame to initialise contour data. Returns the Plotly trace
    indices so the slider can update them later via ``update_gmm_slider_data``.
    """
    gmm_r = frame_results[0]
    n_comp = gmm_r.weights.shape[0]
    contour_indices: list[int] = []

    for comp_idx in range(n_comp):
        trace_idx = len(plotly_fig.data)  # type: ignore[arg-type]
        if gmm_r.weights[comp_idx] >= weight_threshold:
            mahal = _mahalanobis_on_grid(
                gmm_r.means[comp_idx], gmm_r.covariances[comp_idx], kx, ky
            )
        else:
            mahal = np.full((len(kx), len(ky)), 999.0)
        plotly_fig.add_trace(
            go.Contour(
                z=mahal,
                x=ky,
                y=kx,
                contours=dict(
                    start=2.0,
                    end=2.0,
                    size=1,
                    coloring="lines",
                ),
                line=dict(
                    color=_GMM_COLORS[comp_idx % len(_GMM_COLORS)],
                    width=2,
                ),
                showscale=False,
                showlegend=False,
                hoverinfo="skip",
            ),
            row=row,
            col=col,
        )
        contour_indices.append(trace_idx)

    return contour_indices


def add_gmm_tracking_traces(
    plotly_fig: go.Figure,
    frame_results: list[GMMFrameResult],
    frame_times: list[float],
    row: int,
    col: int,
    show_legend: bool = False,
) -> tuple[int, tuple[float, float]]:
    """Add weight, mean_ky, and sigma_rms traces with a vertical time marker.

    Returns (time_marker_trace_index, (y_lo, y_hi)) so the caller can pin the y-axis
    range and update the marker via the slider.
    """
    n_comp = frame_results[0].weights.shape[0]

    all_y: list[float] = []

    # --- Weights (solid) ---
    for comp_idx in range(n_comp):
        weights = [float(r.weights[comp_idx]) for r in frame_results]
        all_y.extend(weights)
        plotly_fig.add_trace(
            go.Scatter(
                x=frame_times,
                y=weights,
                mode="lines",
                name=f"Weight {comp_idx}",
                line=dict(color=_GMM_COLORS[comp_idx % len(_GMM_COLORS)], width=2),
                showlegend=show_legend,
            ),
            row=row,
            col=col,
        )

    # --- Mean ky (dashed + markers) ---
    for comp_idx in range(n_comp):
        mean_ky = [float(r.means[comp_idx, 1]) for r in frame_results]
        all_y.extend(mean_ky)
        plotly_fig.add_trace(
            go.Scatter(
                x=frame_times,
                y=mean_ky,
                mode="lines+markers",
                name=f"Mean k<sub>y</sub> {comp_idx}",
                line=dict(
                    color=_GMM_COLORS[comp_idx % len(_GMM_COLORS)],
                    dash="dash",
                    width=2,
                ),
                marker=dict(size=3),
                showlegend=show_legend,
            ),
            row=row,
            col=col,
        )

    # --- RMS sigma (dotted) ---
    for comp_idx in range(n_comp):
        sigma_rms = [
            float(np.sqrt(0.5 * np.trace(r.covariances[comp_idx])))
            for r in frame_results
        ]
        all_y.extend(sigma_rms)
        plotly_fig.add_trace(
            go.Scatter(
                x=frame_times,
                y=sigma_rms,
                mode="lines",
                name=f"σ<sub>rms</sub> {comp_idx}",
                line=dict(
                    color=_GMM_COLORS[comp_idx % len(_GMM_COLORS)],
                    dash="dot",
                    width=2,
                ),
                showlegend=show_legend,
            ),
            row=row,
            col=col,
        )

    # Compute y-range from actual data with a small margin
    y_min = min(all_y)
    y_max = max(all_y)
    y_margin = max(0.05 * (y_max - y_min), 0.05)
    y_lo = y_min - y_margin
    y_hi = y_max + y_margin

    # Vertical time marker line (updated by slider)
    time_marker_idx = len(plotly_fig.data)  # type: ignore[arg-type]
    t0 = frame_times[0]
    plotly_fig.add_trace(
        go.Scatter(
            x=[t0, t0],
            y=[y_lo, y_hi],
            mode="lines",
            line=dict(color="gray", width=1.5, dash="dash"),
            showlegend=False,
            hoverinfo="skip",
        ),
        row=row,
        col=col,
    )
    return time_marker_idx, (y_lo, y_hi)


def update_gmm_slider_data(
    gmm_results: dict[tuple[int, int], list[GMMFrameResult]],
    ellipse_indices: dict[tuple[int, int], list[int]],
    fi: int,
    kx: np.ndarray,
    ky: np.ndarray,
    z_arr: list[np.ndarray | None],
    weight_threshold: float = 0.10,
) -> None:
    """Fill *z_arr* entries for GMM contour traces at frame *fi*."""
    for key, indices in ellipse_indices.items():
        gmm_r = gmm_results[key][fi]
        for comp_idx, tidx in enumerate(indices):
            if gmm_r.weights[comp_idx] >= weight_threshold:
                z_arr[tidx] = _mahalanobis_on_grid(
                    gmm_r.means[comp_idx],
                    gmm_r.covariances[comp_idx],
                    kx,
                    ky,
                )
            else:
                z_arr[tidx] = np.full((len(kx), len(ky)), 999.0)


def update_time_markers(
    time_marker_indices: list[int],
    t_val: float,
    x_arr: list[list[float] | None],
) -> None:
    """Fill *x_arr* entries for time marker lines at *t_val*."""
    for tidx in time_marker_indices:
        x_arr[tidx] = [t_val, t_val]
