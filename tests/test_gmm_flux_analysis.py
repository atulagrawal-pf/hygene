"""Tests for GMM-based spectral mode fitting."""

import numpy as np
from hygene.gmm_flux_analysis import (
    GMMFrameResult,
    _fit_gmm_all_frames,
    _fit_gmm_to_2d_flux,
    _weighted_em_fit,
)


def test_fit_gmm_recovers_known_blobs() -> None:
    """GMM should find two distinct components for a field with two Gaussian blobs."""
    n_kx, n_ky = 32, 32
    kx = np.linspace(-1.0, 1.0, n_kx)
    ky = np.linspace(-1.0, 1.0, n_ky)
    kx_grid, ky_grid = np.meshgrid(kx, ky, indexing="ij")

    center_a = (0.4, -0.3)
    center_b = (-0.4, 0.5)
    sigma = 0.15
    flux = np.exp(
        -((kx_grid - center_a[0]) ** 2 + (ky_grid - center_a[1]) ** 2) / (2 * sigma**2)
    ) + np.exp(
        -((kx_grid - center_b[0]) ** 2 + (ky_grid - center_b[1]) ** 2) / (2 * sigma**2)
    )

    result = _fit_gmm_to_2d_flux(flux, kx, ky)

    assert isinstance(result, GMMFrameResult)
    assert result.n_active >= 2
    assert result.weights.sum() > 0.99

    # The two dominant component means should be near the blob centers
    top2_means = result.means[:2]
    expected = np.array([center_a, center_b])
    for ec in expected:
        dists = np.linalg.norm(top2_means - ec, axis=1)
        assert float(np.min(dists)) < 0.25, (
            f"No GMM component near expected center {ec}, "
            f"closest distance {float(np.min(dists)):.3f}"
        )


def test_fit_gmm_uniform_flux() -> None:
    """GMM on a uniform flux field should return valid output with weights summing to
    1."""
    n_kx, n_ky = 16, 16
    kx = np.linspace(0.0, 1.0, n_kx)
    ky = np.linspace(0.0, 1.0, n_ky)
    flux = np.ones((n_kx, n_ky))

    result = _fit_gmm_to_2d_flux(flux, kx, ky)

    assert isinstance(result, GMMFrameResult)
    assert result.n_active >= 1
    np.testing.assert_allclose(result.weights.sum(), 1.0, atol=1e-6)
    assert result.means.shape == (result.weights.shape[0], 2)
    assert result.covariances.shape == (result.weights.shape[0], 2, 2)


def test_fit_gmm_all_frames_batch() -> None:
    """_fit_gmm_all_frames should return correct number of results per key."""
    n_kx, n_ky, n_frames = 16, 16, 5
    kx = np.linspace(0.0, 1.0, n_kx)
    ky = np.linspace(0.0, 1.0, n_ky)

    rng = np.random.default_rng(123)
    all_data: dict[tuple[int, int], np.ndarray] = {
        (0, 0): np.abs(rng.standard_normal((n_frames, n_kx, n_ky))),
        (0, 1): np.abs(rng.standard_normal((n_frames, n_kx, n_ky))),
    }

    results = _fit_gmm_all_frames(all_data, kx, ky)

    assert set(results.keys()) == {(0, 0), (0, 1)}
    for key, frame_results in results.items():
        assert len(frame_results) == n_frames
        for r in frame_results:
            assert isinstance(r, GMMFrameResult)
            assert r.n_active >= 1


def test_weighted_em_recovers_known_blobs() -> None:
    """Weighted EM should recover two blob centers from flux-weighted grid points."""
    n_kx, n_ky = 32, 32
    kx = np.linspace(-1.0, 1.0, n_kx)
    ky = np.linspace(-1.0, 1.0, n_ky)
    kx_grid, ky_grid = np.meshgrid(kx, ky, indexing="ij")

    center_a = (0.4, -0.3)
    center_b = (-0.4, 0.5)
    sigma = 0.15
    flux = np.exp(
        -((kx_grid - center_a[0]) ** 2 + (ky_grid - center_a[1]) ** 2) / (2 * sigma**2)
    ) + np.exp(
        -((kx_grid - center_b[0]) ** 2 + (ky_grid - center_b[1]) ** 2) / (2 * sigma**2)
    )

    points = np.column_stack([kx_grid.ravel(), ky_grid.ravel()])
    weights = np.maximum(flux.ravel(), 0.0)
    weights /= weights.sum()

    means, covariances, mixing = _weighted_em_fit(points, weights, n_components=2)

    assert means.shape == (2, 2)
    assert covariances.shape == (2, 2, 2)
    assert mixing.shape == (2,)
    np.testing.assert_allclose(mixing.sum(), 1.0, atol=1e-6)

    expected = np.array([center_a, center_b])
    for ec in expected:
        dists = np.linalg.norm(means - ec, axis=1)
        assert float(np.min(dists)) < 0.15, (
            f"No EM component near expected center {ec}, "
            f"closest distance {float(np.min(dists)):.3f}"
        )
