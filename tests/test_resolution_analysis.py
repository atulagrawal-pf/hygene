"""Tests for spatial resolution convergence analysis."""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from hygene.convergence_types import ConvergenceStatus
from hygene.resolution_analysis import (
    ResolutionCheck,
    assess_resolution_convergence,
    plot_power_evolution,
    plot_spectrum,
)

matplotlib.use("Agg")


def _make_synthetic_field(
    n_kx: int = 8, n_ky: int = 16, n_t: int = 200
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create synthetic field(kx, ky, t) with power decaying in ky."""
    kx = np.linspace(0.05, 1.0, n_kx)
    ky = np.linspace(0.05, 2.0, n_ky)
    time = np.linspace(0, 100, n_t)

    rng = np.random.default_rng(42)
    field = np.zeros((n_kx, n_ky, n_t), dtype=complex)
    for j, k in enumerate(ky):
        amplitude = 1.0 / (1.0 + k**2)
        field[:, j, :] = amplitude * (
            rng.standard_normal((n_kx, n_t)) + 1j * rng.standard_normal((n_kx, n_t))
        )
    return field, time, kx, ky


def test_spectrum_from_field_ky() -> None:
    """plot_spectrum with field= should plot P(ky) from synthetic field data."""
    field, time, _, ky = _make_synthetic_field()

    ax = plot_spectrum(
        p_k=np.array([]),
        wavenumber=ky,
        axis="ky",
        title="Test P(ky)",
        field=field,
        time=time,
    )

    assert ax.get_title() == "Test P(ky)"
    assert ax.get_xlabel() == r"$k_y \rho_s$"
    assert ax.get_ylabel() == r"$P(k_y \rho_s)$"
    assert len(ax.get_lines()) == 3
    plt.close(ax.get_figure())


def test_spectrum_from_field_kx() -> None:
    """plot_spectrum with field= should also work for kx axis."""
    field, time, kx, _ = _make_synthetic_field()

    ax = plot_spectrum(
        p_k=np.array([]),
        wavenumber=kx,
        axis="kx",
        title="Test P(kx)",
        field=field,
        time=time,
    )

    assert ax.get_title() == "Test P(kx)"
    assert ax.get_xlabel() == r"$k_x \rho_s$"
    assert ax.get_ylabel() == r"$P(k_x \rho_s)$"
    assert len(ax.get_lines()) == 3
    plt.close(ax.get_figure())


def test_power_evolution_from_field() -> None:
    """plot_power_evolution with field= should plot P(k, t) heatmap."""
    field, time, _, ky = _make_synthetic_field()

    ax = plot_power_evolution(
        power_k_t=np.array([]),
        time=time,
        wavenumber=ky,
        axis="ky",
        title="Test P(ky,t)",
        field=field,
    )

    assert ax.get_title() == "Test P(ky,t)"
    assert ax.get_xlabel() == r"Time [$a/c_s$]"
    assert ax.get_ylabel() == r"$k_y \rho_s$"
    plt.close(ax.get_figure())


def test_resolution_convergence_resolved() -> None:
    """Well-resolved field should pass both checks."""
    n_kx, n_ky, n_t = 32, 32, 200
    kx = np.linspace(0.05, 3.0, n_kx)
    ky = np.linspace(0.05, 3.0, n_ky)
    time = np.linspace(0, 100, n_t)

    rng = np.random.default_rng(42)
    field = np.zeros((n_kx, n_ky, n_t), dtype=complex)
    for i, kx_val in enumerate(kx):
        for j, ky_val in enumerate(ky):
            amplitude = np.exp(-((kx_val - 0.5) ** 2 + (ky_val - 0.5) ** 2) / 0.2)
            field[i, j, :] = amplitude * (
                rng.standard_normal(n_t) + 1j * rng.standard_normal(n_t)
            )

    results = assess_resolution_convergence(field, time, kx, ky)

    assert "kx" in results and "ky" in results
    for axis_name in ("kx", "ky"):
        check = results[axis_name]
        assert isinstance(check, ResolutionCheck)
        assert check.axis == axis_name
        assert check.high_k_decay_passed
        assert check.k_min_below_peak_passed
        assert check.status == ConvergenceStatus.CONVERGED
        assert check.tail_to_peak_ratio < 0.01
        assert check.peak_to_kmin_ratio > 2.0


def test_resolution_convergence_underresolved() -> None:
    """Field with power piling up at high k should fail the decay check."""
    n_kx, n_ky, n_t = 16, 16, 200
    kx = np.linspace(0.05, 2.0, n_kx)
    ky = np.linspace(0.05, 2.0, n_ky)
    time = np.linspace(0, 100, n_t)

    rng = np.random.default_rng(42)
    field = np.zeros((n_kx, n_ky, n_t), dtype=complex)
    for i, kx_val in enumerate(kx):
        for j, ky_val in enumerate(ky):
            field[i, j, :] = rng.standard_normal(n_t) + 1j * rng.standard_normal(n_t)

    results = assess_resolution_convergence(field, time, kx, ky)

    for axis_name in ("kx", "ky"):
        check = results[axis_name]
        assert not check.high_k_decay_passed
        assert check.status != ConvergenceStatus.CONVERGED
