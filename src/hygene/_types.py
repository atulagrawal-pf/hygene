"""Type aliases for array annotations."""

from __future__ import annotations

import numpy as np

NpOrJaxArray = np.ndarray
"""Array type alias. In the monorepo this is np.ndarray | jax.Array;
the standalone package uses plain NumPy arrays."""

ScalarFloat = float | np.floating
"""Scalar float type alias."""
