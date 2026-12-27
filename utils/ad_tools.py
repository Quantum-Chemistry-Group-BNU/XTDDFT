"""NumPy/CuPy operations shared by the molecular derivative solvers."""

import numpy as np

from .backend import xp


def check_residual(error, tol, label):
    norm = float(xp.max(xp.abs(error)))
    if not np.isfinite(norm) or norm > tol:
        raise RuntimeError(f"{label}: max residual {norm:.4e} exceeds {tol:.1e}")


def check_isolated(energies, indices):
    """Check the selected columns against all available roots on the host."""
    for i in indices:
        if np.any(abs(np.delete(energies, i) - energies[i]) < 1e-7):
            raise ValueError(f"Root {i + 1} is not isolated (gap below 1e-7 Ha)")


def transpose(a):
    """Transpose the matrix axes, preserving any leading batch dimensions."""
    return a.swapaxes(-2, -1)


def sym(a):
    """Return a + a.T over the matrix axes, with no factor of one half."""
    return a + transpose(a)


def pairwise_dot(x, y):
    """Contract all but the first axis of two batches of real tensors."""
    return x.reshape(len(x), -1) @ y.reshape(len(y), -1).T


def blocks(n, size):
    return (slice(i, min(n, i + size)) for i in range(0, n, size))
