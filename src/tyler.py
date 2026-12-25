"""Tyler shape and budget-constrained weights (Section 3.5 and Eq. 16)."""

import numpy as np
from scipy.linalg import solve_triangular

from src import config


class TylerConvergenceError(RuntimeError):
    """The Tyler fixed-point iteration did not reach the tolerance."""


def tyler_shape(
    observations: np.ndarray,
    tol: float = config.TYLER_TOL,
    max_iter: int = config.TYLER_MAX_ITER,
) -> np.ndarray:
    """Tyler shape T_d of zero-centred observations, normalised to trace d (Eq. 16).

    Args:
        observations: array of shape (L, d), one observation per row, with L > d.
        tol: relative Frobenius change at which the fixed point stops.
        max_iter: maximum number of iterations.

    Returns:
        Symmetric positive definite (d, d) matrix with trace d.
    """
    observations = np.asarray(observations, dtype=float)
    if observations.ndim != 2:
        raise ValueError("observations must be a 2-D array (L, d)")
    n_obs, dim = observations.shape
    if not np.isfinite(observations).all():
        raise ValueError("observations contain NaN or infinite values")
    # Observations at the centre carry no direction. The threshold is relative so that the
    # rounding residue of a cancelled common shift is not mistaken for a direction.
    norms = np.abs(observations).sum(axis=1)
    observations = observations[norms > config.TYLER_ZERO_TOL * norms.max(initial=0.0)]
    n_used = len(observations)
    if n_used <= dim:
        raise ValueError(f"Tyler shape needs L > d, got L={n_used}, d={dim}")

    # Custom implementation (paper Eq. 16): S = (d/L) sum z z' / (z' S^-1 z), tr S = d
    shape = np.eye(dim)
    for _ in range(max_iter):
        factor = np.linalg.cholesky(shape)
        whitened = solve_triangular(factor, observations.T, lower=True)
        quadratic = np.einsum("ij,ij->j", whitened, whitened)
        scaled = observations / np.sqrt(quadratic)[:, None]
        update = (dim / n_used) * (scaled.T @ scaled)
        update *= dim / np.trace(update)
        change = np.linalg.norm(update - shape) / np.linalg.norm(shape)
        shape = update
        if change <= tol:
            return (shape + shape.T) / 2.0
    raise TylerConvergenceError(f"no convergence for d={dim}, L={n_used}")


def weights_from_shape(shape: np.ndarray) -> np.ndarray:
    """w(H) = H^{-1} 1 / (1' H^{-1} 1), the minimiser of h'Hh with 1'h = 1 (Proposition 1)."""
    shape = np.asarray(shape, dtype=float)
    solution = np.linalg.solve(shape, np.ones(shape.shape[0]))
    total = solution.sum()
    if not total > 0:
        raise ValueError("H must be positive definite")
    return solution / total


def inverse_diagonal_weights(shape: np.ndarray) -> np.ndarray:
    """w(diag H): weights proportional to inverse diagonal entries (Eq. 12)."""
    diagonal = np.diag(np.asarray(shape, dtype=float))
    if not (diagonal > 0).all():
        raise ValueError("diagonal entries of H must be positive")
    inverse = 1.0 / diagonal
    return inverse / inverse.sum()
