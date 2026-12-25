"""Numerical checks of Propositions 1 and 4 and the geometry of Figure 1."""

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize, minimize_scalar

from src import config
from src.mlv import express_in_reference, fit_pipeline
from src.tyler import tyler_shape, weights_from_shape


def quadratic_form(s: float, shape: np.ndarray, prices: np.ndarray) -> float:
    """Q_H(s) = (p + s 1)' H^{-1} (p + s 1)."""
    values = prices + s
    return float(values @ np.linalg.solve(shape, values))


def closed_form_change(shape: np.ndarray, prices: np.ndarray) -> float:
    """c_hat_H = -w(H)' p (Proposition 1)."""
    return float(-weights_from_shape(shape) @ prices)


def least_squares_change(shape: np.ndarray, prices: np.ndarray) -> float:
    """Minimizer of Q_H as the least-squares problem in the whitened coordinates L^{-1}."""
    factor = np.linalg.cholesky(shape)
    design = solve_triangular(factor, np.ones(len(prices)), lower=True)
    target = -solve_triangular(factor, prices, lower=True)
    return float(np.linalg.lstsq(design[:, None], target, rcond=None)[0][0])


def brent_change(shape: np.ndarray, prices: np.ndarray) -> float:
    """Minimizer of Q_H by Brent's method (scipy.optimize.minimize_scalar).

    A derivative-free minimizer of a smooth function resolves the argument only to about the
    square root of machine precision.
    """
    inverse = np.linalg.inv(shape)
    start = -float(np.mean(prices))
    result = minimize_scalar(
        lambda s: (prices + s) @ inverse @ (prices + s), bracket=(start - 1.0, start + 1.0)
    )
    return float(result.x)


def constrained_minimum_weights(shape: np.ndarray) -> np.ndarray:
    """argmin h' H h subject to 1' h = 1 by SLSQP (scipy.optimize.minimize)."""
    dim = len(shape)
    scale = float(np.mean(np.diag(shape)))
    matrix = shape / scale
    result = minimize(
        lambda h: h @ matrix @ h,
        np.full(dim, 1.0 / dim),
        jac=lambda h: 2.0 * matrix @ h,
        constraints={"type": "eq", "fun": lambda h: h.sum() - 1.0, "jac": lambda h: np.ones(dim)},
        method="SLSQP",
        options={"ftol": 1e-15, "maxiter": 1000},
    )
    if not result.success:
        raise RuntimeError(f"SLSQP failed: {result.message}")
    return result.x


def proposition1_errors(
    shape: np.ndarray, prices: np.ndarray, rng: np.random.Generator, n_feasible: int = 100
) -> dict[str, float]:
    """Discrepancies of the closed form against numerical minimization for one (H, p).

    Returns:
        lstsq_error, brent_error: |c_hat - numerical argmin|.
        tangency_residual: |1' H^{-1} (p + c_hat 1)| relative to |1' H^{-1} p| + 1' H^{-1} 1.
        weight_error: max |w(H) - SLSQP minimizer of h' H h|.
        eq11_error: max error of h'Hh - w'Hw = (h - w)' H (h - w) (Eq. 11) relative to h'Hh.
        min_excess: smallest h'Hh - w'Hw over random feasible h (non-negative by Eq. 11).
    """
    ones = np.ones(len(prices))
    w = weights_from_shape(shape)
    c_hat = closed_form_change(shape, prices)
    inverse_one = np.linalg.solve(shape, ones)
    residual = inverse_one @ (prices + c_hat)
    scale = abs(inverse_one @ prices) + inverse_one @ ones
    feasible = w + rng.standard_normal((n_feasible, len(prices)))
    feasible += ((1.0 - feasible.sum(axis=1)) / len(prices))[:, None]
    values = np.einsum("ij,jk,ik->i", feasible, shape, feasible)
    excess = values - w @ shape @ w
    gap = feasible - w
    identity = np.einsum("ij,jk,ik->i", gap, shape, gap)
    return {
        "lstsq_error": abs(c_hat - least_squares_change(shape, prices)),
        "brent_error": abs(c_hat - brent_change(shape, prices)),
        "tangency_residual": float(abs(residual) / scale),
        "weight_error": float(np.max(np.abs(w - constrained_minimum_weights(shape)))),
        "eq11_error": float(np.max(np.abs(excess - identity) / values)),
        "min_excess": float(excess.min()),
    }


def tangency_point(shape: np.ndarray, prices: np.ndarray) -> np.ndarray:
    """v = p + c_hat_H 1, where the smallest ellipsoid of shape H meets the feasible line."""
    return prices + closed_form_change(shape, prices)


def overlap_identity(
    prices_u: np.ndarray,
    idx_b: np.ndarray,
    idx_a: np.ndarray,
    l2: int = config.L2,
) -> dict[str, float]:
    """Check w_t = alpha a + (1 - alpha) g for one update (Proposition 4, Appendix B.3).

    Args:
        prices_u: (L1, M) log price changes of U over I_1.
        idx_b: columns of B.
        idx_a: columns of A, a strict subset of B.
        l2: length of I_2.

    Returns:
        alpha = 1' b_A, identity_error = max |w - (alpha a + (1-alpha) g)|, corollary_error =
        max |(w - a) - (1-alpha)(g - a)| and the Euclidean distances of a and g from w.
    """
    idx_b, idx_a = np.asarray(idx_b, dtype=int), np.asarray(idx_a, dtype=int)
    fit = fit_pipeline(prices_u, idx_b, idx_a, l2=l2)
    in_a = np.isin(idx_b, idx_a)
    position = {column: i for i, column in enumerate(idx_b)}
    b_a = fit["b"][[position[column] for column in idx_a]]
    alpha = float(b_a.sum())
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha = {alpha}: A must be a strict subset of B")
    a = b_a / alpha
    e = fit["b"][~in_a] / (1.0 - alpha)
    window = np.asarray(prices_u, dtype=float)[-l2:]
    z = express_in_reference(window[:, idx_a], window[:, idx_b[~in_a]] @ e)
    g = weights_from_shape(tyler_shape(z))
    w = fit["w"]
    return {
        "alpha": alpha,
        "identity_error": float(np.max(np.abs(w - (alpha * a + (1.0 - alpha) * g)))),
        "corollary_error": float(np.max(np.abs((w - a) - (1.0 - alpha) * (g - a)))),
        "max_abs_weight": float(np.max(np.abs(w))),
        "distance_a_w": float(np.linalg.norm(a - w)),
        "distance_g_w": float(np.linalg.norm(g - w)),
    }
