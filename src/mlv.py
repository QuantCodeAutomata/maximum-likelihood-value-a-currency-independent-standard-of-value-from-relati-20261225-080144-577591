"""Nested NV -> IVNV -> MLV estimation of Section 4 for one update date."""

from typing import TypedDict

import numpy as np

from src import config
from src.tyler import inverse_diagonal_weights, tyler_shape, weights_from_shape


class PipelineFit(TypedDict):
    """Weights frozen at one update. Index arrays refer to columns of the universe U."""

    u: np.ndarray  # (M,) NV weights 1/M
    b: np.ndarray  # (K,) IVNV weights on idx_b
    w: np.ndarray  # (N,) MLV weights on idx_a
    idx_b: np.ndarray  # (K,) columns of B within U
    idx_a: np.ndarray  # (N,) columns of A within U
    shape_n: np.ndarray  # (N, N) Tyler shape T_N of the IVNV-expressed changes


def nv_weights(n_assets: int) -> np.ndarray:
    """u = 1_M / M (Eq. 7)."""
    if n_assets < 1:
        raise ValueError("the universe is empty")
    return np.full(n_assets, 1.0 / n_assets)


def express_in_reference(prices: np.ndarray, reference_returns: np.ndarray) -> np.ndarray:
    """p - 1 r: price changes expressed in units of a reference with log changes r (Eq. 3)."""
    return np.asarray(prices) - np.asarray(reference_returns)[:, None]


def fit_pipeline(
    prices_u: np.ndarray,
    idx_b: np.ndarray,
    idx_a: np.ndarray,
    l2: int = config.L2,
) -> PipelineFit:
    """Fit u, b_t and w_t from past price changes only (Eq. 9, 12, 13).

    Args:
        prices_u: (L1, M) log price changes of U over the window I_1, ending at t-1.
        idx_b: columns of the intermediate set B.
        idx_a: columns of the final set A, a subset of B.
        l2: length of the window I_2, the last l2 rows of prices_u.

    Returns:
        PipelineFit with the frozen weights.
    """
    prices_u = np.asarray(prices_u, dtype=float)
    idx_b, idx_a = np.asarray(idx_b, dtype=int), np.asarray(idx_a, dtype=int)
    if not np.isin(idx_a, idx_b).all():
        raise ValueError("A must be a subset of B")
    if not 0 < l2 <= len(prices_u):
        raise ValueError("I_2 must be a non-empty tail of I_1")
    u = nv_weights(prices_u.shape[1])
    # IVNV stage: diagonal of the Tyler shape of NV-expressed changes over I_1.
    x = express_in_reference(prices_u[:, idx_b], prices_u @ u)
    b = inverse_diagonal_weights(tyler_shape(x))
    # MLV stage: full Tyler shape of IVNV-expressed changes over I_2, with b_t fixed.
    window = prices_u[-l2:]
    y = express_in_reference(window[:, idx_a], window[:, idx_b] @ b)
    shape_n = tyler_shape(y)
    return PipelineFit(
        u=u, b=b, w=weights_from_shape(shape_n), idx_b=idx_b, idx_a=idx_a, shape_n=shape_n
    )


def available_weights(weights: np.ndarray, present: np.ndarray) -> np.ndarray:
    """Weights of the assets still observed, rescaled to sum to one (delisting adjustment)."""
    kept = np.where(present, weights, 0.0)
    total = kept.sum()
    if not total > 0:
        raise ValueError("no positive total weight remains after removing delisted assets")
    return kept / total


def reference_returns(fit: PipelineFit, prices_t: np.ndarray) -> dict[str, float]:
    """r_NV, r_IVNV and r_MLV of the current day (Section 4, step 5).

    Args:
        fit: frozen weights.
        prices_t: (M,) log price changes of U on day t; NaN marks a delisted asset.

    Returns:
        Log changes of the three references in the quotation currency.
    """
    prices_t = np.asarray(prices_t, dtype=float)
    present = np.isfinite(prices_t)
    values = np.where(present, prices_t, 0.0)
    return {
        "NV": float(available_weights(fit["u"], present) @ values),
        "IVNV": float(available_weights(fit["b"], present[fit["idx_b"]]) @ values[fit["idx_b"]]),
        "MLV": float(available_weights(fit["w"], present[fit["idx_a"]]) @ values[fit["idx_a"]]),
    }


def fitted_asset_changes(prices_t: np.ndarray, c_hat: float) -> np.ndarray:
    """v_hat = p + c_hat 1: estimated log value changes (Eq. 4)."""
    return np.asarray(prices_t, dtype=float) + c_hat
