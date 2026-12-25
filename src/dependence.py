"""Kendall's tau-b between daily log changes in different units (Appendix D)."""

from itertools import combinations

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import kendalltau


def express_in_unit(prices: np.ndarray, unit_returns: np.ndarray | None) -> np.ndarray:
    """x = p - r_ref (Eq. 3); ``None`` keeps the USD quotation."""
    if unit_returns is None:
        return np.asarray(prices, dtype=float)
    return np.asarray(prices, dtype=float) - np.asarray(unit_returns, dtype=float)[:, None]


def pairwise_tau_b(values: np.ndarray) -> np.ndarray:
    """Kendall's tau-b of every pair of columns (scipy.stats.kendalltau, variant b)."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape[1] < 2 or len(values) < 2:
        raise ValueError("values must be a (days, assets) array with at least two of each")
    if not np.isfinite(values).all():
        raise ValueError("values contain NaN")
    return np.array(
        [
            kendalltau(values[:, i], values[:, j], variant="b", method="asymptotic").statistic
            for i, j in combinations(range(values.shape[1]), 2)
        ]
    )


def median_tau_by_window(windows: list[np.ndarray], n_jobs: int = 4) -> np.ndarray:
    """Median pairwise tau-b of each window (joblib-parallel over windows)."""
    medians = Parallel(n_jobs=n_jobs)(delayed(_median_tau)(window) for window in windows)
    return np.array(medians)


def _median_tau(window: np.ndarray) -> float:
    return float(np.nanmedian(pairwise_tau_b(window)))
