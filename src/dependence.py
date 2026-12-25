"""Kendall's tau-b between daily log changes in different units (Appendix D)."""

from itertools import combinations

import numpy as np
import pandas as pd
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


def monthly_window_rows(dates: pd.DatetimeIndex, first_month: str, length: int) -> list[np.ndarray]:
    """Rows of the trailing ``length`` sessions ending at each month-end from ``first_month``.

    The last window ends on the last date, whether or not it closes a month.
    """
    month = dates.to_period("M")
    ends = np.flatnonzero(np.append(month[1:] != month[:-1], True))
    ends = ends[month[ends] >= pd.Period(first_month, "M")]
    if len(ends) == 0 or ends[0] + 1 < length:
        raise ValueError(f"need {length} sessions up to the first month-end of {first_month}")
    return [np.arange(end - length + 1, end + 1) for end in ends]


def median_tau_by_window(windows: list[np.ndarray], n_jobs: int = 4) -> np.ndarray:
    """Median pairwise tau-b of each window (joblib-parallel over windows)."""
    medians = Parallel(n_jobs=n_jobs)(delayed(_median_tau)(window) for window in windows)
    return np.array(medians)


def _median_tau(window: np.ndarray) -> float:
    return float(np.nanmedian(pairwise_tau_b(window)))
