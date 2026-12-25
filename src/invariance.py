"""Invariance of weights and fitted value changes to the quotation currency (Proposition 2)."""

import numpy as np
import pandas as pd

from src.mlv import fit_pipeline, fitted_asset_changes, reference_returns


def quotation_deviations(
    prices: np.ndarray,
    shift: np.ndarray,
    idx_b: np.ndarray,
    idx_a: np.ndarray,
    rows: np.ndarray,
    l1: int,
    l2: int,
    cross_pair: tuple[int, int] | None = None,
) -> pd.Series:
    """Largest absolute differences between quotations C and C' over the evaluation dates.

    Prices quoted in C' are p + q 1. For each date t in ``rows`` the pipeline is fitted on the
    l1 sessions through t-1 under both quotations.

    Args:
        prices: (T, M) log price changes of U in quotation C.
        shift: (T,) log change q of the quotation C' against C.
        idx_b: columns of B.
        idx_a: columns of A.
        rows: evaluation dates, each at least l1.
        l1: length of I_1.
        l2: length of I_2.
        cross_pair: columns of two currencies (for example USD and JPY); the log change of
            their rate, y_t = v_hat_first - v_hat_second (Section 5), is also compared.

    Returns:
        Maximum absolute deviations of b_t, w_t, the fitted asset changes (NV, IVNV, MLV),
        c_hat' - c_hat + q_t and, with cross_pair, y_t.
    """
    prices, shift = np.asarray(prices, dtype=float), np.asarray(shift, dtype=float)
    if len(shift) != len(prices):
        raise ValueError("shift and prices must cover the same days")
    if len(rows) == 0 or min(rows) < l1 or max(rows) >= len(prices):
        raise ValueError("every evaluation date needs l1 earlier sessions")
    quoted = prices + shift[:, None]
    worst: dict[str, float] = {}

    def record(name: str, difference: np.ndarray) -> None:
        worst[name] = max(worst.get(name, 0.0), float(np.nanmax(np.abs(difference))))

    for row in rows:
        fit = fit_pipeline(prices[row - l1 : row], idx_b, idx_a, l2=l2)
        other = fit_pipeline(quoted[row - l1 : row], idx_b, idx_a, l2=l2)
        record("weights_b", other["b"] - fit["b"])
        record("weights_w", other["w"] - fit["w"])
        returns = reference_returns(fit, prices[row])
        other_returns = reference_returns(other, quoted[row])
        for unit in ("NV", "IVNV", "MLV"):
            c_hat, c_hat_other = -returns[unit], -other_returns[unit]
            values = fitted_asset_changes(prices[row], c_hat)
            other_values = fitted_asset_changes(quoted[row], c_hat_other)
            record(f"asset_changes_{unit}", other_values - values)
            record(f"quotation_shift_{unit}", c_hat_other - c_hat + shift[row])
            if cross_pair is not None:
                first, second = cross_pair
                record(
                    f"cross_rate_change_{unit}",
                    (other_values[first] - other_values[second]) - (values[first] - values[second]),
                )
    return pd.Series(worst)
