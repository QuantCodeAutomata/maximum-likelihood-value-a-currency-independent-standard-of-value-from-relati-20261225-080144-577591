"""Index construction and reference statistics (Section 5 and Appendix D)."""

import numpy as np
import pandas as pd

from src import config


def index_levels(
    log_changes: pd.Series | pd.DataFrame,
    base_date: str = config.BASE_DATE,
    base_level: float = config.BASE_LEVEL,
) -> pd.Series | pd.DataFrame:
    """Exponentiate cumulative log changes with ``base_level`` at ``base_date``."""
    if log_changes.empty:
        raise ValueError("no log changes")
    if log_changes.index[0] <= pd.Timestamp(base_date):
        raise ValueError("log changes must start after the base date")
    levels = base_level * np.exp(log_changes.cumsum())
    base = levels.iloc[:1].copy()
    base.index = pd.DatetimeIndex([pd.Timestamp(base_date)], name=levels.index.name)
    base.iloc[:] = base_level
    return pd.concat([base, levels])


def max_drawdown(levels: pd.Series) -> float:
    """Largest fall from a running maximum, as a negative fraction."""
    return float((levels / levels.cummax() - 1.0).min())


def reference_statistics(log_changes: pd.Series) -> dict[str, float]:
    """Final level, annualised s.d. and maximum drawdown of one reference (Appendix D table)."""
    levels = index_levels(log_changes)
    return {
        "final_level": float(levels.iloc[-1]),
        "annualized_sd": float(log_changes.std(ddof=1) * np.sqrt(config.ANNUALIZATION_DAYS)),
        "max_drawdown": max_drawdown(levels),
    }


def quoted_value_changes(mlv_returns: pd.Series, currency_returns: pd.DataFrame) -> pd.DataFrame:
    """Estimated log value changes v_hat = p + c_hat of currencies in MLV units (Eq. 4).

    Args:
        mlv_returns: daily MLV log change in USD, r_MLV.
        currency_returns: daily log changes of currencies against USD on the same dates.

    Returns:
        v_hat per currency; USD (p = 0) equals c_hat = -r_MLV.
    """
    if not mlv_returns.index.equals(currency_returns.index):
        raise ValueError("dates must match")
    values = currency_returns.sub(mlv_returns, axis=0)
    values["USD"] = -mlv_returns
    return values


def event_table(values: pd.DataFrame, windows: dict[str, tuple[str, str]]) -> pd.DataFrame:
    """Table 1: log changes x 100 of yen per dollar, the dollar in MLV and the yen in MLV.

    y_t = v_hat_USD,t - v_hat_JPY,t is the log change of the yen per dollar (Section 5).
    """
    rows = {}
    for label, (first, last) in windows.items():
        block = values.loc[first:last]
        if block.empty:
            raise ValueError(f"no data in window {label}")
        usd, jpy = 100 * block["USD"].sum(), 100 * block["JPY"].sum()
        rows[label] = {"trading_days": len(block), "jpy_per_usd": usd - jpy, "usd": usd, "jpy": jpy}
    return pd.DataFrame.from_dict(rows, orient="index")


def yen_per_dollar_changes(jpy_returns: pd.Series, windows: dict[str, tuple[str, str]]) -> pd.DataFrame:
    """Log change x 100 of the yen per dollar over each window, which needs no reference.

    y_t = v_hat_USD,t - v_hat_JPY,t = -p_JPY,t (Section 5).

    Args:
        jpy_returns: daily log changes of the yen's USD value.
        windows: label to (first, last) calendar dates.
    """
    rows = {}
    for label, (first, last) in windows.items():
        block = jpy_returns.loc[first:last]
        if block.empty or block.isna().any():
            raise ValueError(f"incomplete data in window {label}")
        rows[label] = {"trading_days": len(block), "jpy_per_usd": -100 * block.sum()}
    return pd.DataFrame.from_dict(rows, orient="index")
