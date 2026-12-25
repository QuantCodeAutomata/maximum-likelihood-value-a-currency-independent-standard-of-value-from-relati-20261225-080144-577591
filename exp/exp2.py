"""Quotation-currency invariance of weights and fitted value changes (Proposition 2)."""

from pathlib import Path

import numpy as np
import pandas as pd

from data.data_loader import load_currency_returns
from data.generate_synthetic import elliptical_panel, quotation_shift
from src import config
from src.invariance import quotation_deviations

RESULTS = Path(config.RESULTS_DIR)


def evaluation_rows(n_days: int, l1: int) -> np.ndarray:
    """EXP2_DATES evaluation dates spread over the sessions that have l1 predecessors."""
    last = n_days - 1
    rows = np.linspace(l1, last, config.EXP2_DATES).astype(int)
    return np.unique(rows)


def synthetic_cases(rng: np.random.Generator) -> list[dict]:
    """A synthetic elliptical panel with the paper's K and N, quoted in a synthetic asset."""
    days = config.EXP2_DAYS
    prices = elliptical_panel(rng, days, config.EXP2_M)
    shift = quotation_shift(rng, days, config.EXP2_SYNTHETIC_QUOTE_STD)
    rows = np.arange(config.L1, days, config.EXP2_DATE_STEP)[: config.EXP2_DATES]
    deviations = quotation_deviations(
        prices, shift, np.arange(config.K), np.arange(config.N), rows, config.L1, config.L2
    )
    return [
        {"panel": "synthetic", "quotation": "synthetic asset", "M": config.EXP2_M,
         "K": config.K, "N": config.N, "dates": len(rows), **deviations}
    ]


def currency_cases(rng: np.random.Generator) -> list[dict]:
    """Daily currency changes quoted in USD, re-quoted in JPY, CHF and a synthetic asset."""
    codes = [c for c in config.CURRENCIES if c not in config.CURRENCY_GROUPS]
    returns, _ = load_currency_returns(codes)
    returns["USD"] = 0.0
    returns = returns[codes].loc[config.SAMPLE_START : config.SAMPLE_END].dropna()
    prices = returns.to_numpy()
    idx_b, idx_a = np.arange(config.EXP2_FX_K), np.arange(config.EXP2_FX_N)
    rows = evaluation_rows(len(prices), config.L1)
    pair = (codes.index("USD"), codes.index("JPY"))
    # p in quotation C' is p - p_C'; so q is minus the USD log change of C'.
    shifts = {c: -returns[c].to_numpy() for c in config.EXP2_QUOTE_CURRENCIES}
    shifts["synthetic asset"] = quotation_shift(rng, len(prices), config.EXP2_SYNTHETIC_QUOTE_STD)
    cases = []
    for name, shift in shifts.items():
        deviations = quotation_deviations(
            prices, shift, idx_b, idx_a, rows, config.L1, config.L2, cross_pair=pair
        )
        cases.append(
            {"panel": "currencies", "quotation": name, "M": prices.shape[1],
             "K": len(idx_b), "N": len(idx_a), "dates": len(rows), **deviations}
        )
    print(f"currency panel: {len(prices)} sessions, {returns.index[0].date()} to "
          f"{returns.index[-1].date()}, {prices.shape[1]} currencies")
    return cases


def main() -> None:
    """Save the maximum deviations per panel and quotation."""
    rng = np.random.default_rng(config.EXP2_SEED)
    table = pd.DataFrame(synthetic_cases(rng) + currency_cases(rng))
    deviation_columns = table.columns[table.columns.get_loc("dates") + 1 :]
    table["max_deviation"] = table[deviation_columns].max(axis=1)
    table["within_tolerance"] = table["max_deviation"] <= config.EXP2_TOLERANCE
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / "exp2_invariance.csv", index=False, float_format="%.3e")
    print(table.T.to_string())


if __name__ == "__main__":
    main()
