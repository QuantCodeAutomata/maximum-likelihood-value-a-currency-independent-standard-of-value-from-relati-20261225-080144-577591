"""Dependence between daily log changes in five units of quotation (Appendix D).

``python -m exp.exp3`` runs the whole experiment. Currency pairs quoted in USD and JPY
depend on exchange rates only; stock pairs and the NV, IVNV and MLV units need the equity
panel. ``--currencies-only`` computes the USD and JPY currency medians alone.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from data.data_loader import load_currency_returns, load_panel
from src import config
from src.dependence import express_in_unit, median_tau_by_window, monthly_window_rows
from src.plots import plot_unit_medians
from src.rolling import RollingResult, run_rolling
from src.universe import Panel

RESULTS = Path(config.RESULTS_DIR)


def unit_returns(references: pd.DataFrame, jpy: pd.Series) -> dict[str, np.ndarray | None]:
    """Reference log change in USD of each unit of quotation; ``None`` for USD itself."""
    units = {"USD": None, "JPY": jpy.to_numpy()}
    for name in ("NV", "IVNV", "MLV"):
        if name in references:
            units[name] = references[name].to_numpy()
    return units


def window_medians(
    values: np.ndarray,
    units: dict[str, np.ndarray | None],
    windows: list[np.ndarray],
    columns: list[np.ndarray] | None = None,
    excluded: np.ndarray | None = None,
    n_jobs: int = 4,
) -> pd.DataFrame:
    """Median pairwise tau-b per window (rows) and unit (columns).

    Args:
        values: (days, assets) log changes in USD.
        units: reference log changes per unit on the same days.
        windows: day rows of each window.
        columns: assets evaluated in each window; all when omitted.
        excluded: boolean mask of days removed from every window (delisting adjustments).
        n_jobs: joblib workers.
    """
    keep = [rows if excluded is None else rows[~excluded[rows]] for rows in windows]
    if columns is None:
        columns = [np.arange(values.shape[1])] * len(windows)
    table = {}
    for name, reference in units.items():
        expressed = express_in_unit(values, reference)
        table[name] = median_tau_by_window(
            [expressed[np.ix_(rows, cols)] for rows, cols in zip(keep, columns)], n_jobs
        )
    return pd.DataFrame(table)


def summarize(medians: pd.DataFrame, paper: dict[str, float]) -> pd.DataFrame:
    """Median across windows per unit next to the value of Appendix D."""
    table = pd.DataFrame({"replication": medians.median()})
    table["paper"] = pd.Series(paper)
    table["windows"] = len(medians)
    table.index.name = "unit"
    return table


def position_counts(medians: pd.DataFrame) -> dict[str, int]:
    """Windows in which the MLV median is below, or above, both the USD and JPY medians."""
    others = medians[["USD", "JPY"]]
    return {
        "windows": len(medians),
        "mlv_below_both": int(medians["MLV"].lt(others.min(axis=1)).sum()),
        "mlv_above_both": int(medians["MLV"].gt(others.max(axis=1)).sum()),
    }


def top_stocks(
    panel: Panel, members: np.ndarray, row: int, top: int, allowed: np.ndarray | None = None
) -> np.ndarray:
    """The ``top`` members by 30-day average turnover at ``row`` that are listed equities."""
    kind = panel.assets["kind"].to_numpy()
    equities = members[(kind[members] == "equity") & np.isfinite(panel.returns[row, members])]
    if allowed is not None:
        equities = equities[allowed[equities]]
    order = np.argsort(-panel.adv[row, equities], kind="stable")
    return equities[order[:top]]


def issuer_halves(panel: Panel, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Boolean column masks of two random halves of the equity issuers."""
    equity = panel.assets["kind"].to_numpy() == "equity"
    issuers = np.unique(panel.assets["issuer"].to_numpy()[equity])
    first = np.random.default_rng(seed).permutation(issuers)[: len(issuers) // 2]
    in_first = panel.assets["issuer"].isin(first).to_numpy()
    return equity & in_first, equity & ~in_first


def analyse_panel(
    panel: Panel,
    result: RollingResult,
    split_results: list[tuple[RollingResult, np.ndarray]] | None = None,
    first_month: str = config.EXP3_FIRST_MONTH,
    window: int = config.EXP3_WINDOW,
    top: int = config.EXP3_TOP_STOCKS,
    n_jobs: int = 4,
) -> dict[str, pd.DataFrame]:
    """Stock and currency medians of every window from a finished rolling run.

    Args:
        panel: asset panel.
        result: rolling estimation on all issuers.
        split_results: (rolling estimation fitted on one half of the issuers, mask of the
            other half) for each direction of the issuer-split check.
        first_month: month of the first window.
        window: trailing sessions per window.
        top: stocks per window.
        n_jobs: joblib workers.

    Returns:
        ``stocks`` and ``currencies`` (rows per window, columns per unit) and, when
        ``split_results`` is given, ``split`` (MLV medians of both directions).
    """
    dates = result.daily.index
    offset = panel.dates.get_loc(dates[0])
    returns = panel.returns[offset : offset + len(dates)].astype(float)
    jpy = pd.Series(returns[:, panel.column("JPY")], index=dates)
    windows = monthly_window_rows(dates, first_month, window)
    excluded = result.daily["adjusted"].to_numpy()
    columns = [
        top_stocks(panel, result.members_in_force(dates[rows[-1]]), offset + rows[-1], top)
        for rows in windows
    ]
    values = np.nan_to_num(returns)
    units = unit_returns(result.daily, jpy)
    currencies = [panel.column(code) for code in config.EXP3_CURRENCIES]
    out = {
        "stocks": window_medians(values, units, windows, columns, excluded, n_jobs),
        "currencies": window_medians(
            values[:, currencies], units, windows, excluded=excluded, n_jobs=n_jobs
        ),
    }
    if split_results:
        directions = {}
        for number, (fitted, evaluated) in enumerate(split_results, 1):
            other = [
                top_stocks(
                    panel, result.members_in_force(dates[rows[-1]]), offset + rows[-1], top,
                    evaluated,
                )
                for rows in windows
            ]
            directions[f"direction_{number}"] = window_medians(
                values, {"MLV": fitted.daily["MLV"].to_numpy()}, windows, other,
                fitted.daily["adjusted"].to_numpy(), n_jobs,
            )["MLV"]
        out["split"] = pd.DataFrame(directions)
    return out


def currency_quotation_medians() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Currency-pair medians in USD and JPY from exchange rates alone.

    No delisting-adjustment days are removed because they arise from the equity basket.

    Returns:
        Summary next to Appendix D, and counts of the ordering of the JPY and USD medians.
    """
    returns, _ = load_currency_returns(list(config.EXP3_CURRENCIES) + ["JPY"])
    returns = returns.loc[config.SAMPLE_START : config.SAMPLE_END]
    if returns.isna().any().any():
        raise ValueError("currency panel has missing changes")
    windows = monthly_window_rows(returns.index, config.EXP3_FIRST_MONTH, config.EXP3_WINDOW)
    units = unit_returns(pd.DataFrame(index=returns.index), returns["JPY"])
    medians = window_medians(
        returns[list(config.EXP3_CURRENCIES)].to_numpy(), units, windows
    )
    print(f"currency windows: {len(windows)}, sessions per window {len(windows[0])}, "
          f"window ends {returns.index[windows[0][-1]].date()} to "
          f"{returns.index[windows[-1][-1]].date()}")
    summary = summarize(medians, config.EXP3_PAPER_CURRENCIES).loc[["USD", "JPY"]]
    counts = pd.DataFrame(
        {"value": {
            "windows": len(medians),
            "jpy_above_usd": int((medians["JPY"] > medians["USD"]).sum()),
        }}
    )
    return summary, counts


def full_experiment(size: int | None) -> None:
    """Fit the references on the equity panel and save the five-unit medians.

    Args:
        size: representative equities in U by turnover; None keeps every eligible issuer.
    """
    panel, _ = load_panel(progress=True, size=size)
    result = run_rolling(panel, progress=True, max_equities=size)
    halves = issuer_halves(panel, config.EXP3_SPLIT_SEED)
    splits = [
        (run_rolling(panel, allowed=fit_half, progress=True, max_equities=size), evaluate_half)
        for fit_half, evaluate_half in (halves, halves[::-1])
    ]
    tables = analyse_panel(panel, result, splits)
    stocks = summarize(tables["stocks"], config.EXP3_PAPER_STOCKS)
    currencies = summarize(tables["currencies"], config.EXP3_PAPER_CURRENCIES)
    counts = pd.DataFrame(
        {name: position_counts(tables[name]) for name in ("stocks", "currencies")}
    )
    split = pd.DataFrame(
        {"value": {
            "pooled_median": float(np.median(tables["split"].to_numpy())),
            "paper": config.EXP3_PAPER_SPLIT_MEDIAN,
        }}
    )
    stocks.to_csv(RESULTS / "exp3_stock_medians.csv", float_format="%.4f")
    currencies.to_csv(RESULTS / "exp3_currency_medians.csv", float_format="%.4f")
    counts.to_csv(RESULTS / "exp3_window_counts.csv")
    split.to_csv(RESULTS / "exp3_issuer_split.csv", float_format="%.4f")
    for name, table in (("stock", stocks), ("currency", currencies)):
        plot_unit_medians(table[["replication", "paper"]], f"Median tau-b of {name} pairs",
                          RESULTS / f"exp3_{name}_medians.png")
    print(stocks.to_string(), currencies.to_string(), counts.to_string(), split.to_string(), sep="\n")


def main(argv: list[str] | None = None) -> None:
    """Save the exchange-rate results, then run the analysis on the equity panel."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--currencies-only", action="store_true",
                        help="only the results that need no equity data")
    parser.add_argument("--full", action="store_true",
                        help="keep every eligible issuer in U (long download)")
    arguments = parser.parse_args(argv)
    RESULTS.mkdir(exist_ok=True)
    summary, counts = currency_quotation_medians()
    summary.to_csv(RESULTS / "exp3_currency_usd_jpy.csv", float_format="%.4f")
    counts.to_csv(RESULTS / "exp3_currency_usd_jpy_counts.csv")
    plot_unit_medians(summary[["replication", "paper"]], "Median tau-b of currency pairs",
                      RESULTS / "exp3_currency_usd_jpy.png")
    print(summary.to_string(), counts.to_string(), sep="\n")
    if not arguments.currencies_only:
        full_experiment(None if arguments.full else config.EQUITY_UNIVERSE_SIZE_RUN)


if __name__ == "__main__":
    main()
