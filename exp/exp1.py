"""NV, IVNV and MLV indices and the event windows of Table 1 (Sections 4-5, Figure 2).

``python -m exp.exp1`` runs the whole experiment. The yen-per-dollar column of Table 1
depends on exchange rates only and is saved first; the indices need the equity panel.
``--currencies-only`` stops after that column.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data.data_loader import load_currency_returns, load_panel, quote_window_mid, us_sessions
from src import config
from src.evaluation import (
    event_table,
    index_levels,
    quoted_value_changes,
    reference_statistics,
    yen_per_dollar_changes,
)
from src.plots import plot_levels
from src.rolling import RollingResult, run_rolling
from src.universe import Panel

RESULTS = Path(config.RESULTS_DIR)
REFERENCES = ["NV", "IVNV", "MLV"]


def compare_table1(table: pd.DataFrame) -> pd.DataFrame:
    """Add the values of Table 1 next to the replicated columns."""
    paper = pd.DataFrame.from_dict(
        config.TABLE1_PAPER, orient="index", columns=["jpy_per_usd", "usd", "jpy"]
    )
    columns = [c for c in paper.columns if c in table.columns]
    return table.join(paper[columns].add_suffix("_paper"))


def currency_part() -> pd.DataFrame:
    """Yen-per-dollar log changes of Table 1 from the exchange rate alone."""
    returns, switches = load_currency_returns(["JPY"])
    table = compare_table1(
        yen_per_dollar_changes(returns["JPY"].loc[config.SAMPLE_START :], config.EVENT_WINDOWS)
    )
    print(f"JPY: {len(returns)} sessions, {returns.index[0].date()} to "
          f"{returns.index[-1].date()}; quote fixes from {switches['JPY']}")
    return table


def fix_sensitivity(table: pd.DataFrame) -> pd.DataFrame:
    """Yen-per-dollar changes under other definitions of the London 4 pm rate.

    Only the sessions bounding each window enter a log change, and windows that start before
    the first quoted date are left out.

    Args:
        table: result of ``currency_part``, based on the last quote at or before the fix.

    Returns:
        One row per window of Table 1 and one column per definition.
    """
    rows = {}
    sessions = us_sessions(config.HISTORY_START, config.SAMPLE_END)
    for label, (first, last) in config.EVENT_WINDOWS.items():
        if first < config.FX_QUOTE_START:
            continue
        start = sessions[sessions < first][-1].date()
        end = sessions[sessions <= last][-1].date()
        row = {"last_quote": table.loc[label, "jpy_per_usd"]}
        for name, half_width in config.FX_SENSITIVITY_HALF_WIDTHS.items():
            row[name] = 100 * np.log(
                quote_window_mid("JPY", end, half_width)
                / quote_window_mid("JPY", start, half_width)
            )
        row["paper"] = config.TABLE1_PAPER[label][0]
        rows[label] = row
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("window")


def summarize_indices(result: RollingResult, panel: Panel) -> dict[str, pd.DataFrame]:
    """Reference statistics, Table 1, update diagnostics and the Figure 2 series.

    Returns:
        ``statistics`` (one row per reference), ``table1``, ``diagnostics`` (one row per
        quantity), ``levels`` (references quoted in USD) and ``currencies_in_mlv`` (value of
        the Figure 2B currencies in MLV units, rebased).
    """
    daily = result.daily
    statistics = pd.DataFrame(
        {name: reference_statistics(daily[name]) for name in REFERENCES}
    ).T
    levels = index_levels(daily[REFERENCES])
    year_end_2010 = levels.loc[:"2010-12-31"].iloc[-1]
    statistics["level_end_2010"] = year_end_2010
    usd_in_mlv = index_levels(-daily["MLV"])
    statistics.loc["MLV", "dollar_in_mlv_final"] = usd_in_mlv.iloc[-1]

    jpy = pd.Series(
        panel.returns[:, panel.column("JPY")].astype(float), index=panel.dates
    ).reindex(daily.index)
    currency_returns = pd.DataFrame({"JPY": jpy})
    for code in config.FIGURE2_CURRENCIES:
        if code not in ("USD", "JPY"):
            currency_returns[code] = panel.returns[:, panel.column(code)].astype(float)[
                panel.dates.get_indexer(daily.index)
            ]
    values = quoted_value_changes(daily["MLV"], currency_returns)
    table1 = compare_table1(event_table(values, config.EVENT_WINDOWS))

    updates = result.updates
    diagnostics = {
        "updates": len(updates),
        "scheduled_updates": int(updates["scheduled"].sum()),
        "delisting_updates": int((~updates["scheduled"]).sum()),
        "delisting_adjustment_days": int(daily["adjusted"].sum()),
        "universe_size_min": updates["universe_size"].min(),
        "universe_size_max": updates["universe_size"].max(),
    }
    for column in (
        "currencies_in_a", "condition_number", "gross", "negative_sum",
        "net_equity", "net_currency", "alpha",
    ):
        diagnostics[f"median_{column}"] = updates[column].median()
    diagnostics["alpha_min"] = updates["alpha"].min()
    diagnostics["alpha_max"] = updates["alpha"].max()
    return {
        "statistics": statistics,
        "table1": table1,
        "diagnostics": pd.DataFrame({"value": diagnostics}),
        "levels": levels,
        "currencies_in_mlv": index_levels(values[list(config.FIGURE2_CURRENCIES)]),
    }


def index_part(size: int | None) -> None:
    """Run the rolling pipeline on the equity and currency panel and save its results.

    Args:
        size: representative equities in U by turnover; None keeps every eligible issuer.
    """
    panel, notes = load_panel(progress=True, size=size)
    result = run_rolling(panel, progress=True, max_equities=size)
    summary = summarize_indices(result, panel)
    summary["statistics"].to_csv(RESULTS / "exp1_reference_statistics.csv", float_format="%.6g")
    summary["table1"].to_csv(RESULTS / "exp1_table1.csv", float_format="%.4f")
    summary["diagnostics"].to_csv(RESULTS / "exp1_diagnostics.csv", float_format="%.6g")
    plot_levels(summary["levels"], "NV, IVNV and MLV quoted in USD", "31 July 2008 = 100",
                RESULTS / "exp1_figure2a.png")
    plot_levels(summary["currencies_in_mlv"], "Currencies in MLV units", "31 July 2008 = 100",
                RESULTS / "exp1_figure2b.png")
    counts = {key: value for key, value in notes.items() if not isinstance(value, dict)}
    counts["failed_tickers"] = len(notes["failed"])
    counts["non_massive_source"] = notes["non_massive_source"]
    (RESULTS / "exp1_data_notes.json").write_text(json.dumps(counts, indent=2, default=str))
    print(summary["statistics"].to_string())
    print(summary["table1"].to_string())
    print(summary["diagnostics"].to_string())


def main(argv: list[str] | None = None) -> None:
    """Save the exchange-rate column of Table 1, then run the index construction."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--currencies-only", action="store_true",
                        help="only the results that need no equity data")
    parser.add_argument("--full", action="store_true",
                        help="keep every eligible issuer in U (long download)")
    arguments = parser.parse_args(argv)
    RESULTS.mkdir(exist_ok=True)
    table = currency_part()
    table.to_csv(RESULTS / "exp1_table1_yen_per_dollar.csv", float_format="%.4f")
    print(table.to_string())
    sensitivity = fix_sensitivity(table)
    sensitivity.to_csv(RESULTS / "exp1_fix_sensitivity.csv", float_format="%.4f")
    print(sensitivity.to_string())
    if not arguments.currencies_only:
        index_part(None if arguments.full else config.EQUITY_UNIVERSE_SIZE_RUN)


if __name__ == "__main__":
    main()
