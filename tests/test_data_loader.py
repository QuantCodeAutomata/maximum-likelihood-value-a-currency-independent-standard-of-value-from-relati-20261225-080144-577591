"""Data preparation rules of data/data_loader.py, and a live FX check."""

import json

import numpy as np
import pandas as pd
import pytest

from data import data_loader


def test_us_sessions_skip_holidays() -> None:
    sessions = data_loader.us_sessions("2024-07-01", "2024-07-08")
    assert pd.Timestamp("2024-07-04") not in sessions
    assert len(sessions) == 5


def test_classify_candidates_keeps_common_stock_and_delisted_names() -> None:
    snapshot = [
        {"ticker": "AAA", "type": "CS", "cik": "1", "name": "Alpha Inc"},
        {"ticker": "BBB", "type": None, "cik": "2", "name": "Beta Corp"},
        {"ticker": "CCC", "type": "ETF", "cik": "3", "name": "Gamma ETF"},
        {"ticker": "DDD", "type": None, "cik": "4", "name": "Delta 7% Notes"},
        {"ticker": "EEE.WD", "type": "CS", "cik": "5", "name": "Epsilon when distributed"},
        {"ticker": "FFF", "type": None, "cik": None, "name": "Phi"},
    ]
    delisted = [{"ticker": "BBB", "type": "CS", "cik": "2"}]
    table = data_loader.classify_candidates({"2008-01-01": snapshot}, delisted)
    assert list(table["ticker"]) == ["AAA", "BBB"]
    assert list(table["issuer"]) == ["1", "2"]


def test_daily_series_fills_no_trade_days_with_zero_inside_the_trading_life() -> None:
    sessions = pd.bdate_range("2020-01-06", periods=6)
    bars = pd.DataFrame({"date": sessions[[1, 3, 4]], "close": [10.0, 11.0, 11.0]})
    returns = data_loader.daily_series(bars, sessions)
    assert np.isnan(returns[[0, 1, 5]]).all()
    assert np.allclose(returns[2:5], [0.0, np.log(1.1), 0.0], atol=1e-6)
    adv = data_loader.turnover_adv(np.array([0, 1000.0, 0, 1100, 1100, 0]), returns)
    assert adv[0] == 0 and adv[5] == 0
    assert np.isclose(adv[3], (0 + 1000 + 0 + 1100) / 4)  # no-trade days count as zero


def test_listing_intervals_divide_a_reused_ticker() -> None:
    snapshots = ["2020-01-01", "2020-07-01", "2021-01-01", "2021-07-01", "2022-01-01"]
    candidates = pd.DataFrame(
        {
            "ticker": ["AAA", "AAA", "BBB"],
            "issuer": ["1", "2", "3"],
            "first_seen": ["2020-01-01", "2021-07-01", "2020-07-01"],
            "last_seen": ["2020-07-01", "2022-01-01", "2021-01-01"],
        }
    )
    intervals = data_loader.listing_intervals(candidates, snapshots)
    assert intervals.loc[0, "end"] < intervals.loc[1, "start"]
    assert intervals.loc[2, "start"] == pd.Timestamp("2020-01-01")
    assert intervals.loc[2, "end"] == pd.Timestamp("2021-07-01")


def test_screen_keeps_the_largest_issuers_with_history_and_their_listings() -> None:
    sessions = pd.bdate_range("2005-01-03", "2009-06-30")
    candidates = pd.DataFrame(
        {"ticker": ["BIG", "BIG2", "MID", "SMALL", "NEW"], "issuer": ["a", "a", "b", "c", "d"]}
    )
    turnover = np.tile(np.array([100.0, 1.0, 50.0, 10.0, 500.0], np.float32), (len(sessions), 1))
    turnover[:-100, 4] = 0.0  # listed for only 100 sessions
    selected = data_loader.screen_candidates(candidates, sessions, turnover, size=2)
    assert selected.tolist() == [True, True, True, False, False]


def test_splice_uses_fixes_only_after_the_quote_history_begins() -> None:
    sessions = pd.bdate_range("2009-09-01", periods=80)
    closes = pd.DataFrame({"JPY": 100 * np.exp(0.001 * np.arange(80))}, index=sessions)
    quotes = pd.DataFrame({"JPY": 100 * np.exp(0.002 * np.arange(80))}, index=sessions)
    quotes.iloc[:10] = np.nan
    returns, switches = data_loader.splice_returns(closes, quotes, sessions)
    assert switches["JPY"] == str(sessions[10].date())
    # The rate is units per dollar, so the currency's USD value falls when it rises.
    assert np.allclose(returns["JPY"].iloc[1:11], -0.001)
    assert np.allclose(returns["JPY"].iloc[11:], -0.002)


def test_missing_quote_history_is_an_error() -> None:
    sessions = pd.bdate_range("2009-09-01", periods=80)
    with pytest.raises(data_loader.DataloaderError):
        data_loader.quote_switch_date(pd.Series(np.nan, index=sessions, name="CNY"))


@pytest.mark.market_data
def test_live_currency_changes(fx_slice) -> None:
    returns, switches = fx_slice
    assert list(returns.columns) == ["JPY", "CHF", "EUR"]
    assert len(returns) == 501
    assert returns.iloc[1:].notna().all().all()
    assert (returns.abs().max() < 0.08).all()
    # The yen lost value against the dollar in 2022.
    assert returns.loc["2022", "JPY"].sum() < -0.05
    assert set(switches) == {"JPY", "CHF", "EUR"}


def test_splice_accumulates_changes_across_missing_fixes() -> None:
    sessions = pd.bdate_range("2009-09-01", periods=120)
    closes = pd.DataFrame({"JPY": 100 * np.exp(0.001 * np.arange(120))}, index=sessions)
    quotes = pd.DataFrame({"JPY": 100 * np.exp(0.002 * np.arange(120))}, index=sessions)
    quotes.iloc[90:100] = np.nan
    returns, _ = data_loader.splice_returns(closes, quotes, sessions)
    assert np.allclose(returns["JPY"].iloc[90:100], 0.0)
    assert np.isclose(returns["JPY"].iloc[100], -0.022)
    assert np.allclose(returns["JPY"].iloc[101:], -0.002)


def test_cached_bars_are_read_per_ticker_without_a_request(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(data_loader, "CACHE_DIR", tmp_path)
    for ticker, closes in {"AAA": [10.0, 11.0], "NA": []}.items():
        bars_path, meta_path = data_loader._cache_paths(ticker, "2024-01-02", "2024-01-03", "2024-01-03")
        bars_path.parent.mkdir(parents=True, exist_ok=True)
        dates = pd.to_datetime(["2024-01-02", "2024-01-03"])[: len(closes)]
        pd.DataFrame({"date": dates, "ticker": ticker, "close": closes, "volume": closes}).to_csv(
            bars_path, index=False
        )
        meta_path.write_text(json.dumps({"ticker": ticker}))
    bars, details = data_loader.load_ohlcv_batch(["NA", "AAA"], "2024-01-02", "2024-01-03", "2024-01-03")
    assert list(bars["ticker"]) == ["AAA", "AAA"]
    assert [detail["ticker"] for detail in details] == ["AAA", "NA"]
