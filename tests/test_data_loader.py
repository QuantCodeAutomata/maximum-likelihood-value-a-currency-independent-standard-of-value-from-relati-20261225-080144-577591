"""Data preparation rules of data/data_loader.py, and a live FX check."""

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
    bars = pd.DataFrame(
        {"date": sessions[[1, 3, 4]], "close": [10.0, 11.0, 11.0], "volume": [100.0, 100.0, 100.0]}
    )
    returns, adv = data_loader.daily_series(bars, sessions)
    assert np.isnan(returns[[0, 1, 5]]).all()
    assert np.allclose(returns[2:5], [0.0, np.log(1.1), 0.0], atol=1e-6)
    assert adv[0] == 0 and adv[5] == 0
    assert np.isclose(adv[3], (10 * 100 + 0 + 11 * 100) / 4)  # no-trade days count as zero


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


def test_splice_falls_back_to_closes_where_a_fix_is_missing() -> None:
    sessions = pd.bdate_range("2009-09-01", periods=120)
    closes = pd.DataFrame({"JPY": 100 * np.exp(0.001 * np.arange(120))}, index=sessions)
    quotes = pd.DataFrame({"JPY": 100 * np.exp(0.002 * np.arange(120))}, index=sessions)
    quotes.iloc[90:100] = np.nan
    returns, _ = data_loader.splice_returns(closes, quotes, sessions)
    # Days 90..100 lack the current or the previous fix.
    assert np.allclose(returns["JPY"].iloc[90:101], -0.001)
    assert np.allclose(returns["JPY"].iloc[101:], -0.002)
