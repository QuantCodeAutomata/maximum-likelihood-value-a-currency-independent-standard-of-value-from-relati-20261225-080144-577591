"""Index construction, Table 1 decomposition and Kendall's tau-b."""

from itertools import combinations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import kendalltau

from src.dependence import express_in_unit, median_tau_by_window, pairwise_tau_b
from src.evaluation import (
    event_table,
    index_levels,
    max_drawdown,
    quoted_value_changes,
    reference_statistics,
)


def test_index_is_100_at_base_date_and_exponentiates_log_changes() -> None:
    dates = pd.bdate_range("2008-08-01", periods=3)
    levels = index_levels(pd.Series([0.1, -0.2, 0.05], index=dates))
    assert levels.index[0] == pd.Timestamp("2008-07-31")
    assert np.allclose(levels, 100 * np.exp([0.0, 0.1, -0.1, -0.05]))
    with pytest.raises(ValueError):
        index_levels(pd.Series([0.1], index=pd.DatetimeIndex(["2008-07-31"])))


def test_drawdown_and_statistics() -> None:
    assert np.isclose(max_drawdown(pd.Series([100.0, 120.0, 60.0, 90.0])), -0.5)
    dates = pd.bdate_range("2008-08-01", periods=4)
    stats = reference_statistics(pd.Series([0.01, -0.01, 0.01, -0.01], index=dates))
    assert np.isclose(stats["final_level"], 100.0)
    assert np.isclose(stats["annualized_sd"], np.std([1, -1, 1, -1], ddof=1) * 0.01 * np.sqrt(252))


def test_event_table_yen_per_dollar_identity() -> None:
    dates = pd.bdate_range("2022-01-03", periods=2)
    mlv = pd.Series([-0.01, -0.02], index=dates)
    currencies = pd.DataFrame({"JPY": [-0.03, -0.01]}, index=dates)
    table = event_table(quoted_value_changes(mlv, currencies), {"w": ("2022-01-01", "2022-12-31")})
    assert np.isclose(table.loc["w", "usd"], 3.0)
    assert np.isclose(table.loc["w", "jpy"], -1.0)
    # The common reference cancels: yen per dollar is minus the yen's change in dollars.
    assert np.isclose(table.loc["w", "jpy_per_usd"], 4.0)


def test_tau_b_extremes_and_unit_change() -> None:
    x = np.arange(20.0)
    assert np.allclose(pairwise_tau_b(np.column_stack([x, 2 * x, -x])), [1.0, -1.0, -1.0])
    common = np.random.default_rng(0).normal(0, 1, 500)
    noise = np.random.default_rng(1).normal(0, 0.3, (500, 3))
    prices = common[:, None] + noise
    dollar = np.median(pairwise_tau_b(express_in_unit(prices, None)))
    adjusted = np.median(pairwise_tau_b(express_in_unit(prices, common)))
    assert dollar > 0.6 and abs(adjusted) < 0.1
    assert np.allclose(median_tau_by_window([prices, prices], n_jobs=1), dollar)


def test_tau_b_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        pairwise_tau_b(np.ones((1, 3)))
    with pytest.raises(ValueError):
        pairwise_tau_b(np.array([[1.0, np.nan], [2.0, 3.0]]))


def test_pairwise_tau_b_matches_scipy_with_ties() -> None:
    values = np.random.default_rng(1).integers(-4, 5, size=(120, 6)).astype(float)
    expected = [
        kendalltau(values[:, i], values[:, j], variant="b").statistic
        for i, j in combinations(range(values.shape[1]), 2)
    ]
    assert np.allclose(pairwise_tau_b(values), expected, rtol=0, atol=1e-12)
