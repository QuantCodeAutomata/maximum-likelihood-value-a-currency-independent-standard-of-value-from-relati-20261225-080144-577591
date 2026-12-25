"""Shared fixtures: a synthetic asset panel and a cached reduced slice of market data."""

import os

import numpy as np
import pandas as pd
import pytest
from dotenv import load_dotenv

from src import config
from src.universe import Panel


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "market_data: needs the market-data API keys and services")


def make_panel(
    n_equities: int = 40,
    days: int = 1000,
    seed: int = 0,
    start: str = "2008-01-02",
) -> Panel:
    """Student-t log changes of equities and four currencies on business days."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=days)
    codes = ["USD", "JPY", "EUR", "CHF"]
    n_assets = n_equities + len(codes)
    scale = np.sqrt(3.0 / rng.chisquare(5, size=(days, 1)))
    market = rng.normal(0, 0.006, size=(days, 1))
    noise = rng.normal(0, 1, size=(days, n_assets)) * np.linspace(0.005, 0.025, n_assets)
    returns = scale * noise
    returns[:, :n_equities] += market
    returns[:, n_equities] = 0.0  # USD in USD units
    adv = np.zeros((days, n_assets))
    adv[:, :n_equities] = np.linspace(1e9, 1e7, n_equities)
    assets = pd.DataFrame(
        {
            "asset": [f"S{i:03d}" for i in range(n_equities)] + codes,
            "kind": ["equity"] * n_equities + ["currency"] * len(codes),
            "issuer": [f"I{i:03d}" for i in range(n_equities)] + codes,
        }
    )
    turnover = pd.DataFrame(
        {year: [2.5e12, 5e11, 8e11, 1.5e11] for year in config.BIS_RELEASE_DATES}, index=codes
    )
    return Panel(dates, returns, adv, assets, turnover)


@pytest.fixture
def panel() -> Panel:
    return make_panel()


@pytest.fixture(scope="session")
def fx_slice(request: pytest.FixtureRequest) -> tuple[pd.DataFrame, dict[str, str]]:
    """USD log changes of three currencies over 2022-2023, cached between runs."""
    load_dotenv()
    if not os.environ.get("MASSIVE_API_KEY") or not os.environ.get("DATALOADER_API_KEY"):
        pytest.skip("DATALOADER_API_KEY / MASSIVE_API_KEY are not set")
    from data import data_loader

    cache = request.config.cache.mkdir("mlv_fx_slice")
    path = cache / "fx.csv"
    switch_path = cache / "switch.csv"
    if not path.exists() or not switch_path.exists():
        returns, switches = data_loader.load_currency_returns(
            ["JPY", "CHF", "EUR"], start="2022-01-03", end="2023-12-29"
        )
        returns.to_csv(path)
        pd.Series(switches).to_csv(switch_path)
    returns = pd.read_csv(path, index_col=0, parse_dates=True)
    return returns, pd.read_csv(switch_path, index_col=0).iloc[:, 0].to_dict()
