"""Asset panel and point-in-time universe selection (Appendix C, Representatives and Liquidity)."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import config


@dataclass
class Panel:
    """Daily data on US sessions for all candidate assets.

    Attributes:
        dates: (T,) session dates.
        returns: (T, M) log price changes in USD; NaN outside an asset's trading life,
            zero on days without a trade inside it; the USD column is zero.
        adv: (T, M) average dollar turnover over the last 30 sessions through each date
            (equities); ignored for currencies.
        assets: table of M rows with columns ``asset`` (identifier), ``kind``
            ("equity" or "currency") and ``issuer``.
        currency_turnover: BIS daily average spot turnover in USD, indexed by currency
            with one column per survey year.
    """

    dates: pd.DatetimeIndex
    returns: np.ndarray
    adv: np.ndarray
    assets: pd.DataFrame
    currency_turnover: pd.DataFrame

    def __post_init__(self) -> None:
        shape = (len(self.dates), len(self.assets))
        if self.returns.shape != shape or self.adv.shape != shape:
            raise ValueError(f"returns and adv must have shape {shape}")
        if not self.dates.is_monotonic_increasing or self.dates.has_duplicates:
            raise ValueError("dates must be strictly increasing")
        observed = np.isfinite(self.returns)
        self.history = np.cumsum(observed, axis=0)

    def column(self, asset: str) -> int:
        """Column of an asset identifier."""
        matches = np.flatnonzero(self.assets["asset"].to_numpy() == asset)
        if len(matches) != 1:
            raise KeyError(f"unknown asset {asset}")
        return int(matches[0])


@dataclass
class Selection:
    """Universe selected from information through ``as_of``; columns are ranked by liquidity."""

    as_of: pd.Timestamp
    universe: np.ndarray  # columns of U, most liquid first
    liquidity: np.ndarray  # USD liquidity of each member of U

    def top(self, size: int) -> np.ndarray:
        """Positions within U of the ``size`` most liquid members."""
        if size > len(self.universe):
            raise ValueError(f"universe of {len(self.universe)} assets is smaller than {size}")
        return np.arange(size)


def latest_survey(as_of: pd.Timestamp) -> int:
    """Year of the latest BIS triennial survey published on or before ``as_of``."""
    released = [
        year for year, date in config.BIS_RELEASE_DATES.items() if pd.Timestamp(date) <= as_of
    ]
    if not released:
        raise ValueError(f"no BIS survey published by {as_of.date()}")
    return max(released)


def eligible_currencies(panel: Panel, row: int) -> np.ndarray:
    """Currency columns that represent themselves and have the required history at ``row``."""
    as_of = panel.dates[row]
    assets = panel.assets
    keep = (assets["kind"] == "currency").to_numpy().copy()
    for column in np.flatnonzero(keep):
        code = assets["asset"].iat[column]
        excluded_from = config.CURRENCY_EXCLUSIONS.get(code)
        if code in config.CURRENCY_GROUPS or (excluded_from and as_of >= pd.Timestamp(excluded_from)):
            keep[column] = False
        elif panel.history[row, column] < config.MIN_HISTORY or not np.isfinite(
            panel.returns[row, column]
        ):
            keep[column] = False
    return np.flatnonzero(keep)


def representative_equities(panel: Panel, row: int, allowed: np.ndarray | None = None) -> np.ndarray:
    """One listing per issuer with the highest average turnover, ranked by liquidity.

    Ties are broken by ascending identifier (footnote 13). ``allowed`` optionally restricts
    the candidate columns with a boolean mask.
    """
    assets = panel.assets
    mask = (
        (assets["kind"] == "equity").to_numpy()
        & np.isfinite(panel.returns[row])
        & (panel.history[row] >= config.MIN_HISTORY)
        & (panel.adv[row] > 0)
    )
    if allowed is not None:
        mask &= allowed
    columns = np.flatnonzero(mask)
    table = pd.DataFrame(
        {
            "column": columns,
            "asset": assets["asset"].to_numpy()[columns],
            "issuer": assets["issuer"].to_numpy()[columns],
            "adv": panel.adv[row, columns],
        }
    ).sort_values(["adv", "asset"], ascending=[False, True])
    return table.drop_duplicates("issuer", keep="first")["column"].to_numpy()


def select_universe(
    panel: Panel,
    row: int,
    k: int = config.K,
    allowed: np.ndarray | None = None,
    max_equities: int | None = None,
) -> Selection:
    """Universe U from information through session ``row`` (the preceding trading day).

    Currency liquidity is half the BIS spot turnover, floored at the turnover of the
    ``k``-th representative equity; both asset classes are ranked together.

    Args:
        panel: asset panel.
        row: index of the last session whose information may be used.
        k: size of the intermediate set B, which fixes the floor rank.
        allowed: optional boolean mask of candidate columns.
        max_equities: keep only this many representative equities, the most liquid first.
    """
    equities = representative_equities(panel, row, allowed)[:max_equities]
    if len(equities) < k:
        raise ValueError(f"only {len(equities)} representative equities, need at least {k}")
    equity_liquidity = panel.adv[row, equities]
    floor = equity_liquidity[k - 1]
    currencies = eligible_currencies(panel, row)
    survey = latest_survey(panel.dates[row])
    codes = panel.assets["asset"].to_numpy()[currencies]
    turnover = panel.currency_turnover.reindex(codes)[survey]
    if turnover.isna().any():
        raise ValueError(f"missing BIS turnover for {list(turnover[turnover.isna()].index)}")
    currency_liquidity = np.maximum(config.BIS_TURNOVER_SHARE * turnover.to_numpy(float), floor)
    columns = np.concatenate([equities, currencies])
    liquidity = np.concatenate([equity_liquidity, currency_liquidity])
    # At equal liquidity (the floor) currencies precede the k-th equity and so enter B.
    is_equity = np.concatenate([np.ones(len(equities)), np.zeros(len(currencies))])
    order = np.lexsort((columns, is_equity, -liquidity))
    return Selection(panel.dates[row], columns[order], liquidity[order])
