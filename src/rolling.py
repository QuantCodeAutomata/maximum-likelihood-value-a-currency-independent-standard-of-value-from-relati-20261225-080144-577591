"""Rolling MLV estimation with scheduled and delisting-triggered updates (Appendix C)."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src import config
from src.mlv import PipelineFit, available_weights, fit_pipeline
from src.universe import Panel, select_universe


@dataclass
class RollingResult:
    """Daily reference returns and one record per weight update.

    ``daily`` is indexed by session with columns NV, IVNV, MLV (log changes of each reference
    in USD), MLV_equity and MLV_currency (contributions to MLV) and ``adjusted`` (a delisting
    removed weight from the MLV basket that day). ``updates`` holds the diagnostics of each fit
    and ``members`` the liquidity-ranked universe columns of each update.
    """

    daily: pd.DataFrame
    updates: pd.DataFrame
    members: list[np.ndarray]

    def members_in_force(self, date: pd.Timestamp) -> np.ndarray:
        """Universe of the latest update made on or before ``date``."""
        position = int(self.updates["date"].searchsorted(date, side="right")) - 1
        if position < 0:
            raise ValueError(f"no update on or before {date.date()}")
        return self.members[position]


def _window(panel: Panel, row: int, columns: np.ndarray, length: int) -> np.ndarray:
    """Log changes over the ``length`` sessions through t-1; days before listing are zero."""
    if row < length:
        raise ValueError(f"need {length} sessions before {panel.dates[row].date()}")
    return np.nan_to_num(panel.returns[row - length : row][:, columns].astype(float))


def fit_at(
    panel: Panel,
    row: int,
    k: int = config.K,
    n: int = config.N,
    l1: int = config.L1,
    l2: int = config.L2,
    allowed: np.ndarray | None = None,
    max_equities: int | None = None,
) -> tuple[PipelineFit, np.ndarray]:
    """Select the universe and fit the weights used on session ``row`` from sessions before it.

    Returns:
        The fitted pipeline and the panel columns of U, most liquid first.
    """
    selection = select_universe(panel, row - 1, k=k, allowed=allowed, max_equities=max_equities)
    prices = _window(panel, row, selection.universe, l1)
    fit = fit_pipeline(prices, selection.top(k), selection.top(n), l2=l2)
    return fit, selection.universe


def _diagnostics(panel: Panel, fit: PipelineFit, columns: np.ndarray, n: int) -> dict[str, float]:
    """Update-level diagnostics of the weights (footnotes 9 and 16, Appendix B.3 and D)."""
    final = columns[fit["idx_a"]]
    is_currency = (panel.assets["kind"].to_numpy()[final] == "currency")
    weights = fit["w"]
    eigenvalues = np.linalg.eigvalsh(fit["shape_n"])
    return {
        "universe_size": len(columns),
        "currencies_in_a": int(is_currency.sum()),
        "condition_number": float(eigenvalues[-1] / eigenvalues[0]),
        "gross": float(np.abs(weights).sum()),
        "negative_sum": float(-weights[weights < 0].sum()),
        "net_equity": float(weights[~is_currency].sum()),
        "net_currency": float(weights[is_currency].sum()),
        # alpha = 1' b_A of the overlap identity (Appendix B.3)
        "alpha": float(fit["b"][:n].sum()),
    }


# The NumPy and SciPy OpenBLAS pools oversubscribe the cores on these small matrices.
@threadpool_limits.wrap(limits=config.BLAS_THREADS)
def run_rolling(
    panel: Panel,
    start: str = config.SAMPLE_START,
    end: str = config.SAMPLE_END,
    k: int = config.K,
    n: int = config.N,
    l1: int = config.L1,
    l2: int = config.L2,
    update_interval: int = config.UPDATE_INTERVAL,
    allowed: np.ndarray | None = None,
    progress: bool = False,
    max_equities: int | None = None,
) -> RollingResult:
    """Run the pipeline from ``start`` to ``end``.

    Weights are re-estimated every ``update_interval`` sessions and, in addition, on the
    session after a member of A is delisted; they are frozen in between and published returns
    are never revised. On the delisting day the remaining weights are rescaled to one.

    Args:
        panel: asset panel.
        start: first session with a published return.
        end: last session with a published return.
        k: size of B.
        n: size of A.
        l1: length of I_1.
        l2: length of I_2.
        update_interval: sessions between scheduled updates.
        allowed: optional boolean mask of candidate equity columns.
        progress: print one line every 25 updates.
        max_equities: size limit of the equity part of U; None keeps every eligible issuer.
    """
    rows = np.flatnonzero((panel.dates >= start) & (panel.dates <= end))
    if len(rows) == 0:
        raise ValueError("no sessions in the requested period")
    is_currency = panel.assets["kind"].to_numpy() == "currency"
    daily, updates, members = [], [], []
    fit, columns, delisted_yesterday = None, None, False
    for count, row in enumerate(rows):
        scheduled = count % update_interval == 0
        if scheduled or delisted_yesterday:
            fit, columns = fit_at(panel, row, k, n, l1, l2, allowed, max_equities)
            updates.append(
                {"date": panel.dates[row], "scheduled": scheduled, **_diagnostics(panel, fit, columns, n)}
            )
            members.append(columns)
            if progress and len(updates) % 25 == 0:
                print(f"  update {len(updates)} at {panel.dates[row].date()}", flush=True)
        prices = panel.returns[row, columns].astype(float)
        present = np.isfinite(prices)
        values = np.where(present, prices, 0.0)
        final = columns[fit["idx_a"]]
        weights = available_weights(fit["w"], present[fit["idx_a"]])
        contributions = weights * values[fit["idx_a"]]
        newly_missing = ~present[fit["idx_a"]] & np.isfinite(panel.returns[row - 1, final])
        delisted_yesterday = bool(newly_missing.any())
        daily.append(
            {
                "date": panel.dates[row],
                "NV": float(available_weights(fit["u"], present) @ values),
                "IVNV": float(
                    available_weights(fit["b"], present[fit["idx_b"]]) @ values[fit["idx_b"]]
                ),
                "MLV": float(contributions.sum()),
                "MLV_equity": float(contributions[~is_currency[final]].sum()),
                "MLV_currency": float(contributions[is_currency[final]].sum()),
                "adjusted": bool((~present[fit["idx_a"]]).any()),
            }
        )
    return RollingResult(pd.DataFrame(daily).set_index("date"), pd.DataFrame(updates), members)
