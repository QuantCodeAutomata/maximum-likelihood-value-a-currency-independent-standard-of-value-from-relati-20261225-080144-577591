"""Universe selection (Appendix C) and the rolling estimation without look-ahead."""

import numpy as np
import pandas as pd
from tests.conftest import make_panel

from src.rolling import fit_at, run_rolling
from src.universe import latest_survey, representative_equities, select_universe

SMALL = {"k": 20, "n": 10, "l1": 300, "l2": 120}


def _rolling(panel, **kwargs):
    start, end = str(panel.dates[950].date()), str(panel.dates[-1].date())
    return run_rolling(panel, start=start, end=end, **SMALL, **kwargs)


def test_latest_survey_uses_publication_date() -> None:
    assert latest_survey(pd.Timestamp("2010-08-31")) == 2007
    assert latest_survey(pd.Timestamp("2010-09-01")) == 2010


def test_one_listing_per_issuer_and_history_requirement(panel) -> None:
    panel.assets.loc[1, "issuer"] = panel.assets.loc[0, "issuer"]
    panel.returns[:200, 2] = np.nan
    panel.__post_init__()
    chosen = representative_equities(panel, 950)
    assert 0 in chosen and 1 not in chosen  # asset 0 has the higher turnover
    assert 2 not in chosen  # fewer than 900 sessions of history
    assert 2 in representative_equities(panel, 999) or panel.history[999, 2] < 900


def test_currency_liquidity_is_half_turnover_with_floor(panel) -> None:
    selection = select_universe(panel, 950, k=20)
    liquidity = dict(zip(panel.assets["asset"].to_numpy()[selection.universe], selection.liquidity))
    assert liquidity["USD"] == 0.5 * 2.5e12
    floor = panel.adv[950, representative_equities(panel, 950)][19]
    assert liquidity["CHF"] == max(0.5 * 1.5e11, floor)
    assert (np.diff(selection.liquidity) <= 0).all()


def test_weights_do_not_use_the_current_or_later_observations(panel) -> None:
    fit, columns = fit_at(panel, 960, **SMALL)
    changed = make_panel()
    changed.returns[960:] *= -7.0
    refit, other_columns = fit_at(changed, 960, **SMALL)
    assert np.array_equal(columns, other_columns)
    assert np.array_equal(fit["w"], refit["w"])
    assert np.array_equal(fit["b"], refit["b"])


def test_updates_every_21_sessions_and_published_returns_are_frozen(panel) -> None:
    result = _rolling(panel)
    assert list(result.updates["date"]) == list(panel.dates[950::21])
    assert result.updates["scheduled"].all()
    changed = make_panel()
    changed.returns[980:] += 0.01
    other = _rolling(changed)
    before = panel.dates[979]
    pd.testing.assert_frame_equal(result.daily.loc[:before], other.daily.loc[:before])
    assert np.allclose(
        result.daily["MLV"], result.daily["MLV_equity"] + result.daily["MLV_currency"]
    )


def test_delisting_of_a_final_asset_triggers_an_update(panel) -> None:
    first, columns = fit_at(panel, 950, **SMALL)
    delisted = next(c for c in columns[first["idx_a"]] if panel.assets["kind"].iat[c] == "equity")
    panel.returns[955:, delisted] = np.nan
    panel.adv[955:, delisted] = 0.0
    panel.__post_init__()
    result = _rolling(panel)
    adhoc = result.updates[~result.updates["scheduled"]]
    assert list(adhoc["date"]) == [panel.dates[956]]
    assert bool(result.daily.loc[panel.dates[955], "adjusted"])
    assert delisted not in result.members[1]
    assert np.isfinite(result.daily[["NV", "IVNV", "MLV"]].to_numpy()).all()


def test_universe_limit_keeps_the_most_liquid_equities(panel) -> None:
    selection = select_universe(panel, 950, k=20, max_equities=25)
    kinds = panel.assets["kind"].to_numpy()[selection.universe]
    assert (kinds == "equity").sum() == 25
    chosen = selection.universe[kinds == "equity"]
    assert set(chosen) == set(representative_equities(panel, 950)[:25])
