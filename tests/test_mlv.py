"""The nested NV -> IVNV -> MLV stages (Section 4) and quotation invariance (Proposition 2)."""

import numpy as np
import pytest

from src.mlv import available_weights, fit_pipeline, nv_weights, reference_returns

IDX_B = np.arange(30)
IDX_A = np.arange(12)


def _prices(days: int = 401, assets: int = 50, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_t(5, size=(days, assets)) * np.linspace(0.005, 0.02, assets)


def test_weights_sum_to_one() -> None:
    fit = fit_pipeline(_prices()[:400], IDX_B, IDX_A, l2=150)
    for key in ("u", "b", "w"):
        assert np.isclose(fit[key].sum(), 1.0)
    assert np.allclose(fit["u"], 1 / 50)
    assert (fit["b"] > 0).all()
    assert len(fit["w"]) == len(IDX_A)


def test_volatile_assets_get_smaller_ivnv_weight() -> None:
    fit = fit_pipeline(_prices(days=2000), IDX_B, IDX_A, l2=600)
    assert fit["b"][:10].mean() > 2 * fit["b"][-10:].mean()


def test_quotation_currency_invariance() -> None:
    prices = _prices()
    shift = np.random.default_rng(9).normal(0, 0.01, size=(len(prices), 1))
    base = fit_pipeline(prices[:400], IDX_B, IDX_A, l2=150)
    other = fit_pipeline((prices + shift)[:400], IDX_B, IDX_A, l2=150)
    assert np.allclose(base["b"], other["b"], atol=1e-9)
    assert np.allclose(base["w"], other["w"], atol=1e-9)
    change = -reference_returns(base, prices[400])["MLV"]
    change_other = -reference_returns(other, prices[400] + shift[400])["MLV"]
    assert np.isclose(change_other - change, -shift[400, 0], atol=1e-12)


def test_fit_uses_the_tail_of_the_window_for_mlv() -> None:
    prices = _prices(days=400)
    changed = prices.copy()
    changed[:250, :12] *= 3.0
    base = fit_pipeline(prices, IDX_B, IDX_A, l2=150)
    other = fit_pipeline(changed, IDX_B, IDX_A, l2=150)
    assert not np.allclose(base["b"], other["b"])
    # With b_t unchanged the MLV shape would not see days before I_2.
    y = changed[-150:][:, IDX_A] - (changed[-150:][:, IDX_B] @ other["b"])[:, None]
    from src.tyler import tyler_shape

    assert np.allclose(tyler_shape(y), other["shape_n"], atol=1e-8)


def test_final_set_must_be_nested() -> None:
    with pytest.raises(ValueError, match="subset"):
        fit_pipeline(_prices(), IDX_B, np.array([45]), l2=150)


def test_delisting_adjustment_rescales_remaining_weights() -> None:
    weights = np.array([0.5, 0.3, 0.2])
    adjusted = available_weights(weights, np.array([True, False, True]))
    assert np.allclose(adjusted, [5 / 7, 0.0, 2 / 7])
    with pytest.raises(ValueError):
        available_weights(weights, np.zeros(3, dtype=bool))
    with pytest.raises(ValueError):
        nv_weights(0)
