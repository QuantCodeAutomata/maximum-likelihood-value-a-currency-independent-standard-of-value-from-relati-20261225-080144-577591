"""Tests of Propositions 1, 2, 4 and Figure 1."""

import numpy as np
import pytest

from data.generate_synthetic import elliptical_panel, quotation_shift, random_spd
from src import config
from src.invariance import quotation_deviations
from src.tyler import tyler_shape
from src.verification import overlap_identity, proposition1_errors, tangency_point


@pytest.mark.parametrize("dim", [2, 7, 30])
def test_closed_form_is_the_numerical_minimizer(dim: int) -> None:
    rng = np.random.default_rng(dim)
    errors = proposition1_errors(random_spd(rng, dim), rng.standard_normal(dim), rng)
    assert errors["lstsq_error"] < 1e-10
    assert errors["brent_error"] < 1e-5
    assert errors["tangency_residual"] < 1e-12
    assert errors["weight_error"] < 1e-5
    assert errors["eq11_error"] < 1e-10
    assert errors["min_excess"] >= 0


def test_figure1_tangency_points() -> None:
    prices = np.asarray(config.EXP5_FIGURE1_PRICES)
    for matrix, reported in config.EXP5_FIGURE1_SHAPES.values():
        point = tangency_point(np.asarray(matrix), prices)
        assert np.allclose(point, reported, atol=0.005)
        assert np.isclose(point[0] - point[1], 2.0)


@pytest.mark.parametrize("k", [20, 40])
def test_overlap_identity_is_exact_on_a_finite_sample(k: int) -> None:
    prices = elliptical_panel(np.random.default_rng(3), 200, 60)
    check = overlap_identity(prices, np.arange(k), np.arange(10), l2=100)
    assert 0 < check["alpha"] < 1
    assert check["identity_error"] < 1e-8
    assert check["corollary_error"] < 1e-8


def test_overlap_identity_needs_a_strict_subset() -> None:
    prices = elliptical_panel(np.random.default_rng(3), 200, 30)
    with pytest.raises(ValueError):
        overlap_identity(prices, np.arange(10), np.arange(10), l2=100)


def test_weights_and_value_changes_do_not_depend_on_the_quotation() -> None:
    rng = np.random.default_rng(4)
    prices = elliptical_panel(rng, 260, 50)
    prices[50] = 0.0  # a day without any price change
    shift = quotation_shift(rng, len(prices), 0.05)
    deviations = quotation_deviations(
        prices, shift, np.arange(30), np.arange(10), np.array([200, 259]), 200, 100, cross_pair=(0, 1)
    )
    assert deviations.max() < 1e-12
    assert {"weights_b", "weights_w", "quotation_shift_MLV", "cross_rate_change_MLV"} <= set(deviations.index)


def test_quotation_check_rejects_dates_without_history() -> None:
    prices = elliptical_panel(np.random.default_rng(4), 100, 20)
    with pytest.raises(ValueError):
        quotation_deviations(prices, np.zeros(100), np.arange(8), np.arange(4), np.array([10]), 60, 30)


def test_tyler_ignores_rounding_residue_at_the_centre() -> None:
    observations = np.random.default_rng(5).standard_normal((80, 4))
    residue = 1e-19 * np.ones((20, 4))
    assert np.allclose(tyler_shape(np.vstack([observations, residue])), tyler_shape(observations))
