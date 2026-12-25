"""Tyler shape (Eq. 16) and closed-form weights (Proposition 1)."""

import numpy as np
import pytest
from scipy.optimize import minimize

from src.tyler import inverse_diagonal_weights, tyler_shape, weights_from_shape


def _spd(dim: int, rng: np.random.Generator) -> np.ndarray:
    g = rng.normal(size=(dim, dim))
    return g @ g.T + np.eye(dim)


def test_fixed_point_equation_and_trace() -> None:
    rng = np.random.default_rng(1)
    z = rng.standard_t(5, size=(300, 8)) @ rng.normal(size=(8, 8))
    shape = tyler_shape(z)
    quadratic = np.einsum("ij,ij->i", z, np.linalg.solve(shape, z.T).T)
    update = z.T @ (z / quadratic[:, None]) * (8 / len(z))
    update *= 8 / np.trace(update)
    assert np.allclose(update, shape, atol=1e-8)
    assert np.isclose(np.trace(shape), 8)
    assert np.all(np.linalg.eigvalsh(shape) > 0)


def test_shape_is_free_of_the_radial_scale_of_each_observation() -> None:
    rng = np.random.default_rng(2)
    z = rng.normal(size=(200, 5))
    scaled = z * rng.uniform(0.01, 100, size=(200, 1))
    assert np.allclose(tyler_shape(z), tyler_shape(scaled), atol=1e-8)


def test_shape_recovers_known_scatter() -> None:
    rng = np.random.default_rng(3)
    truth = np.diag([4.0, 1.0, 1.0])
    z = rng.multivariate_normal(np.zeros(3), truth, size=40000)
    assert np.allclose(tyler_shape(z), truth * 3 / np.trace(truth), atol=0.05)


def test_requires_more_observations_than_dimensions() -> None:
    with pytest.raises(ValueError, match="L > d"):
        tyler_shape(np.random.default_rng(0).normal(size=(5, 5)))


def test_rejects_non_finite_input() -> None:
    z = np.ones((10, 2))
    z[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        tyler_shape(z)


def test_weights_minimise_quadratic_form() -> None:
    shape = _spd(6, np.random.default_rng(4))
    weights = weights_from_shape(shape)
    numeric = minimize(
        lambda h: h @ shape @ h,
        np.full(6, 1 / 6),
        constraints={"type": "eq", "fun": lambda h: h.sum() - 1},
        method="SLSQP",
        options={"ftol": 1e-14, "maxiter": 500},
    )
    assert np.isclose(weights.sum(), 1.0)
    assert np.allclose(weights, numeric.x, atol=1e-4)
    assert weights @ shape @ weights <= numeric.fun + 1e-12


def test_inverse_diagonal_weights() -> None:
    weights = inverse_diagonal_weights(np.diag([4.0, 1.0]))
    assert np.allclose(weights, [0.2, 0.8])
    with pytest.raises(ValueError):
        inverse_diagonal_weights(np.diag([1.0, 0.0]))
