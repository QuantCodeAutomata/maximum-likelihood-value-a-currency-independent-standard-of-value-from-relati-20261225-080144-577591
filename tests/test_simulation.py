"""Tests of the Appendix E simulation and its data generator."""

import numpy as np
import pytest

from data.generate_synthetic import student_market_covariance, student_value_changes
from src.simulation import oracle_rmse, run_simulation, summarize


def test_covariance_follows_the_appendix_e_design() -> None:
    covariance = student_market_covariance(8)
    std = np.sqrt(np.diag(covariance))
    assert np.allclose(std, [0.005, 0.01, 0.015, 0.02] * 2 + [0.01])
    correlation = covariance / np.outer(std, std)
    expected = np.eye(9)
    for i in (0, 2, 4, 6):
        expected[i, i + 1] = expected[i + 1, i] = 0.5
    assert np.allclose(correlation, expected)
    assert np.linalg.eigvalsh(covariance).min() > 0


def test_student_scaling_keeps_the_covariance_of_z() -> None:
    covariance = student_market_covariance(4)
    values = student_value_changes(np.random.default_rng(0), covariance, 400_000)
    sample = np.cov(values, rowvar=False)
    assert np.allclose(sample, covariance, atol=0.03 * np.sqrt(np.outer(np.diag(covariance), np.diag(covariance))).max())
    standardized = values[:, 0] / values[:, 0].std()
    assert (np.abs(standardized) > 4).mean() > 10 * 6.3e-5  # heavier tails than Gaussian


def test_oracle_rmse_known_answer() -> None:
    assert np.isclose(oracle_rmse(0.02**2 * np.eye(16)), 0.02 / 4)


def test_oracle_matches_the_reported_benchmark_values() -> None:
    reported = {4: 47.5, 8: 33.5, 16: 23.5, 32: 16.5}
    for n, value in reported.items():
        population = oracle_rmse(student_market_covariance(4 * n)[:n, :n]) / 1e-4
        assert population == pytest.approx(value, rel=0.015)


def test_simulation_error_falls_with_the_cross_section_and_is_reproducible() -> None:
    kwargs = dict(sizes=(4, 16), trials=4, seed=1, l1=300, l2=150, test_days=500)
    first, second = run_simulation(**kwargs), run_simulation(**kwargs)
    assert first.equals(second)
    summary = summarize(first)
    assert summary.loc[16, "mlv_median_bp"] < summary.loc[4, "mlv_median_bp"]
    assert (summary["mlv_median_bp"] > 0.9 * summary["oracle_population_bp"]).all()
    assert (summary["mlv_p10_bp"] <= summary["mlv_p90_bp"]).all()
