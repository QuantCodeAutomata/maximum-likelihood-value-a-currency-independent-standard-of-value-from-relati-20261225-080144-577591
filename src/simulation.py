"""Monte Carlo error of frozen MLV weights in a simulated Student-t market (Appendix E)."""

import numpy as np
import pandas as pd

from data.generate_synthetic import student_market_covariance, student_value_changes
from src import config
from src.mlv import fit_pipeline
from src.tyler import weights_from_shape

BASIS_POINT = 1e-4


def rmse(errors: np.ndarray) -> float:
    """Root mean squared error."""
    return float(np.sqrt(np.mean(np.square(errors))))


def oracle_rmse(covariance: np.ndarray) -> float:
    """(1' H_A^{-1} 1)^{-1/2}: minimum population RMSE with known covariance (Appendix E)."""
    solution = np.linalg.solve(covariance, np.ones(len(covariance)))
    return float(1.0 / np.sqrt(solution.sum()))


def run_trial(
    rng: np.random.Generator,
    n: int,
    l1: int = config.EXP4_L1,
    l2: int = config.EXP4_L2,
    test_days: int = config.EXP4_TEST_DAYS,
) -> dict[str, float]:
    """One trial: fit frozen weights on l1 days, measure c_hat_MLV - c on independent days.

    U holds the first M = 4N assets, B the first K = 2N and A the first N.

    Returns:
        mlv_rmse, oracle_test_rmse (known-covariance weights on the same test days) and
        oracle_rmse (population value).
    """
    m = config.EXP4_UNIVERSE_MULTIPLE * n
    k = config.EXP4_INTERMEDIATE_MULTIPLE * n
    covariance = student_market_covariance(m)
    values = student_value_changes(rng, covariance, l1 + test_days)
    # Observed log returns in the quotation currency C (last column): p_i = Z_i - Z_C.
    prices = values[:, :m] - values[:, [m]]
    fit = fit_pipeline(prices[:l1], np.arange(k), np.arange(n), l2=l2)
    change_of_quote = values[l1:, m]
    test_prices = prices[l1:][:, fit["idx_a"]]
    h_a = covariance[:n, :n]
    return {
        "mlv_rmse": rmse(-test_prices @ fit["w"] - change_of_quote),
        "oracle_test_rmse": rmse(-test_prices @ weights_from_shape(h_a) - change_of_quote),
        "oracle_rmse": oracle_rmse(h_a),
    }


def run_simulation(
    sizes: tuple[int, ...] = config.EXP4_FINAL_SIZES,
    trials: int = config.EXP4_TRIALS,
    seed: int = config.EXP4_SEED,
    l1: int = config.EXP4_L1,
    l2: int = config.EXP4_L2,
    test_days: int = config.EXP4_TEST_DAYS,
) -> pd.DataFrame:
    """All trials for every final size; RMSEs in basis points, one row per (N, trial)."""
    rows = []
    for n, stream in zip(sizes, np.random.SeedSequence(seed).spawn(len(sizes))):
        rng = np.random.default_rng(stream)
        for trial in range(trials):
            result = run_trial(rng, n, l1, l2, test_days)
            rows.append(
                {"N": n, "trial": trial, **{k: v / BASIS_POINT for k, v in result.items()}}
            )
    return pd.DataFrame(rows)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Median and 10th-90th percentiles over trials per N, next to the paper's values."""
    grouped = results.groupby("N")
    table = pd.DataFrame(
        {
            "mlv_median_bp": grouped["mlv_rmse"].median(),
            "mlv_p10_bp": grouped["mlv_rmse"].quantile(0.10),
            "mlv_p90_bp": grouped["mlv_rmse"].quantile(0.90),
            "oracle_population_bp": grouped["oracle_rmse"].first(),
            "oracle_test_median_bp": grouped["oracle_test_rmse"].median(),
            "share_trials_below_benchmark": grouped.apply(
                lambda g: float((g["mlv_rmse"] < g["oracle_rmse"]).mean()), include_groups=False
            ),
        }
    )
    table["paper_mlv_bp"] = [config.EXP4_PAPER_MLV_BP.get(n, np.nan) for n in table.index]
    table["paper_oracle_bp"] = [config.EXP4_PAPER_ORACLE_BP.get(n, np.nan) for n in table.index]
    return table
