"""Synthetic data for the simulation and verification experiments (Appendix E, Propositions)."""

import numpy as np

from src import config


def random_spd(rng: np.random.Generator, dim: int) -> np.ndarray:
    """A random positive definite matrix H = G G' + I with Gaussian G."""
    if dim < 1:
        raise ValueError("dim must be positive")
    g = rng.standard_normal((dim, dim))
    return g @ g.T + np.eye(dim)


def student_market_covariance(
    n_assets: int,
    std_cycle: tuple[float, ...] = config.EXP4_STD_CYCLE,
    quote_std: float = config.EXP4_QUOTE_STD,
    pair_correlation: float = config.EXP4_PAIR_CORRELATION,
) -> np.ndarray:
    """Cov(z) of the Appendix E market; the last row and column are the quotation currency.

    Asset standard deviations cycle through ``std_cycle``; assets (1,2), (3,4), ... are
    correlated with ``pair_correlation`` and all other correlations, including those with the
    quotation currency, are zero.
    """
    if n_assets < 1:
        raise ValueError("n_assets must be positive")
    std = np.append(np.resize(np.asarray(std_cycle, dtype=float), n_assets), quote_std)
    correlation = np.eye(n_assets + 1)
    first = np.arange(0, n_assets - 1, 2)
    correlation[first, first + 1] = correlation[first + 1, first] = pair_correlation
    return correlation * np.outer(std, std)


def student_value_changes(
    rng: np.random.Generator,
    covariance: np.ndarray,
    n_days: int,
    df: int = config.EXP4_DF,
) -> np.ndarray:
    """Z = sqrt((df - 2) / Q) z with Q ~ chi2(df) shared by all coordinates each day.

    For df = 5 this is Z = sqrt(3 / Q) z (Appendix E), so Cov(Z) = Cov(z).
    """
    if df <= 2:
        raise ValueError("df must exceed 2 for a finite covariance")
    factor = np.linalg.cholesky(covariance)
    z = rng.standard_normal((n_days, len(covariance))) @ factor.T
    q = rng.chisquare(df, size=n_days)
    return z * np.sqrt((df - 2) / q)[:, None]


def elliptical_panel(
    rng: np.random.Generator,
    n_days: int,
    n_assets: int,
    df: int = config.EXP4_DF,
    market_std: float = 0.01,
) -> np.ndarray:
    """Log price changes with one common factor, heterogeneous volatilities and Student tails.

    The daily mixing variable is shared by all assets, so each day is jointly elliptical.
    """
    loadings = rng.uniform(0.0, 1.5, n_assets)
    idiosyncratic = rng.uniform(0.005, 0.03, n_assets)
    market = market_std * rng.standard_normal(n_days)
    changes = np.outer(market, loadings) + rng.standard_normal((n_days, n_assets)) * idiosyncratic
    q = rng.chisquare(df, size=n_days)
    return changes * np.sqrt((df - 2) / q)[:, None]


def quotation_shift(rng: np.random.Generator, n_days: int, std: float) -> np.ndarray:
    """Log changes q of a synthetic quotation asset against the original quotation."""
    return std * rng.standard_normal(n_days)
