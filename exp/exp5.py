"""Closed-form weights, tangency geometry (Figure 1) and the overlap identity (Propositions 1, 4)."""

from pathlib import Path

import numpy as np
import pandas as pd

from data.generate_synthetic import elliptical_panel, random_spd
from src import config
from src.plots import plot_figure1
from src.verification import overlap_identity, proposition1_errors, tangency_point

RESULTS = Path(config.RESULTS_DIR)


def proposition1_table(rng: np.random.Generator) -> pd.DataFrame:
    """Worst discrepancy per dimension over random positive definite shapes."""
    rows = []
    for dim in config.EXP5_DIMENSIONS:
        errors = pd.DataFrame(
            [
                proposition1_errors(random_spd(rng, dim), rng.standard_normal(dim), rng)
                for _ in range(config.EXP5_DRAWS)
            ]
        )
        worst = errors.max()
        worst["min_excess"] = errors["min_excess"].min()
        rows.append({"dimension": dim, "draws": config.EXP5_DRAWS, **worst})
    return pd.DataFrame(rows)


def figure1_table(prices: np.ndarray) -> pd.DataFrame:
    """Computed against reported tangency points of Figure 1."""
    rows = []
    for name, (matrix, reported) in config.EXP5_FIGURE1_SHAPES.items():
        point = tangency_point(np.asarray(matrix), prices)
        rows.append(
            {"shape": name, "v1": point[0], "v2": point[1],
             "paper_v1": reported[0], "paper_v2": reported[1]}
        )
    return pd.DataFrame(rows)


def overlap_table(rng: np.random.Generator) -> pd.DataFrame:
    """Proposition 4 on synthetic elliptical panels for several intermediate set sizes."""
    prices = elliptical_panel(rng, config.L1, config.EXP5_M)
    rows = []
    for k in config.EXP5_K_VALUES:
        check = overlap_identity(prices, np.arange(k), np.arange(config.N))
        rows.append({"K": k, "N": config.N, "M": config.EXP5_M, **check})
    return pd.DataFrame(rows)


def main() -> None:
    """Write the three verification tables and Figure 1."""
    rng = np.random.default_rng(config.EXP5_SEED)
    prices = np.asarray(config.EXP5_FIGURE1_PRICES)
    RESULTS.mkdir(exist_ok=True)
    tables = {
        "exp5_proposition1.csv": proposition1_table(rng),
        "exp5_figure1.csv": figure1_table(prices),
        "exp5_overlap.csv": overlap_table(rng),
    }
    for name, table in tables.items():
        table.to_csv(RESULTS / name, index=False, float_format="%.6g")
        print(table.to_string(index=False))
    plot_figure1(config.EXP5_FIGURE1_SHAPES, prices, RESULTS / "exp5_figure1.png")


if __name__ == "__main__":
    main()
