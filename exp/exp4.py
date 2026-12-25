"""Simulated multivariate Student-t market: RMSE of c_hat_MLV against the oracle (Appendix E)."""

import time
from pathlib import Path

from src import config
from src.plots import plot_rmse
from src.simulation import run_simulation, summarize

RESULTS = Path(config.RESULTS_DIR)


def main() -> None:
    """Run all trials, save the summary table and Figure 4."""
    start = time.time()
    results = run_simulation()
    summary = summarize(results)
    RESULTS.mkdir(exist_ok=True)
    summary.to_csv(RESULTS / "exp4_rmse.csv", float_format="%.4f")
    plot_rmse(summary, RESULTS / "exp4_figure4.png")
    print(summary.round(3).to_string())
    print(f"trials per size: {config.EXP4_TRIALS}; elapsed {time.time() - start:.1f} s")


if __name__ == "__main__":
    main()
