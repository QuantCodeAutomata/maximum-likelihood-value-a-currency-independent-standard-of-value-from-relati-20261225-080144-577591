"""Static figures (matplotlib)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.verification import quadratic_form, tangency_point


def plot_figure1(shapes: dict, prices: np.ndarray, path: Path) -> None:
    """Figure 1: the smallest contour of each shape H touching the line v1 - v2 = p1 - p2."""
    figure, axes = plt.subplots(1, len(shapes), figsize=(4 * len(shapes), 4), sharex=True, sharey=True)
    v1, v2 = np.meshgrid(np.linspace(-3.5, 4.5, 500), np.linspace(-3.5, 3.0, 500))
    grid = np.stack([v1, v2], axis=-1)
    line = np.linspace(-1.0, 4.0, 2)
    difference = prices[0] - prices[1]
    for axis, (name, (matrix, _)) in zip(axes, shapes.items()):
        shape = np.asarray(matrix, dtype=float)
        point = tangency_point(shape, prices)
        level = quadratic_form(float(point[0] - prices[0]), shape, prices)
        values = np.einsum("...i,ij,...j->...", grid, np.linalg.inv(shape), grid)
        axis.contour(v1, v2, values, levels=[0.4 * level, level], colors=["0.7", "C0"])
        axis.plot(line, line - difference, color="k", label=f"v1 - v2 = {difference:g}")
        axis.plot(*point, "o", color="C3", label=f"({point[0]:.2f}, {point[1]:.2f})")
        axis.set(title=name, xlabel="v1", ylabel="v2", aspect="equal")
        axis.legend(loc="upper left", fontsize=8)
    figure.suptitle("Smallest ellipsoid of each shape meeting the feasible line")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_rmse(summary: pd.DataFrame, path: Path) -> None:
    """Figure 4: median RMSE with 10th-90th percentile bars against the oracle benchmark."""
    sizes = summary.index.to_numpy()
    median = summary["mlv_median_bp"].to_numpy()
    bars = np.vstack([median - summary["mlv_p10_bp"], summary["mlv_p90_bp"] - median])
    figure, axis = plt.subplots(figsize=(7, 4.5))
    axis.errorbar(sizes, median, yerr=bars, fmt="o-", capsize=4, label="MLV (median, 10-90%)")
    axis.plot(sizes, summary["oracle_population_bp"], "k--", label="known-covariance benchmark")
    axis.plot(sizes, summary["paper_mlv_bp"], "x", color="C3", label="paper's MLV median")
    axis.set_xscale("log", base=2)
    axis.set_xticks(sizes, [str(n) for n in sizes])
    axis.set(xlabel="final-step size N", ylabel="RMSE of c_hat - c (basis points)",
             title="Error of the MLV quotation-currency change in a simulated market")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_levels(levels: pd.DataFrame, title: str, ylabel: str, path: Path) -> None:
    """Line chart of index levels by date."""
    figure, axis = plt.subplots(figsize=(10, 4.5))
    for column in levels.columns:
        axis.plot(levels.index, levels[column], label=column, linewidth=0.9)
    axis.set(title=title, xlabel="date", ylabel=ylabel)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_unit_medians(table: pd.DataFrame, title: str, path: Path) -> None:
    """Grouped bars: median Kendall tau-b per unit, replication next to the paper."""
    positions = np.arange(len(table.index))
    width = 0.8 / len(table.columns)
    figure, axis = plt.subplots(figsize=(8, 4.5))
    for i, column in enumerate(table.columns):
        axis.bar(positions + (i - (len(table.columns) - 1) / 2) * width, table[column], width, label=column)
    axis.set_xticks(positions, table.index)
    axis.axhline(0.0, color="k", linewidth=0.6)
    axis.set(title=title, xlabel="unit of quotation", ylabel="median Kendall tau-b")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
