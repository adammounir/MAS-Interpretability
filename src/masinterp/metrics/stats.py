"""Cluster bootstrap over questions, and the decision rule of P-007 / P-008."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from masinterp.seeds import derive_seed


def cluster_bootstrap(
    x: np.ndarray, clusters: Sequence[str], n_boot: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Column means of `x` (rows, columns) and their bootstrap draws (n_boot, columns).

    Whole clusters are resampled: every row of a question (one per model rotation) and every
    question that shares its document stay together. Columns stay paired.
    """
    x = np.asarray(x, dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("non-finite values")
    names, idx = np.unique(np.asarray(clusters), return_inverse=True)
    g = len(names)
    sums = np.zeros((g, x.shape[1] + 1))
    np.add.at(sums, idx, np.column_stack([x, np.ones(len(x))]))
    rng = np.random.default_rng(derive_seed(seed, "bootstrap", g, len(x)))
    draws = np.concatenate(
        [rng.multinomial(g, np.full(g, 1 / g), size=min(500, n_boot - k)) @ sums
         for k in range(0, n_boot, 500)]
    )  # fmt: skip
    return x.mean(axis=0), draws[:, :-1] / draws[:, -1:]


def interval(draws: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    a = (1 - level) / 2
    lo, hi = np.quantile(draws, [a, 1 - a])
    return float(lo), float(hi)


def verdict(
    share_ci: Sequence[float], te_ci: Sequence[float], low: float, high: float, over: float
) -> str:
    """Decision on R = mean credit / mean total effect of the source, from its 95% interval."""
    if te_ci[0] <= 0:
        return "not_testable"
    lo, hi = share_ci
    if hi < low:
        return "under_credited"
    if lo > over:
        return "over_credited"
    if lo > high:
        return "credited"
    if lo >= low and hi <= high:
        return "partly_credited"
    return "inconclusive"
