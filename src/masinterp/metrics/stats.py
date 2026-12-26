"""Bootstrap over questions, stratified by dataset, for means and ratios of means."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from masinterp.seeds import derive_seed


def stratified_means(
    data: Mapping[str, np.ndarray], n_boot: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Mean of each column, first over the questions of a dataset, then equally over datasets.

    `data[dataset]` has shape (questions, columns). Returns the estimate (columns,) and
    the draws (n_boot, columns); questions are resampled within each dataset, columns stay paired.
    """
    est, draws = 0.0, 0.0
    for name, x in sorted(data.items()):
        x = np.asarray(x, dtype=float)
        if not np.isfinite(x).all():
            raise ValueError(f"{name}: non-finite values")
        rng = np.random.default_rng(derive_seed(seed, "bootstrap", name))
        n = len(x)
        d = np.stack([rng.multinomial(n, np.full(n, 1 / n)) @ x / n for _ in range(n_boot)])
        est = est + x.mean(axis=0) / len(data)
        draws = draws + d / len(data)
    return est, draws


def interval(draws: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    a = (1 - level) / 2
    lo, hi = np.quantile(draws, [a, 1 - a])
    return float(lo), float(hi)


def verdict(ci: Sequence[float], low: float, high: float) -> str:
    """Three-way decision on a recovered share: below `low`, above `high`, or neither."""
    if ci[1] < low:
        return "supported"
    if ci[0] > high:
        return "rejected"
    return "inconclusive_or_partial"
