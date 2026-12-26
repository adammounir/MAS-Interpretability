"""Single-model attribution from the values of all subsets of the messages read by one agent.

The final agent reads at most three messages, so every subset is evaluated and scores are exact:
no sampling noise, no surrogate-fit error. All methods here only change the final agent's input; no
other output is regenerated (frozen deletion, `docs/method.md` §7.2). Positive: supports the target.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import combinations
from math import factorial

import numpy as np

Subset = frozenset[str]
Values = Mapping[Subset, np.ndarray]


def all_subsets(units: Sequence[str]) -> list[Subset]:
    return [frozenset(c) for k in range(len(units) + 1) for c in combinations(units, k)]


def leave_one_out(values: Values, units: Sequence[str]) -> dict[str, np.ndarray]:
    """v(all) - v(all without u): the direct effect DE(u) of §7.2."""
    full = frozenset(units)
    return {u: values[full] - values[full - {u}] for u in units}


def _weighted_marginals(
    values: Values, units: Sequence[str], weights: Sequence[float]
) -> dict[str, np.ndarray]:
    out = {}
    for u in units:
        rest = [s for s in all_subsets(units) if u not in s]
        out[u] = sum(weights[len(s)] * (values[s | {u}] - values[s]) for s in rest)
    return out


def shapley(values: Values, units: Sequence[str]) -> dict[str, np.ndarray]:
    """Exact Shapley value of each message."""
    n = len(units)
    w = [factorial(k) * factorial(n - k - 1) / factorial(n) for k in range(n)]
    return _weighted_marginals(values, units, w)


def linear_surrogate(values: Values, units: Sequence[str]) -> dict[str, np.ndarray]:
    """Coefficients of the least-squares linear fit over all subsets (equal weights).

    This is what ContextCite estimates without its sparsity penalty when subsets are drawn uniformly
    and all are seen; on the full factorial design it equals the Banzhaf value.
    """
    n = len(units)
    return _weighted_marginals(values, units, [1 / 2 ** (n - 1)] * n)


METHODS = {"loo": leave_one_out, "shapley": shapley, "linear": linear_surrogate}
