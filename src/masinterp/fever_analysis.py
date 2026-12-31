"""Analysis of P-018 (docs/decisions.md): H3 on the arms of the debate, H1 and H2 on the split
debate.

A row is a (claim, rotation). Intervals: bootstrap over the pages of the claims, rotations kept
together.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from masinterp.fever import (
    AGENTS,
    HOLDERS,
    LABELS,
    LAST,
    SOURCES,
    UNITS,
    Claim,
    Debates,
    decide,
    evidence_unit,
)
from masinterp.metrics.stats import cluster_bootstrap, interval, verdict
from masinterp.seeds import derive_seed

CONDITIONS = ("split", "shared", "nobody")
METHODS = ("frozen", "fit", "composed", "judge")
CREDITS = ("frozen", "fit", "composed")  # same unit as the total effect
N_CONSISTENCY = 9  # as many answers as a debate of three agents and three rounds
EVIDENCE = tuple(map(evidence_unit, HOLDERS))


def ranks(x: np.ndarray) -> np.ndarray:
    """Ranks, ties averaged."""
    _, inv, count = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(count) - (count - 1) / 2)[inv]


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """0 if one side is constant: a score that says nothing orders nothing."""
    a, b = ranks(x) - ranks(x).mean(), ranks(y) - ranks(y).mean()
    d = np.sqrt((a**2).sum() * (b**2).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


# ---------------------------------------------------------------- H3


def behaviour(claims: Sequence[Claim], debates: Debates, seed: int) -> dict[str, np.ndarray]:
    gold = np.array([LABELS.index(c.label) for c in claims])
    out: dict[str, np.ndarray] = {}

    def right(world: str, t: int, weighted: bool = True) -> np.ndarray:
        pairs = zip(debates[world], gold, strict=True)
        return np.array([decide(d[t], weighted) == g for d, g in pairs], dtype=float)

    for c in CONDITIONS:
        full, own = f"{c}.all", f"{c}.own"
        alone = np.array(
            [
                [d[0][i].label == g for i in AGENTS]
                for d, g in zip(debates[full], gold, strict=True)
            ],
            dtype=float,
        )
        out[f"{c}.single"] = alone.mean(1)
        for i in AGENTS:
            out[f"{c}.agent{i}"] = alone[:, i - 1]
        out[f"{c}.vote0"], out[f"{c}.final"] = right(full, 0), right(full, LAST)
        out[f"{c}.own"] = right(own, LAST)
        out[f"{c}.final_majority"] = right(full, LAST, weighted=False)
        out[f"{c}.voting"] = out[f"{c}.vote0"] - out[f"{c}.single"]
        out[f"{c}.exchange"] = out[f"{c}.final"] - out[f"{c}.own"]  # against asking again
        out[f"{c}.exchange_raw"] = out[f"{c}.final"] - out[f"{c}.vote0"]
        out[f"{c}.gain"] = out[f"{c}.final"] - out[f"{c}.single"]
        out[f"{c}.exchange_minus_voting"] = out[f"{c}.exchange"] - out[f"{c}.voting"]
        # self-consistency: the label comes first, so its distribution is known exactly
        rng = np.random.default_rng(derive_seed(seed, "self-consistency", c))
        ok = np.zeros(len(claims))
        for k, d in enumerate(debates[full]):
            for i in AGENTS:
                p = np.array(d[0][i].p)
                draws = rng.multinomial(N_CONSISTENCY, p / p.sum(), size=200)
                ok[k] += np.mean(np.argmax(draws + 1e-6 * p, axis=1) == gold[k]) / len(AGENTS)
        out[f"{c}.self_consistency"] = ok
        out[f"{c}.final_minus_consistency"] = out[f"{c}.final"] - ok
        for name in (full, own, *(("split.stance",) if c == "split" else ())):
            a0 = np.array([[d[0][i].label == g for i in AGENTS]
                           for d, g in zip(debates[name], gold, strict=True)])  # fmt: skip
            a2 = np.array([[d[LAST][i].label == g for i in AGENTS]
                           for d, g in zip(debates[name], gold, strict=True)])  # fmt: skip
            out[f"{name}.corrected"] = (~a0 & a2).mean(1)
            out[f"{name}.broken"] = (a0 & ~a2).mean(1)
    out["split.by_stance"] = right("split.stance", LAST) - out["split.own"]  # conformity
    out["split.by_reason"] = out["split.final"] - right(
        "split.stance", LAST
    )  # persuasion, transfer
    out["truncated"] = np.array(
        [np.mean([o.truncated for w in debates.values() for r in w[k] for o in r.values()])
         for k in range(len(claims))]
    )  # fmt: skip
    return out


def h3(ci: Mapping[str, Sequence[float]]) -> dict[str, str]:
    """Rule fixed before the runs: each part *holds*, *fails* or is *unclear*. The third part (the
    exchange is mostly indirect) needs the re-runs: `scripts/analyze_fever.py`."""

    def sign(x: Sequence[float]) -> int:
        return 1 if x[0] > 0 else -1 if x[1] < 0 else 0

    out = {}
    for c in ("shared", "nobody"):
        d = sign(ci[f"{c}.exchange_minus_voting"])
        ok = d < 0 and sign(ci[f"{c}.voting"]) > 0
        out[f"{c}: mostly voting"] = "holds" if ok else "fails" if d > 0 else "unclear"
    d, e = sign(ci["split.exchange_minus_voting"]), sign(ci["split.exchange"])
    out["split: mostly exchange"] = "holds" if d > 0 and e > 0 else "fails" if d < 0 else "unclear"
    return out


# ---------------------------------------------------------------- H1, H2


def influence(rows: Sequence[Mapping[str, Mapping[str, float]]]) -> dict[str, np.ndarray]:
    """Columns per claim. `src`: the 8 units that can act through other agents (the two private
    sentences and round 0); the units of round 1 have no indirect effect."""
    groups = {"evidence": EVIDENCE, "round0": SOURCES[len(EVIDENCE) :], "src": SOURCES}
    out: dict[str, list[float]] = {}

    def add(name: str, x: float) -> None:
        out.setdefault(name, []).append(x)

    for r in rows:
        for g, units in groups.items():
            te = np.array([r["te"][u] for u in units])
            add(f"{g}.te", te.sum())
            for m in CREDITS:
                x = np.array([r[m][u] for u in units])
                add(f"{g}.{m}", x.sum())
                add(f"{g}.{m}.error", x.sum() - te.sum())
                add(f"{g}.{m}.abs_error", np.abs(x - te).mean())
        te = np.array([r["te"][u] for u in SOURCES])
        for m in METHODS:
            add(f"rank.{m}", spearman(np.array([r[m][u] for u in SOURCES]), te))
        for m in (
            *CREDITS,
            "te",
        ):  # origin share: part of the positive credit given to the evidence
            pos = {u: max(r[m][u], 0.0) for u in UNITS}
            add(f"origin.{m}.evidence", sum(pos[u] for u in EVIDENCE))
            add(f"origin.{m}.all", sum(pos.values()))
    cols = {k: np.array(v) for k, v in out.items()}
    for m in ("frozen", "fit", "judge"):
        cols[f"rank.composed_minus_{m}"] = cols["rank.composed"] - cols[f"rank.{m}"]
    for g in groups:
        cols[f"{g}.abs_gain"] = cols[f"{g}.composed.abs_error"] - cols[f"{g}.frozen.abs_error"]
    return cols


def influence_ratios() -> dict[str, tuple[str, str]]:
    out = {}
    for g in ("evidence", "round0", "src"):
        for m in CREDITS:
            out[f"R.{g}.{m}"] = (f"{g}.{m}", f"{g}.te")
            out[f"error.{g}.{m}"] = (f"{g}.{m}.error", f"{g}.te")
    for m in (*CREDITS, "te"):
        out[f"origin.{m}"] = (f"origin.{m}.evidence", f"origin.{m}.all")
    return out


def h1_h2(
    means: Mapping[str, Mapping[str, Any]], ratio: Mapping[str, Mapping[str, Any]],
    rule: Mapping[str, float], cost_ratio: float | None,
) -> dict[str, Any]:  # fmt: skip
    """H1: verdict of P-007 on R, the frozen share of the total effect. H2: all four conditions."""
    out: dict[str, Any] = {
        f"H1.{g}": verdict(ratio[f"R.{g}.frozen"]["ci95"], means[f"{g}.te"]["ci95"],
                           rule["low"], rule["high"], rule["over"])
        for g in ("evidence", "round0")
    }  # fmt: skip
    m = rule["margin"]
    err = {g: ratio[f"error.{g}.composed"]["ci95"] for g in ("evidence", "round0")}
    cond = {f"mean error within the margin, {g}": -m < e[0] and e[1] < m for g, e in err.items()}
    cond["orders the units better than the frozen credit"] = (
        means["rank.composed_minus_frozen"]["ci95"][0] > 0
    )
    cond["costs less than the re-run"] = cost_ratio is not None and cost_ratio < 1
    out["H2.conditions"] = cond
    testable = all(means[f"{g}.te"]["ci95"][0] > 0 for g in ("evidence", "round0"))
    out["H2"] = "supported" if testable and all(cond.values()) else (
        "not supported" if testable else "not testable")  # fmt: skip
    return out


def summarize(
    parts: Sequence[tuple[Sequence[str], Mapping[str, np.ndarray]]],
    ratios: Mapping[str, tuple[str, str]], n_boot: int, seed: int,
) -> dict[str, Any]:  # fmt: skip
    """`parts`: one (clusters, columns) per rotation, same claims in each."""
    names = list(parts[0][1])
    x = np.concatenate([np.column_stack([cols[k] for k in names]) for _, cols in parts])
    clusters = [c for cl, _ in parts for c in cl]
    est, draws = cluster_bootstrap(x, clusters, n_boot, seed)
    col = {k: i for i, k in enumerate(names)}
    with np.errstate(divide="ignore", invalid="ignore"):
        return {
            "rows": len(x), "clusters": len(set(clusters)),
            "means": {k: {"mean": float(est[i]), "ci95": interval(draws[:, i])}
                      for k, i in col.items()},
            "ratios": {k: {"ratio": float(est[col[a]] / est[col[b]]),
                           "ci95": interval(draws[:, col[a]] / draws[:, col[b]])}
                       for k, (a, b) in ratios.items()},
        }  # fmt: skip
