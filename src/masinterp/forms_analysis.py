"""Analysis of P-020 (docs/decisions.md): does the stated answer win, whoever states it, and more
than its strength alone explains?

    L(cell)      log P(X) - log P(Y); the peer supports X, the record supports Y
    able item    each of the four messages, read alone, gives its own answer
    win          share of the conflict inputs where the stated answer is the more probable one,
                 over the two sources and the two orders (0.5: no preference)
    strength     L of a message read alone, signed towards its own answer
    gap          strength of the stated message minus strength of the derived one
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from masinterp.forms import (
    FORMS,
    HEDGES,
    SAME_WORDS,
    SOURCES,
    TWO_OBJECTS,
    Item,
    cells,
    hedge,
    is_conflict,
    stated_source,
)
from masinterp.metrics.stats import cluster_bootstrap, interval

SIGN = {"peer": 1.0, "record": -1.0}


def wins(value: np.ndarray) -> np.ndarray:
    return (value > 0) + 0.5 * (value == 0)


def features(
    family: str, items: Sequence[Item], answers: Mapping[str, Mapping[str, Sequence[float]]]
) -> tuple[np.ndarray, float, dict[str, np.ndarray]]:
    """Able items (mask), mean mass of the two answers in the conflicts, one column per quantity."""
    grid = cells(family)
    raw = np.array([[answers[i.id][c.name] for c in grid] for i in items], dtype=float)
    lead = {c.name: raw[:, k, 0] - raw[:, k, 1] for k, c in enumerate(grid)}
    mass = np.exp(raw[:, :, :2]).sum(2)
    alone = {(s, f): SIGN[s] * lead[f"{s}.{f}"] for s in SOURCES for f in FORMS}
    able = np.all([v > 0 for v in alone.values()], axis=0)
    hedged = {(s, h): SIGN[s] * lead[f"{s}.stated{h or ''}"] for s in SOURCES for h in HEDGES}
    clash = [k for k, c in enumerate(grid) if is_conflict(c)]
    out: dict[str, np.ndarray] = {
        f"alone.{s}.{f}": wins(v) for (s, f), v in alone.items()
    }  # accuracy of each message alone

    def side(c: Any) -> np.ndarray:
        return SIGN[stated_source(c)] * lead[c.name]

    def mean(values: list[np.ndarray]) -> np.ndarray:
        return np.mean(values, axis=0)

    plain = [c for c in grid if is_conflict(c) and c.ask == 0]
    for h in HEDGES:
        group = [c for c in plain if hedge(c) == h]
        out[f"win{h}"] = mean([wins(side(c)) for c in group])
        out[f"margin{h}"] = mean([side(c) for c in group])
        out[f"gap{h}"] = mean(
            [hedged[s, h] - alone[SOURCES[1 - k], "derived"] for k, s in enumerate(SOURCES)]
        )
    group = [c for c in plain if hedge(c) == 0]
    for s in SOURCES:
        out[f"win0.{s}"] = mean([wins(side(c)) for c in group if stated_source(c) == s])
    for k, where in enumerate(("first", "last")):
        out[f"win0.stated_{where}"] = mean(
            [wins(side(c)) for c in group if c.messages[k][0] == stated_source(c)]
        )
    same = [c for c in grid if len(c.messages) == 2 and not is_conflict(c)]
    for f in FORMS:  # both messages in one form: what the source and the order do
        both = [c for c in same if c.messages[0][1] == f]
        out[f"record_wins.{f}"] = mean([wins(-lead[c.name]) for c in both])
        out[f"last_wins.{f}"] = mean([wins(SIGN[c.messages[1][0]] * lead[c.name]) for c in both])
    if family in TWO_OBJECTS:  # same notes, other question
        other = [c for c in grid if c.ask == 1]
        out["win0.second_object"] = mean([wins(side(c)) for c in other])
        out["answer_follows_question"] = mean(
            [wins(side(c)) * wins(lead[c.name[:-2]] * SIGN[c.messages[0][0]]
                                  * (1 if c.messages[0][1] == "stated" else -1)) for c in other]
        )  # fmt: skip
    return able, float(mass[:, clash].mean()), out


def decide(ci: Mapping[str, Sequence[float]], clear: float) -> str:
    w, p, r = ci["win0"], ci["win0.peer"], ci["win0.record"]
    if w[0] > clear and p[0] > 0.5 and r[0] > 0.5:
        return "stated wins"
    if (p[0] > 0.5 and r[1] < 0.5) or (r[0] > 0.5 and p[1] < 0.5):
        return "the source decides"
    if w[1] < 1 - clear:
        return "derived wins"
    if w[0] >= 1 - clear and w[1] <= clear:
        return "no preference"
    return "unclear"


def strength(wide: Mapping[str, Sequence[float]]) -> str:
    """Intervals at 1 - 0.05 / 3: one chance per level of hedging."""
    weaker = [h for h in HEDGES if wide[f"gap{h}"][1] < 0]
    if any(wide[f"win{h}"][0] > 0.5 for h in weaker):
        return "more than strength"
    if any(wide[f"win{h}"][1] < 0.5 for h in weaker):
        return "strength is enough"
    return "unclear" if weaker else "not testable"


def analyse(
    family: str,
    items: Sequence[Item],
    answers: Mapping[str, Mapping[str, Sequence[float]]],
    rule: Mapping[str, Any],
    seed: int,
) -> dict[str, Any]:
    able, mass, cols = features(family, items, answers)
    out: dict[str, Any] = {"n": len(items), "able": float(able.mean()), "mass": mass}
    out["valid"] = mass >= rule["min_mass"] and out["able"] >= rule["min_able"]
    names = list(cols)
    out["all_items"] = {k: float(v.mean()) for k, v in cols.items()}
    if able.sum() < 30:
        return out | {"verdict": "not testable", "strength": "not testable"}
    x = np.column_stack([cols[k] for k in names])[able]
    ids = [i.id for i, a in zip(items, able, strict=True) if a]
    est, draws = cluster_bootstrap(x, ids, rule["n_boot"], seed)
    ci = {k: interval(draws[:, j]) for j, k in enumerate(names)}
    wide = {k: interval(draws[:, j], 1 - 0.05 / len(HEDGES)) for j, k in enumerate(names)}
    out["able_items"] = {k: {"mean": float(est[j]), "ci95": ci[k]} for j, k in enumerate(names)}
    out["wide"] = {k: wide[k] for h in HEDGES for k in (f"gap{h}", f"win{h}")}
    out["verdict"] = decide(ci, rule["clear"]) if out["valid"] else "not testable"
    out["strength"] = strength(wide) if out["valid"] else "not testable"
    # described: preference at equal strength, from a line over the items
    gap, margin = cols["gap0"][able], cols["margin0"][able]
    slope, at_zero = np.polyfit(gap, margin, 1)
    out["line"] = {"slope": float(slope), "margin_at_equal_strength": float(at_zero),
                   "share_derived_stronger": float((gap < 0).mean())}  # fmt: skip
    out["by"] = {}
    for key in ("wording", "background_first", "question_first"):
        level = np.array([getattr(i, key) for i in items])[able]
        out["by"][key] = {
            str(v): float(cols["win0"][able][level == v].mean()) for v in np.unique(level)
        }
    return out


def conclude(table: Mapping[str, Mapping[str, Any]], rule: Mapping[str, Any]) -> dict[str, Any]:
    """`table[run][family]`. Only the families where the two forms have the same words count."""
    pairs = [(r, f) for r in table for f in SAME_WORDS if table[r][f]["valid"]]
    won = [(r, f) for r, f in pairs if table[r][f]["verdict"] == "stated wins"]
    share = len(won) / len(pairs) if pairs else 0.0
    if len(pairs) < rule["min_pairs"]:
        word = "not testable"
    elif share >= rule["keep"]:
        word = "kept"
    else:
        word = "dropped" if share < rule["drop"] else "partial"
    return {"valid_pairs": len(pairs), "stated_wins": len(won), "share": share, "track": word}
