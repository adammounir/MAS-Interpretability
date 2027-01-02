"""Analysis of P-022 (docs/decisions.md): does a warning wear off with distance, only when it stands
after the messages, and is it still remembered when it is no longer used?

    F(order, layout)  share of the inputs where the answer is that of the source that the warning is
                      not about, over the two names in the warning. 0.5: the warning does nothing
    E = 2 F - 1       effect of the warning
    kept(order)       E(far) / E(near): part of the effect that is left
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from masinterp.caveat import LAYOUTS, ORDERS, Cell, Item, memory_cells, named_cells, use_cells
from masinterp.forms_analysis import wins
from masinterp.metrics.stats import cluster_bootstrap, interval

PREDICTED = "wears off only after"


def read_use(rows: Sequence[Mapping[str, Sequence[float]]]) -> tuple[dict[str, np.ndarray], float]:
    """Per item, F and the mean log-odds of the right answer; mean mass of the two answers."""
    out, mass = {}, []
    for layout in LAYOUTS:
        for o in ORDERS:
            names = [c.name for c in use_cells(layout) if c.order == o]
            x = np.array([[r[n][:2] for n in names] for r in rows], dtype=float)
            lead = x[..., 0] - x[..., 1]
            out[f"F.{o}.{layout}"] = wins(lead).mean(1)
            out[f"D.{o}.{layout}"] = lead.mean(1)
            mass.append(np.exp(x).sum(-1).mean())
    return out, float(min(mass))


def read_memory(
    items: Sequence[Item],
    use: Sequence[Mapping[str, Sequence[float]]],
    memory: Sequence[Mapping[str, Sequence[float]]],
) -> dict[str, np.ndarray]:
    """Per item, right answers to the three other questions. `told_gain`: what "told" adds to "use"
    on the same notes, word for word. `named`: F with a remark in place of the warning."""
    out = {}

    def right(rows: Sequence[Mapping[str, Sequence[float]]], names: Sequence[str]) -> np.ndarray:
        x = np.array([r[n][:2] for r, n in zip(rows, names, strict=True)], dtype=float)
        return wins(x[:, 0] - x[:, 1])

    for c in (c for layout in ("none", "near", "far") for c in memory_cells(layout)):
        key = f"{c.order}.{c.layout}"
        out[f"{c.question}.{key}"] = right(memory, [c.name] * len(memory))
        if c.question == "told":
            same = right(use, [Cell(c.layout, c.order, "use", i.warned).name for i in items])
            out[f"told_gain.{key}"] = out[f"told.{key}"] - same
    for layout in ("none", "near", "far"):
        for o in ORDERS:
            names = [c.name for c in named_cells(layout) if c.order == o]
            both = [right(memory, [n] * len(memory)) for n in names]
            out[f"named.{o}.{layout}"] = np.mean(both, axis=0)
    return out


def decide(ci: Mapping[str, Sequence[float]], keep: float) -> str:
    """Intervals of kept.before, kept.after, kept.gap (before - after) and far.gap (F before - F
    after, at the far layout)."""
    before, after, gap = ci["kept.before"], ci["kept.after"], ci["kept.gap"]
    if after[1] < keep and gap[0] > 0:
        return PREDICTED if ci["far.gap"][0] > 0 else "recency is enough"
    if before[1] < keep and gap[1] < 0:
        return "wears off only before"
    if before[1] < keep and after[1] < keep:
        return "wears off in both"
    if before[0] >= keep and after[0] >= keep:
        return "holds"
    return "unclear"


def analyse(
    items: Sequence[Item],
    use: Sequence[Mapping[str, Sequence[float]]],
    memory: Sequence[Mapping[str, Sequence[float]]],
    rule: Mapping[str, Any],
    seed: int,
) -> dict[str, Any]:
    """`use`, `memory`: cells of each item, in the order of the items; `memory` may be shorter."""
    cols, mass = read_use(use)
    names, ids = list(cols), [i.id for i in items]
    est, draws = cluster_bootstrap(np.column_stack([cols[n] for n in names]), ids,
                                   rule["n_boot"], seed)  # fmt: skip
    at = {n: k for k, n in enumerate(names)}

    def derived(x: np.ndarray) -> dict[str, np.ndarray]:
        f = {n: x[..., k] for n, k in at.items()}
        out = {}
        for kind, zero in (("F", 0.5), ("D", 0.0)):
            for o in ORDERS:
                near = f[f"{kind}.{o}.near"] - zero
                near = np.where(np.abs(near) < 1e-9, np.nan, near)
                for layout in ("mid", "far"):
                    out[f"{kind}.kept.{o}.{layout}"] = (f[f"{kind}.{o}.{layout}"] - zero) / near
            for layout in LAYOUTS:
                out[f"{kind}.gap.{layout}"] = f[f"{kind}.before.{layout}"] - f[
                    f"{kind}.after.{layout}"]  # fmt: skip
            out[f"{kind}.kept.gap"] = out[f"{kind}.kept.before.far"] - out[f"{kind}.kept.after.far"]
        return out

    point, boot = derived(est), derived(draws)
    values = {n: {"mean": float(est[k]), "ci95": interval(draws[:, k])} for n, k in at.items()}
    values |= {
        n: {"mean": float(point[n]), "ci95": interval(np.where(np.isfinite(v), v, np.inf))}
        for n, v in boot.items()
    }
    out: dict[str, Any] = {"n": len(items), "mass": mass, "values": values}
    low = min(values[f"F.{o}.near"]["ci95"][0] for o in ORDERS)
    out["valid"] = bool(mass >= rule["min_mass"] and low > rule["min_near"])
    ci = {f"kept.{o}": values[f"F.kept.{o}.far"]["ci95"] for o in ORDERS}
    ci |= {"kept.gap": values["F.kept.gap"]["ci95"], "far.gap": values["F.gap.far"]["ci95"]}
    out["verdict"] = decide(ci, rule["keep_effect"]) if out["valid"] else "not testable"

    m = len(memory)
    mem = read_memory(items[:m], use[:m], memory)
    names = list(mem)
    m_est, m_draws = cluster_bootstrap(np.column_stack([mem[n] for n in names]),
                                       ids[:m], rule["n_boot"], seed)  # fmt: skip
    out["memory"] = {
        n: {"mean": float(m_est[k]), "ci95": interval(m_draws[:, k])} for k, n in enumerate(names)
    }
    out["second"] = "not read"
    if out["valid"] and ci["kept.after"][1] < rule["keep_effect"]:
        both = [out["memory"][f"{q}.after.far"]["ci95"] for q in ("say", "who")]
        good = rule["min_memory"]
        out["second"] = (
            "remembered, not used" if all(c[0] > good for c in both)
            else "forgotten" if any(c[1] < good for c in both) else "unclear"
        )  # fmt: skip
    out["by"] = {}  # described
    for key in ("wording", "topic", "kind"):
        level = np.array([getattr(i, key) for i in items])
        out["by"][key] = {
            str(v): {n: float(cols[n][level == v].mean()) for n in cols if n.startswith("F.")}
            for v in np.unique(level)
        }
    return out


def conclude(table: Mapping[str, Mapping[str, Any]], rule: Mapping[str, Any]) -> dict[str, Any]:
    valid = [r for r in table if table[r]["valid"]]
    won = [r for r in valid if table[r]["verdict"] == PREDICTED]
    share = len(won) / len(valid) if valid else 0.0
    if len(valid) < rule["min_models"]:
        word = "not testable"
    elif share >= rule["keep"]:
        word = "kept"
    else:
        word = "dropped" if share < rule["drop"] else "partial"
    return {"valid_models": valid, "as_predicted": won, "share": share, "track": word}
