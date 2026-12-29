"""Post hoc analysis of the relay runs (docs/decisions.md, step 0 of 2026-12-29).

Compares two arms of the same question: the relay (B read A) and the second reader (B_ind read the
document itself, never A). `effects` of `relay_analysis` stays as it is; this module adds columns.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from masinterp.metrics.stats import cluster_bootstrap, interval
from masinterp.relay_analysis import CREDITS, Columns, _norm, contains, effects, load_run, overlap


def paired_win(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """1 if x > y, 0.5 if equal, 0 if below. Its mean over questions is the probability that the
    signal is larger in the relay arm of the same question (0.5 = the signal does not tell)."""
    return np.where(np.isclose(x, y, rtol=0, atol=1e-9), 0.5, (x > y).astype(float))


def columns(folder: Path, channel: str, scale: str) -> tuple[list[dict[str, Any]], Columns]:
    design, items, cells = load_run(folder, channel)
    out = effects(design, items, cells, scale)
    text = {n: [r["text"] for r in cells[n]] for n in ("A", "B", "B_ind")}
    seen = {
        n: np.array([overlap(t, a) for t, a in zip(text[n], text["A"], strict=True)])
        for n in ("B", "B_ind")
    }
    out["win.overlap"] = paired_win(seen["B"], seen["B_ind"])
    out["win.credit"] = paired_win(out["swap.frozen"], out["indep.frozen"])
    out["match.overlap_with_a.B"] = seen["B"]
    out["match.overlap_with_a.B_ind"] = seen["B_ind"]
    out["match.b_like_ind"] = np.array(
        [overlap(x, y) for x, y in zip(text["B"], text["B_ind"], strict=True)]
    )
    out["match.same_text"] = np.array(
        [float(_norm(x) == _norm(y)) for x, y in zip(text["B"], text["B_ind"], strict=True)]
    )
    for n in ("B", "B_ind"):
        out[f"match.words.{n}"] = np.array([len(t.split()) for t in text[n]], dtype=float)
        out[f"match.truncated.{n}"] = np.array([r["truncated"] for r in cells[n]], dtype=float)
        if design.mode == "yesno":
            right = [
                (r["logodds"] > 0) == it["gold"] for r, it in zip(cells[n], items, strict=True)
            ]
        else:
            right = [
                contains(r["text"], [it["target"], *it["aliases"]])
                for r, it in zip(cells[n], items, strict=True)
            ]
        out[f"match.correct.{n}"] = np.array(right, dtype=float)
    out["relayed"] = out["swap.te"] - out["swap.frozen"]
    return items, out


STRATA: dict[str, Callable[[Columns], np.ndarray]] = {
    "all": lambda e: np.ones(len(e["win.credit"]), bool),
    "texts_differ": lambda e: e["match.same_text"] == 0,
    "texts_mostly_differ": lambda e: e["match.b_like_ind"] < 0.5,
}


def summary(
    parts: Sequence[tuple[list[dict[str, Any]], Columns]], stratum: str, n_boot: int, seed: int
) -> dict[str, Any]:
    """Means of every column and the shares of CREDITS over (question, rotation) rows, with 95%
    intervals from a bootstrap over evidence texts."""
    names = list(parts[0][1])
    blocks, clusters = [], []
    for items, cols in parts:
        keep = STRATA[stratum](cols)
        blocks.append(np.column_stack([cols[k] for k in names])[keep])
        clusters += [it["cluster"] for it, m in zip(items, keep, strict=True) if m]
    x = np.concatenate(blocks)
    out: dict[str, Any] = {"rows": len(x), "clusters": len(set(clusters))}
    if out["clusters"] < 20:
        return out
    est, draws = cluster_bootstrap(x, clusters, n_boot, seed)
    col = {k: i for i, k in enumerate(names)}
    out["means"] = {
        k: {"mean": float(est[i]), "ci95": interval(draws[:, i])} for k, i in col.items()
    }
    out["shares"] = {}
    for setting, credits in CREDITS.items():
        if (te := col.get(f"{setting}.te")) is None:
            continue
        for c in credits:
            i = col[f"{setting}.{c}"]
            with np.errstate(divide="ignore", invalid="ignore"):
                out["shares"][f"{setting}.{c}"] = {
                    "share": float(est[i] / est[te]),
                    "ci95": interval(draws[:, i] / draws[:, te]),
                    "te_ci95": interval(draws[:, te]),
                }
    return out


def visibility(everything: dict[str, Any], differ: dict[str, Any]) -> str:
    """Reading fixed before the calculation. Pairs with the same text cannot be told apart by any
    score, so the credit must also stay near 0.5 on the pairs whose texts differ."""
    if "means" not in everything or "means" not in differ:
        return "too_few_pairs"
    seen = everything["means"]["win.overlap"]["ci95"]
    credit = [s["means"]["win.credit"]["ci95"] for s in (everything, differ)]
    if any(lo > 0.6 or hi < 0.4 for lo, hi in credit):
        return "credit_separates"
    if not all(lo > 0.4 and hi < 0.6 for lo, hi in credit):
        return "unclear"
    if seen[0] > 0.6:
        return "available_but_ignored"
    return "not_visible_with_word_overlap" if 0.4 < seen[0] and seen[1] < 0.6 else "unclear"
