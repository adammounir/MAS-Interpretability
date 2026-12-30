"""Analysis of P-016 (docs/decisions.md): new questions, a relay that keeps quiet, other wordings.

R and Q are those of P-007. The quiet relay reads A but is told not to use it. If it obeys, nothing
of A reaches C through B, so the frozen credit of A should give back its whole total effect (R near
1), with the same agents and the same message of A: the loss measured in the relay arm is then the
work of the relay. Q against the second reader is given too, but it needs a difference in total
effect, which does not exist if C simply adds up the messages.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from masinterp.coupled import same_answer
from masinterp.metrics.stats import verdict
from masinterp.relay import given_answer
from masinterp.relay_analysis import Columns, load_run, value_function
from masinterp.trios import RATIOS, T975, fieller, mean_interval, q_verdict, trio_columns

CONTROL = {
    "Q.quiet": ("quiet_contrast.frozen", "quiet_contrast.te"),
    "R.quiet": ("quiet.frozen", "quiet.te"),
}
FRESH_RATIOS = {**RATIOS, **CONTROL}


def fresh_columns(folder: Path, scale: str) -> tuple[list[dict[str, Any]], Columns]:
    """Columns of P-011, whether B gives the answer of A, whether the relay and the second reader
    wrote the same text, and the quiet relay if the design has one."""
    items, out = trio_columns(folder, scale)
    design, _, cells = load_run(folder, "reason")
    yesno = design.mode == "yesno"

    def said(name: str) -> list[Any]:
        if yesno:
            return [r["logodds"] > 0 for r in cells[name]]
        return [given_answer(r["text"]) for r in cells[name]]

    def agree(x: str, y: str) -> np.ndarray:
        pairs = zip(said(x), said(y), strict=True)
        same = [a == b if yesno else bool(a and b) and same_answer(a, b) for a, b in pairs]
        return np.array(same, dtype=float)

    names = {c.name for c in design.cells}
    for n in ("B", "B_ind", "Bq"):
        if n in names:
            out[f"answers_like_A.{n}"] = agree(n, "A")
    out["same_text"] = np.array(
        [
            (a["text"], a.get("logodds", 1) > 0) == (b["text"], b.get("logodds", 1) > 0)
            for a, b in zip(cells["B"], cells["B_ind"], strict=True)
        ],
        dtype=float,
    )
    if "Bq" in names:
        v = value_function(design, cells, scale)
        full, second = v("A", "Bq"), v("A", "B_ind") - v("A0", "B_ind")
        out["quiet.te"], out["quiet.frozen"] = full - v("A0", "Bq0"), full - v("A0", "Bq")
        for k in ("te", "frozen"):
            out[f"quiet_contrast.{k}"] = out[f"quiet.{k}"] - second
    return items, {k: np.asarray(x, dtype=float) for k, x in out.items()}


def rows_where(items: list[dict], cols: Columns, keep: np.ndarray) -> tuple[list[dict], Columns]:
    return [it for it, k in zip(items, keep, strict=True) if k], {
        k: x[keep] for k, x in cols.items()
    }


def one_sided(ci: tuple[float, float] | None, te_low: float, margin: float) -> str:
    """Rule of P-014 for Q: does the credit rise with the extra total effect?"""
    if te_low <= 0 or ci is None:
        return "not_testable"
    if ci[1] < margin:
        return "does_not_rise"
    return "rises" if ci[0] > margin else "unclear"


def fresh_verdicts(s: dict[str, Any], d: dict[str, float]) -> dict[str, str]:
    def rule(q: str, te: str) -> tuple[Any, float]:
        return s["ratios"][q]["ci95"], s["means"][te]["ci95"][0]

    relay = rule("Q.swap", "contrast.swap.te")
    return {
        "relay": one_sided(*relay, d["blind"]),
        "relay_two_sided": q_verdict(*relay, d),
        "relay_deletion": one_sided(*rule("Q.deletion", "contrast.deletion.te"), d["blind"]),
        "R": verdict(*_share(s, "R.swap", "swap.te"), d["low"], d["high"], d["over"]),
        "R_quiet": verdict(*_share(s, "R.quiet", "quiet.te"), d["low"], d["high"], d["over"]),
        "Q_quiet": one_sided(*rule("Q.quiet", "quiet_contrast.te"), d["blind"]),
    }


def _share(s: dict[str, Any], ratio: str, te: str) -> tuple[Any, Any]:
    return s["ratios"][ratio]["ci95"], s["means"][te]["ci95"]


def over_wordings(means: dict[str, dict[str, float]], d: dict[str, float]) -> dict[str, Any]:
    """`means`: column means per wording. The wording is the unit (Fieller, P-011)."""
    names = list(means)
    if len(names) - 1 not in T975:
        raise ValueError(f"no quantile for {len(names)} wordings")
    out: dict[str, Any] = {"wordings": names, "ratios": {}, "means": {}}
    for k in ("contrast.swap.te", "swap.te"):
        out["means"][k] = mean_interval([means[w][k] for w in names])
    for r in ("Q.swap", "R.swap"):
        num, den = RATIOS[r]
        f, t = [means[w][num] for w in names], [means[w][den] for w in names]
        value, ci = fieller(f, t)
        each = {w: a / b if b else float("nan") for w, a, b in zip(names, f, t, strict=True)}
        out["ratios"][r] = {"value": value, "ci95": ci, "each": each}
    q = out["ratios"]["Q.swap"]
    te_low = out["means"]["contrast.swap.te"]["ci95"][0]
    out["verdict"] = one_sided(q["ci95"], te_low, d["blind"])
    out["above_margin"] = [w for w, x in q["each"].items() if not x < d["blind"]]
    ok = out["verdict"] == "does_not_rise" and not out["above_margin"]
    out["holds_across_wordings"] = "yes" if ok else "no"
    return out
