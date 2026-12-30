"""Analysis of P-016 and P-017 (docs/decisions.md): new questions, a relay that keeps
quiet, other wordings, messages drawn at random.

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
from masinterp.metrics.stats import cluster_bootstrap, interval, verdict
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


def choice_columns(folder: Path, scale: str) -> tuple[list[dict[str, Any]], Columns]:
    """Which of the two messages should be checked first? The frozen credit picks A or B; what is
    recovered is the total effect of the message picked (B speaks last: its frozen credit is its
    total effect). `best` picks the larger total effect. Equal credits: half and half."""
    design, items, cells = load_run(folder, "reason")
    v = value_function(design, cells, scale)
    names = {c.name for c in design.cells}
    full = v("A", "B")
    kinds = {"swap": (full - v("A0", "B0"), full - v("A0", "B"), full - v("A", "B0"))}
    if "B_solo" in names:
        kinds["deletion"] = (full - v("B_solo"), full - v("B"), full - v("A"))
    out: Columns = {}
    for kind, (total_a, frozen_a, total_b) in kinds.items():
        a = np.where(np.isclose(frozen_a, total_b, rtol=0, atol=1e-9), 0.5, frozen_a > total_b)
        out |= {
            f"{kind}.best": np.maximum(total_a, total_b),
            f"{kind}.credit": a * total_a + (1 - a) * total_b,
            f"{kind}.first": total_a,
            f"{kind}.random": (total_a + total_b) / 2,
            f"{kind}.picks_a": a,
        }
        out[f"{kind}.credit_minus_first"] = out[f"{kind}.credit"] - total_a
        out[f"{kind}.credit_minus_random"] = out[f"{kind}.credit"] - out[f"{kind}.random"]
    return items, out


def choice_ratios(cols: Columns) -> dict[str, tuple[str, str]]:
    return {
        f"{kind}.{k}": (f"{kind}.{k}", f"{kind}.best")
        for kind in ("swap", "deletion")
        if f"{kind}.best" in cols
        for k in ("credit", "first", "random", "credit_minus_first", "credit_minus_random")
    }


def drawn_columns(folder: Path, scale: str) -> tuple[list[dict[str, Any]], Columns]:
    """P-017: total effect and frozen credit of A in one draw, relay arm and second reader."""
    design, items, cells = load_run(folder, "reason")
    v = value_function(design, cells, scale)
    full, second = v("A", "B"), v("A", "B_ind") - v("A0", "B_ind")
    te, frozen = full - v("A0", "B0"), full - v("A0", "B")
    return items, {
        "swap.te": te,
        "swap.frozen": frozen,
        "second.te": second,
        "contrast.swap.te": te - second,
        "contrast.swap.frozen": frozen - second,
    }


def halves(draws: list[Columns]) -> Columns:
    """Means over the first and the second half of the draws, for one run of the models."""
    n = len(draws) // 2
    return {
        f"{k}.{h}": np.mean([d[k] for d in part], axis=0)
        for k in draws[0]
        for h, part in (("h1", draws[:n]), ("h2", draws[n : 2 * n]))
    }


def _corr(m: np.ndarray, x: str, y: str, at: dict[str, int]) -> np.ndarray:
    """Pearson correlation from means of x, y and their products (last axis: columns)."""
    cov = m[..., at[f"{x}*{y}"]] - m[..., at[x]] * m[..., at[y]]
    vx = m[..., at[f"{x}*{x}"]] - m[..., at[x]] ** 2
    vy = m[..., at[f"{y}*{y}"]] - m[..., at[y]] ** 2
    return cov / np.sqrt(vx * vy)


def reliability(cols: Columns, clusters: list[str], n_boot: int, seed: int) -> dict[str, Any]:
    """Does the credit order the questions like the total effect of *other* draws, as well as the
    total effect itself does? Rows: question and rotation. Split halves, no correction for length:
    the three numbers use the same number of draws, so they compare directly."""
    names = ["swap.te", "swap.frozen", "second.te"]
    x: Columns = {f"{k}.{h}": cols[f"{k}.{h}"] for k in names for h in ("h1", "h2")}
    pairs = {
        "te_with_te": [("swap.te.h1", "swap.te.h2")],
        "frozen_with_te": [("swap.frozen.h1", "swap.te.h2"), ("swap.te.h1", "swap.frozen.h2")],
        "second_with_second": [("second.te.h1", "second.te.h2")],
    }
    table = dict(x)
    for one in pairs.values():
        for a, b in one:
            for p, q in ((a, b), (a, a), (b, b)):
                table[f"{p}*{q}"] = x[p] * x[q]
    at = {k: j for j, k in enumerate(table)}
    est, boots = cluster_bootstrap(np.column_stack(list(table.values())), clusters, n_boot, seed)
    out: dict[str, Any] = {}
    draws: dict[str, np.ndarray] = {}
    for name, one in pairs.items():
        value = np.mean([_corr(est, a, b, at) for a, b in one])
        draws[name] = np.mean([_corr(boots, a, b, at) for a, b in one], axis=0)
        out[name] = {"value": float(value), "ci95": interval(draws[name])}
    gap = draws["te_with_te"] - draws["frozen_with_te"]
    value = out["te_with_te"]["value"] - out["frozen_with_te"]["value"]
    out["loss"] = {"value": value, "ci95": interval(gap)}
    return out
