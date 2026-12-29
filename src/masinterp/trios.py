"""Analysis of P-011 (docs/decisions.md): do R and Q hold over model trios?

The unit is the trio, not the question. With one mean per trio for the frozen credit F and the total
effect T, the interval of the ratio mean(F) / mean(T) is Fieller's: every q for which a t test over
trios does not reject mean(F - q T) = 0. It needs no resampling of 8 trios.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from masinterp.metrics.stats import cluster_bootstrap, interval
from masinterp.relay_analysis import Columns, contains, load_run, overlap, value_function
from masinterp.relay_posthoc import paired_win

RATIOS = {
    "Q.swap": ("contrast.swap.frozen", "contrast.swap.te"),
    "Q.deletion": ("contrast.deletion.frozen", "contrast.deletion.te"),
    "R.swap": ("swap.frozen", "swap.te"),
    "R.deletion": ("deletion.frozen", "deletion.te"),
}
# 97.5% quantile of Student's t, by degrees of freedom
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def trio_columns(folder: Path, scale: str) -> tuple[list[dict[str, Any]], Columns]:
    design, items, cells = load_run(folder, "reason")
    v = value_function(design, cells, scale)
    full, second = v("A", "B"), v("A", "B_ind")
    out: Columns = {
        "swap.te": full - v("A0", "B0"),
        "swap.frozen": full - v("A0", "B"),
        "deletion.te": full - v("B_solo"),
        "deletion.frozen": full - v("B"),
    }
    # B_ind never reads A: in that arm the total effect is the frozen credit
    second_reader = {"swap": second - v("A0", "B_ind"), "deletion": second - v("B_ind")}
    for kind, x in second_reader.items():
        for k in ("te", "frozen"):
            out[f"contrast.{kind}.{k}"] = out[f"{kind}.{k}"] - x
    text = {n: [r["text"] for r in cells[n]] for n in ("A", "B", "B_ind")}
    seen = {
        n: np.array([overlap(t, a) for t, a in zip(text[n], text["A"], strict=True)])
        for n in ("B", "B_ind")
    }
    out["win.overlap"] = paired_win(seen["B"], seen["B_ind"])
    out["win.credit"] = paired_win(out["swap.frozen"], second_reader["swap"])
    for n in ("A", "B", "B_ind"):
        out[f"truncated.{n}"] = np.array([r["truncated"] for r in cells[n]], dtype=float)
        if design.mode == "yesno":
            ok = [(r["logodds"] > 0) == it["gold"] for r, it in zip(cells[n], items, strict=True)]
        else:
            ok = [
                contains(r["text"], [it["target"], *it["aliases"]])
                for r, it in zip(cells[n], items, strict=True)
            ]
        out[f"correct.{n}"] = np.array(ok, dtype=float)
    return items, {k: np.asarray(x, dtype=float) for k, x in out.items()}


def fieller(f: Sequence[float], t: Sequence[float]) -> tuple[float, tuple[float, float] | None]:
    """mean(f) / mean(t) and its 95% interval over paired units; None if it is not bounded."""
    x, y = np.asarray(f, dtype=float), np.asarray(t, dtype=float)
    n = len(x)
    c = np.cov(x, y) / n * T975[n - 1] ** 2
    a, b, d = y.mean() ** 2 - c[1, 1], x.mean() * y.mean() - c[0, 1], x.mean() ** 2 - c[0, 0]
    disc = b * b - a * d
    ratio = float(x.mean() / y.mean())
    if a <= 0 or disc < 0:
        return ratio, None
    return ratio, (float((b - disc**0.5) / a), float((b + disc**0.5) / a))


def mean_interval(x: Sequence[float]) -> dict[str, Any]:
    a = np.asarray(x, dtype=float)
    half = T975[len(a) - 1] * float(a.std(ddof=1)) / len(a) ** 0.5
    return {"mean": float(a.mean()), "ci95": (float(a.mean()) - half, float(a.mean()) + half)}


def across(means: Sequence[dict[str, float]]) -> dict[str, Any]:
    """`means`: one dictionary of column means per trio."""
    out: dict[str, Any] = {
        "units": len(means),
        "means": {k: mean_interval([m[k] for m in means]) for k in means[0]},
        "ratios": {},
    }
    for name, (num, den) in RATIOS.items():
        value, ci = fieller([m[num] for m in means], [m[den] for m in means])
        out["ratios"][name] = {"value": value, "ci95": ci}
    return out


def pooled(
    parts: Sequence[tuple[Sequence[dict], Columns]],
    ratios: Mapping[str, tuple[str, str]],
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Means and ratios over the rows of one or more runs, intervals over questions."""
    names = list(parts[0][1])
    x = np.concatenate([np.column_stack([cols[k] for k in names]) for _, cols in parts])
    clusters = [it["cluster"] for items, _ in parts for it in items]
    est, draws = cluster_bootstrap(x, clusters, n_boot, seed)
    i = {k: j for j, k in enumerate(names)}
    out: dict[str, Any] = {
        "rows": len(x),
        "means": {k: {"mean": float(est[j]), "ci95": interval(draws[:, j])} for k, j in i.items()},
        "ratios": {},
    }
    for name, (num, den) in ratios.items():
        with np.errstate(divide="ignore", invalid="ignore"):
            ci = interval(draws[:, i[num]] / draws[:, i[den]])
            out["ratios"][name] = {"value": float(est[i[num]] / est[i[den]]), "ci95": ci}
    return out


def q_verdict(ci: tuple[float, float] | None, te_low: float, d: dict[str, float]) -> str:
    """Rule of P-007 for Q, unchanged."""
    if te_low <= 0 or ci is None:
        return "not_testable"
    lo, hi = ci
    if hi < -d["blind"]:
        return "wrong_way"
    if -d["blind"] < lo and hi < d["blind"]:
        return "does_not_separate"
    return "separates" if lo > d["high"] else "in_between"


def verdicts(s: dict[str, Any], d: dict[str, float]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for kind in ("swap", "deletion"):
        te_low = s["means"][f"contrast.{kind}.te"]["ci95"][0]
        ci = s["ratios"][f"Q.{kind}"]["ci95"]
        out[f"Q.{kind}"] = q_verdict(ci, te_low, d)
        # one-sided: the credit does not rise with the extra effect, whatever happens below 0
        out[f"Q.{kind}.upper_below_margin"] = bool(te_low > 0 and ci and ci[1] < d["blind"])
    return out
