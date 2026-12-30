"""Analysis of P-014 (docs/decisions.md): do attention and gradient credits see that A was relayed?

Two readings of C on the same question: the relay arm (A and B, who read A) and the second-reader
arm (A and B_ind, who read the document itself). A score has no unit, so each run multiplies it
by the constant that makes it right on average in the second-reader arm (nothing relayed there):

    k = mean TE_second / mean s_second       (k = 1 for the frozen credit, by construction)
    Q = mean (k s_relay - TE_second) / mean (TE_relay - TE_second)
    R = mean  k s_relay              / mean  TE_relay

Q is the share of the extra total effect that the score sees, as in P-007; for the frozen credit it
is the Q of P-007 itself. Total effects under swap (A without its document) or deletion of A.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from masinterp.metrics.stats import cluster_bootstrap, interval
from masinterp.relay import read_jsonl
from masinterp.relay_analysis import P_CLIP, Columns, _col, load_run, value_function
from masinterp.relay_posthoc import paired_win
from masinterp.trios import T975, fieller, mean_interval, q_verdict

ARMS = {"relay": "B", "second": "B_ind"}
METHODS = ("attention", "rollout", "grad_norm", "grad_input")
CREDITS = ("frozen", *METHODS)


def _ranks(x: np.ndarray) -> np.ndarray:
    """Average ranks, centred and scaled to unit variance (0 everywhere if x is constant)."""
    _, inv, n = np.unique(x, return_inverse=True, return_counts=True)
    r = (np.cumsum(n) - (n - 1) / 2)[inv]
    sd = r.std()
    return (r - r.mean()) / sd if sd > 0 else r * 0.0


def credit_columns(
    folder: Path, source: Path, scale: str, reference: str = "swap"
) -> tuple[list[str], Columns]:
    """One row per question. `folder`: the scores; `source`: the relay run whose messages and
    readings were used. Gradients follow the scale of the value: d p = p d log p for open answers,
    and the sign of A's own answer for yes/no questions."""
    design, items, cells = load_run(source, "reason")
    arms = {a: read_jsonl(folder / f"{a}.jsonl") for a in ARMS}
    n = len(arms["relay"])
    for rows in arms.values():
        if [r["qid"] for r in rows] != [it["qid"] for it in items[:n]]:
            raise ValueError(f"{folder}: other questions than {source}")
    v = value_function(design, cells, scale)
    full = {a: v("A", b)[:n] for a, b in ARMS.items()}
    # C without A: every later message kept, or written again. B_ind never read A: both are the same
    kept, again, second = {
        "swap": (("A0", "B"), ("A0", "B0"), ("A0", "B_ind")),
        "deletion": (("B",), ("B_solo",), ("B_ind",)),
    }[reference]
    out: Columns = {
        "te.relay": full["relay"] - v(*again)[:n],
        "te.second": full["second"] - v(*second)[:n],
        "frozen.relay": full["relay"] - v(*kept)[:n],
    }
    out["frozen.second"] = out["te.second"]
    yesno = design.mode == "yesno"
    sign = np.where(_col(cells, "A", "logodds")[:n] > 0, 1.0, -1.0) if yesno else np.ones(n)
    for a, rows in arms.items():
        raw = np.array([r["value"] for r in rows])
        x = sign * raw
        p = 1 / (1 + np.exp(-x)) if yesno else np.exp(x)
        q = np.clip(p, P_CLIP, 1 - P_CLIP)
        slope = {
            "log": np.ones(n),
            "prob": p * (1 - p) if yesno else p,
            "logit": 1 / (1 - q),
        }[scale]
        reread = {"log": x, "prob": p, "logit": np.log(q) - np.log1p(-q)}[scale]
        out[f"drift.{a}"] = reread - full[a]  # the same reading, made twice
        for m in METHODS:
            s = np.array([r["credit"][m] for r in rows], dtype=float)
            if m.startswith("grad"):
                s = s * slope[:, None]
                if m == "grad_input":
                    s = s * sign[:, None]
            out[f"{m}.{a}"] = s[:, 0]
            if m != "grad_input":  # not a share when signs differ
                both = s.sum(1)
                out[f"share.{m}.{a}"] = np.divide(s[:, 0], both, np.full(n, 0.5), where=both > 0)
        out[f"tokens.{a}"] = np.array([r["tokens"][1] for r in rows], dtype=float)
    for m in CREDITS:
        out[f"win.{m}"] = paired_win(out[f"{m}.relay"], out[f"{m}.second"])
        for a in ARMS:
            out[f"rank.{m}.{a}"] = _ranks(out[f"{m}.{a}"]) * _ranks(out[f"te.{a}"])
    return [it["cluster"] for it in items[:n]], out


def _ratios(mean: Any, m: str) -> tuple[Any, Any, Any]:
    """Calibrated extra credit, calibrated credit and the two total effects, from column means."""
    k = mean("te.second") / mean(f"{m}.second")
    s = k * mean(f"{m}.relay")
    return s - mean("te.second"), s, mean("te.relay") - mean("te.second")


def runs_together(
    parts: Sequence[tuple[list[str], Columns]], n_boot: int, seed: int
) -> dict[str, Any]:
    """Runs on the same questions (the rotations of a trio), or one run. Each run is calibrated on
    its own, then effects are averaged; intervals from a bootstrap over evidence texts."""
    clusters = parts[0][0]
    if any(c != clusters for c, _ in parts):
        raise ValueError("questions differ between runs")
    names = list(parts[0][1])
    x = np.column_stack([cols[k] for _, cols in parts for k in names])
    est, draws = cluster_bootstrap(x, clusters, n_boot, seed)
    at = {k: i for i, k in enumerate(names)}
    runs = range(len(parts))

    def mean(k: str, r: int, table: np.ndarray) -> Any:
        return table[..., r * len(names) + at[k]]

    out: dict[str, Any] = {"questions": len(x), "runs": len(parts), "means": {}, "credits": {}}
    for k in names:
        out["means"][k] = {
            "mean": float(np.mean([mean(k, r, est) for r in runs])),
            "ci95": interval(np.mean([mean(k, r, draws) for r in runs], axis=0)),
        }
    d_te = np.mean([mean("te.relay", r, draws) - mean("te.second", r, draws) for r in runs], axis=0)
    out["d_te"] = {
        "mean": out["means"]["te.relay"]["mean"] - out["means"]["te.second"]["mean"],
        "ci95": interval(d_te),
    }
    for m in CREDITS:
        # the constant k needs a total effect and a score that are both established
        base = [interval(mean(k, r, draws))[0] for r in runs for k in ("te.second", f"{m}.second")]
        res = {}
        for name, table in (("value", est), ("ci95", draws)):
            with np.errstate(divide="ignore", invalid="ignore"):
                extra, s, extra_te = (
                    np.mean(z, axis=0)
                    for z in zip(
                        *(_ratios(lambda k, r=r, t=table: mean(k, r, t), m) for r in runs),
                        strict=True,
                    )
                )
                te = np.mean([mean("te.relay", r, table) for r in runs], axis=0)
                res[name] = {"Q": extra / extra_te, "R": s / te}
        out["credits"][m] = {
            "calibrated": min(base) > 0,
            "informative": out["means"][f"rank.{m}.second"]["ci95"][0] > 0,
            **{
                q: {"value": float(res["value"][q]), "ci95": interval(res["ci95"][q])}
                for q in ("Q", "R")
            },
        }
    return out


def across_trios(parts: Sequence[tuple[list[str], Columns]], n_boot: int, seed: int) -> dict:
    """The unit is the trio (P-011): one calibrated value per trio, interval of Fieller."""
    single = [runs_together([p], n_boot, seed) for p in parts]
    means = [{k: float(x.mean()) for k, x in cols.items()} for _, cols in parts]
    if len(means) - 1 not in T975:
        raise ValueError(f"{len(means)} trios")
    out: dict[str, Any] = {
        "trios": len(means),
        "means": {k: mean_interval([m[k] for m in means]) for k in means[0]},
        "credits": {},
    }
    out["d_te"] = mean_interval([m["te.relay"] - m["te.second"] for m in means])
    for c in CREDITS:
        extra, s, d_te = zip(*(_ratios(m.__getitem__, c) for m in means), strict=True)
        q, r = fieller(extra, d_te), fieller(s, [m["te.relay"] for m in means])
        out["credits"][c] = {
            "calibrated": all(x["credits"][c]["calibrated"] for x in single),
            "informative": out["means"][f"rank.{c}.second"]["ci95"][0] > 0,
            "Q": {"value": q[0], "ci95": q[1]},
            "R": {"value": r[0], "ci95": r[1]},
            "Q_per_trio": [x["credits"][c]["Q"] for x in single],
        }
    return out


def verdicts(s: Mapping[str, Any], d: Mapping[str, float]) -> dict[str, Any]:
    """Rules written before the runs. `side` is the one-sided reading: does the score rise with the
    extra effect of a relayed source?"""
    te_low, out = s["d_te"]["ci95"][0], {}
    for m, c in s["credits"].items():
        ci = c["Q"]["ci95"] if c["calibrated"] else None
        q = q_verdict(ci, te_low, dict(d))
        if q == "not_testable":
            side = q
        elif ci[1] < d["blind"]:
            side = "does_not_rise"
        else:
            side = "rises" if ci[0] > d["blind"] else "unclear"
        lo, hi = s["means"][f"win.{m}"]["ci95"]
        win = "relay_higher" if lo > 0.6 else "relay_lower" if hi < 0.4 else "unclear"
        if lo > 0.4 and hi < 0.6:
            win = "does_not_tell"
        out[m] = {"Q": q, "side": side, "informative": c["informative"], "win": win}
    return out


def readings_agree(s: Mapping[str, Any], margin: float) -> bool:
    """The values read again are the saved ones: mean difference, in units of the total effect."""
    te = abs(s["means"]["te.relay"]["mean"])
    return all(max(map(abs, s["means"][f"drift.{a}"]["ci95"])) < margin * te for a in ARMS)


def claim(per_dataset: Mapping[str, Mapping[str, Any]]) -> dict[str, str]:
    """One sentence per score, over all datasets of a group. No correction is needed: a claim holds
    only if every dataset supports it."""
    out = {}
    for m in METHODS:
        v = [x[m] for x in per_dataset.values()]
        if any(x["side"] == "not_testable" for x in v):
            out[m] = "not_testable_everywhere"
        elif not all(x["informative"] for x in v):
            out[m] = "not_informative_everywhere"
        elif all(x["side"] == "does_not_rise" for x in v):
            out[m] = "does_not_rise"
        elif all(x["side"] == "rises" for x in v):
            out[m] = "rises"
        else:
            out[m] = "depends_on_the_dataset"
    return out
