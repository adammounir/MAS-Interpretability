"""Analysis of P-019: python -m scripts.analyze_heads --config <yaml> --results results/p019"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from masinterp.fever import read_rows
from masinterp.metrics.stats import cluster_bootstrap, interval
from masinterp.peer_pairs import ASPECTS


def patching(
    rows: list[dict[str, Any]], run: dict[str, Any], rule: dict[str, Any], seed: int
) -> dict:
    """Shares of the effect of the message recovered (put) and removed (cut) by each set."""
    n_rand = run["n_random"]
    effect = np.array([r["clean"] - r["corrupt"] for r in rows])
    cols = {"effect": effect}
    names = [k[4:] for k in rows[0] if k.startswith("put.")]
    for s in names:
        cols[f"put.{s}"] = np.array([r[f"put.{s}"] - r["corrupt"] for r in rows])
        cols[f"cut.{s}"] = np.array([r["clean"] - r[f"cut.{s}"] for r in rows])
    for k in run["percents"]:
        for way in ("put", "cut"):
            cols[f"{way}.random.{k}"] = np.mean(
                [cols[f"{way}.random{j}.{k}"] for j in range(n_rand)], axis=0
            )
            for s in ("random", "other"):
                cols[f"{way}.own_minus_{s}.{k}"] = cols[f"{way}.own.{k}"] - cols[f"{way}.{s}.{k}"]
    est, draws = cluster_bootstrap(
        np.column_stack(list(cols.values())), [r["cluster"] for r in rows], rule["n_boot"], seed
    )
    out: dict[str, Any] = {
        "effect": {"mean": float(est[0]), "ci95": interval(draws[:, 0])},
        "shares": {k: {"share": float(est[i] / est[0]), "ci95": interval(draws[:, i] / draws[:, 0])}
                   for i, k in enumerate(cols) if i and "random0" not in k},
    }  # fmt: skip
    k, half = rule["percent"], rule["share"]

    def ci(name: str) -> Sequence[float]:
        return out["shares"][name]["ci95"]

    verdict = {}
    for way, word in (("put", "sufficient"), ("cut", "necessary")):
        own, extra = ci(f"{way}.own.{k}"), ci(f"{way}.own_minus_random.{k}")
        verdict[word] = "yes" if own[0] > half and extra[0] > 0 else (
            "no" if own[1] < half or extra[1] < 0 else "unclear")  # fmt: skip
    if out["effect"]["ci95"][0] <= 0:
        verdict["H4"] = "not testable"
    elif set(verdict.values()) == {"yes"}:
        verdict["H4"] = "localized"
    else:
        verdict["H4"] = "not localized" if "no" in verdict.values() else "unclear"
    out["verdicts"] = verdict
    return out


def overlap(found: dict[str, Any], percents: Sequence[int]) -> dict[str, Any]:
    n = np.array(found["stance"]["screen"]).size
    out = {}
    for k in percents:
        m = max(1, round(k / 100 * n))
        a, b = ({tuple(h) for h in found[x]["ranking"][:m]} for x in ASPECTS)
        out[str(k)] = {"heads": m, "shared": len(a & b), "expected_by_chance": m * m / n}
    return out


def control(
    rows: list[dict[str, Any]], run: dict[str, Any], rule: dict[str, Any], seed: int
) -> dict:
    """H5. harmful: the agent was right before the message; share of answers that become wrong.
    useful: it was wrong or without an answer; share that become right."""
    by = {(r["situation"], r["k"]): r for r in rows}
    rand = [f"random{j}" for j in range(run["n_random"])]
    out: dict[str, Any] = {}
    for case in ("harmful", "useful"):
        x, clusters = [], []
        for (s, k), r in by.items():
            before = by[f"{case}.before", k] if s == case else None
            if before is None or (before["none"] == r["gold"]) != (case == "harmful"):
                continue

            def moved(name: str, r: dict[str, Any] = r, case: str = case) -> float:
                return float((r[name] == r["gold"]) == (case == "useful"))

            base, st, co = moved("none"), moved("stance"), moved("content")
            ra = float(np.mean([moved(j) for j in rand]))
            x.append([base, st, co, ra, base - st, base - co, base - ra, ra - st, ra - co])
            clusters.append(r["cluster"])
        names = ("rate", "rate.stance", "rate.content", "rate.random", "drop.stance",
                 "drop.content", "drop.random", "drop.stance_minus_random",
                 "drop.content_minus_random")  # fmt: skip
        out[case] = {"rows": len(x)}
        if len(set(clusters)) < 20:
            continue
        est, draws = cluster_bootstrap(np.array(x), clusters, rule["n_boot"], seed)
        out[case] |= {k: {"mean": float(est[i]), "ci95": interval(draws[:, i])}
                      for i, k in enumerate(names)}  # fmt: skip
    for case in ("harmful.before", "useful.before"):  # does the intervention break the agent?
        sub = [r for (s, _), r in by.items() if s == case]
        out[case] = {s: float(np.mean([r[s] == r["gold"] for r in sub]))
                     for s in ("none", *ASPECTS, *rand)}  # fmt: skip
    if "rate" not in out["harmful"] or "rate" not in out["useful"]:
        return out | {"H5": "not testable"}
    h, u = out["harmful"], out["useful"]
    fewer = h["drop.stance"]["ci95"][0] > 0 and h["drop.stance_minus_random"]["ci95"][0] > 0
    kept = u["drop.stance"]["ci95"][1] < rule["useful_margin"]
    lost = u["drop.stance"]["ci95"][0] > rule["useful_margin"]
    if h["rate"]["ci95"][0] < rule["min_rate"]:
        word = "not testable"
    elif fewer:
        word = "selective control" if kept else "control, not selective" if lost else (
            "control, selectivity unclear")  # fmt: skip
    else:
        word = "no control shown"
    return out | {"H5": word}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    a = p.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    rule, seed, out = cfg["analysis"], cfg["seed"], {}
    for name in cfg["runs"]:
        f = a.results / name
        if not (f / "DONE").exists():
            raise SystemExit(f"not finished: {name}")
        run = json.loads((f / "config.resolved.json").read_text())
        rows = read_rows(f / "patching.jsonl")
        found = json.loads((f / "discovery.json").read_text())
        out[name] = {
            "model": run["model"],
            **{
                x: patching([r for r in rows if r["aspect"] == x], run, rule, seed) for x in ASPECTS
            },
            "overlap": overlap(found, run["percents"]),
            "screen_vs_exact": {x: found[x]["screen_vs_exact_spearman"] for x in ASPECTS},
            "control": control(read_rows(f / "control.jsonl"), run, rule, seed),
        }
    folder = a.results / "analysis"
    folder.mkdir(exist_ok=True)
    (folder / "heads.json").write_text(json.dumps(out, indent=1))
    k = rule["percent"]
    for name, r in out.items():
        print(f"\n== {name} ({r['model']})")
        for x in ASPECTS:
            s = r[x]["shares"]
            print(f"{x}: effect {r[x]['effect']}, {r[x]['verdicts']}")
            for c in ("own", "other", "random", "own_minus_random", "own_minus_other"):
                for way in ("put", "cut"):
                    v = s[f"{way}.{c}.{k}"]
                    lo, hi = v["ci95"]
                    print(f"  {way}.{c}.{k}: {v['share']:.3f} [{lo:.3f}, {hi:.3f}]")
        print("overlap", r["overlap"], "\ncontrol", json.dumps(r["control"]))


if __name__ == "__main__":
    main()
