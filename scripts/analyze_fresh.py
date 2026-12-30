"""Pre-registered analysis of P-016 and P-017.

python -m scripts.analyze_fresh --config <p016_analysis.yaml> --results results/p016 --step fresh
python -m scripts.analyze_fresh --config <p016_analysis.yaml> --results results/p016 --step words
python -m scripts.analyze_fresh --config <p016_analysis.yaml> --results results/p016 --step choice
python -m scripts.analyze_fresh --config <p017_analysis.yaml> --results results/p017 --step draws
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from masinterp.fresh import (
    FRESH_RATIOS,
    choice_columns,
    choice_ratios,
    drawn_columns,
    fresh_columns,
    fresh_verdicts,
    halves,
    one_sided,
    over_wordings,
    reliability,
    rows_where,
)
from masinterp.metrics.stats import verdict
from masinterp.trios import RATIOS, pooled, q_verdict
from scripts.analyze_trios import SCALES

MODE = {"strategyqa": "yesno", "boolq": "yesno", "musique": "open", "hotpotqa": "open"}


def folders(results: Path, name: str, ds: str, exp: str = "p016") -> list[Path]:
    out = [results / f"{exp}_{name}_{ds}_perm{k}" for k in range(3)]
    for f in out:
        if not (f / "DONE").exists():
            raise SystemExit(f"{f.name}: not finished")
    return out


def r_verdict(s: dict[str, Any], d: dict[str, float]) -> str:
    return verdict(
        s["ratios"]["R.swap"]["ci95"], s["means"]["swap.te"]["ci95"], d["low"], d["high"], d["over"]
    )


def fresh(cfg: dict[str, Any], results: Path, ds: str) -> dict[str, Any]:
    d, args = cfg["decision"], (cfg["n_boot"], cfg["seed"])
    runs, out = folders(results, "fresh", ds), {}
    for k, scale in enumerate(SCALES[MODE[ds]]):
        parts = [fresh_columns(f, scale) for f in runs]
        sets = {"pooled": parts}
        if k == 0:
            sets |= {f"perm{j}": [p] for j, p in enumerate(parts)}
        for name, chosen in sets.items():
            s = pooled(chosen, FRESH_RATIOS, *args)
            s["verdicts"] = fresh_verdicts(s, d)
            out[name if k == 0 else f"{name}.{scale}"] = s
        if k == 0:  # described: C read the same words, B had not read the same things
            same = [rows_where(i, c, c["same_text"] > 0) for i, c in parts]
            if sum(len(i) for i, _ in same) >= 20:
                out["same_text"] = pooled(same, RATIOS, *args)
    return out


def words(cfg: dict[str, Any], results: Path, ds: str) -> dict[str, Any]:
    d, scale, n = cfg["decision"], SCALES[MODE[ds]][0], cfg["n_words"]
    out, means = {}, {}
    for w in ("fresh", *cfg["wordings"]):
        parts = []
        for f in folders(results, w, ds):
            items, cols = fresh_columns(f, scale)
            parts.append(rows_where(items, cols, np.arange(len(items)) < n))
        qids = [[it["qid"] for it in items] for items, _ in parts]
        if w == "fresh":
            expected = qids
        elif qids != expected:
            raise SystemExit(f"{ds} {w}: other questions than the first wording")
        s = pooled(parts, RATIOS, cfg["n_boot"], cfg["seed"])
        te_low = s["means"]["contrast.swap.te"]["ci95"][0]
        s["verdicts"] = {
            "relay": one_sided(s["ratios"]["Q.swap"]["ci95"], te_low, d["blind"]),
            "R": r_verdict(s, d),
        }
        out[w] = s
        means[w] = {k: x["mean"] for k, x in s["means"].items()}
    out["across"] = over_wordings(means, d)
    return out


def choice(cfg: dict[str, Any], results: Path, ds: str) -> dict[str, Any]:
    parts = [choice_columns(f, SCALES[MODE[ds]][0]) for f in folders(results, "fresh", ds)]
    s = pooled(parts, choice_ratios(parts[0][1]), cfg["n_boot"], cfg["seed"])
    rule = {}
    for kind in ("swap", "deletion"):
        for other in ("first", "random"):
            lo, hi = s["means"][f"{kind}.credit_minus_{other}"]["ci95"]
            rule[f"{kind}.credit_vs_{other}"] = "worse" if hi < 0 else "better" if lo > 0 else "?"
    s["verdicts"] = rule
    return {"pooled": s}


def draws(cfg: dict[str, Any], results: Path, ds: str) -> dict[str, Any]:
    d, scale, args = cfg["decision"], SCALES[MODE[ds]][0], (cfg["n_boot"], cfg["seed"])
    runs = [folders(results, f"draw{k}", ds, "p017") for k in range(cfg["n_draws"])]
    parts = [[drawn_columns(f, scale) for f in one] for one in runs]  # draw, rotation
    if any(
        [i["qid"] for i in p[0]] != [i["qid"] for i in parts[0][0][0]] for r in parts for p in r
    ):
        raise SystemExit(f"{ds}: the runs do not have the same questions")
    ratios = {k: RATIOS[k] for k in ("Q.swap", "R.swap")}
    out = {"pooled": pooled([p for one in parts for p in one], ratios, *args)}
    out |= {f"draw{k}": pooled(one, ratios, *args) for k, one in enumerate(parts)}
    for s in out.values():
        te_low, ci = s["means"]["contrast.swap.te"]["ci95"][0], s["ratios"]["Q.swap"]["ci95"]
        s["verdicts"] = {
            "relay": one_sided(ci, te_low, d["blind"]),
            "relay_two_sided": q_verdict(ci, te_low, d),
            "R": r_verdict(s, d),
        }
    split = [(parts[0][r][0], halves([one[r][1] for one in parts])) for r in range(3)]
    again = {"Q.run_again": ("contrast.swap.te.h1", "contrast.swap.te.h2")}
    s = pooled(split, again, *args)
    s["verdicts"] = {"run_again": q_verdict(s["ratios"]["Q.run_again"]["ci95"], 1.0, d)}
    out["control"] = s
    cols = {k: np.concatenate([c[k] for _, c in split]) for k in split[0][1]}
    clusters = [it["cluster"] for items, _ in split for it in items]
    out["order_of_questions"] = {"ratios": reliability(cols, clusters, *args)}
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--step", choices=("fresh", "words", "choice", "draws"), required=True)
    a = p.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    path = a.results / "analysis" / f"{a.step}.json"
    if path.exists():
        raise SystemExit(f"{path} exists: results are never overwritten")
    step = {"fresh": fresh, "words": words, "choice": choice, "draws": draws}[a.step]
    res = {ds: step(cfg, a.results, ds) for ds in MODE}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1))
    for ds, sets in res.items():
        for name, s in sets.items():
            rule = s.get("verdicts") or {
                k: s[k] for k in ("holds_across_wordings", "verdict", "above_margin") if k in s
            }
            print(f"## {ds} {name} {json.dumps(rule)}")
            for k, x in s["ratios"].items():
                ci = x["ci95"]
                print(f"  {k} {x['value']:.3f} " + (f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "-"))


if __name__ == "__main__":
    main()
