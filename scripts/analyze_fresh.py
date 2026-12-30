"""Pre-registered analysis of P-016.

python -m scripts.analyze_fresh --config <p016_analysis.yaml> --results results/p016 --step fresh
python -m scripts.analyze_fresh --config <p016_analysis.yaml> --results results/p016 --step words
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
    fresh_columns,
    fresh_verdicts,
    one_sided,
    over_wordings,
    rows_where,
)
from masinterp.metrics.stats import verdict
from masinterp.trios import RATIOS, pooled
from scripts.analyze_trios import SCALES

MODE = {"strategyqa": "yesno", "boolq": "yesno", "musique": "open", "hotpotqa": "open"}


def folders(results: Path, name: str, ds: str) -> list[Path]:
    out = [results / f"p016_{name}_{ds}_perm{k}" for k in range(3)]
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


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--step", choices=("fresh", "words"), required=True)
    a = p.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    path = a.results / "analysis" / f"{a.step}.json"
    if path.exists():
        raise SystemExit(f"{path} exists: results are never overwritten")
    step = {"fresh": fresh, "words": words}[a.step]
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
