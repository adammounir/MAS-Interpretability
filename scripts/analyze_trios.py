"""Pre-registered analysis of P-011 (model trios) and P-012 (debate), and the pilot gate of P-012.

python -m scripts.analyze_trios --config <yaml> --results results/p011
python -m scripts.analyze_trios --config <yaml> --results results/p012 [--gate <pilot run>]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from masinterp.debate import DEBATES, debate_columns
from masinterp.metrics.stats import verdict
from masinterp.trios import RATIOS, across, pooled, q_verdict, trio_columns, verdicts

DEBATE_RATIOS = {
    f"{name}.{kind}": (f"{arm}.{kind}.frozen", f"{arm}.{kind}.te")
    for kind in ("swap", "deletion")
    for name, arm in (("Q", "contrast"), ("R", "relay"), ("R_second", "second"))
}
SCALES = {"yesno": ("log", "prob"), "open": ("prob", "logit", "log")}  # primary scale first


def finished(cfg: dict, results: Path, group: str) -> dict[str, list[Path]]:
    out: dict[str, list[Path]] = {}
    trios = None
    if "families" in cfg:
        trios = len(json.loads((results / "families.json").read_text())["passed"])
    for name, own in cfg["runs"].items():
        r = {**cfg["defaults"], **own}
        if r["group"] != group or (trios is not None and r["trio_index"] >= trios):
            continue
        if not (results / name / "DONE").exists():
            raise SystemExit(f"{name}: not finished")
        out.setdefault(r["dataset"], []).append(results / name)
    return out


def analyze_trios(cfg: dict, runs: dict[str, list[Path]], mode: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for ds, folders in runs.items():
        res: dict[str, Any] = {}
        for scale in SCALES[mode]:
            means = []
            for f in folders:
                items, cols = trio_columns(f, scale)
                means.append({k: float(x.mean()) for k, x in cols.items()})
                if scale == SCALES[mode][0]:
                    one = pooled([(items, cols)], RATIOS, cfg["n_boot"], cfg["seed"])
                    one["models"] = json.loads((f / "config.resolved.json").read_text())["models"]
                    res[f"trio:{f.name}"] = one
            s = across(means)
            res[f"scale:{scale}"] = {"verdicts": verdicts(s, cfg["decision"]), **s}
        res["primary"] = res[f"scale:{SCALES[mode][0]}"]
        out[ds] = res
    return out


def analyze_debate(cfg: dict, runs: dict[str, list[Path]], mode: str) -> dict[str, Any]:
    d, out = cfg["decision"], {}
    for ds, folders in runs.items():
        res: dict[str, Any] = {}
        sets = {"pooled": folders} | {f"only:{f.name}": [f] for f in folders}
        for scale in SCALES[mode]:
            for name, chosen in sets.items():
                parts = [debate_columns(f, scale) for f in chosen]
                s = pooled(parts, DEBATE_RATIOS, cfg["n_boot"], cfg["seed"])
                rule = {}
                for kind in ("swap", "deletion"):
                    te = {a: s["means"][f"{a}.{kind}.te"]["ci95"] for a in ("contrast", "relay")}
                    ci = s["ratios"][f"Q.{kind}"]["ci95"]
                    rule[f"Q.{kind}"] = q_verdict(ci, te["contrast"][0], d)
                    rule[f"R.{kind}"] = verdict(
                        s["ratios"][f"R.{kind}"]["ci95"], te["relay"], d["low"], d["high"],
                        d["over"],
                    )  # fmt: skip
                res[name if scale == SCALES[mode][0] else f"{name}.{scale}"] = {
                    "verdicts": rule,
                    **s,
                }
        out[ds] = res
    return out


def gate(cfg: dict, folder: Path, mode: str) -> dict[str, Any]:
    """Uses total effects and message quality. No frozen credit, R or Q is computed here."""
    g = cfg["gate"]
    items, cols = debate_columns(folder, SCALES[mode][0])
    keep = {
        k: x
        for k, x in cols.items()
        if k.endswith(".te") or k in ("truncated", "empty", "mass") or k.startswith("correct")
    }
    m = pooled([(items, keep)], {}, cfg["n_boot"], cfg["seed"])["means"]
    te = m["relay.swap.te"]
    ok = {
        "total_effect": te["mean"] >= g["min_te"] and te["ci95"][0] > 0,
        "messages_not_empty": m["empty"]["mean"] <= g["max_empty"],
        "messages_not_cut": m["truncated"]["mean"] <= g["max_cut"],
    }
    if mode == "yesno":
        ok["yes_no_mass"] = float(np.median(cols["mass"])) >= g["min_mass"]
    return {"run": folder.name, "pass": all(ok.values()), "checks": ok, "means": m}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--gate")
    a = p.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    mode = cfg["design"].split("_")[0]
    base = a.results / "analysis"
    base.mkdir(parents=True, exist_ok=True)
    if a.gate:
        res = gate(cfg, a.results / a.gate, mode)
        (base / f"gate_{a.gate}.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
        sys.exit(0 if res["pass"] else 1)
    # one file per dataset set: datasets whose gate failed have no runs
    runs: dict[str, list[Path]] = {}
    for ds in dict.fromkeys(r["dataset"] for r in cfg["runs"].values()):
        one = {**cfg, "runs": {k: r for k, r in cfg["runs"].items() if r["dataset"] == ds}}
        try:
            runs |= finished(one, a.results, "main")
        except SystemExit as e:
            print(f"{ds} left out: {e}")
    if not runs:
        raise SystemExit("no complete dataset")
    out = base / f"summary_{a.config.stem}_{'-'.join(runs)}.json"
    if out.exists():
        raise SystemExit(f"{out} exists: results are never overwritten")
    fn = analyze_debate if cfg["design"] in DEBATES else analyze_trios
    res = fn(cfg, runs, mode)
    out.write_text(json.dumps(res, indent=1))
    for ds, sets in res.items():
        for name, s in sets.items():
            print(f"## {ds} {name} {json.dumps(s.get('verdicts', ''))}")
            for k, x in s["ratios"].items():
                ci = x["ci95"]
                print(f"  {k} {x['value']:.3f} " + (f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "-"))


if __name__ == "__main__":
    main()
