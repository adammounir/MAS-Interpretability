"""P-007 analysis: pilot gate and pre-registered verdicts.

python scripts/analyze_relay.py --config <yaml> --group pilot --gate   (exit 1 if the gate fails)
python scripts/analyze_relay.py --config <yaml> --group main
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

from masinterp.metrics.stats import verdict
from masinterp.relay import CHANNELS
from masinterp.relay_analysis import load_cells, summarize


def gate(s: dict, runs: dict[str, list[Path]], cfg: dict) -> dict:
    """Checks fixed in P-007. Of the recovered shares, only the interval width is used."""
    g = cfg["gate"]
    te = s["means"]["relay.te"]
    n_full = cfg["n_full"]
    shrink = np.sqrt(np.mean([s["n"][d] / n_full[d] for d in s["n"]]))
    half = {
        m: float(np.diff(s["recovered"][f"relay.{m}"]["ci975"])[0] / 2 * shrink)
        for m in ("loo", "shapley")
    }
    mass = min(
        float(np.median(load_cells(f, "reason")["C|A+B"]["mass"]))
        for fs in runs.values()
        for f in fs
    )
    checks = {
        "total_effect": te["mean"] >= g["min_te"] and te["ci95"][0] > 0,
        "precision": max(half.values()) <= g["max_half_width"],
        "yes_no_mass": mass >= g["min_mass"],
    }
    return {
        "pass": all(checks.values()), "checks": checks, "te": te,
        "expected_half_width_full": half, "min_median_mass": mass,
    }  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--group", required=True)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--gate", action="store_true")
    a = p.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    runs: dict[str, list[Path]] = {}
    for name, r in cfg["runs"].items():
        if r["group"] == a.group:
            if not (a.results / name / "DONE").exists():
                raise SystemExit(f"{name}: not finished")
            runs.setdefault(r["dataset"], []).append(a.results / name / "cells")
    out = a.results / "analysis" / f"p007_{a.group}"
    out.mkdir(parents=True, exist_ok=True)
    summaries = {c: summarize(runs, c, cfg["n_boot"], cfg["seed"]) for c in CHANNELS}
    lo, hi = cfg["decision"]["low"], cfg["decision"]["high"]
    if a.gate:
        res = gate(summaries["reason"], runs, cfg)
        (out / "gate.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
    else:
        per_ds = {
            d: summarize({d: f}, "reason", cfg["n_boot"], cfg["seed"]) for d, f in runs.items()
        }
        verdicts = {}
        for m in ("loo", "shapley"):
            r = summaries["reason"]["recovered"][f"relay.{m}"]
            ok = summaries["reason"]["means"]["relay.te"]["ci95"][0] > 0
            verdicts[m] = verdict(r["ci975"], lo, hi) if ok else "not_testable"
        summaries |= {"reason_per_dataset": per_ds, "verdicts": verdicts}
        print(json.dumps(verdicts, indent=1))
    (out / "summary.json").write_text(json.dumps(summaries, indent=1))
    for c in CHANNELS:
        print(f"\n[{c}] n = {summaries[c]['n']}")
        for k, v in summaries[c]["means"].items():
            if k.endswith((".te", ".flip", ".flip_frozen")):
                print(f"  {k:20s} {v['mean']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]")
        for k, v in summaries[c]["recovered"].items():
            print(f"  {k:20s} share {v['share']:.2f} [{v['ci975'][0]:.2f}, {v['ci975'][1]:.2f}]")
    if a.gate and not res["pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
