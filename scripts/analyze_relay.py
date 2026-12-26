"""Pilot gate and pre-registered analysis of P-007 / P-008.

python scripts/analyze_relay.py --config <yaml> --group pilot --gate   (exit 1 if the gate fails)
python scripts/analyze_relay.py --config <yaml> --group main
python scripts/analyze_relay.py --config <yaml> --report               (main verdicts and checks)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from masinterp.metrics.stats import verdict
from masinterp.relay import DESIGNS
from masinterp.relay_analysis import load_run, summarize

STRATA = {
    "a0_agrees": lambda e: e["is.a0_agrees"] == 1,
    "a0_differs": lambda e: e["is.a0_agrees"] == 0,
    "b0_agrees": lambda e: e["is.b0_agrees"] == 1,
    "b0_differs": lambda e: e["is.b0_agrees"] == 0,
    "a_correct": lambda e: e["is.a_correct"] == 1,
    "a_wrong": lambda e: e["is.a_correct"] == 0,
    "b_same_as_ind": lambda e: e["is.b_same_as_ind"] == 1,
    "b_not_copied": lambda e: e["copy.exact"] == 0,
}


def finished_runs(cfg: dict, results: Path, group: str) -> dict[str, list[Path]]:
    runs: dict[str, list[Path]] = {}
    for name, r in cfg["runs"].items():
        if r["group"] == group:
            if not (results / name / "DONE").exists():
                raise SystemExit(f"{name}: not finished")
            runs.setdefault(r["dataset"], []).append(results / name)
    return runs


def primary(cfg: dict, s: dict[str, Any]) -> tuple[dict, dict]:
    p = cfg["primary"]
    return s["shares"][f"{p['setting']}.{p['credit']}"], s["means"][f"{p['setting']}.te"]


def gate(cfg: dict, runs: dict[str, list[Path]]) -> dict[str, Any]:
    """Uses the total effect, the expected precision of R and the Yes/No mass. R itself and its
    interval are neither written nor printed."""
    g, p, out = cfg["gate"], cfg["primary"], {}
    for ds, folders in runs.items():
        s = summarize(folders, p["channel"], p["scale"], cfg["n_boot"], cfg["seed"])
        share, te = primary(cfg, s)
        n = s["rows"] / len(folders)
        half = float(np.diff(share["ci95"])[0] / 2 * np.sqrt(n / cfg["n_full"][ds]))
        res: dict[str, Any] = {"te": te, "expected_half_width": half}
        res["te_other_settings"] = {
            k: v for k, v in s["means"].items() if k.endswith(".te") and v is not te
        }
        res["checks"] = {
            "total_effect": te["mean"] >= g["min_te"] and te["ci95"][0] > 0,
            "precision": half <= g["max_half_width"],
        }
        if "min_mass" in g:
            mass = []
            for f in folders:
                cells = load_run(f, p["channel"])[2]
                mass.append(float(np.median([r["mass"] for r in cells["C|A+B"]])))
            res["median_mass_per_rotation"] = mass
            res["checks"]["yes_no_mass"] = min(mass) >= g["min_mass"]
        res["truncated"] = {k: v["mean"] for k, v in s["means"].items() if k.startswith("trunc")}
        out[ds] = res
    return {"pass": all(all(r["checks"].values()) for r in out.values()), "datasets": out}


def analyze(cfg: dict, runs: dict[str, list[Path]]) -> dict[str, Any]:
    p, d = cfg["primary"], cfg["decision"]
    design = DESIGNS[cfg["design"]]
    boot = (cfg["n_boot"], cfg["seed"])
    out: dict[str, Any] = {}
    for ds, folders in runs.items():
        res: dict[str, Any] = {
            f"{c}.{scale}": summarize(folders, c, scale, *boot)
            for c in design.channels
            for scale in ("log", "prob")
        }
        main = res[f"{p['channel']}.{p['scale']}"]
        share, te = primary(cfg, main)
        res["verdict"] = verdict(share["ci95"], te["ci95"], d["low"], d["high"], d["over"])
        res["primary_share"] = share
        res["per_rotation"] = {
            f.name: primary(cfg, summarize([f], p["channel"], p["scale"], *boot))[0]
            for f in folders
        }
        if design.mode == "yesno":
            res["strata"] = {
                k: summarize(folders, p["channel"], p["scale"], *boot, keep=keep)
                for k, keep in STRATA.items()
            }
        out[ds] = res
    return out


def _side(share: float, d: dict) -> str:
    return "low" if share < d["low"] else "high" if share > d["high"] else "middle"


def report(cfg: dict, folder: Path, name: str) -> dict[str, Any]:
    """Main verdict per dataset, and for each check whether its estimate is on the same side."""
    d, p = cfg["decision"], cfg["primary"]
    load = lambda g: json.loads((folder / f"{name}_{g}" / "summary.json").read_text())  # noqa: E731
    main, out = load("main"), {}
    for ds, res in main.items():
        side = _side(res["primary_share"]["share"], d)
        s = res[f"{p['channel']}.{p['scale']}"]
        other = res[f"{p['channel']}.{'prob' if p['scale'] == 'log' else 'log'}"]
        checks = {
            "deletion": s["shares"]["deletion.frozen"],
            "other_scale": other["shares"][f"{p['setting']}.{p['credit']}"],
            **{f"rotation:{k}": v for k, v in res["per_rotation"].items()},
        }
        for g in cfg["checks"]:
            if ds in (extra := load(g)):
                checks[g] = extra[ds]["primary_share"]
        out[ds] = {
            "verdict": res["verdict"],
            "share": res["primary_share"],
            "checks": {
                k: {**v, "same_side": _side(v["share"], d) == side} for k, v in checks.items()
            },
        }
        out[ds]["robust"] = all(c["same_side"] for c in out[ds]["checks"].values())
    out["same_verdict_on_all_datasets"] = len({main[ds]["verdict"] for ds in main}) == 1
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--group")
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--gate", action="store_true")
    p.add_argument("--report", action="store_true")
    a = p.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    name = a.config.stem.split("_")[0]
    base = a.results / "analysis"
    if a.report:
        res = report(cfg, base, name)
        (base / f"{name}_report.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
        return
    runs = finished_runs(cfg, a.results, a.group)
    out = base / f"{name}_{a.group}"
    out.mkdir(parents=True, exist_ok=True)
    if a.gate:
        res = gate(cfg, runs)
        (out / "gate.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
        sys.exit(0 if res["pass"] else 1)
    if a.group == "pilot":
        raise SystemExit("the pilot is only analysed by the gate: R stays unseen (P-007)")
    res = analyze(cfg, runs)
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    for ds, r in res.items():
        print(ds, r["verdict"], r["primary_share"])


if __name__ == "__main__":
    main()
