"""Pilot gate and pre-registered analysis of P-007, P-008 and P-009.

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
from masinterp.relay_analysis import SCALES, load_run, summarize

OPEN_STRATA = {
    "b_not_copied": lambda e: e["copy.exact"] == 0,
    "b_mostly_new_words": lambda e: e["copy.overlap"] < 0.5,
}
STRATA = {
    **OPEN_STRATA,
    "a0_agrees": lambda e: e["is.a0_agrees"] == 1,
    "a0_differs": lambda e: e["is.a0_agrees"] == 0,
    "b0_agrees": lambda e: e["is.b0_agrees"] == 1,
    "b0_differs": lambda e: e["is.b0_agrees"] == 0,
    "a_correct": lambda e: e["is.a_correct"] == 1,
    "a_wrong": lambda e: e["is.a_correct"] == 0,
    "b_same_as_ind": lambda e: e["is.b_same_as_ind"] == 1,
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


def contrast_verdict(share: dict, d: dict) -> str:
    """Key secondary question: does the frozen credit see that B confirms instead of repeating?"""
    lo, hi = share["ci95"]
    if share["te_ci95"][0] <= 0:
        return "not_testable"
    if hi < -d["blind"]:
        return "wrong_way"  # more credit when the relay confirms than when it repeats
    if -d["blind"] < lo and hi < d["blind"]:
        return "does_not_separate"
    return "separates" if lo > d["high"] else "in_between"


def analyze(cfg: dict, runs: dict[str, list[Path]]) -> dict[str, Any]:
    p, d = cfg["primary"], cfg["decision"]
    design = DESIGNS[cfg["design"]]
    boot = (cfg["n_boot"], cfg["seed"])
    out: dict[str, Any] = {}
    for ds, folders in runs.items():
        res: dict[str, Any] = {
            f"{c}.{scale}": summarize(folders, c, scale, *boot)
            for c in design.channels
            for scale in SCALES[design.mode]
        }
        main = res[f"{p['channel']}.{p['scale']}"]
        share, te = primary(cfg, main)
        res["verdict"] = verdict(share["ci95"], te["ci95"], d["low"], d["high"], d["over"])
        res["primary_share"] = share
        if "contrast.frozen" in main["shares"] and "blind" in d:
            res["relay_vs_independent"] = contrast_verdict(main["shares"]["contrast.frozen"], d)
        res["per_rotation"] = {
            f.name: primary(cfg, summarize([f], p["channel"], p["scale"], *boot))[0]
            for f in folders
        }
        res["mean_of_rotation_shares"] = float(
            np.mean([r["share"] for r in res["per_rotation"].values()])
        )
        if "n_checks" in cfg:  # the questions of the checks, for a comparison on the same ones
            res["first_questions"] = primary(
                cfg, summarize(folders, p["channel"], p["scale"], *boot, first=cfg["n_checks"])
            )[0]
        res["strata"] = {
            k: summarize(folders, p["channel"], p["scale"], *boot, keep=keep)
            for k, keep in (STRATA if design.mode == "yesno" else OPEN_STRATA).items()
        }
        out[ds] = res
    return out


def _side(share: float, d: dict) -> str:
    return "low" if share < d["low"] else "high" if share > d["high"] else "middle"


def _difference(a: dict, b: dict) -> dict[str, Any]:
    """a - b, normal interval, the two samples taken as independent (exact between datasets,
    conservative between a check and the main runs, which share questions)."""
    x, se = a["share"] - b["share"], float(np.hypot(a["se"], b["se"]))
    return {"difference": x, "ci95": (x - 1.96 * se, x + 1.96 * se)}


def report(cfg: dict, folder: Path, name: str) -> dict[str, Any]:
    """Main verdict per dataset; for each check, whether its estimate is on the same side, its own
    verdict and its difference from the main share. A check without results is listed as missing."""
    d, p = cfg["decision"], cfg["primary"]
    if p["setting"] != "swap":
        raise SystemExit("the deletion check only matches the swap setting")

    def load(g: str) -> dict[str, Any]:
        path = folder / f"{name}_{g}" / "summary.json"
        return json.loads(path.read_text()) if path.exists() else {}

    main, out = load("main"), {}
    if not main:
        raise SystemExit("no main analysis")
    extra = {g: load(g) for g in cfg["checks"]}
    scales = SCALES[DESIGNS[cfg["design"]].mode]
    for ds, res in main.items():
        side = _side(res["primary_share"]["share"], d)
        s = res[f"{p['channel']}.{p['scale']}"]
        checks = {
            "deletion": s["shares"]["deletion.frozen"],
            **{
                f"scale:{x}": res[f"{p['channel']}.{x}"]["shares"]["swap.frozen"]
                for x in scales
                if x != p["scale"]
            },
            **{f"rotation:{k}": v for k, v in res["per_rotation"].items()},
            **{g: x[ds]["primary_share"] for g, x in extra.items() if ds in x},
        }
        out[ds] = {
            "verdict": res["verdict"],
            "share": res["primary_share"],
            "relay_vs_independent": res.get("relay_vs_independent"),
            "checks": {
                k: {
                    **v,
                    "same_side": _side(v["share"], d) == side,
                    "verdict": verdict(v["ci95"], v["te_ci95"], d["low"], d["high"], d["over"]),
                    "minus_main": _difference(v, res["primary_share"]),
                }
                for k, v in checks.items()
            },
            "missing_checks": [g for g, x in extra.items() if ds not in x],
        }
        out[ds]["robust"] = all(c["same_side"] for c in out[ds]["checks"].values())
        if ds in extra.get("same", {}) and "first_questions" in res:
            out[ds]["mixed_minus_same_model"] = _difference(
                res["first_questions"], extra["same"][ds]["primary_share"]
            )
    verdicts = {main[ds]["verdict"] for ds in main}
    out["same_verdict_on_all_datasets"] = len(verdicts) == 1 and not verdicts & {
        "inconclusive",
        "not_testable",
    }
    if len(main) == 2:
        x, y = main
        out[f"{x}_minus_{y}"] = _difference(main[x]["primary_share"], main[y]["primary_share"])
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
        print(ds, r["verdict"], r["primary_share"], r.get("relay_vs_independent"))


if __name__ == "__main__":
    main()
