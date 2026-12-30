"""Pre-registered analysis of P-014 (docs/decisions.md).

python -m scripts.analyze_credit --config <yaml> --results results/p014 --group rotation
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from masinterp.credit_analysis import (
    across_trios,
    claim,
    credit_columns,
    readings_agree,
    runs_together,
    verdicts,
)

SCALES = {"yesno": ("log", "prob"), "open": ("prob", "logit", "log")}  # primary scale first
OPEN = ("musique", "hotpotqa")


def analyze(cfg: dict, results: Path, group: str) -> dict[str, Any]:
    runs: dict[str, list[tuple[Path, Path]]] = {}
    for name, own in cfg["runs"].items():
        r = {**cfg["defaults"], **own}
        if r["group"] == group:
            if not (results / name / "DONE").exists():
                raise SystemExit(f"{name}: not finished")
            source = Path(cfg["source_results"]) / r["source"]
            runs.setdefault(r["dataset"], []).append((results / name, source))
    boot, d = (cfg["n_boot"], cfg["seed"]), cfg["decision"]
    out: dict[str, Any] = {"datasets": {}}
    for ds, folders in runs.items():
        res: dict[str, Any] = {}
        scales = SCALES["open" if ds in OPEN else "yesno"]
        for reference, scale in [("swap", x) for x in scales] + [("deletion", scales[0])]:
            parts = [credit_columns(*f, scale, reference) for f in folders]
            s = (across_trios if group == "trio" else runs_together)(parts, *boot)
            res[scale if reference == "swap" else reference] = {"verdicts": verdicts(s, d), **s}
            if reference == "swap" and scale == scales[0]:
                res["readings_agree"] = readings_agree(s, d["drift"])
                if group == "rotation":
                    for f, x in zip(folders, parts, strict=True):
                        res[f"only:{f[0].name}"] = runs_together([x], *boot)
        res["primary"] = scales[0]
        out["datasets"][ds] = res
    out["claims"] = {
        "swap": claim({k: r[r["primary"]]["verdicts"] for k, r in out["datasets"].items()}),
        "deletion": claim({k: r["deletion"]["verdicts"] for k, r in out["datasets"].items()}),
    }
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--group", choices=("rotation", "trio"), required=True)
    a = p.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    out = a.results / "analysis" / f"summary_{a.group}.json"
    if out.exists():
        raise SystemExit(f"{out} exists: results are never overwritten")
    res = analyze(cfg, a.results, a.group)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    for ds, r in res["datasets"].items():
        print(f"## {ds}, readings agree: {r['readings_agree']}")
        for reference in (r["primary"], "deletion"):
            s = r[reference]
            print(f" # {reference}, dTE {s['d_te']}")
            for m, c in s["credits"].items():
                show = "  ".join(
                    f"{q} {c[q]['value']:.3f} "
                    + ("[{:.3f}, {:.3f}]".format(*c[q]["ci95"]) if c[q]["ci95"] else "-")
                    for q in ("Q", "R")
                )
                print(f"  {m:11s} {show}  {json.dumps(s['verdicts'][m])}")
    print(json.dumps(res["claims"], indent=1))


if __name__ == "__main__":
    main()
