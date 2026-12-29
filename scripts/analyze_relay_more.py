"""Pre-registered analysis of P-010.

python -m scripts.analyze_relay_more --config <yaml> --results results/p010y
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from masinterp.relay import DESIGNS
from masinterp.relay_analysis import SCALES
from masinterp.relay_more import summary, verdicts
from scripts.analyze_relay import finished_runs


def analyze(cfg: dict, runs: dict[str, list[Path]]) -> dict[str, Any]:
    main, boot = cfg["primary"]["scale"], (cfg["n_boot"], cfg["seed"])
    out: dict[str, Any] = {}
    for ds, folders in runs.items():
        sets = {"pooled": folders} | {f"only:{f.name}": [f] for f in folders}
        res = {k: summary(v, main, *boot) for k, v in sets.items()}
        res |= {
            f"scale:{x}": summary(folders, x, *boot)
            for x in SCALES[DESIGNS[cfg["design"]].mode]
            if x != main
        }
        out[ds] = {k: {"verdicts": verdicts(s, cfg["decision"]), **s} for k, s in res.items()}
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    a = p.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    out = a.results / "analysis" / "p010" / "summary.json"
    if out.exists():
        raise SystemExit(f"{out} exists: results are never overwritten")
    res = analyze(cfg, finished_runs(cfg, a.results, "main"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    for ds, sets in res.items():
        for name, s in sets.items():
            print(f"## {ds} {name} {json.dumps(s['verdicts'])}")
            print("  ".join(
                f"{k} {x['value']:.3f} [{x['ci95'][0]:.3f},{x['ci95'][1]:.3f}]"
                for k, x in s["ratios"].items()
            ))  # fmt: skip


if __name__ == "__main__":
    main()
