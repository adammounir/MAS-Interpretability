"""Analysis of P-018.

python -m scripts.analyze_fever --config <yaml> --results results/p018 --step h3|influence
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from masinterp.composed import scores
from masinterp.fever import ARMS, DELETIONS, load_debates
from masinterp.fever_analysis import behaviour, h1_h2, h3, influence, influence_ratios, summarize
from scripts.run_fever import read_claims


def finished(cfg: dict[str, Any], results: Path, step: str) -> list[Path]:
    out = [results / r for r, x in cfg["runs"].items() if x["step"] == step]
    missing = [f.name for f in out if not (f / "DONE").exists()]
    if missing:
        raise SystemExit(f"not finished: {missing}")
    if len({(f / "claims.jsonl").read_text() for f in out}) != 1:
        raise SystemExit("the rotations do not have the same claims")
    return out


def debate_influence(folder: Path, n: int, logit: bool) -> list[dict[str, dict[str, float]]]:
    cells = folder / "cells"
    debates = {
        **load_debates(cells / "base", ARMS[:1], n),
        **load_debates(cells / "deletions", DELETIONS, n),
    }
    return scores(debates, cells / "readings", n, logit)


def cost(folder: Path) -> float:
    """Seconds of the re-readings used by the composed credit over seconds of the re-runs."""
    t = [json.loads((folder / "cells" / x / "seconds.json").read_text())
         for x in ("readings", "deletions")]  # fmt: skip
    return sum(t[0].values()) / sum(t[1].values())


def analyze(cfg: dict[str, Any], results: Path, step: str) -> dict[str, Any]:
    rule, seed = cfg["analysis"], cfg["seed"]
    n_boot = rule["n_boot"]
    if step == "h3":
        parts = []
        for f in finished(cfg, results, "arms"):
            claims = read_claims(f)
            debates = load_debates(f / "cells" / "arms", ARMS, len(claims))
            parts.append(([c.cluster for c in claims], behaviour(claims, debates, seed)))
        out = summarize(parts, {}, n_boot, seed)
        ci = {k: v["ci95"] for k, v in out["means"].items()}
        out["verdicts"] = h3(ci)
        out["by_rotation"] = [summarize([p], {}, n_boot, seed)["means"] for p in parts]
        return out
    folders = finished(cfg, results, "influence")
    out = {}
    for scale in ("probability", "logit"):
        parts = []
        for f in folders:
            claims = read_claims(f)
            cols = influence(debate_influence(f, len(claims), scale == "logit"))
            parts.append(([c.cluster for c in claims], cols))
        s = summarize(parts, influence_ratios(), n_boot, seed)
        ratio = [cost(f) for f in folders]
        s["cost_ratio"] = ratio
        s["verdicts"] = h1_h2(s["means"], s["ratios"], rule, max(ratio))
        lo, hi = s["ratios"]["R.evidence.frozen"]["ci95"]
        s["verdicts"] |= h3_indirect((1 - hi, 1 - lo), s["means"]["evidence.te"]["ci95"])
        s["by_rotation"] = [
            summarize([p], influence_ratios(), n_boot, seed)["ratios"] for p in parts
        ]
        out[scale] = s
    return out


def h3_indirect(share: tuple[float, float], te: tuple[float, float]) -> dict[str, str]:
    """Third part of H3: indirect share of the effect of the private sentences."""
    if te[0] <= 0:
        return {"H3.split: mostly indirect": "not testable"}
    word = "holds" if share[0] > 0.5 else "fails" if share[1] < 0.5 else "unclear"
    return {"H3.split: mostly indirect": word}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--step", choices=("h3", "influence"), required=True)
    a = p.parse_args()
    out = analyze(yaml.safe_load(a.config.read_text()), a.results, a.step)
    folder = a.results / "analysis"
    folder.mkdir(exist_ok=True)
    (folder / f"{a.step}.json").write_text(json.dumps(out, indent=1))
    for name, s in out.items() if a.step == "influence" else [("h3", out)]:
        print(f"\n== {name}: {s['rows']} rows, {s['clusters']} clusters")
        print(json.dumps(s["verdicts"], indent=1))
        for kind, key in (("means", "mean"), ("ratios", "ratio")):
            for k, v in s[kind].items():
                print(f"{k:44s} {v[key]:8.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]")


if __name__ == "__main__":
    main()
