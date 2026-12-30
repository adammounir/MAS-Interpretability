"""Pre-registered analysis of P-015 (docs/decisions.md). In this order, each result written once:

python -m scripts.analyze_coupled --config <yaml> --results results/p015 --step choose
python -m scripts.analyze_coupled --config <yaml> --results results/p015 --step rotation
python -m scripts.analyze_coupled --config <yaml> --results results/p015 --step trio

`choose` reads only the questions already seen; the two others read only the held-out ones.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from masinterp.coupled import (
    choose,
    coupled_columns,
    half,
    keep_half,
    rotations,
    trios,
    verdicts,
    with_gains,
)
from masinterp.relay import read_jsonl

SCALES = {"yesno": ("log", "prob"), "open": ("prob", "logit", "log")}  # primary scale first


def runs_of(cfg: dict, root: Path, results: Path, group: str) -> dict[str, tuple[str, list[Path]]]:
    out: dict[str, tuple[str, list[Path]]] = {}
    for mode, name in cfg["configs"][group].items():
        for run, own in yaml.safe_load((root / name).read_text())["runs"].items():
            if not (results / run / "DONE").exists():
                raise SystemExit(f"{run}: not finished")
            out.setdefault(own["dataset"], (mode, []))[1].append(results / run)
    return out


def analyze(cfg: dict, root: Path, results: Path, step: str, method: str = "") -> dict[str, Any]:
    boot = (cfg["n_boot"], cfg["seed"])
    seen: dict[str, set[str]] = {}
    for ds, (_, folders) in runs_of(cfg, root, results, "rotation").items():
        items = read_jsonl(folders[0] / "items.jsonl")
        seen[ds] = {it["cluster"] for it in items if half(it["qid"]) == "seen"}
    out: dict[str, Any] = {"method": method, "datasets": {}}
    for ds, (mode, folders) in runs_of(
        cfg, root, results, "trio" if step == "trio" else "rotation"
    ).items():
        res: dict[str, Any] = {}
        for scale in SCALES[mode][:1] if step == "choose" else SCALES[mode]:
            parts = [
                keep_half(*coupled_columns(f, scale), "seen")
                if step == "choose"
                else keep_half(*coupled_columns(f, scale), "held_out", seen[ds])
                for f in folders
            ]
            if step == "choose":
                res[scale] = rotations(parts, *boot)
                continue
            parts = [(items, with_gains(cols, method)) for items, cols in parts]
            s = trios(parts) if step == "trio" else rotations(parts, *boot)
            res[scale] = {"verdicts": verdicts(s, method, cfg["decision"]), **s}
            if step == "rotation" and scale == SCALES[mode][0]:
                for f, p in zip(folders, parts, strict=True):
                    one = rotations([p], *boot)
                    res[f"only:{f.name}"] = {
                        "verdicts": verdicts(one, method, cfg["decision"]), **one
                    }  # fmt: skip
        out["datasets"][ds] = {"primary": SCALES[mode][0], **res}
    if step == "choose":
        out |= choose({ds: r[r["primary"]] for ds, r in out["datasets"].items()})
    return out


def show(res: dict[str, Any]) -> None:
    print(f"method: {res['method']} {json.dumps(res.get('score', {}))}")
    for ds, r in res["datasets"].items():
        s = r[r["primary"]]
        print(f"## {ds} ({r['primary']}) {json.dumps(s.get('verdicts', {}))}")
        for k, x in s["ratios"].items():
            ci = "[{:.3f}, {:.3f}]".format(*x["ci95"]) if x["ci95"] else "-"
            print(f"  {k:32s} {x['value']:.3f} {ci}")
        for k, x in s["means"].items():
            if k.startswith(("te.", "d_te.", "gain.", "rho.", "bare_is", "reread.", "words.")):
                print("  {:32s} {:.3f} [{:.3f}, {:.3f}]".format(k, x["mean"], *x["ci95"]))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--step", choices=("choose", "rotation", "trio"), required=True)
    a = p.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    folder = a.results / "analysis"
    out = folder / f"{a.step}.json"
    if out.exists():
        raise SystemExit(f"{out} exists: results are never overwritten")
    method = ""
    if a.step != "choose":
        method = json.loads((folder / "choose.json").read_text())["method"]
    res = analyze(cfg, a.config.parent, a.results, a.step, method)
    folder.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    show(res)


if __name__ == "__main__":
    main()
