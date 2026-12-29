"""Step 0 of 2026-12-29 (docs/decisions.md): post hoc, on the finished runs of P-007 and P-009.

python -m scripts.analyze_relay_posthoc --config <yaml> --results results/p007
Writes <results>/analysis/posthoc_step0/summary.json and changes no other file.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from masinterp.relay import DESIGNS
from masinterp.relay_analysis import SCALES
from masinterp.relay_posthoc import STRATA, columns, summary, visibility
from scripts.analyze_relay import contrast_verdict, finished_runs


def analyze(cfg: dict, runs: dict[str, list[Path]]) -> dict[str, Any]:
    ch, main_scale = cfg["primary"]["channel"], cfg["primary"]["scale"]
    boot, out = (cfg["n_boot"], cfg["seed"]), {}
    for ds, folders in runs.items():
        res: dict[str, Any] = {}
        for scale in SCALES[DESIGNS[cfg["design"]].mode]:
            parts = {f.name: columns(f, ch, scale) for f in folders}
            sets = {"pooled": list(parts.values())}
            if scale == main_scale:
                sets |= {f"only:{k}": [v] for k, v in parts.items()}
                sets |= {
                    f"without:{k}": [v for j, v in parts.items() if j != k]
                    for k in parts
                    if len(parts) > 1
                }
            res[scale] = {}
            for name, chosen in sets.items():
                strata = {s: summary(chosen, s, *boot) for s in STRATA}
                for s in strata.values():
                    if "shares" in s:
                        s["q_verdict"] = contrast_verdict(
                            s["shares"]["contrast.frozen"], cfg["decision"]
                        )
                res[scale][name] = {
                    "visibility": visibility(strata["all"], strata["texts_differ"]),
                    "strata": strata,
                }
        out[ds] = res
    return out


def show(group: str, ds: str, scale: str, name: str, r: dict[str, Any]) -> str:
    s, d = r["strata"]["all"], r["strata"]["texts_differ"]
    if "means" not in s:
        return f"{group} {ds} {scale} {name}: too few questions"

    def f(x: dict, k: str = "mean") -> str:
        return f"{x[k]:.3f} [{x['ci95'][0]:.3f},{x['ci95'][1]:.3f}]"

    diff = f(d["means"]["win.credit"]) if "means" in d else "-"
    return (
        f"{group} {ds} {scale} {name}: Q {f(s['shares']['contrast.frozen'], 'share')} "
        f"{s['q_verdict']} | R {f(s['shares']['swap.frozen'], 'share')} | overlap "
        f"{f(s['means']['win.overlap'])} credit {f(s['means']['win.credit'])} differ {diff} "
        f"-> {r['visibility']}"
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    a = p.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    out = a.results / "analysis" / "posthoc_step0" / "summary.json"
    if out.exists():
        raise SystemExit(f"{out} exists: results are never overwritten")
    res = {g: analyze(cfg, finished_runs(cfg, a.results, g)) for g in ("main", *cfg["checks"])}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    for g, by_ds in res.items():
        for ds, by_scale in by_ds.items():
            for scale, sets in by_scale.items():
                for name, r in sets.items():
                    print(show(g, ds, scale, name, r), flush=True)


if __name__ == "__main__":
    main()
