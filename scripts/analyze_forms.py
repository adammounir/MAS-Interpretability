"""Analysis of P-020: python -m scripts.analyze_forms --config <yaml> --results results/p020"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from masinterp.fever import read_rows
from masinterp.forms import make_items
from masinterp.forms_analysis import analyse, conclude


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    a = p.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    table: dict[str, dict] = {}
    for run in cfg["runs"]:
        folder = a.results / run
        if not (folder / "DONE").exists():
            raise SystemExit(f"{run} is not finished")
        used = json.loads((folder / "config.resolved.json").read_text())
        table[run] = {}
        for f in used["families"]:
            items = make_items(f, used["n_items"], used["seed"], used["part"])
            stored = [r["id"] for r in read_rows(folder / f"items.{f}.jsonl")]
            if stored != [i.id for i in items]:
                raise SystemExit(f"{run}, {f}: other items than stored")
            answers = {r["id"]: r["cells"] for r in read_rows(folder / f"answers.{f}.jsonl")}
            table[run][f] = analyse(f, items, answers, cfg["analysis"], cfg["seed"])
    out = {"conclusion": conclude(table, cfg["analysis"]), "runs": table}
    (a.results / "analysis").mkdir(exist_ok=True)
    (a.results / "analysis" / "forms.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["conclusion"]))
    for run, fams in table.items():
        for f, t in fams.items():
            m = t.get("able_items", {})
            cols = ("win0", "win0.peer", "win0.record", "gap0", "gap2", "win2")
            text = " ".join(f"{k} {m[k]['mean']:.3f}" for k in cols) if m else ""
            print(f"{run:13s} {f:8s} able {t['able']:.2f} mass {t['mass']:.2f} {text} | "
                  f"{t['verdict']} | {t['strength']}")  # fmt: skip


if __name__ == "__main__":
    main()
