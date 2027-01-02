"""Analysis of P-022: python -m scripts.analyze_caveat --config <yaml> --results results/p022"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from masinterp.caveat import LAYOUTS, make_items
from masinterp.caveat_analysis import analyse, conclude
from masinterp.fever import read_rows


def merged(folder: Path, kind: str, layouts: tuple[str, ...], ids: list[str]) -> list[dict]:
    rows: list[dict] = [{} for _ in ids]
    for layout in layouts:
        part = read_rows(folder / f"{kind}.{layout}.jsonl")
        if [r["id"] for r in part] != ids:
            raise SystemExit(f"{folder.name}, {kind}.{layout}: other items than expected")
        for row, r in zip(rows, part, strict=True):
            row |= r["cells"]
    return rows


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
        items = make_items(used["n_items"], used["seed"], used["part"])
        if [r["id"] for r in read_rows(folder / "items.jsonl")] != [i.id for i in items]:
            raise SystemExit(f"{run}: other items than stored")
        ids = [i.id for i in items]
        use = merged(folder, "use", LAYOUTS, ids)
        memory = merged(folder, "memory", ("none", "near", "far"), ids[: used["n_memory"]])
        table[run] = analyse(items, use, memory, cfg["analysis"], cfg["seed"])
        table[run]["level"] = json.loads((folder / "level.json").read_text())
    out = {"conclusion": conclude(table, cfg["analysis"]), "runs": table}
    (a.results / "analysis").mkdir(exist_ok=True)
    (a.results / "analysis" / "caveat.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["conclusion"]))
    for run, t in table.items():
        v, m = t["values"], t["memory"]
        text = " | ".join(
            f"{o} " + " ".join(f"{v[f'F.{o}.{x}']['mean']:.2f}" for x in LAYOUTS)
            + f" kept {v[f'F.kept.{o}.far']['mean']:.2f}"
            + f" say {m[f'say.{o}.far']['mean']:.2f} who {m[f'who.{o}.far']['mean']:.2f}"
            for o in ("before", "after")
        )  # fmt: skip
        print(f"{run:13s} level {t['level']['level']} mass {t['mass']:.2f} {text} | "
              f"{t['verdict']} | {t['second']}")  # fmt: skip


if __name__ == "__main__":
    main()
