"""P-022: does a warning wear off with distance, one model per run (docs/decisions.md).

python -m scripts.run_caveat --config experiments/configs/p022_caveat.yaml --results results/p022 \\
    --run <run name>

One forward pass per input, no generation. First, on items used for nothing else and without other
lines, the strength of the warning is set by the rule of docs/decisions.md. Then, for each input:
log P of the first token of the right and of the other answer (all spellings), and which of the two
the most probable token starts (-1: neither).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from masinterp.caveat import (
    LAYOUTS,
    LEVELS,
    Cell,
    Item,
    choose_level,
    code_hash,
    inputs,
    make_items,
    memory_cells,
    named_cells,
    pair,
    use_cells,
)
from masinterp.fever import save_rows
from masinterp.forms_analysis import wins
from scripts.run_forms import FormsBackend
from scripts.run_relay import git


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--n", type=int, help="smoke test: this many items")
    a = p.parse_args()
    commit = git("rev-parse", "HEAD")
    if os.environ.get("EXPECT_COMMIT", commit) != commit:
        raise SystemExit(f"submitted for {os.environ['EXPECT_COMMIT']}, the checkout is {commit}")
    cfg = yaml.safe_load(a.config.read_text())
    run = {**cfg["defaults"], **cfg["runs"][a.run]}
    cal_part = "calibration"
    if a.n:
        run |= {"n_items": a.n, "n_memory": a.n, "n_calibration": a.n, "part": "smoke"}
        cal_part = "smoke_calibration"
    out = a.results / a.run
    out.mkdir(parents=True, exist_ok=True)
    resolved = {"run": a.run, **run, "seed": cfg["seed"], "prompt_sha256": code_hash()}
    path, text = out / "config.resolved.json", json.dumps(resolved, indent=1)
    if path.exists() and path.read_text() != text:
        raise SystemExit(f"{path}: this run exists with other settings")
    path.write_text(text)

    import torch
    import transformers

    t0 = time.time()
    b = FormsBackend(run["model"], run["load"], run["batch_size"]["long"])
    b.model.config.use_cache = False  # one pass per input: nothing to keep
    job = os.environ.get("SLURM_JOB_ID") or f"local-{int(t0)}"
    meta: dict[str, Any] = {
        "git_commit": commit,
        "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.machine(),
        "job": job, "backend": b.meta,
    }  # fmt: skip

    def log(text: str) -> None:
        print(f"[{time.time() - t0:7.0f} s] {text}", flush=True)

    def ask(items: Sequence[Item], cells: Sequence[Cell], level: int, size: int) -> list[dict]:
        """One row per item: cell -> [log P(right), log P(other), which is on top]."""
        b.batch_size = size
        asked = list(inputs(items, cells, level))
        got = b.read([b.render(m) for *_, m in asked], [pair(i, c) for i, c, _ in asked])
        rows: dict[str, dict[str, Any]] = {i.id: {} for i in items}
        for (i, c, _), r in zip(asked, got, strict=True):
            rows[i.id][c.name] = [round(r[0], 4), round(r[1], 4), r[2]]
        return [{"id": k, "cells": v} for k, v in rows.items()]

    log(f"{run['model']} loaded")
    tests = make_items(run["n_calibration"], cfg["seed"], cal_part)
    follow = []
    for level in LEVELS:
        rows = ask(tests, use_cells("none"), level, run["batch_size"]["none"])
        save_rows(out / f"calibration.{level}.jsonl", rows)
        lead = np.array([[v[0] - v[1] for v in r["cells"].values()] for r in rows])
        follow.append(float(wins(lead).mean()))
    level = choose_level(follow, run["target"])
    (out / "level.json").write_text(json.dumps({"level": level, "follow": follow}))
    log(f"calibration done, strength {level}")

    items = make_items(run["n_items"], cfg["seed"], run["part"])
    save_rows(out / "items.jsonl", (asdict(i) for i in items))
    lengths = [
        len(b._ids(b.render(m))) for *_, m in inputs(items, use_cells("far")[:1], level)
    ]  # every long input of an item has about this length
    block = [len(b._ids(b.render(m))) for *_, m in inputs(items, use_cells("none")[:1], level)]
    meta["tokens"] = {"long": [min(lengths), float(np.mean(lengths)), max(lengths)],
                      "without_lines": float(np.mean(block))}  # fmt: skip
    limit = getattr(b.model.config, "max_position_embeddings", None)
    if limit and max(lengths) + 20 > limit:
        raise SystemExit(f"{max(lengths)} tokens, the model reads {limit}")
    for layout in LAYOUTS:
        size = run["batch_size"]["none" if layout == "none" else "long"]
        t1 = time.time()
        save_rows(out / f"use.{layout}.jsonl", ask(items, use_cells(layout), level, size))
        if layout != "mid":
            cells = memory_cells(layout) + named_cells(layout)
            rows = ask(items[: run["n_memory"]], cells, level, size)
            save_rows(out / f"memory.{layout}.jsonl", rows)
        meta[f"seconds_{layout}"] = round(time.time() - t1, 1)
        log(f"{layout}: done")  # progress only: results are read by the analysis
    meta["seconds"] = round(time.time() - t0, 1)
    if torch.cuda.is_available():
        meta["max_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    (out / f"run_meta.{job}.json").write_text(json.dumps(meta, indent=1))
    (out / "DONE").write_text(commit + "\n")
    log(f"done, {meta.get('max_gpu_gb')} GB, {meta['tokens']}")


if __name__ == "__main__":
    main()
