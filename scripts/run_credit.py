"""P-014: attention and gradient credits on the saved messages of a finished relay run.

python -m scripts.run_credit --config experiments/configs/p014_credit.yaml --results results/p014 \\
    --run <run name>

C reads again, with its own prompt, the two message pairs already read in the source run: (A, B) and
(A, B_ind). Nothing is generated and the source run is only read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import time
from pathlib import Path
from typing import Any

import yaml

from masinterp.credit_analysis import ARMS
from masinterp.relay import DESIGNS, Item, build_messages, cell_path, message_text, read_jsonl
from masinterp.whitebox.credit import METHODS, CreditBackend, message_spans
from scripts.run_relay import git

MAX_GAP = {"yesno": 0.25, "open": 0.02}  # test only: mean |new - saved|, log-odds / probability


def readings(
    source: Path, n: int, backend: Any
) -> tuple[list[str], dict[str, list], dict, dict, str]:
    """Prompts of C in both arms, exactly as in the source run, with the place of each message; the
    values saved there; the hash of the files read; the mode."""
    cfg = json.loads((source / "config.resolved.json").read_text())
    design = DESIGNS[cfg["design"]]
    if not (source / "DONE").exists() or design.sha256() != cfg["design_sha256"]:
        raise SystemExit(f"{source}: not finished, or made by another design")
    items = [Item(**{**r, "aliases": tuple(r["aliases"])})
             for r in read_jsonl(source / "items.jsonl")[:n]]  # fmt: skip
    if len(items) != n:
        raise SystemExit(f"{source}: {len(items)} questions, {n} needed")
    files = {x: cell_path(source / "cells", "reason", x) for x in ("A", *ARMS.values())}
    text = {x: [message_text(r, "reason") for r in read_jsonl(p)[:n]] for x, p in files.items()}
    template = design.templates[cfg["template"]]
    key = "logodds" if design.mode == "yesno" else "logp"
    out: dict[str, list] = {}
    saved = {}
    for arm, second in ARMS.items():
        cell = next(c for c in design.cells if c.name == f"C|A+{second}")
        out[arm] = []
        rows = read_jsonl(cell_path(source / "cells", "reason", cell.name))[:n]
        saved[arm] = [r[key] for r in rows]
        for k, item in enumerate(items):
            shown = [(1, text["A"][k]), (2, text[second][k])]
            prompt = backend.render(build_messages(item, cell, shown, template))
            target = "" if design.mode == "yesno" else item.target
            out[arm].append((prompt, tuple(message_spans(prompt, shown, template)), target))
    sha = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files.values()}
    return [it.qid for it in items], out, saved, sha, design.mode


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--n", type=int, help="smoke test: fewer questions (use another --results)")
    a = p.parse_args()
    commit = git("rev-parse", "HEAD")
    if os.environ.get("EXPECT_COMMIT", commit) != commit:
        raise SystemExit(f"submitted for {os.environ['EXPECT_COMMIT']}, the checkout is {commit}")
    cfg = yaml.safe_load(a.config.read_text())
    run = {**cfg["defaults"], **cfg["runs"][a.run]}
    n = a.n or run["n"]
    source = Path(cfg["source_results"]) / run["source"]
    old = json.loads((source / "config.resolved.json").read_text())
    resolved = {"run": a.run, **run, "n": n, "model": old["models"][3], "load": old["load"],
                "source_design_sha256": old["design_sha256"], "methods": METHODS}  # fmt: skip
    out = a.results / a.run
    out.mkdir(parents=True, exist_ok=True)
    path, text = out / "config.resolved.json", json.dumps(resolved, indent=1)
    if path.exists() and path.read_text() != text:
        raise SystemExit(f"{path}: this run exists with other settings")
    path.write_text(text)

    import torch
    import transformers

    t0 = time.time()
    backend = CreditBackend(resolved["model"], resolved["load"], run["batch_size"])
    qids, todo, saved, sha, mode = readings(source, n, backend)
    job = os.environ.get("SLURM_JOB_ID") or f"local-{int(t0)}"
    meta = {
        "git_commit": commit,
        "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.machine(),
        "job": job,
        "backend": backend.meta,
        "source_cells_sha256": sha,
    }
    (out / f"run_meta.{job}.json").write_text(json.dumps(meta, indent=1))
    for arm, x in todo.items():
        target = out / f"{arm}.jsonl"
        if target.exists():
            continue
        t1 = time.time()
        rows = [
            {"qid": q, "value": v, "credit": c, "tokens": k}
            for q, (v, c, k) in zip(qids, backend.credits(x), strict=True)
        ]
        tmp = target.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
        tmp.rename(target)
        scale = (lambda x: x) if mode == "yesno" else math.exp
        gap = sum(abs(scale(r["value"]) - scale(v)) for r, v in zip(rows, saved[arm], strict=True))
        gap /= n
        print(
            f"{a.run} {arm:6s} {len(rows)} rows {time.time() - t1:6.1f} s, "
            f"mean difference with the saved reading {gap:.4f}",
            flush=True,
        )
        if a.n and gap > MAX_GAP[mode]:
            raise SystemExit(f"test failed: the saved readings are not found again ({gap:.4f})")
    meta["seconds"] = round(time.time() - t0, 1)
    if torch.cuda.is_available():
        meta["max_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    (out / f"run_meta.{job}.json").write_text(json.dumps(meta, indent=1))
    (out / "DONE").write_text(commit + "\n")
    print(f"done in {meta['seconds']} s, {meta.get('max_gpu_gb')} GB")


if __name__ == "__main__":
    main()
