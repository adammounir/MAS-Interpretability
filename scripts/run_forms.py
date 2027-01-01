"""P-020: stated against derived answers, one model per run (docs/decisions.md).

python -m scripts.run_forms --config experiments/configs/p020_forms.yaml --results results/p020 \\
    --run <run name>

One forward pass per input, no generation. For each input: log P of the first token of the answers
X and Y (all spellings), and which of the two the most probable token starts (-1: neither).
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

import yaml

from masinterp.fever import save_rows
from masinterp.forms import code_hash, inputs, make_items, options
from masinterp.llm.constrained import ConstrainedBackend
from scripts.run_relay import git


class FormsBackend(ConstrainedBackend):
    def read(self, prompts: Sequence[str], answers: Sequence[tuple[str, str]]) -> list[tuple]:
        """(log P(X), log P(Y), top) at the point where the spellings of the answers part."""
        torch = self.torch
        table = []
        for p, pair in zip(prompts, answers, strict=True):
            words = [options(a) for a in pair]
            ids, nxt = self.branch(self.join(p, ""), [w for ws in words for w in ws])
            table.append((ids, nxt[: len(words[0])], nxt[len(words[0]) :]))

        def fn(chunk: list) -> list[tuple]:
            with torch.inference_mode():
                enc = self._pad([list(ids) for ids, *_ in chunk])
                logits = self.model(**enc, logits_to_keep=1).logits[:, -1].float()
            logp = torch.log_softmax(logits, dim=-1)
            best = logp.argmax(-1).tolist()
            out = []
            for row, top, (_, *sides) in zip(logp, best, chunk, strict=True):
                lx, ly = (float(torch.logsumexp(row[list(s)], 0)) for s in sides)
                out.append((lx, ly, next((k for k, s in enumerate(sides) if top in s), -1)))
            return out

        return self._batched(table, lambda x: len(x[0]), fn)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--n", type=int, help="smoke test: this many items per family")
    a = p.parse_args()
    commit = git("rev-parse", "HEAD")
    if os.environ.get("EXPECT_COMMIT", commit) != commit:
        raise SystemExit(f"submitted for {os.environ['EXPECT_COMMIT']}, the checkout is {commit}")
    cfg = yaml.safe_load(a.config.read_text())
    run = {**cfg["defaults"], **cfg["runs"][a.run]}
    if a.n:
        run |= {"n_items": a.n, "part": "smoke"}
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
    b = FormsBackend(run["model"], run["load"], run["batch_size"])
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

    log(f"{run['model']} loaded")
    for family in run["families"]:
        items = make_items(family, run["n_items"], cfg["seed"], run["part"])
        save_rows(out / f"items.{family}.jsonl", (asdict(i) for i in items))
        asked = list(inputs(items))
        got = b.read([b.render(m) for *_, m in asked], [i.answers for i, *_ in asked])
        rows: dict[str, dict[str, Any]] = {i.id: {} for i in items}
        for (i, c, _), r in zip(asked, got, strict=True):
            rows[i.id][c.name] = [round(r[0], 4), round(r[1], 4), r[2]]
        save_rows(out / f"answers.{family}.jsonl", ({"id": k, "cells": v} for k, v in rows.items()))
        log(f"{family}: {len(asked)} inputs")  # progress only: results are read by the analysis
    meta["seconds"] = round(time.time() - t0, 1)
    if torch.cuda.is_available():
        meta["max_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    (out / f"run_meta.{job}.json").write_text(json.dumps(meta, indent=1))
    (out / "DONE").write_text(commit + "\n")
    log(f"done, {meta.get('max_gpu_gb')} GB")


if __name__ == "__main__":
    main()
