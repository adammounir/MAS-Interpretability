"""P-021: delay the reading of an answer by some layers, one model per run (docs/decisions.md).

python -m scripts.run_race --config experiments/configs/p021_race.yaml --results results/p021 \\
    --run <run name>

For each input and each layer k of the grid, the gated term can be read by later tokens only from
layer k on. Stored: log P of the first token of X (stated), Y (the other source) and Z.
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
from masinterp.forms import options
from masinterp.llm.constrained import ConstrainedBackend
from masinterp.race import code_hash, grid, make, term, text
from masinterp.whitebox.gate import Gate, token_span
from scripts.run_relay import git


class RaceBackend(ConstrainedBackend):
    def __init__(self, model_id: str, load: str, batch_size: int) -> None:
        super().__init__(model_id, load, batch_size)
        self.gate = Gate(self.model)

    def span(self, prompt: str, chars: tuple[int, int], ids: Sequence[int]) -> tuple[int, int]:
        enc = self.tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
        a, b = token_span(enc["offset_mapping"], *chars)
        if list(ids[:b]) != enc["input_ids"][:b]:
            raise RuntimeError("the gated tokens are not those of the input")
        return a, b

    def read(self, rows: Sequence[tuple]) -> list[list[float]]:
        """`rows`: (token ids, next tokens per answer, gates)."""
        torch = self.torch

        def fn(chunk: list) -> list[list[float]]:
            enc = self._pad([list(ids) for ids, *_ in chunk])
            logp = torch.log_softmax(self.gate.logits(enc, [g for *_, g in chunk]), dim=-1)
            return [
                [round(float(torch.logsumexp(row[list(s)], 0)), 4) for s in sides]
                for row, (_, sides, _) in zip(logp, chunk, strict=True)
            ]

        return self._batched(rows, lambda x: len(x[0]), fn)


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
    path, resolved_text = out / "config.resolved.json", json.dumps(resolved, indent=1)
    if path.exists() and path.read_text() != resolved_text:
        raise SystemExit(f"{path}: this run exists with other settings")
    path.write_text(resolved_text)

    import torch
    import transformers

    t0 = time.time()
    b = RaceBackend(run["model"], run["load"], run["batch_size"])
    n_layers = b.gate.n_layers
    ks = [*range(0, n_layers, run["step"]), n_layers]
    job = os.environ.get("SLURM_JOB_ID") or f"local-{int(t0)}"
    meta: dict[str, Any] = {
        "git_commit": commit,
        "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.machine(),
        "job": job, "n_layers": n_layers, "layers": ks, "backend": b.meta,
    }  # fmt: skip

    def log(line: str) -> None:
        print(f"[{time.time() - t0:7.0f} s] {line}", flush=True)

    log(f"{run['model']} loaded, {n_layers} layers, gates at {ks}")
    for family in run["families"]:
        done = out / f"race.{family}.jsonl"
        if done.exists():  # a job that starts again keeps the finished families
            continue
        items = make(family, run["n_items"], cfg["seed"], run["part"])
        save_rows(out / f"items.{family}.jsonl", (asdict(r) for r in items))
        keys, rows = [], []
        for r in items:
            sides = [options(w) for w in r.answers()]
            flat = [w for s in sides for w in s]
            for x in grid(r):
                prompt = b.render(text(r, x))
                ids, nxt = b.branch(b.join(prompt, ""), flat)
                at, groups = 0, []
                for s in sides:
                    groups.append(tuple(nxt[at : at + len(s)]))
                    at += len(s)
                span = b.span(prompt, term(r, x, prompt), ids) if x.gated else None
                for k in ks if span else [0]:
                    keys.append((r.item.id, x.name, k))
                    rows.append((ids, tuple(groups), ((span, k),) if span and k else ()))
        got = b.read(rows)
        table: dict[str, dict[str, dict[int, list[float]]]] = {}
        for (i, name, k), v in zip(keys, got, strict=True):
            table.setdefault(i, {}).setdefault(name, {})[k] = v
        save_rows(done, ({"id": i, "inputs": t} for i, t in table.items()))
        log(f"{family}: {len(rows)} passes")
    meta["seconds"] = round(time.time() - t0, 1)
    if torch.cuda.is_available():
        meta["max_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    (out / f"run_meta.{job}.json").write_text(json.dumps(meta, indent=1))
    (out / "DONE").write_text(commit + "\n")
    log(f"done, {meta.get('max_gpu_gb')} GB")


if __name__ == "__main__":
    main()
