"""Runs one P-007 relay run (one dataset, one model permutation). Resumes if it was interrupted.

python scripts/run_relay.py --config experiments/configs/p007_relay.yaml --run <run name>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import yaml

from masinterp.llm.hf import HFBackend
from masinterp.relay import PROTOCOL_VERSION, run_relay
from masinterp.tasks import load_items


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--n", type=int, help="smoke test: fewer questions (use another --results)")
    a = p.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    if cfg["protocol_version"] != PROTOCOL_VERSION:
        raise SystemExit(f"config protocol {cfg['protocol_version']}, code {PROTOCOL_VERSION}")
    run = {**cfg["defaults"], **cfg["runs"][a.run]}
    if a.n is not None:
        run["n"] = a.n
    trio = cfg["trios"][run["trio"]]
    s = run["perm"]
    m = [trio[(k + s) % 3] for k in range(3)]
    models = [m[0], m[1], m[0], m[2]]  # A, B, D, C: the second relay uses the model of A
    items, source = load_items(run["dataset"], run["question_set"], run["n"], cfg["seed"])
    resolved = {
        "run": a.run, **run, "models": models, "seed": cfg["seed"], "source": source,
        "protocol_version": PROTOCOL_VERSION,
        "qids_sha256": hashlib.sha256("\n".join(i.qid for i in items).encode()).hexdigest(),
    }  # fmt: skip
    out = a.results / a.run
    out.mkdir(parents=True, exist_ok=True)
    cfg_path = out / "config.resolved.json"
    if cfg_path.exists() and json.loads(cfg_path.read_text()) != resolved:
        raise SystemExit(f"{cfg_path}: this run exists with another configuration")
    cfg_path.write_text(json.dumps(resolved, indent=1))
    t0 = time.time()
    metas = run_relay(
        items, models, lambda mid: HFBackend(mid, run["load"], run["batch_size"]),
        out / "cells", run["template"], run["max_new_tokens"], lambda x: print(x, flush=True),
    )  # fmt: skip
    import torch
    import transformers

    meta = {
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.machine(),
        "job": os.environ.get("SLURM_JOB_ID"),
        "seconds": round(time.time() - t0, 1),
        "backends": metas,
    }
    name = f"run_meta.{meta['job'] or int(t0)}.json"  # one file per job, so a resume keeps them all
    (out / name).write_text(json.dumps(meta, indent=1))
    (out / "DONE").write_text(meta["git_commit"] + "\n")
    print(f"done in {meta['seconds']} s")


if __name__ == "__main__":
    main()
