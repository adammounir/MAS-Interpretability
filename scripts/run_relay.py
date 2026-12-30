"""Runs one relay run (one dataset, one rotation of the models). Resumes if it was interrupted.

python scripts/run_relay.py --config experiments/configs/p007_relay.yaml --run <run name>
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml

from masinterp.coupled import half, reading_gap
from masinterp.debate import DEBATES, run_debate
from masinterp.llm.hf import HFBackend
from masinterp.relay import COUPLED, DESIGNS, Sampling, import_cells, run_relay
from masinterp.tasks import load_items


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()


def choose_models(cfg: dict[str, Any], run: dict[str, Any], results: Path) -> list[str] | None:
    """Models of A, B, D, C (relay designs) or of agents 1, 2, 3 (debates). None: P-011 has fewer
    trios than planned because a family failed its preflight."""
    if "trio_index" in run:  # P-011: each family once in every role
        chosen = Path(cfg.get("families_from", results)) / "families.json"
        fam = json.loads(chosen.read_text())["passed"]
        k, n = run["trio_index"], len(fam)
        if k >= n:
            return None
        a, b, c = (fam[(k + step) % n] for step in cfg["trio_steps"])
        return [a, b, a, c]
    trio = cfg["trios"][run["trio"]]
    m = [trio[(k + run["perm"]) % 3] for k in range(3)]
    return m if cfg["design"] in DEBATES else [m[0], m[1], m[0], m[2]]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--n", type=int, help="smoke test: fewer questions (use another --results)")
    a = p.parse_args()
    commit = git("rev-parse", "HEAD")
    if os.environ.get("EXPECT_COMMIT", commit) != commit:
        raise SystemExit(f"submitted for {os.environ['EXPECT_COMMIT']}, the checkout is {commit}")
    cfg = yaml.safe_load(a.config.read_text())
    design = (DESIGNS | DEBATES)[cfg["design"]]
    if cfg["protocol_version"] != design.protocol_version:
        raise SystemExit(
            f"config protocol {cfg['protocol_version']}, code {design.protocol_version}"
        )
    run = {**cfg["defaults"], **cfg["runs"][a.run]}
    if a.n is not None:
        run["n"] = a.n
    models = choose_models(cfg, run, a.results)
    if models is None:
        print(f"{a.run}: no such trio, a family failed its preflight")
        return
    items, source = load_items(run["dataset"], run["question_set"], run["n"], cfg["seed"])
    if run.get("half"):  # P-015: only the questions that were never used to choose the method
        items = [it for it in items if half(it.qid) == run["half"]]
    resolved = {
        "run": a.run, **run, "models": models, "seed": cfg["seed"], "source": source,
        "design": design.name, "design_sha256": design.sha256(),
        "protocol_version": design.protocol_version,
    }  # fmt: skip
    out = a.results / a.run
    out.mkdir(parents=True, exist_ok=True)
    text = {
        "config.resolved.json": json.dumps(resolved, indent=1),
        "items.jsonl": "".join(json.dumps(asdict(i), ensure_ascii=False) + "\n" for i in items),
    }
    for name, content in text.items():
        path = out / name
        if path.exists() and path.read_text() != content:
            raise SystemExit(f"{path}: this run exists with other questions, prompts or settings")
        path.write_text(content)

    imported = None
    if "import_run" in run:
        source = Path(cfg["import_results"]) / run["import_run"]
        imported = import_cells(source, resolved, text["items.jsonl"], out / "cells")

    import torch
    import transformers

    t0 = time.time()
    job = os.environ.get("SLURM_JOB_ID") or f"local-{int(t0)}"
    meta: dict[str, Any] = {
        "git_commit": commit,
        "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.machine(),
        "job": job,
        "backends": [],
        "imported": imported,
    }

    def save_meta() -> None:  # written at the start and at every model load: kept if the job dies
        meta["seconds"] = round(time.time() - t0, 1)
        (out / f"run_meta.{job}.json").write_text(json.dumps(meta, indent=1))

    def make_backend(model_id: str) -> HFBackend:
        backend = HFBackend(model_id, run["load"], run["batch_size"])
        meta["backends"].append(backend.meta)
        save_meta()
        return backend

    save_meta()
    if cfg["design"] in DEBATES:
        run_debate(
            design, items, models, make_backend, out / "cells", run["max_new_tokens"],
            lambda x: print(x, flush=True),
        )  # fmt: skip
    else:
        run_relay(
            design, items, models, make_backend, out / "cells", run["template"],
            run["max_new_tokens"], lambda x: print(x, flush=True),
            Sampling(run["temperature"], run["draw"], cfg["seed"]) if "draw" in run else None,
        )  # fmt: skip
    save_meta()
    if design in COUPLED:
        gap, limit = reading_gap(out / "cells", design.mode)
        print(f"{a.run}: mean difference with the saved reading {gap:.4f}")
        if a.n and gap > limit:
            raise SystemExit("test failed: the saved readings are not found again")
    (out / "DONE").write_text(commit + "\n")
    print(f"done in {meta['seconds']} s")


if __name__ == "__main__":
    main()
