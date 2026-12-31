"""P-018: one run (one rotation of the models). Resumes if it was interrupted.

python -m scripts.run_fever --config experiments/configs/p018_fever.yaml --results results/p018 \\
    --run <run name>

step `arms`: the debate with the evidence split, shared or absent, with and without exchange (H3)
step `influence`: the split debate, its re-runs without each unit, and the re-readings (H1, H2)
step `pilot`: `influence` without the re-readings, on training claims, and the gate
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml

from masinterp.composed import judge, read_again
from masinterp.fever import (
    ARMS,
    DELETIONS,
    LABELS,
    LAST,
    PROTOCOL,
    Claim,
    decide,
    load_claims,
    load_debates,
    play,
    prompt_hash,
    read_rows,
    support,
)
from masinterp.fever_analysis import EVIDENCE
from masinterp.llm.constrained import ConstrainedBackend
from masinterp.metrics.stats import cluster_bootstrap, interval
from scripts.run_relay import git


def read_claims(folder: Path) -> list[Claim]:
    return [
        Claim(**{**r, "evidence": tuple(r["evidence"])}) for r in read_rows(folder / "claims.jsonl")
    ]


def gate(folders: list[Path], n_boot: int, seed: int) -> dict[str, Any]:
    """Go / no-go of the plan: do the agents influence each other on this task? The total effect of
    a private sentence on the decision must be above 0, and each model must beat chance when it
    holds the two sentences. R is not computed here."""
    import numpy as np

    rows, clusters, right = [], [], []
    for f in folders:
        claims = read_claims(f)
        base = load_debates(f / "cells" / "base", ARMS, len(claims))
        again = load_debates(f / "cells" / "deletions", DELETIONS, len(claims))
        for k, c in enumerate(claims):
            final = base[ARMS[0].name][k][LAST]
            y = decide(final)
            te = [support(final, y) - support(again[f"{ARMS[0].name}-{u}"][k][LAST], y)
                  for u in EVIDENCE]  # fmt: skip
            rows.append([sum(te) / len(te)])
            clusters.append(c.cluster)
            right.append([LABELS[o.label] == c.label for o in base["shared.all"][k][0].values()])
    est, draws = cluster_bootstrap(np.array(rows), clusters, n_boot, seed)
    ci = interval(draws[:, 0])
    acc = np.mean(right, axis=0)
    return {
        "evidence_te": {"mean": float(est[0]), "ci95": ci},
        "accuracy_with_both_sentences": [float(x) for x in acc],
        "rows": len(rows),
        "pass": bool(ci[0] > 0 and acc.min() > 0.5),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--run")
    p.add_argument("--gate", action="store_true", help="read the finished pilots")
    p.add_argument("--n", type=int, help="smoke test: fewer claims (use another --results)")
    a = p.parse_args()
    commit = git("rev-parse", "HEAD")
    if os.environ.get("EXPECT_COMMIT", commit) != commit:
        raise SystemExit(f"submitted for {os.environ['EXPECT_COMMIT']}, the checkout is {commit}")
    cfg = yaml.safe_load(a.config.read_text())
    if cfg["protocol_version"] != PROTOCOL:
        raise SystemExit(f"config protocol {cfg['protocol_version']}, code {PROTOCOL}")
    if a.gate:
        pilots = [a.results / r for r, x in cfg["runs"].items() if x["step"] == "pilot"]
        if not all((f / "DONE").exists() for f in pilots):
            raise SystemExit("a pilot is not finished")
        res = gate(pilots, cfg["analysis"]["n_boot"], cfg["seed"])
        (a.results / "gate.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
        raise SystemExit(0 if res["pass"] else "gate refused: no influence run")
    run = {**cfg["defaults"], **cfg["runs"][a.run]}
    n = a.n or run["n"]
    trio = cfg["trios"][run["trio"]]
    models = [trio[(k + run["perm"]) % 3] for k in range(3)]
    claims = load_claims(run["question_set"], 2, n, cfg["seed"])
    resolved = {"run": a.run, **run, "n": n, "models": models, "seed": cfg["seed"],
                "protocol_version": PROTOCOL, "prompt_sha256": prompt_hash()}  # fmt: skip
    out = a.results / a.run
    out.mkdir(parents=True, exist_ok=True)
    for name, text in {
        "config.resolved.json": json.dumps(resolved, indent=1),
        "claims.jsonl": "".join(json.dumps(asdict(c), ensure_ascii=False) + "\n" for c in claims),
    }.items():
        path = out / name
        if path.exists() and path.read_text() != text:
            raise SystemExit(f"{path}: this run exists with other claims, prompts or settings")
        path.write_text(text)

    import torch
    import transformers

    t0 = time.time()
    job = os.environ.get("SLURM_JOB_ID") or f"local-{int(t0)}"
    meta: dict[str, Any] = {
        "git_commit": commit,
        "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.machine(),
        "job": job, "backends": {},
    }  # fmt: skip
    held: dict[str, Any] = {}

    def backend_of(agent: int) -> ConstrainedBackend:
        """One model on the GPU at a time."""
        name = models[agent - 1]
        if held.get("name") != name:
            if held:
                held.pop("backend").close()
            held["name"] = name
            held["backend"] = ConstrainedBackend(name, run["load"], run["batch_size"])
            meta["backends"][name] = held["backend"].meta
            (out / f"run_meta.{job}.json").write_text(json.dumps(meta, indent=1))
        return held["backend"]

    def log(text: str) -> None:
        print(f"[{time.time() - t0:7.0f} s] {text}", flush=True)

    cells, memo = out / "cells", {}
    if run["step"] == "arms":
        play(claims, ARMS, backend_of, cells / "arms", run["max_new_tokens"], log, memo)
    else:
        worlds = ARMS if run["step"] == "pilot" else ARMS[:1]
        base = play(claims, worlds, backend_of, cells / "base", run["max_new_tokens"], log, memo)
        play(claims, DELETIONS, backend_of, cells / "deletions", run["max_new_tokens"], log, memo)
        if run["step"] == "influence":
            readings = cells / "readings"
            read_again(claims, base, backend_of, readings, run["subsets"], cfg["seed"], log)
            judge(claims, base, backend_of(3), readings / "judge.jsonl")
    meta["seconds"] = round(time.time() - t0, 1)
    (out / f"run_meta.{job}.json").write_text(json.dumps(meta, indent=1))
    (out / "DONE").write_text(commit + "\n")
    print(f"done in {meta['seconds']} s")


if __name__ == "__main__":
    main()
