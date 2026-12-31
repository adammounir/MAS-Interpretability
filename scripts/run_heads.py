"""P-019: heads that carry a peer's influence, one receiving model per run (docs/decisions.md).

python -m scripts.run_heads --config experiments/configs/p019_heads.yaml --results results/p019 \\
    --run <run name>

discovery claims: gradient screen of every head, exact patching of the best ones -> a ranking
test claims: sufficiency and necessity of the first k% of the ranking, against random heads of the
same layers and against the heads of the other aspect; then the two situations of H5
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from collections.abc import Iterator, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from masinterp.fever import LABELS, Claim, load_claims, prompt_hash, save_rows
from masinterp.fever_analysis import spearman
from masinterp.peer_pairs import ASPECTS, pairs, situations
from masinterp.seeds import derive_seed
from masinterp.whitebox.heads import (
    HeadBackend,
    HeadReader,
    common_suffix,
    random_heads,
    top,
)
from scripts.run_relay import git


def split_claims(claims: Sequence[Claim], n_discovery: int) -> tuple[list[Claim], list[Claim]]:
    """No page of the discovery claims is used in the test."""
    first = list(claims[:n_discovery])
    pages = {c.cluster for c in first}
    return first, [c for c in claims[n_discovery:] if c.cluster not in pages]


class Lab:
    """Batches of encoded inputs of one model."""

    def __init__(self, backend: Any, batch_size: int) -> None:
        self.b, self.batch_size = backend, batch_size
        self.reader: HeadReader | None = None
        self.answers: tuple[int, ...] | None = None

    def encode(self, inputs: Sequence[list[dict[str, str]]]) -> list[tuple[int, ...]]:
        ids, answers = self.b.encode([self.b.render(m) for m in inputs], LABELS)
        if self.answers not in (None, answers):
            raise RuntimeError("the answers start with other tokens in some inputs")
        self.answers = answers
        return ids

    def prepare(self, everything: Sequence[tuple[int, ...]]) -> int:
        n = common_suffix(everything)
        if n < 5:
            raise RuntimeError(f"the inputs share only {n} last tokens")
        self.reader = HeadReader(self.b.model, self.answers, n)
        return n

    def batches(self, *seqs: Sequence[tuple[int, ...]], size: int = 0) -> Iterator[Any]:
        """Indices and one padded batch per list; the lists are read in the same order."""
        order = sorted(range(len(seqs[0])), key=lambda k: max(len(s[k]) for s in seqs))
        size = size or self.batch_size
        for a in range(0, len(order), size):
            idx = order[a : a + size]
            yield idx, *(self.b._pad([list(s[k]) for k in idx]) for s in seqs)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--n", type=int, help="smoke test: this many discovery and test claims")
    a = p.parse_args()
    commit = git("rev-parse", "HEAD")
    if os.environ.get("EXPECT_COMMIT", commit) != commit:
        raise SystemExit(f"submitted for {os.environ['EXPECT_COMMIT']}, the checkout is {commit}")
    cfg = yaml.safe_load(a.config.read_text())
    run = {**cfg["defaults"], **cfg["runs"][a.run]}
    if a.n:
        run |= {"n_discovery": a.n, "n_test": a.n, "n_exact": 6, "n_check": 4}
    out = a.results / a.run
    out.mkdir(parents=True, exist_ok=True)
    resolved = {"run": a.run, **run, "seed": cfg["seed"], "prompt_sha256": prompt_hash()}
    path, text = out / "config.resolved.json", json.dumps(resolved, indent=1)
    if path.exists() and path.read_text() != text:
        raise SystemExit(f"{path}: this run exists with other settings")
    path.write_text(text)

    n_all = run["n_discovery"] + 2 * run["n_test"]
    disc, test = split_claims(load_claims("evaluation", 1, n_all, cfg["seed"]), run["n_discovery"])
    test = test[: run["n_test"]]
    used = [("discovery", c) for c in disc] + [("test", c) for c in test]
    save_rows(out / "claims.jsonl", ({"set": s, **asdict(c)} for s, c in used))

    import torch
    import transformers

    t0 = time.time()
    lab = Lab(HeadBackend(run["model"], run["load"], run["batch_size"]), run["batch_size"])
    job = os.environ.get("SLURM_JOB_ID") or f"local-{int(t0)}"
    meta: dict[str, Any] = {
        "git_commit": commit,
        "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.machine(),
        "job": job, "backend": lab.b.meta,
    }  # fmt: skip

    def log(text: str) -> None:
        print(f"[{time.time() - t0:7.0f} s] {text}", flush=True)

    def encoded(claims: Sequence[Claim], aspect: str) -> tuple[list, list, np.ndarray]:
        x = pairs(claims, aspect)
        return lab.encode([c for c, _, _ in x]), lab.encode([d for _, d, _ in x]), np.array(
            [s for *_, s in x], dtype=float
        )  # fmt: skip

    find = {x: encoded(disc, x) for x in ASPECTS}
    check = {x: encoded(test, x) for x in ASPECTS}
    cases = {k: lab.encode(v) for k, v in situations(test).items()}
    meta["suffix"] = lab.prepare(
        [i for s in (find, check) for c, d, _ in s.values() for i in (*c, *d)]
        + [i for v in cases.values() for i in v]
    )
    reader = lab.reader
    n_layers, n_heads = reader.n_layers, reader.n_heads
    log(f"{len(disc)} discovery and {len(test)} test claims, suffix {meta['suffix']} tokens, "
        f"{n_layers} x {n_heads} heads")  # fmt: skip

    def diff(logits: Any) -> np.ndarray:
        x = logits.float().cpu().numpy()
        return x[:, 0] - x[:, 1]

    # ---- discovery
    ranking: dict[str, list[tuple[int, int]]] = {}
    found: dict[str, Any] = {}
    means = [0.0] * n_layers
    seen = 0
    for x in ASPECTS:
        clean, corrupt, sign = find[x]
        score = np.zeros((n_layers, n_heads))
        for idx, a_enc, b_enc in lab.batches(clean, corrupt, size=run["screen_batch"]):
            _, z = reader.capture(a_enc)
            _, z0 = reader.capture(b_enc)
            s = reader.screen(b_enc, z).cpu().numpy()
            score += (s * sign[idx][:, None, None]).sum(0) / len(clean)
            seen += 2 * len(idx)
            means = [m + (u.float() + v.float()).sum(0, keepdim=True)
                     for m, u, v in zip(means, z, z0, strict=True)]  # fmt: skip
        best = top(score, run["n_exact"])
        rng = np.random.default_rng(derive_seed(cfg["seed"], "check", x))
        others = [h for h in reader.heads() if h not in set(best)]
        others = [others[k] for k in rng.choice(len(others), run["n_check"], replace=False)]
        exact = dict.fromkeys([*best, *others], 0.0)
        total = 0.0
        for idx, a_enc, b_enc in lab.batches(clean, corrupt):
            la, z = reader.capture(a_enc)
            lb = diff(reader.capture(b_enc)[0])
            total += ((diff(la) - lb) * sign[idx]).sum() / len(clean)
            for h in exact:
                e = (diff(reader.patched(b_enc, [h], z)) - lb) * sign[idx]
                exact[h] += float(e.sum()) / len(clean)
        after = [h for h in top(score, n_layers * n_heads) if h not in set(best)]
        ranking[x] = sorted(best, key=lambda h: -exact[h]) + after
        tested = [*best, *others]
        found[x] = {
            "effect": float(total),
            "screen": score.tolist(),
            "exact": [[*h, exact[h]] for h in tested],
            "ranking": ranking[x],
            "screen_vs_exact_spearman": spearman(
                np.array([score[h] for h in tested]), np.array([exact[h] for h in tested])
            ),
        }
        log(f"{x}: effect {total:.3f}, first heads {ranking[x][:5]}")
    means = [m / seen for m in means]
    (out / "discovery.json").write_text(json.dumps(found, indent=1))

    # ---- test: sufficiency and necessity
    size = {k: max(1, round(k / 100 * n_layers * n_heads)) for k in run["percents"]}
    rand = {(x, k, r): random_heads(n_layers, n_heads, ranking[x][: size[k]],
                                    derive_seed(cfg["seed"], "random heads", x, k, r))
            for x in ASPECTS for k in size for r in range(run["n_random"])}  # fmt: skip
    rows: list[dict[str, Any]] = []
    for x in ASPECTS:
        clean, corrupt, sign = check[x]
        other = ASPECTS[1 - ASPECTS.index(x)]
        sets = {"all": reader.heads()}
        for k, m in size.items():
            sets[f"own.{k}"], sets[f"other.{k}"] = ranking[x][:m], ranking[other][:m]
            sets |= {f"random{r}.{k}": rand[x, k, r] for r in range(run["n_random"])}
        for idx, a_enc, b_enc in lab.batches(clean, corrupt):
            la, za = reader.capture(a_enc)
            lb, zb = reader.capture(b_enc)
            got = {"clean": diff(la), "corrupt": diff(lb)}
            for name, heads in sets.items():
                got[f"put.{name}"] = diff(reader.patched(b_enc, heads, za))
                got[f"cut.{name}"] = diff(reader.patched(a_enc, heads, zb))
            for j, k in enumerate(idx):
                rows.append({"k": k, "aspect": x, "cluster": test[k].cluster,
                             **{c: float(v[j] * sign[k]) for c, v in got.items()}})  # fmt: skip
        log(f"{x}: {len(sets)} sets of heads tested")
    save_rows(out / "patching.jsonl", rows)

    # ---- H5: the same heads, set to their mean over the discovery inputs
    k5 = run["control_percent"]
    sets = {"none": []} | {x: ranking[x][: size[k5]] for x in ASPECTS}
    sets |= {f"random{r}": rand["stance", k5, r] for r in range(run["n_random"])}
    rows = []
    for name, ids in cases.items():
        for idx, enc in lab.batches(ids):
            got = {
                s: (reader.patched(enc, h, means) if h else reader.capture(enc)[0]).argmax(1)
                for s, h in sets.items()
            }
            for j, k in enumerate(idx):
                rows.append({"k": k, "situation": name, "cluster": test[k].cluster,
                             "gold": LABELS.index(test[k].label),
                             **{s: int(v[j]) for s, v in got.items()}})  # fmt: skip
    save_rows(out / "control.jsonl", rows)
    meta["seconds"] = round(time.time() - t0, 1)
    if torch.cuda.is_available():
        meta["max_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    (out / f"run_meta.{job}.json").write_text(json.dumps(meta, indent=1))
    (out / "DONE").write_text(commit + "\n")
    log(f"done, {meta.get('max_gpu_gb')} GB")


if __name__ == "__main__":
    main()
