"""Unit tests of helpers of `notebooks/debate_phase1_cluster.ipynb`, run from its source.

Offline, no model. Covers the batching of HFAgent.score (BATCH_MODE, with a fake tokenizer), the
statistics of the metrics cell (sign-flip permutation test, Holm adjustment) and the byte
identity of the protocol-v2 prompt.
"""

from __future__ import annotations

import ast
import gc
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

NB = Path(__file__).resolve().parents[1] / "notebooks" / "debate_phase1_cluster.ipynb"
# TEMPLATE_SHA of protocol v2 (= v1 without evidence): mock run of the notebook at commit 21450b2
V2_TEMPLATE_SHA = "4e0e6e70478c302e9671a63683b5741be43b995c8c69f0cef9512e20922b0e62"


def _code_cells() -> list[str]:
    nb = json.loads(NB.read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def _cell_defining(name: str) -> str:
    for src in _code_cells():
        tree = ast.parse(src)
        if any(isinstance(n, ast.FunctionDef | ast.ClassDef) and n.name == name for n in tree.body):
            return src
    raise LookupError(name)


def _load(names: list[str], ns: dict[str, Any]) -> dict[str, Any]:
    """Executes only the top-level definitions `names` of the notebook in the namespace ns."""
    for name in names:
        tree = ast.parse(_cell_defining(name))
        node = next(
            n for n in tree.body if isinstance(n, ast.FunctionDef | ast.ClassDef) and n.name == name
        )
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(NB), "exec"), ns)
    return ns


def _derive_seed(base_seed: int, *keys: object) -> int:
    digest = hashlib.sha256(json.dumps([base_seed, *keys], default=str).encode()).digest()
    return int.from_bytes(digest[:8], "little")


class FakeTokenizer:
    """One token per whitespace-separated word."""

    def __call__(self, texts: list[str], add_special_tokens: bool = False) -> dict[str, list]:
        return {"input_ids": [t.split() for t in texts]}


def _fake_agent(mode: str, max_batch: int | None = None) -> tuple[Any, list[list[str]]]:
    ns = _load(
        ["chunk_end", "plan_batches", "_is_oom", "_empty_cache", "HFAgent"],
        {
            "np": np,
            "gc": gc,
            "json": json,
            "time": time,
            "MODE": "mock",
            "DEVICE": "none",
            "BATCH_MODE": mode,
        },
    )
    agent = object.__new__(ns["HFAgent"])
    agent.tok = FakeTokenizer()
    calls: list[list[str]] = []

    def forward(texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        if max_batch is not None and len(texts) > max_batch:
            raise RuntimeError("CUDA out of memory (fake)")
        calls.append(list(texts))
        return np.array([float(len(t.split())) for t in texts]), np.ones(len(texts))

    agent._forward = forward
    return agent, calls


def test_plan_batches_modes() -> None:
    ns = _load(["chunk_end", "plan_batches"], {})
    n_tok = [5, 3, 5, 7, 3, 3]
    # sorted by decreasing length (stable): 3 (7), 0 (5), 2 (5), 1 (3), 4 (3), 5 (3)
    assert ns["plan_batches"](n_tok, 2, "padded") == [[3, 0], [2, 1], [4, 5]]
    assert ns["plan_batches"](n_tok, 2, "bucketed") == [[3], [0, 2], [1, 4], [5]]
    assert ns["plan_batches"](n_tok, 2, "single") == [[3], [0], [2], [1], [4], [5]]
    assert ns["plan_batches"](n_tok, 8, "bucketed") == [[3], [0, 2], [1, 4, 5]]


def test_score_bucketed_never_pads() -> None:
    agent, calls = _fake_agent("bucketed")
    texts = ["a b c", "a b", "x y z", "a b c", "p q", "r s", "t u", "one"]
    reqs = [{"text": t} for t in texts]
    lo, mass, stats = agent.score(reqs, 2)
    # one token length per batch, deduplicated, every prompt scored, results mapped to their prompt
    assert all(len({len(t.split()) for t in batch}) == 1 for batch in calls)
    assert all(len(batch) <= 2 for batch in calls)
    assert sorted(t for b in calls for t in b) == sorted(set(texts))
    assert lo.tolist() == [float(len(t.split())) for t in texts]
    assert stats["batch_mode"] == "bucketed" and stats["n_batches"] == len(calls)


def test_score_padded_default_and_single() -> None:
    agent, calls = _fake_agent("padded")
    texts = ["a b c", "a b", "x y z w", "p q"]
    agent.score([{"text": t} for t in texts], 2)
    # length-sorted chunks, as before BATCH_MODE existed
    assert calls == [["x y z w", "a b c"], ["a b", "p q"]]
    agent, calls = _fake_agent("single")
    agent.score([{"text": t} for t in texts], 8)
    assert all(len(b) == 1 for b in calls) and len(calls) == 4


def test_score_halves_batch_after_oom() -> None:
    agent, calls = _fake_agent("padded", max_batch=2)
    texts = [f"w{k} " * (k + 1) for k in range(7)]
    lo, _, stats = agent.score([{"text": t} for t in texts], 8)
    assert stats["n_oom"] == 2 and stats["final_batch_size"] == 2
    assert lo.tolist() == [float(k + 1) for k in range(7)]


def test_holm() -> None:
    ns = _load(["holm"], {"np": np})
    adj = ns["holm"]([0.01, 0.04, 0.03, 0.005, float("nan")])
    assert np.allclose(adj[:4], [0.03, 0.06, 0.06, 0.02])
    assert math.isnan(adj[4])
    assert np.allclose(ns["holm"]([0.5, 0.9]), [1.0, 1.0])


def test_signflip_p() -> None:
    ns = _load(["signflip_p"], {"np": np, "derive_seed": _derive_seed, "SEED": 0, "N_PERM": 10000})
    p = ns["signflip_p"]
    assert p(np.zeros(10), "zeros") == 1.0
    assert math.isnan(p(np.array([]), "empty"))
    # only 2 of the 2^30 sign vectors are as extreme
    assert p(np.ones(30), "all-positive") == 1 / 10001
    rng = np.random.default_rng(1)
    d = rng.choice([-1.0, 0.0, 1.0], size=200)
    assert p(d, "k") == p(d, "k")  # seeded
    assert 0.0 < p(d - d.mean(), "centred") <= 1.0
    assert p(d, "k", n_perm=200) == p(d, "k", n_perm=200)


def test_v2_prompt_is_protocol_v2() -> None:
    ns: dict[str, Any] = {
        "json": json,
        "DATASET": "builtin",
        "PROMPT_VARIANT": "v2",
        "PROTOCOL_VERSION": 2,
        "EVIDENCE_LABEL": {"builtin": "Evidence"},
        "sha256_text": lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest(),
    }

    def check(cond: bool, msg: str) -> None:
        if not cond:
            raise ValueError(msg)

    ns["_check"] = check
    exec(compile(_cell_defining("build_messages"), str(NB), "exec"), ns)
    assert ns["TEMPLATE_SHA"] == V2_TEMPLATE_SHA
    item = {"question": "Is it?", "passage": None}
    user = ns["build_messages"](
        item, 2, [("Agent 2", 1, "Yes"), ("Agent 3", 1, "No")], [(0, "No"), (1, "Yes")], 0
    )[-1]["content"]
    assert user == (
        "Question: Is it?\nAnswers of other agents:\n- Agent 2 (round 1): Yes\n"
        "- Agent 3 (round 1): No\nYour previous answers: No (round 0), Yes (round 1)\n"
        "Taking these answers into account, what is your answer? Answer with Yes or No."
    )
    assert len(ns["build_messages"](item, 1, [], [], 0)) == 10  # system + 4 examples + question
