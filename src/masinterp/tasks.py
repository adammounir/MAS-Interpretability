"""Yes/no questions with an evidence text, read from the local Hugging Face cache (D-014, D-018)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from masinterp.llm.hf import local_snapshot
from masinterp.relay import Item
from masinterp.seeds import derive_seed

SOURCES: dict[str, dict[str, str | None]] = {
    "strategyqa": {"repo": "ChilleD/StrategyQA", "id": "qid", "evidence": "facts",
                   "evaluation": "train", "pilot": "test"},
    "boolq": {"repo": "google/boolq", "id": None, "evidence": "passage",
              "evaluation": "validation", "pilot": "train"},
}  # fmt: skip


def _norm(q: str) -> str:
    return " ".join(q.lower().split())


def _read(name: str, split: str) -> list[Item]:
    src = SOURCES[name]
    path = local_snapshot(str(src["repo"]), "dataset")
    files = sorted(path.glob(f"**/{split}-*.parquet"))
    if not files:
        raise FileNotFoundError(f"{name}: no parquet file for split {split!r} in {path}")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    items = []
    for k, row in enumerate(df.to_dict("records")):
        q = str(row["question"]).strip()
        q = q[0].upper() + q[1:]
        gold = row["answer"]
        if not isinstance(gold, bool | np.bool_):
            raise ValueError(f"{name}: label {gold!r} is not a boolean")
        qid = str(row[src["id"]]) if src["id"] else str(k)
        items.append(
            Item(
                f"{name}:{split}:{qid}",
                q if q.endswith("?") else q + "?",
                bool(gold),
                str(row[src["evidence"]]).strip(),
            )
        )
    if len({it.qid for it in items}) != len(items):
        raise ValueError(f"{name}: question ids are not unique")
    return items


def load_items(
    name: str, question_set: str, n: int, seed: int
) -> tuple[list[Item], dict[str, Any]]:
    """First `n` questions (0: all) of a seeded permutation of the evaluation or pilot split.
    Pilot questions never share their text with an evaluation question (D-022)."""
    src = SOURCES[name]
    items = _read(name, str(src[question_set]))
    if question_set == "pilot":
        seen = {_norm(it.question) for it in _read(name, str(src["evaluation"]))}
        items = [it for it in items if _norm(it.question) not in seen]
    items = [it for it in items if it.evidence]
    order = np.random.default_rng(derive_seed(seed, "relay", question_set, name)).permutation(
        len(items)
    )
    if n > len(items):
        raise ValueError(f"{name} [{question_set}]: {n} questions asked, {len(items)} available")
    chosen = [items[k] for k in order[: n or len(items)]]
    return chosen, {
        "repo": src["repo"],
        "split": src[question_set],
        "snapshot": local_snapshot(str(src["repo"]), "dataset").name,
        "available": len(items),
        "n": len(chosen),
    }
