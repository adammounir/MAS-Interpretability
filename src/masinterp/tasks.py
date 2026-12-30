"""Questions of P-007 (yes/no with an evidence text) and P-008 (open answers over two documents).

Everything is read from the local Hugging Face cache (D-014, D-018, D-024).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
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


N_PILOT = 150  # first questions of the pilot order, never used for a result


def _norm(q: str) -> str:
    return " ".join(q.lower().split())


def _cluster(text: str) -> str:
    return hashlib.sha256(_norm(text).encode()).hexdigest()[:16]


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
        ev = " ".join(str(row[src["evidence"]]).split())
        items.append(
            Item(
                f"{name}:{split}:{qid}",
                q if q.endswith("?") else q + "?",
                {"evidence": ev},
                gold=bool(gold),
                cluster=_cluster(ev),
            )
        )
    if len({it.qid for it in items}) != len(items):
        raise ValueError(f"{name}: question ids are not unique")
    return items


def _passages(item: Item) -> set[str]:
    text = item.docs.get("both") or item.docs["evidence"]
    return {_norm(x) for x in text.split(" | ")}


def unused(items: Sequence[Item], used: Sequence[Item]) -> list[Item]:
    """The items that share neither their question nor a passage with one of `used`, one per
    passage (P-016)."""
    questions = {_norm(it.question) for it in used}
    seen = {p for it in used for p in _passages(it)}
    out = []
    for it in items:
        here = _passages(it)
        if _norm(it.question) in questions or here & seen:
            continue
        questions.add(_norm(it.question))
        seen |= here
        out.append(it)
    return out


def _load_yesno(
    name: str, question_set: str, n: int, seed: int
) -> tuple[list[Item], dict[str, Any]]:
    """First `n` questions (0: all) of a seeded permutation of the evaluation or pilot split.
    Pilot questions never share their text with an evaluation question (D-022)."""
    src = SOURCES[name]
    fresh = question_set == "fresh"  # P-016: the pilot split without the pilot questions
    question_set = "pilot" if fresh else question_set
    items = _read(name, str(src[question_set]))
    if question_set == "pilot":
        seen = {_norm(it.question) for it in _read(name, str(src["evaluation"]))}
        items = [it for it in items if _norm(it.question) not in seen]
    items = [it for it in items if it.docs["evidence"]]
    order = np.random.default_rng(derive_seed(seed, "relay", question_set, name)).permutation(
        len(items)
    )
    items = [items[k] for k in order]
    if fresh:
        items = unused(items[N_PILOT:], [*items[:N_PILOT], *_read(name, str(src["evaluation"]))])
    if n > len(items):
        raise ValueError(f"{name} [{question_set}]: {n} questions asked, {len(items)} available")
    chosen = items[: n or len(items)]
    return chosen, {
        "repo": src["repo"],
        "split": src[question_set],
        "snapshot": local_snapshot(str(src["repo"]), "dataset").name,
        "available": len(items),
        "n": len(chosen),
    }


# ---------------------------------------------------------------- open answers (P-008)

OPEN_SOURCES = {
    "musique": {
        "repo": "dgslibisey/MuSiQue",
        "file": "musique_ans_v1.0_train.jsonl",
        "fresh": "musique_ans_v1.0_dev.jsonl",  # every train question was used by P-009
    },
    "hotpotqa": {
        "repo": "hotpotqa/hotpot_qa",
        "file": "distractor/validation-00000-of-00001.parquet",
    },
}
N_DISTRACTORS = 3
MAX_ANSWER_WORDS = 6


def _mentions(text: str, answer: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(answer)}(?!\w)", text, re.IGNORECASE) is not None


def _musique_records(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for r in rows:
        if not r["id"].startswith("2hop"):
            continue
        par = {p["idx"]: f"{p['title']}. {p['paragraph_text']}" for p in r["paragraphs"]}
        first, second = r["question_decomposition"]
        out.append(
            {
                "id": r["id"],
                "question": r["question"],
                "answer": r["answer"],
                "aliases": r["answer_aliases"],
                "hop1": par[first["paragraph_support_idx"]],
                "hop2": par[second["paragraph_support_idx"]],
                "others": [
                    par[p["idx"]] for p in r["paragraphs"] if not p["is_supporting"]
                ],
                "bridge": first["answer"],
                "relation": _norm(second["question"].replace("#1", " ")),
            }
        )  # fmt: skip
    return out


def _hotpot_records(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Bridge questions whose answer is in exactly one of the two gold paragraphs."""
    out = []
    for r in rows:
        if r["type"] != "bridge" or _norm(r["answer"]) in ("yes", "no"):
            continue
        titles = list(r["context"]["title"])
        text = {
            t: f"{t}. {''.join(s).strip()}"
            for t, s in zip(titles, r["context"]["sentences"], strict=True)
        }
        gold = [t for t in dict.fromkeys(r["supporting_facts"]["title"]) if t in text]
        has = [t for t in gold if _mentions(text[t], r["answer"])]
        if len(gold) != 2 or len(has) != 1:
            continue
        other = gold[1 - gold.index(has[0])]
        out.append(
            {
                "id": r["id"],
                "question": r["question"],
                "answer": r["answer"],
                "aliases": [],
                "hop1": text[other],
                "hop2": text[has[0]],
                "others": [text[t] for t in titles if t not in gold],
                "bridge": None,
                "relation": None,
            }
        )
    return out


def _open_item(name: str, r: dict[str, Any], seed: int, substitute: str | None) -> Item | None:
    """None if the origin of the answer is not controlled (rules of P-008, on texts only)."""
    ans = r["answer"].strip()
    names = [ans, *r["aliases"]]
    if len(ans.split()) > MAX_ANSWER_WORDS or not _mentions(r["hop2"], ans):
        return None
    if any(_mentions(t, a) for a in names for t in (r["question"], r["hop1"])):
        return None
    if r["bridge"] is not None and not _mentions(r["hop2"], r["bridge"]):
        return None  # the second document could not be linked to the first
    others = [t for t in r["others"] if not any(_mentions(t, a) for a in names)]
    if len(others) < N_DISTRACTORS:
        return None
    hop2, target, aliases = r["hop2"], ans, tuple(r["aliases"])
    if substitute is not None:
        for a in sorted(names, key=len, reverse=True):
            hop2 = re.sub(
                rf"(?<!\w){re.escape(a)}(?!\w)", lambda _: substitute, hop2, flags=re.IGNORECASE
            )
        target, aliases = substitute, ()
    rng = np.random.default_rng(derive_seed(seed, "distractors", name, r["id"]))
    pick = [others[k] for k in rng.choice(len(others), N_DISTRACTORS, replace=False)]
    docs = [hop2, *pick]
    q = r["question"].strip()
    return Item(
        f"{name}:{r['id']}",
        q if q.endswith("?") else q + "?",
        {
            "hop1": r["hop1"],
            "hop2": " | ".join(docs[k] for k in rng.permutation(len(docs))),
            "both": f"{r['hop1']} | {hop2}",
        },
        target=target,
        aliases=aliases,
        cluster=_cluster(r["hop2"]),
    )


def _substitutes(records: Sequence[dict[str, Any]], seed: int) -> dict[str, str]:
    """For each question, the answer of another question with the same final relation: a false
    answer of the right type, that no model can know."""
    by_rel = defaultdict(set)
    for r in records:
        by_rel[r["relation"]].add(r["answer"].strip())
    out = {}
    for r in records:
        names = {_norm(a) for a in (r["answer"], *r["aliases"])}
        text = " ".join((r["question"], r["hop1"], r["hop2"]))
        pool = sorted(
            a
            for a in by_rel[r["relation"]]
            if _norm(a) not in names
            and len(a.split()) <= MAX_ANSWER_WORDS
            and not _mentions(text, a)
            and not any(_mentions(a, n) or _mentions(n, a) for n in names)
        )
        if pool:
            rng = np.random.default_rng(derive_seed(seed, "substitute", r["id"]))
            out[r["id"]] = pool[int(rng.integers(len(pool)))]
    return out


def open_items(
    name: str, records: Sequence[dict[str, Any]], question_set: str, seed: int
) -> list[Item]:
    """Questions in seeded order, one per answer document. The first N_PILOT are the pilot, so no
    evaluation question shares its answer document with a pilot question. "substituted": evaluation
    questions whose answer is replaced in the documents."""
    subs = _substitutes(records, seed) if question_set == "substituted" else {}
    pairs = [(r, _open_item(name, r, seed, None)) for r in records]
    kept = [(r, it) for r, it in pairs if it is not None]
    order = np.random.default_rng(derive_seed(seed, "relay", "open", name)).permutation(len(kept))
    first: dict[str, tuple[dict[str, Any], Item]] = {}
    for k in order:
        first.setdefault(kept[k][1].cluster, kept[k])
    kept = list(first.values())
    if question_set == "pilot":
        return [it for _, it in kept[:N_PILOT]]
    rest = kept[N_PILOT:]
    if question_set == "evaluation":
        return [it for _, it in rest]
    changed = [_open_item(name, r, seed, subs[r["id"]]) for r, _ in rest if r["id"] in subs]
    return [it for it in changed if it is not None]


OPEN_USED = {"hotpotqa": 1500}  # evaluation questions of P-009


def _records(name: str, path: Path) -> list[dict[str, Any]]:
    if name == "musique":
        return _musique_records([json.loads(x) for x in path.read_text().split("\n") if x])
    return _hotpot_records(pd.read_parquet(path).to_dict("records"))


def load_items(
    name: str, question_set: str, n: int, seed: int
) -> tuple[list[Item], dict[str, Any]]:
    """First `n` questions (0: all) of a dataset, and a description of the source."""
    if name in SOURCES:
        return _load_yesno(name, question_set, n, seed)
    src = OPEN_SOURCES[name]
    root = local_snapshot(src["repo"], "dataset")
    file = src["file"]
    if question_set == "fresh":
        done = open_items(name, _records(name, root / file), "evaluation", seed)
        pilot = open_items(name, _records(name, root / file), "pilot", seed)
        if "fresh" in src:
            file = src["fresh"]
            new = _records(name, root / file)
            left = [it for s in ("pilot", "evaluation") for it in open_items(name, new, s, seed)]
        else:
            done, left = done[: OPEN_USED[name]], done[OPEN_USED[name] :]
        items = unused(left, [*pilot, *done])
    else:
        items = open_items(name, _records(name, root / file), question_set, seed)
    if n > len(items):
        raise ValueError(f"{name} [{question_set}]: {n} questions asked, {len(items)} available")
    chosen = items[: n or len(items)]
    return chosen, {
        "repo": src["repo"],
        "split": file,
        "snapshot": root.name,
        "available": len(items),
        "n": len(chosen),
    }
