"""P-012: the relay question inside a real debate (docs/decisions.md, protocol v6).

Three agents, all reading all: every agent speaks in rounds 0 and 1, reads every earlier message
(its own included), and agent 3 (C) gives the measured answer in round 2. A world says which agents
hold the document in every round and whether agent 1 (A) takes part. The intervention is on the
whole agent A: its messages come from the world where it has no document (swap) or are absent
(deletion).

    relay arm            only A holds the document; B can only pass on what A said
    second-reader arm    B holds the same document and also reads A

    re-run   every message comes from the world without A's document
    frozen   only A's own messages are replaced, those of B and C are kept
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from masinterp.relay import (
    _OPEN_FINAL_SHOTS,
    _OPEN_SHOTS,
    _YESNO_SHOTS,
    Backend,
    Item,
    Row,
    Template,
    answer,
    message_text,
    read_jsonl,
)
from masinterp.relay_analysis import P_CLIP, Columns, contains, overlap

A, B, C = 1, 2, 3
# world: (agents that hold the document, agents that take part)
WORLDS: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {
    "a": ((A,), (A, B, C)),
    "none": ((), (A, B, C)),
    "ab": ((A, B), (A, B, C)),
    "b": ((B,), (A, B, C)),
    "no_a": ((), (B, C)),
    "no_a.b": ((B,), (B, C)),
}
# reading of C in round 2: (world of A's messages or "" = removed, world of the other messages)
READINGS: dict[str, tuple[str, str]] = {
    "relay.full": ("a", "a"),
    "relay.rerun": ("none", "none"),
    "relay.frozen": ("none", "a"),
    "relay.rerun_del": ("", "no_a"),
    "relay.frozen_del": ("", "a"),
    "second.full": ("ab", "ab"),
    "second.rerun": ("b", "b"),
    "second.frozen": ("b", "ab"),
    "second.rerun_del": ("", "no_a.b"),
    "second.frozen_del": ("", "ab"),
}


@dataclass(frozen=True)
class Turn:
    name: str
    agent: int
    round: int
    reads: tuple[str, ...] = ()
    doc: bool = False


def opening(agent: int, world: str) -> str:
    """Round 0 reads nothing, so the message depends on the agent's document only."""
    return f"r0.{agent}{'+' if agent in WORLDS[world][0] else ''}"


def said(agent: int, world: str) -> tuple[str, str]:
    return opening(agent, world), f"r1.{agent}@{world}"


def turns(speakers: tuple[int, ...] = (A, B, C)) -> tuple[Turn, ...]:
    """In running order: by round, then by agent (one model is loaded at a time). `speakers`: who
    talks in rounds 0 and 1. Without C (P-013), C is a judge who only reads and answers."""
    out: dict[str, Turn] = {}
    for agent in speakers:
        for world, (docs, present) in WORLDS.items():
            if agent in present:
                name = opening(agent, world)
                out[name] = Turn(name, agent, 0, (), agent in docs)
    for agent in speakers:
        for world, (docs, present) in WORLDS.items():
            if agent in present:
                name = f"r1.{agent}@{world}"
                reads = tuple(opening(k, world) for k in present if k in speakers)
                out[name] = Turn(name, agent, 1, reads, agent in docs)
    for name, (world_a, world) in READINGS.items():
        by = [said(A, world_a)] if world_a else []
        by += [said(k, world) for k in speakers if k != A]
        reads = tuple(m[r] for r in (0, 1) for m in by)
        out[name] = Turn(name, C, 2, reads)
    return tuple(out.values())


@dataclass(frozen=True)
class Debate:
    name: str
    protocol_version: int
    mode: str
    template: Template
    turns: tuple[Turn, ...]

    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()


_HEADER = "Messages so far:"
_LINE = "- Round {r}, {who}: {text}"
_SHOT_LINE = _LINE.format(r=1, who="agent 1", text=_OPEN_SHOTS[0][1])
YESNO_DEBATE = Debate(
    "yesno_debate", 6, "yesno",
    Template(
        "You are one of three agents who discuss a yes/no question over several rounds.",
        "Answer Yes or No, then give your reason in one short sentence.",
        _HEADER, _LINE, "Evidence: {doc}", _YESNO_SHOTS,
    ),
    turns(),
)  # fmt: skip
OPEN_DEBATE = Debate(
    "open_debate", 6, "open",
    Template(
        "You are one of three agents who discuss a question over several rounds. Each agent may "
        "have different documents.",
        "In one or two short sentences, say what you know that helps to answer the question, "
        "then give your best answer.",
        _HEADER, _LINE, "Document: {doc}",
        tuple((u.replace("{header}", _HEADER).replace("{message}", _SHOT_LINE), a)
              for u, a in _OPEN_SHOTS),
        ask_final="Reply with the final answer only, in a few words.",
        shots_final=_OPEN_FINAL_SHOTS,
    ),
    turns(),
)  # fmt: skip
# P-013: A and B debate, C is a silent judge. Same prompts.
YESNO_JUDGE = replace(YESNO_DEBATE, name="yesno_judge", turns=turns((A, B)))
OPEN_JUDGE = replace(OPEN_DEBATE, name="open_judge", turns=turns((A, B)))
DEBATES = {d.name: d for d in (YESNO_DEBATE, OPEN_DEBATE, YESNO_JUDGE, OPEN_JUDGE)}


def build_turn(
    item: Item, turn: Turn, shown: Sequence[tuple[Turn, str]], template: Template
) -> list[dict[str, str]]:
    """Input builder of protocol v6. An agent sees its own earlier messages as "you"."""
    final = turn.round == 2 and bool(template.ask_final)
    ask = template.ask_final if final else template.ask
    msgs = [{"role": "system", "content": template.system}]
    for u, a in template.shots_final if final else template.shots:
        msgs += [{"role": "user", "content": f"{u}\n{ask}"}, {"role": "assistant", "content": a}]
    parts = []
    if turn.doc:
        doc = item.docs["evidence" if "evidence" in item.docs else "both"]
        parts.append(template.doc.format(doc=doc))
    parts.append(f"Question: {item.question}")
    if shown:
        parts.append(template.header)
        for t, text in shown:
            who = "you" if t.agent == turn.agent else f"agent {t.agent}"
            parts.append(template.line.format(r=t.round + 1, who=who, text=text))
    return msgs + [{"role": "user", "content": "\n".join([*parts, ask])}]


def turn_path(folder: Path, name: str) -> Path:
    return folder / f"{name.replace('+', '-doc').replace('@', '-in-')}.jsonl"


def run_debate(
    debate: Debate,
    items: Sequence[Item],
    models: Sequence[str],
    make_backend: Callable[[str], Backend],
    out: Path,
    max_new_tokens: int,
    log: Callable[[str], None] = print,
) -> None:
    """Every turn is saved when complete and read back on resume. `models`: agents 1, 2, 3."""
    out.mkdir(parents=True, exist_ok=True)
    qids = [it.qid for it in items]
    by_name = {t.name: t for t in debate.turns}
    done: dict[str, list[Row]] = {}
    backend: Backend | None = None
    loaded = 0
    for turn in debate.turns:
        path = turn_path(out, turn.name)
        if path.exists():
            rows = read_jsonl(path)
            if [r["qid"] for r in rows] != qids:
                raise RuntimeError(f"{path}: other questions than this run")
        else:
            t0 = time.time()
            if backend is None or loaded != turn.agent:
                if backend is not None:
                    backend.close()
                backend, loaded = make_backend(models[turn.agent - 1]), turn.agent
            prompts = []
            for q, item in enumerate(items):
                shown = [(by_name[r], message_text(done[r][q], "reason")) for r in turn.reads]
                prompts.append(backend.render(build_turn(item, turn, shown, debate.template)))
            rows = answer(debate.mode, prompts, items, turn.round == 2, backend, max_new_tokens)
            tmp = path.with_suffix(".tmp")
            tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
            tmp.rename(path)
            log(f"{turn.name:18s} {len(rows)} rows {time.time() - t0:6.1f} s")
        done[turn.name] = rows
    if backend is not None:
        backend.close()


# ---------------------------------------------------------------- analysis


def debate_columns(folder: Path, scale: str) -> tuple[list[dict[str, Any]], Columns]:
    """One row per question. Value: log-odds of C signed toward A's opening answer (yes/no), or
    probability of the target (open answers), as in P-007 and P-009."""
    cfg = json.loads((folder / "config.resolved.json").read_text())
    debate = DEBATES[cfg["design"]]
    if debate.sha256() != cfg["design_sha256"]:
        raise ValueError(f"{folder}: made by another version of the debate")
    items = read_jsonl(folder / "items.jsonl")
    cells: Mapping[str, list[Row]] = {
        t.name: read_jsonl(turn_path(folder / "cells", t.name)) for t in debate.turns
    }

    def col(name: str, key: str) -> np.ndarray:
        return np.array([r[key] for r in cells[name]], dtype=float)

    if debate.mode == "yesno":
        sign = np.where(col("r0.1+", "logodds") > 0, 1.0, -1.0)

        def v(name: str) -> np.ndarray:
            x = sign * col(name, "logodds")
            return x if scale == "log" else 1 / (1 + np.exp(-x))
    else:

        def v(name: str) -> np.ndarray:
            x = col(name, "logp")
            if scale == "log":
                return x
            p = np.exp(x)
            if scale == "prob":
                return p
            p = np.clip(p, P_CLIP, 1 - P_CLIP)
            return np.log(p) - np.log1p(-p)

    out: Columns = {}
    for arm in ("relay", "second"):
        for kind, end in (("swap", ""), ("deletion", "_del")):
            out[f"{arm}.{kind}.te"] = v(f"{arm}.full") - v(f"{arm}.rerun{end}")
            out[f"{arm}.{kind}.frozen"] = v(f"{arm}.full") - v(f"{arm}.frozen{end}")
    for kind in ("swap", "deletion"):
        for k in ("te", "frozen"):
            out[f"contrast.{kind}.{k}"] = out[f"relay.{kind}.{k}"] - out[f"second.{kind}.{k}"]
    messages = [t.name for t in debate.turns if t.round < 2]
    out["truncated"] = np.mean([col(n, "truncated") for n in messages], axis=0)
    out["empty"] = np.mean([[not r["text"] for r in cells[n]] for n in messages], axis=0)
    first = [r["text"] for r in cells["r0.1+"]]
    for arm, world in (("relay", "a"), ("second", "ab")):
        texts = [r["text"] for r in cells[f"r1.2@{world}"]]
        out[f"overlap.{arm}"] = np.array([overlap(t, a) for t, a in zip(texts, first, strict=True)])
    for arm in ("relay", "second"):
        for end in ("full", "rerun"):
            rows = cells[f"{arm}.{end}"]
            if debate.mode == "yesno":
                ok = [(r["logodds"] > 0) == it["gold"] for r, it in zip(rows, items, strict=True)]
            else:
                ok = [
                    contains(r["text"], [it["target"], *it["aliases"]])
                    for r, it in zip(rows, items, strict=True)
                ]
            out[f"correct.{arm}.{end}"] = np.array(ok, dtype=float)
    if debate.mode == "yesno":
        out["mass"] = col("relay.full", "mass")
    return items, {k: np.asarray(x, dtype=float) for k, x in out.items()}
