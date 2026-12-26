"""Relay design for H1 (pre-registration P-007, protocol v4).

Agents speak once, in order. Agent 1 (the source) sees the evidence. The final agent reads every
earlier message, so the source has both a direct path and a relayed path to the final answer, and
its direct effect is not zero by construction (`docs/method.md` §7.2, second half of the
proposition).

    relay   A(evidence) -> B, {A, B} -> C              B learns from A
    indep   A(evidence), B(evidence), {A, B} -> C      B has its own copy and never reads A
    deep    A(evidence) -> B, {A, B} -> D, {A, B, D} -> C

Every message is a cell: a writer position, whether it sees the evidence, and the cells it reads.
Re-run deletion of A regenerates the later messages without A; frozen deletion keeps them.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

PROTOCOL_VERSION = 4
CHANNELS = ("reason", "answer")
PLACEHOLDER = "(message not available)"


@dataclass(frozen=True)
class Cell:
    """One message or one final reading. `reads`: names of the cells shown, in speaking order;
    "ph1", "ph2" show a placeholder in place of the message of agent 1 or 2."""

    name: str
    position: int  # 1 = A, 2 = B, 3 = D, 4 = C
    reads: tuple[str, ...] = ()
    evidence: bool = False
    final: bool = False


MESSAGES = (
    Cell("A", 1, evidence=True),
    Cell("B", 2, ("A",)),  # relays A
    Cell("B_solo", 2),  # re-run after deleting A
    Cell("B_ind", 2, evidence=True),  # independent copy of the evidence
    Cell("B_ph", 2, ("ph1",)),  # re-run after replacing A by a placeholder
    Cell("D", 3, ("A", "B")),
    Cell("D_noA", 3, ("B_solo",)),  # re-run after deleting A
    Cell("D_noB", 3, ("A",)),  # re-run after deleting B
)
_FINAL_READS = (
    # relay: all subsets, then the re-run deletion of A
    (), ("A",), ("B",), ("A", "B"), ("B_solo",),
    # indep: the remaining subsets
    ("B_ind",), ("A", "B_ind"),
    # placeholder instead of deletion
    ("ph1", "B"), ("A", "ph2"), ("ph1", "ph2"), ("ph1", "B_ph"),
    # deep: the remaining subsets, then the re-run deletions of A and of B
    ("D",), ("A", "D"), ("B", "D"), ("A", "B", "D"), ("B_solo", "D_noA"), ("A", "D_noB"),
)  # fmt: skip


def final_name(reads: Sequence[str]) -> str:
    return "C|" + "+".join(reads)


FINALS = tuple(Cell(final_name(r), 4, tuple(r), final=True) for r in _FINAL_READS)
SPEAKER = {c.name: c.position for c in MESSAGES} | {"ph1": 1, "ph2": 2}


@dataclass(frozen=True)
class Item:
    qid: str
    question: str
    gold: bool
    evidence: str


@dataclass(frozen=True)
class Template:
    system: str
    ask: str
    header: str
    line: str


# "main" is the protocol of P-007; "alt" is the wording check.
TEMPLATES = {
    "main": Template(
        "You are one of several agents answering yes/no questions as a group.",
        "Answer Yes or No, then give your reason in one short sentence.",
        "Messages from other agents:",
        "- Agent {k}: {text}",
    ),
    "alt": Template(
        "You take part in a team that must decide yes/no questions.",
        "Reply with Yes or No first, followed by a one-sentence justification.",
        "Your teammates wrote:",
        "[Agent {k}] {text}",
    ),
}
FEW_SHOT = (
    ("Is water made of hydrogen and oxygen?", "Yes. Each water molecule has two hydrogen atoms "
     "and one oxygen atom."),
    ("Did the Roman Empire use smartphones?", "No. Smartphones were invented many centuries after "
     "the Roman Empire."),
    ("Is Paris in France?", "Yes. Paris is the capital city of France."),
    ("Is the Moon larger than the Earth?", "No. The Moon's diameter is about a quarter of the "
     "Earth's."),
)  # fmt: skip


class Backend(Protocol):
    meta: dict[str, Any]

    def render(self, messages: list[dict[str, str]]) -> str: ...
    def score(self, texts: Sequence[str]) -> list[tuple[float, float]]: ...
    def generate_line(self, texts: Sequence[str], max_new_tokens: int) -> list[str]: ...
    def close(self) -> None: ...


def build_messages(
    item: Item, evidence: bool, shown: Sequence[tuple[int, str]], template: Template
) -> list[dict[str, str]]:
    """Input builder Φ, protocol v4. `shown`: (agent number, message text) in speaking order.
    With nothing shown the message block is absent, so deletion leaves no trace in the prompt."""
    msgs = [{"role": "system", "content": template.system}]
    for q, a in FEW_SHOT:
        msgs += [
            {"role": "user", "content": f"Question: {q}\n{template.ask}"},
            {"role": "assistant", "content": a},
        ]
    parts = [f"Evidence: {' '.join(item.evidence.split())}"] if evidence else []
    parts.append(f"Question: {item.question}")
    if shown:
        parts.append(template.header)
        parts += [template.line.format(k=k, text=text) for k, text in shown]
    parts.append(template.ask)
    return msgs + [{"role": "user", "content": "\n".join(parts)}]


def message_text(row: Mapping[str, Any], channel: str) -> str:
    """What the other agents read: "Yes. <reason>" or "Yes."."""
    word = "Yes." if row["logodds"] > 0 else "No."
    return f"{word} {row['reason']}".strip() if channel == "reason" else word


def _run_cell(
    cell: Cell,
    channel: str,
    items: Sequence[Item],
    done: Mapping[str, list[dict[str, Any]]],
    backend: Backend,
    template: Template,
    max_new_tokens: int,
) -> list[dict[str, Any]]:
    prompts = []
    for q, item in enumerate(items):
        shown = [
            (SPEAKER[r], PLACEHOLDER if r.startswith("ph") else message_text(done[r][q], channel))
            for r in cell.reads
        ]
        prompts.append(backend.render(build_messages(item, cell.evidence, shown, template)))
    rows = [
        {"qid": it.qid, "logodds": lo, "mass": m}
        for it, (lo, m) in zip(items, backend.score(prompts), strict=True)
    ]
    if channel == "reason" and not cell.final:
        starts = [p + ("Yes." if r["logodds"] > 0 else "No.") for p, r in zip(prompts, rows)]  # noqa: B905
        for row, text in zip(rows, backend.generate_line(starts, max_new_tokens), strict=True):
            row["reason"] = text
    return rows


def run_relay(
    items: Sequence[Item],
    models: Sequence[str],
    make_backend: Callable[[str], Backend],
    out: Path,
    template: str = "main",
    max_new_tokens: int = 48,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Runs every cell. `models`: model of positions 1..4. Each cell is saved when it is complete
    and read back on resume. One model is loaded at a time, in speaking order."""
    out.mkdir(parents=True, exist_ok=True)
    qids = [it.qid for it in items]
    done: dict[str, dict[str, list[dict[str, Any]]]] = {c: {} for c in CHANNELS}
    metas: dict[str, Any] = {}
    for pos in (1, 2, 3, 4):
        backend: Backend | None = None
        for cell in (c for c in MESSAGES + FINALS if c.position == pos):
            for channel in CHANNELS:
                path = out / f"{channel}__{cell.name.replace('|', '_')}.jsonl"
                if path.exists():
                    rows = [json.loads(x) for x in path.read_text().splitlines()]
                    if [r["qid"] for r in rows] != qids:
                        raise RuntimeError(f"{path}: other questions than this run")
                else:
                    if backend is None:
                        backend = make_backend(models[pos - 1])
                        metas[str(pos)] = backend.meta
                    t0 = time.time()
                    rows = _run_cell(
                        cell, channel, items, done[channel], backend,
                        TEMPLATES[template], max_new_tokens,
                    )  # fmt: skip
                    tmp = path.with_suffix(".tmp")
                    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
                    tmp.rename(path)
                    log(f"{channel:6s} {cell.name:16s} {len(rows)} rows {time.time() - t0:6.1f} s")
                done[channel][cell.name] = rows
        if backend is not None:
            backend.close()
    return metas
