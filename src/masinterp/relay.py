"""Relay designs of P-007 (yes/no, protocol v4) and P-008 (open answers, protocol v5).

A sequential pipeline: agents speak once, in order (A, B, optionally D), and the final agent C reads
their messages. The source A has a direct path (C reads A) and a relayed path (C reads B, who read
A), so its direct effect is not zero by construction (`docs/method.md` §7.2).

A design is a list of cells. A cell is one message or one reading: who writes, which document it
sees, which earlier cells it reads. Interventions on A, with every later message either kept
(frozen) or generated again (re-run):

    swap      A is replaced by A0, the same agent answering without its document (main intervention:
              same number and format of messages, only the source's document is removed)
    deletion  A's message is removed and leaves no trace in the prompt
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from masinterp.seeds import derive_seed

Row = dict[str, Any]


@dataclass(frozen=True)
class Cell:
    """`kind`: "message" (read by later agents), "final" (reading of C), "relogp" (log-probability
    of the message `of`, written again under this cell's input), "copy" (the message `of`, word
    for word, under the number of this cell's position; no model call) or "bare" (P-015: only the
    answer that this input leads to, without a reason, and for open answers the log-probability of
    the answer given in `of`) or "quiet" (P-016: a message by an agent told not to use the messages
    it reads)."""

    name: str
    position: int  # 1 = A, 2 = B, 3 = D, 4 = C
    reads: tuple[str, ...] = ()
    doc: str = ""  # key in Item.docs, "" = no document
    kind: str = "message"
    of: str = ""


@dataclass(frozen=True)
class Item:
    qid: str
    question: str
    docs: Mapping[str, str]
    target: str = ""  # open answers: the string scored at C
    aliases: tuple[str, ...] = ()
    gold: bool | None = None  # yes/no questions
    cluster: str = ""  # questions that share a document are resampled together


@dataclass(frozen=True)
class Template:
    system: str
    ask: str
    header: str
    line: str
    doc: str
    shots: tuple[tuple[str, str], ...]  # (user text without the ask, answer)
    ask_final: str = ""  # "" = C gets the same prompt as the others
    shots_final: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class LateQuestion(Template):
    """P-016: the messages come before the question. A class of its own, because a new field of
    `Template` would change the hash of every design already run."""

    order: str = "document, messages, question"


@dataclass(frozen=True)
class Design:
    name: str
    protocol_version: int
    mode: str  # "yesno" | "open"
    cells: tuple[Cell, ...]
    channels: tuple[str, ...]
    templates: Mapping[str, Template] = field(default_factory=dict)

    def sha256(self) -> str:
        """Identifies prompts and cells: a run never mixes cells made by different designs."""
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()


def finals(*reads: tuple[str, ...]) -> tuple[Cell, ...]:
    return tuple(Cell(final_name(*r), 4, r, kind="final") for r in reads)


def final_name(*reads: str) -> str:
    return "C|" + "+".join(reads)


# ---------------------------------------------------------------- P-007: yes/no questions

_YESNO_SHOTS = (
    ("Question: Is water made of hydrogen and oxygen?",
     "Yes. Each water molecule has two hydrogen atoms and one oxygen atom."),
    ("Question: Did the Roman Empire use smartphones?",
     "No. Smartphones were invented many centuries after the Roman Empire."),
    ("Question: Is Paris in France?", "Yes. Paris is the capital city of France."),
    ("Question: Is the Moon larger than the Earth?",
     "No. The Moon's diameter is about a quarter of the Earth's."),
)  # fmt: skip
YESNO = Design(
    "yesno", 4, "yesno",
    cells=(
        Cell("A", 1, doc="evidence"),
        Cell("A0", 1),
        Cell("B", 2, ("A",)),
        Cell("B0", 2, ("A0",)),  # re-run after the swap
        Cell("B_solo", 2),  # re-run after the deletion
        Cell("B_ind", 2, doc="evidence"),  # own copy of the evidence, never reads A
        Cell("B~A", 2, ("A",), kind="relogp", of="B"),
        Cell("B~", 2, (), kind="relogp", of="B"),
        Cell("D", 3, ("A", "B")),
        Cell("D0", 3, ("A0", "B0")),
        *finals(
            ("A", "B"), ("A0", "B"), ("A", "B0"), ("A0", "B0"),  # swap
            (), ("A",), ("B",), ("B_solo",), ("A", "B_solo"),  # deletion
            ("A", "B_ind"), ("A0", "B_ind"),  # independent confirmation
            ("A", "B", "D"), ("A0", "B", "D"), ("A0", "B0", "D0"),  # two relays, swap
        ),
    ),
    channels=("reason", "answer"),
    templates={
        "main": Template(
            "You are one of several agents answering yes/no questions as a group.",
            "Answer Yes or No, then give your reason in one short sentence.",
            "Messages from other agents:", "- Agent {k}: {text}", "Evidence: {doc}", _YESNO_SHOTS,
        ),
        # Wording check, and check that the result is not only due to B copying A.
        "own": Template(
            "You take part in a team that must decide yes/no questions. Teammates can be wrong.",
            "Reply with Yes or No first, then justify it in one short sentence, in your own words. "
            "Do not repeat a teammate's sentence.",
            "Your teammates wrote:", "[Agent {k}] {text}", "Evidence: {doc}", _YESNO_SHOTS,
        ),
    },
)  # fmt: skip

# ---------------------------------------------------------------- P-008: open short answers

_OPEN_SHOTS = (
    ("Document: The Harbour Light is a 1931 novel by Mara Velden.\n"
     "Question: Where was the author of The Harbour Light born?",
     "The Harbour Light was written by Mara Velden; I do not know where Mara Velden was born. "
     "Best answer: unknown."),
    ("Document: Mara Velden (born in Aarhus) was a novelist. Ivo Brandt (born in Lund) was a poet."
     "\nQuestion: Where was the author of The Harbour Light born?\n{header}\n{message}",
     "Mara Velden, the author of The Harbour Light, was born in Aarhus. Best answer: Aarhus."),
    ("Question: What is the capital of the country where the Eiffel Tower stands?",
     "The Eiffel Tower stands in France, whose capital is Paris. Best answer: Paris."),
)  # fmt: skip
_OPEN_FINAL_SHOTS = (
    ("Question: What is the capital of the country where the Eiffel Tower stands?", "Paris"),
    ("Question: Who wrote the play Romeo and Juliet?", "William Shakespeare"),
    ("Question: In which year did the Second World War end?", "1945"),
)
_HEADER, _LINE = "Messages from other agents:", "- Agent {k}: {text}"
_SHOT_MESSAGE = _LINE.format(k=1, text=_OPEN_SHOTS[0][1])
OPEN = Design(
    "open", 5, "open",
    cells=(
        Cell("A", 1, doc="hop1"),  # split: A holds the first document only
        Cell("S", 1, doc="both"),  # source: A holds everything
        Cell("A0", 1),
        Cell("B", 2, ("A",), doc="hop2"),
        Cell("B0", 2, ("A0",), doc="hop2"),
        Cell("B_solo", 2, doc="hop2"),
        Cell("Bs", 2, ("S",)),
        Cell("Bs0", 2, ("A0",)),
        Cell("B~A", 2, ("A",), doc="hop2", kind="relogp", of="B"),
        Cell("B~", 2, (), doc="hop2", kind="relogp", of="B"),
        *finals(
            ("A", "B"), ("A0", "B"), ("A", "B0"), ("A0", "B0"),  # split, swap
            (), ("A",), ("B",), ("B_solo",), ("A", "B_solo"),  # split, deletion
            ("S", "Bs"), ("A0", "Bs"), ("S", "Bs0"), ("A0", "Bs0"),  # source, swap
        ),
    ),
    channels=("reason",),
    templates={
        "main": Template(
            "You are one of several agents who answer a question together. Each agent may have "
            "different documents.",
            "In one or two short sentences, say what you know that helps to answer the question, "
            "then give your best answer.",
            _HEADER, _LINE, "Document: {doc}",
            tuple((u.replace("{header}", _HEADER).replace("{message}", _SHOT_MESSAGE), a)
                  for u, a in _OPEN_SHOTS),
            ask_final="Reply with the final answer only, in a few words.",
            shots_final=_OPEN_FINAL_SHOTS,
        ),
    },
)  # fmt: skip

# P-009: the cells of P-007 on open answers. A holds both documents, B and C hold nothing. The
# prompts are those of P-008.
OPEN_SOURCE = Design(
    "open_source", 5, "open",
    cells=(
        Cell("A", 1, doc="both"),
        Cell("A0", 1),
        Cell("B", 2, ("A",)),
        Cell("B0", 2, ("A0",)),
        Cell("B_solo", 2),
        Cell("B_ind", 2, doc="both"),  # own copy of the documents, never reads A
        Cell("B~A", 2, ("A",), kind="relogp", of="B"),
        Cell("B~", 2, (), kind="relogp", of="B"),
        *finals(
            ("A", "B"), ("A0", "B"), ("A", "B0"), ("A0", "B0"),  # swap
            (), ("A",), ("B",), ("B_solo",), ("A", "B_solo"),  # deletion
            ("A", "B_ind"), ("A0", "B_ind"),  # independent confirmation
            ("B", "A"), ("B", "A0"), ("B0", "A0"),  # swap, the relay shown first
        ),
    ),
    channels=("reason",),
    templates=OPEN.templates,
)  # fmt: skip


def _more(design: Design, name: str, doc: str) -> Design:
    """P-010: the cells of a finished run, imported as they are, and new ones. Prompts unchanged."""
    return Design(
        name, design.protocol_version, design.mode,
        cells=(
            *design.cells,
            Cell("A_copy", 2, kind="copy", of="A"),  # pure repetition, under the relay's number
            Cell("A0_copy", 2, kind="copy", of="A0"),
            Cell("Bb", 2, ("A",), doc=doc),  # reads A and holds the document; without A: B_ind
            Cell("Bb~A", 2, ("A",), doc=doc, kind="relogp", of="Bb"),
            Cell("Bb~", 2, (), doc=doc, kind="relogp", of="Bb"),
            *finals(("B_ind",), ("A", "A_copy"), ("A0", "A_copy"), ("A0", "A0_copy"), ("A_copy",),
                    ("A", "Bb"), ("Bb",)),
            Cell("C|A+B.again", 4, ("A", "B"), kind="final"),  # are saved and new readings alike?
        ),
        channels=("reason",),
        templates=design.templates,
    )  # fmt: skip


def _trio(design: Design, name: str, doc: str) -> Design:
    """P-011: the cells needed for R and Q, swap and deletion. Prompts unchanged."""
    return Design(
        name, design.protocol_version, design.mode,
        cells=(
            Cell("A", 1, doc=doc),
            Cell("A0", 1),
            Cell("B", 2, ("A",)),
            Cell("B0", 2, ("A0",)),
            Cell("B_solo", 2),
            Cell("B_ind", 2, doc=doc),
            *finals(("A", "B"), ("A0", "B"), ("A", "B0"), ("A0", "B0"), ("A", "B_ind"),
                    ("A0", "B_ind"), (), ("A",), ("B",), ("B_solo",), ("B_ind",)),
        ),
        channels=("reason",),
        templates={"main": design.templates["main"]},
    )  # fmt: skip


REREAD = "C|A+B.p015"


def _coupled(design: Design, name: str, doc: str) -> Design:
    """P-015: the cells of a finished run, imported as they are, and those that the coupled credit
    needs: the answer that B gives without A, and C reading it. Prompts unchanged."""
    have = {c.name for c in design.cells}
    new = [
        Cell("Bb", 2, ("A",), doc=doc),
        Cell("B~A", 2, ("A",), kind="relogp", of="B"),
        Cell("B~", 2, (), kind="relogp", of="B"),
        Cell("Bb~A", 2, ("A",), doc=doc, kind="relogp", of="Bb"),
        Cell("Bb~", 2, (), doc=doc, kind="relogp", of="Bb"),
        Cell("Bans", 2, (), kind="bare", of="B"),  # A deleted
        Cell("Bans0", 2, ("A0",), kind="bare", of="B"),  # A swapped
        Cell("Bbans", 2, (), doc=doc, kind="bare", of="Bb"),  # A deleted, B holds the document
    ]
    if design.mode == "open":  # yes/no: the log-odds saved with B and Bb already say it
        new += [
            Cell("Bans_A", 2, ("A",), kind="bare", of="B"),
            Cell("Bbans_A", 2, ("A",), doc=doc, kind="bare", of="Bb"),
        ]
    new += finals(("A", "Bb"), ("Bb",), ("A0",), ("Bans",), ("A0", "Bans0"), ("Bbans",))
    new.append(Cell(REREAD, 4, ("A", "B"), kind="final"))  # are saved and new readings alike?
    return Design(
        name, design.protocol_version, design.mode,
        cells=(*design.cells, *(c for c in new if c.name not in have)),
        channels=("reason",),
        templates=design.templates,
    )  # fmt: skip


YESNO_TRIO = _trio(YESNO, "yesno_trio", "evidence")
OPEN_TRIO = _trio(OPEN_SOURCE, "open_trio", "both")
YESNO_MORE = _more(YESNO, "yesno_more", "evidence")
OPEN_MORE = _more(OPEN_SOURCE, "open_more", "both")
COUPLED = (
    _coupled(YESNO_MORE, "yesno_coupled", "evidence"),
    _coupled(OPEN_MORE, "open_coupled", "both"),
    _coupled(YESNO_TRIO, "yesno_trio_coupled", "evidence"),
    _coupled(OPEN_TRIO, "open_trio_coupled", "both"),
)
# ------------------------------------------------ P-016: new questions, a relay that keeps quiet,
# and five other wordings of the same prompts

QUIET = (
    "Do not use or repeat the messages of the other agents: rely only on what you already know. "
)


def _fresh(design: Design, name: str) -> Design:
    """The cells of P-011 and a control: a relay that reads A but is told not to use it."""
    return Design(
        name, design.protocol_version, design.mode,
        cells=(
            *design.cells,
            Cell("Bq", 2, ("A",), kind="quiet"),
            Cell("Bq0", 2, ("A0",), kind="quiet"),
            *finals(("A", "Bq"), ("A0", "Bq"), ("A0", "Bq0")),
        ),
        channels=("reason",),
        templates=design.templates,
    )  # fmt: skip


_Y, _O = YESNO.templates["main"], OPEN.templates["main"]
_YESNO_OTHER_SHOTS = (
    ("Question: Can penguins fly?",
     "No. Penguins have flippers that are made for swimming, not for flying."),
    ("Question: Does a triangle have three sides?",
     "Yes. A triangle is by definition a shape with three sides."),
    ("Question: Is Mount Everest located in Africa?",
     "No. Mount Everest is in Asia, on the border between Nepal and China."),
    ("Question: Did humans land on the Moon in the twentieth century?",
     "Yes. The first landing on the Moon took place in 1969."),
)  # fmt: skip
_OPEN_OTHER_SHOTS = (
    ("Question: Which ocean lies between Europe and North America?",
     "Europe and North America are separated by the Atlantic Ocean. "
     "Best answer: the Atlantic Ocean."),
    ("Document: Blue Meridian is a 1974 film directed by Oskar Lindqvist.\n"
     "Question: In which city did the director of Blue Meridian study?",
     "Blue Meridian was directed by Oskar Lindqvist; I do not know where Oskar Lindqvist studied. "
     "Best answer: unknown."),
    ("Document: Oskar Lindqvist (studied in Uppsala) was a director. Tilda Marsh (studied in "
     "Leeds) was a composer.\nQuestion: In which city did the director of Blue Meridian study?\n"
     "{header}\n{message}",
     "Oskar Lindqvist, the director of Blue Meridian, studied in Uppsala. Best answer: Uppsala."),
)  # fmt: skip
_OPEN_OTHER_FINAL_SHOTS = (
    ("Question: Which ocean lies between Europe and North America?", "the Atlantic Ocean"),
    ("Question: How many sides does a hexagon have?", "Six"),
    ("Question: Who painted the Mona Lisa?", "Leonardo da Vinci"),
)
_LATE_SHOTS = (
    _OPEN_SHOTS[0],
    ("Document: Mara Velden (born in Aarhus) was a novelist. Ivo Brandt (born in Lund) was a poet."
     "\n{header}\n{message}\nQuestion: Where was the author of The Harbour Light born?",
     _OPEN_SHOTS[1][1]),
    _OPEN_SHOTS[2],
)  # fmt: skip


def _open_shots(shots: tuple[tuple[str, str], ...], t: Mapping[str, Any]) -> tuple:
    """Examples written with the words of the template. The message shown is the answer that says
    "unknown"."""
    told = next(a for _, a in shots if a.endswith("unknown."))
    out = []
    for u, a in shots:
        lines = [
            t["doc"].format(doc=x.removeprefix("Document: ")) if x.startswith("Document: ") else x
            for x in u.split("\n")
        ]
        u = "\n".join(lines).replace("{header}", t["header"])
        out.append((u.replace("{message}", t["line"].format(k=1, text=told)), a))
    return tuple(out)


def _wordings(base: Template, shots: Mapping[str, tuple], final: tuple) -> dict[str, Template]:
    """Five other wordings. Each changes what its name says and nothing else."""
    is_open = bool(base.ask_final)
    changes: dict[str, dict[str, Any]] = {
        "synonyms": {
            "system": "Several agents work on the same question. You are one of them."
            + (" The agents may hold different documents." if is_open else ""),
            "ask": "Write one or two short sentences with what you know about the question, then "
            "finish with your best answer."
            if is_open
            else "Reply with Yes or No, followed by one short sentence that gives your reason.",
            "ask_final": "Give only the final answer, in a few words." if is_open else "",
        },
        "quotes": {
            "header": "What the other agents said so far:",
            "line": 'Agent {k} said: "{text}"',
        },
        "tags": {
            "line": '<message from="agent {k}">{text}</message>',
            "doc": "<document>{doc}</document>" if is_open else "<evidence>{doc}</evidence>",
        },
        "late": {},
        "examples": {"shots_final": final},
    }
    out = {}
    for name, change in changes.items():
        t = {**{k: getattr(base, k) for k in Template.__dataclass_fields__}, **change}
        raw = shots.get(name, shots["main"])
        t["shots"] = _open_shots(raw, t) if is_open else raw
        out[name] = (LateQuestion if name == "late" else Template)(**t)
    return out


def _worded(design: Design, name: str, templates: dict[str, Template]) -> Design:
    return Design(
        name, design.protocol_version, design.mode, design.cells, design.channels, templates
    )


YESNO_FRESH = _fresh(YESNO_TRIO, "yesno_fresh")
OPEN_FRESH = _fresh(OPEN_TRIO, "open_fresh")
YESNO_WORDS = _worded(
    YESNO_TRIO, "yesno_words",
    _wordings(_Y, {"main": _YESNO_SHOTS, "examples": _YESNO_OTHER_SHOTS}, ()),
)  # fmt: skip
OPEN_WORDS = _worded(
    OPEN_TRIO, "open_words",
    _wordings(
        _O, {"main": _OPEN_SHOTS, "examples": _OPEN_OTHER_SHOTS, "late": _LATE_SHOTS},
        _OPEN_OTHER_FINAL_SHOTS,
    ),
)  # fmt: skip


def _drawn(design: Design, name: str, doc: str) -> Design:
    """P-017: the cells of the swap, for messages drawn at random. One run per draw."""
    return Design(
        name, design.protocol_version, design.mode,
        cells=(
            Cell("A", 1, doc=doc),
            Cell("A0", 1),
            Cell("B", 2, ("A",)),
            Cell("B0", 2, ("A0",)),
            Cell("B_ind", 2, doc=doc),
            *finals(("A", "B"), ("A0", "B"), ("A", "B0"), ("A0", "B0"), ("A", "B_ind"),
                    ("A0", "B_ind")),
        ),
        channels=("reason",),
        templates=design.templates,
    )  # fmt: skip


YESNO_DRAWN = _drawn(YESNO_TRIO, "yesno_drawn", "evidence")
OPEN_DRAWN = _drawn(OPEN_TRIO, "open_drawn", "both")
WORDINGS = tuple(OPEN_WORDS.templates)
DESIGNS = {
    d.name: d
    for d in (YESNO, OPEN, OPEN_SOURCE, YESNO_MORE, OPEN_MORE, YESNO_TRIO, OPEN_TRIO, *COUPLED,
              YESNO_FRESH, OPEN_FRESH, YESNO_WORDS, OPEN_WORDS, YESNO_DRAWN, OPEN_DRAWN)
}  # fmt: skip


def read_jsonl(path: Path) -> list[Row]:
    """Not `splitlines()`, which also cuts at the line separators a message may contain (U+2028)."""
    return [json.loads(x) for x in path.read_text().split("\n") if x]


@dataclass(frozen=True)
class Sampling:
    """P-017: messages are drawn instead of greedy. Readings of the final agent never are."""

    temperature: float
    draw: int
    seed: int = 0


class Backend(Protocol):
    meta: dict[str, Any]

    def render(self, messages: list[dict[str, str]]) -> str: ...
    def join(self, prompt: str, text: str) -> str: ...
    def score(self, texts: Sequence[str]) -> list[tuple[float, float]]: ...
    def logprob(self, pairs: Sequence[tuple[str, str]]) -> list[float]: ...
    def generate_line(
        self, texts: Sequence[str], max_new_tokens: int
    ) -> list[tuple[str, bool]]: ...
    def sample_line(
        self, texts: Sequence[str], max_new_tokens: int, temperature: float, seed: int
    ) -> list[tuple[str, bool]]: ...
    def close(self) -> None: ...


def build_messages(
    item: Item, cell: Cell, shown: Sequence[tuple[int, str]], template: Template
) -> list[dict[str, str]]:
    """Input builder Φ. `shown`: (agent number, message text) in speaking order. With nothing shown
    the message block is absent, so a deletion leaves no trace."""
    final = cell.kind == "final" and bool(template.ask_final)
    ask = template.ask_final if final else template.ask
    msgs = [{"role": "system", "content": template.system}]
    for u, a in template.shots_final if final else template.shots:
        msgs += [{"role": "user", "content": f"{u}\n{ask}"}, {"role": "assistant", "content": a}]
    parts = [template.doc.format(doc=item.docs[cell.doc])] if cell.doc else []
    question = f"Question: {item.question}"
    late = isinstance(template, LateQuestion)
    if not late:
        parts.append(question)
    if shown:
        parts.append(template.header)
        parts += [template.line.format(k=k, text=text) for k, text in shown]
    if late:
        parts.append(question)
    if cell.kind == "quiet":
        ask = QUIET + ask
    return msgs + [{"role": "user", "content": "\n".join([*parts, ask])}]


def message_text(row: Mapping[str, Any], channel: str) -> str:
    """What the other agents read. Yes/no design: "Yes. <reason>", or "Yes." in the answer
    channel. Stances of B and D are decided again in each channel, from what they read there."""
    if "logodds" not in row:
        return row["text"]
    word = "Yes." if row["logodds"] > 0 else "No."
    return f"{word} {row['text']}".strip() if channel == "reason" else word


BARE = "Best answer:"  # how every message of the open designs is asked to end


def given_answer(text: str) -> str:
    """The answer that a message of the open designs ends with, "" if it gives none."""
    found = re.findall(rf"{BARE}\s*(.*)", text, flags=re.IGNORECASE)
    return found[-1].strip() if found else ""


def _bare(
    mode: str, prompts: list[str], items: Sequence[Item], messages: Sequence[str],
    backend: Backend,
) -> list[Row]:  # fmt: skip
    rows: list[Row] = [{"qid": it.qid} for it in items]
    if mode == "yesno":
        for row, (lo, mass) in zip(rows, backend.score(prompts), strict=True):
            row |= {"logodds": lo, "mass": mass, "text": ""}
        return rows
    prompts = [backend.join(p, BARE) for p in prompts]
    pairs = [(p, " " + given_answer(m)) for p, m in zip(prompts, messages, strict=True)]
    for row, lp in zip(rows, backend.logprob(pairs), strict=True):
        row["logp"] = lp
    for row, (text, cut) in zip(rows, backend.generate_line(prompts, 24), strict=True):
        row |= {"text": f"{BARE} {text}", "truncated": cut}
    return rows


def _run_cell(
    design: Design,
    cell: Cell,
    channel: str,
    items: Sequence[Item],
    done: Mapping[str, list[Row]],
    backend: Backend,
    template: Template,
    max_new_tokens: int,
    sampling: Sampling | None = None,
) -> list[Row]:
    speaker = {c.name: c.position for c in design.cells}
    prompts = []
    for q, item in enumerate(items):
        shown = [(speaker[r], message_text(done[r][q], channel)) for r in cell.reads]
        prompts.append(backend.render(build_messages(item, cell, shown, template)))
    rows: list[Row] = [{"qid": it.qid} for it in items]
    if cell.kind == "relogp":
        texts = [message_text(r, channel) for r in done[cell.of]]
        for row, lp in zip(
            rows, backend.logprob(list(zip(prompts, texts, strict=True))), strict=True
        ):
            row["logp"] = lp
        return rows
    if cell.kind == "bare":
        texts = [message_text(r, channel) for r in done[cell.of]]
        return _bare(design.mode, prompts, items, texts, backend)
    word_only = channel == "answer"
    final = cell.kind == "final"
    seed = 0
    if sampling:
        seed = derive_seed(sampling.seed, "message", sampling.draw, channel, cell.name)
    return answer(
        design.mode, prompts, items, final, backend, max_new_tokens, word_only,
        None if final or sampling is None else (sampling.temperature, seed),
    )  # fmt: skip


def answer(
    mode: str,
    prompts: list[str],
    items: Sequence[Item],
    final: bool,
    backend: Backend,
    max_new_tokens: int,
    word_only: bool = False,
    drawn: tuple[float, int] | None = None,
) -> list[Row]:
    """One reading per question. Yes/no: log-odds, then a reason unless `final` or `word_only`.
    Open answers: a message, or log P(target) and the short answer if `final`.

    `drawn` (temperature, seed): the message is sampled, and so is its Yes or No. The sign of
    `logodds` always is what the agent says; `read` keeps the log-odds of the model."""
    rows: list[Row] = [{"qid": it.qid} for it in items]
    if mode == "yesno":
        for row, (lo, mass) in zip(rows, backend.score(prompts), strict=True):
            row |= {"logodds": lo, "mass": mass}
        if drawn:
            u = np.random.default_rng(derive_seed(drawn[1], "stance")).random(len(rows))
            for row, x in zip(rows, u, strict=True):
                lo = row["read"] = row["logodds"]
                yes = x < 1 / (1 + np.exp(-np.clip(lo / drawn[0], -50, 50)))
                row["logodds"] = abs(lo) if yes else -abs(lo)
        if final or word_only:
            return rows
        prompts = [
            backend.join(p, "Yes." if r["logodds"] > 0 else "No.")
            for p, r in zip(prompts, rows, strict=True)
        ]
    elif final:
        pairs = [(p, it.target) for p, it in zip(prompts, items, strict=True)]
        for row, lp in zip(rows, backend.logprob(pairs), strict=True):
            row["logp"] = lp
        max_new_tokens = 24
    if drawn:
        gen = backend.sample_line(prompts, max_new_tokens, *drawn)
    else:
        gen = backend.generate_line(prompts, max_new_tokens)
    for row, (text, cut) in zip(rows, gen, strict=True):
        row |= {"text": text, "truncated": cut}
    return rows


def cell_path(folder: Path, channel: str, name: str) -> Path:
    return folder / f"{channel}__{name.replace('|', '_').replace('~', '-given-')}.jsonl"


def import_cells(source: Path, resolved: Mapping[str, Any], items_text: str, out: Path) -> dict:
    """Copies the finished cells of `source` into `out` (P-010), for the questions of this run, and
    returns what was read. Refused unless questions, models, prompts and loading are the same."""
    cfg = json.loads((source / "config.resolved.json").read_text())
    old, new = DESIGNS[cfg["design"]], DESIGNS[resolved["design"]]
    if not (source / "DONE").exists() or old.sha256() != cfg["design_sha256"]:
        raise SystemExit(f"{source}: not finished, or made by another design")
    for k in ("models", "dataset", "question_set", "seed", "template", "load", "batch_size",
              "max_new_tokens", "protocol_version"):  # fmt: skip
        if cfg[k] != resolved[k]:
            raise SystemExit(f"{source}: {k} is {cfg[k]!r} there and {resolved[k]!r} here")
    at = {x: k for k, x in enumerate((source / "items.jsonl").read_text().split("\n")) if x}
    wanted = [x for x in items_text.split("\n") if x]
    if not set(wanted) <= set(at):
        raise SystemExit(f"{source}: other questions")
    rows = [at[x] for x in wanted]
    if old.templates != new.templates or not set(old.cells) <= set(new.cells):
        raise SystemExit(f"{source}: its prompts or cells are not part of {new.name}")
    out.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {"source": str(source), "design_sha256": cfg["design_sha256"]}
    record["cells"] = {}
    for channel in new.channels:
        for cell in old.cells:
            path = cell_path(source / "cells", channel, cell.name)
            text = path.read_text()
            record["cells"][path.name] = hashlib.sha256(text.encode()).hexdigest()
            lines = text.split("\n")
            kept = "".join(lines[k] + "\n" for k in rows)
            target = cell_path(out, channel, cell.name)
            if target.exists() and target.read_text() != kept:
                raise SystemExit(f"{target}: differs from {path}")
            target.write_text(kept)
    return record


def run_relay(
    design: Design,
    items: Sequence[Item],
    models: Sequence[str],
    make_backend: Callable[[str], Backend],
    out: Path,
    template: str = "main",
    max_new_tokens: int = 48,
    log: Callable[[str], None] = print,
    sampling: Sampling | None = None,
) -> None:
    """Runs every cell. `models`: model of positions 1..4. Each cell is saved when it is complete
    and read back on resume. One model is loaded at a time, in speaking order."""
    out.mkdir(parents=True, exist_ok=True)
    qids = [it.qid for it in items]
    done: dict[str, dict[str, list[Row]]] = {c: {} for c in design.channels}
    for pos in (1, 2, 3, 4):
        backend: Backend | None = None
        for cell in (c for c in design.cells if c.position == pos):
            for channel in design.channels:
                path = cell_path(out, channel, cell.name)
                if path.exists():
                    rows = read_jsonl(path)
                    if [r["qid"] for r in rows] != qids:
                        raise RuntimeError(f"{path}: other questions than this run")
                else:
                    t0 = time.time()
                    if cell.kind == "copy":
                        rows = done[channel][cell.of]
                    else:
                        if backend is None:
                            backend = make_backend(models[pos - 1])
                        rows = _run_cell(
                            design, cell, channel, items, done[channel], backend,
                            design.templates[template], max_new_tokens, sampling,
                        )  # fmt: skip
                    tmp = path.with_suffix(".tmp")
                    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
                    tmp.rename(path)
                    log(f"{channel:6s} {cell.name:12s} {len(rows)} rows {time.time() - t0:6.1f} s")
                done[channel][cell.name] = rows
        if backend is not None:
            backend.close()
