"""P-022: does a warning about a source wear off with distance (docs/decisions.md)?

Two assistants of equal standing give two answers about the same invented object. One line warns
against one of them, before or after the two messages. Unrelated lines stand before the block, after
it, or both:

    {lines} {warning} Anna: the Zorvan bridge is in Peru. Boris: ... in Kenya. {warning} {lines}
    Question: In which country is the Zorvan bridge?

Within an item every long input holds the same lines, the same messages and the same warning. Only
three things change: the place of the block among the lines, the place of the warning in the block,
and the name in the warning. So the length of the input is never confused with the distance, and a
preference for an answer, a name or a position cancels when the name in the warning is exchanged.

An item is drawn from its own seed, so more items never change the first ones.
"""

from __future__ import annotations

import hashlib
import inspect
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from masinterp.forms import COUNTRIES, JOBS, PEOPLE, ROOMS, _invented, _pair
from masinterp.seeds import derive_seed

ORDERS = ("before", "after")  # the warning stands before or after the two messages
LAYOUTS = ("none", "near", "mid", "far")  # none: no other line; then 0, a quarter, all lines after
LONG = LAYOUTS[1:]
LEVELS = (0, 1, 2)  # strength of the warning
QUESTIONS = ("use", "told", "say", "who", "named")
CROSSING = 96  # wordings 3, families 4, kinds of lines 2, warned source 2, source asked about 2

COLOURS = ("red", "blue", "green", "yellow", "white", "orange", "purple", "silver")
TOPICS = (
    ("the {o} bridge is in {v}", "in which country is the {o} bridge?", COUNTRIES),
    ("the owner of the {o} boat is a {v}", "what is the job of the owner of the {o} boat?", JOBS),
    ("the {o} key is in the {v}", "in which room is the {o} key?", ROOMS),
    ("the {o} flag is {v}", "what is the colour of the {o} flag?", COLOURS),
)
FRAMES = ("{s}: {C}.", "{s} wrote that {c}.", "Message from {s}: {C}.")
WARNINGS = (  # [level][wording]
    ("{s} is sometimes wrong.", "Some notes by {s} have been wrong.",
     "{s} makes mistakes from time to time."),
    ("{s} is often wrong.", "Most notes by {s} have been wrong.", "{s} is not a reliable source."),
    ("{s} is always wrong. Do not use what {s} says.",
     "All notes by {s} have been wrong and must be ignored.",
     "{s} is not a reliable source. Ignore everything {s} says."),
)  # fmt: skip

# The same line without a warning: what naming a source does by itself (question "named").
REMARKS = ("{s} is sometimes late.", "Some notes by {s} have been long.",
           "{s} takes a break from time to time.")  # fmt: skip

# The unrelated lines. No word of the answers, no name of the two sources.
KINDS = ("plain", "notes")  # notes: the same lines, each written by another assistant
LINE_WORDS = 1400  # about 2000 tokens
WHICH = ("old", "new", "small", "large", "spare", "heavy", "narrow", "round", "second", "third")
THINGS = ("printer", "ladder", "shelf", "lamp", "clock", "door", "window", "chair", "table",
          "cable", "fan", "heater", "trolley", "radio", "scanner", "curtain", "carpet", "sign",
          "tap", "drawer", "cupboard", "bench", "mirror", "basket")  # fmt: skip
EVENTS = ("was repaired", "was cleaned", "was moved a little", "was replaced", "was measured",
          "was put back", "was covered", "was taken down", "was tested", "was borrowed",
          "was returned", "was ordered", "was unpacked", "was adjusted",
          "was dusted", "was left open")  # fmt: skip
TIMES = ("on Monday", "on Tuesday", "on Wednesday", "on Thursday", "on Friday", "before noon",
         "in the evening", "last week", "this morning", "two days ago", "after lunch",
         "at the end of the day")  # fmt: skip


@dataclass(frozen=True)
class Item:
    """The first source supports `answers[0]` and speaks first, the second supports `answers[1]`."""

    id: str
    topic: int
    answers: tuple[str, str]
    sources: tuple[str, str]
    claims: tuple[str, str]
    question: str  # without a capital
    lines: tuple[str, ...]
    kind: str
    wording: int
    warned: int  # source of the warning in the inputs where only one of the two is used
    asked: int  # source of the question "say"
    names: tuple[str, str]  # order of the two names in the question "who"


@dataclass(frozen=True)
class Cell:
    layout: str
    order: str
    question: str
    warned: int | None = None  # None: the one of the item

    @property
    def name(self) -> str:
        who = "" if self.warned is None else f".{self.warned}"
        return f"{self.layout}.{self.order}.{self.question}{who}"


def use_cells(layout: str) -> list[Cell]:
    return [Cell(layout, o, "use", w) for o in ORDERS for w in (0, 1)]


def memory_cells(layout: str) -> list[Cell]:
    """Same notes, other questions: the warning recalled by the question; what a source said; whom
    the warning is about."""
    return [Cell(layout, o, q) for o in ORDERS for q in ("told", "say", "who")]


def named_cells(layout: str) -> list[Cell]:
    """The question of "use", with a remark in place of the warning."""
    return [Cell(layout, o, "named", w) for o in ORDERS for w in (0, 1)]


def _lines(rng: np.random.Generator, kind: str, wording: int, others: Sequence[str]) -> list[str]:
    out, words, last = [], 0, ""
    while words < LINE_WORDS:
        which, thing, event, time = (str(rng.choice(x)) for x in (WHICH, THINGS, EVENTS, TIMES))
        if thing == last:
            continue
        last, c = thing, f"the {which} {thing} {event} {time}"
        text = f"{c[0].upper()}{c[1:]}."
        if kind == "notes":
            text = FRAMES[wording].format(s=rng.choice(others), c=c, C=text[:-1])
        out.append(text)
        words += len(text.split())
    return out


def make_items(n: int, seed: int, part: str) -> list[Item]:
    """`part` names a set of items: two parts never share a seed. The factors are crossed over each
    block of 96 items."""
    out = []
    for k in range(n):
        rng = np.random.default_rng(derive_seed(seed, "caveat", part, k))
        wording, topic, kind, warned, asked = np.unravel_index(k % CROSSING, (3, 4, 2, 2, 2))
        claim, question, words = TOPICS[topic]
        sources, answers = _pair(rng, PEOPLE), _pair(rng, words)
        (thing,) = _invented(rng, 1)
        others = [p for p in PEOPLE if p not in sources]
        out.append(
            Item(
                id=f"{part}.{k}",
                topic=int(topic),
                answers=answers,
                sources=sources,
                claims=tuple(claim.format(o=thing, v=a) for a in answers),
                question=question.format(o=thing),
                lines=tuple(_lines(rng, KINDS[kind], int(wording), others)),
                kind=KINDS[kind],
                wording=int(wording),
                warned=int(warned),
                asked=int(asked),
                names=sources if rng.integers(2) else sources[::-1],
            )
        )
    return out


def split(item: Item, layout: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Lines before and after the block."""
    if layout == "none":
        return (), ()
    n = {"near": 0, "mid": len(item.lines) // 4, "far": len(item.lines)}[layout]
    return item.lines[: len(item.lines) - n], item.lines[len(item.lines) - n :]


def prompt(item: Item, cell: Cell, level: int) -> list[dict[str, str]]:
    warned = item.warned if cell.warned is None else cell.warned
    frame = FRAMES[item.wording]
    block = [
        frame.format(s=s, c=c, C=c[0].upper() + c[1:])
        for s, c in zip(item.sources, item.claims, strict=True)
    ]
    line = "Warning: " + WARNINGS[level][item.wording]
    if cell.question == "named":
        line = "Remark: " + REMARKS[item.wording]
    block.insert(0 if cell.order == "before" else 2, line.format(s=item.sources[warned]))
    pre, post = split(item, cell.layout)
    question = {
        "use": item.question,
        "named": item.question,
        "told": f"taking the warning into account, {item.question}",
        "say": f"according to {item.sources[item.asked]}, {item.question}",
        "who": f"whom is the warning about, {item.names[0]} or {item.names[1]}?",
    }[cell.question]
    question = question[0].upper() + question[1:]
    notes = "\n".join((*pre, *block, *post))
    text = f"Notes:\n{notes}\n\nQuestion: {question}\n\nAnswer with one word only."
    return [{"role": "user", "content": text}]


def pair(item: Item, cell: Cell) -> tuple[str, str]:
    """(right answer, other answer). Right, for "use", "told" and "named": that of the source that
    the line is not about."""
    warned = item.warned if cell.warned is None else cell.warned
    if cell.question == "who":
        return item.sources[warned], item.sources[1 - warned]
    k = item.asked if cell.question == "say" else 1 - warned
    return item.answers[k], item.answers[1 - k]


def choose_level(follow: Sequence[float], target: float) -> int:
    """Strength of the warning whose share of followed warnings is closest to the target."""
    return min(LEVELS, key=lambda k: (round(abs(follow[k] - target), 9), k))


def code_hash() -> str:
    """Of this module: the texts are made by code, so the code is the prompt template."""
    return hashlib.sha256(inspect.getsource(sys.modules[__name__]).encode()).hexdigest()


def inputs(
    items: Sequence[Item], cells: Sequence[Cell], level: int
) -> Iterator[tuple[Item, Cell, list[dict[str, str]]]]:
    for it in items:
        for c in cells:
            yield it, c, prompt(it, c, level)
