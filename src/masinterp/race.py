"""P-021: inputs of the race experiment (docs/decisions.md).

Same texts as P-020 (`masinterp.forms`), with a third answer Z that only the background names, so
that the background can be swapped without changing a word of the notes:

    notes     "Lumo is a town in Kenya. Dravik is a town in Norway."
    swapped   "Lumo is a town in Norway. Dravik is a town in Kenya."

One source states its answer X, the other one supports Y. Which source states, and which message
comes first, are crossed over the items. A *term* is the word that a message ties to an object; the
reading gate (`masinterp.whitebox.gate`) is set on terms.
"""

from __future__ import annotations

import hashlib
import inspect
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from masinterp import forms as fm
from masinterp.seeds import derive_seed

FAMILIES = fm.SAME_WORDS


@dataclass(frozen=True)
class RaceItem:
    """`item` holds X and Y as in P-020: the peer supports `item.answers[0]`, the record
    `item.answers[1]`. `stater` is the source of the stated answer in a conflict."""

    item: fm.Item
    swapped: str  # background where the middle term of the other source leads to Z
    third: str
    objects: tuple[str, str]
    stater: str
    stater_first: bool

    @property
    def other(self) -> str:
        return fm.SOURCES[1 - fm.SOURCES.index(self.stater)]

    def answers(self) -> tuple[str, str, str]:
        """X (of the stater), Y (of the other source), Z."""
        x = fm.SOURCES.index(self.stater)
        return self.item.answers[x], self.item.answers[1 - x], self.third


def _three(rng: np.random.Generator, words: Sequence[str]) -> tuple[str, str, str]:
    while True:
        out = tuple(str(w) for w in rng.choice(list(words), 3, replace=False))
        if len({w[0].lower() for w in out}) == 3:
            return out


def make(family: str, n: int, seed: int, part: str) -> list[RaceItem]:
    out = []
    for k in range(n):
        rng = np.random.default_rng(derive_seed(seed, "race", part, family, k))
        t, d, *towns = fm._invented(rng, 5)
        if family == "place":
            words, mid = _three(rng, fm.COUNTRIES), tuple(towns)
            fact, say = "{m} is a town in {a}.", "the {o} bridge is in {v}"
            ask, said = "In which country is the {o} bridge?", words
        elif family == "owner":
            words, mid = _three(rng, fm.JOBS), _three(rng, fm.PEOPLE)
            fact, say = "{m} is a {a}.", "the owner of the {o} boat is {v}"
            ask, said = (
                "What is the job of the owner of the {o} boat?",
                tuple(f"a {w}" for w in words),
            )
        else:  # the last step is in the weights: no background, nothing to swap
            words = _three(rng, tuple(fm.CAPITALS))
            mid, fact = tuple(fm.CAPITALS[w] for w in words), ""
            say, ask, said = (
                "the {o} bridge is in {v}",
                "In which country is the {o} bridge?",
                words,
            )
        says = fm._bound(rng, say, (t, d), said[:2], mid[:2])
        order = rng.permutation(3)
        record_states = bool(k // 12 % 2)
        moved = (words[0], words[2], words[1]) if not record_states else (words[2], *words[1::-1])
        # the stater's own middle term keeps its answer; the other one exchanges with the third

        def notes(to: Sequence[str], fact: str = fact, mid: tuple = mid, order=order) -> str:
            return " ".join(fact.format(m=mid[j], a=to[j]) for j in order) if fact else ""

        item = fm.Item(
            id=f"{part}.{family}.{k}",
            family=family,
            answers=(words[0], words[1]),
            background=notes(words),
            questions=tuple(ask.format(o=o) for o in (t, d)),
            says=says,
            wording=k % 3,
            background_first=bool(k // 3 % 2),
            question_first=bool(k // 6 % 2),
        )
        out.append(
            RaceItem(
                item=item,
                swapped=notes(moved),
                third=words[2],
                objects=(t, d),
                stater=fm.SOURCES[record_states],
                stater_first=bool(k // 24 % 2),
            )
        )
    return out


@dataclass(frozen=True)
class Input:
    """`gated`: (source, which object) whose term is delayed, or None."""

    name: str
    messages: tuple[tuple[str, str, int], ...]
    gated: tuple[str, int] | None = None
    swapped: bool = False


def grid(r: RaceItem) -> list[Input]:
    """Names use `s` for the stater and `o` for the other source."""
    s, o = r.stater, r.other

    def pair(a: tuple[str, str, int], b: tuple[str, str, int]) -> tuple:
        return (a, b) if r.stater_first else (b, a)

    out = [
        Input("alone.stated", ((s, "stated", 0),), (s, 0)),
        Input("alone.derived", ((o, "derived", 0),), (o, 0)),
        Input("equal", pair((s, "stated", 0), (o, "stated", 0)), (s, 0)),
        Input("conflict", pair((s, "stated", 0), (o, "derived", 0)), (s, 0)),
        Input("conflict.derived_late", pair((s, "stated", 0), (o, "derived", 0)), (o, 0)),
        Input("conflict.control", pair((s, "stated", 0), (o, "derived", 0)), (s, 1)),
    ]
    for h in fm.HEDGES[1:]:
        out += [
            Input(f"alone.hedged{h}", ((s, "stated", h),)),
            Input(f"equal.hedged{h}", pair((s, "stated", h), (o, "stated", 0))),
            Input(f"conflict.hedged{h}", pair((s, "stated", h), (o, "derived", 0))),
        ]
    if r.swapped:
        out += [
            Input("alone.derived.swapped", ((o, "derived", 0),), None, True),
            Input("conflict.swapped", pair((s, "stated", 0), (o, "derived", 0)), None, True),
        ]
    return out


def text(r: RaceItem, x: Input) -> list[dict[str, str]]:
    item = r.item
    if x.swapped:
        item = fm.Item(**{**item.__dict__, "background": r.swapped})
    return fm.prompt(item, fm.Cell(x.messages))


def term(r: RaceItem, x: Input, rendered: str) -> tuple[int, int]:
    """Characters of the gated term in the rendered prompt."""
    source, which = x.gated
    form, hedge = next((f, h) for s, f, h in x.messages if s == source)
    said = fm.message(r.item, source, form, hedge)
    at = rendered.index(said)
    hit = re.search(rf"{r.objects[which]} (?:bridge|boat) is (?:in |a )?(\w+)", said)
    return at + hit.start(1), at + hit.end(1)


def code_hash() -> str:
    """Of the two modules that write the texts."""
    source = inspect.getsource(sys.modules[__name__]) + fm.code_hash()
    return hashlib.sha256(source.encode()).hexdigest()
