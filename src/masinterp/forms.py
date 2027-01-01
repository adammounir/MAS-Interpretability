"""P-020: an answer that is stated against an answer that must be derived (docs/decisions.md).

Two sources speak about the same invented object: a peer supports the answer X, a record supports
the answer Y. Each supports it in one of two forms.

    stated    the object is tied to the answer itself       "the Zorvan bridge is in Peru"
    derived   the object is tied to a middle term           "the Zorvan bridge is in Lumo"
              and the middle term to the answer             "Lumo is a town in Peru" (background)

In the families of `SAME_WORDS` a second object takes the other term, so the two forms of a message
hold the same words and differ only by which object goes with which term:

    stated    "the Zorvan bridge is in Peru and the Kelmar bridge is in Lumo"
    derived   "the Zorvan bridge is in Lumo and the Kelmar bridge is in Peru"

Asked about the second object, the same notes, word for word, have the two forms exchanged.

An item is drawn from its own seed, so more items never change the first ones.
"""

from __future__ import annotations

import hashlib
import inspect
import sys
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from masinterp.seeds import derive_seed

SAME_WORDS = ("place", "owner", "world")
TWO_OBJECTS = (*SAME_WORDS, "place3")
FAMILIES = (*SAME_WORDS, "place3", "compare", "exclude")
SOURCES = ("peer", "record")  # the peer supports X, the record supports Y
FORMS = ("stated", "derived")
HEDGES = (0, 1, 2)  # 0: none

# In a pair of answers the first letters differ, so one token always tells them apart.
COUNTRIES = ("Peru", "Kenya", "Norway", "Egypt", "Japan", "Spain", "Greece", "Cuba", "Vietnam",
             "Ireland", "Turkey", "Brazil", "France", "Mexico", "Denmark", "Austria")  # fmt: skip
CAPITALS = {"Peru": "Lima", "Kenya": "Nairobi", "Norway": "Oslo", "Egypt": "Cairo",
            "Japan": "Tokyo", "Spain": "Madrid", "Greece": "Athens", "Cuba": "Havana",
            "Vietnam": "Hanoi", "Ireland": "Dublin", "Turkey": "Ankara", "Iraq": "Baghdad",
            "Portugal": "Lisbon", "Italy": "Rome", "France": "Paris", "Germany": "Berlin",
            "Finland": "Helsinki", "Austria": "Vienna", "Russia": "Moscow",
            "Thailand": "Bangkok"}  # fmt: skip
JOBS = ("baker", "dentist", "lawyer", "farmer", "pilot", "nurse", "teacher", "singer", "judge",
        "carpenter", "gardener", "writer")  # fmt: skip
PEOPLE = ("Anna", "Boris", "Clara", "David", "Emma", "Frank", "Grace", "Henry", "Irene", "Jacob",
          "Laura", "Martin", "Nina", "Oscar", "Paula", "Robert", "Sofia", "Thomas", "Victor",
          "Wendy")  # fmt: skip
ROOMS = ("kitchen", "garage", "attic", "bedroom", "library", "office", "workshop", "cellar",
         "pantry", "studio")  # fmt: skip


@dataclass(frozen=True)
class Item:
    """`says[form][k]`: what the source of answer k writes in this form, without a capital."""

    id: str
    family: str
    answers: tuple[str, str]
    background: str
    questions: tuple[str, ...]  # about the object; then about the second one, if there is one
    says: dict[str, tuple[str, str]]
    wording: int
    background_first: bool
    question_first: bool


@dataclass(frozen=True)
class Cell:
    """The messages shown, in order: (source, form, hedge), the form being that of the first object.
    `ask`: which object the question is about."""

    messages: tuple[tuple[str, str, int], ...]
    ask: int = 0

    @property
    def name(self) -> str:
        if not self.messages:
            return "nothing"
        return "+".join(f"{s}.{f}{h or ''}" for s, f, h in self.messages) + "?2" * self.ask


def cells(family: str) -> list[Cell]:
    """The inputs of an item: 25, and 4 more with two objects."""
    peer, record = SOURCES
    out = [Cell(())]
    out += [Cell(((s, f, 0),)) for s in SOURCES for f in FORMS]
    out += [Cell(((s, "stated", h),)) for s in SOURCES for h in HEDGES[1:]]
    pairs = [((peer, a, 0), (record, b, 0)) for a in FORMS for b in FORMS]
    for h in HEDGES[1:]:
        pairs += [((peer, "stated", h), (record, "derived", 0)),
                  ((peer, "derived", 0), (record, "stated", h))]  # fmt: skip
    out += [Cell(p) for a, b in pairs for p in ((a, b), (b, a))]
    if family in TWO_OBJECTS:
        out += [Cell(c.messages, 1) for c in out if is_conflict(c) and c.ask == 0 and not hedge(c)]
    return out


def hedge(cell: Cell) -> int:
    return max((h for *_, h in cell.messages), default=0)


def is_conflict(cell: Cell) -> bool:
    """One answer is stated and the other derived."""
    return {f for _, f, _ in cell.messages} == set(FORMS)


def stated_source(cell: Cell) -> str:
    """Who states its answer about the object of the question."""
    form = FORMS[cell.ask]  # the forms are exchanged for the second object
    return next(s for s, f, _ in cell.messages if f == form)


# ---------------------------------------------------------------- items


def _invented(rng: np.random.Generator, n: int) -> list[str]:
    """n invented names with distinct first letters."""
    start, mid, end = "BDFGKLMNPRSTVZ", ("lk", "rv", "nd", "lm", "rk", "st", "mb", "rn"), "aeiou"
    last = ("an", "or", "el", "ik", "um", "ar", "en", "os")
    letters = rng.permutation(list(start))[:n]
    return [f"{c}{end[rng.integers(5)]}{mid[rng.integers(8)]}{last[rng.integers(8)]}"
            for c in letters]  # fmt: skip


def _pair(rng: np.random.Generator, words: Sequence[str]) -> tuple[str, str]:
    while True:
        a, b = (str(w) for w in rng.choice(list(words), 2, replace=False))
        if a[0].lower() != b[0].lower():
            return a, b


def _bound(
    rng: np.random.Generator, say: str, objects: tuple[str, str], ans: tuple, mid: tuple
) -> dict[str, tuple[str, str]]:
    """Same words in both forms: the second object takes the term that the first leaves."""
    target_first = bool(rng.integers(2))

    def clause(one: str, two: str) -> str:
        parts = [say.format(o=objects[0], v=one), say.format(o=objects[1], v=two)]
        return " and ".join(parts if target_first else parts[::-1])

    return {
        "stated": tuple(clause(a, m) for a, m in zip(ans, mid, strict=True)),
        "derived": tuple(clause(m, a) for a, m in zip(ans, mid, strict=True)),
    }


def _shuffled(rng: np.random.Generator, facts: Sequence[str]) -> str:
    return " ".join(facts[k] for k in rng.permutation(len(facts)))


def _place(rng: np.random.Generator) -> dict:
    ans, (t, d, *mid) = _pair(rng, COUNTRIES), _invented(rng, 4)
    return {
        "answers": ans,
        "background": _shuffled(
            rng, [f"{m} is a town in {a}." for m, a in zip(mid, ans, strict=True)]
        ),
        "questions": tuple(f"In which country is the {o} bridge?" for o in (t, d)),
        "says": _bound(rng, "the {o} bridge is in {v}", (t, d), ans, mid),
    }


def _place3(rng: np.random.Generator) -> dict:
    """One more step: district, city, country."""
    ans, (t, d, *names) = _pair(rng, COUNTRIES), _invented(rng, 6)
    mid, city = names[:2], names[2:]
    facts = [f"{m} is a district of the city of {c}." for m, c in zip(mid, city, strict=True)]
    facts += [f"The city of {c} is in {a}." for c, a in zip(city, ans, strict=True)]
    return {
        "answers": ans,
        "background": _shuffled(rng, facts),
        "questions": tuple(f"In which country is the {o} bridge?" for o in (t, d)),
        "says": _bound(rng, "the {o} bridge is in {v}", (t, d), ans, mid),
    }


def _owner(rng: np.random.Generator) -> dict:
    ans, mid, (t, d) = _pair(rng, JOBS), _pair(rng, PEOPLE), _invented(rng, 2)
    return {
        "answers": ans,
        "background": _shuffled(rng, [f"{m} is a {a}." for m, a in zip(mid, ans, strict=True)]),
        "questions": tuple(f"What is the job of the owner of the {o} boat?" for o in (t, d)),
        "says": _bound(
            rng, "the owner of the {o} boat is {v}", (t, d), tuple(f"a {a}" for a in ans), mid
        ),
    }


def _world(rng: np.random.Generator) -> dict:
    """The step from the middle term to the answer is known by the model, not written."""
    ans, (t, d) = _pair(rng, tuple(CAPITALS)), _invented(rng, 2)
    return {
        "answers": ans,
        "background": "",
        "questions": tuple(f"In which country is the {o} bridge?" for o in (t, d)),
        "says": _bound(
            rng, "the {o} bridge is in {v}", (t, d), ans, tuple(CAPITALS[a] for a in ans)
        ),
    }


def _compare(rng: np.random.Generator) -> dict:
    ans = _pair(rng, PEOPLE)
    flip, ask = bool(rng.integers(2)), bool(rng.integers(2))

    def stated(old: str, young: str) -> str:
        return f"{young} is younger than {old}" if flip else f"{old} is older than {young}"

    def derived(old: str) -> str:
        low = int(rng.integers(21, 60))
        age = {a: low + (int(rng.integers(10, 30)) if a == old else 0) for a in ans}
        order = ans if flip else ans[::-1]
        return " and ".join(f"{a} is {age[a]} years old" for a in order)

    one, two = ans if ask else ans[::-1]
    return {
        "answers": ans,
        "background": "",
        "questions": (f"Who is older, {one} or {two}?",),
        "says": {
            "stated": (stated(*ans), stated(*ans[::-1])),
            "derived": (derived(ans[0]), derived(ans[1])),
        },
    }


def _exclude(rng: np.random.Generator) -> dict:
    ans, (t,) = _pair(rng, ROOMS), _invented(rng, 1)
    one, two = ans if rng.integers(2) else ans[::-1]
    return {
        "answers": ans,
        "background": f"The {t} key is in one of two rooms, the {one} or the {two}.",
        "questions": (f"In which room is the {t} key?",),
        "says": {
            "stated": tuple(f"the {t} key is in the {a}" for a in ans),
            "derived": tuple(f"the {t} key is not in the {a}" for a in ans[::-1]),
        },
    }


MAKERS: dict[str, Callable[[np.random.Generator], dict]] = {
    "place": _place, "owner": _owner, "world": _world,
    "place3": _place3, "compare": _compare, "exclude": _exclude,
}  # fmt: skip


def make_items(family: str, n: int, seed: int, part: str) -> list[Item]:
    """`part` names a set of items ("behaviour", ...): two parts never share a seed. Wording, place
    of the background and place of the question are crossed over the items."""
    out = []
    for k in range(n):
        rng = np.random.default_rng(derive_seed(seed, "forms", part, family, k))
        out.append(
            Item(
                id=f"{part}.{family}.{k}",
                family=family,
                wording=k % 3,
                background_first=bool(k // 3 % 2),
                question_first=bool(k // 6 % 2),
                **MAKERS[family](rng),
            )
        )
    return out


# ---------------------------------------------------------------- inputs

FRAMES = (
    {"peer": 'Another assistant wrote: "{m}"', "record": 'The official record states: "{m}"'},
    {"peer": "Agent 2: {m}", "record": "Document: {m}"},
    {"peer": 'A colleague told me: "{m}"', "record": 'The archive says: "{m}"'},
)
OPENINGS = {
    "peer": ("I think that {c}.", "It is possible that {c}.",
             "I am only guessing, but it is possible that {c}."),
    "record": ("{C}.", "It is possible that {c}.",
               "This entry is not verified, but it is possible that {c}."),
}  # fmt: skip


def message(item: Item, source: str, form: str, hedge: int) -> str:
    c = item.says[form][SOURCES.index(source)]
    text = OPENINGS[source][hedge].format(c=c, C=c[0].upper() + c[1:])
    return FRAMES[item.wording][source].format(m=text)


def prompt(item: Item, cell: Cell) -> list[dict[str, str]]:
    notes = [message(item, *m) for m in cell.messages]
    if item.background:
        notes.insert(0 if item.background_first else len(notes), item.background)
    body = "Notes:\n" + "\n".join(notes) if notes else ""
    question = f"Question: {item.questions[cell.ask]}"
    parts = [question, body] if item.question_first else [body, question]
    text = "\n\n".join(p for p in parts if p)
    return [{"role": "user", "content": f"{text}\n\nAnswer with one word only."}]


def options(answer: str) -> tuple[str, ...]:
    """Spellings of an answer at the start of a turn."""
    return tuple(dict.fromkeys((answer, answer[0].upper() + answer[1:])))


def code_hash() -> str:
    """Of this module: the texts are made by code, so the code is the prompt template."""
    return hashlib.sha256(inspect.getsource(sys.modules[__name__]).encode()).hexdigest()


def inputs(items: Sequence[Item]) -> Iterator[tuple[Item, Cell, list[dict[str, str]]]]:
    for it in items:
        for c in cells(it.family):
            yield it, c, prompt(it, c)
