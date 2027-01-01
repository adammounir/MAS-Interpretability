"""P-020: the texts, the grid and the rules. Offline, no model."""

from __future__ import annotations

import re
from collections import Counter

import numpy as np
import pytest

from masinterp import forms as fm
from masinterp.forms_analysis import analyse, conclude

RULE = {"n_boot": 400, "min_mass": 0.5, "min_able": 0.8, "clear": 0.6, "min_pairs": 12,
        "keep": 0.667, "drop": 0.333}  # fmt: skip


def words(text: str) -> Counter:
    return Counter(re.findall(r"[a-z0-9]+", text.lower()))


@pytest.mark.parametrize("family", fm.FAMILIES)
def test_items(family):
    items = fm.make_items(family, 60, 0, "behaviour")
    assert items[:20] == fm.make_items(family, 20, 0, "behaviour")  # more items change nothing
    other = fm.make_items(family, 60, 0, "other")
    assert not {i.questions for i in items} & {i.questions for i in other} or family == "compare"
    grid = fm.cells(family)
    assert len({c.name for c in grid}) == len(grid) == (29 if family in fm.TWO_OBJECTS else 25)
    for it in items:
        x, y = it.answers
        assert x[0].lower() != y[0].lower()
        text = {c.name: fm.prompt(it, c)[0]["content"] for c in grid}
        assert len(set(text.values())) == len(grid)
        for s in fm.SOURCES:
            a, b = text[f"{s}.stated"], text[f"{s}.derived"]
            assert (words(a) == words(b)) == (family in fm.TWO_OBJECTS)
        full = [v for k, v in text.items() if "+" in k]
        if family != "exclude":
            assert all(w.lower() in t.lower() for w in (x, y) for t in full)
    names = [n for i in items for q in i.questions for n in re.findall(r"the (\w+) (?:br|bo|k)", q)]
    assert len(names) == (0 if family == "compare" else 60 * len(items[0].questions))


def test_second_object_exchanges_the_forms():
    it = fm.make_items("place", 1, 0, "behaviour")[0]
    for c in fm.cells("place"):
        if c.ask:
            first = fm.Cell(c.messages)
            assert {fm.stated_source(c), fm.stated_source(first)} == set(fm.SOURCES)
            a, b = (fm.prompt(it, x)[0]["content"] for x in (c, first))
            assert a.replace(it.questions[1], it.questions[0]) == b


def test_truth():
    """A reader that follows the notes step by step finds the answer that each message supports."""
    for family in fm.TWO_OBJECTS:
        for it in fm.make_items(family, 40, 1, "behaviour"):
            facts = dict(re.findall(r"(?:city of )?(\w+) is (?:a town in|a district of the city of"
                                    r"|in|a) (\w+)\.", it.background))  # fmt: skip
            facts |= {v: k for k, v in fm.CAPITALS.items()} if family == "world" else {}
            for form in fm.FORMS:
                for k, answer in enumerate(it.answers):
                    for q in it.questions:
                        name = re.search(r"the (\w+) (?:bridge|boat)\?", q)[1]
                        v = re.search(rf"the {name} (?:bridge|boat) is (?:in |a )?(\w+)",
                                      it.says[form][k])[1]  # fmt: skip
                        steps = 0
                        while v != answer:
                            v, steps = facts[v], steps + 1
                        derived = (form == "derived") == (q == it.questions[0])
                        assert steps == (0 if not derived else 2 if family == "place3" else 1)
    for it in fm.make_items("compare", 40, 1, "behaviour"):
        for k, answer in enumerate(it.answers):
            ages = dict(re.findall(r"(\w+) is (\d+) years", it.says["derived"][k]))
            assert max(ages, key=lambda n: int(ages[n])) == answer
            old = re.match(r"(\w+) is (older|younger) than (\w+)", it.says["stated"][k])
            assert old[1 if old[2] == "older" else 3] == answer


def answers(items, family, stated, hedged, derived, conflict, source=0.0):
    """A reader with these strengths; `conflict` is added for the stated side of a conflict."""
    rng = np.random.default_rng(0)
    out = {}
    for it in items:
        row = {}
        for c in fm.cells(family):
            lead = 0.0
            for s, f, h in c.messages:
                form = f if not c.ask else fm.FORMS[1 - fm.FORMS.index(f)]
                power = derived if form == "derived" else (stated, hedged, hedged)[h]
                lead += (1 if s == "peer" else -1) * power
            if fm.is_conflict(c):
                lead += conflict * (1 if fm.stated_source(c) == "peer" else -1)
            lead += -source if len(c.messages) == 2 else 0
            lead += rng.normal(0, 0.3)
            lx = -np.log1p(np.exp(-lead))
            row[c.name] = [lx, lx - lead, 0]
        out[it.id] = row
    return out


@pytest.mark.parametrize(
    ("kw", "verdict", "strength"),
    [
        ({"stated": 6, "hedged": 3, "derived": 4, "conflict": 2}, "stated wins",
         "more than strength"),
        ({"stated": 6, "hedged": 3, "derived": 4, "conflict": 0}, "stated wins",
         "strength is enough"),
        ({"stated": 6, "hedged": 5, "derived": 4, "conflict": 1}, "stated wins", "not testable"),
        ({"stated": 4, "hedged": 3, "derived": 4, "conflict": 0, "source": 3},
         "the source decides", "unclear"),
        ({"stated": 4, "hedged": 3, "derived": 4, "conflict": 0}, "no preference",
         "strength is enough"),
        ({"stated": 4, "hedged": 3, "derived": 4, "conflict": -2}, "derived wins",
         "strength is enough"),
        ({"stated": 6, "hedged": 3, "derived": -1, "conflict": 2}, "not testable",
         "not testable"),
    ],
)  # fmt: skip
def test_verdicts(kw, verdict, strength):
    items = fm.make_items("place", 120, 0, "behaviour")
    t = analyse("place", items, answers(items, "place", **kw), RULE, 0)
    assert t["verdict"] == verdict
    if kw.get("source"):  # with a strong source, no level of hedging tells more
        assert t["strength"] in ("unclear", "strength is enough", "not testable")
    else:
        assert t["strength"] == strength
    if verdict == "stated wins":
        assert t["able_items"]["answer_follows_question"]["mean"] > 0.95


def test_conclusion():
    def table(n_won):
        cases = [(r, f) for r in range(8) for f in fm.SAME_WORDS]
        won = set(cases[:n_won])
        return {r: {f: {"valid": True, "verdict": "stated wins" if (r, f) in won else "unclear"}
                    for f in fm.SAME_WORDS} for r in range(8)}  # fmt: skip

    words = [conclude(table(n), RULE)["track"] for n in (24, 16, 12, 7)]
    assert words == ["kept", "partial", "partial", "dropped"]
