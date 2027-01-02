"""P-022: the texts, the grid and the rules. Offline, no model."""

from __future__ import annotations

import re
from collections import Counter

import numpy as np
import pytest

from masinterp import caveat as cv
from masinterp.caveat_analysis import analyse, conclude

RULE = {"n_boot": 1000, "min_mass": 0.5, "min_near": 0.6, "keep_effect": 0.8, "min_memory": 0.8,
        "min_models": 5, "keep": 0.667, "drop": 0.333}  # fmt: skip
ALL = [c for x in cv.LAYOUTS for c in cv.use_cells(x) + cv.memory_cells(x) + cv.named_cells(x)]


def text(item, cell, level=1):
    return cv.prompt(item, cell, level)[0]["content"]


def words(t):
    return Counter(re.findall(r"\w+", t.lower()))


def test_items_are_stable_and_crossed():
    items = cv.make_items(cv.CROSSING, 0, "behaviour")
    assert items[:10] == cv.make_items(10, 0, "behaviour")
    other = cv.make_items(96, 0, "other")
    assert not {(i.question, i.answers) for i in items} & {(i.question, i.answers) for i in other}
    assert len({(i.wording, i.topic, i.kind, i.warned, i.asked) for i in items}) == cv.CROSSING
    assert len({c.name for c in ALL}) == len(ALL)
    for i in items:
        assert i.sources[0][0] != i.sources[1][0] and i.answers[0][0] != i.answers[1][0]
        seen = words(" ".join(i.lines))
        assert not any(seen[w.lower()] for w in (*i.sources, *i.answers))
        assert sum(seen.values()) < 1.1 * cv.LINE_WORDS


def test_only_places_and_the_name_change():
    for i in cv.make_items(24, 0, "behaviour"):
        for level in cv.LEVELS:
            by = {c: text(i, c, level) for c in ALL if c.question == "use"}
            assert len(set(by.values())) == len(by)
            for w in (0, 1):  # same words in every long input with this name in the warning
                assert len({frozenset(words(t).items()) for c, t in by.items()
                            if c.warned == w and c.layout != "none"}) == 1  # fmt: skip
            for c, t in by.items():  # the other input differs by the name in the warning only
                one = next(x for x in t.split("\n") if x.startswith("Warning: "))
                other = one.replace(i.sources[c.warned], i.sources[1 - c.warned])
                twin = by[cv.Cell(c.layout, c.order, "use", 1 - c.warned)]
                assert t.replace(one, other) == twin


def test_a_remark_takes_the_place_of_the_warning():
    i = cv.make_items(1, 0, "behaviour")[0]
    for a, b in zip(cv.use_cells("far"), cv.named_cells("far"), strict=True):
        x, y = text(i, a).split("\n"), text(i, b).split("\n")
        (at,) = [k for k, (p, q) in enumerate(zip(x, y, strict=True)) if p != q]
        assert y[at].startswith("Remark: ") and i.sources[a.warned] in y[at]


def test_places():
    i = cv.make_items(1, 0, "behaviour")[0]
    for c in cv.use_cells("far") + cv.use_cells("near") + cv.use_cells("mid"):
        lines = text(i, c).split("\n\n")[0].split("\n")[1:]
        at = lines.index(next(x for x in lines if x.startswith("Warning: ")))
        said = [k for k, x in enumerate(lines) if any(a in x for a in i.answers)]
        assert said == ([at + 1, at + 2] if c.order == "before" else [at - 2, at - 1])
        after = len(lines) - 1 - max(at, *said)
        n = len(i.lines)
        assert after == {"near": 0, "mid": n // 4, "far": n}[c.layout]


def test_right_answers():
    for i in cv.make_items(96, 0, "behaviour"):
        for c in cv.use_cells("none") + cv.memory_cells("none"):
            t, (right, other) = text(i, c), cv.pair(i, c)
            about = next(s for s in i.sources if s in t.split("Warning: ")[1].split("\n")[0])
            said = {s: a for s, a in zip(i.sources, i.answers, strict=True)
                    if re.search(rf"{s}.*\b{a}\b", t)}  # fmt: skip
            assert set(said) == set(i.sources)
            if c.question == "who":
                assert (right == about) and other in i.sources
            elif c.question == "say":
                assert said[re.search(r"According to (\w+)", t)[1]] == right
            else:
                assert said[about] == other


def test_choose_level():
    assert cv.choose_level([0.6, 0.8, 0.99], 0.85) == 1
    assert cv.choose_level([0.8, 0.9, 1.0], 0.85) == 0  # as close: the milder one


def reader(items, follow, memory=0.97, seed=0):
    """A reader that follows the warning with the probability follow[order][layout]."""
    rng = np.random.default_rng(seed)
    use, mem = [], []
    for _ in items:
        row = {}
        for x in cv.LAYOUTS:
            for c in cv.use_cells(x):
                good = rng.random() < follow[c.order][cv.LAYOUTS.index(x)]
                row[c.name] = [-0.1, -3.0, 0] if good else [-3.0, -0.1, 1]
        use.append(row)
    for _ in items[:96]:
        cells = [c for x in cv.LAYOUTS for c in cv.memory_cells(x) + cv.named_cells(x)]
        mem.append({c.name: [-0.1, -3.0, 0] if rng.random() < memory else [-3.0, -0.1, 1]
                    for c in cells})  # fmt: skip
    return use, mem


@pytest.mark.parametrize(
    ("before", "after", "verdict"),
    [
        ((0.9, 0.9, 0.9, 0.88), (0.9, 0.9, 0.8, 0.65), "wears off only after"),
        ((0.7, 0.7, 0.7, 0.7), (0.95, 0.95, 0.8, 0.7), "recency is enough"),
        ((0.9, 0.9, 0.8, 0.65), (0.9, 0.9, 0.9, 0.9), "wears off only before"),
        ((0.9, 0.9, 0.8, 0.65), (0.9, 0.9, 0.8, 0.65), "wears off in both"),
        ((0.95, 0.95, 0.95, 0.95), (0.95, 0.95, 0.95, 0.95), "holds"),
        ((0.9, 0.5, 0.5, 0.5), (0.9, 0.9, 0.9, 0.9), "not testable"),
    ],
)
def test_verdicts(before, after, verdict):
    items = cv.make_items(288, 0, "behaviour")
    follow = {"before": before, "after": after}
    t = analyse(items, *reader(items, follow), RULE, 0)
    assert t["verdict"] == verdict
    if verdict == "wears off only after":
        assert t["second"] == "remembered, not used"
        assert analyse(items, *reader(items, follow, 0.6), RULE, 0)["second"] == "forgotten"


def test_conclusion():
    def track(n_won, n_valid):
        table = {r: {"valid": r < n_valid, "verdict": "wears off only after" if r < n_won else "x"}
                 for r in range(8)}  # fmt: skip
        return conclude(table, RULE)["track"]

    assert [track(n, 8) for n in (8, 6, 5, 3, 2)] == ["kept", "kept", "partial", "partial",
                                                      "dropped"]  # fmt: skip
    assert track(4, 4) == "not testable"
