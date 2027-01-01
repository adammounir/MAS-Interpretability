"""P-021: the texts and the terms that are delayed. Offline."""

from __future__ import annotations

import re
from collections import Counter

import pytest

from masinterp import forms as fm
from masinterp import race


@pytest.mark.parametrize("family", race.FAMILIES)
def test_inputs(family):
    items = race.make(family, 48, 0, "race")
    assert items[:10] == race.make(family, 10, 0, "race")
    combos = {(r.item.wording, r.item.background_first, r.item.question_first, r.stater,
               r.stater_first) for r in items}  # fmt: skip
    assert len(combos) == 48
    for r in items:
        x, y, z = r.answers()
        assert len({w[0].lower() for w in (x, y, z)}) == 3
        facts = {v: k for k, v in fm.CAPITALS.items()} if family == "world" else {}
        facts |= dict(re.findall(r"(\w+) is (?:a town in|a) (\w+)\.", r.item.background))
        swapped = dict(re.findall(r"(\w+) is (?:a town in|a) (\w+)\.", r.swapped))
        assert Counter(r.swapped.split()) == Counter(r.item.background.split())
        names = {g.name: g for g in race.grid(r)}
        for name, g in names.items():
            t = race.text(r, g)[0]["content"]
            first = [s for s, *_ in g.messages][0]
            if len(g.messages) == 2:
                assert (first == r.stater) == r.stater_first
            if not g.gated:
                continue
            a, b = race.term(r, g, t)
            word = t[a:b]
            if name in ("alone.stated", "equal", "conflict"):
                assert word == x  # the stated answer itself
            elif name == "conflict.control":
                assert facts[word] == x  # the other term of the same message
            else:
                assert facts[word] == y  # the middle term of the other source
                if r.swapped:
                    assert swapped[word] == z
        if family == "world":
            assert not r.swapped and "conflict.swapped" not in names
        else:
            a, b = (race.text(r, names[n])[0]["content"] for n in ("conflict", "conflict.swapped"))
            assert a != b and Counter(re.findall(r"\w+", a)) == Counter(re.findall(r"\w+", b))
