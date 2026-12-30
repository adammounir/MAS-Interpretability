"""P-016 on simulated agents: offline, no model."""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path

import pytest
import yaml

from masinterp.fresh import fresh_columns, one_sided, over_wordings
from masinterp.relay import DESIGNS, QUIET, WORDINGS, Cell, Item, build_messages, run_relay
from masinterp.tasks import unused
from masinterp.trios import RATIOS
from scripts.analyze_fresh import fresh, words
from tests.test_coupled import OPEN_ITEMS, YESNO_ITEMS, OpenGame
from tests.test_relay import YesNoMock

CONFIGS = Path(__file__).resolve().parents[1] / "experiments/configs"
CFG = yaml.safe_load((CONFIGS / "p016_analysis.yaml").read_text()) | {"n_boot": 200}


def hide(prompt):
    """A quiet agent acts as if it had read no message."""
    keep = [x for x in prompt.split("\n") if "gent " not in x]
    return "\n".join(keep) if QUIET.strip() in prompt else prompt


class QuietYesNo(YesNoMock):
    def _one(self, text):
        return super()._one(hide(text))


class QuietOpen(OpenGame):
    def render(self, messages):  # the mock finds messages by their dash
        return re.sub(r"^(Agent \d|<message )", r"- \1", super().render(messages), flags=re.M)

    def generate_line(self, texts, max_new_tokens):
        return super().generate_line([hide(t) for t in texts], max_new_tokens)


def write(folder, design, items, make, template="main"):
    folder.mkdir(parents=True)
    cfg = {"design": design.name, "design_sha256": design.sha256()}
    (folder / "config.resolved.json").write_text(json.dumps(cfg))
    (folder / "items.jsonl").write_text("".join(json.dumps(asdict(i)) + "\n" for i in items))
    run_relay(design, items, ["m"] * 4, make, folder / "cells", template, log=lambda _: None)
    (folder / "DONE").write_text("x")


def test_fresh_with_known_agents(tmp_path):
    """C adds up the messages: the credit of a relayed source is half of its effect and equal to
    that of the second reader; when the relay keeps quiet, the credit is the total effect."""
    for k in range(3):
        write(tmp_path / f"p016_fresh_boolq_perm{k}", DESIGNS["yesno_fresh"], YESNO_ITEMS,
              lambda _: QuietYesNo((1.0, 1.0)))  # fmt: skip
        write(tmp_path / f"p016_fresh_musique_perm{k}", DESIGNS["open_fresh"], OPEN_ITEMS,
              lambda _: QuietOpen())  # fmt: skip
    s = fresh(CFG, tmp_path, "boolq")["pooled"]
    assert s["ratios"]["R.swap"]["value"] == pytest.approx(0.5)
    assert s["ratios"]["Q.swap"]["value"] == pytest.approx(0.0)
    assert s["ratios"]["R.quiet"]["value"] == pytest.approx(1.0)
    assert s["means"]["quiet_contrast.te"]["mean"] == pytest.approx(0.0)  # C is additive
    assert s["verdicts"]["relay"] == "does_not_rise"
    assert s["verdicts"]["R_quiet"] == "credited" and s["verdicts"]["Q_quiet"] == "not_testable"
    assert s["means"]["answers_like_A.B"]["mean"] == 1
    assert s["means"]["answers_like_A.Bq"]["mean"] == pytest.approx(0.5)
    out = fresh(CFG, tmp_path, "musique")
    assert out["pooled"]["ratios"]["R.quiet"]["value"] == pytest.approx(1.0)
    assert out["pooled"]["means"]["answers_like_A.Bq"]["mean"] == 0
    # same text in both arms: C reads the same thing, the total effects differ
    m = out["same_text"]["means"]
    assert m["same_text"]["mean"] == 1
    assert m["contrast.swap.frozen"]["mean"] == pytest.approx(0) and m["contrast.swap.te"]["mean"]


def test_words_reads_the_same_questions(tmp_path):
    cfg = CFG | {"n_words": 30}
    for k in range(3):
        write(tmp_path / f"p016_fresh_musique_perm{k}", DESIGNS["open_fresh"], OPEN_ITEMS,
              lambda _: QuietOpen())  # fmt: skip
        for w in WORDINGS:
            write(tmp_path / f"p016_{w}_musique_perm{k}", DESIGNS["open_words"], OPEN_ITEMS[:30],
                  lambda _: QuietOpen(), w)  # fmt: skip
    out = words(cfg, tmp_path, "musique")
    assert out["across"]["wordings"] == ["fresh", *WORDINGS]
    assert {s["rows"] for w, s in out.items() if w != "across"} == {90}
    items, cols = fresh_columns(tmp_path / "p016_late_musique_perm0", "prob")
    assert len(items) == 30 and "quiet.te" not in cols


def test_over_wordings_names_the_exceptions():
    def one(q):
        m = {k: 1.0 for pair in RATIOS.values() for k in pair}
        return m | {"contrast.swap.frozen": q, "swap.frozen": 0.4}

    ok = over_wordings({f"w{k}": one(0.01 * k) for k in range(6)}, CFG["decision"])
    assert ok["holds_across_wordings"] == "yes"
    bad = over_wordings({f"w{k}": one(0.3 if k == 5 else 0.0) for k in range(6)}, CFG["decision"])
    assert bad["holds_across_wordings"] == "no" and bad["above_margin"] == ["w5"]
    assert one_sided((-0.5, 0.1), 0.2, 0.2) == "does_not_rise"
    assert one_sided((0.3, 0.9), 0.2, 0.2) == "rises"
    assert one_sided((0.1, 0.3), 0.2, 0.2) == "unclear"
    assert one_sided((0.0, 0.1), -0.1, 0.2) == "not_testable"


def test_wordings_change_only_what_they_say():
    item = Item("q", "Who?", {"both": "T1. aa | T2. bb", "evidence": "EV"}, "bb")
    for d, key in (("yesno_words", "evidence"), ("open_words", "both")):
        cell, shown = Cell("X", 2, ("A",), doc=key), [(1, "m1")]
        base = DESIGNS[d.replace("words", "fresh")].templates["main"]
        first = build_messages(item, cell, shown, base)
        for w, t in DESIGNS[d].templates.items():
            other = build_messages(item, cell, shown, t)
            assert other != first and len(other) == len(first)
            text = other[-1]["content"]
            assert text.count("m1") == 1 and text.count("Question: Who?") == 1
            assert (text.index("m1") < text.index("Question:")) == (w == "late")
            assert "{" not in "".join(m["content"] for m in other)
    assert DESIGNS["open_trio"].templates["main"] == DESIGNS["open_fresh"].templates["main"]


def test_unused_drops_shared_questions_and_passages():
    def it(k, q, *passages):
        return Item(k, q, {"both": " | ".join(passages)})

    used = [it("u", "Old?", "P1", "P2")]
    new = [it("a", "old?", "P3", "P4"), it("b", "B?", "P5", "p2"), it("c", "C?", "P6", "P7"),
           it("d", "D?", "P7", "P8"), it("e", "E?", "P9", "P10")]  # fmt: skip
    assert [x.qid for x in unused(new, used)] == ["c", "e"]


def test_p016_configs():
    for m, wordings in (("fresh", ("fresh",)), ("words", WORDINGS)):
        for mode, sets in (("y", ("strategyqa", "boolq")), ("o", ("musique", "hotpotqa"))):
            cfg = yaml.safe_load((CONFIGS / f"p016_{mode}_{m}.yaml").read_text())
            design = DESIGNS[cfg["design"]]
            assert design.protocol_version == cfg["protocol_version"]
            assert set(cfg["runs"]) == {
                f"p016_{w}_{ds}_perm{k}" for w in wordings for ds in sets for k in range(3)
            }
            for r in cfg["runs"].values():
                assert r.get("template", "main") in design.templates
                assert m == "fresh" or r["n"] == CFG["n_words"]
    assert tuple(CFG["wordings"]) == WORDINGS
