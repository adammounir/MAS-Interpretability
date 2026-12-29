"""P-011 (model trios) and P-012 (debate) on simulated agents: offline, no model."""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import yaml

from masinterp.debate import (
    DEBATES,
    OPEN_DEBATE,
    READINGS,
    YESNO_DEBATE,
    YESNO_JUDGE,
    build_turn,
    debate_columns,
    run_debate,
)
from masinterp.llm.hf import NO, YES, ChatFormat
from masinterp.relay import DESIGNS, YESNO_TRIO, Item, run_relay
from masinterp.trios import across, fieller, q_verdict, trio_columns
from scripts.analyze_trios import analyze_debate, analyze_trios, finished, gate
from scripts.prepare_model import checks, select
from scripts.run_relay import choose_models

ROOT = Path(__file__).resolve().parents[1]
ITEMS = [
    Item(f"q{k}", f"Question {k}?", {"evidence": f"fact says {'yes' if k % 2 else 'no'}"},
         gold=bool(k % 2), cluster=f"c{k}")
    for k in range(40)
]  # fmt: skip


class Mock:
    """Follows its evidence (+-4). Otherwise a prior of -1, plus weight * +-4 per message of the
    other agents, in either protocol."""

    def __init__(self, weights):
        self.weights, self.meta = weights, {}

    def render(self, messages):
        return messages[-1]["content"]

    def join(self, prompt, text):
        return prompt + text

    def _one(self, text):
        if "Evidence:" in text:
            return 4.0 if "says yes" in text else -4.0
        lo = -1.0
        for k, word in re.findall(r"^- .*?[Aa]gent (\d): (Yes|No)", text, re.M):
            lo += self.weights[int(k)] * (4.0 if word == "Yes" else -4.0)
        return lo

    def score(self, texts):
        return [(self._one(t), 1.0) for t in texts]

    def generate_line(self, texts, max_new_tokens):
        return [("because.", False)] * len(texts)

    def close(self):
        pass


def write(folder, design, items):
    folder.mkdir(parents=True)
    cfg = {"design": design.name, "design_sha256": design.sha256(), "models": ["a", "b", "a", "c"]}
    (folder / "config.resolved.json").write_text(json.dumps(cfg))
    (folder / "items.jsonl").write_text("".join(json.dumps(asdict(i)) + "\n" for i in items))
    (folder / "DONE").write_text("")


def debate(folder, weights, items=ITEMS, design=YESNO_DEBATE):
    write(folder, design, items)
    run_debate(design, items, ["a", "b", "c"], lambda m: Mock(weights), folder / "cells", 8,
               log=lambda _: None)  # fmt: skip
    return debate_columns(folder, "log")[1]


# ---------------------------------------------------------------- debate


def test_debate_effects_on_a_known_game(tmp_path):
    """C adds 1 x A and 1 x B per message (2 messages each) and ignores itself."""
    e = debate(tmp_path / "r", {1: 1.0, 2: 1.0, 3: 0.0})
    yes = np.array([it.gold for it in ITEMS])  # A follows its document: the sign is the label
    # without any document everybody says No (prior -1)
    assert (e["relay.swap.te"][~yes] == 0).all() and (e["relay.swap.te"][yes] == 24).all()
    # frozen: only A's two messages turn to No; B's opening was No anyway, its second one repeats A
    assert (e["relay.swap.frozen"][yes] == 16).all()
    # B holds the document too: the credit of A is the same and B no longer depends on A
    assert (e["second.swap.frozen"][yes] == 8).all() and (e["second.swap.te"][yes] == 8).all()
    assert (e["correct.relay.full"] == 1).all()


def test_debate_reads_what_the_world_allows():
    by = {t.name: t for t in YESNO_DEBATE.turns}
    assert len(by) == len(YESNO_DEBATE.turns) == 5 + 16 + len(READINGS)
    assert by["relay.frozen"].reads == ("r0.1", "r0.2", "r0.3", "r1.1@none", "r1.2@a", "r1.3@a")
    assert by["second.frozen"].reads == (
        "r0.1", "r0.2+", "r0.3", "r1.1@b", "r1.2@ab", "r1.3@ab")  # fmt: skip
    assert by["relay.rerun_del"].reads == ("r0.2", "r0.3", "r1.2@no_a", "r1.3@no_a")
    assert not any(t.doc for t in YESNO_DEBATE.turns if t.agent == 3)
    seen = set()
    for t in YESNO_DEBATE.turns:  # every message exists before it is read
        assert set(t.reads) <= seen
        seen.add(t.name)
    item, turn = ITEMS[1], by["r1.2@ab"]
    text = build_turn(item, turn, [(by["r0.1+"], "Yes. X."), (by["r0.2+"], "No. Y.")],
                      YESNO_DEBATE.template)[-1]["content"]  # fmt: skip
    assert "- Round 1, agent 1: Yes. X.\n- Round 1, you: No. Y." in text and "Evidence:" in text
    assert "{" not in "".join(u + a for u, a in OPEN_DEBATE.template.shots)


def test_silent_judge(tmp_path):
    by = {t.name: t for t in YESNO_JUDGE.turns}
    assert not any(t.agent == 3 for t in by.values() if t.round < 2)
    assert by["relay.frozen"].reads == ("r0.1", "r0.2", "r1.1@none", "r1.2@a")
    assert by["r1.2@no_a.b"].reads == ("r0.2+",) and by["r1.2@no_a.b"].doc
    assert by["second.rerun_del"].reads == ("r0.2+", "r1.2@no_a.b")
    e = debate(tmp_path / "r", {1: 1.0, 2: 1.0, 3: 0.0}, design=YESNO_JUDGE)
    yes = np.array([it.gold for it in ITEMS])
    assert (e["relay.swap.te"][yes] == 24).all() and (e["relay.swap.frozen"][yes] == 16).all()
    assert (e["second.swap.te"][yes] == 8).all()


def test_debate_designs_of_submitted_runs_are_unchanged():
    assert YESNO_DEBATE.sha256().startswith("90461bee55e06e01")
    assert OPEN_DEBATE.sha256().startswith("c68c3dd32226bd0b")


def test_debate_resumes_and_loads_one_model_per_block(tmp_path):
    loads = []

    def make(m):
        loads.append(m)
        return Mock({1: 1, 2: 1, 3: 0})

    args = (YESNO_DEBATE, ITEMS, ["a", "b", "c"], make, tmp_path / "cells", 8)
    run_debate(*args, log=lambda _: None)
    assert loads == list("abcabc")  # C answers in round 2 right after its second message
    run_debate(*args, log=lambda _: None)
    assert len(loads) == 6


def test_debate_analysis_and_gate(tmp_path):
    cfg = yaml.safe_load((ROOT / "experiments/configs/p012_y.yaml").read_text()) | {"n_boot": 200}
    folders = [tmp_path / f"r{k}" for k in range(2)]
    for f in folders:
        debate(f, {1: 1.0, 2: 1.0, 3: 0.0})
    res = analyze_debate(cfg, {"strategyqa": folders}, "yesno")["strategyqa"]
    assert res["pooled"]["verdicts"]["R.swap"] == "partly_credited"  # 16 / 24
    assert res["pooled"]["ratios"]["Q.swap"]["value"] == pytest.approx(0.5)  # (16 - 8) / (24 - 8)
    g = gate(cfg, folders[0], "yesno")
    assert g["pass"] and not any("frozen" in k for k in g["means"])


# ---------------------------------------------------------------- trios


def trio(folder, weights):
    write(folder, YESNO_TRIO, ITEMS)
    run_relay(YESNO_TRIO, ITEMS, ["a", "b", "a", "c"], lambda m: Mock(weights), folder / "cells",
              log=lambda _: None)  # fmt: skip


def test_trio_columns_and_analysis(tmp_path):
    cfg = {"decision": {"low": 0.5, "high": 0.8, "over": 1.2, "blind": 0.2}, "n_boot": 200,
           "seed": 0}  # fmt: skip
    folders = []
    for k, w in enumerate((1.0, 1.1, 0.9)):
        folders.append(tmp_path / f"t{k}")
        trio(folders[-1], {1: w, 2: 1.0})
    _, e = trio_columns(folders[0], "log")
    yes = np.array([it.gold for it in ITEMS])
    assert (e["swap.te"][yes] == 16).all() and (e["swap.frozen"][yes] == 8).all()
    assert (e["contrast.swap.te"][yes] == 8).all() and (e["contrast.swap.frozen"] == 0).all()
    res = analyze_trios(cfg, {"strategyqa": folders}, "yesno")["strategyqa"]["primary"]
    assert res["units"] == 3 and res["verdicts"]["Q.swap"] == "does_not_separate"
    assert res["verdicts"]["Q.swap.upper_below_margin"]


def test_fieller_matches_a_simulation():
    rng = np.random.default_rng(0)
    hit = 0
    for _ in range(2000):
        t = rng.normal(1.0, 0.3, 8)
        f = 0.1 * t + rng.normal(0, 0.1, 8)
        _, ci = fieller(f, t)
        hit += ci is not None and ci[0] < 0.1 < ci[1]
    assert 0.935 < hit / 2000 < 0.965
    assert fieller([1.0, -1.0, 1.0], [0.1, -0.1, 0.05])[1] is None  # no detectable denominator


def test_q_rule():
    d = {"blind": 0.2, "high": 0.8}
    assert q_verdict((-0.1, 0.1), 0.5, d) == "does_not_separate"
    assert q_verdict((-0.3, 0.1), 0.5, d) == "in_between"
    assert q_verdict((-0.5, -0.3), 0.5, d) == "wrong_way"
    assert q_verdict((0.9, 1.1), 0.5, d) == "separates"
    assert q_verdict((-0.1, 0.1), -0.1, d) == q_verdict(None, 0.5, d) == "not_testable"


def test_across_uses_the_trio_as_unit():
    keys = [f"{a}.{k}.{x}" for a in ("contrast",) for k in ("swap", "deletion")
            for x in ("te", "frozen")]  # fmt: skip
    keys += [f"{k}.{x}" for k in ("swap", "deletion") for x in ("te", "frozen")]
    s = across([{k: 1.0 + 0.1 * j for k in keys} for j in range(4)])
    assert s["units"] == 4 and s["ratios"]["Q.swap"]["value"] == pytest.approx(1.0)


# ---------------------------------------------------------------- families and configs


@pytest.mark.parametrize("name", ["p011_y", "p011_o", "p012_y", "p012_o", "p013_y", "p013_o"])
def test_configs(name, tmp_path):
    cfg = yaml.safe_load((ROOT / f"experiments/configs/{name}.yaml").read_text())
    design = (DESIGNS | DEBATES)[cfg["design"]]
    assert cfg["protocol_version"] == design.protocol_version
    runs = {k: {**cfg["defaults"], **r} for k, r in cfg["runs"].items()}
    assert all((r["group"] == "pilot") == (r["question_set"] == "pilot") for r in runs.values())
    if name.startswith(("p012", "p013")):
        run = next(r for r in runs.values() if r["perm"] == 1)
        m = cfg["trios"]["main_open"]
        assert choose_models(cfg, run, tmp_path) == [m[1], m[2], m[0]]
        return
    assert set(cfg["new_families"]) < set(cfg["families"]) and len(cfg["families"]) == 8
    for n in (8, 7, 6):  # each family once in every role, three different models per trio
        (tmp_path / "families.json").write_text(json.dumps({"passed": cfg["families"][:n]}))
        trios = [choose_models(cfg, {"trio_index": k}, tmp_path) for k in range(8)]
        kept = [t for t in trios if t is not None]
        assert len(kept) == n and all(len({t[0], t[1], t[3]}) == 3 for t in kept)
        for role in (0, 1, 3):
            assert len({t[role] for t in kept}) == n
    assert len(finished_names(cfg, tmp_path)) == 12


def finished_names(cfg, folder):
    """6 families: 6 trios on 2 datasets."""
    for name in cfg["runs"]:
        (folder / name).mkdir()
        (folder / name / "DONE").write_text("")
    return [f for v in finished(cfg, folder, "main").values() for f in v]


def test_both_p011_configs_use_the_same_families():
    y, o = (yaml.safe_load((ROOT / f"experiments/configs/p011_{x}.yaml").read_text()) for x in "yo")
    for k in ("families", "new_families", "preflight", "trio_steps", "min_families"):
        assert y[k] == o[k]


def test_selection_keeps_the_order_and_needs_enough_families(tmp_path):
    cfg = yaml.safe_load((ROOT / "experiments/configs/p011_y.yaml").read_text())
    good = {"yesno.mass": 0.99, "yesno.empty": 0, "open.empty": 0, "yesno.truncated": 0.01,
            "open.truncated": 0.02, "yesno.correct.A": 0.8, "open.correct.A": 0.8,
            "open.correct.A0": 0.2, "open.own_answer_p": 0.7, "copy_max_difference": 0}  # fmt: skip
    rule = cfg["preflight"]["rule"]
    assert all(checks(good, rule).values())
    assert not checks(good | {"yesno.mass": 0.5}, rule)["yes_no_mass"]
    for m in cfg["families"][:5] + cfg["families"][6:]:
        d = tmp_path / "preflight" / m.replace("/", "--")
        d.mkdir(parents=True)
        (d / "preflight.json").write_text(json.dumps({"pass": True, "checks": {}}))
    select(cfg, tmp_path)
    res = json.loads((tmp_path / "families.json").read_text())
    assert res["passed"] == cfg["families"][:5] + cfg["families"][6:]
    (tmp_path / "families.json").unlink()
    with pytest.raises(SystemExit):
        select(cfg | {"min_families": 8}, tmp_path)


class FakeTok:
    """Word tokenizer. `space`: a word at the start of a text gets a leading space (Mistral, Yi);
    `lead` and `end`: what the template writes before and after an assistant message."""

    def __init__(self, space, lead, end):
        self.space, self.lead, self.end, self.vocab = space, lead, end, {}

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        out = "".join(
            f"<u>{m['content']}</u>"
            if m["role"] == "user"
            else f"<a>{self.lead}{m['content']}{self.end}"
            for m in messages
        )
        return out + ("<a>" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens):
        if self.space and text and text[0] not in "< \n":
            text = " " + text
        parts = re.findall(r"<[^>]+>| ?[^<\s]+|\s", text)
        return {"input_ids": [self.vocab.setdefault(p, len(self.vocab)) for p in parts]}

    def decode(self, ids):
        inv = {v: k for k, v in self.vocab.items()}
        return "".join(inv[i] for i in ids)


@pytest.mark.parametrize(
    ("space", "lead", "joint"),
    [(False, "", False), (True, " ", False), (True, "", True), (False, "\n", False)],
)
def test_chat_format_reproduces_the_tokens_of_an_assistant_turn(space, lead, joint):
    tok = FakeTok(space, lead, "<end>")
    f = ChatFormat(tok)
    assert f.lead == lead and f.joint == joint and f.end_id == tok.vocab["<end>"]
    prompt = f.render([{"role": "user", "content": "Q"}])
    natural = f.ids(f"<u>Q</u><a>{lead}Yes<end>")
    assert f.ids(prompt) + f.continuation("Yes") + [f.end_id] == natural
    assert f.ids(f.join(prompt, "Yes")) == natural[:-1]
    first = f.continuation("Yes")[0]
    assert first in f.label_ids(YES, "yes") and first not in f.label_ids(NO, "no")
