"""P-018 on simulated agents: offline, no model."""

from __future__ import annotations

import json
import re

import numpy as np
import pytest

from masinterp.composed import compose, fit, judge, masks, read_again, scores, shares
from masinterp.fever import (
    ARMS,
    DELETIONS,
    LABELS,
    SPLIT,
    UNITS,
    Claim,
    Output,
    build_input,
    decide,
    input_units,
    parse_claims,
    play,
    sample_claims,
)
from masinterp.fever_analysis import (
    behaviour,
    h1_h2,
    h3,
    influence,
    influence_ratios,
    spearman,
    summarize,
)

CLAIMS = [
    Claim(f"q{k}", f"Claim {k}.", LABELS[k % 2], ("P: fact one.", "Q: fact two."), f"c{k}")
    for k in range(24)
]


class Mock:
    """Score of the true label: 1.5 per sentence held, plus `trust` per reason that states a fact.
    A reason states the facts that its writer knows, held or read in another reason."""

    def __init__(self, trust=1.0, calls=None):
        self.trust, self.calls = trust, calls if calls is not None else []

    def render(self, messages):
        return messages[-1]["content"] + "\n>>"

    def join(self, prompt, text):
        return prompt + text

    def _known(self, prompt):
        body = prompt.split("\n>>")[0]
        held = body.split("Claim:")[0].count("fact")
        read = sum(line.split("reason:")[-1].count("fact") for line in body.split("\n")
                   if line.startswith("- Round") and "reason:" in line)  # fmt: skip
        return held, read

    def choose(self, starts, options):
        out = []
        for s in starts:
            held, read = self._known(s)
            if len(options) == 9:
                out.append(list(np.eye(9)[min(8, 2 + 3 * held)]))
                continue
            gold = int(re.search(r"Claim (\d+)", s)[1]) % 2
            z = np.array([0.0, 0.0, 1.0])
            z[gold] += 1.5 * held + self.trust * min(read, 4)
            out.append(list(np.exp(z) / np.exp(z).sum()))
        self.calls.append(len(starts))
        return out

    def generate_line(self, texts, n):
        return [
            (" ".join(["fact"] * min(1, sum(self._known(t)))) or "nothing", False) for t in texts
        ]

    def logprob_after(self, pairs):
        return [-0.1 if ("fact" in r) == (sum(self._known(s)) > 0) else -3.0 for s, r in pairs]

    def score(self, prompts):
        return [(1.0 if "private evidence of agent" in p.split("Element:")[1] else 0.0, 1.0)
                for p in prompts]  # fmt: skip

    def close(self):
        pass


def test_claims_need_two_pages():
    def row(k, label, *pages):
        ev = [[p, "0", f"Text of {p} -LRB- x -RRB- ."] for p in pages]
        return {"original_id": k, "claim": f"C{k} .", "label": label, "evidence": ev}

    rows = [row(1, "SUPPORTS", "A", "B"), row(2, "REFUTES", "A", "A"), row(3, "SUPPORTS", "A", "B"),
            row(3, "SUPPORTS", "A"), row(4, "NOT ENOUGH INFO", "A"), row(4, "NOT ENOUGH INFO", "B"),
            row(5, "NOT ENOUGH INFO", "A"), row(6, "REFUTES", "D")]  # fmt: skip
    two = parse_claims(rows, 2)
    assert [c.qid for c in two] == ["fever:1", "fever:4"]
    assert two[0].evidence == ("A: Text of A (x).", "B: Text of B (x).") and two[0].claim == "C1."
    assert [c.qid for c in parse_claims(rows, 1)] == ["fever:6"]


def test_sample_is_balanced_and_nested():
    a, b = sample_claims(CLAIMS, 10, 0), sample_claims(CLAIMS, 20, 0)
    assert a == b[:10] and sum(c.label == "SUPPORTS" for c in a) == 5
    with pytest.raises(ValueError):
        sample_claims(CLAIMS, 30, 0)


def test_a_removed_unit_leaves_no_trace_and_nothing_else_moves():
    said = {i: Output(0, (1, 0, 0), i, f"reason {i}") for i in (1, 2, 3)}

    def text(**kw):
        return build_input(CLAIMS[0], SPLIT[0], 1, [said], **kw)[-1]["content"]

    full = text()
    assert "Round 1, you | answer: SUPPORTS | confidence: 1 | reason: reason 1" in full
    assert text(hidden=frozenset({"a1.pi.e0"})) == full.replace("Evidence: P: fact one.\n", "")
    assert text(hidden=frozenset({"a2.r0.j0"})) == full.replace(" | reason: reason 2", "")
    gone = text(hidden=frozenset({"a2.r0.j0", "a2.r0.answer"}))
    assert "agent 2 |" not in gone and "agent 3 |" in gone
    assert "agent" not in text(reads="own").split("Messages so far:")[1].split("\n")[1]
    stance = text(reads="stance")
    assert "reason 1" in stance and "reason 2" not in stance and "confidence: 2" in stance


def test_vote_weighted_by_the_stated_confidence():
    outs = {1: Output(0, (0.9, 0.1, 0), 9, ""), 2: Output(1, (0.4, 0.6, 0), 3, ""),
            3: Output(1, (0.4, 0.6, 0), 4, "")}  # fmt: skip
    assert decide(outs) == 0 and decide(outs, weighted=False) == 1


def test_fit_and_shares_find_known_weights():
    x = masks(12, 32, 0)
    w = np.linspace(-1, 1, 12)
    assert x[0].all() and not x[1].any() and len(x) == 46
    np.testing.assert_allclose(fit(x, 3 + x @ w), w, atol=2e-3)
    assert len(masks(1, 32, 0)) == 2 and len(masks(3, 32, 0)) == 8
    one = masks(1, 32, 0)
    assert shares(one, np.where(one[:, 0], np.log(0.8), np.log(0.2)))[0] == pytest.approx(0.75)
    assert shares(one, np.where(one[:, 0], -2.0, -1.0))[0] == 0


def test_composition_is_the_example_of_the_plan():
    """Figure 3 of the first plan: 0.9 x 0.8 + 0.3 x 0.2 = 0.78."""
    direct = {"a2.r1.answer": 0.2, "a2.r1.j0": 0.8}
    local = {"a2.r1.j0": {"a1.r0.j0": 0.9}, "a2.r1.answer": {"a1.r0.j0": 0.3}}
    assert compose(direct, local)["a1.r0.j0"] == pytest.approx(0.78)
    local["a1.r0.j0"] = {"a1.pi.e0": 0.5}
    assert compose(direct, local)["a1.pi.e0"] == pytest.approx(0.39)


def test_ranks():
    assert spearman(np.array([1, 2, 3.0]), np.array([2, 5, 9.0])) == pytest.approx(1)
    assert spearman(np.zeros(3), np.array([2, 5, 9.0])) == 0


def _run(tmp_path, trust=1.0):
    mock, memo = Mock(trust), {}
    base = play(CLAIMS, ARMS, lambda i: mock, tmp_path / "base", 48, lambda s: None, memo)
    dele = play(CLAIMS, DELETIONS, lambda i: mock, tmp_path / "del", 48, lambda s: None, memo)
    read_again(CLAIMS, base, lambda i: mock, tmp_path / "read", 32, 0, lambda s: None)
    judge(CLAIMS, base, mock, tmp_path / "read" / "judge.jsonl")
    return mock, base, dele


def test_whole_pipeline_on_agents_that_pass_facts_on(tmp_path):
    mock, base, dele = _run(tmp_path)
    n = len(mock.calls)
    again = play(CLAIMS, ARMS, lambda i: mock, tmp_path / "base", 48, lambda s: None)
    assert again == base and len(mock.calls) == n  # read back, not played again
    rows = scores({**base, **dele}, tmp_path / "read", len(CLAIMS))
    for r in rows:
        assert set(r["te"]) == set(UNITS) == set(r["composed"])
        assert all(r["te"][u] == pytest.approx(r["frozen"][u]) for u in UNITS if ".r1." in u)
        assert r["te"]["a1.pi.e0"] > r["frozen"]["a1.pi.e0"] > 0  # part of it goes through others
        assert r["te"]["a3.r0.answer"] == pytest.approx(0)
    cols = influence(rows)
    clusters = [c.cluster for c in CLAIMS]
    s = summarize([(clusters, cols)] * 3, influence_ratios(), 200, 0)
    assert s["rows"] == 72 and s["clusters"] == 24
    assert 0 < s["ratios"]["R.evidence.frozen"]["ratio"] < 1
    rule = {"low": 0.5, "high": 0.8, "over": 1.25, "margin": 0.2}
    v = h1_h2(s["means"], s["ratios"], rule, 0.5)
    assert v["H2"] == "not testable" and len(v["H2.conditions"]) == 4
    b = behaviour(CLAIMS, base, 0)
    assert b["shared.single"].mean() == 1 and b["nobody.single"].mean() == 0
    assert b["split.final"].mean() == 1 and b["split.single"].mean() < 1
    sb = summarize([(clusters, b)] * 3, {}, 200, 0)
    verdicts = h3({k: x["ci95"] for k, x in sb["means"].items()})
    assert set(verdicts) == {"shared: mostly voting", "nobody: mostly voting",
                             "split: mostly exchange"}  # fmt: skip
    json.dumps(sb)


def test_agents_that_ignore_the_others_have_no_indirect_effect(tmp_path):
    _, base, dele = _run(tmp_path, trust=0.0)
    rows = scores({**base, **dele}, tmp_path / "read", len(CLAIMS))
    for r in rows:
        assert all(abs(r["te"][u]) < 1e-9 for u in UNITS if ".r0." in u)
        assert r["te"]["a1.pi.e0"] == pytest.approx(r["frozen"]["a1.pi.e0"])


def test_input_units():
    assert input_units(3, 0) == () and input_units(1, 0) == ("a1.pi.e0",)
    assert len(input_units(1, 2)) == 13 and len(input_units(3, 2)) == 12


def test_configs_name_runs_that_the_code_knows():
    from pathlib import Path

    import yaml

    root = Path(__file__).resolve().parents[1] / "experiments" / "configs"
    cfg = yaml.safe_load((root / "p018_fever.yaml").read_text())
    launch = (root.parents[1] / "scripts" / "launch_p018.sh").read_text()
    assert {r["step"] for r in cfg["runs"].values()} == {"pilot", "arms", "influence"}
    assert sorted(r["perm"] for r in cfg["runs"].values()) == [0, 0, 0, 1, 1, 1, 2, 2, 2]
    for name in cfg["runs"]:
        assert name[:-1] in launch
    heads = yaml.safe_load((root / "p019_heads.yaml").read_text())
    assert heads["analysis"]["percent"] in heads["defaults"]["percents"]
    assert heads["defaults"]["control_percent"] in heads["defaults"]["percents"]
