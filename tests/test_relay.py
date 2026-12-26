"""P-007 relay design on simulated agents: offline, no model."""

from __future__ import annotations

import numpy as np
import pytest

from masinterp.attribution.subsets import all_subsets, leave_one_out, linear_surrogate, shapley
from masinterp.metrics.stats import stratified_means, verdict
from masinterp.relay import TEMPLATES, Item, build_messages, run_relay
from masinterp.relay_analysis import summarize

ITEMS = [Item(f"q{k}", f"Question {k}?", k % 2 == 0, f"fact {k}") for k in range(12)]


class MockBackend:
    """Answers Yes with log-odds 4 when it sees the evidence. Otherwise it follows the messages it
    reads (`trust`: weight of agent 1, weight of every later agent); prior log-odds -1."""

    def __init__(self, trust=(1.0, 1.0)):
        self.trust, self.meta, self.calls = trust, {}, 0

    def render(self, messages):
        return messages[-1]["content"]

    def score(self, texts):
        self.calls += 1
        return [(self._one(t), 1.0) for t in texts]

    def _one(self, text):
        if "Evidence:" in text:
            return 4.0
        lo = -1.0
        for line in text.split("\n"):
            if line.startswith("- Agent ") and "not available" not in line:
                w = self.trust[0 if line.startswith("- Agent 1") else 1]
                lo += w * (4.0 if ": Yes" in line else -4.0)
        return lo

    def generate_line(self, texts, max_new_tokens):
        return ["because."] * len(texts)

    def close(self):
        pass


def _run(tmp_path, final_trust):
    made = []

    def make(model):
        made.append(MockBackend(final_trust if model == "c" else (1.0, 1.0)))
        return made[-1]

    run_relay(ITEMS, ["a", "b", "a", "c"], make, tmp_path, log=lambda _: None)
    return made, summarize({"d": [tmp_path]}, "reason", n_boot=50)


def test_methods_on_known_games():
    units = ("A", "B")
    additive = {s: np.array([2.0 * ("A" in s) + 3.0 * ("B" in s)]) for s in all_subsets(units)}
    for method in (leave_one_out, shapley, linear_surrogate):
        got = method(additive, units)
        assert got["A"] == pytest.approx(2.0) and got["B"] == pytest.approx(3.0)
    redundant = {s: np.array([float(bool(s))]) for s in all_subsets(units)}
    assert leave_one_out(redundant, units)["A"] == 0
    assert shapley(redundant, units)["A"] == pytest.approx(0.5)


def test_shapley_efficiency_and_linear_fit_with_three_units():
    units = ("A", "B", "D")
    rng = np.random.default_rng(0)
    values = {s: rng.normal(size=5) for s in all_subsets(units)}
    total = sum(shapley(values, units).values())
    np.testing.assert_allclose(total, values[frozenset(units)] - values[frozenset()])
    subsets = all_subsets(units)
    x = np.array([[1.0, *(u in s for u in units)] for s in subsets])
    beta = np.linalg.lstsq(x, np.stack([values[s] for s in subsets]), rcond=None)[0]
    for k, u in enumerate(units):
        np.testing.assert_allclose(linear_surrogate(values, units)[u], beta[k + 1])


def test_laundering_when_the_final_agent_trusts_only_the_relay(tmp_path):
    _, s = _run(tmp_path, (0.0, 1.0))
    # B says Yes because of A, No without A: C moves from -1+4 to -1-4
    assert s["means"]["relay.te"]["mean"] == pytest.approx(8.0)
    assert s["recovered"]["relay.loo"]["share"] == pytest.approx(0.0)
    assert s["means"]["chain.te"]["mean"] == pytest.approx(8.0)


def test_direct_reader_can_reject_h1_and_indep_is_exact(tmp_path):
    _, s = _run(tmp_path, (1.0, 0.0))
    assert s["recovered"]["relay.loo"]["share"] == pytest.approx(1.0)
    assert s["recovered"]["indep.loo"]["share"] == pytest.approx(1.0)
    assert s["means"]["indep.te"]["mean"] == s["means"]["indep.loo.A"]["mean"]


def test_resume_makes_no_call_and_refuses_other_questions(tmp_path):
    _run(tmp_path, (1.0, 1.0))
    run_relay(ITEMS, ["a", "b", "a", "c"], pytest.fail, tmp_path, log=lambda _: None)
    with pytest.raises(RuntimeError, match="other questions"):
        run_relay(ITEMS[1:], ["a", "b", "a", "c"], pytest.fail, tmp_path, log=lambda _: None)


def test_deletion_leaves_no_trace_and_evidence_is_only_for_its_holder():
    t = TEMPLATES["main"]
    alone = build_messages(ITEMS[0], False, [], t)[-1]["content"]
    assert alone == f"Question: Question 0?\n{t.ask}"
    read = build_messages(ITEMS[0], False, [(1, "Yes. x")], t)[-1]["content"]
    assert read == f"Question: Question 0?\n{t.header}\n- Agent 1: Yes. x\n{t.ask}"
    assert "fact 0" in build_messages(ITEMS[0], True, [], t)[-1]["content"]


def test_verdicts_and_equal_dataset_weights():
    assert verdict((0.1, 0.4), 0.5, 0.8) == "supported"
    assert verdict((0.85, 1.1), 0.5, 0.8) == "rejected"
    assert verdict((0.4, 0.6), 0.5, 0.8) == "inconclusive_or_partial"
    est, draws = stratified_means({"a": np.zeros((10, 1)), "b": np.ones((90, 1))}, 20, 0)
    assert est[0] == pytest.approx(0.5) and draws.shape == (20, 1)
