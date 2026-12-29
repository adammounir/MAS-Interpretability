"""Relay designs of P-007 / P-008 on simulated agents: offline, no model."""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import yaml

from masinterp.attribution.subsets import all_subsets, leave_one_out, shapley
from masinterp.metrics.stats import cluster_bootstrap, verdict
from masinterp.relay import (
    DESIGNS,
    OPEN,
    OPEN_MORE,
    OPEN_SOURCE,
    YESNO,
    YESNO_MORE,
    Cell,
    Item,
    build_messages,
    import_cells,
    run_relay,
)
from masinterp.relay_analysis import (
    contains,
    deletion_effects,
    effects,
    load_run,
    summarize,
    swap_effects,
)
from masinterp.relay_more import summary as summary_more
from masinterp.relay_more import verdicts
from masinterp.relay_posthoc import paired_win, visibility
from masinterp.tasks import _hotpot_records, _musique_records, open_items
from scripts.analyze_relay import analyze, contrast_verdict, report
from scripts.analyze_relay_posthoc import analyze as analyze_posthoc

ROOT = Path(__file__).resolve().parents[1]
ITEMS = [
    Item(f"q{k}", f"Question {k}?", {"evidence": f"fact says {'yes' if k % 2 else 'no'}"},
         gold=bool(k % 2), cluster=f"c{k}")
    for k in range(40)
]  # fmt: skip


class YesNoMock:
    """With evidence: log-odds +4 or -4, as the fact says. Without: prior -1, plus weight * (+-4)
    for each message read (`trust`: weights of agent 1 and of the later agents)."""

    def __init__(self, trust):
        self.trust, self.meta = trust, {}

    def render(self, messages):
        return messages[-1]["content"]

    def join(self, prompt, text):
        return prompt + text

    def _one(self, text):
        if "Evidence:" in text:
            return 4.0 if "says yes" in text else -4.0
        lo = -1.0
        for k, word in re.findall(r"^- Agent (\d): (Yes|No)", text, re.M):
            lo += self.trust[0 if k == "1" else 1] * (4.0 if word == "Yes" else -4.0)
        return lo

    def score(self, texts):
        return [(self._one(t), 1.0) for t in texts]

    def logprob(self, pairs):
        """A message is 10 nats likelier when the prompt leads to its stance."""
        return [-1.0 if (self._one(p) > 0) == t.startswith("Yes") else -11.0 for p, t in pairs]

    def generate_line(self, texts, max_new_tokens):
        return [("because.", False)] * len(texts)

    def close(self):
        pass


def _write_run(folder, design, items):
    folder.mkdir(parents=True, exist_ok=True)
    cfg = {"design": design.name, "design_sha256": design.sha256()}
    (folder / "config.resolved.json").write_text(json.dumps(cfg))
    (folder / "items.jsonl").write_text("".join(json.dumps(asdict(i)) + "\n" for i in items))


def _run(tmp_path, trust):
    _write_run(tmp_path, YESNO, ITEMS)
    run_relay(
        YESNO, ITEMS, ["a", "b", "a", "c"],
        lambda m: YesNoMock(trust if m == "c" else (1.0, 1.0)), tmp_path / "cells",
        log=lambda _: None,
    )  # fmt: skip
    return summarize([tmp_path], "reason", "log", 200, 0)


def test_methods_on_known_games():
    units = ("A", "B")
    additive = {s: np.array([2.0 * ("A" in s) + 3.0 * ("B" in s)]) for s in all_subsets(units)}
    for method in (leave_one_out, shapley):
        got = method(additive, units)
        assert got["A"] == pytest.approx(2.0) and got["B"] == pytest.approx(3.0)
    rng = np.random.default_rng(0)
    values = {s: rng.normal(size=5) for s in all_subsets(("A", "B", "D"))}
    total = sum(shapley(values, ("A", "B", "D")).values())
    np.testing.assert_allclose(total, values[frozenset("ABD")] - values[frozenset()])


def _v(table):
    return lambda *reads: np.array([float(table["+".join(reads)])])


@pytest.mark.parametrize(("b0", "share"), [(0.0, 0.5), (1.0, 0.75), (-1.0, 0.375)])
def test_shapley_under_deletion_depends_on_what_b_says_alone(b0, share):
    """Critique of the first P-007: same behaviour of C, share 0.375 to 0.75. The matched swap
    baseline fixes the scale: 0.5 = A and B credited equally."""
    e = deletion_effects(_v({"": 0, "A": 3, "B": 3, "A+B": 3, "B_solo": b0, "A+B_solo": 3}), 1.0)
    assert (e["shapley"] / e["te"])[0] == pytest.approx(share)
    s = swap_effects(_v({"A+B": 3, "A0+B": 3, "A+B0": 3, "A0+B0": b0}), "A", "B", "A0", "B0")
    assert (s["shapley"] / s["te"])[0] == pytest.approx(0.5)
    assert s["interaction"][0] == pytest.approx(b0 - 3)


def test_final_agent_that_trusts_only_the_relay(tmp_path):
    s = _run(tmp_path, (0.0, 1.0))
    # A0 and B0 always say No; A says Yes on half of the questions: TE is 8 there, 0 elsewhere
    assert s["means"]["swap.te"]["mean"] == pytest.approx(4.0)
    assert s["shares"]["swap.frozen"]["share"] == pytest.approx(0.0)
    assert s["means"]["swap.misranked"]["mean"] == 0  # TE(A) = TE(B): a tie, not an inversion
    assert s["means"]["is.a_correct"]["mean"] == 1
    # Without re-running B, a method cannot know that B alone would say the opposite: the composed
    # estimate finds half of TE. "Pass all" is right on average and wrong by 4 on every question,
    # hence the per-question errors in P-007.
    assert s["shares"]["deletion.composed_loo"]["share"] == pytest.approx(0.5, abs=1e-3)
    assert s["shares"]["deletion.pass_all_loo"]["share"] == pytest.approx(1.0)
    assert s["means"]["deletion.abs_error_pass_all_loo"]["mean"] == pytest.approx(4.0)


def test_final_agent_that_trusts_only_the_source(tmp_path):
    s = _run(tmp_path, (1.0, 0.0))
    for name in ("swap.frozen", "swap.shapley", "deletion.frozen", "deep.frozen"):
        assert s["shares"][name]["share"] == pytest.approx(1.0)
    assert s["means"]["indep.frozen"]["mean"] == pytest.approx(4.0)


def test_sign_follows_the_source_when_it_says_no(tmp_path):
    _run(tmp_path, (1.0, 1.0))
    design, items, cells = load_run(tmp_path, "reason")
    e = effects(design, items, cells, "log")
    says_no = ~np.array([i.gold for i in ITEMS])
    # deleting a No from A leaves C at -1 (B alone says No): v = -(-1 - 4 - 4) - -(-1 - 4) = 4
    np.testing.assert_allclose(e["deletion.te"][says_no], 4.0)
    np.testing.assert_allclose(e["deletion.te"][~says_no], 7.0 - (-5.0))


def test_strata_are_selected_by_row(tmp_path):
    _run(tmp_path, (0.0, 1.0))
    s = summarize([tmp_path], "reason", "log", 50, 0, keep=lambda e: e["is.a0_agrees"] == 0)
    assert s["rows"] == 20 and s["means"]["swap.te"]["mean"] == pytest.approx(8.0)


def test_resume_and_design_hash(tmp_path):
    _run(tmp_path, (1.0, 1.0))
    args = (["a", "b", "a", "c"], pytest.fail, tmp_path / "cells")
    run_relay(YESNO, ITEMS, *args, log=lambda _: None)
    with pytest.raises(RuntimeError, match="other questions"):
        run_relay(YESNO, ITEMS[1:], *args, log=lambda _: None)
    cfg = {"design": "yesno", "design_sha256": "old"}
    (tmp_path / "config.resolved.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="another version"):
        load_run(tmp_path, "reason")


def test_prompts_show_only_what_the_cell_allows():
    t = YESNO.templates["main"]
    alone = build_messages(ITEMS[0], Cell("x", 4, kind="final"), [], t)[-1]["content"]
    assert alone == f"Question: Question 0?\n{t.ask}"
    read = build_messages(ITEMS[0], Cell("x", 2), [(1, "Yes. x")], t)[-1]["content"]
    assert read == f"Question: Question 0?\n{t.header}\n- Agent 1: Yes. x\n{t.ask}"
    assert "fact" in build_messages(ITEMS[0], Cell("x", 1, doc="evidence"), [], t)[-1]["content"]
    for design in DESIGNS.values():
        names = {c.name for c in design.cells}
        for c in design.cells:
            assert set(c.reads) <= names
            assert not (c.kind == "final" and c.doc)
            positions = [next(x.position for x in design.cells if x.name == r) for r in c.reads]
            assert len(set(positions)) == len(positions)
            assert all(p < c.position for p in positions)


class OpenMock(YesNoMock):
    """Copies the target when it can see it; C is sure of an answer it reads."""

    def __init__(self):
        super().__init__((1.0, 1.0))

    def logprob(self, pairs):
        return [math.log(0.8) if t in p else math.log(0.1) for p, t in pairs]

    def generate_line(self, texts, max_new_tokens):
        return [("Best answer: Aarhus." if "Aarhus" in t else "unknown", False) for t in texts]


def test_open_design(tmp_path):
    docs = {"hop1": "one", "hop2": "born in Aarhus", "both": "one | born in Aarhus"}
    items = [Item(f"q{k}", f"Q{k}?", docs, "Aarhus", cluster=f"c{k}") for k in range(30)]
    _write_run(tmp_path, OPEN, items)
    make = lambda _: OpenMock()  # noqa: E731
    run_relay(OPEN, items, list("abac"), make, tmp_path / "cells", log=lambda _: None)
    s = summarize([tmp_path], "reason", "prob", 50, 0)
    assert s["means"]["source.te"]["mean"] == pytest.approx(0.7)
    assert s["shares"]["source.frozen"]["share"] == pytest.approx(0.0)  # B repeats the answer
    assert s["means"]["swap.te"]["mean"] == pytest.approx(0.0)  # B did not need A
    assert s["means"]["lexical.first_is_relay"]["mean"] == 1
    assert s["means"]["correct.C|A+B"]["mean"] == 1


def _open_source_run(folder, mock, n=30):
    docs = {"both": "one | born in Aarhus"}
    items = [Item(f"q{k}", f"Q{k}?", docs, "Aarhus", cluster=f"c{k}") for k in range(n)]
    _write_run(folder, OPEN_SOURCE, items)
    run_relay(OPEN_SOURCE, items, list("abac"), lambda _: mock, folder / "cells",
              log=lambda _: None)  # fmt: skip


class AdditiveOpenMock(OpenMock):
    """C adds 2 logits per message that holds the answer, from -3."""

    def logprob(self, pairs):
        logits = [2.0 * p.count("Best answer: Aarhus") - 3.0 for p, _ in pairs]
        return [-math.log1p(math.exp(-x)) for x in logits]


def test_open_source_design(tmp_path):
    """B repeats A. C adds the two messages equally in logits: the frozen share is exactly 0.5 on
    the logit scale, and another number on the scales that are not additive."""
    _open_source_run(tmp_path, AdditiveOpenMock())
    s = {x: summarize([tmp_path], "reason", x, 50, 0) for x in ("logit", "prob")}
    for setting in ("swap", "deletion", "reversed"):
        assert s["logit"]["means"][f"{setting}.te"]["mean"] == pytest.approx(4.0)
        assert s["logit"]["shares"][f"{setting}.frozen"]["share"] == pytest.approx(0.5)
    assert s["prob"]["shares"]["swap.frozen"]["share"] == pytest.approx(0.678, abs=0.01)
    # same frozen credit when B_ind confirms, although A then matters half as much
    assert s["logit"]["means"]["indep.frozen"]["mean"] == pytest.approx(2.0)
    assert s["logit"]["means"]["contrast.te"]["mean"] == pytest.approx(2.0)
    assert s["logit"]["shares"]["contrast.frozen"]["share"] == pytest.approx(0.0)
    assert s["logit"]["means"]["copy.overlap"]["mean"] == 1


def test_analysis_and_report_with_a_missing_check(tmp_path):
    cfg = yaml.safe_load((ROOT / "experiments/configs/p009_source.yaml").read_text())
    cfg["n_boot"] = 50
    _open_source_run(tmp_path / "r0", AdditiveOpenMock())
    res = analyze(cfg, {"musique": [tmp_path / "r0"]})
    (tmp_path / "p009_main").mkdir()
    (tmp_path / "p009_main" / "summary.json").write_text(json.dumps(res))
    out = report(cfg, tmp_path, "p009")["musique"]
    assert out["verdict"] == "partly_credited" and out["missing_checks"] == ["small", "substituted"]
    assert out["relay_vs_independent"] == "does_not_separate"
    assert {"deletion", "scale:log", "scale:logit", "rotation:r0"} == set(out["checks"])


def test_posthoc_step0(tmp_path):
    """B and B_ind write the same text here, so no signal can tell the two arms apart."""
    cfg = yaml.safe_load((ROOT / "experiments/configs/p009_source.yaml").read_text())
    cfg["n_boot"] = 50
    _open_source_run(tmp_path / "r0", AdditiveOpenMock())
    _open_source_run(tmp_path / "r1", AdditiveOpenMock())
    res = analyze_posthoc(cfg, {"musique": [tmp_path / "r0", tmp_path / "r1"]})["musique"]
    assert set(res["prob"]) == {"pooled", "only:r0", "only:r1", "without:r0", "without:r1"}
    s = res["logit"]["pooled"]["strata"]["all"]
    assert s["shares"]["contrast.frozen"]["share"] == pytest.approx(0.0)
    assert s["means"]["relayed"]["mean"] == pytest.approx(2.0)
    assert s["means"]["win.credit"]["mean"] == s["means"]["win.overlap"]["mean"] == 0.5
    assert s["means"]["match.same_text"]["mean"] == s["means"]["match.correct.B_ind"]["mean"] == 1
    assert s["q_verdict"] == "does_not_separate"
    assert res["prob"]["pooled"]["visibility"] == "too_few_pairs"  # no pair of different texts


KEYS = ("models", "dataset", "question_set", "seed", "template", "load", "batch_size",
        "max_new_tokens")  # fmt: skip


def test_p010_imports_the_messages_and_reads_them_again(tmp_path):
    src, new = tmp_path / "src", tmp_path / "new"
    _open_source_run(src, AdditiveOpenMock())
    same = {k: k for k in KEYS} | {"protocol_version": 5}
    cfg = json.loads((src / "config.resolved.json").read_text()) | same
    (src / "config.resolved.json").write_text(json.dumps(cfg))
    (src / "DONE").write_text("x")
    text = "".join(x + "\n" for x in (src / "items.jsonl").read_text().split("\n")[:25])
    items = [Item(**json.loads(x)) for x in text.split("\n") if x]
    resolved = same | {"design": "open_more"}
    with pytest.raises(SystemExit, match="load"):
        import_cells(src, resolved | {"load": "8bit"}, text, new / "cells")
    with pytest.raises(SystemExit, match="other questions"):
        import_cells(src, resolved, text.replace("Q3?", "Q4?"), new / "cells")
    record = import_cells(src, resolved, text, new / "cells")
    assert len(record["cells"]) == len(OPEN_SOURCE.cells)

    calls = []

    class Counting(AdditiveOpenMock):
        def generate_line(self, texts, max_new_tokens):
            calls.append(len(texts))
            return super().generate_line(texts, max_new_tokens)

    _write_run(new, OPEN_MORE, items)
    run_relay(OPEN_MORE, items, list("abac"), lambda _: Counting(), new / "cells",
              log=lambda _: None)  # fmt: skip
    assert len(calls) == 1 + 8  # Bb, then the eight new readings of C: nothing saved is redone
    assert load_run(new, "reason")[2]["A_copy"] == load_run(new, "reason")[2]["A"]

    s = summary_more([new], "logit", 50, 0)
    assert s["ratios"]["R.swap"]["value"] == pytest.approx(0.5)
    assert s["ratios"]["R_minus_copy.swap"]["value"] == pytest.approx(0.0)
    assert s["ratios"]["Q.deletion"]["value"] == pytest.approx(0.0)
    assert s["means"]["b.te"]["mean"] == pytest.approx(4.0)
    assert s["means"]["bb.te"]["mean"] == pytest.approx(2.0)  # B answers without A
    assert s["ratios"]["error.b.pass_all_shapley"]["value"] == pytest.approx(0.0)
    assert s["ratios"]["error.bb.pass_all_shapley"]["value"] == pytest.approx(0.5)  # too much
    d = yaml.safe_load((ROOT / "experiments/configs/p010o_frozen.yaml").read_text())["decision"]
    got = verdicts(s, d)
    assert got["readings_agree"] and got["Q_deletion"] == "does_not_separate"
    assert got["copy_swap"] == "repetition_explains_it"


def test_copies_keep_their_own_speaker_number():
    seen = []

    class Spy(YesNoMock):
        def render(self, messages):
            seen.append(messages[-1]["content"])
            return seen[-1]

    import tempfile

    with tempfile.TemporaryDirectory() as t:
        run_relay(YESNO_MORE, ITEMS[:1], list("abac"), lambda _: Spy((1.0, 1.0)), Path(t),
                  log=lambda _: None)  # fmt: skip
    assert any("- Agent 1: No. because.\n- Agent 2: No. because." in x for x in seen)


def test_visibility_rule():
    x = paired_win(np.array([1.0, 0.0, 2.0]), np.array([0.0, 0.0, 3.0]))
    assert x.tolist() == [1.0, 0.5, 0.0]

    def s(seen, credit):
        return {"means": {"win.overlap": {"ci95": seen}, "win.credit": {"ci95": credit}}}

    high, mid = (0.7, 0.8), (0.45, 0.55)
    assert visibility(s(high, mid), s(high, mid)) == "available_but_ignored"
    assert visibility(s(mid, mid), s(mid, mid)) == "not_visible_with_word_overlap"
    assert visibility(s(high, mid), s(high, high)) == "credit_separates"
    assert visibility(s(high, mid), s(high, (0.5, 0.65))) == "unclear"


def test_contrast_verdicts():
    d, ok = {"blind": 0.2, "high": 0.8}, (0.1, 1.0)
    for ci, te, want in [((-0.1, 0.1), ok, "does_not_separate"), ((0.85, 1.1), ok, "separates"),
                         ((0.1, 0.5), ok, "in_between"), ((-0.9, -0.4), ok, "wrong_way"),
                         ((-0.1, 0.1), (-0.1, 1.0), "not_testable")]:  # fmt: skip
        assert contrast_verdict({"ci95": ci, "te_ci95": te}, d) == want


def test_line_separators_inside_messages(tmp_path):
    class Odd(OpenMock):
        def generate_line(self, texts, max_new_tokens):
            return [("a\u2028b\x85c", False)] * len(texts)

    _open_source_run(tmp_path, Odd())
    _open_source_run(tmp_path, Odd())  # resume
    assert load_run(tmp_path, "reason")[2]["A"][0]["text"] == "a\u2028b\x85c"


def test_designs_of_existing_results_are_unchanged():
    """The pilots of P-007 and P-008 can only be read with these hashes."""
    assert YESNO.sha256().startswith("152e8773f7ada7ef")
    assert OPEN.sha256().startswith("de9f1cac999f4c17")


def _musique(k, answer, rel="spouse"):
    par = [(f"T{k}", f"X{k} was written by P{k}."), (f"P{k}", f"P{k} married {answer} in 1990.")]
    par += [(f"N{j}", f"Noise {j}.") for j in range(4)]
    return {
        "id": f"2hop__{k}", "question": f"Who is the spouse of the author of X{k}?",
        "answer": answer, "answer_aliases": [],
        "paragraphs": [{"idx": i, "title": t, "paragraph_text": x, "is_supporting": i < 2}
                       for i, (t, x) in enumerate(par)],
        "question_decomposition": [
            {"question": "author", "answer": f"P{k}", "paragraph_support_idx": 0},
            {"question": f"#1 >> {rel}", "answer": answer, "paragraph_support_idx": 1}],
    }  # fmt: skip


def test_open_items_control_where_the_answer_is():
    recs = _musique_records([_musique(k, f"Name{k} Smith{k}") for k in range(170)])
    pilot, ev = (open_items("musique", recs, s, 0) for s in ("pilot", "evaluation"))
    assert len(pilot) == 150 and len(ev) == 20
    assert not {i.cluster for i in pilot} & {i.cluster for i in ev}
    for it in ev:
        assert it.target in it.docs["hop2"] and it.target not in it.docs["hop1"]
        assert it.docs["hop2"].count(" | ") == 3
    for it in open_items("musique", recs, "substituted", 0):
        k = it.qid.split("__")[1]
        assert it.target in it.docs["hop2"] and f"Name{k} " not in it.docs["hop2"]
    leak = _musique(0, "P0")  # the answer is also in the first document
    assert open_items("musique", _musique_records([leak]), "pilot", 0) == []


def test_hotpot_keeps_bridge_questions_with_one_answer_document():
    ctx = {"title": ["T", "U", "N"], "sentences": [["T is by U."], ["U was born in Lund."], ["n"]]}
    row = {"id": "1", "type": "bridge", "question": "Where?", "answer": "Lund", "context": ctx,
           "supporting_facts": {"title": ["T", "U", "U"]}}  # fmt: skip
    (r,) = _hotpot_records([row])
    assert "Lund" in r["hop2"] and "Lund" not in r["hop1"] and len(r["others"]) == 1
    assert _hotpot_records([{**row, "answer": "yes"}, {**row, "type": "comparison"}]) == []


def test_contains_matches_whole_words():
    assert contains("It was the Rhine.", ["Rhine"]) and not contains("Rhineland", ["Rhine"])


def test_verdicts():
    d = (0.5, 0.8, 1.2)
    te = (1.0, 2.0)
    assert verdict((0.1, 0.4), te, *d) == "under_credited"
    assert verdict((0.85, 1.1), te, *d) == "credited"
    assert verdict((1.3, 1.5), te, *d) == "over_credited"
    assert verdict((0.55, 0.75), te, *d) == "partly_credited"
    assert verdict((0.4, 0.6), te, *d) == "inconclusive"
    assert verdict((0.1, 0.4), (-0.1, 2.0), *d) == "not_testable"


def test_cluster_bootstrap_resamples_whole_clusters():
    x = np.repeat([[0.0], [1.0]], 50, axis=0)
    _, one = cluster_bootstrap(x, ["a"] * 50 + ["b"] * 50, 300, 0)
    assert set(np.unique(one)) == {0.0, 0.5, 1.0}
    est, many = cluster_bootstrap(x, [str(k) for k in range(100)], 2000, 0)
    assert est[0] == 0.5 and many.std() == pytest.approx(0.05, abs=0.005)


@pytest.mark.parametrize(
    "name", ["p007_relay", "p007_full", "p008_open", "p009_source", "p010y_frozen", "p010o_frozen"]
)
def test_configs(name):
    cfg = yaml.safe_load((ROOT / f"experiments/configs/{name}.yaml").read_text())
    design = DESIGNS[cfg["design"]]
    assert cfg["protocol_version"] == design.protocol_version
    # the pilots of p007_full are in p007_relay; P-010 reads finished runs
    pilot = set() if name == "p007_full" or name.startswith("p010") else {"pilot"}
    assert {"main", *pilot, *cfg["checks"]} == {r["group"] for r in cfg["runs"].values()}
    for run in cfg["runs"].values():
        run = {**cfg["defaults"], **run}
        assert run["template"] in design.templates and run["trio"] in cfg["trios"]
        assert (run["group"] == "pilot") == (run["question_set"] == "pilot")
