"""P-015 on simulated agents: offline, no model."""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import yaml

from masinterp.coupled import (
    CANDIDATES,
    choose,
    coupled_columns,
    half,
    keep_half,
    reading_gap,
    rotations,
    same_answer,
    verdicts,
    with_gains,
)
from masinterp.relay import DESIGNS, Item, given_answer, import_cells, run_relay
from scripts.analyze_coupled import analyze
from tests.test_relay import KEYS, YesNoMock

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "experiments/configs"
YESNO_ITEMS = [
    Item(f"q{k}", f"Question {k}?", {"evidence": f"fact says {'yes' if k % 2 else 'no'}"},
         gold=bool(k % 2), cluster=f"c{k}")
    for k in range(40)
]  # fmt: skip
OPEN_ITEMS = [
    Item(f"q{k}", f"Q{k}?", {"both": "born in Aarhus"}, "Aarhus", cluster=f"c{k}")
    for k in range(40)
]


class OpenGame:
    """An agent answers Aarhus if it reads it, else Lund. C adds `up` logits per message that says
    Aarhus and removes `down` per message that says Lund."""

    def __init__(self, up=2.0, down=0.0):
        self.up, self.down, self.meta = up, down, {}

    def render(self, messages):
        return messages[-1]["content"]

    def join(self, prompt, text):
        return f"{prompt}\n{text}"

    def logprob(self, pairs):
        out = []
        for p, t in pairs:
            if p.endswith("Best answer:"):  # the bare answer of B
                out.append(math.log(0.9 if (t.strip(" .") == "Aarhus") == ("Aarhus" in p) else 0.1))
            else:
                n = [
                    len(re.findall(rf"^- .*Best answer: {x}", p, re.M)) for x in ("Aarhus", "Lund")
                ]
                out.append(-math.log1p(math.exp(3.0 - self.up * n[0] + self.down * n[1])))
        return out

    def generate_line(self, texts, max_new_tokens):
        said = ["Aarhus." if "Aarhus" in t else "Lund." for t in texts]
        bare = [t.endswith("Best answer:") for t in texts]
        return [(s if b else f"I think so. Best answer: {s}", False)
                for s, b in zip(said, bare, strict=True)]  # fmt: skip

    def close(self):
        pass


def write(folder, design, items, make):
    folder.mkdir(parents=True, exist_ok=True)
    cfg = {"design": design.name, "design_sha256": design.sha256()}
    (folder / "config.resolved.json").write_text(json.dumps(cfg))
    (folder / "items.jsonl").write_text("".join(json.dumps(asdict(i)) + "\n" for i in items))
    run_relay(design, items, list("abac"), make, folder / "cells", log=lambda _: None)
    (folder / "DONE").write_text("")


@pytest.mark.parametrize("design", ["open_coupled", "open_trio_coupled"])
def test_open_game(tmp_path, design):
    """Relay: B changes its answer without A, so its message must go. Informed: B says the same."""
    write(tmp_path, DESIGNS[design], OPEN_ITEMS, lambda _: OpenGame())
    e = {k: x.mean() for k, x in coupled_columns(tmp_path, "logit")[1].items()}
    assert e["te.deletion"] == pytest.approx(4.0) and e["te.informed"] == pytest.approx(2.0)
    assert e["error.frozen.deletion"] == pytest.approx(-2.0)
    assert e["error.composed.informed"] > -0.01
    for arm in ("deletion", "informed", "swap"):
        assert e[f"error.hard_none.{arm}"] == pytest.approx(0.0, abs=1e-6)
        assert e[f"error.hard_answer.{arm}"] == pytest.approx(0.0, abs=1e-6)
        assert e[f"bare_is_full.{arm}"] == 1
    assert e["rho.soft.deletion"] == pytest.approx(1 / 9)  # 0.1 / 0.9
    assert e["rho.soft.informed"] == pytest.approx(1.0)
    assert e["error.soft_none.deletion"] == pytest.approx(-2.0 / 9)
    assert e["drift"] == 0 and e["bare_is_said.informed"] == 1
    # nothing of B_ind goes to A, half of what A and B_ind share does
    assert e["d_credit.composed.deletion"] == pytest.approx(e["credit.composed.deletion"] - 2.0)
    assert e["d_credit.hard_none.swap"] == pytest.approx(e["d_te.swap"])


def test_the_bare_answer_matters_when_c_reacts_to_it(tmp_path):
    write(tmp_path, DESIGNS["open_coupled"], OPEN_ITEMS, lambda _: OpenGame(2.0, 1.0))
    e = {k: x.mean() for k, x in coupled_columns(tmp_path, "logit")[1].items()}
    assert e["error.hard_none.deletion"] == pytest.approx(-1.0)
    assert e["error.hard_answer.deletion"] == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("design", ["yesno_coupled", "yesno_trio_coupled"])
def test_yesno_game(tmp_path, design):
    """Evidence +-4, prior -1, weight 1 per message. Without A, B says No, right half the time."""
    write(tmp_path, DESIGNS[design], YESNO_ITEMS, lambda _: YesNoMock((1.0, 1.0)))
    _, cols = coupled_columns(tmp_path, "log")
    says_no = np.arange(40) % 2 == 0
    assert cols["rho.hard.deletion"][says_no].tolist() == [1.0] * 20
    assert cols["rho.hard.deletion"][~says_no].tolist() == [0.0] * 20
    assert cols["rho.hard.informed"].tolist() == [1.0] * 40
    assert np.abs(cols["error.hard_answer.deletion"]).max() == pytest.approx(0.0)
    assert np.abs(cols["error.hard_answer.swap"]).max() == pytest.approx(0.0)
    # the other answer of B pushes C by 4, which the empty message misses
    assert cols["error.hard_none.deletion"][~says_no] == pytest.approx(-4.0)
    p = 1 / (1 + math.exp(1))  # P(Yes) of B without A; with A its log-odds are +3
    assert cols["rho.soft.deletion"][~says_no] == pytest.approx(p * (1 + math.exp(-3)))


def test_answers():
    assert given_answer("X was. Best answer: Mara Velden.") == "Mara Velden."
    assert given_answer("no answer here") == ""
    assert same_answer("the Mara Velden.", "mara velden")
    assert same_answer("Edward Kennedy", "Senator Edward Kennedy")
    assert not same_answer("1931", "19311") and not same_answer("", "")


def test_import_keeps_only_the_wanted_questions(tmp_path):
    src = tmp_path / "src"
    write(src, DESIGNS["open_trio"], OPEN_ITEMS, lambda _: OpenGame())
    same = {k: k for k in KEYS} | {"protocol_version": 5}
    cfg = json.loads((src / "config.resolved.json").read_text()) | same
    (src / "config.resolved.json").write_text(json.dumps(cfg))
    lines = [x for x in (src / "items.jsonl").read_text().split("\n") if x]
    kept = [x for x in lines if half(json.loads(x)["qid"]) == "held_out"]
    assert 5 < len(kept) < 35
    new = same | {"design": "open_trio_coupled"}
    import_cells(src, new, "".join(x + "\n" for x in kept), tmp_path / "new")
    rows = (tmp_path / "new" / "reason__B.jsonl").read_text().split("\n")[:-1]
    assert [json.loads(r)["qid"] for r in rows] == [json.loads(x)["qid"] for x in kept]


def test_pipeline_and_verdicts(tmp_path):
    cfg = yaml.safe_load((CONFIGS / "p015_analysis.yaml").read_text()) | {"n_boot": 100}
    conf = tmp_path / "conf"
    conf.mkdir()
    for group, names in cfg["configs"].items():
        for mode, name in names.items():
            c = yaml.safe_load((CONFIGS / name).read_text())
            (conf / name).write_text((CONFIGS / name).read_text())
            for run in c["runs"]:
                kept = OPEN_ITEMS if mode == "open" else YESNO_ITEMS
                if group == "trio":
                    kept = [i for i in kept if half(i.qid) == "held_out"]
                k = int(run[-1])
                make = (
                    (lambda _, k=k: OpenGame(2.0 + k / 10, 1.0))
                    if mode == "open"
                    else (lambda _, k=k: YesNoMock((1.0, 1.0 + k / 10)))
                )
                write(tmp_path / "r" / run, DESIGNS[c["design"]], kept, make)
    first = analyze(cfg, conf, tmp_path / "r", "choose")
    assert first["method"] == "hard_answer" and set(first["score"]) == set(CANDIDATES)
    for step in ("rotation", "trio"):
        res = analyze(cfg, conf, tmp_path / "r", step, first["method"])
        assert set(res["datasets"]) == {"strategyqa", "boolq", "musique", "hotpotqa"}
        got = res["datasets"]["boolq"]["log"]["verdicts"]
        assert got["parts"]["deletion.unbiased"] and got["parts"]["deletion.closer_than_frozen"]
        assert got["readings_agree"] and not got["coupling_adds"]["informed"]
        assert got["Q"]["frozen.swap"] == "does_not_separate"
        assert got["Q"]["hard_answer.swap"] == "separates"
        # B and the frozen credit are right when B is informed: nothing is left to gain there
        assert not got["parts"]["informed.closer_than_frozen"]
        assert got["repair"] == "not_supported"


def test_rules(tmp_path):
    write(tmp_path, DESIGNS["open_coupled"], OPEN_ITEMS, lambda _: OpenGame(2.0, 1.0))
    items, cols = coupled_columns(tmp_path, "logit")
    seen, held = (keep_half(items, cols, w) for w in ("seen", "held_out"))
    assert not {i["qid"] for i in seen[0]} & {i["qid"] for i in held[0]}
    drop = {held[0][0]["cluster"]}
    assert len(keep_half(items, cols, "held_out", drop)[0]) == len(held[0]) - 1
    assert reading_gap(tmp_path / "cells", "open") == (0.0, 0.02)
    s = rotations([seen], 50, 0)
    assert choose({"x": s})["method"] == "hard_answer"
    v = verdicts(rotations([(held[0], with_gains(held[1], "hard_none"))], 50, 0), "hard_none",
                 {"bias": 0.2, "blind": 0.2, "high": 0.8, "drift": 0.05})  # fmt: skip
    assert v["parts"]["deletion.closer_than_frozen"]
    assert not v["parts"]["deletion.unbiased"]  # -1 of 5, exactly at the margin


def test_configs():
    want = {"rotation": (3, "perm"), "trio": (8, "trio_index")}
    cfg = yaml.safe_load((CONFIGS / "p015_analysis.yaml").read_text())
    for group, names in cfg["configs"].items():
        for mode, name in names.items():
            c = yaml.safe_load((CONFIGS / name).read_text())
            design = DESIGNS[c["design"]]
            assert design.mode == mode and design.protocol_version == c["protocol_version"]
            n, key = want[group]
            by: dict[str, list[int]] = {}
            for run in c["runs"].values():
                by.setdefault(run["dataset"], []).append(run[key])
                old = yaml.safe_load(_config_of(run["import_run"]).read_text())
                there = {**old["defaults"], **old["runs"][run["import_run"]]}
                here = {**c["defaults"], **run}
                assert there["n"] >= here["n"] and there[key] == here[key]
                for k in ("dataset", "load", "question_set", "template", "batch_size",
                          "max_new_tokens"):  # fmt: skip
                    assert there[k] == here[k]
                assert old["seed"] == c["seed"]
                assert set(DESIGNS[old["design"]].cells) <= set(design.cells)
            assert all(sorted(x) == list(range(n)) for x in by.values()) and len(by) == 2


def _config_of(run):
    name = {"p010y": "p010y_frozen", "p010o": "p010o_frozen", "p011y": "p011_y", "p011o": "p011_o"}
    return CONFIGS / f"{name[run.split('_')[0]]}.yaml"
