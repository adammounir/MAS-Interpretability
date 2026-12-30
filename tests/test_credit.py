"""P-014: attention and gradient credits. Random tiny models and simulated scores; offline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from masinterp.credit_analysis import (
    CREDITS,
    METHODS,
    across_trios,
    claim,
    credit_columns,
    readings_agree,
    runs_together,
    verdicts,
)
from masinterp.relay import OPEN, OPEN_TRIO, YESNO, YESNO_TRIO, Item, build_messages, read_jsonl
from masinterp.relay_analysis import load_run, value_function
from masinterp.whitebox.credit import message_spans, show_attention, token_span
from tests.test_relay import AdditiveOpenMock
from tests.test_trios import ITEMS, Mock, run_relay, write

ROOT = Path(__file__).resolve().parents[1]
STEP = 1e-3  # smaller: rounding of the float32 attention softmax; larger: curvature
OPEN_ITEMS = [
    Item(f"q{k}", f"Q{k}?", {"both": "born in Aarhus"}, "Aarhus", cluster=f"c{k}")
    for k in range(30)
]
RULE = {"blind": 0.2, "high": 0.8, "drift": 0.05}


def test_message_spans_find_each_text_even_when_repeated():
    for design in (YESNO, OPEN):
        for template in design.templates.values():
            cell = next(c for c in design.cells if c.name == "C|A+B")
            shown = [(1, "Yes. Same words."), (2, "Yes. Same words.")]
            prompt = "\n".join(
                m["content"] for m in build_messages(ITEMS[0], cell, shown, template)
            )
            (a, b), (c, d) = message_spans(prompt, shown, template)
            assert prompt[a:b] == prompt[c:d] == "Yes. Same words." and b < c
    assert token_span([(0, 3), (3, 7), (7, 9)], (4, 8)) == (1, 3)
    assert token_span([(0, 3)], (5, 5)) == (0, 0)


# ---------------------------------------------------------------- scores on a random tiny model


def _tiny(kind, dtype="float64"):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    config = {"qwen2": "Qwen2Config", "granite": "GraniteConfig", "olmo2": "Olmo2Config",
              "llama": "LlamaConfig", "mistral": "MistralConfig", "glm": "GlmConfig",
              "apertus": "ApertusConfig"}[kind]  # fmt: skip
    extra = {"head_dim": 8} if kind == "glm" else {}
    torch.manual_seed(0)
    model = transformers.AutoModelForCausalLM.from_config(
        getattr(transformers, config)(
            vocab_size=50, hidden_size=32, intermediate_size=48, num_hidden_layers=3,
            num_attention_heads=4, num_key_value_heads=2, pad_token_id=0, bos_token_id=1,
            eos_token_id=2, **extra,
        )
    )  # fmt: skip
    model.eval().to(getattr(torch, dtype))
    show_attention(model)
    return torch, model.requires_grad_(False)


def _enc(torch, seqs):
    n = max(map(len, seqs))
    ids = torch.tensor([[0] * (n - len(s)) + s for s in seqs])
    mask = torch.tensor([[0] * (n - len(s)) + [1] * len(s) for s in seqs])
    return {"input_ids": ids, "attention_mask": mask,
            "position_ids": (mask.cumsum(-1) - 1).clamp(min=0)}  # fmt: skip


@pytest.mark.parametrize(
    "kind", ["qwen2", "granite", "olmo2", "llama", "mistral", "glm", "apertus"]
)
def test_scores_match_their_definitions(kind):
    from masinterp.whitebox.credit import attribute

    torch, model = _tiny(kind)
    seq = [5, 9, 13, 21, 34, 7, 11]

    def value(logits):
        return logits[:, -1, 3] - logits[:, -1, 4]

    enc = _enc(torch, [seq])
    v, s = attribute(model, enc, value, 1, [(6, 7)])
    model.set_attn_implementation("eager")  # exact here (float64), the reference
    att = model(**enc, output_attentions=True).attentions
    reference = float(value(model(**enc).logits))
    show_attention(model)
    assert float(v) == pytest.approx(reference, abs=1e-5)
    heads = [a[0].float().mean(0) for a in att]
    roll = torch.eye(7)
    for a in heads:
        roll = (0.5 * a + 0.5 * torch.eye(7)) @ roll
    np.testing.assert_allclose(s["attention"][0], sum(heads)[6] / 3, atol=1e-5)
    np.testing.assert_allclose(s["rollout"][0], roll[6], atol=1e-5)
    assert float(s["attention"].sum()) == pytest.approx(1, abs=1e-4)
    assert float(s["rollout"].sum()) == pytest.approx(1, abs=1e-4)

    # gradients against finite differences on the embeddings
    x = model.get_input_embeddings()(enc["input_ids"])
    rest = {k: enc[k] for k in ("attention_mask", "position_ids")}

    def f(e):
        return float(value(model(inputs_embeds=e, **rest).logits))

    g = np.zeros((7, 32))
    for i in (0, 3, 6):
        for j in range(32):
            d = torch.zeros_like(x)
            d[0, i, j] = STEP
            g[i, j] = (f(x + d) - f(x - d)) / (2 * STEP)
        assert float(s["grad_norm"][0, i]) == pytest.approx(np.abs(g[i]).sum(), rel=3e-3)
        dot = float((torch.tensor(g[i]) * x[0, i]).sum())
        assert float(s["grad_input"][0, i]) == pytest.approx(dot, rel=3e-3, abs=2e-3)
    assert float(v) == pytest.approx(f(x), abs=1e-5)


def test_the_reading_is_the_one_of_sdpa():
    """Same values as the runs that made the messages, also with padding and in bf16."""
    from masinterp.whitebox.credit import attribute

    torch, model = _tiny("qwen2", "bfloat16")
    enc = _enc(torch, [[5, 9, 13, 21, 34, 7, 11, 8, 6], [15, 16, 17, 18]])
    v, _ = attribute(model, enc, lambda x: x[:, -1, 3], 1, [(8, 9), (8, 9)])
    model.set_attn_implementation("sdpa")
    assert torch.equal(v, model(**enc).logits[:, -1, 3].float())


def test_padding_and_batch_do_not_change_the_scores():
    from masinterp.whitebox.credit import attribute

    torch, model = _tiny("qwen2", "float32")
    seqs = [[5, 9, 13, 21, 34, 7, 11, 8, 6], [15, 16, 17, 18]]

    def value(logits):
        return logits[:, -1, 3] - logits[:, -2, 4]

    _, both = attribute(model, _enc(torch, seqs), value, 2, [(7, 9), (7, 9)])
    _, alone = attribute(model, _enc(torch, seqs[1:]), value, 2, [(2, 4)])
    for m in METHODS:
        np.testing.assert_allclose(both[m][1, 5:], alone[m][0], atol=1e-5)
        np.testing.assert_allclose(both[m][1, :5], 0, atol=1e-5)  # nothing on the padding


# ---------------------------------------------------------------- analysis on a known game


def _scored(folder, source, extra):
    """Scores worth 3 x the total effect of the second reader, plus `extra` x the extra effect."""
    if not source.exists():
        write(source, YESNO_TRIO, ITEMS)
        run_relay(YESNO_TRIO, ITEMS, ["a", "b", "a", "c"], lambda m: Mock({1: 1.0, 2: 1.0}),
                  source / "cells", log=lambda _: None)  # fmt: skip
    folder.mkdir(parents=True)
    design, items, cells = load_run(source, "reason")
    v, sign = (
        value_function(design, cells, "log"),
        np.array([1 if i["gold"] else -1 for i in items]),
    )
    te = {"relay": v("A", "B") - v("A0", "B0"), "second": v("A", "B_ind") - v("A0", "B_ind")}
    for arm, second in (("relay", "B"), ("second", "B_ind")):
        x = 3 * (te["second"] + extra * (te[arm] - te["second"]))
        raw = [r["logodds"] for r in cells[f"C|A+{second}"]]
        rows = [
            {"qid": it["qid"], "value": raw[k], "tokens": [4, 5],
             "credit": {m: [float(x[k] * (sign[k] if m == "grad_input" else 1)), 1.0]
                        for m in METHODS}}
            for k, it in enumerate(items)
        ]  # fmt: skip
        (folder / f"{arm}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.mark.parametrize(
    ("extra", "side"), [(0.0, "does_not_rise"), (1.0, "rises"), (0.5, "rises")]
)
def test_q_is_the_share_of_the_extra_effect(tmp_path, extra, side):
    parts = []
    for k in range(3):
        _scored(tmp_path / f"r{k}", tmp_path / "src", extra)
        parts.append(credit_columns(tmp_path / f"r{k}", tmp_path / "src", "log"))
    for s in (runs_together(parts, 300, 0), across_trios(parts, 300, 0)):
        for m in METHODS:
            assert s["credits"][m]["calibrated"] and s["credits"][m]["informative"]
            assert s["credits"][m]["Q"]["value"] == pytest.approx(extra)
        assert s["credits"]["frozen"]["Q"]["value"] == pytest.approx(0)
        out = verdicts(s, RULE)
        assert {out[m]["side"] for m in METHODS} == {side}
        assert claim({"x": out, "y": out}) == dict.fromkeys(METHODS, side)
        assert readings_agree(s, 0.05)


def test_open_answers_use_the_scale_of_the_value(tmp_path):
    """d p = p d log p, and the values of the saved readings are found again on every scale."""
    source, folder = tmp_path / "src", tmp_path / "r"
    write(source, OPEN_TRIO, OPEN_ITEMS)
    run_relay(OPEN_TRIO, OPEN_ITEMS, ["a", "b", "a", "c"], lambda m: AdditiveOpenMock(),
              source / "cells", log=lambda _: None)  # fmt: skip
    folder.mkdir()
    logp = {}
    for arm, second in (("relay", "B"), ("second", "B_ind")):
        rows = read_jsonl(source / "cells" / f"reason__C_A+{second}.jsonl")
        logp[arm] = np.array([r["logp"] for r in rows])
        (folder / f"{arm}.jsonl").write_text("".join(
            json.dumps({"qid": r["qid"], "value": r["logp"], "tokens": [1, 1],
                        "credit": {m: [2.0, 1.0] for m in METHODS}}) + "\n" for r in rows
        ))  # fmt: skip
    slope = {"log": lambda x: 1 + 0 * x, "prob": np.exp, "logit": lambda x: 1 / (1 - np.exp(x))}
    for scale, f in slope.items():
        for reference in ("swap", "deletion"):
            _, e = credit_columns(folder, source, scale, reference)
            for arm in ("relay", "second"):
                np.testing.assert_allclose(e[f"drift.{arm}"], 0, atol=1e-9)
                np.testing.assert_allclose(e[f"grad_input.{arm}"], 2 * f(logp[arm]))
                np.testing.assert_allclose(e[f"attention.{arm}"], 2)


def test_a_score_without_signal_is_not_testable_or_not_informative(tmp_path):
    _scored(tmp_path / "r", tmp_path / "src", 0.0)
    for arm in ("relay", "second"):
        path = tmp_path / "r" / f"{arm}.jsonl"
        rows = read_jsonl(path)
        for k, r in enumerate(rows):
            r["credit"]["attention"] = [1.0, 1.0]  # the same whatever A says
            r["credit"]["grad_norm"] = [(-1.0) ** (k // 2), 1.0]  # zero on average
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    s = runs_together([credit_columns(tmp_path / "r", tmp_path / "src", "log")], 300, 0)
    v = verdicts(s, RULE)
    assert not v["attention"]["informative"] and v["grad_norm"]["side"] == "not_testable"
    assert claim({"x": v})["attention"] == "not_informative_everywhere"
    assert v["frozen"]["informative"]


def test_config_points_to_runs_of_other_experiments():
    cfg = yaml.safe_load((ROOT / "experiments/configs/p014_credit.yaml").read_text())
    groups = [r["group"] for r in cfg["runs"].values()]
    assert groups.count("rotation") == 12 and groups.count("trio") == 32
    for r in cfg["runs"].values():
        folder, name = r["source"].split("/")
        other = next((ROOT / "experiments/configs").glob(
            f"{folder}_*.yaml" if folder != "p011" else f"p011_{name[4]}.yaml"
        ))  # fmt: skip
        run = yaml.safe_load(other.read_text())["runs"][name]
        assert run["dataset"] == r["dataset"] and run["n"] >= r["n"]
    assert set(METHODS) < set(CREDITS)
