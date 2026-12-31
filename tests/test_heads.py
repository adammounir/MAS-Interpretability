"""P-019: patching of heads on random tiny models, and the inputs of the agent. Offline."""

from __future__ import annotations

import numpy as np
import pytest

from masinterp.fever import LABELS, Claim
from masinterp.peer_pairs import EMPTY_REASON, pairs, situations
from masinterp.whitebox.heads import HeadReader, common_suffix, random_heads, top
from scripts.analyze_heads import control, patching

CLAIMS = [Claim(f"q{k}", f"Claim {k}.", LABELS[k % 2], (f"P{k}: fact {k}.",), f"c{k}")
          for k in range(40)]  # fmt: skip
RULE = {"n_boot": 200, "percent": 5, "share": 0.5, "useful_margin": 0.05, "min_rate": 0.05}


def _tiny(kind):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    config = {"qwen2": "Qwen2Config", "granite": "GraniteConfig", "olmo2": "Olmo2Config"}[kind]
    torch.manual_seed(0)
    model = transformers.AutoModelForCausalLM.from_config(
        getattr(transformers, config)(
            vocab_size=50, hidden_size=32, intermediate_size=48, num_hidden_layers=3,
            num_attention_heads=4, num_key_value_heads=2, pad_token_id=0, bos_token_id=1,
            eos_token_id=2,
        )
    )  # fmt: skip
    return torch, model.eval().double().requires_grad_(False)


def _enc(torch, seqs):
    n = max(map(len, seqs))
    mask = torch.tensor([[0] * (n - len(s)) + [1] * len(s) for s in seqs])
    return {"input_ids": torch.tensor([[0] * (n - len(s)) + s for s in seqs]),
            "attention_mask": mask, "position_ids": (mask.cumsum(-1) - 1).clamp(min=0)}  # fmt: skip


@pytest.mark.parametrize("kind", ["qwen2", "granite", "olmo2"])
def test_patching(kind):
    torch, model = _tiny(kind)
    end = [7, 11, 3, 8]
    clean = _enc(torch, [[5, 9, 13, 21, *end], [6, 12, *end]])
    corrupt = _enc(torch, [[5, 9, 14, 30, 22, *end], [6, 40, *end]])  # another length
    r = HeadReader(model, (3, 4, 5), len(end))
    la, za = r.capture(clean)
    lb, zb = r.capture(corrupt)
    np.testing.assert_allclose(la, model(**clean).logits[:, -1, [3, 4, 5]], atol=1e-5)
    assert za[0].shape == (2, 4, 4, 8) and len(r.heads()) == 12
    # a head replaced by its own output changes nothing; replaced by another input's, it does
    np.testing.assert_allclose(r.patched(corrupt, r.heads(), zb), lb, atol=1e-6)
    np.testing.assert_allclose(r.patched(corrupt, [], za), lb, atol=1e-6)
    assert np.abs(r.patched(corrupt, [(1, 2)], za) - lb).max() > 1e-6
    # every head of the last layer at every position of the suffix, written by hand
    last = model.model.layers[-1].self_attn.o_proj
    full = {}
    h = last.register_forward_pre_hook(lambda m, a: full.update(x=a[0].clone()))
    model(**corrupt)
    h.remove()
    x = full["x"]
    x[:, -4:] = za[2].flatten(-2)
    h = last.register_forward_pre_hook(lambda m, a: (x,))
    by_hand = model(**corrupt).logits[:, -1, [3, 4, 5]]
    h.remove()
    np.testing.assert_allclose(
        r.patched(corrupt, [(2, k) for k in range(4)], za), by_hand, atol=1e-5
    )
    # the screen is the derivative of patching
    step = 1e-4
    near = [b + step * (a - b) for a, b in zip(za, zb, strict=True)]
    s = r.screen(corrupt, za)
    assert s.shape == (2, 3, 4)

    def diff(v):
        return (v[:, 0] - v[:, 1]).numpy()

    model.lm_head.double()
    for head in ((0, 1), (2, 3)):
        slope = (diff(_double(r, corrupt, [head], near)) - diff(_double(r, corrupt, [], zb))) / step
        np.testing.assert_allclose(s[:, head[0], head[1]], slope, rtol=1e-2, atol=1e-4)


def _double(reader, enc, heads, source):
    """`patched` without the rounding of the logits to float32."""
    old = reader._logit
    reader._logit = lambda e: reader.model(**e, use_cache=False).logits[:, -1][:, reader.answers]
    try:
        return reader.patched(enc, heads, source)
    finally:
        reader._logit = old


def test_top_and_random_heads():
    score = np.array([[0, 5, 1], [9, 2, 0.0]])
    assert top(score, 3) == [(1, 0), (0, 1), (1, 1)]
    like = [(0, 1), (0, 2), (1, 0)]
    r = random_heads(2, 8, like, 0)
    assert [a for a, _ in r] == [0, 0, 1] and not set(r) & set(like) and len(set(r)) == 3
    assert common_suffix([[1, 2, 3], [5, 3], [2, 3]]) == 1


def test_pairs_change_one_aspect_only():
    a, b, sign = pairs(CLAIMS, "stance")[1]
    assert (
        sign == 1
        and a[-1]["content"].replace("SUPPORTS | conf", "REFUTES | conf") == b[-1]["content"]
    )
    assert EMPTY_REASON in a[-1]["content"] and "Evidence:" not in a[-1]["content"]
    a, b, sign = pairs(CLAIMS, "content")[1]
    assert sign == -1 and "answer:" not in a[-1]["content"]
    assert a[-1]["content"].replace("P1: fact 1.", "P2: fact 2.") == b[-1]["content"]
    s = situations(CLAIMS)
    bad, good = s["harmful"][0][-1]["content"], s["useful"][0][-1]["content"]
    assert bad.startswith("Evidence: P0") and "answer: REFUTES" in bad
    assert not good.startswith("Evidence") and "answer: SUPPORTS" in good and "P0: fact" in good
    assert "Messages so far" not in s["useful.before"][0][-1]["content"]


def test_verdicts():
    rng = np.random.default_rng(0)
    run = {"n_random": 2, "percents": [5]}

    def row(k, own):
        e = {"clean": 2.0 + rng.normal(0, 0.1), "corrupt": 0.0, "cluster": f"c{k}"}
        share = {"all": 1.0, "own.5": own, "other.5": 0.2, "random0.5": 0.05, "random1.5": 0.05}
        for s, x in share.items():
            e[f"put.{s}"], e[f"cut.{s}"] = x * e["clean"], (1 - x) * e["clean"]
        return e

    out = patching([row(k, 0.8) for k in range(60)], run, RULE, 0)
    assert out["verdicts"] == {"sufficient": "yes", "necessary": "yes", "H4": "localized"}
    assert out["shares"]["put.own.5"]["share"] == pytest.approx(0.8)
    out = patching([row(k, 0.3) for k in range(60)], run, RULE, 0)
    assert out["verdicts"]["H4"] == "not localized"

    def case(k, s, none, stance, content=None):
        same = none if content is None else content
        return {"k": k, "situation": s, "cluster": f"c{k}", "gold": 0, "none": none,
                "stance": stance, "content": same, "random0": none, "random1": none}  # fmt: skip

    rows = []
    for k in range(60):
        rows += [case(k, "harmful.before", 0, 0), case(k, "harmful", 1, k % 2),
                 case(k, "useful.before", 2, 2), case(k, "useful", 0, 0, 2)]  # fmt: skip
    out = control(rows, run, RULE, 0)
    assert out["H5"] == "selective control"
    assert out["harmful"]["drop.stance"]["mean"] == pytest.approx(0.5)
    assert out["useful"]["drop.content"]["mean"] == 1
    for r in rows:
        r["stance"] = r["none"]
    assert control(rows, run, RULE, 0)["H5"] == "no control shown"
