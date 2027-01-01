"""Reading gate on random tiny models. Offline."""

from __future__ import annotations

import numpy as np
import pytest

from masinterp.whitebox.gate import Gate, token_span

KINDS = {"qwen2": "Qwen2Config", "granite": "GraniteConfig", "olmo2": "Olmo2Config",
         "mistral": "MistralConfig", "llama": "LlamaConfig", "apertus": "ApertusConfig",
         "glm": "GlmConfig"}  # fmt: skip


def test_token_span():
    offsets = [(0, 3), (3, 5), (5, 9), (9, 10)]
    assert token_span(offsets, 3, 9) == (1, 3)
    assert token_span(offsets, 4, 6) == (1, 3)
    with pytest.raises(ValueError):
        token_span(offsets, 10, 12)


@pytest.mark.parametrize("kind", list(KINDS))
def test_gate(kind):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    config = getattr(transformers, KINDS[kind])(
        vocab_size=50, hidden_size=32, intermediate_size=48, num_hidden_layers=3, head_dim=8,
        num_attention_heads=4, num_key_value_heads=2, pad_token_id=0, bos_token_id=1,
        eos_token_id=2,
    )  # fmt: skip
    model = transformers.AutoModelForCausalLM.from_config(config).eval().double()
    model.requires_grad_(False)
    seqs = [[5, 9, 13, 21, 7, 11, 3], [6, 12, 30, 8]]

    def enc(seqs):
        n = max(map(len, seqs))
        mask = torch.tensor([[0] * (n - len(s)) + [1] * len(s) for s in seqs])
        ids = torch.tensor([[0] * (n - len(s)) + s for s in seqs])
        return {"input_ids": ids, "attention_mask": mask,
                "position_ids": (mask.cumsum(-1) - 1).clamp(min=0)}  # fmt: skip

    gate = Gate(model)
    plain = model(**enc(seqs)).logits[:, -1].numpy()
    same = gate.logits(enc(seqs), [[], [((1, 2), 0)]]).numpy()
    np.testing.assert_allclose(same, plain, atol=1e-5)  # an open gate changes nothing
    # hidden for good: the token has no effect at all on the last position
    other = [[5, 9, 44, 21, 7, 11, 3], [6, 41, 30, 8]]
    shut = [[((2, 3), 3)], [((1, 2), 3)]]
    a, b = (gate.logits(enc(s), shut).numpy() for s in (seqs, other))
    np.testing.assert_allclose(a, b, atol=1e-5)
    assert np.abs(a - plain).max() > 1e-4
    # opened later, it has one, and each layer changes the output
    late = [gate.logits(enc(seqs), [[((2, 3), k)], [((1, 2), k)]]).numpy() for k in (1, 2)]
    for x in late:
        assert np.abs(x - a).max() > 1e-6 and np.abs(x - plain).max() > 1e-6
    # a row does not depend on the gates of the others
    one = gate.logits(enc(seqs), [[((2, 3), 1)], []]).numpy()
    np.testing.assert_allclose(one[0], late[0][0], atol=1e-5)
    np.testing.assert_allclose(one[1], plain[1], atol=1e-5)
