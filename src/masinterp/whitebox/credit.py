"""Attention and gradient credits of the messages that the final agent reads (P-014, D-028).

Definitions of ContextCite (arXiv:2409.00729, appendix A.5.1). For a message whose tokens are S, an
answer read at the positions P, and the value v of the reading:

    attention    sum over S of the attention from P, averaged over heads, layers and P
    rollout      the same with the product of the layers' matrices 0.5 A + 0.5 I (A: heads averaged)
    grad_norm    sum over S of the l1 norm of dv / d(embedding)
    grad_input   sum over S of the dot product of dv / d(embedding) and the embedding (signed)

v is log P(Yes) - log P(No), or log P(target and end of turn). One forward and one backward pass;
the weights are never changed.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from masinterp.llm.hf import HFBackend
from masinterp.relay import Template

ATTENTION = "sdpa_and_weights"
METHODS = ("attention", "rollout", "grad_norm", "grad_input")
Span = tuple[int, int]


def message_spans(prompt: str, shown: Sequence[tuple[int, str]], template: Template) -> list[Span]:
    """Characters of each message text in the prompt. The text only: the name of the agent and the
    line around it do not depend on what the agent said."""
    pos, out = prompt.rindex(template.header) + len(template.header), []
    for k, text in shown:
        line = template.line.format(k=k, text=text)
        start = prompt.index(line, pos)
        pos = start + len(line)
        lead = template.line.format(k=k, text="\0").index("\0")
        out.append((start + lead, start + lead + len(text)))
    return out


def token_span(offsets: Sequence[Span], chars: Span) -> Span:
    """First and last + 1 of the tokens that overlap `chars`; empty if there is none."""
    hit = [i for i, (a, b) in enumerate(offsets) if a < chars[1] and b > chars[0]]
    return (hit[0], hit[-1] + 1) if hit else (0, 0)


def show_attention(model: Any) -> None:
    """Keep the model's sdpa attention, the one of every other run, and also return its weights.

    The weights are computed beside it, softmax(scaling q k^T + mask) in float32 and without
    gradient. The eager attention of transformers returns them too, but rounds q k^T to the dtype of
    the model: in bf16 this changed the answers of Qwen2.5-7B (first test of P-014).
    """
    import torch
    from transformers import AttentionInterface, AttentionMaskInterface
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from transformers.masking_utils import sdpa_mask

    def forward(
        module: Any, query: Any, key: Any, value: Any, attention_mask: Any,
        scaling: float | None = None, **kwargs: Any,
    ) -> tuple[Any, Any]:  # fmt: skip
        out, _ = sdpa_attention_forward(
            module, query, key, value, attention_mask, scaling=scaling, **kwargs
        )
        with torch.no_grad():
            q, k = query.detach().float(), key.detach().float()
            k = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)
            w = (q @ k.transpose(2, 3)) * (q.shape[-1] ** -0.5 if scaling is None else scaling)
            mask = attention_mask
            if mask is None:  # sdpa then uses its causal flag
                mask = torch.ones(w.shape[-2:], dtype=torch.bool, device=w.device).tril()
            if mask.dtype != torch.bool:
                raise RuntimeError("a boolean attention mask is expected")
            return out, w.masked_fill(~mask, torch.finfo(w.dtype).min).softmax(-1)

    AttentionInterface.register(ATTENTION, forward)
    AttentionMaskInterface.register(ATTENTION, sdpa_mask)
    model.set_attn_implementation(ATTENTION)


def attribute(
    model: Any,
    enc: Mapping[str, Any],
    value: Callable[[Any], Any],
    keep: int,
    reads: Sequence[Span],
) -> tuple[Any, dict[str, Any]]:
    """Values (batch,) and, per method, the credit of every input token (batch, tokens).

    `value` maps the last `keep` logits to one number per row; `reads` are the positions of each row
    whose attention is used, counted from the start of the padded input. The model must return its
    attention weights: see `show_attention`.
    """
    import torch

    decoder = model.get_decoder()
    n, size = enc["input_ids"].shape
    device = enc["input_ids"].device
    total = torch.zeros((n, size), device=device)
    roll = torch.eye(size, device=device).expand(n, size, size)

    def at_reads(w: Any) -> Any:
        return torch.stack([w[r, a:b].mean(0) for r, (a, b) in enumerate(reads)])

    def hook(_module: Any, _inputs: Any, output: Any) -> None:
        nonlocal total, roll
        with torch.no_grad():
            w = output[1].detach().float().mean(1)
            total = total + at_reads(w)
            roll = 0.5 * (w @ roll) + 0.5 * roll

    x = model.get_input_embeddings()(enc["input_ids"]).detach().requires_grad_(True)
    hooks = [layer.self_attn.register_forward_hook(hook) for layer in decoder.layers]
    try:
        with torch.enable_grad():
            logits = model(
                inputs_embeds=x, attention_mask=enc["attention_mask"],
                position_ids=enc["position_ids"], logits_to_keep=keep, use_cache=False,
            ).logits  # fmt: skip
            v = value(logits.float())
            (grad,) = torch.autograd.grad(v.sum(), x)  # rows do not depend on each other
    finally:
        for h in hooks:
            h.remove()
    g, e = grad.float(), x.detach().float()
    return v.detach(), {
        "attention": total / len(decoder.layers),
        "rollout": at_reads(roll),
        "grad_norm": g.abs().sum(-1),
        "grad_input": (g * e).sum(-1),
    }


class CreditBackend(HFBackend):
    def __init__(self, model_id: str, load: str = "none", batch_size: int = 8) -> None:
        super().__init__(model_id, load, batch_size)
        show_attention(self.model)
        self.model.requires_grad_(False)
        self.meta["attention"] = ATTENTION

    def credits(
        self, readings: Sequence[tuple[str, tuple[Span, ...], str]]
    ) -> list[tuple[float, dict[str, list[float]], list[int]]]:
        """`readings`: (prompt, characters of each message, target; "" for a Yes/No question).
        Returns the value, the credit of each message per method, and their numbers of tokens."""
        torch = self.torch

        def fn(chunk: list[tuple[str, tuple[Span, ...], str]]) -> list:
            seqs, spans, targets = [], [], []
            for prompt, chars, target in chunk:
                t = self.tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
                if t["input_ids"] != self._ids(prompt):
                    raise RuntimeError("offsets and scores use different tokens")
                spans.append([token_span(t["offset_mapping"], c) for c in chars])
                targets.append(
                    self.chat.continuation(target) + [self.chat.end_id] if target else []
                )
                seqs.append(t["input_ids"] + targets[-1])
            enc = self._pad(seqs)
            size = enc["input_ids"].shape[1]
            keep = max(map(len, targets)) + 1
            # the token at position p is predicted at p - 1
            reads = [(size - len(t) - 1, size - 1) if t else (size - 1, size) for t in targets]

            def value(logits: Any) -> Any:
                logp, out = torch.log_softmax(logits, dim=-1), []
                for row, t in zip(logp, targets, strict=True):
                    if t:
                        idx = torch.tensor(t, device=row.device)[:, None]
                        out.append(row[-len(t) - 1 : -1].gather(1, idx).sum())
                    else:
                        yes, no = row[-1, self.yes_ids], row[-1, self.no_ids]
                        out.append(torch.logsumexp(yes, 0) - torch.logsumexp(no, 0))
                return torch.stack(out)

            v, tokens = attribute(self.model, enc, value, keep, reads)
            if not all(bool(torch.isfinite(x).all()) for x in (v, *tokens.values())):
                raise RuntimeError("non-finite credit")
            res = []
            for r, (seq, sp) in enumerate(zip(seqs, spans, strict=True)):
                shift = size - len(seq)
                res.append((
                    float(v[r]),
                    {m: [float(x[r, shift + a : shift + b].sum()) for a, b in sp]
                     for m, x in tokens.items()},
                    [b - a for a, b in sp],
                ))  # fmt: skip
            return res

        return self._batched(readings, lambda x: len(self._ids(x[0])) + len(self._ids(x[2])), fn)
