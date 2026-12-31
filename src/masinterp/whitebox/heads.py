"""P-019: which attention heads carry the influence of a peer's message? (docs/decisions.md, H4, H5)

The receiving agent reads one message. Two inputs differ in one aspect of it: the stance (answer) or
the content (reason). Everything after the message, the suffix, has the same tokens in every input,
so the output of a head at the suffix positions can be moved from one input to the other.

    z            input of o_proj, split by head: what each head writes, before the output matrix
    L            log P(SUPPORTS) - log P(REFUTES) where the answer starts
    recovered    (L(corrupt, heads from clean) - L(corrupt)) / (L(clean) - L(corrupt))
    removed      (L(clean) - L(clean, heads from corrupt)) / (L(clean) - L(corrupt))
    screen       sum over the suffix of (z_clean - z_corrupt) . dL/dz at the corrupt input, the
                 gradient approximation of patching
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from masinterp.llm.constrained import ConstrainedBackend

Head = tuple[int, int]  # (layer, head)
Ids = tuple[int, ...]


def common_suffix(seqs: Sequence[Sequence[int]]) -> int:
    n = 0
    for column in zip(*(reversed(s) for s in seqs), strict=False):
        if len(set(column)) > 1:
            break
        n += 1
    return n


class HeadReader:
    """Reads and replaces the outputs of the heads on the last `suffix` positions of left-padded
    batches. The weights are never changed."""

    def __init__(self, model: Any, answers: Sequence[int], suffix: int) -> None:
        """`answers`: first token of each answer, SUPPORTS then REFUTES then the others."""
        self.model, self.answers, self.suffix = model, list(answers), suffix
        self.layers = model.get_decoder().layers
        config = model.config
        self.n_layers, self.n_heads = len(self.layers), config.num_attention_heads

    def heads(self) -> list[Head]:
        return [(a, h) for a in range(self.n_layers) for h in range(self.n_heads)]

    def _split(self, x: Any) -> Any:
        return x[:, -self.suffix :].unflatten(-1, (self.n_heads, -1))

    def _logit(self, enc: dict[str, Any]) -> Any:
        """(batch, answers): logits of the first token of each answer."""
        out = self.model(**enc, logits_to_keep=1, use_cache=False).logits[:, -1].float()
        return out[:, self.answers]

    def _run(self, hooks: Sequence[Any], enc: dict[str, Any]) -> Any:
        try:
            return self._logit(enc)
        finally:
            for h in hooks:
                h.remove()

    def capture(self, enc: dict[str, Any]) -> tuple[Any, list[Any]]:
        """Logits, and z per layer (batch, suffix, heads, head size)."""
        import torch

        z: list[Any] = [None] * self.n_layers

        def keep(k: int) -> Any:
            def hook(_m: Any, args: Any) -> None:
                z[k] = self._split(args[0]).detach().clone()

            return hook

        hooks = [x.self_attn.o_proj.register_forward_pre_hook(keep(k))
                 for k, x in enumerate(self.layers)]  # fmt: skip
        with torch.inference_mode():
            return self._run(hooks, enc), z

    def patched(self, enc: dict[str, Any], chosen: Sequence[Head], source: Sequence[Any]) -> Any:
        """Logits when the chosen heads write, at the suffix, what `source` holds: z of another
        input (batch, suffix, heads, size) or a mean (1, suffix, heads, size)."""
        import torch

        by: dict[int, list[int]] = {}
        for layer, head in chosen:
            by.setdefault(layer, []).append(head)

        def replace(layer: int, heads: list[int]) -> Any:
            def hook(_m: Any, args: Any) -> Any:
                x = args[0].clone()
                self._split(x)[:, :, heads] = source[layer][:, :, heads].to(x.dtype)
                return (x, *args[1:])

            return hook

        hooks = [self.layers[k].self_attn.o_proj.register_forward_pre_hook(replace(k, h))
                 for k, h in by.items()]  # fmt: skip
        with torch.inference_mode():
            return self._run(hooks, enc)

    def screen(self, enc: dict[str, Any], clean: Sequence[Any]) -> Any:
        """Approximate effect of moving each head from `clean` into this (corrupt) input:
        (batch, layers, heads)."""
        import torch

        z: list[Any] = [None] * self.n_layers

        def keep(k: int) -> Any:
            def hook(_m: Any, args: Any) -> None:
                args[0].retain_grad()
                z[k] = args[0]

            return hook

        hooks = [x.self_attn.o_proj.register_forward_pre_hook(keep(k))
                 for k, x in enumerate(self.layers)]  # fmt: skip
        embeds = self.model.get_input_embeddings()(enc["input_ids"]).detach().requires_grad_(True)
        rest = {k: v for k, v in enc.items() if k != "input_ids"}
        with torch.enable_grad():
            v = self._run(hooks, {"inputs_embeds": embeds, **rest})
            (v[:, 0] - v[:, 1]).sum().backward()  # rows do not depend on each other
        out = [((c.float() - self._split(x).detach().float()) * self._split(x.grad).float())
               .sum((1, 3)) for c, x in zip(clean, z, strict=True)]  # fmt: skip
        return torch.stack(out, dim=1)


class HeadBackend(ConstrainedBackend):
    def __init__(self, model_id: str, load: str = "none", batch_size: int = 8) -> None:
        super().__init__(model_id, load, batch_size)
        self.model.requires_grad_(False)

    def encode(self, prompts: Sequence[str], options: Sequence[str]) -> tuple[list[Ids], Ids]:
        """Token ids up to the point where the answers part, and the next token of each answer."""
        rows = [self.branch(self.join(p, ""), options) for p in prompts]
        nxt = {n for _, n in rows}
        if len(nxt) != 1:
            raise RuntimeError("the answers do not start with the same tokens in every prompt")
        return [ids for ids, _ in rows], nxt.pop()


def top(score: np.ndarray, k: int) -> list[Head]:
    """The k heads with the largest score (layers, heads)."""
    order = np.argsort(-score, axis=None, kind="stable")[:k]
    return [(int(a), int(b)) for a, b in zip(*np.unravel_index(order, score.shape), strict=True)]


def random_heads(n_layers: int, n_heads: int, like: Sequence[Head], seed: int) -> list[Head]:
    """As many heads as `like` in each layer, none of `like` when the layer allows it: the control
    differs by the heads, not by the depth."""
    rng = np.random.default_rng(seed)
    out: list[Head] = []
    for layer in range(n_layers):
        used = {h for a, h in like if a == layer}
        free = [h for h in range(n_heads) if h not in used]
        pool = free if len(free) >= len(used) else list(range(n_heads))
        out += [(layer, int(h)) for h in rng.choice(pool, len(used), replace=False)]
    return out
