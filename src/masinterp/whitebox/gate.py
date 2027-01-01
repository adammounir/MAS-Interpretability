"""Reading gate: some tokens of the input can be read by later tokens only from a given layer on.

Below that layer the attention edges (later position -> gated token) are cut; the gated token itself
is computed as usual. Nothing is added to the model and the weights are never changed. A gate at
layer 0 is the untouched model; a gate at the number of layers hides the tokens for good.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

Span = tuple[int, int]  # first token, one past the last, without padding


def token_span(offsets: Sequence[tuple[int, int]], start: int, end: int) -> Span:
    """Tokens that hold the characters [start, end) of the text."""
    hit = [k for k, (a, b) in enumerate(offsets) if a < end and b > start]
    if not hit:
        raise ValueError("no token holds these characters")
    return hit[0], hit[-1] + 1


class Gate:
    def __init__(self, model: Any) -> None:
        self.model = model
        self.layers = model.get_decoder().layers
        self.n_layers = len(self.layers)

    def logits(self, enc: dict[str, Any], gates: Sequence[Sequence[tuple[Span, int]]]) -> Any:
        """Logits at the last position of a left-padded batch. `gates[row]`: (span, first layer
        that may read it)."""
        import torch

        mask, ids = enc["attention_mask"], enc["input_ids"]
        rows, n = ids.shape
        dtype = self.model.dtype
        low = torch.finfo(dtype).min
        seen = torch.ones((n, n), dtype=torch.bool, device=ids.device).tril()
        seen = seen[None] & mask[:, None, :].bool()
        seen = seen | torch.eye(n, dtype=torch.bool, device=ids.device)[None]  # padding rows
        # first[r, q, k]: the first layer at which q may read k
        first = torch.zeros((rows, n, n), dtype=torch.int16, device=ids.device)
        pad = (n - mask.sum(1)).tolist()
        for r, spans in enumerate(gates):
            for (a, b), layer in spans:
                a, b = a + pad[r], b + pad[r]
                first[r, b:, a:b] = first[r, b:, a:b].clamp(min=layer)

        def hook(layer: int) -> Any:
            def fn(_m: Any, args: Any, kwargs: dict[str, Any]) -> Any:
                open_ = seen & (first <= layer)
                m = torch.zeros((rows, 1, n, n), dtype=dtype, device=ids.device)
                return args, {**kwargs, "attention_mask": m.masked_fill(~open_[:, None], low)}

            return fn

        hooks = [x.self_attn.register_forward_pre_hook(hook(k), with_kwargs=True)
                 for k, x in enumerate(self.layers)]  # fmt: skip
        try:
            with torch.inference_mode():
                return self.model(**enc, logits_to_keep=1, use_cache=False).logits[:, -1].float()
        finally:
            for h in hooks:
                h.remove()
