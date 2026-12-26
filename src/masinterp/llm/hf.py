"""Transformers backend: Yes/No log-odds from one forward pass, and greedy one-line reasons.

One model on the accelerator at a time. Snapshots are read from the local Hugging Face cache only.
"""

from __future__ import annotations

import gc
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

YES = ("Yes", "yes", " Yes", " yes", "YES")
NO = ("No", "no", " No", " no", "NO")


def local_snapshot(repo: str, kind: str = "model") -> Path:
    """Snapshot of refs/main in the local cache (works for partial downloads, D-010)."""
    home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    root = home / "hub" / f"{kind}s--{repo.replace('/', '--')}"
    path = root / "snapshots" / (root / "refs" / "main").read_text().strip()
    if not path.is_dir():
        raise FileNotFoundError(f"{repo}: no local snapshot at {path}")
    return path


class HFBackend:
    """`load`: "4bit" (NF4, D-019), "8bit" or "none" (bf16 / fp16)."""

    def __init__(self, model_id: str, load: str = "none", batch_size: int = 16) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch, self.model_id, self.batch_size = torch, model_id, batch_size
        cuda = torch.cuda.is_available()
        self.device = "cuda" if cuda else "mps" if torch.backends.mps.is_available() else "cpu"
        self.path = local_snapshot(model_id)
        self.tok = AutoTokenizer.from_pretrained(self.path)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.dtype = (
            torch.float32
            if self.device == "cpu"
            else torch.bfloat16
            if cuda and torch.cuda.is_bf16_supported()
            else torch.float16
        )
        kw: dict[str, Any] = {"dtype": self.dtype}
        if load != "none":
            from transformers import BitsAndBytesConfig

            kw["quantization_config"] = (
                BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=False,
                    bnb_4bit_compute_dtype=self.dtype,
                )
                if load == "4bit"
                else BitsAndBytesConfig(load_in_8bit=True)
            )
            kw["device_map"] = {"": 0}
        elif cuda:
            kw["device_map"] = {"": 0}
        self.model = AutoModelForCausalLM.from_pretrained(self.path, **kw).eval()
        if load == "none" and not cuda:
            self.model.to(self.device)
        self.yes_ids, self.no_ids = self._label_ids(YES, "yes"), self._label_ids(NO, "no")
        self.meta = {
            "model_id": model_id,
            "snapshot": self.path.name,
            "load": load,
            "dtype": str(self.dtype),
            "yes_tokens": self.yes_ids,
            "no_tokens": self.no_ids,
        }

    def _label_ids(self, variants: Sequence[str], word: str) -> list[int]:
        ids = set()
        for v in variants:
            t = self.tok.encode(v, add_special_tokens=False)
            if t and self.tok.decode([t[0]]).strip().lower() == word:
                ids.add(t[0])
        if not ids:
            raise RuntimeError(f"{self.model_id}: no single token spells {word!r}")
        return sorted(ids)

    def render(self, messages: list[dict[str, str]]) -> str:
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def _batched(self, texts: Sequence[str], fn: Callable[[list[str]], list[Any]]) -> list[Any]:
        """Unique texts, longest first; the batch is halved after an out-of-memory error."""
        uniq = list(dict.fromkeys(texts))
        lens = [len(x) for x in self.tok(uniq, add_special_tokens=False)["input_ids"]]
        order = sorted(range(len(uniq)), key=lambda k: (-lens[k], k))
        out: dict[str, Any] = {}
        k, bs = 0, self.batch_size
        while k < len(order):
            chunk = [uniq[j] for j in order[k : k + bs]]
            oom = False
            try:
                res = fn(chunk)
            except self.torch.cuda.OutOfMemoryError:
                if bs == 1:
                    raise
                oom = True
            if oom:
                bs //= 2
                gc.collect()
                self.torch.cuda.empty_cache()
                continue
            out.update(zip(chunk, res, strict=True))
            k += len(chunk)
        return [out[t] for t in texts]

    def _encode(self, texts: list[str]) -> Any:
        return self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(
            self.model.device
        )

    def score(self, texts: Sequence[str]) -> list[tuple[float, float]]:
        """(log P(YES) - log P(NO), Yes/No mass) at the next position (`docs/method.md` §3)."""
        torch = self.torch

        def fn(chunk: list[str]) -> list[tuple[float, float]]:
            enc = self._encode(chunk)
            pos = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
            with torch.inference_mode():
                logits = self.model(**enc, position_ids=pos, logits_to_keep=1).logits[:, -1]
            logp = torch.log_softmax(logits.float(), dim=-1)
            ly = torch.logsumexp(logp[:, self.yes_ids], dim=-1)
            ln = torch.logsumexp(logp[:, self.no_ids], dim=-1)
            mass = torch.exp(torch.logaddexp(ly, ln))
            return list(zip((ly - ln).cpu().tolist(), mass.cpu().tolist(), strict=True))

        return self._batched(texts, fn)

    def generate_line(self, texts: Sequence[str], max_new_tokens: int) -> list[str]:
        """Greedy continuation, cut at the first line break."""
        torch, tok = self.torch, self.tok

        def fn(chunk: list[str]) -> list[str]:
            enc = self._encode(chunk)
            with torch.inference_mode():
                gen = self.model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    repetition_penalty=1.0,
                    pad_token_id=tok.pad_token_id,
                )
            new = gen[:, enc["input_ids"].shape[1] :]
            return [
                s.strip().split("\n")[0].strip()
                for s in tok.batch_decode(new, skip_special_tokens=True)
            ]

        return self._batched(texts, fn)

    def close(self) -> None:
        self.model = None
        gc.collect()
        if self.device == "cuda":
            self.torch.cuda.empty_cache()
        elif self.device == "mps":
            self.torch.mps.empty_cache()
