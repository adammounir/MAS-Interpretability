"""Transformers backend: Yes/No log-odds, log-probability of a string, greedy one-line messages.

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

    def _batched(
        self, items: Sequence[Any], length: Callable[[Any], int], fn: Callable[[list[Any]], list]
    ) -> list[Any]:
        """Unique items, longest first; the batch is halved after an out-of-memory error."""
        uniq = list(dict.fromkeys(items))
        lens = [length(x) for x in uniq]
        order = sorted(range(len(uniq)), key=lambda k: (-lens[k], k))
        out: dict[Any, Any] = {}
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
        return [out[t] for t in items]

    def _ids(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def _pad(self, seqs: list[list[int]]) -> dict[str, Any]:
        """Left padding, with position ids that start at 0 on the first real token."""
        torch, n = self.torch, max(map(len, seqs))
        ids = torch.full((len(seqs), n), self.tok.pad_token_id)
        mask = torch.zeros((len(seqs), n), dtype=torch.long)
        for r, x in enumerate(seqs):
            ids[r, n - len(x) :] = torch.tensor(x)
            mask[r, n - len(x) :] = 1
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        dev = self.model.device
        return {
            "input_ids": ids.to(dev),
            "attention_mask": mask.to(dev),
            "position_ids": pos.to(dev),
        }

    def score(self, texts: Sequence[str]) -> list[tuple[float, float]]:
        """(log P(YES) - log P(NO), Yes/No mass) at the next position (`docs/method.md` §3)."""
        torch = self.torch

        def fn(chunk: list[str]) -> list[tuple[float, float]]:
            with torch.inference_mode():
                enc = self._pad([self._ids(t) for t in chunk])
                logits = self.model(**enc, logits_to_keep=1).logits[:, -1]
            logp = torch.log_softmax(logits.float(), dim=-1)
            ly = torch.logsumexp(logp[:, self.yes_ids], dim=-1)
            ln = torch.logsumexp(logp[:, self.no_ids], dim=-1)
            mass = torch.exp(torch.logaddexp(ly, ln))
            return list(zip((ly - ln).cpu().tolist(), mass.cpu().tolist(), strict=True))

        return self._batched(texts, lambda t: len(self._ids(t)), fn)

    def logprob(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        """Summed log P(continuation + end-of-turn | prompt). The two parts are tokenized apart, so
        the prompt tokens are the same whatever the continuation."""
        torch = self.torch

        def fn(chunk: list[tuple[str, str]]) -> list[float]:
            tgt = [self._ids(c) + [self.tok.eos_token_id] for _, c in chunk]
            full = [self._ids(p) + t for (p, _), t in zip(chunk, tgt, strict=True)]
            keep = max(map(len, tgt)) + 1
            with torch.inference_mode():
                logits = self.model(**self._pad(full), logits_to_keep=keep).logits
            out = []
            for row, t in zip(logits, tgt, strict=True):
                lp = torch.log_softmax(row[-len(t) - 1 : -1].float(), dim=-1)
                idx = torch.tensor(t, device=lp.device)[:, None]
                out.append(float(lp.gather(1, idx).sum()))
            return out

        return self._batched(pairs, lambda x: len(self._ids(x[0])) + len(self._ids(x[1])), fn)

    def generate_line(self, texts: Sequence[str], max_new_tokens: int) -> list[tuple[str, bool]]:
        """Greedy continuation cut at the first line break, and whether the token limit cut it."""
        torch, tok = self.torch, self.tok

        def fn(chunk: list[str]) -> list[tuple[str, bool]]:
            enc = self._pad([self._ids(t) for t in chunk])
            del enc["position_ids"]  # generate() derives them from the mask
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
            res = []
            for row in gen[:, enc["input_ids"].shape[1] :].tolist():
                text = tok.decode(row, skip_special_tokens=True).strip()
                ended = any(t in (tok.eos_token_id, tok.pad_token_id) for t in row)
                res.append((text.split("\n")[0].strip(), not ended and "\n" not in text))
            return res

        return self._batched(texts, lambda t: len(self._ids(t)), fn)

    def close(self) -> None:
        self.model = None
        gc.collect()
        if self.device == "cuda":
            self.torch.cuda.empty_cache()
        elif self.device == "mps":
            self.torch.mps.empty_cache()
