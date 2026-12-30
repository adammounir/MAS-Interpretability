"""Transformers backend: Yes/No log-odds, log-probability of a string, greedy one-line messages.

One model on the accelerator at a time. Snapshots are read from the local Hugging Face cache only.
"""

from __future__ import annotations

import gc
import json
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


def quantized_copy(model_id: str) -> Path | None:
    """4-bit copy written by `scripts/prepare_model.py` in $MASINTERP_4BIT, if there is one."""
    root = os.environ.get("MASINTERP_4BIT")
    path = Path(root) / model_id.replace("/", "--") if root else None
    return path if path and (path / "READY.json").exists() else None


class ChatFormat:
    """How a model's own chat template writes an assistant turn: what stands before the text
    (`lead`), which tokens the text gives there, and which token ends the turn (`end_id`).

    A tokenizer applied to the text alone can give other tokens than the same text inside the
    conversation (sentencepiece), and the end of a turn is not always the declared eos token.
    """

    def __init__(self, tok: Any) -> None:
        self.tok = tok
        user, probe = {"role": "user", "content": "Q"}, "Paris"
        self.start = self._text([user], True)
        full = self._text([user, {"role": "assistant", "content": probe}, user], False)
        if not full.startswith(self.start) or probe not in full:
            raise RuntimeError("the chat template does not extend its own generation prompt")
        self.lead = full[len(self.start) : full.index(probe, len(self.start))]
        if self.lead.strip() or self.lead not in ("", " ", "\n"):
            raise RuntimeError(f"unexpected text before the assistant's words: {self.lead!r}")
        if self.lead == "\n":  # part of the prompt; a space is part of the first word instead
            self.start += self.lead
        a, b = self.ids(self.start), self.ids(full)
        if b[: len(a)] != a:
            raise RuntimeError("the prompt is tokenized differently once the answer follows")
        n = next(k for k in range(1, 8) if tok.decode(b[len(a) : len(a) + k]).strip() == probe)
        self.end_id: int = b[len(a) + n]
        self.joint = False
        if self.continuation(probe) != b[len(a) : len(a) + n]:
            self.joint = True
            if self.continuation(probe) != b[len(a) : len(a) + n]:
                raise RuntimeError("cannot reproduce the tokens of an assistant turn")

    def _text(self, messages: list[dict[str, str]], prompt: bool) -> str:
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=prompt)

    def ids(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def render(self, messages: list[dict[str, str]]) -> str:
        return self._text(messages, True) + (self.lead if self.lead == "\n" else "")

    def join(self, prompt: str, text: str) -> str:
        """The prompt with the first words of the answer already written."""
        return prompt + (" " if self.lead == " " else "") + text

    def continuation(self, text: str) -> list[int]:
        if self.joint:
            return self.ids(self.start + text)[len(self.ids(self.start)) :]
        return self.ids(text)

    def label_ids(self, variants: Sequence[str], word: str) -> list[int]:
        """First tokens that spell `word`, at the start of a turn or anywhere else."""
        first = {t[0] for v in variants for t in (self.ids(v), self.continuation(v)) if t}
        out = sorted(t for t in first if self.tok.decode([t]).strip().lower() == word)
        if not out:
            raise RuntimeError(f"no single token spells {word!r}")
        return out


class HFBackend:
    """`load`: "4bit" (NF4, D-019), "8bit" or "none" (bf16 / fp16)."""

    def __init__(self, model_id: str, load: str = "none", batch_size: int = 16) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch, self.model_id, self.batch_size = torch, model_id, batch_size
        cuda = torch.cuda.is_available()
        self.device = "cuda" if cuda else "mps" if torch.backends.mps.is_available() else "cpu"
        copy = quantized_copy(model_id) if load == "4bit" else None
        self.path = copy or local_snapshot(model_id)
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
        self.chat = ChatFormat(self.tok)
        kw: dict[str, Any] = {"dtype": self.dtype}
        if copy:  # its config.json holds the quantization settings
            kw["device_map"] = {"": 0}
        elif load != "none":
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
        self.yes_ids, self.no_ids = self.chat.label_ids(YES, "yes"), self.chat.label_ids(NO, "no")
        declared = self.model.generation_config.eos_token_id
        declared = declared if isinstance(declared, list) else [declared]
        self.stop_ids = sorted(
            {t for t in (*declared, self.tok.eos_token_id, self.chat.end_id) if t is not None}
        )
        self.meta = {
            "model_id": model_id,
            "snapshot": json.loads((copy / "READY.json").read_text())["snapshot"]
            if copy
            else self.path.name,
            "quantized_copy": bool(copy),
            "load": load,
            "dtype": str(self.dtype),
            "yes_tokens": self.yes_ids,
            "no_tokens": self.no_ids,
            "end_token": self.chat.end_id,
            "stop_tokens": self.stop_ids,
            "answer_lead": self.chat.lead,
            "joint_tokens": self.chat.joint,
        }

    def render(self, messages: list[dict[str, str]]) -> str:
        return self.chat.render(messages)

    def join(self, prompt: str, text: str) -> str:
        return self.chat.join(prompt, text)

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
        return self.chat.ids(text)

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
            tgt = [self.chat.continuation(c) + [self.chat.end_id] for _, c in chunk]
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
        greedy = {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}
        return self._lines(texts, max_new_tokens, greedy)

    def sample_line(
        self, texts: Sequence[str], max_new_tokens: int, temperature: float, seed: int
    ) -> list[tuple[str, bool]]:
        """One draw per distinct prompt from the model's distribution at this temperature. The
        generator of torch is seeded here, because `generate` takes no generator of its own."""
        self.torch.manual_seed(seed)
        drawn = {"do_sample": True, "temperature": temperature, "top_p": 1.0, "top_k": 0}
        return self._lines(texts, max_new_tokens, drawn)

    def _lines(
        self, texts: Sequence[str], max_new_tokens: int, how: dict[str, Any]
    ) -> list[tuple[str, bool]]:
        torch, tok = self.torch, self.tok

        def fn(chunk: list[str]) -> list[tuple[str, bool]]:
            enc = self._pad([self._ids(t) for t in chunk])
            del enc["position_ids"]  # generate() derives them from the mask
            with torch.inference_mode():
                gen = self.model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    **how,
                    repetition_penalty=1.0,
                    eos_token_id=self.stop_ids,
                    pad_token_id=tok.pad_token_id,
                )
            res = []
            for row in gen[:, enc["input_ids"].shape[1] :].tolist():
                text = tok.decode(row, skip_special_tokens=True).strip()
                ended = any(t in (*self.stop_ids, tok.pad_token_id) for t in row)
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
