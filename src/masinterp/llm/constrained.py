"""Readings needed by constrained outputs (P-018, P-019): the probability of each option at a point
of the answer, and the log-probability of a text that follows what is already written."""

from __future__ import annotations

from collections.abc import Sequence

from masinterp.llm.hf import HFBackend


def common_prefix(seqs: Sequence[Sequence[int]]) -> int:
    n = 0
    for column in zip(*seqs, strict=False):
        if len(set(column)) > 1:
            break
        n += 1
    return n


class ConstrainedBackend(HFBackend):
    def branch(self, start: str, options: Sequence[str]) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Tokens up to the point where the options part, and the next token of each option. The
        whole text is tokenized for each option, so a token never spans the start and the option
        in a way that the model would not see."""
        seqs = [self._ids(start + o) for o in options]
        n = common_prefix(seqs)
        nxt = tuple(s[n] if n < len(s) else -1 for s in seqs)
        if len(set(nxt)) < len(options) or -1 in nxt:
            raise RuntimeError(f"the options {options!r} are not told apart by one token")
        return tuple(seqs[0][:n]), nxt

    def choose(self, starts: Sequence[str], options: Sequence[str]) -> list[list[float]]:
        torch = self.torch
        table = {s: self.branch(s, options) for s in dict.fromkeys(starts)}

        def fn(chunk: list) -> list[list[float]]:
            with torch.inference_mode():
                enc = self._pad([list(ids) for ids, _ in chunk])
                logits = self.model(**enc, logits_to_keep=1).logits[:, -1].float()
            idx = torch.tensor([nxt for _, nxt in chunk], device=logits.device)
            return torch.softmax(logits.gather(1, idx), dim=-1).cpu().tolist()

        return self._batched([table[s] for s in starts], lambda x: len(x[0]), fn)

    def logprob_after(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        """Sum of log P over the tokens of `start + text` that come after those of `start`."""
        torch = self.torch
        table = {}
        for start, text in dict.fromkeys(pairs):
            a, b = self._ids(start), self._ids(start + text)
            n = common_prefix([a, b])
            if n < len(a) - 1:
                raise RuntimeError("the text changes the tokens of what comes before it")
            table[start, text] = (tuple(b), len(b) - n)

        def fn(chunk: list) -> list[float]:
            keep = max(n for _, n in chunk) + 1
            with torch.inference_mode():
                logits = self.model(
                    **self._pad([list(b) for b, _ in chunk]), logits_to_keep=keep
                ).logits
            out = []
            for row, (b, n) in zip(logits, chunk, strict=True):
                if n == 0:
                    out.append(0.0)
                    continue
                lp = torch.log_softmax(row[-n - 1 : -1].float(), dim=-1)
                idx = torch.tensor(b[-n:], device=lp.device)[:, None]
                out.append(float(lp.gather(1, idx).sum()))
            return out

        return self._batched([table[p] for p in pairs], lambda x: len(x[0]), fn)
