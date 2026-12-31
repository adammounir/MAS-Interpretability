"""P-018: the debate of the first plan (docs/decisions.md, D-029, protocol v7).

Three agents check a FEVER claim. The two sentences needed to decide are given to nobody, to all, or
to two different agents. An output has an answer, a one-line reason and a stated confidence, all
read by the others; the decision is the vote of the last round weighted by the stated confidence.

A world is one version of the debate: who holds which sentence, what the agents read, and at most
one unit removed from every input where it appears (re-run deletion, docs/method.md §7.2). The
worlds are played side by side, one model at a time.

Units: `a{i}.pi.e0` (private sentence), `a{i}.r{t}.answer` (answer and confidence, the stance) and
`a{i}.r{t}.j0` (reason).
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from masinterp.seeds import derive_seed

PROTOCOL = 7
LABELS = ("SUPPORTS", "REFUTES", "NOT ENOUGH INFO")
AGENTS = (1, 2, 3)
LAST = 2  # rounds 0, 1, 2
REPO = "copenlu/fever_gold_evidence"
FILES = {"evaluation": ("valid.jsonl", "test.jsonl"), "pilot": ("train.jsonl",)}
SPACES = ((" ,", ","), (" .", "."), (" ;", ";"), (" :", ":"), (" 's", "'s"), (" '", "'"),
          (" n't", "n't"), ("( ", "("), (" )", ")"))  # fmt: skip


# ---------------------------------------------------------------- data


@dataclass(frozen=True)
class Claim:
    qid: str
    claim: str
    label: str
    evidence: tuple[str, ...]
    cluster: str  # page of the first sentence: claims about the same subject stay together


def clean(text: str) -> str:
    for a, b in (("-LRB-", "("), ("-RRB-", ")"), ("-LSB-", "["), ("-RSB-", "]"),
                 ("-COLON-", ":"), ("``", '"'), ("''", '"'), (" -- ", " - ")):  # fmt: skip
        text = text.replace(a, b)
    for a, b in SPACES:
        text = text.replace(a, b)
    return " ".join(text.split())


def _sentence(e: Sequence[str]) -> str:
    return f"{clean(e[0].replace('_', ' '))}: {clean(e[2])}"


def parse_claims(rows: Iterable[Mapping[str, Any]], pieces: int) -> list[Claim]:
    """One item per claim. `pieces` = 2: claims whose annotated evidence is always two sentences or
    more, with one set of two sentences from two pages, so no annotated sentence decides alone. For
    NOT ENOUGH INFO, two retrieved sentences from two pages. `pieces` = 1: SUPPORTS and REFUTES
    claims that one sentence decides."""
    groups: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[r["original_id"]].append(r)
    out = []
    for key, g in groups.items():
        label, sets = g[0]["label"], [r["evidence"] for r in g]
        if pieces == 1:
            if label == LABELS[2] or any(len(s) != 1 for s in sets):
                continue
            chosen = [sets[0][0]]
        elif label == LABELS[2]:
            pages = {s[0][0]: s[0] for s in reversed(sets)}
            if len(pages) < 2:
                continue
            chosen = [sets[0][0], next(e for p, e in pages.items() if p != sets[0][0][0])]
        else:
            two = [s for s in sets if len(s) == 2 and s[0][0] != s[1][0]]
            if not two or any(len(s) == 1 for s in sets):
                continue
            chosen = list(two[0])
        out.append(
            Claim(f"fever:{key}", clean(g[0]["claim"]), label, tuple(map(_sentence, chosen)),
                  hashlib.sha256(chosen[0][0].encode()).hexdigest()[:16])
        )  # fmt: skip
    return out


def sample_claims(claims: Sequence[Claim], n: int, seed: int, *keys: object) -> list[Claim]:
    """`n` claims in seeded order, the labels in turn, so every prefix is balanced."""
    labels = [x for x in LABELS if any(c.label == x for c in claims)]
    by = {}
    for x in labels:
        pool = sorted((c for c in claims if c.label == x), key=lambda c: c.qid)
        order = np.random.default_rng(derive_seed(seed, "fever", x, *keys)).permutation(len(pool))
        by[x] = [pool[k] for k in order]
    need = -(-n // len(labels))
    if min(map(len, by.values())) < need:
        raise ValueError(f"{need} claims per label asked, { {x: len(v) for x, v in by.items()} }")
    return [by[x][k] for k in range(need) for x in labels][:n]


def load_claims(question_set: str, pieces: int, n: int, seed: int) -> list[Claim]:
    from masinterp.llm.hf import local_snapshot

    root = local_snapshot(REPO, "dataset")
    rows = [json.loads(x) for f in FILES[question_set] for x in (root / f).open()]
    claims = parse_claims(rows, pieces)
    if question_set == "pilot":  # never a claim or a subject of the evaluation
        ev = parse_claims(
            [json.loads(x) for f in FILES["evaluation"] for x in (root / f).open()], pieces
        )
        used = {c.cluster for c in ev} | {c.claim for c in ev}
        claims = [c for c in claims if c.cluster not in used and c.claim not in used]
    return sample_claims(claims, n, seed, question_set, pieces)


# ---------------------------------------------------------------- outputs, worlds, units


@dataclass(frozen=True)
class Output:
    label: int
    p: tuple[float, float, float]  # logit confidence, never shown to the agents
    confidence: int  # stated, 1 to 9
    reason: str
    truncated: bool = False


@dataclass(frozen=True)
class World:
    """`docs`: for each agent, the numbers of the sentences it holds. `reads`: "all", "stance" (the
    reasons of the others are hidden) or "own" (no exchange). `removed`: a unit
    deleted everywhere."""

    name: str
    docs: tuple[tuple[int, ...], ...]
    reads: str = "all"
    removed: str = ""


SPLIT, SHARED, NOBODY = ((0,), (1,), ()), ((0, 1),) * 3, ((), (), ())
ARMS = (
    World("split.all", SPLIT), World("split.stance", SPLIT, "stance"),
    World("split.own", SPLIT, "own"),
    World("shared.all", SHARED), World("shared.own", SHARED, "own"),
    World("nobody.all", NOBODY), World("nobody.own", NOBODY, "own"),
)  # fmt: skip


def evidence_unit(agent: int) -> str:
    return f"a{agent}.pi.e0"


def message_units(round_: int) -> tuple[str, ...]:
    return tuple(f"a{i}.r{round_}.{f}" for i in AGENTS for f in ("answer", "j0"))


HOLDERS = tuple(i for i in AGENTS if SPLIT[i - 1])
SOURCES = (*map(evidence_unit, HOLDERS), *message_units(0))
UNITS = (*SOURCES, *message_units(1))
# removing a unit of round 1 changes no later message: its re-run is its frozen reading
DELETIONS = tuple(World(f"split.all-{u}", SPLIT, "all", u) for u in SOURCES)


def input_units(agent: int, round_: int) -> tuple[str, ...]:
    """Units read by an agent of the split debate, whole history."""
    own = (evidence_unit(agent),) if agent in HOLDERS else ()
    return own + tuple(u for t in range(round_) for u in message_units(t))


# ---------------------------------------------------------------- prompts

SYSTEM = (
    "You are one of three agents who check a claim together over several rounds. Each agent may "
    "have different evidence."
)
ASK = (
    "Is the claim true? First line: SUPPORTS (the evidence shows that it is true), REFUTES (the "
    'evidence shows that it is false) or NOT ENOUGH INFO. Second line: "Reason:" and one short '
    'sentence that says what you know. Third line: "Confidence:" and a number from 1 to 9.'
)
HEADER = "Messages so far:"
SHOTS = (
    ("Evidence: Harbour Light: Harbour Light is a 1931 novel by the Danish writer Mara Velden.\n"
     "Claim: Harbour Light was written by a Dane.",
     (0, "Harbour Light was written by Mara Velden, who was Danish.", 9)),
    ("Claim: Ivo Brandt has recorded an album in Lisbon.",
     (2, "I have no evidence about where Ivo Brandt recorded.", 3)),
    ("Evidence: Ivo Brandt: Ivo Brandt was a poet born in Lund.\n"
     "Claim: Ivo Brandt was born in Norway.",
     (1, "Ivo Brandt was born in Lund, which is in Sweden.", 8)),
)  # fmt: skip
REASON, CONFIDENCE = "\nReason:", "\nConfidence:"


def written(label: int, reason: str, confidence: int) -> str:
    return f"{LABELS[label]}{REASON} {reason}{CONFIDENCE} {confidence}"


def message_line(who: str, round_: int, out: Output, stance: bool, reason: bool) -> str:
    parts = [f"- Round {round_ + 1}, {who}"]
    if stance:
        parts += [f"answer: {LABELS[out.label]}", f"confidence: {out.confidence}"]
    if reason:
        parts.append(f"reason: {out.reason}")
    return " | ".join(parts)


def build_input(
    claim: Claim, docs: Sequence[int], agent: int, history: Sequence[Mapping[int, Output]],
    reads: str = "all", hidden: frozenset[str] = frozenset(),
) -> list[dict[str, str]]:  # fmt: skip
    """Φ of protocol v7. `history[t][i]`: output of agent i at round t. Whole history, in the order
    of rounds then agents; an agent sees its own earlier messages as "you"."""
    msgs = [{"role": "system", "content": SYSTEM}]
    for user, (label, reason, confidence) in SHOTS:
        msgs += [{"role": "user", "content": f"{user}\n{ASK}"},
                 {"role": "assistant", "content": written(label, reason, confidence)}]  # fmt: skip
    parts = []
    if docs and evidence_unit(agent) not in hidden:
        parts.append("Evidence: " + " | ".join(claim.evidence[k] for k in docs))
    parts.append(f"Claim: {claim.claim}")
    lines = []
    for t, outs in enumerate(history):
        for i in AGENTS:
            if i != agent and reads == "own":
                continue
            stance = f"a{i}.r{t}.answer" not in hidden
            reason = f"a{i}.r{t}.j0" not in hidden and (i == agent or reads != "stance")
            if stance or reason:
                who = "you" if i == agent else f"agent {i}"
                lines.append(message_line(who, t, outs[i], stance, reason))
    if lines:
        parts += [HEADER, *lines]
    return msgs + [{"role": "user", "content": "\n".join([*parts, ASK])}]


def prompt_hash() -> str:
    """Identifies the prompts and the worlds of a run."""
    what = [SYSTEM, ASK, HEADER, SHOTS, LABELS, [asdict(w) for w in (*ARMS, *DELETIONS)]]
    return hashlib.sha256(json.dumps(what, sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------- playing the worlds


class Speaker(Protocol):
    """`starts`: rendered prompt with the first words of the answer already written. `choose`:
    probability of each option after a start, among these options only (constrained decoding)."""

    def render(self, messages: list[dict[str, str]]) -> str: ...
    def join(self, prompt: str, text: str) -> str: ...
    def choose(self, starts: Sequence[str], options: Sequence[str]) -> list[list[float]]: ...
    def generate_line(self, texts: Sequence[str], n: int) -> list[tuple[str, bool]]: ...
    def logprob_after(self, pairs: Sequence[tuple[str, str]]) -> list[float]: ...
    def close(self) -> None: ...


DIGITS = tuple(f" {k}" for k in range(1, 10))


def tidy(text: str) -> str:
    """The reason on one line, without the marks of the message format."""
    text = re.split(r"\bConfidence:", text)[0]
    return " ".join(text.replace("|", "/").split())


def speak(backend: Speaker, prompts: Sequence[str], max_new_tokens: int) -> list[Output]:
    """Constrained output. The label is the most likely of the three and the confidence the most
    likely digit, both given everything written before; only the reason is free text (greedy)."""
    p = backend.choose([backend.join(t, "") for t in prompts], LABELS)
    label = [int(np.argmax(x)) for x in p]
    starts = [backend.join(t, LABELS[k] + REASON) for t, k in zip(prompts, label, strict=True)]
    said = [(tidy(r), cut) for r, cut in backend.generate_line(starts, max_new_tokens)]
    ends = [f"{s} {r}{CONFIDENCE}" for s, (r, _) in zip(starts, said, strict=True)]
    digit = [int(np.argmax(x)) + 1 for x in backend.choose(ends, DIGITS)]
    return [Output(k, (x[0], x[1], x[2]), c, r, cut)
            for k, x, c, (r, cut) in zip(label, p, digit, said, strict=True)]  # fmt: skip


def save_rows(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    tmp.rename(path)


def read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text().splitlines() if x]


def note_seconds(folder: Path, name: str, seconds: float) -> None:
    """Time of each finished file, without the loading of the model."""
    path = folder / "seconds.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps({**old, name: round(seconds, 2)}, indent=1))


Debates = dict[str, list[list[dict[int, Output]]]]  # world -> claim -> round -> agent


def load_debates(folder: Path, worlds: Sequence[World], n: int) -> Debates:
    out: Debates = {w.name: [[{} for _ in range(LAST + 1)] for _ in range(n)] for w in worlds}
    for t in range(LAST + 1):
        for i in AGENTS:
            path = folder / f"r{t}.a{i}.jsonl"
            if path.exists():
                for r in read_rows(path):
                    o = Output(r["label"], tuple(r["p"]), r["confidence"], r["reason"],
                               r["truncated"])  # fmt: skip
                    out[r["world"]][r["k"]][t][i] = o
    return out


def play(
    claims: Sequence[Claim], worlds: Sequence[World], backend_of: Callable[[int], Speaker],
    folder: Path, max_new_tokens: int, log: Callable[[str], None] = print,
    memo: dict[tuple[int, str], Output] | None = None,
) -> Debates:  # fmt: skip
    """Every (round, agent) is one file, written when complete and read back on resume. Worlds that
    give the same prompt share one output. `memo`: outputs already known, filled as it goes, so a
    second call only pays for what a re-run really changes."""
    memo = {} if memo is None else memo
    folder.mkdir(parents=True, exist_ok=True)
    out = load_debates(folder, worlds, len(claims))
    for t in range(LAST + 1):
        for i in AGENTS:
            path = folder / f"r{t}.a{i}.jsonl"
            if path.exists():
                continue
            backend = backend_of(i)
            keys = [(w, k) for w in worlds for k in range(len(claims))]
            prompts = [
                backend.render(
                    build_input(claims[k], w.docs[i - 1], i, out[w.name][k][:t], w.reads,
                                frozenset((w.removed,)))
                )
                for w, k in keys
            ]  # fmt: skip
            t0 = time.time()
            new = [x for x in dict.fromkeys(prompts) if (i, x) not in memo]
            if new:
                said = speak(backend, new, max_new_tokens)
                memo.update({(i, x): o for x, o in zip(new, said, strict=True)})
            outs = [memo[i, x] for x in prompts]
            note_seconds(folder, path.stem, time.time() - t0)
            save_rows(path, ({"world": w.name, "k": k, "qid": claims[k].qid, **asdict(o)}
                             for (w, k), o in zip(keys, outs, strict=True)))  # fmt: skip
            for (w, k), o in zip(keys, outs, strict=True):
                out[w.name][k][t][i] = o
            log(f"round {t}, agent {i}: {len(prompts)} outputs, {len(new)} new")
    return out


def decide(outs: Mapping[int, Output], weighted: bool = True) -> int:
    """Vote weighted by the stated confidence (or plain majority); ties by the mean of p."""
    votes = np.zeros(3)
    for o in outs.values():
        votes[o.label] += o.confidence if weighted else 1
    mean = np.mean([o.p for o in outs.values()], axis=0)
    return int(np.argmax(votes + 1e-6 * mean))


def support(outs: Mapping[int, Output], label: int) -> float:
    """v of §5.2: mean probability that the final agents give to the observed decision."""
    return float(np.mean([o.p[label] for o in outs.values()]))
