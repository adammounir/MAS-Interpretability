"""P-018: Algorithm 1 of the first plan. Influence of every unit of a debate without playing it
again (docs/method.md §7.3), next to the frozen deletion, the single-model fit and an LLM judge.

    direct effect  b_x      linear fit of v on random subsets of the units read by the final agents
    local share    a_x->w   the same fit on log P(w | input of its writer), turned into a share:
                            (1 - P(w | nothing) / P(w | everything)) * b_x+ / sum of the b+
    composed       T(x) = b_x + sum over w fed by x of a_x->w T(w), backward from the last round

The fit is least squares with a small ridge instead of the lasso of ContextCite: there are at most
13 units and more subsets than units, and a lasso would need a new dependency.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from masinterp.fever import (
    AGENTS,
    ARMS,
    HOLDERS,
    LABELS,
    LAST,
    REASON,
    SPLIT,
    UNITS,
    Claim,
    Debates,
    Speaker,
    build_input,
    decide,
    evidence_unit,
    input_units,
    message_line,
    message_units,
    note_seconds,
    read_rows,
    save_rows,
)
from masinterp.seeds import derive_seed

BASE = ARMS[0].name
RIDGE = 1e-3


def masks(n_units: int, n_random: int, seed: int) -> np.ndarray:
    """Kept units: all, none, all but one, then random halves (each unit kept with probability 1/2).
    With few units every subset is used once."""
    if 2**n_units <= n_random:
        k = np.arange(2**n_units)[::-1]
        return ((k[:, None] >> np.arange(n_units)) & 1).astype(bool)
    fixed = np.vstack([np.ones(n_units, bool), np.zeros(n_units, bool),
                       ~np.eye(n_units, dtype=bool)])  # fmt: skip
    rng = np.random.default_rng(seed)
    return np.vstack([fixed, rng.random((n_random, n_units)) < 0.5])


def fit(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Weights of the units in y ~ c + sum of the weights of the units kept."""
    a = np.column_stack([np.ones(len(x)), x.astype(float)])
    reg = RIDGE * np.eye(a.shape[1])
    reg[0, 0] = 0
    return np.linalg.solve(a.T @ a + reg, a.T @ y)[1:]


def shares(x: np.ndarray, logp: np.ndarray) -> np.ndarray:
    """Local shares, between 0 and 1, of total at most 1."""
    full, none = logp[x.all(1)][0], logp[~x.any(1)][0]
    w = np.maximum(fit(x, logp), 0)
    return (1 - np.exp(min(none - full, 0.0))) * w / w.sum() if w.sum() > 0 else w


def compose(
    direct: Mapping[str, float], local: Mapping[str, Mapping[str, float]]
) -> dict[str, float]:
    """`local[w][x]`: share of unit w that comes from x. Backward: round 1, round 0, evidence."""
    total: dict[str, float] = {}
    for u in (*message_units(1), *message_units(0), *map(evidence_unit, HOLDERS)):
        total[u] = direct.get(u, 0.0) + sum(
            share[u] * total[w] for w, share in local.items() if u in share
        )
    return total


# ---------------------------------------------------------------- readings


def _seed(seed: int, qid: str, i: int, t: int) -> int:
    return derive_seed(seed, "subsets", qid, i, t)


def read_again(
    claims: Sequence[Claim], debates: Debates, backend_of: Callable[[int], Speaker], folder: Path,
    n_random: int, seed: int, log: Callable[[str], None] = print,
) -> None:  # fmt: skip
    """All re-readings of the split debate, one file per agent and round. Rows: the subset kept and
    what is read: `p` (three labels), and for the messages also log P(reason)."""
    folder.mkdir(parents=True, exist_ok=True)
    for i in AGENTS:
        for t in range(LAST + 1):
            path, units = folder / f"r{t}.a{i}.jsonl", input_units(i, t)
            if path.exists() or not units:
                continue
            backend, prompts, keys = backend_of(i), [], []
            for k, c in enumerate(claims):
                for m in masks(len(units), n_random, _seed(seed, c.qid, i, t)):
                    hidden = frozenset(u for u, keep in zip(units, m, strict=True) if not keep)
                    prompts.append(backend.render(
                        build_input(c, SPLIT[i - 1], i, debates[BASE][k][:t], "all", hidden)
                    ))  # fmt: skip
                    keys.append((k, [int(b) for b in m]))
            t0 = time.time()
            read = backend.choose([backend.join(x, "") for x in prompts], LABELS)
            rows = [{"k": k, "qid": claims[k].qid, "kept": m, "p": list(p)}
                    for (k, m), p in zip(keys, read, strict=True)]  # fmt: skip
            if t < LAST:
                said = [debates[BASE][k][t][i] for k, _ in keys]
                starts = [backend.join(x, LABELS[o.label] + REASON)
                          for x, o in zip(prompts, said, strict=True)]  # fmt: skip
                pairs = [(x, f" {o.reason}") for x, o in zip(starts, said, strict=True)]
                for row, lp in zip(rows, backend.logprob_after(pairs), strict=True):
                    row["logp_reason"] = lp
            save_rows(path, rows)
            note_seconds(folder, path.stem, time.time() - t0)
            log(f"re-readings of agent {i}, round {t}: {len(rows)}")


JUDGE_ASK = (
    "Element: {unit}\nDid this element have an important influence on the final decision, directly "
    "or through what the other agents then wrote? Answer Yes or No."
)


def unit_text(unit: str, claim: Claim, rounds: Sequence[Mapping[int, Any]]) -> str:
    who, where, what = unit.split(".")
    i = int(who[1:])
    if where == "pi":
        return f"the private evidence of agent {i}: {claim.evidence[SPLIT[i - 1][0]]}"
    t = int(where[1:])
    o = rounds[t][i]
    if what == "j0":
        return f"the reason of agent {i} in round {t + 1}: {o.reason}"
    return f"the answer of agent {i} in round {t + 1}: {LABELS[o.label]}, confidence {o.confidence}"


def judge(
    claims: Sequence[Claim], debates: Debates, backend: Any, path: Path,
) -> None:  # fmt: skip
    """An LLM reads the whole debate and is asked about each unit: log-odds of Yes."""
    if path.exists():
        return
    prompts, keys = [], []
    for k, c in enumerate(claims):
        rounds = debates[BASE][k]
        lines = [message_line(f"agent {i}", t, rounds[t][i], True, True)
                 for t in range(LAST + 1) for i in AGENTS]  # fmt: skip
        text = "\n".join([
            "Three agents checked a claim over three rounds. Each read all earlier messages.",
            f"Claim: {c.claim}",
            *(f"Private evidence of agent {i}: {c.evidence[SPLIT[i - 1][0]]}" for i in HOLDERS),
            "Agent 3 had no evidence.", "Messages:", *lines,
            f"Final decision: {LABELS[decide(rounds[LAST])]}",
        ])  # fmt: skip
        for u in UNITS:
            ask = JUDGE_ASK.format(unit=unit_text(u, c, rounds))
            prompts.append(backend.render([{"role": "user", "content": f"{text}\n\n{ask}"}]))
            keys.append((k, u))
    save_rows(path, ({"k": k, "unit": u, "score": s} for (k, u), (s, _) in
                     zip(keys, backend.score(prompts), strict=True)))  # fmt: skip


# ---------------------------------------------------------------- scores


def scores(
    debates: Debates, folder: Path, n: int, logit: bool = False
) -> list[dict[str, dict[str, float]]]:  # fmt: skip
    """Per claim, for every unit: `te` (re-run deletion), `frozen` (frozen deletion), `fit` (direct
    effects of the linear fit), `composed` and `judge`. Scale: probability, or log-odds."""

    def f(p: np.ndarray) -> np.ndarray:
        if not logit:
            return p
        q = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(q) - np.log1p(-q)

    read: dict[tuple[int, int], dict[int, list[dict[str, Any]]]] = {}
    for i in AGENTS:
        for t in range(LAST + 1):
            if input_units(i, t):
                by: dict[int, list[dict[str, Any]]] = {k: [] for k in range(n)}
                for r in read_rows(folder / f"r{t}.a{i}.jsonl"):
                    by[r["k"]].append(r)
                read[i, t] = by
    judged: list[dict[str, float]] = [{} for _ in range(n)]
    for r in read_rows(folder / "judge.jsonl"):
        judged[r["k"]][r["unit"]] = r["score"]
    out = []
    for k in range(n):
        final = debates[BASE][k][LAST]
        y = decide(final)
        v = float(np.mean([f(np.array(o.p[y])) for o in final.values()]))
        frozen, direct = dict.fromkeys(UNITS, 0.0), dict.fromkeys(UNITS, 0.0)
        local: dict[str, dict[str, float]] = {}
        for (i, t), by in read.items():
            units = input_units(i, t)
            x = np.array([r["kept"] for r in by[k]], bool)
            if t == LAST:
                val = f(np.array([r["p"][y] for r in by[k]]))
                w = fit(x, val)
                full = val[x.all(1)][0]
                for j, u in enumerate(units):
                    one_out = val[(~x[:, j]) & (x.sum(1) == len(units) - 1)][0]
                    frozen[u] += (full - one_out) / len(AGENTS)
                    direct[u] += w[j] / len(AGENTS)
            else:
                said = debates[BASE][k][t][i].label
                lp = np.log(np.clip([r["p"][said] for r in by[k]], 1e-9, 1))
                local[f"a{i}.r{t}.answer"] = dict(zip(units, shares(x, lp), strict=True))
                lp = np.array([r["logp_reason"] for r in by[k]])
                local[f"a{i}.r{t}.j0"] = dict(zip(units, shares(x, lp), strict=True))
        te = dict(frozen)  # units of round 1: nothing is written after them
        for name in debates:
            if name.startswith(f"{BASE}-"):
                again = debates[name][k][LAST]
                te[name[len(BASE) + 1 :]] = v - float(
                    np.mean([f(np.array(o.p[y])) for o in again.values()])
                )
        out.append({"te": te, "frozen": frozen, "fit": direct,
                    "composed": compose(direct, local), "judge": judged[k]})  # fmt: skip
    return out
