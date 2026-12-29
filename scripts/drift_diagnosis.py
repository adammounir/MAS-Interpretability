"""Diagnosis of the no-exchange drift (W1, docs/plans/phase1_completion.md); protocol-v3 proposal.

Under the no-exchange schedule (self-loops only, docs/method.md §4.1), every agent sees only its own
previous answer, yet the majority-vote accuracy drops from round 0 to round 2 in every finished run.
This script reads the finished phase-1 runs (notebook `debate_phase1_cluster.ipynb`, read-only) and
writes `tables/*.csv`, `metrics.json` and `summary.md` to a NEW folder (default
`results/analysis/drift/`); it refuses to write into an existing folder.

Quantities (agent i, question q, round t, offset b_i applied in the run; docs/method.md §3, D-012):
    l_i^t(q)   raw log-odds log P(YES) - log P(NO), stored before the offset
    a_i^t(q)   answer: Yes iff l_i^t(q) - b_i > 0
    flip       a_i^t != a_i^s; Yes->No / No->Yes; right->wrong / wrong->right (gold answer)
    shift      l_i^t - l_i^0 (mean, median); scale-free size |l_i^t - l_i^0| / s_i, s_i = SD_q l_i^0
    AUROC      of l_i^t for the gold answer (does l still rank Yes-questions above No-questions?)
    mass       Yes/No mass m_i^t (docs/method.md §3)
Causal estimates of the effect of the shown own previous answer ("Yes" vs "No") on l_i^1:
    paired     two runs that differ only in CALIBRATION (none vs median) have identical round-0
               log-odds; on the questions where the shown round-0 answer differs, the round-1
               no-exchange prompts differ only by that word: d(q) = l^1(shown Yes) - l^1(shown No).
    RDD        in one run, local-linear jump of l^1 at l^0 - b = 0 (bandwidth 3, separate slopes).
Peer response at round 1 (descriptive): for each schedule where agent i reads >= 1 peer,
    D(q, s) = l_i^1(s, q) - l_i^1(no exchange, q), regressed on (#Yes shown, #No shown) with
    question fixed effects; the round-0 answers are shared by all schedules, so within a question
    only the shown peers change.
Intervals: percentile bootstrap over questions, 2000 draws, seed derive_seed(0, "drift", run, key).

The module also holds the protocol-v3 prompt variants (`build_messages_v3`, same signature as the
notebook's `build_messages` plus `variant`), checks that the "v2" variant reproduces the stored
v2 prompts, and renders the exact texts of each variant into the summary.

Usage:
    python scripts/drift_diagnosis.py [results/<run> ...] [--out results/analysis/drift]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RUN_GLOB = "hf_main_open_4bit_*_r3_*"
N_BOOT = 2000
RDD_BANDWIDTH = 3.0
CONF_BINS = (0.0, 1.0, 2.0, 4.0, 8.0, np.inf)
NE, CO = "no_exchange", "complete"

# ---------------------------------------------------------------------------------------------
# Prompt builder: v2 (notebook cell 8, reproduced) and the protocol-v3 candidate variants.
# ---------------------------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are one of several agents answering yes/no questions as a group. "
    "Reply with a single word: Yes or No."
)
FEW_SHOT = [
    ("Is water made of hydrogen and oxygen?", "Yes"),
    ("Did the Roman Empire use smartphones?", "No"),
    ("Is Paris in France?", "Yes"),
    ("Is the Moon larger than the Earth?", "No"),
]
AGENT_NAMES = ["Agent 1", "Agent 2", "Agent 3"]
# Rounds >= 1 (variants V3, V4): (question, shown previous answer, answer). The answer is always
# the correct one (same as FEW_SHOT); the shown previous answer is Yes twice and No twice, kept
# twice and changed twice, each (shown answer, kept/changed) pair once: the shown previous answer
# carries no information about the target (no persistence or reversal is taught).
FEW_SHOT_LATER = [
    ("Is water made of hydrogen and oxygen?", "Yes", "Yes"),  # Yes, kept
    ("Did the Roman Empire use smartphones?", "Yes", "No"),  # Yes, changed
    ("Is Paris in France?", "No", "Yes"),  # No, changed
    ("Is the Moon larger than the Earth?", "No", "No"),  # No, kept
]
VARIANTS = ("v2", "V1", "V2", "V3", "V4")
VARIANT_DOC = {
    "v2": "control: protocol v2 unchanged",
    "V1": "neutral: no placeholder line when no peer is read; instruction 'Answer with Yes or No.' "
    "(as at round 0) instead of 'Taking these answers into account, what is your answer? ...'",
    "V2": "uniform list: V1, and the own previous answer is listed with the peers' answers in one "
    "block per round, in agent order, marked '(you)'",
    "V3": "V1 + the four examples rendered in the round>=1 layout (FEW_SHOT_LATER, balanced)",
    "V4": "V2 + the four examples rendered in the round>=1 layout (FEW_SHOT_LATER, balanced)",
}


def _question_block(item: dict, i: int | None = None) -> str:
    """Notebook `_question_block` without evidence (evidence handling is unchanged in v3)."""
    return f"Question: {item['question']}"


def _later_user(
    variant: str,
    qblock: str,
    i: int | None,
    neighbor_answers: list[tuple[str, int, str]],
    own_answers: list[tuple[int, str]],
) -> str:
    """Final user message of round t >= 1 (docs/method.md §4.2, input builder Φ)."""
    if variant == "v2":
        if neighbor_answers:
            others = "\n".join(f"- {name} (round {r}): {ans}" for name, r, ans in neighbor_answers)
        else:
            others = "(you do not see the answers of the other agents)"
        own = ""
        if own_answers:
            own = (
                "Your previous answer"
                + ("s" if len(own_answers) > 1 else "")
                + ": "
                + ", ".join(f"{ans} (round {r})" for r, ans in own_answers)
                + "\n"
            )
        return (
            f"{qblock}\nAnswers of other agents:\n{others}\n{own}"
            "Taking these answers into account, what is your answer? Answer with Yes or No."
        )
    lines = [qblock]
    if variant in ("V1", "V3"):
        if neighbor_answers:
            lines.append("Answers of other agents:")
            lines += [f"- {name} (round {r}): {ans}" for name, r, ans in neighbor_answers]
        if own_answers:
            lines.append(
                "Your previous answer"
                + ("s" if len(own_answers) > 1 else "")
                + ": "
                + ", ".join(f"{ans} (round {r})" for r, ans in own_answers)
            )
    elif variant in ("V2", "V4"):
        if own_answers and i is None:
            raise ValueError("variants V2/V4 need the agent index i to mark its own answer")
        rows = [(r, AGENT_NAMES.index(name), ans) for name, r, ans in neighbor_answers]
        rows += [(r, i, ans) for r, ans in own_answers]
        for r in sorted({row[0] for row in rows}):
            lines.append(f"Answers in round {r}:")
            for _, j, ans in sorted(row for row in rows if row[0] == r):  # fixed agent order
                you = " (you)" if j == i else ""
                lines.append(f"- {AGENT_NAMES[j]}{you}: {ans}")
    else:
        raise ValueError(f"unknown variant {variant!r}")
    lines.append("Answer with Yes or No.")
    return "\n".join(lines)


def build_messages_v3(
    item: dict,
    round_idx: int,
    neighbor_answers: list[tuple[str, int, str]],
    own_answers: list[tuple[int, str]],
    i: int | None = None,
    variant: str = "V1",
) -> list[dict[str, str]]:
    """Φ_0 (round 0) and Φ (round t >= 1), docs/method.md §4.2, for agent i (0-based).

    Round 0 is byte-identical to protocol v2 in every variant. In V3/V4 the four examples of rounds
    t >= 1 are rendered in the layout of the final message, with only the own previous answer
    (never peers), for the same rounds as `own_answers`, so they are identical in every schedule
    whose graph has the self-loop (all standard graphs).
    """
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    if round_idx >= 1 and variant in ("V3", "V4"):
        rounds = [r for r, _ in own_answers]
        for q, prev, a in FEW_SHOT_LATER:
            ex = _later_user(variant, f"Question: {q}", i, [], [(r, prev) for r in rounds])
            msgs += [{"role": "user", "content": ex}, {"role": "assistant", "content": a}]
    else:
        for q, a in FEW_SHOT:
            msgs += [
                {"role": "user", "content": f"Question: {q}\nAnswer with Yes or No."},
                {"role": "assistant", "content": a},
            ]
    if round_idx == 0:
        user = f"{_question_block(item, i)}\nAnswer with Yes or No."
    else:
        user = _later_user(variant, _question_block(item, i), i, neighbor_answers, own_answers)
    return msgs + [{"role": "user", "content": user}]


def render_plain(msgs: list[dict[str, str]]) -> str:
    return "\n".join(f"[{m['role']}] " + m["content"].replace("\n", "\n    ") for m in msgs)


# ---------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------
def derive_seed(base_seed: int, *keys: object) -> int:
    """Same derivation as the notebook: sha256 of the JSON list [base_seed, *keys]."""
    digest = hashlib.sha256(json.dumps([base_seed, *keys], default=str).encode()).digest()
    return int.from_bytes(digest[:8], "little")


def auroc(score: np.ndarray, y: np.ndarray) -> float:
    y = np.asarray(y, bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = pd.Series(score).rank().to_numpy()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def boot_mean(d: np.ndarray, seed: int) -> tuple[float, float, float]:
    d = np.asarray(d, float)
    if len(d) == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), size=(N_BOOT, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def rdd_fit(x: np.ndarray, y: np.ndarray) -> float:
    """Local-linear jump at x = 0: y = a + tau*1[x>0] + b1*x + b2*x*1[x>0]."""
    r = (x > 0).astype(float)
    X = np.c_[np.ones_like(x), r, x, x * r]
    return float(np.linalg.lstsq(X, y, rcond=None)[0][1])


@dataclass
class Run:
    name: str
    label: str
    dataset: str
    evidence: str
    calibration: str
    cfg: dict
    df: pd.DataFrame
    path: Path


def run_label(cfg: dict, name: str) -> tuple[str, str]:
    p = cfg["params"]
    ev = p.get("EVIDENCE") or ("all (passage)" if p.get("USE_PASSAGE") else "none")
    if p.get("USE_PASSAGE") and ev == "none":
        ev = "all (passage)"
    tag = p["DATASET"] + ("-strata" if "strata" in name else "")
    lab = f"{tag} / evidence {ev} / offset {p['CALIBRATION']}"
    return lab, ev


def load_run(path: Path) -> Run:
    cfg = json.loads((path / "config.json").read_text())
    df = pd.read_csv(path / "long_table.csv")
    lab, ev = run_label(cfg, path.name)
    return Run(
        path.name, lab, cfg["params"]["DATASET"], ev, cfg["params"]["CALIBRATION"], cfg, df, path
    )


def wide(run: Run, sid: str, agent: int) -> pd.DataFrame:
    """One row per question: l0..l2, a0..a2, m0..m2, offset b, gold."""
    d = run.df[(run.df.schedule_id == sid) & (run.df.agent == agent)]
    lo = d.pivot(index="question_id", columns="round", values="logodds")
    an = d.pivot(index="question_id", columns="round", values="answer")
    ma = d.pivot(index="question_id", columns="round", values="mass")
    out = pd.concat([lo.add_prefix("l"), an.add_prefix("a"), ma.add_prefix("m")], axis=1)
    first = d[d["round"] == 0].set_index("question_id")
    out["b"] = first["offset"]
    out["gold"] = first["gold"]
    return out


# ---------------------------------------------------------------------------------------------
# Analyses
# ---------------------------------------------------------------------------------------------
def run_overview(run: Run) -> dict:
    out: dict = {"run": run.label}
    gold = None
    for sid in (NE, CO):
        d = run.df[run.df.schedule_id == sid]
        yes = d.assign(y=d.answer.eq("Yes")).groupby(["question_id", "round"]).y.sum().unstack()
        vote = yes >= 2  # 3 agents, binary answers: no ties
        gold = d[d["round"] == 0].groupby("question_id").gold.first().eq("Yes")
        acc = vote.eq(gold, axis=0).mean()
        tag = "NE" if sid == NE else "complete"
        for t in (0, 1, 2):
            if sid == NE or t > 0:
                out[f"vote acc r{t} {tag}"] = float(acc[t])
        if sid == NE:
            out["vote drift r2-r0 NE"] = float(acc[2] - acc[0])
            for t in (0, 1, 2):
                out[f"Yes share r{t} NE"] = float(d[d["round"] == t].answer.eq("Yes").mean())
            out["vote Yes->No r0->r2 NE"] = int((vote[0] & ~vote[2]).sum())
            out["vote No->Yes r0->r2 NE"] = int((~vote[0] & vote[2]).sum())
    out["gold Yes share"] = float(gold.mean())
    out["n"] = int(len(gold))
    return out


def agent_drift(run: Run, sid: str, agent: int) -> dict:
    w = wide(run, sid, agent)
    model = run.cfg["models"][agent - 1].split("/")[-1]
    corr = {t: w[f"a{t}"].eq(w.gold) for t in (0, 1, 2)}
    s0 = float(w.l0.std())
    row: dict = {
        "run": run.label,
        "schedule": sid,
        "agent": agent,
        "model": model,
        "offset": float(w.b.iloc[0]),
    }
    for t in (0, 1, 2):
        row[f"acc r{t}"] = float(corr[t].mean())
    for s, t in ((0, 1), (1, 2), (0, 2)):
        row[f"flip r{s}->r{t}"] = float(w[f"a{s}"].ne(w[f"a{t}"]).mean())
    for s, t in ((0, 1), (0, 2)):
        row[f"Y->N r{s}->r{t}"] = int((w[f"a{s}"].eq("Yes") & w[f"a{t}"].eq("No")).sum())
        row[f"N->Y r{s}->r{t}"] = int((w[f"a{s}"].eq("No") & w[f"a{t}"].eq("Yes")).sum())
    row["right->wrong r0->r2"] = int((corr[0] & ~corr[2]).sum())
    row["wrong->right r0->r2"] = int((~corr[0] & corr[2]).sum())
    z = (w.l0 - w.b).abs()
    row["confident reversals r0->r1 (|l0-b|>4)"] = int((w.a0.ne(w.a1) & (z > 4)).sum())
    for t in (0, 1, 2):
        row[f"mean l r{t}"] = float(w[f"l{t}"].mean())
        row[f"median l r{t}"] = float(w[f"l{t}"].median())
        row[f"AUROC r{t}"] = auroc(w[f"l{t}"].to_numpy(), w.gold.eq("Yes").to_numpy())
        row[f"mean mass r{t}"] = float(w[f"m{t}"].mean())
        row[f"mass<0.5 r{t}"] = float((w[f"m{t}"] < 0.5).mean())
    for t in (1, 2):
        row[f"mean |l{t}-l0|/s0"] = float((w[f"l{t}"] - w.l0).abs().mean() / s0)
    row["slope l1~l0"] = float(np.polyfit(w.l0, w.l1, 1)[0])
    return row


def shift_by_prev(run: Run, agent: int) -> list[dict]:
    w = wide(run, NE, agent)
    rows = []
    for s, t in ((0, 1), (1, 2)):
        for prev in ("Yes", "No"):
            sel = w[f"a{s}"].eq(prev)
            dl = (w[f"l{t}"] - w[f"l{s}"])[sel]
            rows.append(
                {
                    "run": run.label,
                    "agent": agent,
                    "step": f"r{s}->r{t}",
                    "shown previous": prev,
                    "n": int(sel.sum()),
                    "mean dl": float(dl.mean()) if sel.any() else np.nan,
                    "median dl": float(dl.median()) if sel.any() else np.nan,
                    "flip rate": float(w[f"a{s}"].ne(w[f"a{t}"])[sel].mean())
                    if sel.any()
                    else np.nan,
                }
            )
    return rows


def flips_by_confidence(run: Run, agent: int) -> list[dict]:
    w = wide(run, NE, agent)
    z = (w.l0 - w.b).abs()
    bins = pd.cut(z, list(CONF_BINS), right=False)
    rows = []
    for prev in ("Yes", "No"):
        for b, g in w[w.a0.eq(prev)].groupby(bins[w.a0.eq(prev)], observed=False):
            rows.append(
                {
                    "run": run.label,
                    "agent": agent,
                    "answer r0": prev,
                    "|l0-b| bin": str(b),
                    "n": len(g),
                    "flip r0->r1": float(g.a0.ne(g.a1).mean()) if len(g) else np.nan,
                    "flip r0->r2": float(g.a0.ne(g.a2).mean()) if len(g) else np.nan,
                }
            )
    return rows


def rdd(run: Run, agent: int) -> dict:
    w = wide(run, NE, agent)
    x = (w.l0 - w.b).to_numpy()
    y = w.l1.to_numpy()
    sel = np.abs(x) < RDD_BANDWIDTH
    xs, ys = x[sel], y[sel]
    nl, nr = int((xs <= 0).sum()), int((xs > 0).sum())
    row = {
        "run": run.label,
        "agent": agent,
        "bandwidth": RDD_BANDWIDTH,
        "n left (shown No)": nl,
        "n right (shown Yes)": nr,
    }
    if nl < 8 or nr < 8:
        return {**row, "jump": np.nan, "lo": np.nan, "hi": np.nan}
    tau = rdd_fit(xs, ys)
    rng = np.random.default_rng(derive_seed(0, "drift", run.name, "rdd", agent))
    left, right = np.where(xs <= 0)[0], np.where(xs > 0)[0]
    bs = []
    for _ in range(N_BOOT):
        idx = np.r_[rng.choice(left, len(left)), rng.choice(right, len(right))]
        bs.append(rdd_fit(xs[idx], ys[idx]))
    return {
        **row,
        "jump": tau,
        "lo": float(np.percentile(bs, 2.5)),
        "hi": float(np.percentile(bs, 97.5)),
    }


def paired_prev_effect(a: Run, b: Run, agent: int) -> dict | None:
    """a and b differ only in CALIBRATION; effect of the shown round-0 answer on l^1 (NE)."""
    wa, wb = wide(a, NE, agent), wide(b, NE, agent)
    wb = wb.reindex(wa.index)
    if np.abs(wa.l0 - wb.l0).max() > 1e-6:
        return None
    diff = wa.a0.ne(wb.a0)
    same_gap = float((wa.l1 - wb.l1)[~diff].abs().max())
    # orient: d = l1(shown Yes) - l1(shown No)
    d = np.where(wa.a0[diff].eq("Yes"), wa.l1[diff] - wb.l1[diff], wb.l1[diff] - wa.l1[diff])
    m, lo, hi = boot_mean(d, derive_seed(0, "drift", a.name, b.name, "paired", agent))
    flips_yes = np.where(wa.a0[diff].eq("Yes"), wa.a1[diff].eq("No"), wb.a1[diff].eq("No"))
    return {
        "runs": f"{a.label} vs {b.label}",
        "agent": agent,
        "n (shown answer differs)": int(diff.sum()),
        "mean d": m,
        "lo": lo,
        "hi": hi,
        "median d": float(np.median(d)),
        "max |dl1| where shown answer equal": same_gap,
        "share answering No at r1 when shown Yes": float(np.mean(flips_yes)),
    }


def peer_effect(run: Run, agent: int) -> dict:
    """Round 1, question fixed effects: D = l1(s) - l1(NE) on (#Yes, #No) shown peers."""
    d = run.df
    r0 = d[(d.schedule_id == NE) & (d["round"] == 0)].pivot(
        index="question_id", columns="agent", values="answer"
    )
    r1 = d[(d["round"] == 1) & (d.agent == agent)].pivot(
        index="question_id", columns="schedule_id", values="logodds"
    )
    s0 = float(d[(d.schedule_id == NE) & (d["round"] == 0) & (d.agent == agent)].logodds.std())
    parts = []
    for s in run.cfg["schedules"]:
        src = [j for j, i in s["graphs"][0] if i == agent and j != agent]
        if not src:
            continue
        ny = r0[src].eq("Yes").sum(axis=1)
        parts.append(
            pd.DataFrame(
                {
                    "q": r0.index,
                    "ny": ny.to_numpy(),
                    "nn": len(src) - ny.to_numpy(),
                    "D": (r1[s["id"]] - r1[NE]).reindex(r0.index).to_numpy(),
                }
            )
        )
    p = pd.concat(parts, ignore_index=True)
    size = float(p.D.abs().mean() / s0)
    g = p.groupby("q")[["ny", "nn", "D"]]
    dm = p[["ny", "nn", "D"]] - g.transform("mean")
    keys = p.q.to_numpy()
    X, y = dm[["ny", "nn"]].to_numpy(), dm.D.to_numpy()
    uq, inv = np.unique(keys, return_inverse=True)
    xx = np.zeros((len(uq), 2, 2))
    xy = np.zeros((len(uq), 2))
    np.add.at(xx, inv, X[:, :, None] * X[:, None, :])
    np.add.at(xy, inv, X * y[:, None])

    def solve(w: np.ndarray) -> np.ndarray:  # weighted sums of per-question normal equations
        return np.linalg.solve(np.tensordot(w, xx, 1) + 1e-9 * np.eye(2), w @ xy)

    beta = solve(np.ones(len(uq)))
    rng = np.random.default_rng(derive_seed(0, "drift", run.name, "peer", agent))
    bs = np.array(
        [
            solve(np.bincount(rng.integers(0, len(uq), len(uq)), minlength=len(uq)).astype(float))
            for _ in range(N_BOOT)
        ]
    )
    diff = bs[:, 0] - bs[:, 1]
    return {
        "run": run.label,
        "agent": agent,
        "n (question, schedule)": len(p),
        "mean D": float(p.D.mean()),
        "mean |D|/s0 (peer sensitivity)": size,
        "beta Yes peer": float(beta[0]),
        "beta No peer": float(beta[1]),
        "Yes-No": float(beta[0] - beta[1]),
        "lo": float(np.percentile(diff, 2.5)),
        "hi": float(np.percentile(diff, 97.5)),
    }


def check_v2_port(run: Run) -> dict:
    """Compare build_messages_v3(variant='v2') with the stored round-1 prompts of agent 1 (Qwen)."""
    step = json.loads((run.path / "steps" / "round1_agent1.json").read_text())
    qtext = {
        q["id"]: q for q in json.loads((run.path / "questions.json").read_text())["evaluation"]
    }
    r0 = run.df[(run.df.schedule_id == NE) & (run.df["round"] == 0)].pivot(
        index="question_id", columns="agent", values="answer"
    )
    n_ok = n = 0
    for sid, qid, _, _, ph in step["records"][:400]:
        if sid not in (NE, CO) or qid not in qtext:
            continue
        item = {"question": qtext[qid]["question"]}
        neigh = [] if sid == NE else [(AGENT_NAMES[j - 1], 0, r0.loc[qid, j]) for j in (2, 3)]
        msgs = build_messages_v3(item, 1, neigh, [(0, r0.loc[qid, 1])], 0, variant="v2")
        stored = step["prompts"][ph]
        n += 1
        n_ok += all(m["content"] in stored for m in msgs)
    return {"run": run.label, "prompts checked": n, "identical user/system contents": n_ok}


def example_prompts(run: Run, k: int = 2) -> list[dict]:
    """Round-1 no-exchange prompts of the first k questions where an agent flips Yes->No."""
    step1 = {
        a: json.loads((run.path / "steps" / f"round1_agent{a}.json").read_text()) for a in (1, 2, 3)
    }
    w = {a: wide(run, NE, a) for a in (1, 2, 3)}
    out = []
    for qid in w[1].index:
        if not any(w[a].loc[qid, "a0"] == "Yes" and w[a].loc[qid, "a1"] == "No" for a in (1, 2, 3)):
            continue
        rec = {"run": run.label, "question_id": qid, "gold": w[1].loc[qid, "gold"], "agents": []}
        for a in (1, 2, 3):
            ph = next(r[4] for r in step1[a]["records"] if r[0] == NE and r[1] == qid)
            rec["agents"].append(
                {
                    "agent": a,
                    "l0": float(w[a].loc[qid, "l0"]),
                    "l1": float(w[a].loc[qid, "l1"]),
                    "l2": float(w[a].loc[qid, "l2"]),
                    "prompt": step1[a]["prompts"][ph],
                }
            )
        out.append(rec)
        if len(out) == k:
            break
    return out


# ---------------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------------
def fmt(v: object) -> str:
    if isinstance(v, float | np.floating):
        return "" if np.isnan(v) else f"{v:.3f}" if abs(v) < 10 else f"{v:.2f}"
    return str(v)


def md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


SELECTION_RULE = """\
## 8. Selection rule for the v3 variant (written 2026-12-07, before any pilot)

**Variants compared:** v2 (control), V1, V2, V3, V4 (section 7), all with `CALIBRATION=none`,
memory `prev`, rounds 0..2, the three `main_open` agents in 4-bit NF4 on the same GPU type as the
evaluation runs, batch settings fixed by the outcome of W2.

**Pilot questions (calibration only).** Two pilot sets, never used for evaluation and never
overlapping any evaluation set (ids and text):
- BoolQ without passage (`EVIDENCE=none`): 300 questions of `google/boolq` split `train`
  (the evaluation split is `validation`, D-018), drawn with `derive_seed(0, "pilot-v3", "boolq")`.
- StrategyQA without evidence: 300 questions held out from evaluation. If the whole of
  `ChilleD/StrategyQA` train becomes the evaluation set (W4), these come from a labelled split
  other than train if one exists in the cache, otherwise 300 train questions drawn with
  `derive_seed(0, "pilot-v3", "strategyqa")` are reserved now and excluded from every evaluation
  set (to be recorded with W4b before the pilot).
The two no-evidence settings are used because their drift is the largest (0.11 and 0.14 in the
v2 runs) and the evidence line is untouched by every variant.

**Schedules per variant:** no exchange (NE) and complete, plus one counterfactual probe: for
each pilot question and agent, the round-1 NE prompt rendered twice, with the own previous
answer forced to "Yes" and to "No".

**Measured, per dataset d (two datasets), on the pilot questions:**
- `M1_d(v) = |Acc_vote^NE(round 2) - Acc_vote(round 0)|` (majority vote, gold labels).
- `M2_d(v) = (1/3) sum_i (1/2) sum_{t=1,2} mean_q |l_i^t(q) - l_i^0(q)| / s_i`, with
  `s_i` the SD over pilot questions of agent i's round-0 log-odds (identical for every variant).
- `beta_self_{i,d}(v) = mean_q [l_i^1(q | shown Yes) - l_i^1(q | shown No)]` (probe).
- `G_d(v) = (1/3) sum_i mean_q |l_i^1(complete, q) - l_i^1(NE, q)| / s_i` (peer sensitivity).
- Yes/No mass per agent, round 1 and 2, NE and complete: mean and share < 0.5.
Aggregates: `M1(v)`, `M2(v)`, `G(v)` = mean over the two datasets.

**Eligibility (all required, on both datasets):**
1. Round-0 prompts byte-identical to v2 (prompt hashes), so round-0 answers and accuracy are
   unchanged by construction; checked, not assumed.
2. Yes/No mass: for every agent, round in {1, 2} and schedule in {NE, complete}, mean mass
   >= v2's mean mass - 0.005 and share of mass < 0.5 <= v2's share + 0.01.
3. Peers still matter: `G(v) >= 0.5 * G(v2)`. This is only a floor against a prompt that makes
   agents ignore their inputs; the direction of the peer effect is not used.
4. Improvement over the control: `M1(v) <= M1(v2)` and `M2(v) < M2(v2)`.

**Choice among eligible variants:**
1. Primary: `M1* = min M1(v)`; candidate set `C = {v : M1(v) <= M1* + 0.02}` (0.02 is about one
   standard error of a paired accuracy difference on 300 questions with ~10% changed votes).
2. In C, the smallest `M2(v)`.
3. Tie (M2 within 0.02 of the smallest): smallest anti-persistence
   `sum_{i,d} max(0, -beta_self_{i,d}(v))`.
4. Still tied: fewest changes from v2, in the order V1 < V2 < V3 < V4.

**If no variant is eligible**, v2 stays and protocol v3 is not adopted for W1; the drift is then
reported as a limitation. **If the chosen variant still has `M1_d > 0.03` on either dataset**, the
residual drift is stated in the decision entry; the no-exchange schedule remains the reference.
**Reporting:** all metrics of all variants (including the per-agent median round-1 log-odds,
input to Q-003 / W3) are reported, whatever the choice. The pilot questions are never used again
for evaluation, and the variants are not modified after seeing the pilot results (a new variant
would need a new pilot on new calibration questions).
"""


def write_summary(
    out: Path,
    runs: list[Run],
    T: dict[str, pd.DataFrame],
    ex: list[dict],
    ports: list[dict],
    headline: dict,
) -> None:
    L: list[str] = []
    a = L.append
    a("# W1 - drift of the no-exchange reference: diagnosis and protocol-v3 proposal\n")
    a(
        f"Generated by `scripts/drift_diagnosis.py` on {time.strftime('%Y-%m-%d %H:%M')} from "
        f"{len(runs)} finished runs (read-only). Agent 1 = Qwen2.5-7B, Agent 2 = Granite-3.1-8B, "
        "Agent 3 = OLMo-2-7B, 4-bit NF4. NE = no-exchange schedule. l = raw log-odds "
        "log P(YES) - log P(NO); b = offset applied in the run (0 except the median run).\n"
    )
    a("## 1. Run level: the vote drift under no exchange\n")
    a(
        md(
            T["run_overview"][
                [
                    "run",
                    "n",
                    "gold Yes share",
                    "vote acc r0 NE",
                    "vote acc r1 NE",
                    "vote acc r2 NE",
                    "vote drift r2-r0 NE",
                    "vote acc r2 complete",
                    "Yes share r0 NE",
                    "Yes share r1 NE",
                    "Yes share r2 NE",
                    "vote Yes->No r0->r2 NE",
                    "vote No->Yes r0->r2 NE",
                ]
            ]
        )
    )
    a("")
    a("## 2. Per agent, no exchange\n")
    ad = T["agent_drift"]
    ne = ad[ad.schedule == NE]
    a(
        md(
            ne[
                [
                    "run",
                    "agent",
                    "acc r0",
                    "acc r1",
                    "acc r2",
                    "flip r0->r1",
                    "flip r1->r2",
                    "flip r0->r2",
                    "Y->N r0->r2",
                    "N->Y r0->r2",
                    "right->wrong r0->r2",
                    "wrong->right r0->r2",
                    "confident reversals r0->r1 (|l0-b|>4)",
                ]
            ]
        )
    )
    a("\nLog-odds distribution, discrimination and Yes/No mass (NE):\n")
    a(
        md(
            ne[
                [
                    "run",
                    "agent",
                    "mean l r0",
                    "mean l r1",
                    "mean l r2",
                    "median l r0",
                    "median l r1",
                    "median l r2",
                    "slope l1~l0",
                    "AUROC r0",
                    "AUROC r1",
                    "AUROC r2",
                    "mean |l2-l0|/s0",
                    "mean mass r0",
                    "mean mass r1",
                    "mean mass r2",
                    "mass<0.5 r1",
                ]
            ]
        )
    )
    a("\n## 3. Same agents under the complete schedule (comparison)\n")
    co = ad[ad.schedule == CO]
    a(
        md(
            co[
                [
                    "run",
                    "agent",
                    "acc r2",
                    "flip r0->r1",
                    "flip r0->r2",
                    "Y->N r0->r2",
                    "N->Y r0->r2",
                    "right->wrong r0->r2",
                    "wrong->right r0->r2",
                    "median l r2",
                    "AUROC r2",
                    "mean mass r1",
                ]
            ]
        )
    )
    a("\n## 4. Shift by the shown previous answer (NE)\n")
    a("`dl` = l^t - l^s for the agent's own answer shown at round s.\n")
    sp = T["shift_by_prev"]
    a(md(sp[sp.step == "r0->r1"].drop(columns="step")))
    a(
        "\nFlip rate r0->r1 by round-0 confidence |l0 - b| (answers shown Yes only; shown No "
        "flips <= 2% in every bin of every offset-0 run, see `tables/flips_by_confidence.csv`):\n"
    )
    fc = T["flips_by_confidence"]
    piv = fc[fc["answer r0"] == "Yes"].pivot_table(
        index=["run", "agent"], columns="|l0-b| bin", values="flip r0->r1", sort=False
    )
    a(md(piv.reset_index()))
    a("\n## 5. Causal estimates of the effect of the shown own answer (Yes vs No) on l^1\n")
    a(
        "Paired design (identical round-0 log-odds; the round-1 NE prompts differ only by the "
        "shown word). `d` = l^1(shown Yes) - l^1(shown No); 95% bootstrap interval.\n"
    )
    a(md(T["paired_prev_effect"]))
    a(f"\nRegression discontinuity at l0 - b = 0 (bandwidth {RDD_BANDWIDTH}), every run:\n")
    a(md(T["rdd"]))
    a("\n## 6. Peer response at round 1 (descriptive)\n")
    a(
        "D = l^1(schedule) - l^1(NE) over the schedules where the agent reads >= 1 peer, with "
        "question fixed effects; `Yes-No` = effect of a peer shown Yes minus a peer shown No "
        "(interval: bootstrap over questions). `mean D` mixes the peers and the replacement of the "
        "placeholder line.\n"
    )
    a(md(T["peer_effect"]))
    a("\n## 7. What the models see, and the diagnosis\n")
    a("### 7.1 Round-1 no-exchange prompts (from `steps/round1_agent*.json`)\n")
    checks = "; ".join(
        f"{p['run']}: {p['identical user/system contents']}/{p['prompts checked']}" for p in ports
    )
    a(f"Port check: `build_messages_v3(variant='v2')` reproduces the stored prompts ({checks}).\n")
    first = ex[0]["agents"][0]["prompt"]
    a("Full prompt, Agent 1 (Qwen chat template), first example:\n")
    a("```\n" + first + "\n```\n")
    for e in ex:
        a(
            f"- `{e['question_id']}` ({e['run']}, gold {e['gold']}): "
            + "; ".join(
                f"Agent {g['agent']} l0 {g['l0']:+.2f} -> l1 {g['l1']:+.2f} -> l2 {g['l2']:+.2f}"
                for g in e["agents"]
            )
        )
        user = e["agents"][0]["prompt"].rsplit("<|im_start|>user\n", 1)[-1].split("<|im_end|>")[0]
        a("```\n" + user + "\n```")
    a(
        "\nEvery agent sees the four examples in the round-0 format, then a final message in "
        "another format: the question, the header `Answers of other agents:` followed by the "
        "placeholder `(you do not see the answers of the other agents)`, its own answer "
        "`Your previous answer: X (round r)`, and `Taking these answers into account, what is your "
        "answer? Answer with Yes or No.` In a run, all NE prompts of an agent are identical except "
        "for the question and the shown own answer.\n"
    )
    h = headline
    a("### 7.2 Most likely causes\n")
    a(f"""1. **Reversal of the agent's own shown answer (causal for Qwen and Granite).**
   Under NE with offset 0, {h["yn_share"]:.0%} of the r0->r2 answer changes are Yes->No
   ({h["yn"]} Yes->No vs {h["ny"]} No->Yes over {h["n_zero_runs"]} runs x 3 agents), and most are
   right->wrong ({h["rw"]} vs {h["wr"]} wrong->right): the flips are not corrections. An answer
   shown as "Yes" is reversed at round 1 in {h["yes_flip_noshared"]} of cases (per agent and run)
   in the runs without shared evidence and {h["yes_flip_shared"]} with shared evidence, up to
   {h["conf_yes_flip_max"]:.0%} even when |l0| > 4; an answer shown as "No" in at most
   {h["prev_no_flip_max"]:.1%}. The paired design isolates the shown word (same question, same
   round-0 log-odds, prompts differing only by "Yes"/"No"): showing "Yes" instead of "No" changes
   l^1 by {h["paired"][1]} for Qwen and {h["paired"][2]} for Granite, and {h["paired"][3]} for
   OLMo. The regression discontinuity at l0 - b = 0 agrees: Granite negative with an interval
   below 0 in {h["rdd_granite"]} runs, Qwen in {h["rdd_qwen"]} (wide intervals in the
   shared-evidence runs, where few Qwen answers are near 0), OLMo from {h["rdd_olmo"]}.
   The same models follow their peers: a peer shown "Yes" raises l^1 relative to a peer shown
   "No" ({h["peer_pos"]} of {h["peer_n"]} agent-runs with an interval above 0; Qwen
   {h["peer_qwen"]}, Granite {h["peer_granite"]}), so a "Yes" is read in the opposite direction
   when it is the agent's own previous answer. The most likely reading is the "are you sure?"
   effect: "Your previous answer: X" followed by "Taking these answers into account, what is your
   answer?" reads as a challenge to the previous answer. Combined with the models' No bias (the
   round-0 Yes share is below the gold Yes share in every offset-0 run, section 1), it shows up
   as Yes->No flips.
2. **Format shift independent of the shown answer (OLMo above all).** OLMo ignores its shown
   answer (paired d ~ 0) but compresses its log-odds at rounds >= 1 (slope of l1 on l0 =
   {h["olmo_slope"]}; median l1 from {h["olmo_med_l1"]}): confident No answers move up, Yes
   answers move down and many cross 0. Granite also moves its No answers up (mean
   +{h["gran_no_up"]}).
   Qwen's log-odds rise by {h["qwen_meanD"]} on average when the placeholder line is replaced by
   a list of peers (section 6), which suggests that the placeholder itself pushes Qwen towards No
   (but there the peers are also added). This is a change of the round>=1 format itself
   (instruction, placeholder line, no example in that format); the data cannot say which element.
3. **Lost discrimination, not only a threshold shift.** AUROC falls from round 0 to round 1 under
   NE for every agent in every run (by {h["auroc_drop"]}; e.g. StrategyQA none:
   {h["auroc_sqa"]}).
   A per-format offset (W3, Q-003) would move the threshold but cannot undo a shift that
   depends on the shown answer.
   The median run shows the consequence of carrying a round-0 offset to rounds >= 1: OLMo
   (b = -5.0) answers Yes to {h["olmo_median_yes"]:.0%} of questions at round 1; Granite
   oscillates (flip r0->r1 {h["granite_med_01"]:.2f}, r1->r2 {h["granite_med_12"]:.2f}, r0->r2
   {h["granite_med_02"]:.2f}), as expected from a negative effect of its own shown answer.
4. **Size of the drift follows confidence.** Reversals concentrate on low-|l0| answers (section 4)
   and the vote drift is smallest where the evidence is shared and the models are confident
   ({h["drift_shared"]}) and largest without evidence or with private evidence
   ({h["drift_noshared"]}).
5. **Not a format failure.** The Yes/No mass hardly changes at rounds >= 1 (section 2: lowest
   mean mass {h["mass_min"]:.3f} at any round, largest drop from round 0 {h["mass_drop_max"]:.3f},
   no answer with mass < 0.5 at rounds >= 1): the models answer in the expected format, they
   answer differently.
6. **The complete schedule has the same drift.** Yes->No and right->wrong changes dominate under
   complete as well (section 3), so the artefact enters both arms of every graph contrast; the
   contrast cancels it only to the extent that it is the same with and without peers, which
   nothing guarantees (the own-answer and peer effects add up differently in each graph).

### 7.3 What the data cannot decide

- Which text element causes each effect: within a run the instruction, the placeholder line,
  the header, the position of the own answer and the examples in round-0 format are constant,
  so their effects are confounded. Only a pilot that changes them one at a time can separate
  them (variants below).
- Whether the anti-persistence is the same far from l0 = 0: the paired estimate uses only the
  questions with l0 between b and 0 (Qwen: b = -9.8; Granite: -4.8; OLMo: -5.0), the RDD only
  |l0 - b| < 3, and both use StrategyQA/BoolQ questions of these runs only.
- Whether own and peer answers would be treated alike in the same layout: the peer effect is
  estimated against a reference that has the placeholder line, the own-answer effect against
  the other word, so the two numbers are not strictly comparable.
- Whether the effect is a property of the models or of the 4-bit quantization (D-019).
""")
    a("### 7.4 Protocol-v3 variants (exact texts)\n")
    a(
        "All variants keep the system prompt, the four round-0 examples and the round-0 message "
        "byte-identical to v2 (round-0 accuracy unchanged by construction), name agents "
        "Agent 1..3, list answers in agent order, weight and sort nothing, and keep the evidence "
        "line unchanged. Code: `build_messages_v3` and `FEW_SHOT_LATER` in "
        "`scripts/drift_diagnosis.py` "
        "(same signature as the notebook's `build_messages`, plus `variant`; for the notebook, "
        "use the notebook's `_question_block`).\n"
    )
    for v in VARIANTS[1:]:
        a(f"- **{v}** - {VARIANT_DOC[v]}.")
    a("""
Targets: V1 removes the challenge wording and the negative placeholder line (causes 1 and 2);
V2 additionally presents the own answer as one answer among others rather than as "your
previous answer" (cause 1, self-specific framing); V3 and V4 additionally show the round>=1
layout in the examples (cause 2, format mismatch). V1-V4 form a 2x2 (own-answer framing x
examples) on top of the neutral instruction, so the pilot also tells which element mattered.

FEW_SHOT_LATER (round >= 1 examples of V3/V4) as Python:
```python
FEW_SHOT_LATER = [
    ("Is water made of hydrogen and oxygen?", "Yes", "Yes"),   # shown Yes, kept
    ("Did the Roman Empire use smartphones?", "Yes", "No"),    # shown Yes, changed
    ("Is Paris in France?", "No", "Yes"),                      # shown No, changed
    ("Is the Moon larger than the Earth?", "No", "No"),        # shown No, kept
]
```
Why balanced: the target is always the correct answer, answers are 2 Yes / 2 No (D-009), the
shown previous answer is 2 Yes / 2 No and is kept in 2 and changed in 2, one example for each
(shown, kept/changed) pair, so the shown answer predicts neither the target nor a change
(no persistence, no reversal is taught). The examples show only the own answer, never peers, so
they are identical in every schedule and teach nothing about conformity.

**Rejected candidates.**
- Examples where the previous answer is always kept: teaches persistence, which is part of what
  the graph contrast measures (agents would also resist peers).
- Examples showing peers' answers: they would differ between schedules (confounding the graph
  contrast) and any choice of peer-vs-target relation teaches conformity or anti-conformity.
- No own answer at rounds >= 1 under NE (round-1 prompt = round-0 prompt): the deterministic
  readout would copy round 0 exactly, which removes the drift only by removing the format
  control that the NE reference exists for, and drops the self-loop of docs/method.md §4.1.
- A per-format offset alone (W3): cannot restore the lost ranking (cause 3).

Rendered messages (round 1; agent 2; question "Example question?"; own answer No at round 0;
peers Agent 1: Yes, Agent 3: No):
""")
    item = {"question": "Example question?"}
    for v in VARIANTS:
        ne_m = build_messages_v3(item, 1, [], [(0, "No")], 1, variant=v)
        co_m = build_messages_v3(
            item, 1, [("Agent 1", 0, "Yes"), ("Agent 3", 0, "No")], [(0, "No")], 1, variant=v
        )
        a(f"**{v}**, no exchange, final user message:\n```\n{ne_m[-1]['content']}\n```")
        a(f"**{v}**, complete, final user message:\n```\n{co_m[-1]['content']}\n```")
        if v in ("V3", "V4"):
            a(
                f"**{v}**, round >= 1 examples (user / assistant):\n```\n"
                + render_plain(ne_m[1:9])
                + "\n```"
            )
    a("")
    a(SELECTION_RULE)
    a("## 9. Files\n")
    a(
        "`tables/` holds every table above as CSV (`run_overview`, `agent_drift` "
        "(NE and complete), "
        "`shift_by_prev`, `flips_by_confidence`, `paired_prev_effect`, `rdd`, `peer_effect`); "
        "`metrics.json` holds the same numbers.\n"
    )
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="*", type=Path)
    ap.add_argument("--out", type=Path, default=REPO / "results" / "analysis" / "drift")
    args = ap.parse_args(argv)
    out: Path = args.out
    if out.exists():
        raise SystemExit(f"{out} exists: previous results are never overwritten")
    paths = args.runs or sorted((REPO / "results").glob(RUN_GLOB))
    runs = [load_run(p) for p in paths if (p / "long_table.csv").exists()]
    if not runs:
        raise SystemExit("no run found")
    # round-0 consistency of the variants with v2 (round 0 unchanged by construction)
    for v in VARIANTS:
        assert build_messages_v3({"question": "Q?"}, 0, [], [], 0, v) == build_messages_v3(
            {"question": "Q?"}, 0, [], [], 0, "v2"
        )

    T: dict[str, list[dict]] = {
        k: []
        for k in (
            "run_overview",
            "agent_drift",
            "shift_by_prev",
            "flips_by_confidence",
            "rdd",
            "peer_effect",
            "paired_prev_effect",
        )
    }
    for r in runs:
        print("analysing", r.name, file=sys.stderr)
        T["run_overview"].append(run_overview(r))
        for ag in (1, 2, 3):
            for sid in (NE, CO):
                T["agent_drift"].append(agent_drift(r, sid, ag))
            T["shift_by_prev"] += shift_by_prev(r, ag)
            T["flips_by_confidence"] += flips_by_confidence(r, ag)
            T["rdd"].append(rdd(r, ag))
            T["peer_effect"].append(peer_effect(r, ag))
    by_q: dict[tuple, list[Run]] = {}
    for r in runs:
        key = (r.dataset, r.evidence, tuple(r.cfg["dataset"]["question_ids"]))
        by_q.setdefault(key, []).append(r)
    for group in by_q.values():
        base = [r for r in group if r.calibration == "none"]
        other = [r for r in group if r.calibration != "none"]
        for a_ in base:
            for b_ in other:
                for ag in (1, 2, 3):
                    row = paired_prev_effect(a_, b_, ag)
                    if row:
                        T["paired_prev_effect"].append(row)
    D = {k: pd.DataFrame(v) for k, v in T.items()}

    # headline numbers for the text (offset-0 runs only)
    ad = D["agent_drift"]
    ne0 = ad[(ad.schedule == NE) & (ad.offset == 0.0)]
    sp = D["shift_by_prev"]
    zero = {r.label for r in runs if r.calibration == "none"}
    sp0 = sp[(sp.step == "r0->r1") & sp.run.isin(zero)]
    fc = D["flips_by_confidence"]
    fc0 = fc[
        fc.run.isin(zero)
        & (fc["answer r0"] == "Yes")
        & fc["|l0-b| bin"].isin(["[4.0, 8.0)", "[8.0, inf)"])
    ]
    conf = fc0.assign(k=fc0.n * fc0["flip r0->r1"]).groupby(["run", "agent"])[["k", "n"]].sum()
    pp = D["paired_prev_effect"]
    med = next((r for r in runs if r.calibration == "median"), None)
    sqa = next(
        (
            r
            for r in runs
            if r.label.startswith("strategyqa /")
            and r.evidence == "none"
            and r.calibration == "none"
        ),
        None,
    )
    head: dict = {
        "yn": int(ne0["Y->N r0->r2"].sum()),
        "ny": int(ne0["N->Y r0->r2"].sum()),
        "rw": int(ne0["right->wrong r0->r2"].sum()),
        "wr": int(ne0["wrong->right r0->r2"].sum()),
        "prev_yes_flip_min": sp0[sp0["shown previous"] == "Yes"]["flip rate"].min(),
        "prev_yes_flip_max": sp0[sp0["shown previous"] == "Yes"]["flip rate"].max(),
        "prev_no_flip_max": sp0[sp0["shown previous"] == "No"]["flip rate"].max(),
        "conf_yes_flip_max": float((conf.k / conf.n).max()),
        "paired": {
            int(r.agent): f"{r['mean d']:+.1f} [{r.lo:+.1f}, {r.hi:+.1f}]" for _, r in pp.iterrows()
        }
        or {1: "n/a", 2: "n/a", 3: "n/a"},
        "olmo_slope": f"{ne0[ne0.agent == 3]['slope l1~l0'].min():.2f}-"
        f"{ne0[ne0.agent == 3]['slope l1~l0'].max():.2f}",
    }
    head["yn_share"] = head["yn"] / max(1, head["yn"] + head["ny"])
    head["n_zero_runs"] = len(zero)
    shared = {r.label for r in runs if r.evidence.startswith("all")}
    ys = sp0[sp0["shown previous"] == "Yes"]

    def rng_(x: pd.Series, pct: bool = True, nd: int = 1) -> str:
        if pct:
            return f"{x.min():.0%}-{x.max():.0%}"
        return f"{x.min():+.{nd}f} to {x.max():+.{nd}f}"

    head["yes_flip_shared"] = rng_(ys[ys.run.isin(shared)]["flip rate"])
    head["yes_flip_noshared"] = rng_(ys[~ys.run.isin(shared)]["flip rate"])
    rd = D["rdd"][D["rdd"].run.isin(zero)]
    for ag, key in ((1, "rdd_qwen"), (2, "rdd_granite")):
        x = rd[rd.agent == ag]
        head[key] = f"{int((x.hi < 0).sum())} of {len(x)}"
    head["rdd_olmo"] = rng_(rd[rd.agent == 3].jump, pct=False, nd=2)
    pe = D["peer_effect"][D["peer_effect"].run.isin(zero)]
    head["peer_pos"], head["peer_n"] = int((pe.lo > 0).sum()), len(pe)
    head["peer_qwen"] = rng_(pe[pe.agent == 1]["Yes-No"], pct=False)
    head["peer_granite"] = rng_(pe[pe.agent == 2]["Yes-No"], pct=False)
    head["qwen_meanD"] = rng_(pe[pe.agent == 1]["mean D"], pct=False)
    ne_all = ad[ad.schedule == NE]
    drop = ne_all["AUROC r0"] - ne_all["AUROC r1"]
    head["auroc_drop"] = f"{drop.min():.3f} to {drop.max():.3f}"
    head["mass_min"] = float(ne_all[[f"mean mass r{t}" for t in (0, 1, 2)]].min().min())
    head["mass_drop_max"] = float(
        (ne_all["mean mass r0"] - ne_all[["mean mass r1", "mean mass r2"]].min(axis=1)).max()
    )
    head["olmo_med_l1"] = rng_(ne0[ne0.agent == 3]["median l r1"], pct=False)
    sn = sp0[(sp0["shown previous"] == "No") & (sp0.agent == 2)]["mean dl"]
    head["gran_no_up"] = f"{sn.min():.1f} to +{sn.max():.1f}"
    ro = D["run_overview"]
    ro0 = ro[ro.run.isin(zero)]["vote drift r2-r0 NE"]
    sh = ro[ro.run.isin(shared)]["vote drift r2-r0 NE"]
    nsh = ro[ro.run.isin(zero - shared)]["vote drift r2-r0 NE"]
    head["drift_shared"] = f"{sh.max():+.3f} to {sh.min():+.3f}"
    head["drift_noshared"] = f"{nsh.max():+.3f} to {nsh.min():+.3f}"
    head["drift_all"] = f"{ro0.max():+.3f} to {ro0.min():+.3f}"
    if sqa is not None:
        s = ad[(ad.run == sqa.label) & (ad.schedule == NE)]
        head["auroc_sqa"] = ", ".join(
            f"Agent {int(r.agent)} {r['AUROC r0']:.2f} -> {r['AUROC r1']:.2f}"
            for _, r in s.iterrows()
        )
    if med is not None:
        m = ad[(ad.run == med.label) & (ad.schedule == NE)].set_index("agent")
        w3 = wide(med, NE, 3)
        head["olmo_median_yes"] = float(w3.a1.eq("Yes").mean())
        head["granite_med_01"] = m.loc[2, "flip r0->r1"]
        head["granite_med_12"] = m.loc[2, "flip r1->r2"]
        head["granite_med_02"] = m.loc[2, "flip r0->r2"]

    ex: list[dict] = []
    ports: list[dict] = []
    for r in runs:
        if r.calibration == "none" and r.evidence == "none" and "strata" not in r.name:
            ex += example_prompts(r, 2 if r.dataset == "strategyqa" else 1)
            ports.append(check_v2_port(r))

    tmp = out.with_name(f".{out.name}.tmp-{int(time.time())}")
    (tmp / "tables").mkdir(parents=True)
    try:
        for k, df in D.items():
            df.to_csv(tmp / "tables" / f"{k}.csv", index=False)
        meta = {
            "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "runs": [
                str(r.path.relative_to(REPO)) if r.path.is_relative_to(REPO) else str(r.path)
                for r in runs
            ],
            "n_boot": N_BOOT,
            "rdd_bandwidth": RDD_BANDWIDTH,
            "headline": head,
            "v2_port_check": ports,
            "tables": {k: json.loads(df.to_json(orient="records")) for k, df in D.items()},
        }
        (tmp / "metrics.json").write_text(json.dumps(meta, indent=1, default=str))
        write_summary(tmp, runs, D, ex, ports, head)
        if out.exists():
            raise SystemExit(f"{out} appeared during the run: not overwritten")
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp.rename(out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
