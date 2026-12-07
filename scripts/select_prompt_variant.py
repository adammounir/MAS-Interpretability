"""Choose the protocol-v3 prompt variant from the pilot runs, by the rule pre-registered in D-021 /
P-006.

The pilot runs are `<results>/pilot_v3_<variant>_<dataset>/` (main_open, 4-bit, 300 held-out
pilot questions per dataset, no evidence, 3 rounds, full schedule set). Pooled over the
datasets, for each variant:

- M1 = |vote accuracy of no exchange at round 2 - at round 0| (the drift of the reference arm,
  W1);
- M2 = mean over agents, questions and rounds t in {1, 2} of |L_t - L_0| / sd(L_0) under no
  exchange, sd taken per (dataset, agent) over questions at round 0 (L = log-odds of Yes vs No,
  method.md §4.3);
- G = mean |L_1(complete) - L_1(no exchange)| / sd(L_0): sensitivity to the peers' answers;
- mass = mean Yes/No probability mass at rounds >= 1; low_mass = share of those steps with mass
  < 0.5;
- AP = P(answer changes at round 1 | own round-0 answer Yes) - P(same | No), no exchange (anti-
  persistence).

Eligible: round-0 prompts identical to v2 (same prompt hashes); mass >= mass(v2) - 0.005;
low_mass <= low_mass(v2) + 0.01; G >= 0.5 G(v2); M1 <= M1(v2) and M2 < M2(v2). Among the
eligible variants, keep those with M1 within 0.02 of the smallest, then take the smallest M2;
ties: smaller AP, then fewer changes from v2 (v3a < v3b < v3c < v3d). No eligible variant, or v2
missing: v2 stays. Writes `<out>/choice.json` and `<out>/selection.md`, never overwrites.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

VARIANTS = ["v2", "v3a", "v3b", "v3c", "v3d"]
DATASETS = ["boolq", "strategyqa"]
N_SCHEDULES, N_ROUNDS, N_AGENTS = 13, 3, 3


def load(results: Path, variant: str) -> pd.DataFrame | None:
    frames = []
    for ds in DATASETS:
        path = results / f"pilot_v3_{variant}_{ds}" / "long_table.csv"
        if not path.exists():
            return None
        df = pd.read_csv(path)
        n_q = df["question_id"].nunique()
        if len(df) != n_q * N_SCHEDULES * N_ROUNDS * N_AGENTS:  # unfinished run
            return None
        frames.append(df.assign(dataset=ds))
    return pd.concat(frames, ignore_index=True)


def vote_acc(df: pd.DataFrame, sid: str, r: int) -> float:
    d = df[(df.schedule_id == sid) & (df["round"] == r)]
    yes = (d.answer == "Yes").groupby(d.question_id).sum()
    gold = d.groupby("question_id").gold.first()
    return float(((yes >= 2).map({True: "Yes", False: "No"}) == gold).mean())


def metrics(df: pd.DataFrame) -> dict:
    ne = df[df.schedule_id == "no_exchange"]
    lo = ne.pivot_table(
        index=["dataset", "agent", "question_id"], columns="round", values="logodds"
    )
    sd = lo[0].groupby(level=["dataset", "agent"]).transform("std")
    m2 = float(pd.concat([(lo[t] - lo[0]).abs() / sd for t in (1, 2)]).mean())
    co = df[(df.schedule_id == "complete") & (df["round"] == 1)].set_index(
        ["dataset", "agent", "question_id"]
    )
    g = float(((co.logodds - lo[1]).abs() / sd).mean())
    ans = ne.pivot_table(
        index=["dataset", "agent", "question_id"], columns="round", values="answer", aggfunc="first"
    )
    flip = ans[1] != ans[0]
    later = df[df["round"] >= 1]
    r0 = df[df["round"] == 0].drop_duplicates(["dataset", "agent", "question_id"])
    return {
        "M1": abs(vote_acc(df, "no_exchange", 2) - vote_acc(df, "no_exchange", 0)),
        "M2": m2,
        "G": g,
        "mass": float(later["mass"].mean()),
        "low_mass": float((later["mass"] < 0.5).mean()),
        "AP": float(flip[ans[0] == "Yes"].mean() - flip[ans[0] == "No"].mean()),
        "acc_r0": vote_acc(df, "no_exchange", 0),
        "acc_r2_none": vote_acc(df, "no_exchange", 2),
        "r0_prompts": set(zip(r0.dataset, r0.agent, r0.question_id, r0.prompt_sha, strict=True)),
    }


def choose(ms: dict[str, dict]) -> tuple[str, dict[str, str]]:
    notes: dict[str, str] = {}
    if "v2" not in ms:
        return "v2", {"v2": "missing: fallback to v2"}
    b = ms["v2"]
    eligible = []
    for v in VARIANTS[1:]:
        if v not in ms:
            notes[v] = "missing or unfinished"
            continue
        m = ms[v]
        fails = [
            name
            for name, ok in [
                ("round-0 prompts differ", m["r0_prompts"] == b["r0_prompts"]),
                ("mass", m["mass"] >= b["mass"] - 0.005),
                ("low_mass", m["low_mass"] <= b["low_mass"] + 0.01),
                ("G", m["G"] >= 0.5 * b["G"]),
                ("M1", m["M1"] <= b["M1"]),
                ("M2", m["M2"] < b["M2"]),
            ]
            if not ok
        ]
        notes[v] = "eligible" if not fails else "not eligible: " + ", ".join(fails)
        if not fails:
            eligible.append(v)
    if not eligible:
        return "v2", notes
    best = min(ms[v]["M1"] for v in eligible)
    near = [v for v in eligible if ms[v]["M1"] <= best + 0.02]
    pick = min(near, key=lambda v: (ms[v]["M2"], ms[v]["AP"], VARIANTS.index(v)))
    return pick, notes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("results/pilot_v3"))
    args = ap.parse_args()
    choice_path = args.out / "choice.json"
    if choice_path.exists():
        print(json.loads(choice_path.read_text())["variant"])
        return
    ms = {v: metrics(df) for v in VARIANTS if (df := load(args.results, v)) is not None}
    pick, notes = choose(ms)
    cols = ["M1", "M2", "G", "mass", "low_mass", "AP", "acc_r0", "acc_r2_none"]
    rows = [
        f"| {v} | "
        + " | ".join(f"{ms[v][c]:.4f}" for c in cols)
        + f" | {notes.get(v, 'reference')} |"
        for v in VARIANTS
        if v in ms
    ]
    md = "\n".join(
        [
            f"# Protocol-v3 prompt selection (D-021, P-006)\n\nChosen variant: **{pick}**\n",
            "| variant | " + " | ".join(cols) + " | status |",
            "|" + "---|" * (len(cols) + 2),
            *rows,
            *[f"\n- {v}: {n}" for v, n in notes.items() if v not in ms],
        ]
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "selection.md").write_text(md + "\n")
    out = {"variant": pick, "notes": notes, "metrics": {v: {c: ms[v][c] for c in cols} for v in ms}}
    choice_path.write_text(json.dumps(out, indent=1, default=lambda x: float(np.asarray(x))) + "\n")
    print(pick)


def safe_main() -> None:
    """main(); on any error, print v2 (the pre-registered default) and record the error, so that the evaluation
    jobs still run with protocol v2 rather than fail."""
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        out = Path("results/pilot_v3")
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "selection_error.txt", "a") as f:
            f.write(f"{type(exc).__name__}: {exc}; fell back to v2\n")
        print("v2")


if __name__ == "__main__":
    sys.exit(safe_main())
