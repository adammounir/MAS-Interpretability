"""Continuous belief shift (P-005): how much an exchange moves P(Yes), beyond the answers it flips.

Reads the `long_table.csv` and `config.json` of finished phase-1 runs (notebook
`debate_phase1_cluster.ipynb`) and writes, for each run, a folder `<OUT>/<run_name>/` with
`tables/*.csv`, `summary.md` and `metrics.json`. An existing output folder is never overwritten.

Definitions (docs/decisions.md, P-005), for agent i, question q, schedule s, final round T:
    p~ = sigmoid(log-odds - b_i)   (b_i: offset applied in the run, 0 unless CALIBRATION asks)
    dp = p~_T(s) - p~_T(no exchange)
    toward gold:              g_q * dp  (g_q = +1 if the gold answer is Yes, -1 otherwise)
    toward round-0 majority:  m_q * dp  (m_q = +1 if the round-0 majority is Yes, -1 otherwise)
    size:                     |dp|
Per question, the mean over the agents; then the mean over questions with a paired percentile
bootstrap over questions (5000 draws, 95%, seed derive_seed(SEED, "belief-shift", run, key)).
Strata come from the run's own round-0 answers (shared by all schedules, before any exchange):
unanimous / contested, and unanimous-correct / unanimous-wrong.

Usage:
    python scripts/belief_shift.py results/<run_a> [results/<run_b> ...] \
        [--out results/analysis/belief_shift]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

N_BOOT = 5000
ROTATED_FAMILIES = ("chain", "star", "broadcast")
MEASURES = ("toward gold", "toward r0 majority", "size")


def derive_seed(base_seed: int, *keys: object) -> int:
    """Same derivation as the notebook: sha256 of the JSON list [base_seed, *keys]."""
    digest = hashlib.sha256(json.dumps([base_seed, *keys], default=str).encode()).digest()
    return int.from_bytes(digest[:8], "little")


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def boot_ci(d: np.ndarray, seed: int) -> tuple[float, float, float, int]:
    d = np.asarray(d, dtype=float)
    if len(d) == 0:
        return float("nan"), float("nan"), float("nan"), 0
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(N_BOOT, len(d)))].mean(1)
    return (
        float(d.mean()),
        float(np.percentile(means, 2.5)),
        float(np.percentile(means, 97.5)),
        len(d),
    )


def load_run(folder: Path) -> tuple[dict, pd.DataFrame]:
    cfg_path, lt_path = folder / "config.json", folder / "long_table.csv"
    if not (cfg_path.exists() and lt_path.exists() and (folder / "metrics.json").exists()):
        raise SystemExit(
            f"{folder}: not a finished run (config.json, long_table.csv, metrics.json needed)"
        )
    return json.loads(cfg_path.read_text()), pd.read_csv(lt_path)


def analyse(folder: Path, out_root: Path) -> Path:
    cfg, lt = load_run(folder)
    run, seed = cfg["run_name"], int(cfg["params"]["SEED"])
    out = out_root / run
    if out.exists():
        raise SystemExit(f"{out} exists: previous results are never overwritten")
    rounds = sorted(lt["round"].unique())
    final = int(rounds[-1])
    if final == 0:
        raise SystemExit(f"{run}: round 0 only, no exchange to analyse")

    lt = lt.assign(p_cal=sigmoid(lt["logodds"] - lt["offset"]))
    qids = sorted(lt["question_id"].unique())
    agents = sorted(lt["agent"].unique())
    gold = (
        lt.drop_duplicates("question_id").set_index("question_id")["gold"].reindex(qids).eq("Yes")
    )
    g = np.where(gold.to_numpy(), 1.0, -1.0)

    ne = lt[lt["schedule_id"] == "no_exchange"]
    r0 = (
        ne[ne["round"] == 0]
        .pivot(index="question_id", columns="agent", values="answer")
        .reindex(qids)
    )
    yes0 = (r0 == "Yes").to_numpy()
    p0 = (
        ne[ne["round"] == 0]
        .pivot(index="question_id", columns="agent", values="p_yes")
        .reindex(qids)
    )
    n_yes, n_ag = yes0.sum(1), yes0.shape[1]
    maj = np.where(
        2 * n_yes == n_ag, p0.mean(axis=1).to_numpy() > 0.5, 2 * n_yes > n_ag
    )  # notebook tie rule
    m = np.where(maj, 1.0, -1.0)
    unanimous = (n_yes == 0) | (n_yes == n_ag)
    strata = {
        "all": np.ones(len(qids), bool),
        "unanimous": unanimous,
        "contested": ~unanimous,
        "unanimous correct": unanimous & (maj == gold.to_numpy()),
        "unanimous wrong": unanimous & (maj != gold.to_numpy()),
    }

    def final_p(sid: str) -> np.ndarray:
        x = lt[(lt["schedule_id"] == sid) & (lt["round"] == final)]
        return (
            x.pivot(index="question_id", columns="agent", values="p_cal")
            .reindex(qids)[agents]
            .to_numpy()
        )

    sched = lt[["schedule_id", "schedule", "rotation"]].drop_duplicates().set_index("schedule_id")
    p_ne = final_p("no_exchange")
    dp = {sid: final_p(sid) - p_ne for sid in sched.index if sid != "no_exchange"}

    def per_question(d: np.ndarray) -> dict[str, np.ndarray]:  # mean over agents
        return {
            "toward gold": (g[:, None] * d).mean(1),
            "toward r0 majority": (m[:, None] * d).mean(1),
            "size": np.abs(d).mean(1),
        }

    targets = [(sid, sid, "schedule", per_question(d)) for sid, d in dp.items()]
    for fam in ROTATED_FAMILIES:
        group = [
            sid for sid in dp if sched.loc[sid, "schedule"] == fam and sched.loc[sid, "rotation"]
        ]
        if len(group) > 1:
            pq = [per_question(dp[sid]) for sid in group]
            targets.append(
                (
                    f"{fam} (mean of {len(group)} rotations)",
                    f"{fam}-rotations",
                    "mean over rotations",
                    {k: np.mean([x[k] for x in pq], axis=0) for k in MEASURES},
                )
            )

    rows = []
    for label, key, kind, pq in targets:
        for st, mask in strata.items():
            row = {"schedule": label, "kind": kind, "stratum": st, "n": int(mask.sum())}
            for meas in MEASURES:
                mu, lo, hi, _ = boot_ci(
                    pq[meas][mask], derive_seed(seed, "belief-shift", run, key, st, meas)
                )
                row.update({meas: mu, f"CI low ({meas})": lo, f"CI high ({meas})": hi})
            rows.append(row)
    table = pd.DataFrame(rows)

    # per agent, complete vs no exchange (descriptive, no interval)
    arows = []
    if "complete" in dp:
        d = dp["complete"]
        for k, a in enumerate(agents):
            model = lt.loc[lt["agent"] == a, "model"].iloc[0]
            for st, mask in strata.items():
                arows.append(
                    {
                        "agent": int(a),
                        "model": model,
                        "stratum": st,
                        "n": int(mask.sum()),
                        "toward gold": float((g * d[:, k])[mask].mean()) if mask.any() else None,
                        "toward r0 majority": float((m * d[:, k])[mask].mean())
                        if mask.any()
                        else None,
                        "size": float(np.abs(d[:, k])[mask].mean()) if mask.any() else None,
                    }
                )
    by_agent = pd.DataFrame(arows)

    tmp = out.with_name(out.name + ".partial")  # renamed at the end: no half-written folder
    (tmp / "tables").mkdir(parents=True, exist_ok=True)
    table.to_csv(tmp / "tables" / "belief_shift.csv", index=False)
    by_agent.to_csv(tmp / "tables" / "belief_shift_complete_by_agent.csv", index=False)

    def fmt(v: object) -> str:
        return f"{v:+.3f}" if isinstance(v, float) and np.isfinite(v) else str(v)

    def md(df: pd.DataFrame) -> str:
        cols = list(df.columns)
        lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        lines += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
        return "\n".join(lines)

    main = table[(table["schedule"] == "complete")]
    short = ["schedule", "stratum", "n"] + [
        c for meas in MEASURES for c in (meas, f"CI low ({meas})", f"CI high ({meas})")
    ]
    counts = {st: int(mask.sum()) for st, mask in strata.items()}
    summary = [
        f"# Belief shift (P-005): `{run}`",
        "",
        f"- source `{folder}`; final round {final}; offsets applied as in the run; "
        f"{len(qids)} questions, {len(agents)} agents",
        f"- strata from this run's round-0 answers: {counts}",
        "- dp = p~_T(schedule) − p~_T(no exchange), p~ = sigmoid(log-odds − offset); "
        "per question, mean over agents; paired bootstrap over questions, 95%, 5000 draws",
        "- toward gold = g·dp, toward r0 majority = m·dp, size = |dp| (probability units)",
        "",
        "## Complete vs no exchange",
        md(main[short]) if len(main) else "(no complete schedule)",
        "",
        "## Complete vs no exchange, by agent (no interval)",
        md(by_agent) if len(by_agent) else "(no complete schedule)",
        "",
        "## All schedules (exploratory)",
        md(table[short]),
        "",
    ]
    (tmp / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    metrics = {
        "run_id": run,
        "source": str(folder),
        "config_sha256": cfg["config_sha256"],
        "final_round": final,
        "strata": counts,
        "n_boot": N_BOOT,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "complete": json.loads(main.to_json(orient="records")),
        "table": json.loads(table.to_json(orient="records")),
        "by_agent": json.loads(by_agent.to_json(orient="records")),
    }
    (tmp / "metrics.json").write_text(json.dumps(metrics, indent=1, ensure_ascii=False) + "\n")
    tmp.rename(out)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+", type=Path, help="finished run folders")
    ap.add_argument("--out", type=Path, default=Path("results/analysis/belief_shift"))
    args = ap.parse_args(argv)
    for folder in args.runs:
        print("->", analyse(folder.resolve(), args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
