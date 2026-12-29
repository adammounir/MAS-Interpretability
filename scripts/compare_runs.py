"""Paired comparison of finished phase-1 runs on the same questions (P-004 H4a; plan W8).

Reads `config.json` and `long_table.csv` of finished runs of the notebook
`notebooks/debate_phase1_cluster.ipynb` and, for each pair of runs (A, B) (the first run against
each other run, or every pair with --all-pairs), computes paired differences over the questions q
they share:

    round-0 disagreement:   dis_q(B) - dis_q(A), dis_q = 1 if the round-0 answers are not all equal
    vote accuracy, round t: ok_q(B) - ok_q(A), ok_q = 1 if the majority vote of the answers at
                            round t (ties: mean P(Yes) > 0.5, docs/method.md §5.1) equals the gold
                            answer; answers as in the run (offset applied, D-012)

for t = 0 (round-0 vote, shared by every schedule of a run) and t = the decision round, for every
schedule present in both runs. Each difference is the mean over questions with a paired percentile
bootstrap over questions (5000 draws, 95%, seed derive_seed(SEED, "compare", run_a, run_b,
measure)), SEED being the seed of the first run.

Outputs go to `<OUT>/<NAME>/` (`summary.md`, `metrics.json`, `tables/levels.csv`,
`tables/differences.csv`); an existing folder is never overwritten.

Usage:
    python scripts/compare_runs.py results/<run_a> results/<run_b> [results/<run_c> ...] \
        [--name NAME] [--out results/analysis/compare] [--all-pairs] [--intersect] [--round T]
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

N_BOOT = 5000
REPO = Path(__file__).resolve().parents[1]


def derive_seed(base_seed: int, *keys: object) -> int:
    """Same derivation as the notebook: sha256 of the JSON list [base_seed, *keys]."""
    digest = hashlib.sha256(json.dumps([base_seed, *keys], default=str).encode()).digest()
    return int.from_bytes(digest[:8], "little")


def boot_ci(d: np.ndarray, seed: int) -> tuple[float, float, float, int]:
    """Mean of d and its 95% percentile bootstrap interval over questions."""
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


class Run:
    """A finished run: its configuration and per-question outcomes."""

    def __init__(self, folder: Path) -> None:
        cfg_path, lt_path = folder / "config.json", folder / "long_table.csv"
        if not (cfg_path.exists() and lt_path.exists() and (folder / "metrics.json").exists()):
            raise SystemExit(
                f"{folder}: not a finished run (config.json, long_table.csv, metrics.json needed)"
            )
        self.folder = folder
        self.cfg = json.loads(cfg_path.read_text())
        self.name: str = self.cfg["run_name"]
        params = self.cfg["params"]
        self.n_rounds = int(params["N_ROUNDS"])
        self.decision_round = int(params.get("DECISION_ROUND", self.n_rounds - 1))
        lt = pd.read_csv(lt_path)
        self.gold = lt.groupby("question_id")["gold"].first().eq("Yes")
        r0 = lt[(lt["schedule_id"] == "no_exchange") & (lt["round"] == 0)]
        self.disagreement = r0.groupby("question_id")["answer"].nunique().gt(1).astype(float)
        self.vote_ok = self._vote_ok(lt)
        self.schedules: list[str] = list(dict.fromkeys(lt["schedule_id"]))

    @staticmethod
    def _vote_ok(lt: pd.DataFrame) -> pd.Series:
        """1.0 if the majority vote is correct, per (schedule_id, round, question_id)."""
        g = lt.assign(yes=lt["answer"].eq("Yes")).groupby(["schedule_id", "round", "question_id"])
        agg = g.agg(
            yes=("yes", "sum"), n=("yes", "size"), p=("p_yes", "mean"), gold=("gold", "first")
        )
        vote_yes = np.where(2 * agg["yes"] == agg["n"], agg["p"] > 0.5, 2 * agg["yes"] > agg["n"])
        return pd.Series((vote_yes == agg["gold"].eq("Yes")).astype(float), index=agg.index)

    def vote(self, sid: str, t: int, qids: list[str]) -> np.ndarray:
        return self.vote_ok.loc[(sid, t)].reindex(qids).to_numpy(dtype=float)

    def describe(self) -> dict:
        p = self.cfg["params"]
        keys = (
            "DATASET",
            "EVIDENCE",
            "USE_PASSAGE",
            "QUESTION_SET",
            "N_ROUNDS",
            "CALIBRATION",
            "SCHEDULE_SET",
            "AGENT_PERM",
            "PROMPT_VARIANT",
            "BATCH_MODE",
            "SEED",
        )
        return {
            "run": self.name,
            "folder": str(self.folder),
            "config_sha256": self.cfg["config_sha256"],
            "protocol_version": self.cfg["protocol_version"],
            "models": self.cfg["models"],
            "decision_round": self.decision_round,
            **{k: p.get(k) for k in keys},
        }


def common_questions(runs: list[Run], intersect: bool) -> list[str]:
    sets = [set(r.gold.index) for r in runs]
    common = set.intersection(*sets)
    if not intersect and any(s != sets[0] for s in sets):
        raise SystemExit(
            "the runs do not have the same questions "
            f"({[len(s) for s in sets]}, {len(common)} in common); use --intersect to compare "
            "on the common questions"
        )
    qids = sorted(common)
    for r in runs[1:]:
        if not (r.gold.reindex(qids) == runs[0].gold.reindex(qids)).all():
            raise SystemExit(f"{r.name}: gold answers differ from {runs[0].name}")
    return qids


def compare(a: Run, b: Run, qids: list[str], t_dec: int, seed: int) -> list[dict]:
    rows = []

    def add(measure: str, schedule: str, t: int | None, xa: np.ndarray, xb: np.ndarray) -> None:
        m, lo, hi, n = boot_ci(xb - xa, derive_seed(seed, "compare", a.name, b.name, measure))
        rows.append(
            {
                "run A": a.name,
                "run B": b.name,
                "measure": measure,
                "schedule": schedule,
                "round": t,
                "A": float(xa.mean()),
                "B": float(xb.mean()),
                "B - A": m,
                "CI low": lo,
                "CI high": hi,
                "n": n,
            }
        )

    add(
        "disagreement r0",
        "no_exchange",
        0,
        a.disagreement.reindex(qids).to_numpy(float),
        b.disagreement.reindex(qids).to_numpy(float),
    )
    add("vote r0", "no_exchange", 0, a.vote("no_exchange", 0, qids), b.vote("no_exchange", 0, qids))
    if t_dec > 0:
        for sid in [s for s in a.schedules if s in b.schedules]:
            add(
                f"vote r{t_dec} ({sid})",
                sid,
                t_dec,
                a.vote(sid, t_dec, qids),
                b.vote(sid, t_dec, qids),
            )
    return rows


def md_table(df: pd.DataFrame, nd: int = 3) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.astype(object).itertuples(index=False):
        cells = [
            f"{v:.{nd}f}" if isinstance(v, float) else ("" if v is None else str(v)) for v in row
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+", type=Path, help="run folders; the first is the reference")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "analysis" / "compare")
    ap.add_argument(
        "--name", default="", help="output folder name (default: derived from the runs)"
    )
    ap.add_argument("--all-pairs", action="store_true", help="every pair, not only first vs others")
    ap.add_argument("--intersect", action="store_true", help="compare on the common questions")
    ap.add_argument("--round", type=int, default=None, help="decision round (default: the runs')")
    args = ap.parse_args(argv)
    if len(args.runs) < 2:
        raise SystemExit("give at least two run folders")

    runs = [Run(f.resolve()) for f in args.runs]
    if len({r.name for r in runs}) != len(runs):
        raise SystemExit("the same run is given twice")
    t_dec = args.round
    if t_dec is None:
        rounds = {r.decision_round for r in runs}
        if len(rounds) != 1:
            raise SystemExit(
                f"the runs have different decision rounds {sorted(rounds)}: use --round"
            )
        t_dec = rounds.pop()
    if any(not 0 <= t_dec < r.n_rounds for r in runs):
        raise SystemExit(f"round {t_dec} is not in every run")
    qids = common_questions(runs, args.intersect)
    seed = int(runs[0].cfg["params"]["SEED"])

    name = (
        args.name
        or "compare_" + hashlib.sha256(json.dumps([r.name for r in runs]).encode()).hexdigest()[:10]
    )
    out = args.out.resolve() / name
    if out.exists():
        raise SystemExit(f"{out} exists: previous results are never overwritten")

    pairs = (
        list(itertools.combinations(runs, 2))
        if args.all_pairs
        else [(runs[0], r) for r in runs[1:]]
    )
    diffs = pd.DataFrame([row for a, b in pairs for row in compare(a, b, qids, t_dec, seed)])
    levels = pd.DataFrame(
        [
            {
                "run": r.name,
                "n": len(qids),
                "disagreement r0": float(r.disagreement.reindex(qids).mean()),
                "vote r0": float(r.vote("no_exchange", 0, qids).mean()),
                **(
                    {
                        f"vote r{t_dec} ({s})": float(r.vote(s, t_dec, qids).mean())
                        for s in r.schedules
                    }
                    if t_dec > 0
                    else {}
                ),
            }
            for r in runs
        ]
    )

    (out / "tables").mkdir(parents=True)
    diffs.to_csv(out / "tables" / "differences.csv", index=False)
    levels.to_csv(out / "tables" / "levels.csv", index=False)
    meta = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "command": sys.argv,
        "runs": [r.describe() for r in runs],
        "n_questions": len(qids),
        "intersect": args.intersect,
        "decision_round": t_dec,
        "bootstrap_draws": N_BOOT,
        "seed": seed,
        "pairs": "all" if args.all_pairs else "first vs others",
        "differences": json.loads(diffs.to_json(orient="records", force_ascii=False)),
        "levels": json.loads(levels.to_json(orient="records", force_ascii=False)),
    }
    (out / "metrics.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n")
    show = diffs.drop(columns=["schedule", "round"])
    summary = [
        f"# Cross-run comparison `{name}`",
        "",
        f"- {len(runs)} runs, {len(qids)} common questions"
        + (" (intersection)" if args.intersect else " (identical question sets)")
        + f", decision round {t_dec}",
        "- differences B - A paired over questions, 95% percentile bootstrap "
        f"({N_BOOT} draws, seed derive_seed({seed}, 'compare', A, B, measure))",
        "",
        "## Runs",
        md_table(pd.DataFrame([r.describe() for r in runs]).drop(columns=["folder", "models"])),
        "",
        "## Levels",
        md_table(levels),
        "",
        "## Differences",
        md_table(show),
        "",
    ]
    (out / "summary.md").write_text("\n".join(summary), encoding="utf-8")
    print(f"-> {out}")
    print(md_table(show[show["measure"].isin(["disagreement r0", "vote r0"])]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
