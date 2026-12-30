"""P-015 (docs/decisions.md): credits that do not write B's message again, compared with the total
effect obtained by writing it again.

A is removed (deleted, or swapped with A0). What would C read from B? Two cases, by coupling the two
worlds (B with A, B without A) on the *answer* that B gives, not on its exact words:

    B gives the same answer (probability rho)   its message is kept: only A's direct effect is lost
    B gives another answer                      its message is lost too

    credit = v(A, B) - [rho v(x, B) + (1 - rho) v(x, other)],   x = nothing (deletion) or A0 (swap)

Methods (name: rho, `other`):
    soft_none     min(1, P(answer | B without A) / P(answer | B with A)); no second message
    hard_none     1 if B's bare answer is the same with and without A, else 0; no second message
    hard_answer   the same rho; the bare answer that B gives without A
`soft_none` only scores a saved answer. The two others ask B for a new answer, without its reason:
they are a short re-run of B.
P(answer) and the bare answer come from one reading of B's prompt; its reason is not written again.
rho = 1 gives the frozen credit; rho = 0 with the full message written again gives the total effect.
"""

from __future__ import annotations

import zlib
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from masinterp.metrics.stats import cluster_bootstrap, interval
from masinterp.relay import REREAD, cell_path, given_answer, message_text, read_jsonl
from masinterp.relay_analysis import Cells, Columns, _col, _norm, load_run, value_function
from masinterp.trios import T975, fieller, mean_interval, q_verdict

CANDIDATES = ("soft_none", "hard_none", "hard_answer")
# competitors: the deletion estimate of P-010, and B's bare answer used in every case, no coupling
METHODS = ("frozen", "composed", *CANDIDATES, "answer_only")
# B's message; then, in the world without A: what C reads of A, B's message written again, its bare
# answer. Last: the log-probability of B's answer with A.
ARMS = {
    "deletion": ("B", (), "B_solo", "Bans", "Bans_A"),
    "informed": ("Bb", (), "B_ind", "Bbans", "Bbans_A"),
    "swap": ("B", ("A0",), "B0", "Bans0", "Bans_A"),
}


def half(qid: str) -> str:
    """Questions `seen` when a method was looked for on 2026-12-30, also used to choose one; or
    `held_out`: never used for either."""
    return "held_out" if zlib.crc32(qid.encode()) % 2 else "seen"


def reading_gap(cells: Path, mode: str) -> tuple[float, float]:
    """Mean |new - saved| reading of C on (A, B), log-odds or probability, and the most accepted in
    the test before the runs (the limits of P-014)."""
    key = "logodds" if mode == "yesno" else "logp"
    old, new = (
        np.array([r[key] for r in read_jsonl(cell_path(cells, "reason", x))])
        for x in ("C|A+B", REREAD)
    )
    if mode == "yesno":
        return float(np.abs(new - old).mean()), 0.25
    return float(np.abs(np.exp(new) - np.exp(old)).mean()), 0.02


def same_answer(a: str, b: str) -> bool:
    """Equal without case, punctuation and articles, or one contained in the other (whole words)."""
    x, y = _norm(a), _norm(b)
    return bool(x and y) and (f" {x} " in f" {y} " or f" {y} " in f" {x} ")


def coupling(mode: str, cells: Cells, message: str, bare: str, bare_a: str) -> dict[str, Any]:
    """rho per question, soft and hard."""
    if mode == "yesno":
        with_a, without = _col(cells, message, "logodds"), _col(cells, bare, "logodds")
        s = np.where(with_a > 0, 1.0, -1.0)  # "No." at 0, as in `message_text`
        # log P(answer) = -log(1 + exp(-s x))
        d = np.logaddexp(0, -s * with_a) - np.logaddexp(0, -s * without)
        return {"soft": np.exp(np.minimum(d, 0.0)), "hard": ((with_a > 0) == (without > 0)) * 1.0}
    known = np.array([bool(_norm(given_answer(r["text"]))) for r in cells[message]])
    said, again = ([given_answer(r["text"]) for r in cells[c]] for c in (bare_a, bare))
    d = _col(cells, bare, "logp") - _col(cells, bare_a, "logp")
    return {
        "soft": np.exp(np.minimum(d, 0.0)) * known,  # no answer to compare: treated as changed
        "hard": np.array([same_answer(x, y) for x, y in zip(said, again, strict=True)]) * 1.0,
    }


def coupled_columns(folder: Path, scale: str) -> tuple[list[dict[str, Any]], Columns]:
    design, items, cells = load_run(folder, "reason")
    v = value_function(design, cells, scale)
    out: Columns = {}
    for arm, (b, x, again, bare, bare_a) in ARMS.items():
        full, kept, none, other = v("A", b), v(*x, b), v(*x), v(*x, bare)
        te = full - v(*x, again)
        rho = coupling(design.mode, cells, b, bare, bare_a)
        est = {
            "frozen": full - kept,
            "soft_none": full - (rho["soft"] * kept + (1 - rho["soft"]) * none),
            "hard_none": full - (rho["hard"] * kept + (1 - rho["hard"]) * none),
            "hard_answer": full - (rho["hard"] * kept + (1 - rho["hard"]) * other),
            "answer_only": full - other,
        }
        if arm != "swap":  # composed_shapley of P-010 (`docs/method.md` §7.3), a deletion estimate
            d = _col(cells, f"{b}~", "logp") - _col(cells, f"{b}~A", "logp")
            share = 1 - np.exp(np.minimum(d, 0.0))
            a_only = v("A")
            shap_a = ((full - kept) + (a_only - none)) / 2
            shap_b = ((full - a_only) + (kept - none)) / 2
            est["composed"] = shap_a + share * shap_b
        out[f"te.{arm}"] = te
        out[f"rho.soft.{arm}"], out[f"rho.hard.{arm}"] = rho["soft"], rho["hard"]
        for m, e in est.items():
            out[f"credit.{m}.{arm}"] = e
            out[f"error.{m}.{arm}"] = e - te
            out[f"abs.{m}.{arm}"] = np.abs(e - te)
        out[f"changed.{arm}"] = np.abs(te - est["frozen"])
        if design.mode == "yesno":
            # the same prompt read twice, in the source run and in this one
            out[f"reread.{arm}"] = np.abs(
                _col(cells, again, "logodds") - _col(cells, bare, "logodds")
            )
            r = (_col(cells, again, "logodds") > 0) == (_col(cells, bare, "logodds") > 0)
        else:
            r = np.array([same_answer(given_answer(p["text"]), given_answer(q["text"]))
                          for p, q in zip(cells[again], cells[bare], strict=True)])  # fmt: skip
        out[f"bare_is_full.{arm}"] = r * 1.0  # the bare answer is that of B's message run again
        for name, c in (
            ("full", again),
            ("bare", bare),
        ):  # what B has to write in the world without A
            out[f"words.{name}.{arm}"] = np.array(
                [len(message_text(r, "reason").split()) for r in cells[c]]
            )
    if design.mode == "open":
        for arm, m, a in (("deletion", "B", "Bans_A"), ("informed", "Bb", "Bbans_A")):
            out[f"bare_is_said.{arm}"] = np.array([
                same_answer(given_answer(x["text"]), given_answer(y["text"]))
                for x, y in zip(cells[m], cells[a], strict=True)
            ])  # fmt: skip
    out["drift"] = v("A", "B.p015") - v("A", "B")
    # the second reader never read A: rho = 1 by construction, so the frozen and coupled credits are
    # the total effect there; the composed credit gives A half of what it shares with B_ind
    second = {
        "swap": v("A", "B_ind") - v("A0", "B_ind"),
        "deletion": v("A", "B_ind") - v("B_ind"),
    }
    for arm, x in second.items():
        out[f"d_te.{arm}"] = out[f"te.{arm}"] - x
        for m in ("frozen", *CANDIDATES):
            out[f"d_credit.{m}.{arm}"] = out[f"credit.{m}.{arm}"] - x
        if arm == "deletion":
            own = (x + v("A") - v()) / 2
            out[f"d_credit.composed.{arm}"] = out[f"credit.composed.{arm}"] - own
    return items, {k: np.asarray(x, dtype=float) for k, x in out.items()}


def keep_half(
    items: Sequence[dict], cols: Columns, which: str, drop: Collection[str] = ()
) -> tuple[list[dict], Columns]:
    """`drop`: evidence texts of seen questions (BoolQ has several questions on some passages)."""
    ok = np.array([half(it["qid"]) == which and it["cluster"] not in drop for it in items])
    return [it for it, k in zip(items, ok, strict=True) if k], {k: x[ok] for k, x in cols.items()}


def with_gains(cols: Columns, method: str) -> Columns:
    """Below 0: the chosen method is closer to the total effect, question by question."""
    out = dict(cols)
    for arm in ARMS:
        for m in ("frozen", "composed", "answer_only"):
            if f"abs.{m}.{arm}" in cols:
                out[f"gain.{m}.{arm}"] = cols[f"abs.{method}.{arm}"] - cols[f"abs.{m}.{arm}"]
    return out


def ratios(names: Sequence[str]) -> dict[str, tuple[str, str]]:
    out = {"drift": ("drift", "te.deletion")}
    for arm in ARMS:
        unit = "te.swap" if arm == "swap" else "te.deletion"  # as in P-010
        for m in METHODS:
            for k in ("error", "abs"):
                if f"{k}.{m}.{arm}" in names:
                    out[f"{k}.{m}.{arm}"] = (f"{k}.{m}.{arm}", unit)
            if f"d_credit.{m}.{arm}" in names:
                out[f"Q.{m}.{arm}"] = (f"d_credit.{m}.{arm}", f"d_te.{arm}")
    return out


def rotations(parts: Sequence[tuple[list[dict], Columns]], n_boot: int, seed: int) -> dict:
    """Rows of the runs together, intervals over evidence texts."""
    names = list(parts[0][1])
    x = np.concatenate([np.column_stack([c[k] for k in names]) for _, c in parts])
    clusters = [it["cluster"] for items, _ in parts for it in items]
    est, draws = cluster_bootstrap(x, clusters, n_boot, seed)
    at = {k: j for j, k in enumerate(names)}
    out: dict[str, Any] = {
        "rows": len(x),
        "means": {k: {"mean": float(est[j]), "ci95": interval(draws[:, j])} for k, j in at.items()},
        "ratios": {},
    }
    for k, (num, den) in ratios(names).items():
        with np.errstate(divide="ignore", invalid="ignore"):
            path = draws[:, at[num]] / draws[:, at[den]]
            out["ratios"][k] = {
                "value": float(est[at[num]] / est[at[den]]),
                "ci95": interval(path),
            }
    return out


def trios(parts: Sequence[tuple[list[dict], Columns]]) -> dict[str, Any]:
    """The trio is the unit: one mean per trio, Fieller's intervals for ratios (P-011)."""
    means = [{k: float(x.mean()) for k, x in c.items()} for _, c in parts]
    if len(means) - 1 not in T975:
        raise ValueError(f"{len(means)} trios")
    out: dict[str, Any] = {
        "units": len(means),
        "rows": [len(items) for items, _ in parts],
        "means": {k: mean_interval([m[k] for m in means]) for k in means[0]},
        "ratios": {},
        "per_trio": means,
    }
    for k, (num, den) in ratios(list(means[0])).items():
        value, ci = fieller([m[num] for m in means], [m[den] for m in means])
        out["ratios"][k] = {"value": value, "ci95": ci}
    return out


def choose(seen: Mapping[str, dict[str, Any]]) -> dict[str, Any]:
    """The candidate with the smallest absolute error per question, in units of the total effect
    of the relay arm, averaged over datasets and the two deletion arms. First one if equal."""
    score = {
        m: float(np.mean([s["ratios"][f"abs.{m}.{arm}"]["value"]
                          for s in seen.values() for arm in ("deletion", "informed")]))
        for m in CANDIDATES
    }  # fmt: skip
    return {"method": min(CANDIDATES, key=lambda m: score[m]), "score": score}


def verdicts(s: dict[str, Any], method: str, d: Mapping[str, float]) -> dict[str, Any]:
    """The six conditions of H2 (P-010) with the old composed credit as second competitor, then the
    questions of the central finding, asked of the repaired credit."""
    r, m = s["ratios"], s["means"]
    te_ok, drift = m["te.deletion"]["ci95"][0] > 0, r["drift"]["ci95"]

    def unbiased(arm: str, base: str) -> bool:
        ci = r[f"error.{method}.{arm}"]["ci95"]
        return bool(m[base]["ci95"][0] > 0 and ci and -d["bias"] < ci[0] and ci[1] < d["bias"])

    parts = {}
    for arm in ("deletion", "informed"):
        parts[f"{arm}.unbiased"] = unbiased(arm, "te.deletion")
        for c in ("frozen", "composed"):
            parts[f"{arm}.closer_than_{c}"] = m[f"gain.{c}.{arm}"]["ci95"][1] < 0
    swap = {
        "unbiased": unbiased("swap", "te.swap"),
        "closer_than_frozen": m["gain.frozen.swap"]["ci95"][1] < 0,
    }
    q = {
        f"{name}.{arm}": q_verdict(
            r[f"Q.{name}.{arm}"]["ci95"], m[f"d_te.{arm}"]["ci95"][0], dict(d)
        )
        for arm in ("swap", "deletion")
        for name in ("frozen", method)
    }
    closer = all(v for k, v in parts.items() if "closer" in k)
    return {
        "repair": "not_testable" if not te_ok
        else "supported" if all(parts.values())
        else "closer_but_biased" if closer
        else "not_supported",
        "readings_agree": bool(drift and -d["drift"] < drift[0] and drift[1] < d["drift"]),
        "coupling_adds": {  # to the bare answer alone, which has the same information
            arm: m[f"gain.answer_only.{arm}"]["ci95"][1] < 0 for arm in ("deletion", "informed")
        },
        "parts": parts, "swap": swap, "Q": q,
    }  # fmt: skip
