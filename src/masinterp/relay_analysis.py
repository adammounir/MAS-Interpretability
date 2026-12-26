"""Effects, credits and recovered shares for the relay designs (P-007, P-008).

Value v of a reading of C. Yes/no: log-odds signed toward A's own answer, which is fixed before C
reads anything. Open answers: probability of the target string. The other scale (probability,
log-probability) is the pre-registered sensitivity analysis.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from masinterp.attribution.subsets import all_subsets, leave_one_out, shapley
from masinterp.metrics.stats import cluster_bootstrap, interval
from masinterp.relay import DESIGNS, Design, cell_path, final_name

Cells = Mapping[str, list[dict[str, Any]]]
Value = Callable[..., np.ndarray]
Columns = dict[str, np.ndarray]

# setting: credits compared with "<setting>.te"
CREDITS = {
    "swap": ("frozen", "shapley"),
    "deletion": ("frozen", "shapley", "redundant", "composed_loo", "composed_shapley",
                 "pass_all_loo", "pass_all_shapley"),
    "deep": ("frozen",),
    "source": ("frozen", "shapley"),
}  # fmt: skip


def load_run(folder: Path, channel: str) -> tuple[Design, list[dict[str, Any]], Cells]:
    cfg = json.loads((folder / "config.resolved.json").read_text())
    items = [json.loads(x) for x in (folder / "items.jsonl").read_text().splitlines()]
    design = DESIGNS[cfg["design"]]
    if design.sha256() != cfg["design_sha256"]:
        raise ValueError(f"{folder}: made by another version of the design")
    cells = {
        c.name: [
            json.loads(x)
            for x in cell_path(folder / "cells", channel, c.name).read_text().splitlines()
        ]
        for c in design.cells
    }
    return design, items, cells


def _col(cells: Cells, name: str, key: str) -> np.ndarray:
    return np.array([r[key] for r in cells[name]], dtype=float)


def value_function(design: Design, cells: Cells, scale: str) -> Value:
    if design.mode == "yesno":
        sign = np.where(_col(cells, "A", "logodds") > 0, 1.0, -1.0)

        def v(*reads: str) -> np.ndarray:
            x = sign * _col(cells, final_name(*reads), "logodds")
            return x if scale == "log" else 1 / (1 + np.exp(-x))

    else:

        def v(*reads: str) -> np.ndarray:
            x = _col(cells, final_name(*reads), "logp")
            return x if scale == "log" else np.exp(x)

    return v


def swap_effects(v: Value, a: str, b: str, a0: str, b0: str) -> Columns:
    """A -> A0. TE re-runs B; the frozen credit keeps it. TE = frozen + relayed effect given A0."""
    full, frozen, fresh, none = v(a, b), v(a0, b), v(a, b0), v(a0, b0)
    te, direct, te_relay = full - none, full - frozen, full - fresh
    return {
        "te": te,
        "frozen": direct,
        # baseline (A0, B0): the credits of A and B sum to TE, so 0.5 means equal credit.
        # It needs B0, which a method that only sees C's input does not have.
        "shapley": ((full - frozen) + (fresh - none)) / 2,
        "te_relay": te_relay,  # B -> B0 with A kept: nothing after B but C
        "direct_given_b0": fresh - none,
        "interaction": full - frozen - fresh + none,
        # the frozen credits rank the relay first although the source matters more
        "misranked": (direct < te_relay) & (te > te_relay),
        "opposite": direct * (te - direct) < 0,
        "abs_error": np.abs(te - direct),
        "abs_te": np.abs(te),
    }


def relay_share(cells: Cells) -> np.ndarray:
    """Local attribution of B's message to A: 1 - P(message | A deleted) / P(message | B's input),
    clipped to [0, 1]. Uses recorded messages only."""
    return 1 - np.exp(np.minimum(_col(cells, "B~", "logp") - _col(cells, "B~A", "logp"), 0.0))


def deletion_effects(v: Value, share: np.ndarray) -> Columns:
    """Deletion of A (§7.2) and estimates of TE that do not re-run any agent (§7.3)."""
    values = {s: v(*(u for u in ("A", "B") if u in s)) for s in all_subsets(("A", "B"))}
    loo, shap = leave_one_out(values, ("A", "B")), shapley(values, ("A", "B"))
    te = values[frozenset("AB")] - v("B_solo")
    out = {
        "te": te,
        "frozen": loo["A"],
        "shapley": shap["A"],
        # Shapley credit of A if B were a perfect duplicate of A for C
        "redundant": (values[frozenset("AB")] - values[frozenset()]) / 2,
        "composed_loo": loo["A"] + share * loo["B"],
        "composed_shapley": shap["A"] + share * shap["B"],
        "pass_all_loo": loo["A"] + loo["B"],
        "pass_all_shapley": shap["A"] + shap["B"],
        "b_solo_push": v("B_solo") - values[frozenset()],
        "direct_given_b_solo": v("A", "B_solo") - v("B_solo"),
    }
    for m in ("frozen", "shapley", "composed_loo", "composed_shapley", "pass_all_loo",
              "pass_all_shapley"):  # fmt: skip
        out[f"abs_error_{m}"] = np.abs(te - out[m])
    return out


def _norm(s: str) -> str:
    s = re.sub(r"\b(a|an|the)\b", " ", re.sub(r"[^\w\s]", " ", s.lower()))
    return " ".join(s.split())


def contains(text: str, answers: Sequence[str]) -> bool:
    t = f" {_norm(text)} "
    return any(_norm(a) and f" {_norm(a)} " in t for a in answers)


def effects(design: Design, items: Sequence[dict], cells: Cells, scale: str) -> Columns:
    v = value_function(design, cells, scale)
    parts = {
        "swap": swap_effects(v, "A", "B", "A0", "B0"),
        "deletion": deletion_effects(v, relay_share(cells)),
    }
    out: Columns = {}
    if design.mode == "yesno":
        parts["deep"] = {
            "te": v("A", "B", "D") - v("A0", "B0", "D0"),
            "frozen": v("A", "B", "D") - v("A0", "B", "D"),
        }
        parts["indep"] = {"frozen": v("A", "B_ind") - v("A0", "B_ind")}  # = TE: B never read A
        stance = {k: _col(cells, k, "logodds") > 0 for k in ("A", "A0", "B", "B0", "B_ind")}
        yes = {r: _col(cells, final_name(*r), "logodds") > 0
               for r in (("A", "B"), ("A0", "B"), ("A0", "B0"))}  # fmt: skip
        out["flip.rerun"] = yes["A", "B"] != yes["A0", "B0"]
        out["flip.frozen"] = yes["A", "B"] != yes["A0", "B"]
        out["is.a0_agrees"] = stance["A0"] == stance["A"]
        out["is.b0_agrees"] = stance["B0"] == stance["A"]
        out["is.b_same_as_ind"] = stance["B"] == stance["B_ind"]
        out["is.a_correct"] = stance["A"] == np.array([it["gold"] for it in items])
    else:
        parts["source"] = swap_effects(v, "S", "Bs", "A0", "Bs0")
        ok = {
            n: np.array([contains(r["text"], [it["target"], *it["aliases"]])
                         for r, it in zip(cells[n], items, strict=True)])
            for n in ("A", "B", "B0", *(c.name for c in design.cells if c.kind == "final"))
        }  # fmt: skip
        for n, x in ok.items():
            out[f"correct.{n}"] = x
        # lexical provenance: credit the first message that contains the answer
        out["lexical.first_is_source"] = ok["A"]
        out["lexical.first_is_relay"] = ~ok["A"] & ok["B"]
    if "text" in cells["A"][0]:
        out["copy.exact"] = np.array(
            [
                _norm(x["text"]) == _norm(y["text"])
                for x, y in zip(cells["A"], cells["B"], strict=True)
            ]
        )
        for n in ("A", "B"):
            out[f"truncated.{n}"] = _col(cells, n, "truncated")
    for setting, cols in parts.items():
        out |= {f"{setting}.{k}": x for k, x in cols.items()}
    return {k: np.asarray(x, dtype=float) for k, x in out.items()}


def summarize(
    folders: Sequence[Path],
    channel: str,
    scale: str,
    n_boot: int,
    seed: int,
    keep: Callable[[Columns], np.ndarray] | None = None,
) -> dict[str, Any]:
    """One dataset, all model rotations. `keep` selects a stratum of (question, rotation) rows."""
    names: list[str] = []
    blocks, clusters, qids = [], [], None
    for folder in folders:
        design, items, cells = load_run(folder, channel)
        ids = [it["qid"] for it in items]
        if qids is not None and ids != qids:
            raise ValueError(f"{folder}: questions differ between rotations")
        qids = ids
        eff = effects(design, items, cells, scale)
        mask = np.ones(len(items), bool) if keep is None else keep(eff).astype(bool)
        names = list(eff)
        blocks.append(np.column_stack([eff[k] for k in names])[mask])
        clusters += [it["cluster"] for it, m in zip(items, mask, strict=True) if m]
    x = np.concatenate(blocks)
    if len(set(clusters)) < 20:
        return {"rows": len(x), "clusters": len(set(clusters))}
    est, draws = cluster_bootstrap(x, clusters, n_boot, seed)
    col = {k: i for i, k in enumerate(names)}
    shares = {}
    for setting, credits in CREDITS.items():
        if f"{setting}.te" not in col:
            continue
        te = col[f"{setting}.te"]
        for c in credits:
            i = col[f"{setting}.{c}"]
            with np.errstate(divide="ignore", invalid="ignore"):
                shares[f"{setting}.{c}"] = {
                    "share": float(est[i] / est[te]),
                    "ci95": interval(draws[:, i] / draws[:, te]),
                }
    return {
        "rows": len(x),
        "clusters": len(set(clusters)),
        "means": {
            k: {"mean": float(est[i]), "ci95": interval(draws[:, i])} for k, i in col.items()
        },
        "shares": shares,
    }
