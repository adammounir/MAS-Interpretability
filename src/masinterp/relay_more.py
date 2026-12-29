"""Analysis of P-010 (docs/decisions.md): new readings of C on the saved messages of P-007 / P-009.

H-a  does the frozen deletion credit tell a relay from a second reader of the same document?
H-b  is the share returned to the source the one that a word-for-word copy gives?
H2   does the composed estimate (`docs/method.md` §7.3) recover the deletion total effect, both when
     B only relays (arm `b`) and when B also holds the document (arm `bb`)?
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from masinterp.metrics.stats import cluster_bootstrap, interval
from masinterp.relay_analysis import Columns, _col, deletion_effects, load_run, value_function

ESTIMATES = ("frozen", "shapley", "composed_loo", "composed_shapley", "pass_all_shapley")
RATIOS = {
    "R.swap": ("swap.frozen", "swap.te"),
    "R.swap_copy": ("copy.frozen", "copy.te"),
    "R.deletion": ("b.frozen", "b.te"),
    "R.deletion_copy": ("copy_deletion.frozen", "copy_deletion.te"),
    "Q.swap": ("contrast.frozen", "contrast.te"),
    "Q.deletion": ("contrast_deletion.frozen", "contrast_deletion.te"),
    "drift": ("again.difference", "swap.te"),
    # mean error of each estimate, in units of the total effect of the relay arm
    **{f"error.{a}.{m}": (f"{a}.error_{m}", "b.te") for a in ("b", "bb") for m in ESTIMATES},
}


def columns(folder: Path, scale: str) -> tuple[list[dict[str, Any]], Columns]:
    design, items, cells = load_run(folder, "reason")
    v = value_function(design, cells, scale)

    def share(message: str) -> np.ndarray:
        """1 - P(message | A deleted) / P(message | its input), clipped to [0, 1]."""
        d = _col(cells, f"{message}~", "logp") - _col(cells, f"{message}~A", "logp")
        return 1 - np.exp(np.minimum(d, 0.0))

    full, ind_swap = v("A", "B"), v("A", "B_ind") - v("A0", "B_ind")
    ind_del = v("A", "B_ind") - v("B_ind")
    out: Columns = {
        "swap.te": full - v("A0", "B0"),
        "swap.frozen": full - v("A0", "B"),
        "copy.te": v("A", "A_copy") - v("A0", "A0_copy"),
        "copy.frozen": v("A", "A_copy") - v("A0", "A_copy"),
        # without A there is nothing to copy
        "copy_deletion.te": v("A", "A_copy") - v(),
        "copy_deletion.frozen": v("A", "A_copy") - v("A_copy"),
        "second_reader.deletion": ind_del,
        "again.difference": v("A", "B.again") - full,
        "again.abs_difference": np.abs(v("A", "B.again") - full),
    }
    other = {"B": "Bb", "B_solo": "B_ind"}
    arms = {
        "b": deletion_effects(v, share("B")),
        "bb": deletion_effects(lambda *r: v(*(other.get(x, x) for x in r)), share("Bb")),
    }
    for arm, e in arms.items():
        out[f"{arm}.te"], out[f"{arm}.frozen"] = e["te"], e["frozen"]
        for m in ESTIMATES:
            out[f"{arm}.error_{m}"] = e[m] - e["te"]
        for m in ("frozen", "pass_all_shapley"):  # below 0: the composed estimate is closer
            out[f"{arm}.gain_over_{m}"] = e["abs_error_composed_shapley"] - e[f"abs_error_{m}"]
    out["share.b"], out["share.bb"] = share("B"), share("Bb")
    for k in ("te", "frozen"):
        out[f"contrast.{k}"] = out[f"swap.{k}"] - ind_swap
        out[f"contrast_deletion.{k}"] = out[f"b.{k}"] - ind_del
    return items, out


def summary(folders: Sequence[Path], scale: str, n_boot: int, seed: int) -> dict[str, Any]:
    blocks, clusters, names, qids = [], [], [], None
    for f in folders:
        items, cols = columns(f, scale)
        ids = [it["qid"] for it in items]
        if qids is not None and ids != qids:
            raise ValueError(f"{f}: questions differ between rotations")
        qids, names = ids, list(cols)
        blocks.append(np.column_stack([cols[k] for k in names]))
        clusters += [it["cluster"] for it in items]
    est, draws = cluster_bootstrap(np.concatenate(blocks), clusters, n_boot, seed)
    col = {k: i for i, k in enumerate(names)}
    out: dict[str, Any] = {
        "rows": len(clusters),
        "means": {
            k: {"mean": float(est[i]), "ci95": interval(draws[:, i])} for k, i in col.items()
        },
        "ratios": {},
    }
    paths = {}
    for k, (num, den) in RATIOS.items():
        with np.errstate(divide="ignore", invalid="ignore"):
            paths[k] = draws[:, col[num]] / draws[:, col[den]]
            value = float(est[col[num]] / est[col[den]])
        out["ratios"][k] = {"value": value, "ci95": interval(paths[k])}
    for s in ("swap", "deletion"):
        out["ratios"][f"R_minus_copy.{s}"] = {
            "value": out["ratios"][f"R.{s}"]["value"] - out["ratios"][f"R.{s}_copy"]["value"],
            "ci95": interval(paths[f"R.{s}"] - paths[f"R.{s}_copy"]),
        }
    return out


def inside(ci: Sequence[float], margin: float) -> bool:
    return -margin < ci[0] and ci[1] < margin


def verdicts(s: dict[str, Any], d: dict[str, float]) -> dict[str, Any]:
    """Rules written before the runs."""
    r, m = s["ratios"], s["means"]

    def q(name: str, te: str) -> str:
        lo, hi = r[name]["ci95"]
        if m[te]["ci95"][0] <= 0:
            return "not_testable"
        if inside((lo, hi), d["blind"]):
            return "does_not_separate"
        return "wrong_way" if hi < -d["blind"] else "separates" if lo > d["high"] else "in_between"

    def copy(name: str) -> str:
        lo, hi = r[name]["ci95"]
        if inside((lo, hi), d["copy"]):
            return "repetition_explains_it"
        if hi < -d["copy"]:
            return "less_than_a_copy"
        return "more_than_a_copy" if lo > d["copy"] else "unclear"

    h2 = {
        f"{arm}.{k}": ok
        for arm in ("b", "bb")
        for k, ok in {
            "unbiased": inside(r[f"error.{arm}.composed_shapley"]["ci95"], d["bias"]),
            "beats_frozen": m[f"{arm}.gain_over_frozen"]["ci95"][1] < 0,
            "beats_pass_all": m[f"{arm}.gain_over_pass_all_shapley"]["ci95"][1] < 0,
        }.items()
    }
    return {
        "readings_agree": inside(r["drift"]["ci95"], d["drift"]),
        "Q_swap": q("Q.swap", "contrast.te"),
        "Q_deletion": q("Q.deletion", "contrast_deletion.te"),
        "copy_swap": copy("R_minus_copy.swap"),
        "copy_deletion": copy("R_minus_copy.deletion"),
        "H2": "supported" if all(h2.values()) else "not_supported",
        "H2_parts": h2,
    }
