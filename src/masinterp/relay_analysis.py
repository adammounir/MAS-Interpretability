"""Effects and origin credit for the relay design (P-007).

All values are the final agent's log-odds signed toward the source's own answer, which is fixed
before the final agent reads anything: no selection on the outcome.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from masinterp.attribution.subsets import METHODS, all_subsets
from masinterp.metrics.stats import interval, stratified_means
from masinterp.relay import CHANNELS, FINALS, MESSAGES, final_name

SETTINGS = {
    # setting: (units seen by the final agent, reading after the re-run deletion of A)
    "relay": (("A", "B"), ("B_solo",)),
    "indep": (("A", "B_ind"), ("B_ind",)),  # B never read A: re-run = frozen
    "deep": (("A", "B", "D"), ("B_solo", "D_noA")),
    "placeholder": (("A", "B"), ("ph1", "B_ph")),
}


def load_cells(folder: Path, channel: str) -> dict[str, dict[str, np.ndarray]]:
    out = {}
    for cell in MESSAGES + FINALS:
        path = folder / f"{channel}__{cell.name.replace('|', '_')}.jsonl"
        rows = [json.loads(x) for x in path.read_text().splitlines()]
        out[cell.name] = {k: np.array([r[k] for r in rows]) for k in ("qid", "logodds", "mass")}
    return out


def _final(cells: Mapping[str, Mapping[str, np.ndarray]], reads: tuple[str, ...]) -> np.ndarray:
    return cells[final_name(reads)]["logodds"]


def effects(cells: Mapping[str, Mapping[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Per question: total effect TE of A (re-run deletion) and the credit each method gives A."""
    sign = np.where(cells["A"]["logodds"] > 0, 1.0, -1.0)
    out: dict[str, np.ndarray] = {}
    for setting, (units, rerun) in SETTINGS.items():
        values = {}
        for s in all_subsets(units):
            if setting == "placeholder":
                reads = tuple(u if u in s else f"ph{k + 1}" for k, u in enumerate(units))
            else:
                reads = tuple(u for u in units if u in s)
            values[s] = sign * _final(cells, reads)
        out[f"{setting}.te"] = values[frozenset(units)] - sign * _final(cells, rerun)
        for name, method in METHODS.items():
            for u, score in method(values, units).items():
                out[f"{setting}.{name}.{u.split('_')[0]}"] = score
    # strict chain (C reads B only): the source is invisible, single-model credit is 0 by definition
    out["chain.te"] = sign * (_final(cells, ("B",)) - _final(cells, ("B_solo",)))
    out["relay.flip"] = ((_final(cells, ("A", "B")) > 0) != (_final(cells, ("B_solo",)) > 0)) * 1.0
    out["relay.flip_frozen"] = (
        (_final(cells, ("A", "B")) > 0) != (_final(cells, ("B",)) > 0)
    ) * 1.0
    return out


def pool(runs: Mapping[str, list[Path]], channel: str) -> tuple[list[str], dict[str, np.ndarray]]:
    """Mean over the model permutations of each question; one array per dataset."""
    names: list[str] = []
    data = {}
    for dataset, folders in runs.items():
        per_run, qids = [], None
        for folder in folders:
            cells = load_cells(folder, channel)
            if qids is not None and list(cells["A"]["qid"]) != qids:
                raise ValueError(f"{folder}: questions differ between permutations")
            qids = list(cells["A"]["qid"])
            eff = effects(cells)
            names = list(eff)
            per_run.append(np.column_stack([eff[k] for k in names]))
        data[dataset] = np.mean(per_run, axis=0)
    return names, data


def summarize(
    runs: Mapping[str, list[Path]], channel: str, n_boot: int = 10000, seed: int = 0
) -> dict[str, Any]:
    """Means, and the share of A's total effect that each method recovers: mean credit / mean TE."""
    names, data = pool(runs, channel)
    est, draws = stratified_means(data, n_boot, seed)
    col = {k: i for i, k in enumerate(names)}
    means = {k: {"mean": float(est[i]), "ci95": interval(draws[:, i])} for k, i in col.items()}
    recovered = {}
    for setting in SETTINGS:
        te = col[f"{setting}.te"]
        for m in METHODS:
            c = col[f"{setting}.{m}.A"]
            r = draws[:, c] / draws[:, te]
            recovered[f"{setting}.{m}"] = {
                "share": float(est[c] / est[te]),
                "ci95": interval(r),
                "ci975": interval(r, 0.975),  # two primary methods, Bonferroni
                "te_ci95_low": means[f"{setting}.te"]["ci95"][0],
            }
    return {
        "channel": channel,
        "n": {k: len(v) for k, v in data.items()},
        "means": means,
        "recovered": recovered,
    }


__all__ = ["CHANNELS", "effects", "load_cells", "pool", "summarize"]
