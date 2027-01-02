"""P-022, before the runs, without a GPU: for every model and every item, one token tells the
answers apart, and the longest input fits.

python -m scripts.check_caveat_tokens --config experiments/configs/p022_caveat.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from masinterp.caveat import LEVELS, inputs, make_items, memory_cells, pair, use_cells
from masinterp.forms import options
from masinterp.llm.constrained import ConstrainedBackend
from masinterp.llm.hf import ChatFormat, local_snapshot, quantized_copy


def main() -> None:
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    cfg = yaml.safe_load(p.parse_args().config.read_text())
    d = cfg["defaults"]
    items = make_items(d["n_items"], cfg["seed"], d["part"])
    items += make_items(d["n_calibration"], cfg["seed"], "calibration")
    for name, run in cfg["runs"].items():
        path = quantized_copy(run["model"]) or local_snapshot(run["model"])
        b = ConstrainedBackend.__new__(ConstrainedBackend)  # the tokenizer only, no weights
        b.chat = ChatFormat(AutoTokenizer.from_pretrained(path))
        for i, c, m in inputs(items, use_cells("none")[:1] + memory_cells("none")[:3], 1):
            b.branch(b.join(b.render(m), ""), [w for a in pair(i, c) for w in options(a)])
        far = use_cells("far")[:1]
        n = max(len(b._ids(b.render(m))) for *_, m in inputs(items, far, LEVELS[-1]))
        limit = json.loads((path / "config.json").read_text()).get("max_position_embeddings")
        print(f"{name}: {len(items)} items, longest input {n} tokens, limit {limit}", flush=True)
        if limit and n + 20 > limit:
            raise SystemExit("too long")


if __name__ == "__main__":
    main()
