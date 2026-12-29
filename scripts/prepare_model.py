"""P-011: one new model family, from download to a tested 4-bit copy (docs/decisions.md).

python scripts/prepare_model.py --config <yaml> --results results/p011 --model <repo id>
python scripts/prepare_model.py --config <yaml> --results results/p011 --select

The first form runs on a GPU node. The original weights go to the node's local disk ($TMPDIR) and
are erased with it; the 4-bit copy stays in $MASINTERP_4BIT. The preflight uses pilot questions only
and measures neither R nor Q. The second form writes `families.json`, the families that passed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from masinterp.llm.hf import HFBackend, local_snapshot, quantized_copy
from masinterp.relay import DESIGNS, Item, read_jsonl, run_relay
from masinterp.relay_analysis import contains
from masinterp.tasks import load_items

WEIGHTS = ["*.safetensors", "*.json", "tokenizer*", "*.model", "chat_template*", "merges.txt"]


class KeepOpen:
    """The same loaded model in every role."""

    def __init__(self, backend: HFBackend) -> None:
        self._b = backend

    def __getattr__(self, name: str) -> Any:
        return getattr(self._b, name)

    def close(self) -> None:
        pass


def slug(model: str) -> str:
    return model.replace("/", "--")


def rows(folder: Path, cell: str) -> list[dict[str, Any]]:
    return read_jsonl(folder / f"reason__{cell.replace('|', '_')}.jsonl")


def measure(
    backend: HFBackend, items: dict[str, list[Item]], folder: Path, tokens: dict[str, int]
) -> dict[str, float]:
    m: dict[str, float] = {}
    for mode, name in (("yesno", "strategyqa"), ("open", "musique")):
        its, out = items[name], folder / name
        run_relay(DESIGNS[f"{mode}_trio"], its, [backend.model_id] * 4,
                  lambda _: KeepOpen(backend), out, max_new_tokens=tokens[mode])  # fmt: skip
        said = [r for c in ("A", "A0", "B", "B0", "B_solo", "B_ind") for r in rows(out, c)]
        m[f"{mode}.empty"] = float(np.mean([not r["text"] for r in said]))
        m[f"{mode}.truncated"] = float(np.mean([r["truncated"] for r in said]))
        for c in ("A", "A0"):
            if mode == "yesno":
                ok = [
                    (r["logodds"] > 0) == it.gold for r, it in zip(rows(out, c), its, strict=True)
                ]
            else:
                ok = [contains(r["text"], [it.target, *it.aliases])
                      for r, it in zip(rows(out, c), its, strict=True)]  # fmt: skip
            m[f"{mode}.correct.{c}"] = float(np.mean(ok))
        if mode == "yesno":
            m["yesno.mass"] = min(
                float(np.median([r["mass"] for r in rows(out, c)])) for c in ("A", "A0", "C|A+B")
            )
        else:
            # its own short answers must be likely when scored: tokens and end of turn are right
            prompts = [backend.render([{"role": "user", "content": q}]) for q in (
                "What is the capital of France? Reply with the city only.",
                "What is the capital of Japan? Reply with the city only.",
                "Who wrote Romeo and Juliet? Reply with the full name only.",
                "In which year did the Second World War end? Reply with the year only.",
                "What is the largest planet of the solar system? Reply with its name only.",
            )]  # fmt: skip
            said = [t for t, _ in backend.generate_line(prompts, 24)]
            lp = backend.logprob(list(zip(prompts, said, strict=True)))
            m["open.own_answer_p"] = float(np.median([math.exp(x) for x in lp]))
            print("own answers:", list(zip(said, [round(math.exp(x), 3) for x in lp], strict=True)))
    return m


def checks(m: dict[str, float], rule: dict[str, float]) -> dict[str, bool]:
    """Fixed before any download (docs/decisions.md, P-011)."""
    return {
        "yes_no_mass": m["yesno.mass"] >= rule["min_mass"],
        "messages_not_empty": max(m["yesno.empty"], m["open.empty"]) <= rule["max_empty"],
        "messages_not_cut": max(m["yesno.truncated"], m["open.truncated"]) <= rule["max_cut"],
        "uses_evidence_yesno": m["yesno.correct.A"] >= rule["min_correct_yesno"],
        "uses_evidence_open": m["open.correct.A"] >= rule["min_correct_open"]
        and m["open.correct.A"] > m["open.correct.A0"],
        "own_answers_likely": m["open.own_answer_p"] >= rule["min_own_answer_p"],
        "copy_gives_same_scores": m["copy_max_difference"] <= rule["max_copy_difference"],
    }


def prepare(cfg: dict[str, Any], results: Path, model: str) -> None:
    out = results / "preflight" / slug(model)
    if (out / "preflight.json").exists():
        print(f"{model}: already done")
        return
    if out.exists():  # an interrupted try, only of this test on pilot questions
        shutil.rmtree(out)
    p = cfg["preflight"]
    items = {d: load_items(d, "pilot", p["n"], cfg["seed"])[0] for d in ("strategyqa", "musique")}
    new = model in cfg["new_families"]
    home = os.environ["HF_HOME"]
    if new:
        if (copy := quantized_copy(model)) is not None:  # made by a try that never compared it
            shutil.rmtree(copy)
        from huggingface_hub import snapshot_download

        local = Path(os.environ["TMPDIR"]) / "hf_new"
        snapshot_download(
            model, cache_dir=local / "hub", allow_patterns=WEIGHTS,
            ignore_patterns=["consolidated*", "original/*"], max_workers=4,
        )  # fmt: skip
        os.environ["HF_HOME"] = str(local)
    backend = HFBackend(model, "4bit", p["batch_size"])
    m = measure(backend, items, out, p["max_new_tokens"])
    text = [backend.render([{"role": "user", "content": it.question}]) for it in items["musique"]]
    text += [
        backend.render([{"role": "user", "content": f"{it.question} Answer Yes or No."}])
        for it in items["strategyqa"]
    ]
    before, meta = backend.score(text), dict(backend.meta)
    m["copy_max_difference"] = 0.0
    if new:
        root = Path(os.environ["MASINTERP_4BIT"])
        part, final = root / f"{slug(model)}.part", root / slug(model)
        for old in (part, final):  # no READY.json: an interrupted copy
            if old.exists():
                shutil.rmtree(old)
        backend.model.save_pretrained(part)
        source = local_snapshot(model)
        for f in source.iterdir():
            if f.name.startswith(("tokenizer", "special_tokens", "chat_template", "vocab",
                                  "merges", "added_tokens", "generation_config")):  # fmt: skip
                shutil.copyfile(f, part / f.name)
        (part / "READY.json").write_text(json.dumps({"model": model, "snapshot": source.name}))
        part.rename(final)
        backend.close()
        os.environ["HF_HOME"] = home
        backend = HFBackend(model, "4bit", p["batch_size"])
        assert backend.meta["quantized_copy"]
        after = backend.score(text)
        m["copy_max_difference"] = max(abs(x[0] - y[0]) for x, y in zip(before, after, strict=True))
        meta["reloaded"] = dict(backend.meta)
    backend.close()
    ok = checks(m, p["rule"])
    res = {"model": model, "pass": all(ok.values()), "checks": ok, "measures": m, "backend": meta}
    (out / "preflight.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def select(cfg: dict[str, Any], results: Path) -> None:
    out = results / "families.json"
    if out.exists():
        print(out.read_text())
        return
    res: dict[str, Any] = {"passed": [], "failed": {}}
    for model in cfg["families"]:
        path = results / "preflight" / slug(model) / "preflight.json"
        r = json.loads(path.read_text()) if path.exists() else None
        if r and r["pass"]:
            res["passed"].append(model)
        else:
            res["failed"][model] = r["checks"] if r else "preflight did not finish"
    print(json.dumps(res, indent=1))
    if len(res["passed"]) < cfg["min_families"]:
        raise SystemExit("too few families: P-011 is not run")
    out.write_text(json.dumps(res, indent=1))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--model")
    p.add_argument("--select", action="store_true")
    a = p.parse_args()
    cfg = yaml.safe_load(a.config.read_text())
    if a.select:
        select(cfg, a.results)
    else:
        prepare(cfg, a.results, a.model)


if __name__ == "__main__":
    main()
