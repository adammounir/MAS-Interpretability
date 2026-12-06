# CLAUDE.md

## Project
Research code to study how LLM agents influence each other when they debate before a collective decision.

- **Phase 1 (model outputs only, current).** A few agents, each a different open-weight model, answer a question over several rounds. At each round, an agent reads the previous answers of the agents it follows in an **interaction graph** (possibly a different graph at each round). The decision is a majority vote.
  - Current step: binary yes/no questions; answer-only agents (no explanation, no stated confidence); answers read from the logits (P(Yes) vs P(No) on the first answer token).
  - First question: how does the interaction graph change the answers and the accuracy, compared with a debate where agents read nobody?
  - Then: which answers caused the decision, including influence relayed *through* other agents. Frozen deletion gives direct effects, re-run deletion gives total effects, and a composed estimator approximates total effects without re-running the debate.
- **Phase 2 (model internals, later).** Locate the components (attention heads first) that carry a peer's influence inside a receiving agent, and test them with interventions.

All definitions, notation and hypotheses are in `docs/method.md`.

## Documentation
- `docs/method.md` - research question, hypotheses, definitions and notation; the reference for the code. Do not change it without the team's agreement. If the code and `method.md` disagree, stop and flag it.
- `docs/experiments.md` - data, models, experiment plan, metrics, statistics, threats to validity.
- `docs/architecture.md` - target package design, interfaces, data layout, determinism, tests.
- `docs/compute.md` - running on a GPU cluster (SLURM), model cache, memory budget.
- `docs/roadmap.md` - stages and acceptance criteria.
- `docs/decisions.md` - design decisions (append-only) and open technical questions.
- `docs/related_work.md` - references.
- `docs/figures.md` - figure style (colours and their roles, shapes, type); every figure follows it.
- `docs/reports/` - one summary per finished stage.

## Repository layout
- `src/masinterp/` - the library (target design in `docs/architecture.md`, built in roadmap stage M1).
- `experiments/configs/*.yaml` - one file per experiment, immutable once results exist.
- `notebooks/` - exploration and prototypes; nothing in `src/` imports them.
- `figures/` - TikZ diagram sources (`src/`) and the shared diagram style (`style/figstyle.tex`).
- `tests/` - default tests run on CPU, offline, with a mock backend; `tests/slow/` (small real model); `tests/gpu/`.
- `results/`, `data/`, `.cache/` - gitignored; never commit outputs, datasets or model weights.

## Commands (keep in sync with `pyproject.toml`)
- Setup (no torch): `uv venv --python 3.11 && source .venv/bin/activate && uv pip install -e ".[dev]"`
- With local models (CPU / Apple MPS / CUDA): `uv pip install -e ".[dev,hf]"`; notebooks: add `notebook`; 4-bit loading on CUDA: add `quant`.
- Tests: `pytest -q` (offline, < 60 s) · `pytest -q -m slow` · `pytest -q -m gpu`
- Lint/format: `ruff check . && ruff format .`
- Run an experiment (after M1): `masinterp run --config experiments/configs/<exp>.yaml`

## Coding conventions
- Python 3.11, type hints everywhere, `from __future__ import annotations`.
- Core objects are frozen dataclasses in `masinterp/types.py`; configs are pydantic models loaded from YAML.
- The transcript (all inputs, answers and P(Yes) of one debate) is the central object:
  - the debate runner produces transcripts;
  - interventions map a transcript to a new transcript and never mutate the original;
  - attribution methods map (transcript, units, target) to scores and a `Cost`.
- Every model call goes through an `llm/` backend and the disk cache. Answer-only agents need one forward pass per agent and round, no generation; keep only the last position's logits (`logits_to_keep=1`).
- The Yes and No token sets (all spellings) are computed from each tokenizer and stored in the run metadata.
- Core modules do not import torch at import time (lazy imports in model backends).
- Phase-1 code never touches activations; white-box code lives in `whitebox/` only.
- Randomness only via `derive_seed(base_seed, *keys)`; no global RNG state; re-runs reuse the original seeds.
- Interaction graphs and schedules are data (edge lists per round, validated), not code paths.
- Unit IDs are stable strings: `a{i}.r{t}.answer` now; later `a{i}.r{t}.j{k}` (justification sentence), `a{i}.pi.e{l}` (private evidence), `a{i}` (whole agent).
- Sign convention: a positive attribution means the unit supports the target (removing it lowers it).
- Docstrings state the math implemented and cite `docs/method.md` (e.g. "Implements §7.2, re-run deletion").
- Prompt templates (input builder Φ) are versioned: any change bumps `protocol_version` and gets an entry in `docs/decisions.md`.
- A new dependency is justified in `docs/decisions.md`.
- Before committing: `ruff check .` and `pytest -q` pass. Small commits with prefixes `feat:`, `fix:`, `test:`, `docs:`, `exp:`; one branch per change, merged through pull requests.
- Figures use the house style (`docs/figures.md`): `masinterp.analysis.style` for plots, `figures/style/figstyle.tex` for diagrams; no ad-hoc colours.
- Code, comments and docs in English.

## Reproducibility rules
- Prompts, protocol, metrics and definitions never change silently: decision entry + `protocol_version` bump.
- Nothing is tuned on evaluation questions; question samples and splits are fixed and seeded in the configs.
- Every results directory stores the resolved config, git commit (+ dirty flag), package versions, hardware, seeds and the Yes/No token sets.
- Previous results are never deleted or overwritten; negative results are reported as they are.
- Before a large run, its hypothesis, metric, sample size and analysis are written in `docs/decisions.md`.
- Graph effects are always reported against the no-exchange schedule on the same questions.

## Models
- Agents: different open-weight instruction-tuned models of similar size, never in thinking/reasoning mode. Presets in `docs/experiments.md`.
- Tests: mock backend (no download). Slow tests: `Qwen/Qwen2.5-0.5B-Instruct`.
- transformers >= 4.56 (`dtype=` instead of `torch_dtype=`). Gemma 2 models need bf16 and eager attention.
- Ask before launching a run expected to take more than ~1 GPU-hour or to download more than 20 GB.
- Secrets (HF token, W&B key, cluster credentials) come from environment variables only; never write them to files or commit them.
- Machine-specific settings (cluster account, partitions, local paths) go in `CLAUDE.local.md` or `.env`, both gitignored.
