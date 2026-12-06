# Design decisions

Append-only log. A decision is never edited: a new entry supersedes it.
Format: `D-xxx - decision. Rationale.`

## Decisions
- **D-001** - Phase 1 reads output logits only; internal activations are used only in phase 2. Keeps the black-box results independent of white-box tools.
- **D-002** - Current step: agents answer Yes or No only, without justification or stated confidence. Isolates the effect of reading other agents' answers before adding richer messages.
- **D-003** - Binary datasets first (StrategyQA, BoolQ with or without its paragraph). Simple labels and ground truth; richer tasks (private information, other labels) come later.
- **D-004** - Three different open-weight instruction-tuned models of similar size, without reasoning mode. Comparable agents with different "opinions"; no hidden reasoning.
- **D-005** - The answer is read from the logits: P(Yes) vs P(No) on the first answer token, summed over spellings; deterministic; the Yes/No mass is checked. Gives a continuous measurement and avoids parsing.
- **D-006** - The interaction is a graph per round transition (edge j -> i: i reads j's previous answer; self-loop: own previous answer), possibly different at each round; memory `prev` by default.
- **D-007** - Decision = majority vote of the final answers; ties broken by the mean P(Yes).
- **D-008** - Graph effects are measured against the no-exchange schedule on the same questions (paired bootstrap, 95% intervals), because the prompt of later rounds differs from the round-0 prompt.
- **D-009** - Prompts contain four answered examples (2 Yes, 2 No, no explanation). An optional per-model bias offset, estimated without labels on the round-0 format, can be applied; it is off by default and reported when used.
- **D-010** - On the GPU cluster, models are downloaded once into a persistent Hugging Face cache and jobs run offline.
- **D-011** - `N_ROUNDS = 3` means rounds 0, 1 and 2, i.e. T = 2 exchanges; the decision uses the round-2 answers. Answers Q-002 for the number of rounds (memory stays `prev` by default).
- **D-012** - P(Yes) and the log-odds `log P(YES) - log P(NO)` are always stored before any offset; the answer is Yes iff `log-odds - b_i > 0` (strict). The support `v` and the tie rule use the raw P(Yes). The median offset is always computed on disjoint questions as a diagnostic in the bias report, and applied only when `CALIBRATION` asks for it (default `none`, D-009). Follows method.md §3 and §5.3.
- **D-013** - Positions are rotated: chain with each agent at the head, star and broadcast with each agent as hub (3 variants each). Effects are reported per variant and as the mean over the rotations (per-question mean, then paired bootstrap). The full set has 13 schedules: no exchange, complete, ring, chain x3, star x3, broadcast x3, chain (head 1) then complete. Separates the effect of a position from the identity of the model in it.
- **D-014** - StrategyQA comes from one fixed source, `ChilleD/StrategyQA`, split `train` (largest labelled split, 1603 questions), read from the local cache with no fallback. Evaluation and calibration questions come from one seeded permutation (evaluation = first N, calibration = next questions with a different text); source, split, snapshot and question ids are stored in `config.json`. The prompt and its four examples are written by hand and not tuned on any dataset question. Same rule for BoolQ (`google/boolq`, split `train`).
- **D-015** - Answers with a low Yes/No mass are never excluded; the share of answers with mass < 0.5 is reported per model and round.
- **D-016** - `protocol_version = 1` is the input builder of the prototype notebook (system prompt, four answered examples, round-t template with `Agent j (round r): answer`), unchanged. Agents are named Agent 1..3 in prompts, never by their model.
- **D-017** - Until the defense (10 December), phase-1 runs use the notebook `notebooks/debate_phase1_cluster.ipynb` run with papermill; the package (M1) comes after. The notebook keeps one model on the accelerator at a time (loop round -> model -> every schedule and question, round 0 shared), so one 24 GB GPU is enough for a 7-9B model in bf16; it stops if a model is offloaded to CPU or disk, saves each step (round, model) and resumes from saved steps.
- **D-018** - BoolQ comes from `google/boolq`, split `validation` (3270 questions, the standard evaluation split), read from the local cache with no fallback; supersedes the BoolQ part of D-014. Evaluation and calibration questions come from one seeded permutation of this split, as for StrategyQA.
- **D-019** - On the DCE cluster, phase-1 runs load the three `main_open` models in 4-bit NF4 (bitsandbytes, no double quantization, compute in bf16), with the same settings for every agent (`LOAD_IN_4BIT=True`), and run on the `sh` nodes (RTX 3080, 10 GB, partition `gpu_prod_long`). The largest GPU of the cluster has 16 GB (RTX 5080) and a node has 30 GB of RAM: Granite-3.1-8B does not fit in bf16 (15.2 GiB of weights) and the three models cannot be kept in CPU RAM (~44 GB). Answers Q-001 for this cluster and supersedes, for it, the "one 24 GB GPU, bf16" part of D-017. The quantization is stored in `run_meta.json`, the run name (`_4bit`) and `summary.md`, and is reported with every result. Phase 2 (activations, interventions) needs unquantized weights and will need another solution. Phase 1 will be run again in bf16 on the same models as soon as a GPU of 24 GB or more is available, so that phase 1 corresponds to the models studied in phase 2.

## Open technical questions
- **Q-001** Models that fit the cluster's GPUs: 7-9B in 4-bit vs 3-4B in bf16 (see `docs/compute.md`).
- **Q-002** Number of rounds (3 by default) and memory (`prev` vs `all`).
- **Q-003** A bias offset that is valid for the prompt format of later rounds.
- **Q-004** When and how to add justifications and stated confidence (M5).
- **Q-005** Task for private information (FEVER evidence distributed among agents?).
- **Q-006** Shared storage on the cluster for the team's model cache.

## Pre-registrations
(before each large run: hypothesis, metric, threshold, sample size, analysis)

