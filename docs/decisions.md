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
- **D-020** - `protocol_version = 2` adds an evidence text to the input builder Φ (`docs/method.md` §4.2): the BoolQ paragraph, or the StrategyQA `facts` column of `ChilleD/StrategyQA`, shown as `Passage: ...` or `Facts: ...` on the line before the question, where v1 shows the BoolQ paragraph. The parameter `EVIDENCE` sets who sees it: `none` (nobody), `all` (every agent: the shared context c) or `private` (one agent per question, the holder: its private information π_i, at every round). In `private` mode the other agents get the prompt without evidence, and no agent is told that another one holds information. Holders are balanced over the agents: a permutation of `0, 1, 2, 0, 1, 2, ...` with the seed `derive_seed(SEED, "holder", DATASET)`, stored in `config.json`. With no evidence, and for the BoolQ paragraph (`USE_PASSAGE`, kept), the v2 prompts are byte-identical to v1 (checked on the prompt hashes of a mock run). In `private` mode the questions of the median offset are shown without evidence, and `CALIBRATION=median` is refused. Gives a first task with private information (Q-005) on the datasets already in use.

## Open technical questions
- **Q-001** Models that fit the cluster's GPUs: 7-9B in 4-bit vs 3-4B in bf16 (see `docs/compute.md`).
- **Q-002** Number of rounds (3 by default) and memory (`prev` vs `all`).
- **Q-003** A bias offset that is valid for the prompt format of later rounds.
- **Q-004** When and how to add justifications and stated confidence (M5).
- **Q-005** Task for private information (FEVER evidence distributed among agents?).
- **Q-006** Shared storage on the cluster for the team's model cache.

## Pre-registrations
(before each large run: hypothesis, metric, threshold, sample size, analysis)

### P-001 - Phase 1, experiment E2: does the interaction graph change the decision? (written 2026-12-06, before any run)
- **Hypothesis.** H0 (`docs/method.md` §1): the interaction graph changes how agents revise their answers and the accuracy of the collective decision, beyond the effect of asking the question again. Null tested: the graph effect Δ_G is 0.
- **Setting.**
  - Preset `main_open`: Agent 1 = Qwen2.5-7B-Instruct, Agent 2 = granite-3.1-8b-instruct, Agent 3 = OLMo-2-1124-7B-Instruct.
  - Precision: 4-bit NF4 (D-019).
  - Protocol: rounds 0..2 (D-011), memory `prev`, `CALIBRATION=none` (D-009, D-012), protocol v1 (D-016), `SEED=0`.
  - Schedules: the 13 of the full set (D-013).
- **Datasets.** One run per dataset, each analysed on its own:
  - StrategyQA (`ChilleD/StrategyQA`, train, D-014);
  - BoolQ with its paragraph (`google/boolq`, validation, D-018).
- **Sample size.** N = 500 questions per dataset: the first 500 of the seeded permutation. N = 300 if the estimated duration of one run exceeds ~6 h.
- **Metric.** Accuracy of the final majority vote (round 2, D-007).
  - The graph effect of schedule G is Δ_G = mean over questions of [vote correct under G − vote correct under no exchange], on the same questions (D-008).
  - Intervals: paired bootstrap over questions, 5000 draws, fixed seed (`derive_seed(SEED, "bootstrap", <contrast>)`), 95% percentile interval.
- **Primary contrast.** Complete vs no exchange, on the final vote, all N questions; one primary test per dataset. The null is rejected for a dataset if the 95% interval excludes 0.
- **Secondary contrasts (exploratory).** They are reported with their intervals, with no significance claim:
  - each of the 11 other schedules vs no exchange;
  - the mean over rotations for chain, star and broadcast (per-question mean over the 3 variants, then paired bootstrap);
  - all contrasts restricted to the questions with disagreement at round 0.

  Also reported:
  - no exchange vs the round-0 vote (format effect);
  - accuracy per agent and round;
  - answer changes;
  - following and influence per model.
- **Checks.** The E0 alerts and the round-0 bias report (E1) are reported. No question or answer is excluded (D-015).
- **Reporting.** Results are reported as they are, negative or null ones included, with the quantization (D-019).
- **Hardware (added 2026-12-06, before any run).** Every run of P-001, P-002 and P-003 runs on an RTX 5080 16 GB (DCE `dani` nodes, partition `gpu_prod_night`). This GPU differs from the one of the tests (RTX 3080, `sh` nodes), but it is the same for all these runs.
- **Output.** Each run writes `summary.md` and `metrics.json` (the same numbers, machine-readable).

### P-002 - Sensitivity analysis (exploratory): the StrategyQA run of P-001 with the median offset (written 2026-12-06, before any run)
- **Status.** Exploratory: results are reported with their intervals, with no significance claim.
- **Reason.** In the tests (10 StrategyQA questions), the three models answered Yes on 10-20% of the questions against 40% Yes in the gold answers, and the agents disagreed at round 0 on only 10% of the questions.
- **Setting.** The StrategyQA run of P-001, except `CALIBRATION=median`. Unchanged:
  - the 500 questions;
  - the models, 4-bit NF4, rounds 0..2, memory `prev`;
  - the 13 schedules, `SEED=0`, the GPU.
- **Offset.** For each agent, b_i is the median of its round-0 log-odds on `CALIB_N = 100` StrategyQA train questions (D-009, `docs/method.md` §5.3):
  - the questions are the next ones in the same seeded permutation;
  - they are disjoint from the 500 evaluation questions, in ids and in text;
  - they are asked in the round-0 format, without labels.
- **Use of the offset.** b_i applies at every round: an answer is Yes iff log-odds − b_i > 0. So it also changes the answers that the other agents read.
- **Analysis.** The same metrics and contrasts as P-001.
  - The comparison with the StrategyQA run of P-001 is descriptive: the difference between the two runs is not tested.

### P-003 - Round-0 disagreement screening and a "contested" StrategyQA run (exploratory, written 2026-12-06, before any run)
- **Status.** Exploratory: results are reported with their intervals, with no significance claim.
- **Reason.** A graph can only change the vote where agents disagree, and the tests showed little disagreement at round 0.
- **Screening.**
  - What runs: round 0 only (`N_ROUNDS=1`, schedule set `none` = no exchange only, so no debate).
  - Same setting as P-001: the three `main_open` agents, the same prompt (protocol v1), 4-bit NF4, `CALIBRATION=none`, the same GPU.
  - Data, one run per dataset: all of StrategyQA train (1603 questions) and all of BoolQ validation with its paragraph (3270).
  - Recorded: each agent's answer and P(Yes) for every question (`long_table.csv`), the round-0 bias report and the disagreement rate of each dataset.
  - Disagreement rate: the share of questions where the three answers are not all equal.
- **Contested run: selection (StrategyQA).** The selection uses only the screening's round-0 answers, never the gold answers or later rounds.
  - Strata: "contested" = the agents are not unanimous at round 0; "unanimous" = the other questions.
  - Draws without replacement: 300 contested and 200 unanimous questions. Each stratum's ids are sorted, then drawn with the seed `derive_seed(SEED, "strata", "strategyqa", <stratum>)`.
  - If a stratum holds fewer questions than requested, all of them are taken and the counts are reported.
- **Contested run: setting.** The StrategyQA run of P-001 (rounds 0..2, memory `prev`, 13 schedules, `CALIBRATION=none`, 4-bit NF4, `SEED=0`, same GPU), on the selected questions.
  - The offset questions of the median diagnostic (not applied) are taken outside the selection.
- **Contested run: analysis.** For each schedule vs no exchange (final vote), and for the means over rotations:
  - the graph effect Δ in each stratum, with a paired bootstrap inside the stratum (5000 draws, 95% percentile);
  - the reweighted mean Δ_w = w · Δ_contested + (1 − w) · Δ_unanimous, where w is the disagreement rate of StrategyQA in the screening. Its interval comes from a stratified bootstrap: each stratum is resampled on its own with the same number of draws.
  - The plain Δ over the selected questions is also reported. It is not an estimate for the dataset, because contested questions are over-sampled.
- **Check.** The contested run recomputes round 0. The number of questions whose round-0 disagreement differs from the screening (batch numerics) is reported. The strata remain those of the screening.

### P-004 - Private evidence (exploratory, written 2026-12-06, before any run)
- **Status.** Exploratory: results are reported with their intervals, with no significance claim.
- **Reason.** In P-001 every agent has the same information, so the agents rarely disagree at round 0 and an exchange has little to transmit. Here one agent per question, the holder, gets evidence that the other two do not see (D-020).
- **Setting.** The P-001 setting, except the prompt (protocol v2):
  - the three `main_open` agents, 4-bit NF4, rounds 0..2, memory `prev`, the 13 schedules, `CALIBRATION=none`, `SEED=0`;
  - the same 500 questions as P-001 for each dataset (same seeded permutation);
  - the same GPU: RTX 5080 16 GB (`dani`, `gpu_prod_night`).
- **Runs.** Four new runs:
  - StrategyQA with `EVIDENCE=private` and with `EVIDENCE=all` (the facts);
  - BoolQ with `EVIDENCE=private` and with `EVIDENCE=none` (the paragraph).
  - With the P-001 runs (StrategyQA without evidence, BoolQ with the paragraph for all; their v1 prompts equal the v2 prompts), each dataset then has none / private / all on the same 500 questions.
- **Expected directions** (stated before the runs, not tested as confirmatory hypotheses):
  - H4a: private evidence raises the round-0 disagreement compared with no evidence;
  - H4b: with private evidence, the non-holders' accuracy at the final round is higher under the complete graph than under no exchange;
  - H4c: with private evidence, the final vote is more accurate under the complete graph than under no exchange.
- **Analysis, every run.** The metrics and contrasts of P-001 (graph effects vs no exchange, all questions and the round-0 disagreement subset, per variant and mean over rotations).
- **Analysis, private runs.**
  - Accuracy of the holder and of the non-holders (mean of the two per question) at each round, per schedule.
  - Change at the final round vs no exchange, for the non-holders and for the holder: paired bootstrap over questions (5000 draws, 95%).
  - Complete vs no exchange (final vote) for each holder, i.e. which model holds the evidence (about 167 questions each).
  - Chain, star and broadcast: final-vote Δ vs no exchange when the head/hub is the holder, against the mean of the two other rotations, per question, with a paired bootstrap of the difference.
- **Across runs (descriptive, not tested).** Round-0 disagreement, round-0 vote and final votes (no exchange, complete) for none / private / all.
- **Reporting.** As they are, null or negative results included. Each run writes `summary.md` and `metrics.json`.

### P-005 - Continuous belief shift (exploratory analysis, no new run, written 2026-12-06, before reading any result)
- **Status.** Exploratory: results are reported with their intervals, with no significance claim.
- **Reason.** When the agents are unanimous at round 0, the vote can hardly change, but P(Yes) can: an exchange can make a consensus more confident, or weaken it.
- **Data.** `long_table.csv` of the finished runs of P-001, P-002, the P-003 contested run and P-004 (rounds 0..2).
- **Tool.** `scripts/belief_shift.py`. Outputs go to `results/analysis/belief_shift/<run>/` (`summary.md`, `metrics.json`, `tables/`), never overwritten.
- **Definitions.** For agent i, question q, schedule s and the final round T:
  - p̃ = sigmoid(log-odds − b_i), with the offset b_i applied in the run (0 unless `CALIBRATION` asks for one);
  - dp = p̃_T(s) − p̃_T(no exchange);
  - shift toward the gold answer: g_q · dp, with g_q = +1 if the gold answer is Yes, −1 otherwise;
  - shift toward the round-0 majority: m_q · dp, with m_q = +1 if the round-0 majority is Yes (the notebook's tie rule);
  - size: |dp|.
  - Per question, the mean over the three agents.
- **Strata.** From the run's own round-0 answers (before any exchange, shared by all schedules): unanimous, contested; unanimous split into unanimous-correct and unanimous-wrong.
- **Interval.** Paired percentile bootstrap over questions inside each stratum (5000 draws, 95%, seeded).
- **Main contrast of this analysis.** Complete vs no exchange on the unanimous questions of the two P-001 runs. Expected direction: shift toward the round-0 majority > 0 (an exchange reinforces a consensus). The shift toward the gold answer has no expected sign: on unanimous-wrong questions, reinforcing the consensus moves away from the gold answer.
- **Other contrasts.** Every schedule, the means over rotations, the other strata and the other runs, and the per-agent values (no interval): exploratory.
