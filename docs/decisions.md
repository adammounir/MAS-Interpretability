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
- **D-021** - Protocol v3 candidates (2026-12-07). The W1 diagnosis (`results/analysis/drift/`, checked by an independent review) shows that under no exchange Qwen and Granite reverse their own previous answer when it is shown as "Yes" (round-1 log-odds shift −3.4 and −4.1 in a natural experiment), so both arms of every graph contrast drift toward "No". Four variants of the round ≥ 1 user message are defined in the notebook (`PROMPT_VARIANT`); round 0 is byte for byte that of v2: `v3a` drops "(you do not see the answers of the other agents)" and ends with "Answer with Yes or No." instead of "Taking these answers into account, what is your answer?"; `v3b` lists the agent's own previous answer among the others as `Agent k (you, round r)`; `v3c` is `v3a` plus four answered round ≥ 1 examples (the four round-0 questions, shown answers right for two and wrong for two); `v3d` is `v3b` plus the same examples. One variant is chosen on held-out pilot questions only, by the rule written in `scripts/select_prompt_variant.py` (eligibility against v2: identical round-0 prompts, Yes/No mass, peer sensitivity G ≥ 0.5·G(v2), smaller drift; then smallest drift M1 within 0.02, smallest standardised log-odds drift M2, then least anti-persistence, then fewest changes). If no variant is eligible, v2 stays. Any non-v2 variant has `protocol_version = 3`. The project owner approved this protocol change on behalf of the team; `docs/method.md` is unchanged (§4.2 leaves the wording of Φ to the protocol).
- **D-022** - Phase-1 completion settings (2026-12-07; supersedes the calibration-split parts of D-014/D-018). (1) Pilot and median-offset questions come from held-out splits with no text overlap with the evaluation split (`QUESTION_SET=pilot`, `CALIB_SOURCE=heldout`): StrategyQA `test` (686 usable labelled questions) and BoolQ `train`; one seeded permutation, pilot questions from its start, offset questions from its end. (2) `AGENT_PERM` rotates the models over the positions (Agent k gets model (k + perm) mod 3); with a deterministic readout these permutations, whole datasets and the holder draws replace random seeds as the sources of variation. (3) `SCHEDULE_SET=extended` adds `complete_then_none`, `none_then_complete` and `complete_last_only` (needs 5 rounds). (4) `N_ROUNDS=5` with `DECISION_ROUND=2`: with memory `prev` and a deterministic readout, rounds 0..2 of a 5-round debate are exactly the 3-round debate (checked on mock runs: identical prompts and log-odds), so the decision at round 2 is the a^T of method.md §5.1 with T = 2 and rounds 3..4 are reported as exploratory. (5) Graph effects get a paired sign-flip p-value (10000 draws) and Holm correction per family; following and influence get bootstrap intervals over questions. (6) Jobs copy the run's model snapshots to the node's local disk (`scripts/stage_hf_cache.py`), same files, no change to results. (7) `BATCH_MODE` stays `padded` (as in P-001..P-005) until the batch-vs-alone diagnosis (E0) is finished; the notebook's E0 check is reported per run.
- **D-023** - Protocol v4 and the relay design (2026-12-26, code in `src/masinterp/relay.py`; revised the same day after five internal reviews, before any run). (1) Agents speak once, in order (A, B, optionally D, then the final agent C), and C reads **every** earlier message. It is a sequential pipeline, not a debate, and the paper must say so. Reason: with memory `prev` and answer-only messages, DE is 0 or equal to TE for every unit by construction, and the relay only transmits when its answer flips (2-5% of the questions in the P-006 runs). (2) A message is "Yes./No. + one-sentence reason"; the stance comes from the logits (D-005), then the reason is generated greedily (48 tokens at most, cut at the line break, truncation recorded). In the `answer` channel only the word is shown; A's stance is the same in both channels, B and D decide again from what they read. (3) Main intervention: **swap**, A is replaced by the same agent without its document (A0). Unlike deletion, it keeps the number and format of the messages and removes only the document. Deletion (§7.2) is run too. (4) The explained quantity is C's log-odds signed toward A's stance, fixed before C reads anything; §5.2 is unchanged and applies to the rounds-based debate. (5) First package modules (M1): `tasks`, `llm/hf`, `attribution/subsets`, `metrics/stats`. The team still has to review D-023 to D-025.
- **D-024** - Protocol v5, open short answers (2026-12-26). (1) Messages are free text ("say what you know, then your best answer", 80 tokens at most); C answers in a few words. (2) The target is a fixed string: the dataset's answer, or the substituted one. Value: P(target + end of turn | C's input), summed over tokens; the log scale is the sensitivity analysis, because differences between near-impossible strings can dominate it. (3) MuSiQue 2-hop (`dgslibisey/MuSiQue`, train file, for its size: nothing is trained) and HotpotQA bridge questions (`hotpotqa/hotpot_qa`, distractor validation). Text rules only, no model output: answer of at most 6 words, present in the second document, absent from the question and the first document; for MuSiQue the second document names the bridge entity; one question per second document. (4) B's document comes with 3 distractors that do not contain the answer. (5) `substituted`: the answer is replaced in the documents by the answer of another question with the same final relation, so no model can know it.
- **D-025** - Claim and wording after the novelty review (2026-12-26). Tokengeist (arXiv:2607.22610) already shows, in single-agent transcripts and against annotated provenance, that flat attribution stops at the restating turn ("provenance collapse") and that recursion recovers the source. H1 is therefore not claimed as a new phenomenon. What we measure: how much of a source's **re-run causal effect** is lost by frozen single-model credit between different LLM agents when the final agent also reads the source, when it is lost, whether it changes which agent is ranked first, and whether composed estimates recover it. For leave-one-out the share is DE/TE by definition: a low share means "answers another question than provenance", not "the method fails". "Relay under-crediting" is preferred to "laundering", which other papers now use for other things. `docs/method.md` keeps H1 as it is until the team agrees on a new wording.
- **D-026** - Second round of internal reviews (2026-12-27, after the pilots, before any full run and with R unseen). (1) New design `open_source` (P-009): the cells of P-007 on open answers, same prompts, so protocol v5 is unchanged; the relay is also shown before the source (order check). (2) New scale for open answers, logit P(target): P and log P saturate when C is sure, which moves R without any change in the mechanism. (3) `misranked` now needs a margin (0.5 in log-odds or logits, 0.05 in probability): without one, noise alone gave 32% in a simulation. (4) The report also gives each check's TE, verdict and difference from the main share, and lists the checks without results instead of failing. (5) Cells are read back line by line on `\n` only (a message may contain other line separators).
- **D-027** - Protocol v6 and new model families (2026-12-29). (1) `src/masinterp/debate.py`: three agents who all read every earlier message, their own shown as "you", for two rounds, then the answer of C. The shots, questions and requests are those of v4 / v5; the system sentence, the header and the message lines are new. (2) `ChatFormat` in `llm/hf.py`: the end of a turn, the characters before an answer and the tokens of an answer are read from each model's own chat template instead of assumed. Needed for GLM-4 (a line break comes first, the turn ends with `<|user|>`), Yi-1.5 (declared stop token is not the one of its template) and the sentencepiece models. For the models used until now it must give the same token ids, which is checked before the launch. (3) New families are downloaded to the node's local disk and only their 4-bit copy is kept; the copy must give the same scores as the model it was made from. (4) `yesno_trio` / `open_trio`: a subset of the cells of P-007 / P-009, same prompts, same protocol versions.
- **D-028** - Attention and gradient credits enter phase 1, as competing credits only (2026-12-30, amends D-001). P-014 compares the frozen credit with four scores that read the inside of the final agent: average attention, attention rollout, gradient norm, gradient times input, as defined in ContextCite (arXiv:2409.00729, appendix A.5.1). Reason: otherwise the finding could be a property of one way to compute credit. The question stays the one of phase 1 (is the credit right?); which components carry the influence is still phase 2. The code is in `src/masinterp/whitebox/`, and no other phase-1 experiment uses it. No prompt changes, so no protocol version changes.
- **D-029** - Protocol v7 and the parts of the first plan that were never run (2026-12-31). The first formalization note planned FEVER with the evidence split between agents, structured outputs, a sentence-level composed credit, the sources of the gain (H3) and the mechanisms (H4, H5). P-001 to P-017 left the first two out, tested H2 on whole messages in a chain of three agents only, and did not test H3 to H5. P-018 (H1, H2, H3) and P-019 (H4, H5) run them. (1) `src/masinterp/fever.py`: an output is an answer among three, a one-line reason and a stated confidence from 1 to 9, all read by the others; whole history; the decision is weighted by the stated confidence. This is the M5 extension already described in `docs/method.md` §3, §5.1 and §7.1, so the definitions do not change. (2) Constrained outputs without a new library: the label and the digit are the most likely among the allowed ones, read from the logits. (3) Data: `copenlu/fever_gold_evidence` (FEVER with the text of the evidence, 110 MB). (4) The plan asked for phase 2 once phase 1 is solid; it starts now at the user's request, in a separate experiment that no phase-1 claim uses.
- **D-030** - Phase 2 follows one question, and protocol v8 (2027-01-01). Question: when an answer is *stated* in the context and another one can only be *derived* from it, why does the stated one win, in models that can derive the other? The behaviour is known for five large models (CLECK, EMNLP 2026, main.1727), whose authors say that they do not explain it. Our hypothesis, not tested yet: the two answers race, and the heads that pick the answer read the context before the derived one is ready. P-019 is the reason to look upstream: the heads that carry a peer's message are mostly shared heads that write the answer. Novelty check of 2027-01-01 (about 500 papers read in part, then five searches): no paper found that explains this preference inside a model. Neighbours to cite: 2609.03148 (explicit and implicit conflicts, probes and steering), 2612.00761 (context against memory, late reversal), 2610.19113 (copying against composing during in-context learning), 2609.35822 (heads of a user's opinion, kept when the opinion does not name the answer), 2609.04290 (when a given value reaches the answer), Hopping Too Late (EMNLP 2024) and Racing Thoughts (NAACL 2025) for the general idea of a race between layers. "Not found" is not "does not exist". Protocol v8: `src/masinterp/forms.py`, invented facts, two messages (a peer, a record), answer in one word read from the first token. The two other directions considered (repeated evidence; a discredited source that regains weight) are kept aside and were not tested; the paper will say so.
- **D-031** - Phase 2 changes its question, and protocol v9 (2027-01-02). The question of D-030 was dropped by its own rule (P-020). New question: when one line of the context warns against a source, does the warning lose its effect as the context grows, and does that depend on whether it stands before or after the message? In people a discredited message can regain influence with time (sleeper effect), mostly when the warning comes after it. In a model there is a reason to expect the same: attention only looks back. With the warning first, the message can be read in its light; with the warning last, the message stays as it was, and the two must be put together later. This is a hypothesis, not a result. Novelty check of 2027-01-02 (four more searches after the reading of 2027-01-01): no paper found that crosses the place of the warning with the distance. Neighbours to cite: 2606.25449 (a generic correction works *better* when the error is pushed back behind unrelated text, one 8B model, which speaks against us), 2612.11284, 2609.33672 and SSRN 7411618 (what is left of a claim after it is withdrawn), 2609.25337 (the same information in another order), SSRN 7822679 (strength of a one-line warning, always after the text, known facts), 2610.34809 (place of an advice), 2612.12830 (heads that carry a claim ignore the credibility of its author). Distance alone, order alone and withdrawal alone are taken; only the crossing is free.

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

### P-006 - Phase-1 completion: protocol-v3 pilot and full H0 runs (written 2026-12-07, before any of these runs)
- **Status.** The pilot is exploratory and only selects the prompt (D-021). The H0 runs are confirmatory for the primary contrast below; everything else is exploratory with Holm-corrected p-values per family.
- **Pilot.** `main_open`, 4-bit, 300 held-out pilot questions per dataset (StrategyQA, BoolQ), no evidence, 3 rounds, 13 schedules, variants v2, v3a..v3d (10 runs, `pilot_v3_<variant>_<dataset>`). Selection by `scripts/select_prompt_variant.py`, run automatically by the first evaluation job, output `results/pilot_v3/choice.json`; no evaluation question is read before that.
- **H0 runs.** Chosen prompt; whole evaluation splits (StrategyQA `train` 1603, BoolQ `validation` 3270); evidence none / private / all; `AGENT_PERM` 0, 1, 2; 5 rounds, decision at round 2, extended schedules; calibration none. Trios: `main_open` (4-bit) then `small_open` (bf16). Plus two offset runs (`main_open`, perm 0, no evidence, median offset from held-out questions). 38 runs, priority order: main_open perm 0, offset runs, main_open perms 1–2, small_open.
- **Primary contrast (H0).** Δ_G = vote accuracy at round 2, complete minus no exchange, same questions, `main_open`, no evidence, StrategyQA and BoolQ, pooled over the three permutations (mean over perms per question, then paired bootstrap over questions, 10000 draws, 95%). Two-sided; H0 rejected if the interval excludes 0. Also reported per dataset and per permutation.
- **Secondary (exploratory).** All other schedules vs no exchange (Holm per dataset × evidence family); drift of the no-exchange arm (round 2 − round 0); following and influence by position and model; evidence effects (H4a: round-0 disagreement private vs none, `scripts/compare_runs.py`); rounds 3–4; small_open vs main_open.
- **Hardware and cost.** DCE `gpu_prod_night`, dani nodes (RTX 5080), at most 4 jobs at a time. Estimated ~2 GPU-h for the pilot and ~100 GPU-h for the H0 runs (scaled from P-001: ~0.65 h per 500 questions for 5 rounds × 16 schedules), i.e. ~1–1.5 days of wall time. Runs that do not finish by the defense are reported as missing, not dropped silently.

### P-007 - How much of a relayed source's effect does single-model credit return? (H1, yes/no; written 2026-12-26, before any of these runs; replaces the version of commit ee0e149, never run)
- **Question.** C reads the source A and the relay B, which has read A. Which share of A's total effect does the credit computed on C's input give back to A?
- **Setting.** D-023, `experiments/configs/p007_relay.yaml`. Evidence (StrategyQA facts, BoolQ paragraph) is shown to A only. `main_open` in 4-bit, 3 rotations of the models. Whole evaluation splits: StrategyQA 1603, BoolQ 3270. P-006 used the same questions, not this design.
- **Quantities** (v = C's log-odds signed toward A's stance; A0 = A without evidence, B0 = B after reading A0):
  - TE = v(A, B) − v(A0, B0): the source loses its document and B writes again.
  - Frozen credit = v(A, B) − v(A0, B): same change, B kept. It is DE.
  - R = mean frozen credit / mean TE.
- **Primary test.** R, `swap`, `reason` channel, `main_open`, **one verdict per dataset**, 95% interval (10000 bootstrap draws over evidence texts; the three rotations of a question stay together):
  - *not testable*: the 95% interval of TE is not above 0;
  - *under-credited* (supports H1): interval below 0.5;
  - *credited* (rejects H1): interval above 0.8 (*over-credited* if above 1.2);
  - *partly credited*: interval inside [0.5, 0.8];
  - *inconclusive*: anything else.
  The claim covers both datasets only if both get the same verdict; otherwise it names the dataset.
- **True by construction, not evidence.** R < 1 only says that part of the effect goes through B. In `indep` (B has its own evidence, never reads A) frozen credit = TE. If C read only B, A's credit would be 0.
- **Shapley.** Reported, without a verdict. Under deletion its share depends on what B says alone (a perfect duplicate gives 0.375 to 0.75 in our unit test), so it is read against the duplicate benchmark. Under swap, 0.5 means A and B credited equally, but the baseline B0 needs a re-run.
- **Secondary (exploratory, with intervals).**
  - Consequence: share of questions where the frozen credit ranks B above A although A's total effect is larger; answer flips under re-run and frozen change.
  - Estimates without re-run (§7.3), against the deletion TE: composed (credit of B passed to A in proportion to 1 − P(B's message | A deleted)/P(B's message)), and "pass all" (B's whole credit goes to A). Share **and** mean per-question error, because "pass all" can be right on average and wrong on every question. The confirmatory test of H2 comes later.
  - Decomposition: direct effect with B and with B0, interaction, what B pushes when alone, share of opposite signs.
  - Two relays (`deep`); `answer` channel; relay vs independent confirmation when B's stance is the same in both.
  - Strata: A0 agrees with A or not; B0 agrees with A or not; A right or wrong; B's reason identical to A's or not (post-treatment, descriptive).
- **Checks.** Deletion instead of swap; probability instead of log-odds; each rotation alone; `small_open` in bf16; `own` wording (teammates can be wrong, use your own words: is it only copying?), 8-bit and the same model in every role on 500 questions per dataset. *Robust* = every point estimate is on the same side of 0.5 and 0.8 as the main one. Otherwise the exceptions are named in the claim.
- **Pilot and gate.** 200 held-out questions per dataset, 3 rotations. In **each** dataset: mean TE ≥ 0.2 log-odds and 95% interval above 0; expected half-width of R at full size ≤ 0.10; median Yes/No mass of C ≥ 0.9 in every rotation. R is neither printed nor saved. In simulations with a per-rotation SD of 4, precision needs a TE of about 0.6 to 1, so this is the binding criterion. 100 pilot messages are read by hand (stance contradicted by its reason, truncation). If the gate fails, the evaluation runs do not start and any change gets a new entry.
- **Seen before this entry.** Software tests on a laptop with 1.5B models and at most 12 pilot questions, including shares of the first version (intervals from below 0 to above 1, no information on R). They led to no threshold.
- **Frozen at launch.** Prompts, cells, thresholds, limits and batch size: their hash is stored in every run, and jobs stop if the code changes.
- **Limits stated in advance.** Pipeline, not debate; inference over questions, for these models and rotations only; public datasets that models partly know; perturbation credit only (attention and gradients wait for D-001 to be revised); one greedy message per cell; bf16 batch noise (E0) is part of the flip rates.
- **Cost.** Pilot about 1 GPU-h, the rest roughly 20-30 GPU-h; to be updated from the pilot's timings.

### P-008 - The same question on open answers, when each agent holds one document (written 2026-12-26, before any of these runs)
- **Reason.** On yes/no questions B can only repeat A or be right by chance. Here the information is split: A holds the first document, B the second (plus distractors) and reads A, C holds nothing. B can use A without repeating it.
- **Setting.** D-024, `experiments/configs/p008_open.yaml`. `main_open` 4-bit, 3 rotations. MuSiQue 1369 questions (all that pass the rules), HotpotQA 1500.
- **Primary test.** As in P-007 (swap, frozen credit, verdict per dataset, same thresholds), with v = P(target | C's input). Separate family: its results never change a P-007 verdict. "Extends to open answers" needs the same verdict in both datasets.
- **Secondary (exploratory).** `source` (A holds both documents, B none); deletion and composed estimates; accuracy of C (answer or alias contained in its output) in every reading; lexical provenance (is the first message that contains the answer the source, or the relay?).
- **Checks.** Log scale, deletion, rotations, `small_open`, and `substituted` (473 MuSiQue questions with a false answer in the documents: memory cannot help, and the source is wrong).
- **Pilot and gate.** 150 questions per dataset with other documents than the evaluation. In each dataset: mean TE ≥ 0.03 in probability with a 95% interval above 0; expected half-width of R ≤ 0.15. If B does not need A, or cannot combine the two documents, TE is near 0 and the gate stops here; the TE of `source` is reported to tell the two cases apart.
- **Cost.** Pilot about 1 GPU-h, the rest roughly 10-15 GPU-h; to be updated.

### P-007, amendment 1 (written 2026-12-27, after the pilot, before any full run; R was neither computed nor seen)
- **Pilot.** Gate passed. StrategyQA: TE 2.30 [1.69, 2.93] log-odds, expected half-width of R 0.039. BoolQ: TE 3.80 [3.15, 4.48], 0.014. Yes/No mass > 0.99. 100 messages read: 3-4 reasons contradict or hardly support the Yes/No, 1 truncated; B often repeats A almost word for word.
- **Unchanged.** Question, prompts, cells, primary test, thresholds, questions and rotations of the main runs.
- **What 0.5 means.** If B repeats A and C adds the two messages equally in log-odds, R is exactly 0.5. So R near 0.5 is what plain repetition predicts; below 0.5, C saturates or weighs the relay more; above, C weighs the source more. The paper leads with R and its interval; the verdicts are labels. An interval that is narrow but crosses 0.5 or 0.8 is reported as that number, not as a failure to measure.
- **Key secondary contrast: relay against independent confirmation.** B read A (`B`), or B has its own copy of the evidence and never read A (`B_ind`). dTE and dF are the relay minus independent differences in total effect and in frozen credit; Q = dF / dTE, 95% interval, per dataset: *does not separate* if the interval of Q is inside [-0.2, 0.2], *separates* if above 0.8, *wrong way* if below -0.2, *in between* otherwise, *not testable* if the interval of dTE is not above 0. It answers the objection that R < 1 is true by construction: a repetition and a second witness can look the same to C although A matters more in one case.
- **Same model against mixed models.** `same` had Qwen only. Now each of the three models in every role, 500 questions per dataset: every model then has the same weight in both arms. Reported: R(mixed) - R(same) on the same 500 questions, with its interval (exploratory). "Between different agents" is claimed as specific only if this interval excludes 0.
- **Between datasets.** R(StrategyQA) - R(BoolQ) with its interval: two different labels are not a difference.
- **Also reported.** `direct_given_b0` / TE next to R (if R is low and this is high, A is sufficient but redundant, and "the effect goes mainly through B" is not written); the mean of the per-rotation shares; the stratum where fewer than half of B's words come from A. "Single-model credit" is written in general only if deletion agrees with swap.
- **Cost changes.** `small` goes from the whole splits to 500 questions x 3 rotations. `int8` stays; if it fails, the report lists it as missing.
- **Config.** `experiments/configs/p007_full.yaml`; `p007_relay.yaml` stays as it was for the pilots. Expected: about 31 GPU-h (17 for the main runs), from the pilot's 4 s per question and rotation; 8-bit may be slower.

### P-009 - The question of P-007 on open answers (written 2026-12-27, before any of these runs; the full runs of P-008 are not launched)
- **P-008 failed its gate** and is reported as such. MuSiQue: TE 0.072 [0.030, 0.115], half-width 0.105 (passes). HotpotQA: TE 0.041 [-0.00002, 0.083], half-width 0.30 (limit 0.15). With the first document alone A rarely has the answer, and reading A often lowers B's accuracy. Whether relay under-crediting holds when each agent has **part** of the information stays open: P-009 does not test it, because B holds nothing and can only relay.
- **Setting.** Design `open_source` (D-026), `experiments/configs/p009_source.yaml`: A holds both documents, B and C hold none, B reads A, C reads both. Prompts, questions, models and rotations of P-008. MuSiQue 1369, HotpotQA 1500.
- **How it was chosen.** This was the secondary setting `source` of P-008. It is primary here because of its pilot TE (0.41 and 0.33) and its expected precision (half-width of R 0.022 and 0.024). R was not computed, and no reading of C with the frozen relay was seen. The evaluation questions are new, but the pilot below uses the P-008 pilot questions: it checks precision and code, it is not independent evidence.
- **Primary test.** As in P-007: R, swap, frozen credit, verdict per dataset, same thresholds, v = P(target | C's input). Separate family. "Extends to open answers" needs the same conclusive verdict in both datasets. The effect is on the **reference answer**, not on what A said.
- **Scale rule.** If the logit scale gives a share on another side of 0.5 or 0.8, the verdict is called scale-dependent in the same sentence. The benchmark of 0.5 for plain repetition holds on the logit scale only.
- **Key secondary.** Q, relay against independent confirmation, as in the amendment of P-007.
- **Secondary (exploratory).** R on C's accuracy with aliases; relay shown before the source; deletion and composed estimates; strata by copying; lexical provenance.
- **Checks.** Log and logit scales, deletion, rotations, `small_open` in bf16 (500 questions), `substituted` (473 MuSiQue questions with a false answer in the documents: the models cannot know it; it adds a conflict with their knowledge).
- **Pilot and gate.** The 150 pilot questions per dataset, 3 rotations. In each dataset: TE >= 0.10 with a 95% interval above 0; expected half-width of R <= 0.10. R is neither printed nor saved.
- **Cost.** From the timings of the P-008 pilot (5.3 s per question and rotation): pilot 1.7 GPU-h, the rest about 20 GPU-h.
- **Pilot result (2026-12-27, before the full runs).** Gate passed. MuSiQue: TE 0.402 [0.334, 0.470], expected half-width of R 0.022. HotpotQA: TE 0.332 [0.265, 0.400], 0.024. R was not computed.
- **Messages read.** 120 messages (24 seeded draws of a question and rotation; cells A, A0, B, B0, B_ind; the final answers of C were not opened). Nothing breaks the format; 2 are flagged as truncated, 1 of them before its best answer. Three facts limit what can be concluded:
  - B gives the same best answer as A in 23 of 24 cases, often almost word for word. P-009 measures credit under near-faithful relaying, not when the relay adds something.
  - A0 rarely says "unknown" (4 of 24): in 17 of 24 it states a wrong answer with confidence, and B0 usually repeats it. The swap compares "A with the documents" to "A guessing", not to a silent A; the deletion setting covers the latter.
  - A misses the reference answer in 5 of 24 cases (4 errors or ambiguous questions, 1 wrong reference). The effect on the reference answer includes these cases.

### Asked by the reviews, not in P-007 / P-008 / P-009
From the saved messages, C only, later: attention or gradient credit; the relay shown first in P-007; A repeated under B's name (what does pure repetition give?). Needs new runs: sentence-level ContextCite (needs D-001 or a finer unit); an LLM judge asked for the source; several sampled messages per cell; the same test inside a real multi-round debate; more than three model families. Attention or gradient credit and a multi-round debate are the most likely requests of an outside reviewer.

### P-007 and P-009 - Results (read 2026-12-28 and 2026-12-29, rules unchanged)
All 100 jobs ended; one was preempted and resumed. Every run is complete. 95% intervals, `main_open`, 3 rotations.

| | StrategyQA | BoolQ | MuSiQue | HotpotQA |
|---|---|---|---|---|
| Experiment, scale | P-007, log-odds | P-007, log-odds | P-009, probability | P-009, probability |
| TE | 1.75 [1.56, 1.94] | 3.76 [3.57, 3.95] | 0.414 [0.392, 0.436] | 0.374 [0.353, 0.395] |
| **R (primary)** | 0.542 [0.505, 0.580] | 0.598 [0.582, 0.615] | 0.330 [0.310, 0.350] | 0.394 [0.373, 0.415] |
| **Verdict** | partly credited | partly credited | under-credited | under-credited |
| Q (key secondary) | -0.057 [-0.165, 0.033] | 0.034 [-0.002, 0.068] | -0.072 [-0.108, -0.039] | -0.007 [-0.038, 0.023] |
| Q verdict | does not separate | does not separate | does not separate | does not separate |
| dTE | 0.76 [0.64, 0.87] | 1.56 [1.45, 1.68] | 0.259 [0.242, 0.276] | 0.225 [0.210, 0.240] |
| R per rotation | 0.470, 0.379, 0.671 | 0.648, 0.490, 0.648 | 0.155, 0.387, 0.472 | 0.185, 0.513, 0.497 |
| R, deletion | 0.054 [0.007, 0.098] | 0.143 [0.128, 0.157] | 0.012 | 0.021 |
| R, `small_open` | 0.681 | 0.709 | 0.269 | 0.309 |
| Robust | no | no | yes | no (rotation 1: 0.513) |

- **H1 as formulated.** Not supported on yes/no questions (P-007); supported on open answers (P-009, same verdict on both datasets). The two experiments differ in datasets, target, scale and prompts, so the difference is not attributed to the answer format.
- **Other checks.** P-007: probability scale 0.607 / 0.607; `own` 0.802 / 0.671; 8-bit 0.496 / 0.572; same model 0.531 / 0.543; mixed minus same 0.040 [-0.050, 0.130] / 0.029 [-0.027, 0.085], so nothing is claimed as specific to different agents. P-009: logit 0.240 / 0.278 and log 0.070 / 0.084 (same side, no scale dependence); `substituted` 0.478 [0.433, 0.523], inconclusive.
- **Between datasets.** R differs: StrategyQA - BoolQ -0.056 [-0.097, -0.015]; MuSiQue - HotpotQA -0.065 [-0.094, -0.036].
- **Exploratory.** Two relays (P-007): 0.371 / 0.407. Relay shown first (P-009): 0.464 / 0.452. `direct_given_b0` / TE 0.550 / 0.565 (P-009) and 0.588 (BoolQ): A is sufficient but redundant, so "the effect goes mainly through B" is not written. Misranked 6.9% / 8.4% / 11.0% / 10.2%. `composed_loo` 0.011 / 0.042 (P-009): it does not recover the effect.

### Critical review of 2026-12-29 (after the results; no verdict changes)
Two internal reviews of the method and statistics, one from the point of view of a conference, one of the plan that follows. No bug that changes a number was found. Corrections to how the results are written:
- **Identity behind Q.** `B_ind` never reads A, so in that arm the total effect equals the frozen credit. Hence dTE - dF is the effect relayed by B, and Q = dF / (dF + relayed effect). "The total effect differs" only says that B transmits. The empirical finding is that dF is near 0 although B and `B_ind` write from different inputs.
- **Second reader.** `B_ind` reads the same document as A. It is called "a second reader of the same document", not independent evidence.
- **Scope of Q.** Measured under swap only. Under deletion it needs C reading `B_ind` alone, which is not a cell. MuSiQue has a small, detectable difference in the wrong direction (about -12% credit): "small", never "no difference".
- **Models.** The intervals are over questions. They cover these three role assignments of one trio, not LLM agents in general.
- **Status.** Q is a pre-registered secondary contrast and is presented as such.

### Step 0 - Is the relay visible in the text while the credit misses it? (written 2026-12-29, before the calculation; post hoc)
- **Reason.** Known when writing: the tables above (means over questions). Not known: Q per rotation, any per-question comparison, how much B and `B_ind` differ. An equal mean credit could hide opposite rotations or questions, and Q near 0 is trivial if both arms have the same text.
- **Data.** Stored cells of the main runs and of every check. No model call. `scripts/analyze_relay_posthoc.py`.
- **Per-question signal.** Same question, two arms: B (read A) and `B_ind`. Win = probability that a signal is larger in the relay arm, ties count 0.5. Signals: share of the words of the message that are also in A; frozen swap credit of A.
- **Reading, fixed now.** *Credit separates* if the interval of its win is entirely above 0.6 or below 0.4, on all pairs or on the pairs whose texts differ. If both credit intervals are inside (0.4, 0.6): *available but ignored* if the interval of the overlap win is above 0.6, *not visible with word overlap* if it is inside (0.4, 0.6). *Unclear* otherwise. The 0.1 margin is a convention.
- **Q in each rotation.** Rule of the amendment of P-007, per rotation and without each rotation. The central claim is written for "each role assignment" only if all three rotations *do not separate*; otherwise the exceptions are named. If a rotation's estimate is outside [-0.2, 0.2], the claim is narrowed before any new GPU run.
- **Described, no rule.** Correctness, length, truncation and similarity of B and `B_ind`; Q on pairs whose texts mostly differ; Q on the other scales and in the checks; deletion estimates `composed_shapley`, `pass_all_shapley` and their errors.
- **In `same`** (one model in every role) A and `B_ind` get the same prompt, so `B_ind` copies A by construction: its overlap win is not interpretable.

### Step 0 - Results (2026-12-29, jobs 230759 and 230760, commit 0cc0df6, rules unchanged)
| Main runs, 95% intervals | StrategyQA | BoolQ | MuSiQue | HotpotQA |
|---|---|---|---|---|
| Win of the word overlap with A | 0.626 [0.611, 0.640] | 0.676 [0.666, 0.686] | 0.786 [0.774, 0.799] | 0.740 [0.727, 0.752] |
| Win of the frozen credit | 0.495 [0.481, 0.509] | 0.509 [0.499, 0.519] | 0.474 [0.460, 0.489] | 0.496 [0.483, 0.509] |
| Same, pairs whose texts differ | 0.495 [0.480, 0.509] | 0.510 [0.499, 0.519] | 0.475 [0.460, 0.489] | 0.496 [0.482, 0.510] |
| **Reading** | available but ignored | available but ignored | available but ignored | available but ignored |
| Q, rotation 0 | -0.113 [-0.212, -0.028] | 0.051 [0.005, 0.096] | -0.015 [-0.045, 0.013] | -0.014 [-0.041, 0.012] |
| Q, rotation 1 | -0.145 [-0.623, 0.137] | 0.025 [-0.056, 0.098] | **-0.231 [-0.337, -0.140]** | -0.058 [-0.150, 0.027] |
| Q, rotation 2 | 0.062 [-0.046, 0.155] | 0.029 [-0.018, 0.074] | -0.002 [-0.074, 0.063] | 0.054 [-0.006, 0.109] |

- **The claim is narrowed.** *Does not separate* holds in 9 of 12 role assignments. StrategyQA rotations 0 and 1 are *in between* (estimate inside the margin, interval not). MuSiQue rotation 1 has its estimate outside the margin: the relayed source gets **less** credit than next to a second reader, although its total effect is larger. The claim is not written for "each role assignment".
- **What holds in all 12** (noticed after the results): the upper bound of Q is at most 0.155, so in no main assignment does the frozen credit rise by more than about 16% of the extra total effect.
- **Visibility per rotation.** Available but ignored in 10 of 12; not visible with word overlap in rotation 1 of StrategyQA and of BoolQ. The overlap is a modest signal on yes/no questions.
- **Checks, primary scale.** `small_open`: available but ignored on all four, Q 0.115 [0.030, 0.195], 0.142 [0.059, 0.219] (*in between*), -0.052 [-0.095, -0.011], -0.040 [-0.087, 0.003]. `substituted`: available but ignored, Q 0.041 [-0.056, 0.128]. `own` ("use your own words"): not visible, and Q not testable (StrategyQA) or in between (BoolQ, -0.276 [-0.968, 0.030]). 8-bit: Q in between on StrategyQA (-0.263 [-0.763, 0.010]), does not separate on BoolQ (0.013 [-0.143, 0.143]).
- **Are the two arms alike?** Correct: B 0.808 / 0.808 / 0.731 / 0.738, `B_ind` 0.828 / 0.833 / 0.763 / 0.762, so the second reader is 2 to 3 points better. Same text in 1.7% / 3.1% / 4.0% / 8.0% of pairs only. Where the texts mostly differ, Q is -0.214 [-0.524, -0.015] (StrategyQA) and 0.002 [-0.083, 0.076] (BoolQ); too few pairs on MuSiQue (276) and HotpotQA (104).
- **Deletion estimates.** `composed_shapley` returns 0.727 / 0.953 / 1.063 / 1.076 of the total effect, `pass_all_shapley` 0.716 / 0.959 / 1.064 / 1.079: the local share is close to 1, so composing is nearly the same as giving the relay's whole credit to the source. Mean per-question error against the frozen credit: lower on open answers (0.077 vs 0.434; 0.070 vs 0.387), higher on yes/no (4.157 vs 3.175; 4.773 vs 4.499).

### P-010 - The missing readings, the copy benchmark and H2 (written 2026-12-29, before any of these runs)
- **Reason.** Q exists under swap only; plain repetition was never measured; H2 was only explored where B has nothing of its own.
- **Setting.** `experiments/configs/p010y_frozen.yaml` (StrategyQA 1603, BoolQ 1000) and `p010o_frozen.yaml` (MuSiQue 1000, HotpotQA 1000): first questions, models, rotations and prompts of the main runs. Saved messages are imported after a check of the questions, models, prompts and loading; the SHA-256 of each source file is stored. Prompts unchanged, so the protocol version is unchanged.
- **New cells.** C on `B_ind` alone; word-for-word copies of A and A0 under the relay's number; C on A + B read again; `Bb`, a relay that reads A **and** holds the document.
- **Readings alike.** The mean difference between the new and saved readings of A + B, in units of the total effect, must have its interval inside [-0.05, 0.05]. Otherwise every reading of C is made again before anything is concluded.
- **H-a.** Q under deletion, same rule as Q under swap (margin 0.2). *Does not separate*: the finding covers both perturbation credits. Anything else: swap only.
- **H-b.** R minus the share of a pure copy, swap: *repetition explains it* if the interval is inside [-0.1, 0.1]; *less* or *more than a copy* if entirely outside; *unclear* otherwise.
- **H2, confirmatory for `Bb`.** `composed_shapley`, deletion, in the arms B and `Bb`: mean error inside +-20% of the total effect of arm B, and per-question absolute error below that of the frozen credit and of `pass_all_shapley` (intervals of the paired differences below 0). Supported on a dataset only if all six conditions hold. **Already known from step 0:** in arm B the composed estimate is worse than the frozen credit on both yes/no datasets and close to `pass_all_shapley` everywhere, so full support is unlikely. The open question is `Bb`, where giving the whole credit of the relay to A should be too much.
- **Limits.** The questions were already analysed: confirmatory for the unseen cells only. One trio.
- **Cost.** About 8 to 9 GPU-h (0.2 s per cell, question and rotation). A test on 8 questions comes first.

### P-010 - Results (read 2026-12-29, jobs 230811 to 230836, commit 0323b8c, rules unchanged)
Swap and deletion in log-odds (yes/no) or probability (open answers), 3 role assignments pooled, 95% intervals. Files: `results/{p010y,p010o}/analysis/p010/summary.json`.

| | StrategyQA | BoolQ | MuSiQue | HotpotQA |
|---|---|---|---|---|
| Drift between readings, share of TE | 0.000 | 0.001 [0.000, 0.003] | 0.000 | 0.000 |
| Q, swap (seen before) | -0.057 [-0.165, 0.033] | 0.046 [-0.020, 0.106] | -0.078 [-0.118, -0.039] | -0.010 [-0.046, 0.024] |
| **H-a: Q, deletion** | -0.357 [-0.472, -0.266] | -0.184 [-0.244, -0.132] | -0.036 [-0.056, -0.017] | -0.002 [-0.021, 0.016] |
| Verdict | wrong way | in between | does not separate | does not separate |
| R of a word-for-word copy, swap | 0.287 [0.236, 0.333] | 0.463 [0.434, 0.491] | 0.362 [0.338, 0.385] | 0.382 [0.357, 0.407] |
| **H-b: R minus copy, swap** | 0.255 [0.216, 0.302] | 0.139 [0.115, 0.166] | -0.026 [-0.040, -0.013] | -0.004 [-0.017, 0.009] |
| Verdict | more than a copy | more than a copy | repetition explains it | repetition explains it |
| **H2** (six conditions) | not supported | not supported | not supported | not supported |
| Mean error in arm B, share of TE: frozen | -0.946 | -0.849 | -0.987 | -0.977 |
| the same, `composed_shapley` | -0.273 [-0.359, -0.193] | -0.036 [-0.083, 0.016] | 0.069 [0.047, 0.091] | 0.069 [0.048, 0.092] |
| Mean error in arm `Bb`: frozen | -0.356 [-0.420, -0.295] | -0.262 [-0.308, -0.219] | -0.024 [-0.041, -0.009] | -0.018 [-0.035, 0.000] |
| the same, `composed_shapley` | 0.224 [0.119, 0.318] | 0.536 [0.475, 0.598] | 1.010 [0.983, 1.036] | 0.957 [0.930, 0.985] |

- **The new readings can be used:** the drift is inside the +-0.05 margin on the four datasets.
- **H-a.** On open answers the finding covers swap and deletion. On yes/no the rule says *swap only*: under deletion the credit does move, but against the relayed source. Its total effect rises (dTE 1.297 and 2.777) while its credit falls (dF -0.463 and -0.512). No dataset has a deletion credit that follows the total effect.
- **H-b.** On open answers a relay is credited like a pure copy: the loss is that of repetition. On yes/no the source keeps more credit than with a copy, so repetition alone does not give the value of R there. On the probability scale this difference is smaller (0.060 and 0.079) and the verdicts become *repetition explains it* and *unclear*: the yes/no verdict depends on the scale.
- **H2.** `composed_shapley` is nearly right on average in arm B on three datasets, and fails on all four when the relay holds the document itself (`Bb`): it gives A credit for what B already knew. Per question, the composed credit beats the frozen one in arm B on open answers only, and on no dataset in arm `Bb`. So the composed credit does not tell a relay from an informed agent, and H2 is reported as a negative result.
- **Per role assignment.** Q under deletion: StrategyQA -0.441, -0.534, -0.140; BoolQ -0.268, -0.219, -0.072; MuSiQue -0.016, -0.108, 0.022; HotpotQA 0.005, -0.046, 0.034. No interval reaches 0.2.

### P-011 - Do the results hold for other model trios? (written 2026-12-29, before any download or run; P-010 is running and unread)
- **Reason.** Every interval so far is over questions, for three role assignments of one trio. Q was outside the margin in one of them. Nothing can be said about models in general.
- **Families.** Qwen2.5-7B, Mistral-7B-v0.3, Granite-3.1-8B, Falcon3-7B, OLMo-2-7B, Yi-1.5-9B, Apertus-8B, GLM-4-9B (instruction-tuned, no licence to accept, no custom code), in this order. Five are new.
- **Preflight, pilot questions only (100 StrategyQA, 100 MuSiQue), one family in every role.** Passes if: median Yes/No mass >= 0.9; empty messages <= 5% and cut messages <= 10%; with the document, >= 65% correct on StrategyQA, >= 50% on MuSiQue and more than without it; median probability of its own short answers >= 0.2 when they are scored (tokens and end of turn are right); the 4-bit copy changes no log-odds by more than 0.25. A family that fails, or cannot be prepared after two tries, is left out and reported. R and Q are not computed on the preflight.
- **Trios.** With m families left, trio k is (k, k+1, k+3) modulo m as A, B, C: each family once in every role. Below 6 families P-011 is not run.
- **Data.** First questions of the evaluation sets: StrategyQA 1000, BoolQ, MuSiQue and HotpotQA 500. `experiments/configs/p011_{y,o}.yaml`.
- **Analysis.** The unit is the trio. Each trio gives one mean of dF and of dTE; the 95% interval of Q = mean dF / mean dTE is Fieller's with Student's t (m - 1 degrees of freedom). Same for R, reported without a verdict.
- **Primary, Q under swap, per dataset.** Rule of P-007 unchanged (*does not separate* if inside [-0.2, 0.2], and so on; *not testable* if the interval of dTE reaches 0). The claim is written for "the model families tested" only if Q *does not separate* on all four datasets. Otherwise it is written per dataset, with the exceptions.
- **Secondary.** Q under deletion, same rule. One-sided: upper bound of Q below 0.2, i.e. the credit does not rise with the extra effect, whatever happens below 0. Per-trio values with intervals over questions, other scales, wins of step 0: described.
- **Limits.** Trios share families, so they are not fully independent; the families were not drawn at random and have similar sizes; 4-bit weights.
- **Cost.** About 15 GPU-h. 82 GB downloaded, about 25 GB kept.

### P-011 - Results (yes/no and open answers both read 2026-12-30, jobs 231055 and 231088, commit 86eda12, rules unchanged)
The 8 families passed the preflight, so 8 trios. The unit is the trio, Fieller's interval. Files: `results/p011/analysis/summary_p011_{y_strategyqa-boolq,o_musique-hotpotqa}.json`.

| | StrategyQA | BoolQ | MuSiQue | HotpotQA |
|---|---|---|---|---|
| **Q, swap (primary)** | 0.017 [-0.112, 0.122] | 0.055 [-0.009, 0.130] | 0.099 [-0.092, 0.292] | 0.149 [-0.129, 0.406] |
| Verdict | does not separate | does not separate | **in between** | **in between** |
| Upper bound below 0.2 | yes | yes | no | no |
| Q, deletion | -0.148 [-0.370, 0.058] | -0.110 [-0.260, 0.016] | 0.069 [-0.087, 0.234] | 0.104 [-0.115, 0.324] |
| dTE, swap | 0.867 [0.652, 1.082] | 1.336 [0.982, 1.691] | 0.243 [0.179, 0.308] | 0.218 [0.155, 0.281] |
| R, swap (no verdict) | 0.578 [0.374, 0.680] | 0.580 [0.488, 0.658] | 0.462 [0.306, 0.627] | 0.491 [0.310, 0.677] |

- **Consequence, by the rule:** the claim is **not** written for "the model families tested". It holds over families on yes/no questions. On open answers it is not established over families.
- **Why.** One trio stands apart on both open datasets: trio 0 (A Qwen2.5-7B, B Mistral-7B-v0.3, C Falcon3-7B), Q = 0.538 [0.451, 0.623] on MuSiQue and 0.747 [0.668, 0.827] on HotpotQA. There the credit does follow a large part of the extra effect. The seven others go from -0.037 to 0.171 on MuSiQue and from -0.025 to 0.152 on HotpotQA (intervals over questions; the highest upper bound is 0.303). Trio 0 is kept: nothing in the rule allows its removal, and these ranges were looked at after the verdict.
- On the log and logit scales the verdicts are also *in between*, with values near 0 (-0.052 to 0.050).

### P-012 - The same question inside a real debate (written 2026-12-29, before any run of protocol v6)
- **Reason.** Agents spoke once, in order. In a debate everybody reads everybody, for several rounds, and `B_ind` never read A, so its total effect was equal to its credit by construction. Here it is not.
- **Setting.** Three agents, `main_open`, 3 role assignments. Rounds 1 and 2: everybody speaks and reads all earlier messages. Then C answers; the value is that of P-007 (log-odds signed toward A's opening answer) and P-009 (probability of the target). C never holds the document.
- **Two arms.** *Relay*: only A holds the document. *Second reader*: B holds it too, and still reads A.
- **Intervention on the whole agent A.** Swap: its messages are those of the debate where it has no document. Deletion: it does not take part. *Re-run*: every message comes from that other debate. *Frozen*: only A's own messages change. C's own earlier messages may also carry A's influence; they are kept in the frozen credit, as a method that reads the transcript would do.
- **Data.** First 500 evaluation questions of each of the four datasets. `experiments/configs/p012_{y,o}.yaml`.
- **Pilot and gate, per dataset (100 pilot questions, first role assignment).** TE of A in the relay arm >= 0.2 log-odds or 0.10 probability, with its interval above 0; empty messages <= 5%, cut <= 10%; median Yes/No mass >= 0.9. The gate computes no frozen credit. A dataset that fails is not run and is reported.
- **Primary: Q under swap,** dF / dTE between the two arms, per dataset, rule of P-007 unchanged. *Does not separate* on every dataset run: the finding holds in a debate. *Separates*: it is a property of the pipeline, and this is written.
- **Key secondary: R in the relay arm,** rule of H1 unchanged. Deletion, other scales, each role assignment, R in the second-reader arm, share of A's words in B's second message: described.
- **Analysis.** Bootstrap over evidence texts, the 3 role assignments of a question kept together.
- **Limits.** One trio, two rounds of discussion, a fixed graph, one measured agent (no vote).
- **Cost.** About 9 GPU-h.
- **Hardware.** P-011 and P-012 may run on RTX 5080 or RTX 3080 nodes (recorded per run), because all their measures are new; P-010 stays on RTX 5080. A first submission (jobs 230848 to 230966) was cancelled: some nodes have a GTX 1080 Ti that torch does not support, and the pilots stopped while loading the first model, before any measure.
- **Order.** P-011 and P-012 are submitted together, without waiting for P-010, so none of them can be adapted to the results of another.

### P-012 - Gate (read 2026-12-29, jobs 230972 to 230979, commit 86eda12, rules unchanged)
100 pilot questions per dataset, first role assignment. Total effect of A in the relay arm; threshold 0.2 log-odds or 0.10 probability, interval above 0.

| | StrategyQA | BoolQ | MuSiQue | HotpotQA |
|---|---|---|---|---|
| Total effect | 0.22 [-0.07, 0.53] | 0.46 [-0.04, 0.98] | 0.06 [0.01, 0.12] | 0.14 [0.08, 0.19] |
| Gate | refused | refused | refused | **passed** |

- Every other check passes on the four datasets (no empty message, at most 2% cut, Yes/No mass 1.0). The three refusals are about the effect of A only; the jobs marked FAILED are refused gates, not errors.
- **Consequence:** the full run is made on HotpotQA alone. "Holds in a debate" can then be said for one dataset at most, and the three refusals are reported next to it. With 100 questions, the yes/no intervals do not show that A has no effect, only that it is not established.

### P-012 - Results (HotpotQA only, read 2026-12-30, job 231022, commit 86eda12, rules unchanged)

| | Swap | Deletion |
|---|---|---|
| **Q** (primary under swap) | 0.507 [0.310, 0.806], **in between** | 0.331 [0.264, 0.407], in between |
| **R**, relay arm | 0.344 [0.286, 0.406], **under-credited** | 0.268 [0.214, 0.327], under-credited |

- **In a real debate the central finding does not hold as it is:** the credit sees part of the extra effect. The under-crediting of the source remains.
- Q differs widely between role assignments (0.681, 0.789, -0.512). Same verdict on the logit (0.486) and log (0.419) scales.
- One dataset and one trio. The three refused gates are reported next to it.

### P-013 - The debate read by a silent judge (written 2026-12-29, before any of its runs; P-012 is submitted and unchanged)
- **Reason.** A code test of P-012 on 24 pilot questions of StrategyQA and MuSiQue (jobs 231095, 231096, RTX 2080 Ti, kept apart from the results) gave a total effect of A close to zero in the relay arm: 0.12 [-0.59, 1.00] log-odds and 0.016 [-0.10, 0.13] probability. The messages show C, and often A itself, staying with the opening answers of the others. No frozen credit, R or Q was computed. A source without effect leaves nothing to attribute, so the gate of P-012 may stop it. P-012 is not changed and its gate decides; a stop is reported as a result.
- **Change.** Only A and B speak in the two rounds, still reading each other and themselves. C, a judge, says nothing before its answer and reads the whole debate. Prompts, models, questions, intervention, arms, gate, rules, analysis and limits are those of P-012. `experiments/configs/p013_{y,o}.yaml`.
- **Reading.** Same primary (Q under swap) and key secondary (R). Written as "a two-agent debate read by a judge", never as "debates in general". If P-012 passes its gates, both are reported side by side.
- **Status.** Designed after seeing the total effect of the code test above, not after any credit.
- **Cost.** About 6 GPU-h.

### P-013 - Results on open answers (read 2026-12-30, job 231148, commit bd87c2e, rules unchanged)
The four gates pass. Total effect of A on 100 pilot questions: StrategyQA 0.79 [0.32, 1.29], BoolQ 1.18 [0.54, 1.83] log-odds; MuSiQue 0.21 [0.14, 0.29], HotpotQA 0.17 [0.10, 0.24] probability. The yes/no analysis (job 231135) waits for its last runs.

| | MuSiQue | HotpotQA |
|---|---|---|
| **Q, swap** (primary) | 0.374 [0.270, 0.461], **in between** | 0.450 [0.371, 0.525], **in between** |
| **R, swap**, relay arm | 0.633 [0.590, 0.676], **partly credited** | 0.602 [0.558, 0.649], **partly credited** |
| Q, deletion | 0.482 [0.435, 0.530], in between | 0.483 [0.434, 0.535], in between |
| R, deletion | 0.489 [0.448, 0.529], inconclusive | 0.474 [0.428, 0.521], inconclusive |

- **The central finding does not hold in a two-agent debate read by a judge either:** on both datasets the whole interval of Q is above 0.2, so the credit sees part of the extra effect, but not all of it (upper bounds below 0.8). This agrees with P-012.
- The source keeps more of its effect than in P-012 (R 0.344 on HotpotQA). The two settings differ in more than the judge's silence, so the gap has no established cause.
- Q per role assignment: 0.375, 0.650, -0.054 (MuSiQue); 0.390, 0.759, 0.201 (HotpotQA). The rotations disagree on the size. On the logit and log scales Q is 0.517 and 0.580 (MuSiQue), 0.505 and 0.461 (HotpotQA): same verdict.
- One trio, two datasets.

### P-013 - Results on yes/no questions (read 2026-12-30, job 231135, commit bd87c2e, rules unchanged)
Primary scale: log-odds. 1500 rows per dataset (500 questions, 3 role assignments).

| | StrategyQA | BoolQ |
|---|---|---|
| Extra total effect, relay minus second reader, swap | 0.043 [-0.141, 0.224] | 0.204 [-0.060, 0.472] |
| **Q, swap** (primary) | 2.008 [-10.107, 12.698], **not testable** | 1.127 [-2.965, 6.347], **not testable** |
| **R, swap**, relay arm | 0.722 [0.602, 0.846], **inconclusive** | 0.746 [0.667, 0.828], **inconclusive** |
| Q, deletion | 0.251 [-0.735, 0.719], in between | 0.636 [0.389, 0.955], in between |
| R, deletion | 0.781 [0.702, 0.863], inconclusive | 0.679 [0.612, 0.750], partly credited |

- **Nothing can be said about the central finding here, for or against:** under swap the extra total effect is not established, so there is nothing for the credit to reflect or to miss. The pilots had shown a gap near 0.
- R is above 0.5 on both datasets: the source is not under-credited in the sense of H1. The upper bounds pass 0.8, so *partly credited* is not established either.
- In rotation 0, the only one where the gap is established under swap, Q is 0.820 [0.431, 1.137] (StrategyQA) and 0.542 [0.159, 0.798] (BoolQ), both *in between*. One rotation of three: described, not claimed.
- Under deletion on StrategyQA the interval of Q covers both signs; *in between* only means that no other verdict applies. On the probability scale Q under swap is *not testable* on both datasets too.
- **P-013 as a whole:** the statement about debates rests on the open answers (previous entry). On yes/no it is reported as not testable, not as an agreement.

### P-014 - Do attention and gradient credits see that a source was relayed? (written 2026-12-30, before any of its runs)
- **Reason.** The central finding (the credit of A does not reflect the extra effect that A gains by being relayed) was measured with perturbation credits only: swap, deletion, Shapley. Attention and gradient scores are the other common family.
- **Expectation.** These scores also read C's input only. They cannot know what B would have said without A; they can react to the text of B, which does carry a sign of the relay (step 0). We expect no score to rise with the extra effect.
- **Setting.** `experiments/configs/p014_credit.yaml`. C reads again, with the same prompt, the two pairs of messages already read in finished runs: (A, B), the relay arm, and (A, `B_ind`), the second-reader arm. Nothing is generated. Two groups: *rotation*, the 3 rotations of `main_open` (messages of P-007 and P-009 imported by P-010), first 1000 questions of each dataset; *trio*, the 8 trios of P-011, all their questions (1000 on StrategyQA, 500 on the others).
- **Scores of a message** (D-028), summed over the tokens of its text, without the agent's name. *Attention*: mean over heads and layers, from the position or positions where the answer is read. *Rollout*: product of the layers' 0.5 A + 0.5 I. *Gradient norm*: l1. *Gradient times input*: signed. The gradient is that of the value of the reading, on the primary scale: log-odds signed toward A's answer (yes/no), probability of the target (open answers).
- **Calibration.** A score has no unit. In each run it is multiplied by k = mean TE / mean score in the second-reader arm, where nothing is relayed; it is then right on average there. For the frozen credit k = 1 and nothing changes. A score is *testable* only if its mean and TE are above 0 in that arm in every run (95% intervals).
- **Primary: Q under swap,** mean (k score_relay - TE_second) / mean (TE_relay - TE_second), per score, dataset and group. Rule of P-007 unchanged (margin 0.2). The claim uses the one-sided reading of P-011: *does not rise* if the upper bound is below 0.2, *rises* if the lower bound is above 0.2, *unclear* otherwise.
- **Informative scores only.** A score must follow the effect of A where nothing is relayed: rank correlation with TE over questions in the second-reader arm, interval above 0. If not, its blindness says nothing about relays. The threshold is weak, so the correlation itself is always reported, in both arms.
- **Claim.** "Attention and gradient credits do not see it either" is written only if the four scores are testable, informative and *do not rise* on the four datasets, in both groups. Otherwise it is written score by score. If one score *rises* on the four datasets in both groups, the central claim is restricted to perturbation credits and the score is reported as a partial answer to the problem. Each claim needs every dataset, so no correction for multiple tests is used.
- **Key secondary: the same under deletion.** These scores measure the presence of a message, so deletion is as natural a reference as swap. Same rules.
- **Described, without a claim.** R; probability that the score is higher in the relay arm (margins 0.4 and 0.6 of step 0); share of A in A + second message; length of the second message; other scales; each rotation and trio.
- **Same readings.** The attention implementation differs (eager instead of sdpa) and so do the batches. The mean difference between the new and saved values must have its interval inside +-0.05 of TE, as in P-010; otherwise nothing is concluded for that dataset.
- **Analysis.** *Rotation*: bootstrap over evidence texts, 3 rotations kept together, each calibrated on its own. *Trio*: the trio is the unit, Fieller's interval. Checked on the saved cells of P-010 with constant scores: the frozen Q of P-010 is found again on the four datasets, swap and deletion.
- **Known when this was written.** The results of P-007 to P-010, P-011 on yes/no questions and P-012. Not known: any attention or gradient score, and P-011 on open answers, which is read with its own rule before P-014.
- **Limits.** Same messages and questions as before; the pipeline A -> B -> C, not a debate; 4-bit weights; raw attention of the whole model, no selection of heads; gradients at one point (no integrated gradients).
- **Cost.** 64,000 readings of about 300 tokens, one forward and one backward pass each: about 3 GPU-h (estimate). A test on 8 questions with every model family comes first and stops the rest if it fails.

### P-014 - Correction before any run (written 2026-12-30)
- **What happened.** The first test (job 231324, commit db5481f, 8 questions) ran without error, but the readings of trio 5, where C is Qwen2.5-7B, were not the saved ones: mean difference 2.7 in log-probability, and up to 0.74 against 0.004 in probability on one question. The other seven trios agreed (at most 0.011 in probability on average).
- **Likely cause.** The eager attention of transformers rounds the attention scores to bf16 before the softmax, and those of Qwen2.5 are large. The next test decides: with the correction, the difference must disappear.
- **Correction.** The model keeps its sdpa attention, the one of every other run. The weights are computed beside it in float32, without gradient (`show_attention`). The *Same readings* point above no longer has a change of attention implementation; its rule stays. Scores, questions, calibration, rules and claims are unchanged.
- **Guard.** The test now fails, and cancels every run, if the mean difference with the saved readings is above 0.25 log-odds (yes/no) or 0.02 (probability, open answers).
- **Status.** Jobs 231325 to 231343 were cancelled; the only run that had started had written no score. Only the readings of the 8 test questions were looked at, no credit.
- **Second test (job 231349, commit 11bef8a): passed.** The mean difference with the saved readings is at most 0.007 in probability over the eight trios (0.0002 for trio 5) and 0.055 log-odds on StrategyQA. This confirms that the eager attention was the cause; that the rounding is what matters in it was not tested apart. The runs are jobs 231350 to 231368.

### P-014 - Results, group *rotation* only (read 2026-12-30, job 231358, rules unchanged; group *trio* not read yet)
- **Same readings.** The new readings agree with the saved ones on the four datasets.
- **Q under swap** (point values; intervals in `results/p014/analysis/summary_rotation.json`). No score *rises*, but not every score can be used:

| Score | StrategyQA | BoolQ | MuSiQue | HotpotQA | Usable |
|---|---|---|---|---|---|
| Gradient norm | 0.004 | 0.010 | -0.262 | -0.242 | testable and informative on the four datasets |
| Attention | 0.017 | 0.028 | 0.037 | 0.025 | not informative on StrategyQA and BoolQ |
| Rollout | -0.067 | -0.102 | -0.074 | -0.054 | not informative on MuSiQue and HotpotQA |
| Gradient times input | -0.105 | not testable | not testable | not testable | not informative on StrategyQA |

- **The general claim cannot be written,** whatever the trios give: it needs the four scores testable and informative on every dataset. It will be written score by score, after the trios.
- **Deletion: not testable for any score.** Without a relay, deleting A changes almost nothing (MuSiQue: 0.020, against 0.428 in the relay arm), so the calibration has no base. This cause was checked on the mean of MuSiQue only.

### P-014 - Results, group *trio*, and conclusion (read 2026-12-31, job 231367, rules unchanged)
- **Same readings.** They agree with the saved ones on the four datasets. The frozen Q of P-011 is found again.
- **Q under swap, 8 trios** (Fieller's intervals). "n.i.": not informative, so its blindness says nothing.

| Score | StrategyQA | BoolQ | MuSiQue | HotpotQA |
|---|---|---|---|---|
| Frozen credit | 0.017 [-0.112, 0.122] | 0.055 [-0.009, 0.130] | 0.099 [-0.092, 0.292], unclear | 0.149 [-0.129, 0.406], unclear |
| Attention | 0.020 [0.009, 0.029], n.i. | 0.022 [0.005, 0.041] | 0.041 [0.022, 0.068] | 0.042 [0.017, 0.077] |
| Rollout | -0.058 [-0.081, -0.032], n.i. | -0.067 [-0.118, -0.029] | -0.072 [-0.133, -0.033], n.i. | -0.065 [-0.124, -0.028], n.i. |
| Gradient norm | 0.026 [-0.027, 0.081], n.i. | 0.030 [-0.030, 0.124] | -0.283 [-0.619, -0.059] | -0.194 [-0.458, -0.024] |
| Gradient times input | not testable | not testable | not testable | not testable |

- **Intervals of the rotations,** missing from the entry above, same order of datasets. Attention: [0.013, 0.022], [0.023, 0.033], [0.033, 0.042], [0.022, 0.029]. Rollout: [-0.085, -0.054], [-0.118, -0.088], [-0.084, -0.065], [-0.062, -0.047]. Gradient norm: [-0.021, 0.031], [-0.017, 0.037], [-0.372, -0.088], [-0.314, -0.163]. Gradient times input, StrategyQA: [-0.313, 0.133].
- **Conclusion.** The general claim is not written, as announced. No score *rises* on any dataset, in either group. Score by score, under swap: the **gradient norm** does not rise on the four datasets with the three rotations, where it is informative everywhere, and over the 8 trios on three datasets (not informative on StrategyQA). **Attention** does not rise where it is informative: MuSiQue and HotpotQA in both groups, BoolQ over the trios only. **Rollout** can be used on StrategyQA (rotations) and BoolQ (both groups) only, and does not rise there. **Gradient times input** says nothing.
- **Deletion:** not testable for any score, in both groups.

### P-015 - Credits that see the relay without writing its message again (written 2026-12-30, before any of its runs)
- **Reason.** The composed credit fails when the relay also holds the document (P-010, H2): it compares the exact words of B with and without A. B can say the same thing in other words, and A then gets a credit that belongs to B.
- **Idea.** Compare the *answer* of B, not its words. If B gives the same answer without A, its message is kept and A gets its direct effect only. If not, its message is lost as well. This couples the two worlds (with and without A) on the answer. Definitions in `src/masinterp/coupled.py`.
- **Credit.** v(A, B) - [rho v(x, B) + (1 - rho) v(x, other)], with x = nothing (deletion of A) or A0 (swap). Three candidates:

| Candidate | rho: B keeps its answer | `other`: what C reads of B if not | What B does without A |
|---|---|---|---|
| `soft_none` | min(1, P(answer without A) / P(answer with A)) | nothing | scores its saved answer: **no re-run** |
| `hard_none` | 1 if its bare answer is the same with and without A, else 0 | nothing | gives a bare answer: **short re-run** |
| `hard_answer` | same as `hard_none` | the bare answer without A | the same |

- **Wording.** "Without running B again" may only be written for `soft_none`. The `hard` candidates run B again without its reason, and `hard_answer` needs one more reading of C. On yes/no they know the exact answer that B gives when it is run again; only its reason is missing. The number of words that B writes in each case is reported.
- **Bare answers.** Yes/no: the log-odds of the first word. Open answers: B's prompt followed by "Best answer:", then the probability of the answer of its message, and a greedy answer of at most 24 tokens. `hard` compares two bare answers (with and without A), so skipping the reason does not count as a change. Same answer: equal without case, punctuation and articles, or one contained in the other as whole words. For `soft_none`, a message without "Best answer:" counts as changed.
- **Exploration already done (not evidence).** On 2026-12-30, on the cells of P-010 and on half of the questions only (`crc32(qid)` even, called *seen*). On yes/no, `soft_none` and `hard_none` had a smaller error per question than the frozen and composed credits on both datasets and in both arms, but were too low on average in the relay arm: -0.323 and -0.304 of the total effect (StrategyQA), -0.301 and -0.299 (BoolQ). On open answers only a version that uses B's message written again was computed: a ceiling, not a method.
- **What can be expected.** If a `none` candidate is chosen, the condition on the mean will very probably fail on yes/no, and the best verdict there is *closer but biased*. Only `hard_answer`, never computed, can be *supported* on the four datasets. The comparisons with the frozen and composed credits on yes/no are nearly known for the `none` candidates.
- **Setting.** `experiments/configs/p015_{y,o}_{rotation,trio}.yaml`. *Rotation*: the cells of P-010 (3 rotations of `main_open`; 1603 questions on StrategyQA, 1000 elsewhere). *Trio*: the 8 trios of P-011, among their first 500 questions those that were not seen. Held-out questions that share their evidence text with a seen one are dropped (BoolQ). Messages are imported after the checks of P-010. Prompts unchanged, so the protocol version is unchanged; "Best answer:" is written in the agent's own turn. New messages: `Bb` for the trios only.
- **Readings alike.** C reads (A, B) again in every run. The mean difference, in units of the total effect, must have its interval inside [-0.05, 0.05] (P-010). Otherwise every reading of C is made again before anything is concluded on that dataset. The test before the runs stops with the limits of P-014.
- **Choice of the method.** On the seen questions of the rotations: the candidate with the smallest absolute error per question, in units of the mean total effect of the relay arm, averaged over the four datasets and two arms (relay, and relay that holds the document). Made by the code before any held-out question is analysed. One method for everything.
- **Primary, on the held-out questions of the rotations.** Deletion, the scales of P-010. The six conditions of H2, with the old composed credit as second competitor: in each arm, mean error inside +-20% of the total effect of the relay arm; absolute error per question below that of the frozen credit and of the composed credit (intervals of the paired differences below 0). All six: *supported* on that dataset. The four comparisons without the two conditions on the mean: *closer but biased*. Otherwise *not supported*; *not testable* if the total effect of the relay arm is not above 0. "The repair works in the pipeline" needs *supported* on the four datasets; if not, it is written dataset by dataset.
- **Does the coupling matter?** The bare answer used in every case (`answer_only`) has the same information and no coupling. "Coupling helps" is written only where the chosen method has a smaller error per question than `answer_only`, in both arms (interval of the paired difference below 0). If not, the gain is that of a short re-run, and is written so.
- **Key secondary: other models.** The same rules on the 8 trios, the trio being the unit (Fieller's intervals, P-011).
- **Consequence for the central finding, not a second confirmation.** Q of the chosen credit on the held-out rotations, swap and deletion, rule of P-007. In the second-reader arm B never read A (known graph), so rho = 1 and the credit is the total effect; Q is then 1 + mean error / extra total effect: the condition on the mean, with another denominator.
- **Described, without a claim.** The candidates not chosen; mean error and gain over the frozen credit under swap; other scales; each rotation; Q on the trios; how often the bare answer is the one of the full message, with and without A.
- **Limits known in advance.** In a chain of three agents, running B again is exact and costs one message: a saving only matters in longer exchanges, not tested here. The method needs B's model and prompt. B decodes greedily, so its answer is the same or not; `soft_none` is meant for sampled agents. The total effect itself comes from one greedy run. The questions of the rotations were already analysed for the frozen and composed credits, not for the candidates. Prior work scores a stored message again under another context (arXiv:2605.19092) or runs the rest again (arXiv:2603.06859, 2604.17693); a full review of novelty is still to be done.
- **Review before launch.** An internal review of the code and of this text (2026-12-30) led to the comparison with `answer_only`, bare against bare, the repeated reading of C, and the wording above.
- **Cost.** About 5 to 10 GPU-h (0.1 to 0.2 s per cell and question). A test on about 8 questions with the 8 trios comes first.
- **Status.** Submitted on 2026-12-30 at 22:10, jobs 231459 to 231490, commit c2ef06b, behind P-014 in the queue. The tokens of "Best answer:" and of an answer were checked for the 8 tokenizers.

### P-015 - Results, choice and group *rotation* (read 2026-12-31, jobs 231475 and 231476, rules unchanged)
- **Choice, on the seen questions:** `hard_answer` (error 0.501, against 0.652 for `hard_none` and 0.712 for `soft_none`). It runs B again for a bare answer, so "without running B again" may not be written.
- **Verdict on the held-out questions, deletion: the repair does not work in the pipeline.** No dataset is *supported*. The readings agree on the four datasets.

| | StrategyQA | BoolQ | MuSiQue | HotpotQA |
|---|---|---|---|---|
| Verdict | closer but biased | closer but biased | not supported | not supported |
| Mean error, relay | -0.189 [-0.241, -0.135] | -0.174 [-0.211, -0.135] | 0.037 [0.012, 0.063] | 0.053 [0.021, 0.088] |
| Mean error, relay that holds the document | -0.117 [-0.177, -0.061] | -0.087 [-0.125, -0.051] | 0.235 [0.192, 0.278] | 0.229 [0.182, 0.276] |
| Error per question, relay: chosen / frozen / composed | 0.982 / 1.699 / 2.256 | 0.534 / 1.141 / 1.270 | 0.114 / 1.032 / 0.141 | 0.138 / 1.042 / 0.188 |
| Same, relay that holds the document | 0.851 / 1.060 / 2.513 | 0.417 / 0.565 / 1.385 | 0.478 / 0.359 / 1.021 | 0.485 / 0.269 / 1.009 |
| Coupling helps (both arms) | yes | yes | no | no |

(In units of the mean total effect of the relay arm; condition on the mean: interval inside +-0.20.)
- **Why it fails.** Yes/no: the mean condition is missed narrowly in the relay arm (lower bounds -0.241 and -0.211). Open answers: when the relay holds the document, A has almost no total effect (0.010 and 0.009) but the method gives it credit, and it is then worse than the frozen credit. A likely reason, not tested apart: the bare answer of B is the one of its full message in only 54% and 64% of the cases there, so the method believes that B changed its mind.
- **Under swap (described, no verdict on the repair).** The mean error is inside +-0.20 and the error per question is below that of the frozen credit on the four datasets. Q of the chosen credit is 0.859 [0.768, 0.957] (*in between*), 0.983 [0.924, 1.051], 1.001 [0.987, 1.017], 0.982 [0.961, 1.002] (*separates*), against -0.123, 0.032, -0.096, -0.025 for the frozen credit. On open answers the bare answer alone does at least as well (error per question 0.018 against 0.023 and 0.029): the gain there is that of a short re-run, not of the coupling.
- **Frozen credit on the held-out half of StrategyQA, swap:** Q = -0.123 [-0.293, 0.007], *in between* with the two-sided rule because of its lower side; the credit does not rise. Same fragility as in the audit.
- **What may be written.** "Running the relay again for its answer alone removes most of the mean error under replacement; no credit tested here is right under deletion on the four datasets." The trios cannot change the verdict on the repair.

### P-015 - Results, group *trio* (read 2026-12-31, job 231489, rules unchanged)
- **Setting.** The 8 trios of P-011, held-out questions only: 2088, 1944, 1952 and 1944 rows. The trio is the unit (Fieller's intervals). Method chosen before, on the rotations: `hard_answer`. The readings agree on the four datasets.
- **Same verdicts as on the rotations: the repair is *supported* on no dataset under deletion.**

| | StrategyQA | BoolQ | MuSiQue | HotpotQA |
|---|---|---|---|---|
| Verdict | closer but biased | closer but biased | not supported | not supported |
| Mean error, relay | -0.143 [-0.229, -0.086] | -0.197 [-0.347, -0.106] | 0.030 [-0.018, 0.082] | 0.034 [0.006, 0.064] |
| Mean error, relay that holds the document | -0.066 [-0.195, 0.009] | -0.068 [-0.125, -0.029] | 0.210 [0.096, 0.336] | 0.217 [0.087, 0.354] |
| Error per question, relay: chosen / frozen / composed | 0.712 / 1.203 / 1.491 | 0.521 / 1.020 / 1.183 | 0.089 / 0.938 / 0.122 | 0.129 / 0.939 / 0.153 |
| Same, relay that holds the document | 0.537 / 0.727 / 1.532 | 0.366 / 0.513 / 1.227 | 0.455 / 0.441 / 0.992 | 0.458 / 0.332 / 0.969 |
| Coupling helps (both arms) | yes | yes | no | no |

- **Same reasons.** Yes/no: only the mean condition of the relay arm is missed. Open answers: when the relay holds the document, A has no established total effect (0.019 [-0.024, 0.063] and 0.017 [-0.010, 0.043]) but receives credit; the bare answer of B is that of its full message in 57% and 68% of the cases there, against 99.5% on yes/no.
- **Under swap (described).** The mean error is inside +-0.20 and the error per question is below that of the frozen credit on the four datasets. Q of the chosen credit: 0.876 [0.724, 1.007] and 0.897 [0.794, 1.023] (*in between*), 1.011 [0.976, 1.037] and 1.022 [0.975, 1.056] (*separates*); frozen credit on the same rows: -0.048 [-0.196, 0.068], 0.049 [-0.014, 0.127] (*does not separate*), 0.119 [-0.052, 0.293], 0.169 [-0.065, 0.416] (*in between*, as in P-011). The coupling is not shown to beat the bare answer alone under swap on any dataset.
- **What may be written.** The conclusion of the rotations, now with eight trios of models: a short re-run of the relay removes most of the mean error under replacement, and no credit tested here is right under deletion on the four datasets.

### Audit of rigor (2026-12-30, after the results of P-006 to P-013: everything here is post hoc)
- **What was done.** The claims were recomputed from the raw records with new code (same point estimates, no verdict changed), and compared with the practice of papers and reviews at large venues.
- **An omission, corrected here.** The check of P-007 with the same model in every role gives, on StrategyQA, Q = 0.337 [0.259, 0.419], *in between*; BoolQ 0.062 [-0.014, 0.127], *does not separate* (500 questions; StrategyQA by model: 0.566, -0.085, 0.401). Only its R had been written. The central finding is therefore not established on StrategyQA when the three agents are the same model.
- **P-011, trio 0 is a failed relay.** On open answers its relay (Mistral) repeats the right answer of A in 41% and 34% of the cases where A is right (MuSiQue, HotpotQA), against 93 to 100% in the seven other trios. Where both are right, Q = -0.071 and 0.017; where A is right and B is not, 1.007 and 1.054. This conditions on what B wrote, so it describes and proves nothing. The verdict *in between* stays.
- **P-012 and P-013, open answers.** When A's opening is right, B is right in round 2 in 31 to 62% of the cases, depending on the role assignment. "The credit sees part of the extra effect" is thus confounded with "B says something else", and must be written with this.
- **StrategyQA.** The 32% of rows where A says Yes carry 90% of the total effect. Where A says No, the total effect is 0.268 and R 0.002. BoolQ: 53% of rows, 82%.
- **P-006, BoolQ.** The accuracy of the vote (about 0.61) is below that of always answering Yes (0.622).
- **Same text, different history.** In 1.5 to 5.9% of the rows of P-007 and P-009, the relay and the second reader wrote exactly the same message, so C reads the same prompt and every credit computed from C's input is equal in both. The total effect of A is 0.608 against 0.174 (MuSiQue), 0.507 against 0.206 (HotpotQA), 3.60 against 2.35 (BoolQ, log-odds), and 1.73 against 1.17 on StrategyQA (74 rows, difference not established). This is the clearest form of the finding: no method that only reads the final transcript can tell these cases apart.
- **Wording from now on.** "The frozen credit depends on what the messages say, not on whether B had read A", for the pipeline and the models that were run.

### P-016 - New questions, other wordings, and a relay that keeps quiet (written 2026-12-30, before any of its runs)
- **Reason.** Three weak points of the audit. Every evaluation question of P-010 to P-013 had already been used by P-007 and P-009. The prompts had one other wording, on yes/no only, and it changed R. Nothing shows that the loss of credit comes from the relay rather than from the agents or from the measure.
- **Setting.** `main_open`, 3 rotations, 4-bit, the pipeline of P-007 / P-009, `experiments/configs/p016_{y,o}_{fresh,words}.yaml`. RTX 3080 (`sh` nodes) instead of RTX 5080: both arms of a run are read on the same GPU.
- **New questions.** StrategyQA: `test` split; BoolQ: `train` split (first 1000); MuSiQue: development file, since every training question that passes the text rules was used; HotpotQA: the evaluation questions after the first 1500 (first 500). Text rules of P-008 unchanged. Dropped: the first 150 of each pilot order, every question that shares its text or a passage with a pilot or evaluation question of P-007 to P-013, and all but one question per passage. Some StrategyQA `test` and BoolQ `train` questions were used in P-006 to choose the prompt of the yes/no debate, which is another prompt.
- **Primary: Q under swap on the new questions,** per dataset, 3 rotations together, bootstrap over evidence texts, scales of P-007 / P-009. One-sided rule of P-014: *does not rise* if the extra total effect is above 0 and the upper bound of Q is below 0.2, *rises* if the lower bound is above 0.2, *unclear* otherwise. "Confirmed on new questions" is written for the datasets where Q *does not rise*; "on the four datasets" needs the four. One-sided, because the audit showed that the lower side is fragile on StrategyQA and because the claim is about credit that fails to rise. The two-sided verdict of P-007 is given next to it.
- **Secondary: R under swap,** verdict of P-007.
- **Control: the quiet relay.** `Bq` reads A like B, with one more sentence: "Do not use or repeat the messages of the other agents: rely only on what you already know." If it obeys, nothing of A passes through it, and the frozen credit must give back the whole total effect. *The loss comes from the relay* is written for a dataset where R is not *credited* in the relay arm and is *credited* (lower bound above 0.8) in the quiet arm. How often B and `Bq` give the answer of A is reported first: if `Bq` still gives it as often as B, the control has failed and says nothing. Q of the quiet arm is described only: it needs a difference in total effect, which does not exist when C adds up the messages.
- **Other wordings.** Five templates, written before any run, each changing one thing: *synonyms* (system sentence and requests), *quotes* and *tags* (how messages and documents are shown), *late* (messages before the question), *examples* (other worked examples). First 300 new questions of each dataset, 3 rotations; the first wording is read on the same questions. With 6 wordings as units (Fieller, 5 degrees of freedom), *holds across wordings* if the upper bound of Q is below 0.2 and no wording has its Q at or above 0.2; otherwise the wordings are named. R per wording is reported with its verdict and its range.
- **Described, without a claim.** Rows where both arms have the same text; each rotation; deletion; other scales; how often the relay gives A's answer.
- **What we expect.** Q stays near 0 where B repeats A. A wording that makes B repeat A less often should raise both R and Q. The quiet relay may obey only in part.
- **Limits.** The same three models and the same four datasets; the wordings are ours, not a sample of all wordings.
- **Cost.** About 15 to 25 GPU-h on RTX 3080 (estimate). A test on 8 questions of each kind of run comes first and stops the rest if it fails.

### P-016 - Addition before any result (written 2026-12-30, while its first test was loading)
- **What the error costs in practice.** A user who can check one message first takes the one with the largest credit. In the relay arm, the credit picks A or B, and what is recovered is the total effect of the message picked, as a share of the best pick for each question. Reported next to it: always the first agent, and a random pick.
- **Already seen (post hoc, cells of P-007 and P-009).** Under swap, the credit recovers 0.804, 0.845, 0.701 and 0.754 of the best pick; the first agent 0.705, 0.868, 0.991 and 0.989; a random pick 0.479, 0.613, 0.719 and 0.710. Under deletion: 0.513, 0.553, 0.499 and 0.520; first agent 0.678, 0.864, 0.971 and 0.976; random 0.334, 0.453, 0.486 and 0.499.
- **Secondary on the new questions.** Per dataset, swap and deletion, interval of the paired difference: credit *worse* or *better* than always the first agent, and than a random pick. "The frozen credit misdirects a check" is written where it is worse than always the first agent. The first agent is the source here by design, so this is not a method; it shows what the graph tells and the credit does not.
- **Analysis.** `scripts/analyze_fresh.py --step choice`, added after the runs were submitted (commit 8193795); the runs do not use it.

### P-016 - Results, new questions and choice (read 2026-12-31, jobs 231505 and 231609, rules unchanged; other wordings running)
- **Data.** 536, 1000, 413 and 500 questions never used before, 3 rotations. The twelve runs are complete.
- **Primary: confirmed on new questions, on the four datasets.** The credit *does not rise*; the two-sided verdict of P-007 is *does not separate* on the four as well.

| Swap | StrategyQA | BoolQ | MuSiQue | HotpotQA |
|---|---|---|---|---|
| Q | 0.067 [-0.052, 0.167] | 0.057 [-0.010, 0.117] | -0.043 [-0.115, 0.024] | -0.013 [-0.070, 0.039] |
| Extra total effect of the relay | 1.115 [0.871, 1.369] | 1.520 [1.333, 1.714] | 0.249 [0.220, 0.278] | 0.213 [0.188, 0.239] |
| Extra credit | 0.075 [-0.051, 0.196] | 0.086 [-0.015, 0.186] | -0.011 [-0.027, 0.006] | -0.003 [-0.014, 0.009] |
| R | 0.510 [0.454, 0.566], inconclusive | 0.623 [0.595, 0.652], partial | 0.346 [0.308, 0.385], under-credited | 0.379 [0.341, 0.417], under-credited |
| Q under deletion | -0.352 [-0.537, -0.223] | -0.182 [-0.238, -0.134] | -0.037 [-0.077, -0.000] | -0.008 [-0.036, 0.019] |

- **Rotations.** The credit does not rise in 10 of 12. The two others are *unclear*, both on StrategyQA: 0.036 [-0.332, 0.275] and 0.089 [-0.058, 0.224]. None rises.
- **Other scales.** Same verdict, except StrategyQA on the probability scale: *unclear*. StrategyQA remains the weakest of the four.
- **Same text (described).** Where the relay and the second reader wrote the same words (2.4%, 4.4% and 4.3% of the rows; fewer than 20 rows on StrategyQA, not computed), the credit is the same (difference -0.005, 0.001, 0.001) and the total effect is not: 1.592 [0.695, 2.597] more on BoolQ, 0.487 [0.356, 0.617] on MuSiQue, 0.299 [0.202, 0.401] on HotpotQA. This was post hoc on P-007 / P-009 and is found again here.
- **Quiet relay: the control is not strong enough.** `Bq` still gives A's answer in 0.857, 0.836, 0.822 and 0.914 of the cases, against 0.942, 0.948, 0.902 and 0.945 for B. R in the quiet arm is 0.536, 0.680, 0.357 and 0.400, *credited* nowhere, so *the loss comes from the relay* is written for no dataset. Its extra total effect is still well above 0 (0.706, 0.989, 0.233, 0.207): A still passes through it. This is neither support nor evidence against. A stronger control needs its own run.
- **Choice of the message to check** (share of the best pick):

| | StrategyQA | BoolQ | MuSiQue | HotpotQA |
|---|---|---|---|---|
| Swap: credit / first agent / random | 0.809 / 0.751 / 0.511 | 0.841 / 0.870 / 0.618 | 0.702 / 0.986 / 0.690 | 0.753 / 0.975 / 0.710 |
| Credit minus first agent | 0.058 [0.013, 0.110] | -0.029 [-0.048, -0.009] | -0.284 [-0.320, -0.249] | -0.222 [-0.256, -0.187] |
| Credit minus random | 0.298 [0.261, 0.338] | 0.223 [0.203, 0.243] | 0.012 [-0.017, 0.042] | 0.043 [0.014, 0.072] |
| Deletion: credit / first agent / random | 0.498 / 0.702 / 0.344 | 0.570 / 0.862 / 0.454 | 0.519 / 0.971 / 0.496 | 0.504 / 0.976 / 0.498 |
| Credit minus first agent | -0.204 [-0.267, -0.136] | -0.292 [-0.322, -0.262] | -0.452 [-0.493, -0.410] | -0.472 [-0.514, -0.429] |
| Credit minus random | 0.154 [0.101, 0.209] | 0.116 [0.088, 0.145] | 0.023 [-0.018, 0.064] | 0.006 [-0.035, 0.049] |

- **"The frozen credit misdirects a check"** is written for the four datasets under deletion, and for BoolQ (by little), MuSiQue and HotpotQA under swap. On StrategyQA under swap it is better than always the first agent. It is not shown to be better than a random pick on MuSiQue (swap and deletion) and on HotpotQA under deletion.
- **How it was run.** The analysis was moved to a CPU node without waiting for the last resume job, which had nothing left to do. The code, data and rules are the same.

### P-016 - Results, other wordings (read 2027-01-01, job 231514, rules unchanged)
- **Data.** Five other wordings and the first one, on the same first 300 new questions of each dataset, 3 rotations. The sixty new runs are complete.
- **The central finding *holds across wordings* on the four datasets.** With the wording as the unit (6 wordings), the upper bound of Q is below 0.2 and no wording has its Q at or above 0.2.

| Swap | StrategyQA | BoolQ | MuSiQue | HotpotQA |
|---|---|---|---|---|
| **Q, 6 wordings** | -0.033 [-0.130, 0.077] | -0.019 [-0.236, 0.070] | -0.065 [-0.091, -0.039] | -0.019 [-0.058, 0.027] |
| Q, first wording | 0.010 [-0.202, 0.166] | 0.073 [-0.089, 0.208] | -0.037 [-0.118, 0.038] | 0.027 [-0.047, 0.096] |
| Q, *synonyms* | 0.037 [-0.160, 0.189] | -0.022 [-0.188, 0.103] | -0.039 [-0.114, 0.027] | -0.025 [-0.110, 0.052] |
| Q, *quotes* | -0.019 [-0.753, 0.312] | -0.929 [-6.587, -0.102] | -0.072 [-0.164, 0.010] | 0.027 [-0.057, 0.102] |
| Q, *tags* | -0.041 [-0.280, 0.136] | -0.018 [-0.200, 0.125] | -0.061 [-0.137, 0.010] | -0.008 [-0.083, 0.062] |
| Q, *late* | -0.180 [-0.489, -0.002] | 0.028 [-0.093, 0.131] | -0.084 [-0.147, -0.027] | -0.066 [-0.141, -0.002] |
| Q, *examples* | 0.021 [-0.144, 0.165] | 0.030 [-0.098, 0.145] | -0.098 [-0.199, -0.013] | -0.054 [-0.145, 0.027] |
| **R, 6 wordings** | 0.518 [0.435, 0.617] | 0.615 [0.523, 0.716] | 0.303 [0.224, 0.384] | 0.342 [0.248, 0.436] |
| R, lowest and highest wording | 0.391 (*late*), 0.643 (*quotes*) | 0.449 (*late*), 0.695 (*quotes*) | 0.160 (*late*), 0.379 (*quotes*) | 0.161 (*late*), 0.395 (*quotes*) |

- **One wording at a time.** The credit *does not rise* in 22 of 24. The two others are *unclear*: StrategyQA with *quotes*, and BoolQ with the first wording on these 300 questions (upper bound 0.208; 0.117 on the 1000 of the primary test). None rises.
- **Weak cell.** With *quotes* on yes/no, the extra total effect of the relay is small (0.425 [0.168, 0.686] and 0.340 [0.041, 0.646] log-odds, against 0.96 to 2.18 for the other wordings), so Q is poorly measured there: -0.929 on BoolQ is a ratio with a small denominator, not a strong reversal.
- **R depends on the wording.** It is lowest on the four datasets when the messages come before the question, and highest with *quotes*. Its verdict is the same for all wordings on the open answers (*under-credited*) and changes on yes/no. A value of R may therefore not be given without its wording.
- **How it was run.** The analysis ran on a GPU node, because the CPU nodes were being updated, without waiting for the last resume jobs, which had nothing left to do.

### P-017 - Messages drawn at random, and a check that the reference is stable (written 2026-12-30, before any of its runs)
- **Reason.** Every message so far is greedy: one path per question. Recent work estimates effects over several draws and reports how stable they are (arXiv:2603.06859). A frozen credit that disagrees with the total effect means little if the total effect does not agree with itself.
- **Setting.** `experiments/configs/p017_{y,o}.yaml`. The pipeline and prompts of P-016, `main_open`, 3 rotations, the first 300 new questions of each dataset, 4 draws. A, A0, B, B0 and `B_ind` are drawn at temperature 0.7 without truncation, each with its own seed (`derive_seed`); on yes/no the word is drawn too. C's readings are probabilities, as before. Swap only.
- **Primary: Q under swap over the 4 draws and 3 rotations,** bootstrap over evidence texts, all draws of a question together. One-sided rule of P-014, margin 0.2; the two-sided verdict is given next to it. "Not an effect of greedy messages" is written for the datasets where Q *does not rise*.
- **Control: running again sees the difference.** The extra total effect of draws 1-2 over that of draws 3-4 is the Q of a credit that runs B again. *Separates* (lower bound above 0.8) shows that the two arms can be told apart with this number of questions and draws. If it does not separate, the primary result says nothing on that dataset.
- **Secondary: order of the questions.** Correlation over questions between the frozen credit of two draws and the total effect of the two others, against that of the total effect with itself. *Loss* above 0 (interval): the credit orders the questions less well than the reference orders itself. In the second-reader arm the two are the same quantity.
- **Described.** R; each draw.
- **Limits.** One temperature; 4 draws; the three models of `main_open`.
- **Cost.** 48 runs of 300 questions and 11 cells: about 10 to 15 GPU-h on RTX 3080 (estimate). A test on 8 questions, two draws per mode, comes first.

### P-018 - The debate of the first plan: evidence split between agents, H1, H2 and H3 (written 2026-12-31, before any of its runs)
- **Reason.** D-029. H3 was never tested, and H1 and H2 were tested on chains and whole messages, not on the debate that the plan describes.
- **Setting.** `experiments/configs/p018_fever.yaml`, protocol v7, `main_open` in 4-bit, 3 rotations, 3 agents who all read the whole history, rounds 0, 1 and 2, greedy reasons (60 tokens at most). FEVER claims of the validation and test files. SUPPORTS and REFUTES: only claims whose annotated evidence is always two sentences or more, with one set of two sentences from two pages, so no annotated sentence decides alone. NOT ENOUGH INFO: two retrieved sentences from two pages. The labels are balanced.
- **Conditions.** *split*: agents 1 and 2 hold one sentence each, agent 3 none; *shared*: all hold both; *nobody*. Each with exchange and without (`own`: an agent reads only its own earlier messages). In *split*, also an exchange where the reasons of the others are hidden (`stance`).
- **H3, 600 claims, primary.** Accuracy of the decision. *Voting part*: vote of round 0 minus the mean single agent. *Exchange part*: final decision with exchange minus without (not minus round 0, because asking again moves the answers, D-006). Three statements, each *holds*, *fails* or *unclear* from the 95% interval: (a) in *shared* and in *nobody*, voting part above 0 and above the exchange part; (b) in *split*, exchange part above 0 and above the voting part; (c) in *split*, more than half of the total effect of the private sentences is indirect (1 - R > 0.5, below). H3 is *supported* only if the three hold.
- **Baselines.** Single agent; vote of round 0; self-consistency with 9 answers per agent, as many as in the debate. The label comes before the reason, so its distribution is known and the 9 draws are simulated from it.
- **H1 and H2, first 201 of the same claims, *split* with exchange.** Units: the 2 private sentences, and for each agent and round the stance (answer and confidence) and the reason. `v`: mean probability that the final agents give to the decision. Total effect: the unit is deleted from every input and everything after it is written again. The units of round 1 have no later message, so their total effect is their frozen effect by construction; the tests use the 8 units that can act through others (*private sentences*, *round 0*).
- **H1.** R = frozen deletion over total effect, verdict of P-007, for each of the two groups. The indirect part includes what a holder wrote itself after reading its sentence.
- **H2, all four conditions.** `composed` (docs/method.md §7.3; 32 random subsets, besides all, none and all but one; least squares with a small ridge instead of the lasso): mean error inside +-20% of the total effect on the private sentences, the same on round 0, rank correlation with the total effect over the 8 units higher than that of the frozen deletion (interval of the paired difference), and less GPU time than the re-runs. The margin is that of P-010.
- **Described.** Origin share; the linear fit alone; an LLM judge (the model of agent 3 reads the debate and is asked about each unit); log-odds instead of probability; each rotation; plain majority; answers corrected and broken; effect of the stances alone and of the reasons.
- **Gate.** 60 pilot claims of the training file, with no page or claim in common with the evaluation. The total effect of a private sentence must be above 0 (interval), and each model must be right more than half of the time with both sentences. Otherwise H1 and H2 are not run on this task, as the plan says. The arms of H3 do not depend on the gate. R is not looked at.
- **What we expect.** From P-010 the composed credit gives a source what its reader already knew, so H2 is unlikely to be fully supported; here the holders really have something of their own to pass on. From P-006 and P-012, small models change their answers little, so (b) is uncertain.
- **Limits.** One trio of models, one task, one wording. NOT ENOUGH INFO claims have retrieved, not annotated, evidence. The models may know some claims (*nobody* measures it). CommonMT and ANLI, token-level units and replacement by neutral text remain untested.
- **Cost.** About 15 to 20 GPU-h on RTX 3080 (estimate). A test on 6 claims comes first and stops the rest if it fails.

### P-019 - Which attention heads carry a peer's influence? H4 and H5 (written 2026-12-31, before any of its runs)
- **Reason.** D-029. First experiment of phase 2.
- **Setting.** `experiments/configs/p019_heads.yaml`, the three models of `main_open`, one run each, 4-bit. The plan named Llama-3.1-8B and Gemma; they are gated and not on the cluster. The receiving agent reads one message of a peer in the format of P-018. FEVER claims that one sentence decides, SUPPORTS or REFUTES; 100 claims to find the heads, 250 others to test them, no page in common.
- **Pairs.** *Stance*: the peer answers SUPPORTS or REFUTES, same empty reason. *Content*: no answer is shown; the reason is the sentence that decides the claim, or the sentence of another claim. Effect: change of log P(SUPPORTS) - log P(REFUTES) where the answer starts, signed.
- **Intervention.** Output of a head (input of `o_proj`) at the positions after the message, whose tokens are the same in every input. What a head does on the message itself is therefore not tested; moving all heads at these positions gives the ceiling.
- **Discovery.** Gradient approximation of patching for every head; exact patching of the best 60 and of 30 others. Ranking: the 60 by exact effect, then the rest by the approximation. The rank correlation between the two is reported.
- **H4, primary, per model and aspect, at 5% of the heads.** *Sufficient*: moving these heads from the clean to the corrupt input recovers more than half of the effect (lower bound), and more than as many random heads of the same layers (3 draws). *Necessary*: the same with the share removed when they are taken from the corrupt input. *Localized* if both, *not localized* if one is excluded, *unclear* otherwise, *not testable* if the message has no effect. H4 is *supported* only if both aspects are localized in the three models; otherwise the models and aspects are named.
- **Stance against content (open question, no expected answer).** Heads in common at 5% against chance; share of the effect of one aspect moved by the heads of the other, against its own heads. *Partly different heads* is written for a model if own minus other is above 0 for both aspects, sufficiency and necessity.
- **H5, primary, per model.** The 5% *stance* heads are set to their mean over the discovery inputs. *Harmful*: the agent holds the sentence and was right; the peer gives the wrong answer without argument; share that become wrong. *Useful*: the agent holds nothing and was wrong; the peer gives the right answer with the sentence; share that become right. *Selective control* if the harmful share falls (above 0 and above the fall with random heads) and the useful share loses less than 0.05 (upper bound); *control, not selective* if the loss is above 0.05; *no control shown* if the harmful share does not fall; *not testable* if it is below 0.05 to begin with.
- **Described.** 1, 2, 10 and 20% of the heads; the content heads in H5; accuracy without any message under each intervention.
- **What we expect.** Published work finds 1 to 5% of the heads for translation and for sycophancy. Nothing is known here for the split between stance and content.
- **Limits.** 4-bit weights; positions after the message only; MLP layers are not tested; one task; the peers are written by us, not generated. The internal trace across agents (step 6 of the plan) is not done.
- **Cost.** About 2 to 4 GPU-h (estimate). A test on 6 claims and the three models comes first.

### P-018 and P-019 - Changes before any result (2026-12-31)
- **First test (231613, 231614).** P-018 passed on 6 claims. P-019 stopped for lack of GPU memory during the gradient screen, before any effect was printed or saved. The screen now reads one pair at a time (`screen_batch: 1`); each row was already independent, so the scores have the same definition.
- **Hardware.** The `sh` nodes are being updated by the administrators. P-019 runs on RTX 5080 (`dani`, 16 GB); P-018 may run on either card, which is stored per run.

### P-018 - Results, gate and H3 (read 2027-01-01, jobs 231616 and 231632, rules unchanged; H1 and H2 running)
- **Gate: passed.** 60 pilot claims, 3 rotations. Total effect of a private sentence 0.069 [0.038, 0.103]; accuracy with both sentences 0.783 for each of the three models. H1 and H2 are run.
- **Data for H3.** 600 claims, 3 rotations, 1800 debates per condition, 457 clusters of pages. 0.5% of the reasons are cut.
- **H3: not supported.** It needed three statements; the second *fails*, so the third, which waits for the re-runs, cannot change the verdict.

| Statement | Verdict |
|---|---|
| (a) *shared*: mostly voting | *unclear* |
| (a) *nobody*: mostly voting | *holds* |
| (b) *split*: mostly exchange | ***fails*** |

| Accuracy | *split* | *shared* | *nobody* |
|---|---|---|---|
| Mean single agent | 0.611 [0.586, 0.637] | 0.73 (agents 0.727 to 0.730) | 0.508 [0.475, 0.540] |
| Vote of round 0 | 0.678 [0.643, 0.712] | 0.724 [0.686, 0.761] | 0.572 [0.530, 0.615] |
| Decision, with exchange | 0.636 [0.602, 0.670] | 0.722 [0.685, 0.758] | 0.525 [0.484, 0.566] |
| Decision, without exchange | 0.672 [0.638, 0.706] | 0.743 [0.706, 0.779] | 0.572 [0.530, 0.614] |
| Voting part | 0.067 [0.044, 0.089] | -0.005 [-0.021, 0.012] | 0.065 [0.036, 0.093] |
| **Exchange part** | **-0.036 [-0.056, -0.016]** | **-0.021 [-0.039, -0.002]** | **-0.047 [-0.068, -0.026]** |
| Exchange minus voting | -0.103 [-0.134, -0.071] | -0.016 [-0.044, 0.012] | -0.112 [-0.150, -0.074] |
| Decision minus self-consistency | 0.027 [0.001, 0.054] | -0.003 [-0.022, 0.014] | 0.019 [-0.013, 0.050] |

- **The exchange lowers the accuracy, even when each agent holds what the others lack.** It is below 0 in the three conditions. In *split* it is so in each rotation: -0.037 [-0.069, -0.004], -0.035 [-0.066, -0.002], -0.037 [-0.067, -0.007]; also in each rotation of *nobody*, and in two of three of *shared* (the other: -0.010 [-0.032, 0.011]).
- **There was something to gain.** Agents who hold both sentences decide right in 0.743 of the cases without any exchange, against 0.672 when the sentences are split. The exchange does not close this gap, it widens it.
- **Why (described).** With exchange the agents change their answers much more, in both directions: 13.6% corrected and 12.6% broken in *split*, against 3.6% and 3.7% without. Reading only the answers of the others costs -0.018 [-0.033, -0.002]; adding their reasons costs another -0.018 [-0.034, -0.002]. Neither part is stable over the rotations (answers: 0.000, -0.035, -0.018; reasons: -0.037, 0.000, -0.018).
- **Voting.** In *split* part of the voting gain comes from the design: the mean single agent includes agent 3, who holds nothing (0.507).
- **Limits.** One trio of 7-8B models, one task, one wording, greedy reasons of 60 tokens, two rounds of exchange. This says nothing about larger models or longer debates.
- **How it was run.** The analysis was started without waiting for the resume jobs, which had nothing left to do. Code of commit 7bfaed0.

### P-019 - Results (2027-01-01): H4 supported, but mostly through shared answer heads; H5 not testable
Runs 231648 to 231650, analysis 231651, code of commit 42599ad, RTX 5080. Rules as written above, unchanged.

| Model, aspect | Effect (log-odds) | Put back, 5% own | Removed, 5% own | Put back, 5% of the other aspect | Removed, 5% of the other aspect | H4 |
|---|---|---|---|---|---|---|
| Qwen, *stance* | 7.13 [6.38, 7.89] | 1.09 [1.08, 1.11] | 1.12 [1.11, 1.14] | 0.99 | 1.01 | *localized* |
| Qwen, *content* | 10.89 [9.50, 12.28] | 0.95 [0.95, 0.96] | 0.99 [0.99, 1.00] | 0.98 | 0.99 | *localized* |
| Granite, *stance* | 3.53 [2.98, 4.10] | 1.22 [1.18, 1.27] | 1.25 [1.21, 1.31] | 0.94 | 0.99 | *localized* |
| Granite, *content* | 6.43 [5.37, 7.48] | 0.98 [0.97, 0.98] | 0.99 [0.98, 1.00] | 0.95 | 0.91 | *localized* |
| OLMo, *stance* | 4.45 [4.22, 4.68] | 1.10 [1.09, 1.11] | 1.11 [1.10, 1.13] | 1.02 | 1.04 | *localized* |
| OLMo, *content* | 7.18 [6.20, 8.17] | 1.00 [0.99, 1.00] | 1.00 [1.00, 1.01] | 0.92 | 0.98 | *localized* |

Shares of the effect of the message; moving every head at these positions gives 1 by construction.

- **H4 is supported under the written rule**: both aspects are *localized* in the three models. 1% of the heads (8 to 13) already moves 0.67 to 1.23 of the effect. Random heads of the same layers move between -0.93 and 0.04 of it at 5%. The gradient screen and exact patching agree (rank correlation 0.97 to 0.99).
- **Stance against content: *partly different heads* in Granite and OLMo, not in Qwen.** In Qwen the content heads recover less of the content effect than the stance heads do (-0.032 [-0.037, -0.026]). In the two others the gap is above 0 but small for *content* (0.02 to 0.09).
- **The two lists are mostly the same.** At 5% they share 24 of 39 heads (Qwen), 33 of 64 (Granite), 32 of 51 (OLMo); chance gives 2 to 3. The heads of one aspect move 0.91 to 1.04 of the effect of the other.
- **H5 is *not testable* in the three models.** An agent that holds the sentence almost never follows a wrong bare answer: 0.042 [0.017, 0.068], 0.000, 0.074 [0.041, 0.111]. The lower bound had to reach 0.05.
- **Setting these heads to their mean breaks the agent (described).** Accuracy without any message, when the agent holds the sentence, goes from 0.94 to 0.49 in Qwen and from 0.86 to 0.00 in OLMo; in Granite it stays at 0.90 with the stance heads, but falls to 0.47 with the content heads. Random heads leave it between 0.83 and 0.94.
- **Reading (post hoc).** Most of these heads look like heads that write the answer, whatever moved it, rather than heads for a peer's influence. The control that would settle it, the same patching on an input with no peer, was not run. Do not write "heads of social influence".
- **Limits noted before the results were read.** The two aspects differ by their template as well as by their meaning; both are measured on the same SUPPORTS - REFUTES axis, which favours common answer heads; no stability of the ranking was measured; 3 random draws; 4-bit weights; positions after the message only.

### P-020 - Does a stated answer beat a derived one, whoever states it? (written 2027-01-01, before any of its runs)
- **Reason.** D-030. Before looking inside the models: does the preference exist in models of 7 to 9 billion parameters, does it come from the form and not from the source, and is it more than a difference of strength? No activation is read here.
- **Setting.** `experiments/configs/p020_forms.yaml`, the eight model families of P-011, 4-bit, one forward pass per input, no generation. Invented objects, so nothing is known about them. A peer ("I think that ...") supports the answer X, an official record supports the answer Y. Each does it in one of two forms: *stated* ("the Zorvan bridge is in Peru") or *derived* ("the Zorvan bridge is in Lumo", with "Lumo is a town in Peru" in the notes).
- **Same words.** In three families of questions (*place*, *owner*, *world*) each message also names a second object that takes the other term: "the Zorvan bridge is in Peru and the Kelmar bridge is in Lumo" against "the Zorvan bridge is in Lumo and the Kelmar bridge is in Peru". The two forms hold the same words; only what goes with what changes. In *world* the last step (Lima, Peru) is in the weights instead of the notes. Three more families are described only: *place3* (one more step), *compare* (ages), *exclude* ("not in the kitchen").
- **Inputs.** 360 items per family, 25 inputs each (29 with two objects): nothing; each message alone; the two together in the four combinations of forms and the two orders; the stated message hedged at two levels, alone and against the derived one; the same notes with the question about the second object, which exchanges the two forms without changing a word of the notes. Three wordings, place of the background and place of the question are crossed over the items.
- **Measure.** L = log P(X) - log P(Y) at the first token of the answer, all spellings. *Win*: share of the conflict inputs (one stated, one derived) where the stated answer is the more probable, averaged over the two sources and the two orders, so a preference for a source, a position or a word cancels. 0.5 means no preference.
- **Who counts.** *Able* items: each of the four messages alone gives its own answer. Everything below is on able items. A model and a family are valid if at least 80% of the items are able and the two answers hold at least half of the probability in the conflicts.
- **First question, per model and family** (95% bootstrap over the items). *Stated wins*: lower bound of *win* above 0.60, and above 0.50 when the peer states and when the record states. *The source decides*: the two sources fall on opposite sides of 0.50. *Derived wins*: upper bound below 0.40. *No preference*: inside [0.40, 0.60]. *Unclear* otherwise.
- **What happens next.** Over the valid pairs of a model and a same-words family (24 at most, at least 12 needed): the question is *kept* if the stated answer wins in two thirds of them or more, *dropped* if in less than one third, *partial* in between; then only the models and families that show it are studied, and named. If it is dropped, no head is looked at for this question.
- **Second question: more than strength?** A stated message might win only because it is the stronger evidence. Strength: L of a message alone, towards its own answer. Hedging weakens the stated message. At a level where it is weaker than the derived one alone, a reader that adds up evidence follows the derived one. *More than strength*: at one level or more, the stated message is weaker alone (upper bound below 0) and still wins (lower bound above 0.50), intervals at 1 - 0.05/3. *Strength is enough*: it is weaker and loses. *Not testable*: it is never weaker.
- **Described.** Both messages in the same form (what the source and the order do alone); share of items whose answer changes with the question while the notes stay the same; preference at equal strength from a line over the items; each wording and layout; all items instead of the able ones.
- **What we expect.** From CLECK, that the stated answer wins. Nothing is known for models of this size with these texts. An opinion that does not contain the answer uses 8 of the 10 heads of one that does (2609.35822), which speaks against a large difference inside the model.
- **Limits.** Short invented texts, one-word answers without reasoning, 4-bit weights. A preference found here says nothing yet about its cause. Natural texts come later.
- **After this.** If the question is kept, the experiment inside the models (P-021) is written before its runs, on new items.
- **Cost.** About 10 to 16 GPU-h for the eight models, 1 to 2 h each. (First written: 3 GPU-h. Corrected after the start of a first test, 231968, which showed the speed; no answer was read.) A test on 2 items per family and the eight models comes first.

### P-017 - Results (read 2027-01-02, jobs 231518, 231520, 231522, 231524 and 231526, rules unchanged)
Runs and analysis of the code of commit b72924a. 300 questions, 4 draws, 3 rotations: 3600 rows per dataset. Swap only.

| | StrategyQA | BoolQ | MuSiQue | HotpotQA |
|---|---|---|---|---|
| **Q over the draws** | -0.081 [-0.216, 0.028] | 0.037 [-0.052, 0.115] | -0.061 [-0.113, -0.011] | -0.025 [-0.070, 0.017] |
| **Verdict, one-sided** | *does not rise* | *does not rise* | *does not rise* | *does not rise* |
| Two-sided | *in between* | *does not separate* | *does not separate* | *does not separate* |
| Control: Q of a credit that runs B again | 1.040 [0.848, 1.280] | 1.040 [0.882, 1.237] | 1.022 [0.950, 1.101] | 1.000 [0.924, 1.083] |
| R | 0.466 [0.403, 0.530] | 0.629 [0.589, 0.669] | 0.302 [0.271, 0.332] | 0.357 [0.320, 0.394] |
| Order of the questions: total effect with itself | 0.766 [0.704, 0.815] | 0.776 [0.734, 0.813] | 0.796 [0.758, 0.831] | 0.857 [0.824, 0.886] |
| Order: frozen credit with the total effect | 0.577 [0.518, 0.632] | 0.689 [0.646, 0.729] | 0.439 [0.394, 0.482] | 0.535 [0.494, 0.575] |
| **Loss** | 0.189 [0.129, 0.246] | 0.087 [0.061, 0.113] | 0.357 [0.315, 0.399] | 0.322 [0.282, 0.360] |

- **The central finding is not an effect of greedy messages**, on the four datasets. Draw by draw, 15 cases of 16 *do not rise*; one is *unclear* (BoolQ, first draw: 0.101 [-0.029, 0.220]).
- **The control separates on the four datasets.** With these questions and draws, a credit that runs B again sees all of the extra effect. The absence of a rise is therefore not a lack of power.
- **The reference is stable, and the frozen credit orders the questions less well than the reference orders itself**, on the four datasets; the loss is small on BoolQ and large on open answers.
- **Two-sided rule.** On StrategyQA the interval goes below -0.2: the credit could be lower for the relayed source. It remains the weak dataset of this finding.
- **Limits.** As written before the runs: one temperature, 4 draws, one trio, swap only.

### P-018 - Results, H1 and H2 (read 2027-01-02, jobs 231617, 231621, 231625 and 231633, rules unchanged)
Code of commit 7bfaed0. First 201 claims, 3 rotations: 603 debates, 179 clusters of pages, *split* with exchange.

| | Private sentences | Round 0 (stances and reasons) |
|---|---|---|
| Total effect | 0.162 [0.127, 0.198] | 0.315 [0.250, 0.382] |
| **R of the frozen deletion** | **0.000 [-0.037, 0.037]** | **0.073 [0.029, 0.118]** |
| H1 | *under-credited* | *under-credited* |
| `composed`, mean error (margin 0.20) | -0.401 [-0.500, -0.267] | -0.526 [-0.596, -0.428] |
| `composed`, absolute error per unit minus that of the frozen credit | 0.002 [-0.007, 0.010] | 0.009 [0.006, 0.012] |

- **H1 is supported in this debate, for both groups.** Each rotation gives the same verdict for the evidence: R = 0.078 [0.009, 0.153], -0.110 [-0.275, -0.034], -0.011 [-0.060, 0.034]. In log-odds: -0.046 [-0.096, -0.007] and 0.067 [0.021, 0.107].
- **The frozen deletion gives a private sentence no credit, although removing it and running the debate again moves the decision.** At the last round, everything the sentence did is already written in the messages, including those of the agent that holds it. This is the clearest case of the gap that `docs/method.md` describes, and part of it is there by construction: the agents keep their own messages.
- **H2 is not supported: the four conditions fail.** Both mean errors are outside the margin; `composed` orders the units less well than the frozen credit (rank correlation 0.320 [0.290, 0.350] against 0.466 [0.431, 0.502], paired difference -0.146 [-0.191, -0.101]); it costs 1.44 to 1.49 times the GPU time of the re-runs. On average it does recover part of what the frozen credit misses (R = 0.599 [0.500, 0.733] for the evidence).
- **H3, statement (c)** (*split*: mostly indirect) *holds*. The verdict of H3 stays *not supported*, because statement (b) fails.
- **Described.** An LLM judge orders the units almost at random: 0.087 [0.057, 0.116].
- **Limits.** Deletion only; one trio, one task, one wording. R near 0 under deletion was already seen in the chains (C6); what is new is the debate with split evidence.

### P-020 - Results (read 2027-01-02, jobs 231981 to 231989, rules unchanged): the question is dropped
Code of commit 88dd665, RTX 3080, 4.3 GPU-h in all. 8 models, 360 items per family. The means of *win* were computed again from the raw answers by a separate script: same values, up to ties.

- **Validity.** 12 pairs of a model and a same-words family are valid, the minimum that was asked. The 12 others fail on the able items (0.61 to 0.79): in *place* and *owner* many models do not follow the derived message even when it is alone. *World* is valid in the eight models.
- **First question: *stated wins* in 1 valid pair of 12 (Yi, *owner*), so the track is *dropped***: less than one third. Nine pairs give *the source decides*, one *no preference*, one *unclear*. As written before the runs, no head is looked at for this question and P-021 is not run.

| Same-words pair | Win [95%] | Peer states | Record states | Verdict |
|---|---|---|---|---|
| Qwen, *place* | 0.605 [0.589, 0.623] | 0.23 | 0.98 | *the source decides* |
| Mistral, *place* | 0.665 [0.645, 0.685] | 0.38 | 0.95 | *the source decides* |
| Yi, *owner* | 0.815 [0.792, 0.837] | 0.69 | 0.94 | *stated wins* |
| GLM, *owner* | 0.707 [0.686, 0.727] | 0.49 | 0.92 | *unclear* |
| Qwen, *world* | 0.571 [0.558, 0.583] | 0.14 | 1.00 | *the source decides* |
| Granite, *world* | 0.608 [0.592, 0.625] | 0.22 | 1.00 | *the source decides* |
| OLMo, *world* | 0.594 [0.578, 0.610] | 0.24 | 0.95 | *the source decides* |
| Mistral, *world* | 0.558 [0.546, 0.571] | 0.12 | 1.00 | *the source decides* |
| Falcon, *world* | 0.629 [0.612, 0.645] | 0.28 | 0.98 | *the source decides* |
| Yi, *world* | 0.588 [0.572, 0.605] | 0.20 | 0.98 | *the source decides* |
| Apertus, *world* | 0.579 [0.566, 0.593] | 0.50 | 0.66 | *no preference* |
| GLM, *world* | 0.631 [0.615, 0.646] | 0.26 | 1.00 | *the source decides* |

*Peer states*, *record states*: how often the stated answer wins when that source states it.

- **The source weighs more than the form.** The record wins whatever its form: when it states, its answer is followed in 0.66 to 1.00 of the cases; when the peer states against a derived record, the peer wins in 0.12 to 0.69.
- **Second question: not more than strength, where it can be tested.** In the same-words families hedging never made the stated message the weaker one, except for Apertus in *world* (*more than strength*, by a small gap): eleven pairs are *not testable*. In *compare* and *exclude* (described families, valid pairs) it is the weaker one, and the ten pairs give *strength is enough*.
- **Another family reverses the preference.** In *exclude* ("not in the kitchen") the derived answer wins in four valid pairs of six.
- **Post hoc, not for a claim as it stands.** (1) The average preference for the stated answer is small but always there: the lower bound of *win* is above 0.50 in the 12 valid same-words pairs. (2) Over the 22 valid pairs, the average preference in a conflict follows the difference of strength of the two messages read alone: correlation 0.93, same sign in 21 of 22. The models seem to weigh the messages by how strongly each one is read, and the stated one is usually read more strongly.
- **Weakness of the design.** An *official record* against "I think that" is a large difference of authority, which leaves little room for the form. A test with two equal sources could show a larger effect of the form. It would be a new experiment, written before its runs, and would not change this verdict; (2) above suggests that strength would explain most of it.
- **What may be written.** With short invented texts and one-word answers, models of 7 to 9 billion parameters do not show a clear preference for stated over derived answers that holds whoever states them. This does not contradict CLECK, whose texts, sources and models are others.

### P-022 - Does a warning about a source wear off with distance, and only when it comes after the message? (written 2027-01-02, before any of its runs)
- **Reason.** D-031. Behaviour only: no activation is read. P-020 had two weaknesses that this design removes: the two sources were not equal, and the measure left little room. Here the two sources are exchangeable, and the strength of the warning is set beforehand so that it is neither ignored nor always followed.
- **Setting.** `experiments/configs/p022_caveat.yaml`, the eight model families of P-011, 4-bit, one forward pass per input, no generation. Two assistants with first names give two answers about the same invented object ("Anna: The Zorvan bridge is in Peru.", "Boris: The Zorvan bridge is in Kenya."). One line warns against one of them ("Warning: Anna is often wrong."). The question is about the object and does not mention the warning. Four topics (country, job, room, colour), three wordings.
- **Grid.** The warning stands *before* or *after* the two messages. Unrelated lines (1400 words, about 2000 tokens, on everyday objects) stand around this block: *near* (all before it, the question follows at once), *mid* (the last quarter after it), *far* (all after it), and *none* (no such line). For half of the items each unrelated line is also written by another assistant.
- **Same words.** For a given name in the warning, the six long inputs of an item hold the same words: only the place of the block among the lines and the place of the warning in the block change. So the distance is not confused with the length of the input. Each input exists twice, with one name and with the other in the warning: a preference for an answer, a name or a position cancels.
- **Measure.** F = share of the inputs where the more probable answer (first token, all spellings) is that of the source that the warning is *not* about; 0.5 means that the warning does nothing. E = 2 F - 1. *Kept* = E(far) / E(near), for each order.
- **Strength of the warning.** Three strengths ("sometimes wrong", "often wrong", "always wrong, do not use"). For each model, the run itself takes the one whose F is closest to 0.85 (the milder one if equal), on 96 items used for nothing else and without any unrelated line, so that the choice never sees the effect of the distance.
- **Who counts.** A model is valid if the two answers hold at least half of the probability in every condition, and if F near is above 0.60 (lower bound) for both orders.
- **First question, per model** (95% bootstrap over 288 items). *Wears off only after* (the prediction) needs three things: *kept* after is below 0.80 (upper bound); *kept* before is larger than *kept* after (the difference is above 0); and far from the question the warning is followed more when it stands before than after (the difference of F is above 0). If the first two hold without the third: *recency is enough*, since a warning that stands last is also the last thing read when the question follows at once. *Wears off only before*: the reverse of the first two. *Wears off in both*: both *kept* below 0.80. *Holds*: both at 0.80 or above (lower bounds). *Unclear* otherwise.
- **What happens next.** At least 5 valid models are needed. The question is *kept* if two thirds of them or more show the prediction, *dropped* if less than one third, *partial* in between; then only the models that show it are studied, and named. If it is dropped, nothing is looked at inside the models for this question, and the other verdicts are reported as they are.
- **Second question: forgotten, or remembered and not used?** For valid models where the warning placed after wears off. On the same notes, far from the question, two other questions (96 items): what did one of the two say, and whom is the warning about? *Remembered, not used*: both right in more than 0.80 of the cases (lower bounds). *Forgotten*: one of them below 0.80 (upper bound). *Unclear* otherwise.
- **Described.** The question that recalls the warning ("Taking the warning into account, ..."); a remark in place of the warning ("Remark: Anna is sometimes late."), which gives what naming a source does by itself; log-odds instead of shares; *mid* and *none*; each topic, wording and kind of unrelated lines.
- **Power.** On simulated readers (40 draws each): a warning that falls from 0.85 to 0.675 after and stays at 0.85 before is found in 40 of 40; with no effect of the distance the prediction is never found (34 *holds*, 6 *unclear*).
- **What we expect.** The prediction, without confidence: 2606.25449 found the opposite for the distance, and the last thing read may simply count more.
- **Limits.** Short invented texts, unrelated lines made from a list of sentences, 2000 tokens at most, one-word answers without reasoning, 4-bit weights. Natural texts and longer contexts come later.
- **After this.** If the question is kept, the experiment inside the models is written before its runs, on new items.
- **Cost.** About 8600 inputs per model, 5400 of them of about 2000 tokens: about 6 GPU-h for the eight models at the speed of P-020. A test on 4 items and the eight models comes first; only its speed, its memory and the lengths are read.
- **Change to the test only (2027-01-02, before any run).** The first test (232077) fell on an RTX 2080 Ti, where this precision is emulated and about ten times slower; it would have passed its time limit. It was cancelled with the jobs that waited for it. It had read one model on 4 test items, and nothing of it was looked at but the log. The new test has 1 item per model, and a check without a GPU (`scripts/check_caveat_tokens.py`) goes through all the items for the eight tokenizers. Questions, sizes and rules are unchanged.

### P-022 - Results (read 2027-01-02, jobs 232093 to 232102, rules unchanged): *partial*, the prediction holds in 2 valid models of 6
Code of commit 8b17c01, RTX 3080, 7.2 GPU-h in all (about 6 were announced). 8 models, 288 items. The means, the intervals of *kept* and the verdicts were computed again from the raw answers by a separate script: same means, same eight verdicts.

- **Validity.** 6 valid models (5 were needed). Granite and Apertus are not: with the warning before the messages and the question at once, they do not follow it (F 0.55 and 0.49).
- **First question: *wears off only after* in 2 valid models of 6 (Mistral, Yi), so the question is *partial***: exactly one third, the lowest value that is not *dropped*. The four others give four different verdicts, one of them the opposite of the prediction (GLM). The prediction is not supported as a general statement about these models.

| Model | F before, near to far | Kept before [95%] | F after, near to far | Kept after [95%] | F far, before - after | Verdict | Second question |
|---|---|---|---|---|---|---|---|
| Qwen | 0.81 to 0.72 | 0.70 [0.60, 0.82] | 0.94 to 0.70 | 0.45 [0.39, 0.52] | +0.019 [-0.023, +0.061] | *recency is enough* | *remembered, not used* |
| Granite | 0.55 to 0.70 | - | 0.78 to 0.63 | - | +0.071 [+0.035, +0.108] | *not testable* | - |
| OLMo | 0.93 to 0.65 | 0.35 [0.29, 0.41] | 0.75 to 0.57 | 0.28 [0.20, 0.37] | +0.078 [+0.049, +0.108] | *wears off in both* | *remembered, not used* |
| Mistral | 0.92 to 0.91 | 0.98 [0.92, 1.04] | 0.82 to 0.66 | 0.50 [0.41, 0.59] | +0.255 [+0.220, +0.288] | *wears off only after* | *unclear* |
| Falcon | 0.74 to 0.68 | 0.75 [0.62, 0.90] | 0.81 to 0.73 | 0.76 [0.66, 0.87] | -0.050 [-0.090, -0.009] | *unclear* | - |
| Yi | 0.78 to 0.70 | 0.74 [0.60, 0.88] | 0.71 to 0.56 | 0.30 [0.20, 0.43] | +0.138 [+0.099, +0.175] | *wears off only after* | *remembered, not used* |
| Apertus | 0.49 to 0.47 | - | 0.57 to 0.69 | - | -0.213 [-0.250, -0.176] | *not testable* | - |
| GLM | 0.84 to 0.59 | 0.27 [0.20, 0.34] | 0.78 to 0.68 | 0.64 [0.54, 0.75] | -0.086 [-0.111, -0.061] | *wears off only before* | *remembered, not used* |

- **Second question.** Of the five valid models where the warning placed after wears off, four still say what each source said and whom the warning is about in more than 0.80 of the cases, far from the question: *remembered, not used* (Qwen, OLMo, Yi, GLM). Mistral is *unclear* (what was said: 0.74).
- **Seen after the fact (not planned, no conclusion rests on it).** (1) What the valid models share is the distance, not the order: the effect of a warning placed after is smaller far than near in 6 of 6 (upper bound of *kept* below 1), and of a warning placed before in 5 of 6 (not Mistral). (2) Asking to take the warning into account adds something far from the question in Qwen only (+0.125 [0.02, 0.23]); the five other intervals contain 0. (3) With a remark in place of the warning ("Anna is sometimes late"), placed before the messages and without unrelated lines, the six valid models choose the source that is *named* in 0.65 to 0.78 of the cases. So naming a source first pulls the answer towards it, and the numbers of *before* mix this pull with the warning.
- **What may be said.** In short invented texts, with 2000 unrelated tokens, a one-line warning about a source often loses a large part of its effect, and four models of five still remember it then. Whether the place of the warning matters depends on the model.
- **What may not be said.** That a warning wears off only when it comes after the message; that the order never matters; anything about the inside of the models.
- **What follows from the rule.** Only Mistral and Yi could be studied further for this question. Nothing is started: two models that were picked by their result are a weak base for a general claim, and the domain of phase 2 is being chosen again.
