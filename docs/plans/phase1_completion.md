# Phase 1 completion plan (draft, 2026-12-07)

Goal: one complete, pre-registered set of runs from which Phase 1 can be concluded, with every weakness found in runs P-001 to P-005 either fixed or measured.
Status: draft. Items marked **[team]** need the team's agreement (`docs/method.md`, protocol, downloads > 20 GB, runs > 1 GPU-hour).

Reference cost (RTX 5080, 4-bit, batch 8): 500 questions x 13 schedules x rounds 0..2 = ~0.25 GPU-hour per run (~34-57 ms per prompt).

## 1. Weaknesses of the current runs and what to do about each

| # | Weakness (report of 2026-12-07) | Action |
|---|---|---|
| W1 | The no-exchange reference drifts: final vote 0.018 to 0.154 below round 0 in every run. Cause unknown (format of rounds >= 1: no answered examples in that format, instruction "Taking these answers into account", "(you do not see the answers of the other agents)"). | Diagnose on existing data (who flips, in which direction, link with P(Yes) and the No bias). Then a pilot of prompt variants on **calibration questions only** (never evaluation questions). Then protocol v3 **[team]**. |
| W2 | E0 alerts in 7 of 8 runs: P(Yes) alone vs in a batch differs by up to 0.087. | Find the cause on `gpu_inter` (padding, 4-bit kernels, attention implementation). Fix (batch 1, or batches of equal length without padding) and check that the gap is < 0.02 (or explain the residual). |
| W3 | Bias toward "No"; the offset is estimated on the round-0 format only (Q-003). | Report every run with and without the median offset (offset is a re-read of the same log-odds: no extra GPU for round 0; later rounds differ because agents read different answers, so the median runs are separate runs). A per-format offset changes `docs/method.md` §5.3 **[team]**. |
| W4 | n = 500: intervals of about +/-0.02-0.03. | Use whole datasets: StrategyQA train (1603), BoolQ validation (3270). Offset questions must then come from outside the evaluation set (see W4b). |
| W4b | With whole datasets, the median-offset questions can no longer be "the next questions of the permutation". | Take them from another split (BoolQ train; for StrategyQA, a split-off held-out part) and record it in a decision entry. |
| W5 | One deterministic run per setting ("seed 0"). The readout is deterministic, so a new seed only changes the question sample and the holders. | Replace "seeds" by the real sources of variation: (a) all questions (W4); (b) the assignment of models to positions Agent 1/2/3 (3 cyclic permutations), which also separates the effect of a name/order from the model; (c) 2 paraphrases of the prompt (robustness, `docs/experiments.md` §5); (d) 3 holder permutations for private evidence. |
| W6 | One model trio, 4-bit. | Second trio for generality **[team: downloads]**: `small_open` (1.5-2B, bf16, unquantized, ~10 GB) and/or another 7-9B trio in 4-bit (gated models need `HF_TOKEN` in the environment). |
| W7 | Secondary contrasts not corrected for multiple comparisons. | Pre-register a small set of confirmatory contrasts; correct the rest (Holm within each family); report everything. |
| W8 | H4a (more disagreement with private evidence) has no interval; following/influence rates have no interval. | Paired bootstrap for both. |
| W9 | Round 1 vs round 2: the curves differ at round 1 and meet at round 2; only 3 rounds. | Rounds 0..4 (decision stays at round 2 for the primary contrast; later rounds are reported). Schedules that switch exchange on/off over time. |
| W10 | P-003: one question changed stratum (batch numerics). | Disappears with W2; re-checked. |
| W11 | H1 and H2 (Phase 1b: who caused the decision) are not measured. | M3: frozen and re-run deletion of `a{j}.r{t}.answer` (DE, TE, IE) on chains and the complete graph; M4: composed estimator vs re-run deletion. |
| W12 | Only yes/no datasets with shared or self-made private evidence. | Third dataset with annotated evidence: FEVER, binarised (SUPPORTS/REFUTES), evidence sentences as private information (Q-005). |
| W13 | Phase 1 was meant to be redone in bf16 on the same models (D-019); no GPU >= 24 GB on the DCE. | Not fixable on the DCE; stated as a limitation. |

## 2. Steps

0. **Scope and agreements** (decided 2026-12-07 by the project owner, on behalf of the team):
   - scope: H0, H1 and H2 (M2 completed, M3, M4); H3 (justifications, M5) later;
   - protocol v3 approved if the W1 diagnosis calls for it, chosen by a rule written before the pilot;
   - second trio: `small_open` in bf16 (download < 20 GB); no gated models;
   - schedule: the H0 runs first, ready for the defense on 10 December; M3/M4 after;
   - FEVER (W12) after the defense, with M3/M4.
1. **Diagnose W1 and W2** on existing data and short `gpu_inter` jobs. No new evaluation run.
2. **Protocol v3** (if W1 calls for it): pilot of variants on calibration questions, choice by a rule written before the pilot, decision entry, `protocol_version` bump.
3. **Code** (notebook until the package exists, D-017): whole datasets, held-out offset questions, position permutations, paraphrases, rounds 0..4, new schedules, FEVER loader, batch fix, deletion (M3) and composed estimator (M4), analysis with intervals and Holm. Every change tested with `MODE=mock` and a 10-question smoke run.
4. **Pre-registration P-006** in `docs/decisions.md`: hypotheses, confirmatory contrasts, metrics, sample sizes, analysis, cost.
5. **Runs** on the DCE (`gpu_prod_night`, 4 jobs at a time), resumable; one job per (dataset, evidence, permutation, prompt, offset).
6. **Analysis and report**: one script from the `long_table.csv` files to all tables and figures; report regenerated from it.
7. **Stage reports** `docs/reports/M2.md` (and M3/M4 if in scope).

## 3. Work split (agents) and cross-checks

| Agent | Owns | Checked by |
|---|---|---|
| Diagnosis | W1, W2, W3 analyses and the pilot | Reviewer |
| Code | notebook/scripts changes, mock and smoke tests | Reviewer + Analysis (runs its pipeline on the mock outputs) |
| Runs | job scripts, submission, monitoring, completeness checks | Code (checks configs and hashes) |
| Analysis | analysis script, figures, report | Reviewer (recomputes a sample of numbers independently) |
| Reviewer | conformity with `docs/method.md`, pre-registration, CLAUDE.md rules | — |

Rule: no evaluation run starts before the pre-registration is written and the Reviewer has signed off the code and the configs.
