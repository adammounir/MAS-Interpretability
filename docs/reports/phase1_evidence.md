# Phase 1 - Evidence register

What the paper may claim, and where each number comes from. Numbers are copied from the files named here; if they disagree, the file is right. Definitions: `docs/method.md`. Rules fixed before each run, full results and corrections: `docs/decisions.md`. Result files are not in git; they are archived with the SHA-256 of every file (see *Data*). Status on 2026-12-30: P-010, P-011 (other models) and P-012 (real debate) are finished; P-013 (debate read by a silent judge) is finished; P-014 (attention and gradient credits) is finished: no score rises with the relay, but the general claim is not written (`docs/decisions.md`). P-015 (a repaired credit) is read on the rotations: *supported* on no dataset. The audit of 2026-12-30 (`docs/reports/rigor_audit.md`) recomputed the claims and restricts how several of them may be written: read it first. On 2027-01-01, P-016 is finished (C13 to C15) and H3 is read in P-018 (C16). On 2027-01-02, P-017 (C17, C18) and the influence part of P-018 (C19) are read: every phase-1 run is finished.

## Claims
Intervals: 95%, bootstrap over questions, for the models and role assignments that were run. Order of the four datasets: StrategyQA, BoolQ, MuSiQue, HotpotQA.

| # | Claim, as it may be written | Numbers | Kind | Source |
|---|---|---|---|---|
| C1 | With answer-only 7-8B agents, the interaction graph does not change the accuracy of the vote (complete graph minus no exchange, round 2) | -0.001 [-0.006, 0.003], 4873 questions, 3 role assignments | Pre-registered (P-006). "Within +-1 point" is a margin chosen afterwards | S1 |
| C2 | With 1.5-2B models the same contrast is positive, but answers drift without any exchange and shift towards Yes | 0.022 [0.014, 0.030] | Exploratory | S1 |
| C3 | When a relay repeats a source, the frozen credit returns only part of the source's total effect | R = 0.542 [0.505, 0.580], 0.598 [0.582, 0.615], 0.330 [0.310, 0.350], 0.394 [0.373, 0.415] | Pre-registered, primary (P-007, P-009). H1 (R < 0.5) is **not** supported on yes/no, supported on open answers | S2, S3 |
| C4 | On average the frozen credit does not reflect the extra total effect that a source gains by being relayed, compared with a second reader of the same document | Q = -0.057 [-0.165, 0.033], 0.034 [-0.002, 0.068], -0.072 [-0.108, -0.039], -0.007 [-0.038, 0.023] | Pre-registered, secondary | S2, S3 |
| C5 | The relay is visible in the text, but the credit ignores it | Win of word overlap 0.626, 0.676, 0.786, 0.740; win of the credit 0.495, 0.509, 0.474, 0.496 | Post hoc, rule fixed before the calculation (step 0) | S4, S5 |
| C6 | Deletion credits the source even less than swap | R = 0.054, 0.143, 0.012, 0.021 | Pre-registered check | S2, S3 |
| C7 | On open answers the same holds under deletion; on yes/no the deletion credit moves against the relayed source | Q under deletion = -0.357 [-0.472, -0.266], -0.184 [-0.244, -0.132], -0.036 [-0.056, -0.017], -0.002 [-0.021, 0.016] | Pre-registered (P-010, H-a) | S7 |
| C8 | On open answers a relay is credited like a word-for-word copy | R minus copy = -0.026 [-0.040, -0.013], -0.004 [-0.017, 0.009]; yes/no 0.255 [0.216, 0.302], 0.139 [0.115, 0.166] | Pre-registered (P-010, H-b) | S7 |
| C9 | The composed credit does not repair this: it over-credits A when the relay holds the document itself (H2 not supported, 4 of 4) | Mean error in arm `Bb`, share of the total effect of arm B: 0.224, 0.536, 1.010, 0.957 | Pre-registered (P-010, H2) | S7 |
| C10 | Over 8 model trios (8 families), C4 holds on yes/no questions; on open answers it is **not established** | Q = 0.017 [-0.112, 0.122], 0.055 [-0.009, 0.130], 0.099 [-0.092, 0.292], 0.149 [-0.129, 0.406] | Pre-registered (P-011); the last two are *in between* | S9 |
| C11 | In a real debate (HotpotQA, one trio) the credit sees part of the extra effect, and the source is still under-credited | Q = 0.507 [0.310, 0.806]; R = 0.344 [0.286, 0.406] | Pre-registered (P-012); refutes C4 as a statement about debates | S10 |
| C12 | In a two-agent debate read by a silent judge (open answers, one trio) the credit sees part of the extra effect, not all of it | Q = 0.374 [0.270, 0.461], 0.450 [0.371, 0.525]; R = 0.633 [0.590, 0.676], 0.602 [0.558, 0.649] | Pre-registered (P-013); same direction as C11 | S11 |
| C13 | C4 is confirmed on questions never used before, on the four datasets | Q = 0.067 [-0.052, 0.167], 0.057 [-0.010, 0.117], -0.043 [-0.115, 0.024], -0.013 [-0.070, 0.039] | Pre-registered, primary (P-016) | S12 |
| C14 | Used to choose which message to check first, the frozen credit does worse than always taking the first agent of the chain | Share of the best pick, credit minus first agent, deletion: -0.204, -0.292, -0.452, -0.472, all intervals below 0; swap: 0.058 (better), -0.029, -0.284, -0.222 | Pre-registered, secondary (P-016); already seen post hoc on P-007 / P-009 | S12 |
| C15 | C4 holds across six wordings of the prompts, on the four datasets | Q = -0.033 [-0.130, 0.077], -0.019 [-0.236, 0.070], -0.065 [-0.091, -0.039], -0.019 [-0.058, 0.027]; the wording is the unit | Pre-registered (P-016) | S13 |
| C16 | In a debate of three 7-8B agents on FEVER, the exchange lowers the accuracy of the decision, even when the evidence is split between the agents (H3 not supported) | Decision with minus without exchange: -0.036 [-0.056, -0.016] split, -0.021 [-0.039, -0.002] shared, -0.047 [-0.068, -0.026] nobody | Pre-registered, primary (P-018): the rule asked for a gain in *split* and it *fails*; the sign in *shared* and *nobody* is read from the same intervals | S14 |
| C17 | C4 is not an effect of greedy messages: it holds over four draws at temperature 0.7, on the four datasets, and a credit that runs B again sees the whole extra effect | Q = -0.081 [-0.216, 0.028], 0.037 [-0.052, 0.115], -0.061 [-0.113, -0.011], -0.025 [-0.070, 0.017]; control 1.040, 1.040, 1.022, 1.000, lower bounds 0.848 to 0.950 | Pre-registered, primary (P-017), one-sided rule | S15 |
| C18 | The frozen credit orders the questions less well than the total effect orders itself from one draw to another | Loss of correlation: 0.189 [0.129, 0.246], 0.087 [0.061, 0.113], 0.357 [0.315, 0.399], 0.322 [0.282, 0.360] | Pre-registered, secondary (P-017) | S15 |
| C19 | In a debate on FEVER where the evidence is split, the frozen deletion gives a private sentence no credit although it moves the decision (H1 supported there); the composed credit does not repair it (H2 not supported) | R = 0.000 [-0.037, 0.037] for the sentences, 0.073 [0.029, 0.118] for round 0; total effect of a sentence 0.162 [0.127, 0.198]; composed: mean error -0.401 [-0.500, -0.267] and -0.526 [-0.596, -0.428], 1.44 to 1.49 times the cost of the re-runs | Pre-registered (P-018) | S16 |

## What must be written next to them
- **C3.** Same verdict in every robustness check on MuSiQue only. R per rotation goes from 0.155 to 0.671. If C simply adds two identical messages, R = 0.5 in log-odds: a value near 0.5 is plain repetition, not a defect.
- **C4.** The total effects differ by construction (`B_ind` never reads A); the finding is that the credit does not move. It holds in 9 of 12 role assignments. Exceptions: StrategyQA rotations 0 and 1 (*in between*) and MuSiQue rotation 1 (-0.231 [-0.337, -0.140], less credit to the relayed source). Measured under swap; for deletion see C7: by the rule of P-010, the claim is *swap only* on yes/no.
- **C4, wording (audit).** "The frozen credit depends on what the messages say, not on whether B had read A." Same model in every role (P-007 check, 500 questions): Q = 0.337 [0.259, 0.419] on StrategyQA, *in between*, and 0.062 [-0.014, 0.127] on BoolQ. On StrategyQA the verdict of the main trio is lost if the 10 most influential of 1603 questions are removed; the one-sided reading (the credit does not rise) needs 69.
- **C5.** The overlap is a modest signal on yes/no questions and is not visible with the `own` wording, nor in rotation 1 of StrategyQA and BoolQ.
- **C8.** On yes/no the source keeps more credit than with a copy in log-odds, but on the probability scale the verdicts are *repetition explains it* and *unclear*.
- **C9.** In arm B alone the composed credit is nearly right on average on three datasets. Partial support was known from step 0 before the run.
- **C10.** One trio of 8 (Qwen, Mistral, Falcon3 as A, B, C) has Q = 0.538 and 0.747 on open answers and is kept. C4 may not be written for "the model families tested".
- **C10, trio 0 (audit).** Its relay repeats A's right answer in 41% and 34% of cases on open answers, against 93 to 100% in the other trios: a failed relay. Descriptive, the verdict stays.
- **C11, C12 (audit).** On open answers, when A's opening is right, B is right in round 2 in 31 to 62% of cases by role assignment, so what the credit "sees" is confounded with B saying something else.
- **C11.** Q per role assignment 0.681, 0.789, -0.512. The other three datasets were refused at the gate.
- **C12.** Q per role assignment: 0.375, 0.650, -0.054 (MuSiQue), 0.390, 0.759, 0.201 (HotpotQA). On yes/no questions Q is *not testable* (2.008 [-10.107, 12.698], 1.127 [-2.965, 6.347]) because the extra total effect is not established (0.043 [-0.141, 0.224], 0.204 [-0.060, 0.472] log-odds); R = 0.722 [0.602, 0.846], 0.746 [0.667, 0.828], *inconclusive*. This is neither support for C4 nor against it. C4 holds for the pipeline A -> B -> C, not for debates.
- **C13.** Same models, prompts and datasets as C4: it answers "were the questions reused?", not "does it hold elsewhere?". Two of the three rotations of StrategyQA alone are *unclear*, and so is its probability scale. The quiet relay of P-016 failed as a control and is reported as such.
- **C14.** The first agent is the source by design, so "always the first agent" is not a method. Under swap on StrategyQA the credit is the better choice.
- **C15.** The wordings are ours, not a sample of all wordings. R changes with the wording (0.391 to 0.643, 0.449 to 0.695, 0.160 to 0.379, 0.161 to 0.395) and is lowest when the messages come before the question: never give R without its wording. With *quotes* on yes/no the extra total effect is small and Q is poorly measured.
- **C16.** One trio, one task, one wording, two rounds of exchange. The reference is the same agents asked again without reading the others, not round 0; against round 0 the sign is the same in *split* and *nobody*, and nothing is established in *shared* (-0.002 [-0.021, 0.018]). Not to be written as "debate does not work".
- **C17.** One temperature, 4 draws, the main trio, swap only. By the two-sided rule StrategyQA is *in between* (the interval goes below -0.2).
- **C19.** Deletion only. Part of the gap is there by construction: at the last round the agents still read their own earlier messages, written after the sentence. Frozen deletion in the chains was already near 0 (C6).
- **C1 to C9.** One trio of models and a pipeline A -> B -> C, not a debate. B nearly copies A.
- **Not claimed.** Specific to *different* agents (mixed minus same model includes 0); "the effect goes mainly through B"; a cause for the gap between yes/no and open answers; H2; H3 (tested in P-018, not supported).
- **Negative results to report.** C1; C16 (H3); the gate of P-012 (real debate), refused on StrategyQA, BoolQ and MuSiQue because the effect of A is too small or not established; H1 on yes/no; the yes/no part of P-013, where Q is not testable; P-008, whose gate failed (HotpotQA: TE 0.041 [-0.00002, 0.083]); `composed_loo`, which does not recover the effect (0.011, 0.042 on open answers); composed Shapley, worse than the frozen credit per question on yes/no.

## Data
Paths from the repository root on the cluster. `*` : also on the author's computer.

| # | Files | Made by | Experiment, commit |
|---|---|---|---|
| S1 | `results/reports/phase1_2026-12-08/{stats,stats_small}.json` *, from `results/p006_report_data/` *; raw `results/p006_*` (38 runs) | `analysis.py`, `gen_tables.py`, `make_figures.py` in the same folder; runs by `notebooks/debate_phase1_cluster.ipynb` | P-006, 18e9b3b |
| S2 | `results/p007/analysis/p007_{main,small,own,int8,same}/summary.json`, `p007_report.json`; raw `results/p007/<run>/cells/` | `scripts/run_relay.py`, `scripts/analyze_relay.py`, `experiments/configs/p007_full.yaml` | P-007, b1c596d |
| S3 | `results/p009/analysis/p009_{main,small,substituted}/summary.json`, `p009_report.json`; raw `results/p009/<run>/cells/` | same scripts, `experiments/configs/p009_source.yaml` | P-009, b1c596d |
| S4, S5 | `results/{p007,p009}/analysis/posthoc_step0/summary.json` | `scripts/analyze_relay_posthoc.py` | Step 0, 0cc0df6 |
| S6 | `results/p007/analysis/p007_pilot/gate.json`, `results/p009/analysis/p009_pilot/gate.json`, `results/p008/` | `scripts/analyze_relay.py --gate` | Pilots |
| S7 | `results/{p010y,p010o}/analysis/p010/summary.json`; raw `results/{p010y,p010o}/<run>/cells/` | `scripts/analyze_relay_more.py`, `experiments/configs/p010{y,o}_frozen.yaml` | P-010, 0323b8c |
| S8 | `results/pilot_v3*`, `results/hf_main_open_*` | the notebook | P-001 to P-006 pilots |
| S9 | `results/p011/analysis/summary_p011_{y_strategyqa-boolq,o_musique-hotpotqa}.json`; raw `results/p011/<run>/cells/` | `scripts/analyze_trios.py`, `experiments/configs/p011_{y,o}.yaml` | P-011, 86eda12 |
| S10 | `results/p012/analysis/summary_p012_o_hotpotqa.json`, `gate_*.json` | same script, `experiments/configs/p012_{y,o}.yaml` | P-012, 86eda12 |
| S11 | `results/p013/analysis/summary_p013_{y_strategyqa-boolq,o_musique-hotpotqa}.json`, `gate_*.json` | same script, `experiments/configs/p013_{y,o}.yaml` | P-013, bd87c2e |
| S12 | `results/p016/analysis/{fresh,choice}.json` | `scripts/analyze_fresh.py --step fresh`, `--step choice`, `experiments/configs/p016_analysis.yaml` | P-016, runs and `fresh` 8193795, `choice` b72924a |
| S13 | `results/p016/analysis/words.json`; raw `results/p016/<run>/cells/` | `scripts/analyze_fresh.py --step words` | P-016, 8193795 |
| S14 | `results/p018/analysis/h3.json`, `results/p018/gate.json`; raw `results/p018/p018_{arms,pilot}_perm*/cells/` | `scripts/run_fever.py`, `scripts/analyze_fever.py --step h3`, `experiments/configs/p018_fever.yaml` | P-018, 7bfaed0 |
| S15 | `results/p017/analysis/draws.json`; raw `results/p017/<run>/cells/` | `scripts/analyze_fresh.py --step draws`, `experiments/configs/p017_{y,o}.yaml` | P-017, b72924a |
| S16 | `results/p018/analysis/influence.json`; raw `results/p018/p018_influence_perm*/` | `scripts/analyze_fever.py --step influence`, `experiments/configs/p018_fever.yaml` | P-018, 7bfaed0 |

- **In every relay run folder:** `config.resolved.json` (models, prompts hash, seed), `items.jsonl` (questions and documents), `cells/*.jsonl` (every message and every reading of C, per question), `run_meta.<job>.json` (commit, versions, GPU). Any figure can be redrawn from these without a GPU.
- **Archives:** `scripts/archive_results.sh` writes `~/archives/<name>.tar.gz` and `<name>.sha256` on the cluster. Results are never deleted or overwritten.
- **Datasets:** StrategyQA, BoolQ, MuSiQue, HotpotQA; references in `docs/related_work.md`, sampling in the configs.

## Figures planned for the paper
| Figure | Shows | From |
|---|---|---|
| F1 | The setting: A, relay B, second reader `B_ind`, decision C | drawing |
| F2 | R per dataset with its interval, rotations as small marks, line at 0.5 | S2, S3 |
| F3 | Extra total effect against extra credit, relay minus second reader (dTE and dF) | S2, S3 |
| F4 | Win of the overlap and win of the credit, line at 0.5 | S4, S5 |
| F5 | Q in each role assignment, band [-0.2, 0.2], exceptions visible | S4, S5, then P-011 |
| F6 | R under swap and deletion, against a pure copy | S2, S3, S7 |
| F7 | Error of the frozen, composed and pass-all credits | S7 |
| Appendix | H0: accuracy per graph and round; checks; pilots | S1, S2, S3, S6 |

## To acknowledge or cite
- Cluster: the DCE asks users to cite Fix et al., *Feedback from a data center for education at CentraleSupélec engineering school*, IPDPSW 2022, doi 10.1109/IPDPSW55747.2022.00065.
- Models: Qwen2.5-7B, Granite-3.1-8B, OLMo-2-7B (`main_open`); Qwen2.5-1.5B, SmolLM2-1.7B, Granite-3.1-2B (`small_open`).
