# Rigor audit of phase 1 (2026-12-30)

Question: does each claim meet the standard of a paper at a large venue? The grid comes from what was read, then it is applied to every experiment. Everything here was written after the results of P-006 to P-013 and is post hoc; no pre-registered verdict is changed by it. P-014 (trios) and P-015 to P-017 were not read yet.

## 1. What was read
Purposive samples, chosen by keyword then by hand; the counts describe these papers, not the field. No paper was read strictly from the first to the last line.

| Sample | Size | What it showed |
|---|---|---|
| LLM multi-agent papers accepted at ICML, ICLR, NeurIPS, ACL, EMNLP | 27 | Medians: 4 datasets, 5 models, 3 families, 100 items per condition. Uncertainty on the main result in 10, a test in 5, correction for multiple tests in 0, pre-registration in 0 |
| Attribution and causal-effect papers | 25 (21 at ICLR, ICML, NeurIPS) | Medians: 3 datasets, 2 models. Uncertainty on a main result in 12. A case with known truth in 10. In 12 the main claim is that a method fails |
| Papers with their public reviews | 22 (12 accepted, 10 rejected; 91 reviews) | Reasons most often named in rejections: overlap with prior work (5 of 10), no mechanism or ablation (4), claim too wide (3). Few tasks or models: asked almost everywhere, rarely decisive |
| Statistics and method sources | 27 | Few units, ratios, equivalence, prompt sensitivity, labels |
| Closest prior work | 16 papers, plus those found by search | No paper found that compares the *credit* of a source between a relay and a matched second reader |

Acceptance does not prove rigor: intervals, tests and checks are rare in these samples. The grid takes the practices of the best ones.

## 2. The grid
| # | Requirement | Why |
|---|---|---|
| G1 | The title and the claim say only what was tested | Named in rejections; the cheapest to fix |
| G2 | New against the closest papers, which are cited and compared | First reason of rejection |
| G3 | The failure is not true by definition: matched cases, a measured gap, a consequence for a decision | A frozen credit is a direct effect by definition |
| G4 | The test can be passed: a control where the measure should work, and does | Otherwise a blind test looks like a finding |
| G5 | The cause is isolated | Second reason of rejection |
| G6 | Intervals on every main number, on the right unit (question, evidence text, trio) | |
| G7 | "No difference" uses a margin fixed in advance, and power is known | |
| G8 | Several datasets, families and sizes | |
| G9 | Other wordings, other interventions, other scales, sampled messages | |
| G10 | Questions not used before; no overlap; what the model already knew | |
| G11 | Rules written before; every run listed, refused gates and negative results too | |
| G12 | Independent recomputation from the raw records | |

## 3. The grid on the claims
OK = met; PART = met in part; NO = missing; (P-0xx) = the run that should settle it.

| | H0: graphs (P-006) | R: under-credit (P-007, P-009) | Q: relay against second reader (P-007, P-009) | 8 trios (P-011) | Debates (P-012, P-013) | Composed credit (P-010) |
|---|---|---|---|---|---|---|
| G1 scope | PART: answer-only agents; vote below "always Yes" on BoolQ | PART: these role assignments only | PART: pipeline, swap on yes/no | OK | PART: relay fails half of the time | OK |
| G2 novelty | NO: known in part | NO: known in part | OK, narrow | OK, narrow | PART | PART |
| G3 not a definition | OK | NO: R < 1 is expected | OK: same text, different effect | OK | PART | OK |
| G4 positive control | NO: small models drift | NO (P-016) | PART: trio 0, post hoc (P-016, P-017) | PART | PART | OK: right in one arm, wrong in the other |
| G5 cause | OK: no-exchange schedule | NO (P-016) | OK: matched second reader | PART | NO: B often says something else | OK |
| G6 intervals | OK | OK | OK | OK: Fieller over trios | OK | OK |
| G7 margin, power | PART: margin chosen afterwards | OK | OK, fragile on StrategyQA | PART: open answers could not pass (power 5 to 25% if Q = 0) | PART | OK |
| G8 breadth | 2 datasets, 2 trios | 4 datasets, 3 + 3 models | 4 datasets, 3 models | 4 datasets, 8 families | 1 to 4 datasets, 1 trio | 4 datasets, 3 models |
| G9 wording, sampling | PART | NO: one other wording changes R (P-016, P-017) | NO (P-016, P-017) | NO | NO | PART |
| G10 new questions | OK | OK | OK | NO: reused | NO: reused | NO: reused |
| G11 rules, all runs | OK | OK | PART: one Q had not been written | OK | OK | OK |
| G12 recomputed | OK (primary) | OK | OK | OK | OK | OK (error in arm `Bb`) |

## 4. What may be written now
| Claim | State | Wording |
|---|---|---|
| Q on four datasets, pipeline | **Solid in its scope** | "In a pipeline A, B, C, the frozen credit depends on what the messages say, not on whether B had read A" |
| Same text, different total effect | **Solid as an existence proof**, post hoc | "When the relay and the second reader write the same words, any score computed from the final transcript is the same, and the total effect of the source is not" |
| Q over 8 trios | Solid on yes/no; **unknown** on open answers | "Not established", with the power, and the failed relay of trio 0 described |
| R below 0.5 on open answers | Solid for three role assignments; not over the 8 trios | Name the assignments; it is not the main result, since it is known in part |
| R on yes/no | Partial credit | StrategyQA rests on the rows where A says Yes: show them apart |
| Debates | **Weak** | Report how often B passes A's answer on before any sentence about what the credit sees |
| H0 | Precise but narrow | Give the "always Yes" baseline; appendix, not a main claim |
| Composed credit | Solid | Negative result |
| Attention and gradient | Not general | Score by score (P-014, conclusion): no score rises, but only the gradient norm is informative on the four datasets, and with the three rotations only |

**May not be claimed:** first to separate direct and total effects between agents; first to show that a restated source is under-credited; first relay-against-independent control in general; a new credit measure.

### Every reasonable analysis of Q (post hoc, cells of P-007 and P-009, swap)
Four datasets, all scales (yes/no: log-odds, probability; open: probability, log, logit), each rotation alone and the three together: 40 analyses, 2000 bootstrap draws each. They reuse the same data, so this is not 40 independent confirmations.
- The extra total effect of the relay is above 0 in all 40.
- The credit does not rise (upper bound of Q below 0.2) in 39 of 40, and in 10 of the 10 that use the three rotations. The exception is BoolQ, probability scale, rotation 0: Q = 0.157 [0.095, 0.216].
- The two-sided reading (whole interval between -0.2 and 0.2) holds in 32 of 40, and in 10 of 10 with the three rotations. In seven of the other eight, the interval goes below -0.2: the credit may even be lower in the relay arm. The eighth is the BoolQ exception above. The one-sided claim is the robust one.
- Deletion is absent: these runs have no cell where C reads the second reader alone.

## 5. What is missing, and what was launched
| Gap | Answer | State |
|---|---|---|
| New questions | P-016 | **Done on 2026-12-31: confirmed on the four datasets** |
| Other wordings | P-016 | **Done on 2027-01-01: holds across six wordings on the four datasets**; R changes with the wording |
| Cause (quiet relay) | P-016 | Done: the control is not strong enough and says nothing; a stronger one is to be designed |
| Sampled messages, stability of the reference | P-017 | **Done on 2027-01-02: holds over four draws on the four datasets**, the control separates; the frozen credit orders the questions less well than the reference orders itself |
| Consequence for a decision | P-016, step *choice* | Done on 2026-12-31: the credit is worse than always the first agent on the four datasets under deletion, on three under swap |
| A repair | P-015 | Read on 2026-12-31: *supported* on no dataset under deletion, on the rotations and on the 8 trios |
| Competing methods: recursive attribution, IntrospecLOO, FOLIA's ratio | To be designed after P-015 | Not started |
| Larger models | 12 to 14B in 4-bit fit on 16 GB | Needs a decision: more than 20 GB to download |
| Trios on open answers | 24 to 32 trios for a real test, or drop the statement | Needs a decision |
| Tasks other than question answering | | Needs a decision |
| Longer debate where the relay works | | Needs a decision |
| Quality of the labels of the open datasets | 100 items per dataset, read blind | Not started |
| bf16 against 4-bit | No GPU of 24 GB | Written as a limit |
