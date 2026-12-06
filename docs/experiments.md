# Experiments

Definitions: `docs/method.md`. Design decisions: `docs/decisions.md`. Infrastructure: `docs/compute.md`.

## 1. Data

| Dataset | Content | Ground truth | Use |
|---|---|---|---|
| StrategyQA | yes/no questions that need implicit multi-step reasoning | Yes/No | current step |
| BoolQ | yes/no questions about a Wikipedia paragraph; the paragraph can be shown as shared context | Yes/No | current step (with and without the paragraph) |
| Built-in set | ~30 easy yes/no questions written by hand | Yes/No | sanity checks only |
| FEVER | claims with SUPPORTS / REFUTES / NOT ENOUGH INFO and annotated evidence sentences | label + evidence | later: evidence distributed among agents (private information) |
| CommonMT, ANLI | ambiguous translation; natural language inference | correct option | later: generality |

Rules: fixed question samples (seeded) for every run; dev/test separation before any tuning; the questions used to estimate a bias offset are disjoint from the evaluation questions.

## 2. Models

Three different open-weight instruction-tuned models of similar size, without reasoning mode.

| Preset | Models | Approx. GPU memory (bf16) |
|---|---|---|
| `small_open` | Qwen2.5-1.5B-Instruct, SmolLM2-1.7B-Instruct, Granite-3.1-2B-Instruct | ~12 GB |
| `small` | Qwen2.5-1.5B-Instruct, Llama-3.2-1B-Instruct, Gemma-2-2B-it | ~11 GB |
| `main_open` | Qwen2.5-7B-Instruct, Granite-3.1-8B-Instruct, OLMo-2-7B-Instruct | ~48 GB |
| `main` | Llama-3.1-8B-Instruct, Qwen2.5-7B-Instruct, Gemma-2-9B-it | ~50 GB |

On 24 GB GPUs, the 7-9B presets need 4-bit loading, or 3-4B models instead. Llama and Gemma are gated on Hugging Face.

## 3. Experiment plan

| ID | Question | Design | Outputs |
|---|---|---|---|
| E0 | Is the pipeline correct? | built-in questions; same prompt alone vs in a batch; easy questions | identical P(Yes) alone/batched; correct answers |
| E1 | Do the models carry signal, and are they biased? | round 0 on each dataset | share of Yes vs gold, accuracy alone, AUROC, Yes/No mass |
| E2 | Does the interaction graph matter? (H0) | ~200 questions; schedules: no exchange, complete, chain, ring, star, broadcast, changing schedule | accuracy per round, answer changes, graph effect vs no exchange with 95% CI |
| E3 | Laundering (H1) | chains; frozen vs re-run deletion of answers | DE vs TE, origin share of single-model methods |
| E4 | Composed estimator (H2) | all units of a subset of debates; TE by re-run on this subset | Spearman with TE, precision@k, origin share, cost |
| E5 | Sources of the gain (H3) | private information distributed among agents | voting part vs exchange part; changes attributed to information, persuasion, conformity |
| E6 | Mechanisms (H4, H5) | phase 2 | located components, necessity, sufficiency, stance vs content, control |
| E7 | Generality | other tasks and models | which finding holds where |

## 4. Statistics and reporting
- Unit of analysis: the question. 95% bootstrap intervals over questions; paired comparisons between schedules on the same questions.
- At least ~200 questions before comparing schedules.
- Every run stores its configuration and its raw outputs (answers, P(Yes), prompts) so that any table can be recomputed.
- Every configuration that was run is reported, including failures and negative results.

## 5. Threats to validity
| Threat | Check or mitigation |
|---|---|
| A model answers one label almost always | share of Yes vs gold, AUROC; optional bias offset; larger models |
| The prompt format of later rounds moves answers by itself | compare with the no-exchange schedule |
| Agents almost always agree at round 0 (nothing to explain) | disagreement rate; harder questions; different models |
| Too few questions | confidence intervals; ≥ 200 questions |
| Models already know the answers of public datasets | closed-book vs with-context comparison; private information later |
| Results specific to one prompt wording | prompt variants as a robustness check |
