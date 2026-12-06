# Roadmap

What is done and what comes next. A stage is done when its acceptance criteria are checked; its summary goes to `docs/reports/<stage>.md`.

## Done
- [x] Research question, hypotheses and formalization (`docs/method.md`).
- [x] Prototype of the debate in a notebook: answer-only agents on yes/no questions, answers read from the logits, interaction graphs and schedules, behaviour metrics, visualizations; first runs with small models on a laptop.

## M1 - Repository and infrastructure
- [ ] Move the prototype into the package `src/masinterp/`: tasks, agents (logit readout), prompts (Φ), graphs and schedules, debate runner, metrics, plots.
- [ ] Configs (one YAML per experiment), results layout (config + raw outputs per run), disk cache of model calls.
- [ ] Offline tests with a simulated agent; CI (ruff + tests).
- [ ] GPU cluster: environment, shared model cache, job script that runs a config or a notebook (`docs/compute.md`).

Acceptance: `pytest -q` passes offline; one run on the cluster reproduces the prototype's outputs on the same questions.

## M2 - Behaviour of the debate at scale (H0)
- [ ] E0 and E1 with 7-9B models (or 3-4B / 4-bit if GPU memory requires).
- [ ] E2 on StrategyQA and BoolQ (with and without the paragraph), ~200 questions, all schedules.

Acceptance: bias and signal reported per model; graph effects vs no exchange with 95% intervals.

## M3 - Measuring influence (H1)
- [ ] Frozen and re-run deletion of answers; direct, total and indirect effects.
- [ ] E3 on chains; single-model attribution baselines.

Acceptance: DE vs TE and origin share with intervals.

## M4 - Composed estimator (H2)
- [ ] Local shares, direct effects, propagation; validation against re-run deletion; cost accounting (E4).

## M5 - Richer setting (H3)
- [ ] Justifications and stated confidence in the outputs; sentence-level units.
- [ ] Private information distributed among agents (e.g. FEVER evidence) (E5).

## M6 - Mechanisms (H4, H5)
- [ ] White-box access (attention heads), patching and ablations, stance vs content, control (E6).

## M7 - Generality and report
- [ ] Other tasks and models (E7); report in paper format.
