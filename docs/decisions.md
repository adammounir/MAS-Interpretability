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

## Open technical questions
- **Q-001** Models that fit the cluster's GPUs: 7-9B in 4-bit vs 3-4B in bf16 (see `docs/compute.md`).
- **Q-002** Number of rounds (3 by default) and memory (`prev` vs `all`).
- **Q-003** A bias offset that is valid for the prompt format of later rounds.
- **Q-004** When and how to add justifications and stated confidence (M5).
- **Q-005** Task for private information (FEVER evidence distributed among agents?).
- **Q-006** Shared storage on the cluster for the team's model cache.

## Pre-registrations
(before each large run: hypothesis, metric, threshold, sample size, analysis)
