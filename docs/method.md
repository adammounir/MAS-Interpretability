# Method

Definitions and notation used by the code. A change to this file needs the team's agreement and an entry in `docs/decisions.md`.
If the code and this file disagree, the disagreement is flagged and resolved; this file is never changed silently.

## 0. Research question and hypotheses

**Question.** In a debate between LLM agents, can we measure which elements of the debate (an answer, a sentence, an agent) caused the collective decision, including influence that reaches the decision *through* other agents? And, in a second phase, which internal components of the models carry this influence?

| | Name | Statement | Phase |
|---|---|---|---|
| H0 | Interaction structure | The interaction graph (who reads whom, at which round) changes how agents revise their answers and the accuracy of the collective decision, beyond the effect of simply asking the question again. | 1 |
| H1 | Laundering | Attribution methods designed for a single model, applied to the final agents, give little or no credit to the source of information that was relayed by another agent. | 1 |
| H2 | Cheap recovery | Composing local attributions along the debate recovers the total effect of an element (measured by re-running the debate) at a fraction of the cost. | 1 |
| H3 | Sources of the gain | The gain of a debate over a single agent can be split into a voting part and an exchange part; the exchange part is mostly indirect when information is distributed among agents. | 1 |
| H4 | Localization | The influence of a peer's message on a receiving agent is carried by a small number of model components (attention heads first), which can be located with causal interventions. Open question: do different components read the peer's stance and the content of its message? | 2 |
| H5 | Control | Intervening on these components changes how much an agent follows its peers. | 2 |

Generality (same findings across tasks and models) is an evaluation criterion: every finding is reported with the tasks and models on which it holds.

**Phases.** Phase 1 treats the models as black boxes and only reads their output logits. Phase 2 opens the models (activations, attention heads). Phase 1 comes first.

## 1. Task

A task instance is `x = (q, y*, c, π)`:
- `q`: the question; `y*`: the correct answer;
- `c`: an optional context shown to every agent (e.g. a paragraph that contains the answer);
- `π = (π_1, ..., π_N)`: optional private information, `π_i` shown to agent `i` only.

**Current step:** binary questions (`y* ∈ {Yes, No}`), no private information, optionally a shared context. Later steps: private information distributed among agents (which gives a ground truth for where information came from), other label sets, other tasks.

## 2. Agents

Agent `i ∈ {1, ..., N}` is defined by:
1. a **model** with weights `θ_i`;
2. a **system prompt** `s_i`;
3. a **private context** `π_i` (possibly empty);
4. **decoding parameters** `δ_i` (temperature, seed, length, constrained output format);
5. an **access level**: what the experimenters observe (output logits in phase 1, internal activations in phase 2).

**Current step:** `N = 3` agents, three different open-weight instruction-tuned models of similar size, without reasoning mode; same system prompt; no private context; deterministic answers (read from the logits, no sampling).

## 3. Outputs

In general, agent `i` at round `t` writes `O_i^t = (a_i^t, j_i^t, c_i^t)`: an answer, a justification and a stated confidence.

**Current step: answer only.** `a_i^t ∈ {Yes, No}`; no justification and no stated confidence (both are later extensions).

**Logit readout.** At the position where the answer starts, with `P(· | I_i^t)` the model's next-token distribution:
- `p_i^t = σ( log Σ_{y ∈ YES} P(y | I_i^t) − log Σ_{n ∈ NO} P(n | I_i^t) )`, where YES and NO are the tokens of the different spellings of "Yes" and "No";
- the answer is `a_i^t = Yes` iff `logit(p_i^t) − b_i > 0`, where `b_i` is an optional per-model bias offset (§5.3; default `b_i = 0`);
- the **Yes/No mass** `m_i^t = Σ_{YES ∪ NO} P(· | I_i^t)` checks that the model really answers in the expected format.

`p_i^t` is never shown to other agents; it is the measurement used by the analysis.

## 4. Interaction graph and input builder

### 4.1 Graph and schedule
The exchange between round `t−1` and round `t` is a directed graph `G_t = (V, E_t)` on the agents:
- an edge `(j, i) ∈ E_t` means: when agent `i` writes its round-`t` answer, its input contains the answer of agent `j` at round `t−1`;
- a self-loop `(i, i)` means agent `i` also sees its own previous answer.

A **schedule** `S = (G_1, ..., G_T)` gives one graph per exchange; the same graph can be used at every round, or the graph can change from one round to the next.
**Memory**: agents read the previous round only (`prev`, default) or every previous round (`all`) of the agents they follow.

Standard graphs (with self-loops): no exchange (self-loops only), complete, chain (`1 → 2 → 3`), ring, star (a hub exchanges with every agent), broadcast (a hub is read by every agent and reads nobody), and custom graphs.

### 4.2 Input builder Φ
- Round 0: `I_i^0 = Φ_0(q, c, π_i)`: the agent answers alone.
- Round `t ≥ 1`: `I_i^t = Φ(q, c, π_i, {a_j^r : (j, i) ∈ E_t, r ∈ R_t}, own previous answer if (i, i) ∈ E_t)`.

Φ is a fixed, versioned text template (rendered with each model's chat template). It may contain a few answered examples (balanced Yes/No, no explanation). Answers are shown as text, prefixed by the agent's name, in a fixed order; nothing is weighted, sorted or filtered.

The prompt of rounds `t ≥ 1` differs from the round-0 prompt even when an agent reads nobody (it sees its own previous answer and a different instruction). This format change can move the answers by itself, so the effect of reading other agents is measured against the **no-exchange schedule**, which has the same format (§6).

## 5. Decision and target quantity

### 5.1 Decision
`ŷ` = majority vote of the final answers `a_i^T`, ties broken by the mean `p_i^T`. Later variants: confidence-weighted vote (needs stated confidence), judge agent.

### 5.2 Target quantity
The support for the decision, read from the logits: `v = (1/N) Σ_i P_i^T(ŷ)`, with `P_i^T(Yes) = p_i^T` and `P_i^T(No) = 1 − p_i^T`. This is the quantity that attribution methods explain (§7).

### 5.3 Bias offset (optional)
Small models can answer one label almost always while `p_i^t` still ranks questions correctly. An offset `b_i` can be estimated **without labels**: median log-odds on other questions of the same dataset, or log-odds on content-free inputs ("N/A"). It is estimated on the round-0 format; its use must be reported.

### 5.4 Baselines
Single agents (round 0), round-0 majority vote, the no-exchange schedule, and later self-consistency with the same number of model calls.

## 6. Phase 1a: behaviour of the debate (current)

For each schedule, on the same questions:
- accuracy of each agent at each round, and of the majority vote at each round;
- answer changes per agent: wrong → correct and correct → wrong;
- disagreement at round 0 and unanimity at the end;
- per model: share of Yes answers vs share of Yes in the gold answers, and AUROC of `p_i^0` (does `p` separate Yes-questions from No-questions?);
- **graph effect**: `Δ_G = Acc(ŷ under G) − Acc(ŷ under no exchange)`, paired over questions, with a 95% bootstrap interval.

## 7. Phase 1b: measuring influence

### 7.1 Units and granularity
A **unit** is an element of the debate whose influence we measure. Granularity levels: `token ⊂ sentence or field ⊂ message ⊂ all messages of an agent`.
**Current step:** the unit is an agent's answer at a round, `a_j^r`; deleting it is equivalent to cutting the edges of the unrolled graph that leave it. Later: sentences of justifications, private evidence, whole agents (silencing).

### 7.2 Two ways to delete a unit
- **Frozen deletion** `v^F(u)`: remove `u` from every input where it appears, keep every other output as it was, re-read the final logits.
- **Re-run deletion** `v^R(u)`: remove `u`, regenerate every later output with the same settings, read the final logits.

Effects: `DE(u) = v − v^F(u)` (direct), `TE(u) = v − v^R(u)` (total, ground truth), `IE(u) = TE(u) − DE(u)` (indirect: through other agents).

**Proposition (laundering).** If the final agents never read `u`, then `DE(u) = 0`, and every method that only looks at the final agents' inputs gives `u` a score of 0, however large `TE(u)` is. When the final agents read the whole history, `DE(u)` is no longer 0 but underestimates `TE(u)` when another agent relayed the same information.

### 7.3 Composed estimator
The debate is generated once and then only re-read with parts of the inputs removed.
1. **Local shares** `a_{x→w}`: how much of unit `w` comes from each input `x` of its writer (random subsets of inputs + sparse linear fit, as in ContextCite).
2. **Direct effects** `b_x`: same procedure on the final agents' inputs, target `logit(v)`.
3. **Propagation** backward from the last round: `TÊ(x) = b_x + Σ_{w fed by x} a_{x→w} · TÊ(w)` (multiply along each path, add the paths; exact if influences combine linearly).
4. **Main risk: redundancy** (the same information arriving twice); random subsets delete both copies in some samples.

Metrics: Spearman correlation with `TE`, precision@k, origin share (credit given to sources rather than to their relays), cost (model calls, tokens, GPU time).

## 8. Phase 2: mechanisms (later)

Inside a receiving agent, locate the components that carry a peer's influence, without assuming how many or where: activation patching per attention head on input pairs where only the peer's stance or only its content changes (attribution patching to screen, exact patching to confirm); necessity (ablation vs random heads), sufficiency (patching only these components), stance vs content overlap, control (effect of interventions on harmful vs beneficial answer changes), and the trace of relayed information across agents. Requires models with full attention in every layer.

## 9. What is fixed and what is open

| Component | Current step | Later |
|---|---|---|
| Agents | 3 agents, 3 different models of similar size, no reasoning mode | more agents, same model ×3, reasoning models |
| Task | binary questions, optional shared context | private information, other labels and tasks |
| Output | answer only (Yes/No) | justification, stated confidence |
| Readout | answer from the logits, deterministic | sampling, several seeds |
| Communication | text only, fixed template Φ, graphs and schedules, memory `prev` | free dialogue |
| Memory, planning, tools | none beyond the debate | memory, planning, tools |
| Decision | majority vote | confidence-weighted vote, judge |
| Access | output logits | internal activations (phase 2) |
| Units | answers of agents at each round | sentences, evidence, agents |

## 10. Simplifications made explicitly

- **Answer only.** Without reasoning, small models may use little of what they know; this is a deliberate first step.
- **Label probability as decision proxy.** We explain the probability of the decided answer, not a generated text.
- **Bias offset.** It changes what an agent "says" and is estimated on the round-0 format only; it is optional and reported.
- **Prompt format.** Later rounds use a different prompt; effects are measured against the no-exchange schedule.
- **Answered examples in the prompt.** They fix the answer format and reduce label bias; they are part of the protocol.
- **Deletion as intervention** also changes the length and format of the input.
