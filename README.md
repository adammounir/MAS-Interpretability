# Influence in LLM multi-agent debates

Measuring how LLM agents influence each other when they debate before a collective decision, first from their outputs, then inside the models.

## Research question
In a debate between LLM agents, can we measure which elements of the debate (an answer, a sentence, an agent) caused the collective decision, including influence that reaches the decision *through* other agents? And which internal components of the models carry this influence?

Attribution methods designed for a single model (e.g. ContextCite, Interpreto) only look at what the last agents read. When agent B repeats what agent A said and agent C decides, A gets no credit: we call this **laundering**. Measuring influence in a debate needs methods that follow it across agents and rounds.

Hypotheses (H0-H5) and all definitions: [`docs/method.md`](docs/method.md).

## Approach
**Phase 1: outputs only (current).** The models are treated as black boxes; we only read their output logits.
1. **Behaviour.** Three agents, each a different open-weight model of similar size, answer yes/no questions over several rounds. Each agent reads the previous answers of the agents it follows in an **interaction graph** (complete, chain, ring, star, ..., possibly a different graph at each round). Answers are read from the logits (P(Yes) vs P(No)), without explanations or stated confidence; the decision is a majority vote. We compare graphs with each other and with a debate where agents read nobody.
2. **Influence.** We delete an answer from the debate and measure the change in the decision: keeping the other answers fixed (direct effect) or re-running the debate (total effect). The difference is the influence relayed by other agents.
3. **Cheap estimation.** We compose local attributions along the debate to estimate total effects without re-running it, and compare with the re-run ground truth and its cost.

**Phase 2: inside the models (later).** Locate the components (attention heads first) that carry a peer's influence inside a receiving agent, and test them with interventions (patching, ablation).

Later extensions: justifications and stated confidence in the messages, private information distributed among agents, other tasks and models.

## Documentation
| File | Content |
|---|---|
| [`docs/method.md`](docs/method.md) | research question, hypotheses, definitions, notation |
| [`docs/experiments.md`](docs/experiments.md) | data, models, experiment plan, metrics, statistics |
| [`docs/architecture.md`](docs/architecture.md) | design of the code |
| [`docs/compute.md`](docs/compute.md) | running on a GPU cluster |
| [`docs/roadmap.md`](docs/roadmap.md) | what is done, what comes next |
| [`docs/decisions.md`](docs/decisions.md) | design decisions and open questions |
| [`docs/related_work.md`](docs/related_work.md) | references |
| [`docs/figures.md`](docs/figures.md) | figure style |

## Repository structure
| Path | Content |
|---|---|
| `src/masinterp/` | library: agents, interaction graphs, debate runner, tasks, interventions, attribution, metrics |
| `experiments/configs/` | one YAML file per experiment |
| `notebooks/` | exploration and prototypes |
| `figures/` | diagram sources and the shared figure style |
| `tests/` | offline unit tests, slow tests (small model), GPU tests |
| `docs/` | method, experiments, architecture, compute, roadmap, decisions, references |

The package is being built (see [`docs/roadmap.md`](docs/roadmap.md)).

## Installation
Requires Python 3.11 and [uv](https://github.com/astral-sh/uv).
```bash
uv venv --python 3.11 && source .venv/bin/activate
uv pip install -e ".[dev,hf]"      # add ",notebook" for notebooks, ",quant" for 4-bit on CUDA
pytest -q
```
Gated models (Llama, Gemma) need access approval on Hugging Face and a token in the `HF_TOKEN` environment variable.

## Context
MSc AI lab project, CentraleSupélec - MICS lab.
Authors: Adam Mounir, Sreevalli Yelisetti, Kishan Chilakalapalli. Supervisor: Céline Hudelot.
