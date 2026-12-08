# Influence in LLM Multi-Agent Debates

This project investigates how language models influence one another when they exchange answers before making a joint decision. The aim is to understand not just whether a group reaches the right answer, but how information travels between agents and which earlier contributions shape the final decision.

Consider three agents: A gives an answer, B repeats it, and C later relies on B's response. Looking only at the final exchange could make B appear to be the source of the information. The original contribution from A has been passed along and is easy to miss. We refer to this as **influence laundering**.

The project is being developed in two phases. The current work treats models as black boxes and studies their observable outputs. A later phase will investigate the internal model components involved in following information from other agents.

## Research approach

### Phase 1: Behaviour of the debate

The initial setup uses three different open-weight instruction-tuned language models of roughly comparable size. Each agent answers binary questions (`Yes` or `No`) over several rounds.

Agents exchange answers according to a directed interaction graph. An edge `A → B` means that B sees A's answer from the previous round. The graph can remain fixed throughout a debate or change between rounds. The final group answer is determined by majority vote.

The current notebook prototype lets us:

- Run either simulated agents or real models loaded from Hugging Face.
- Test StrategyQA and BoolQ questions, with a small built-in question set as a fallback and for sanity checks.
- Compare communication patterns such as no exchange, complete, chain, ring, star and broadcast, as well as custom graphs.
- Inspect the answer and `P(Yes)` for every agent at every round, together with the exact prompt each agent received.
- Measure accuracy, answer changes, disagreement, final unanimity, Yes/No bias and AUROC.
- Plot individual debates, interaction schedules and aggregate results.
- Save debate results to JSON and graph-comparison tables to CSV.

Agents do not exchange explanations or stated confidence in this first setup. Instead, the notebook reads the model's next-token probabilities for the `Yes` and `No` labels. `P(Yes)` is retained for analysis and is not shown to the other agents. The notebook also measures the probability mass assigned to the recognised Yes/No tokens; low mass can indicate that a model expected to produce a different answer format.

### Phase 1: Measuring where influence comes from (planned)

The next part of the research asks which earlier answers actually caused the final decision, including answers whose influence travelled through another agent.

The method defines two counterfactuals:

- **Frozen deletion:** remove an answer from later inputs but keep the other agents' recorded outputs unchanged. This measures its direct effect on the final decision.
- **Re-run deletion:** remove the answer and regenerate the later responses using the original experiment settings. This measures its total effect, including influence passed through other agents.

The difference between these effects represents the indirect influence relayed through the debate. A further goal is to estimate total influence by composing local attribution scores along the interaction graph, then compare that estimate with the more expensive re-run result.

These deletion and attribution experiments are part of the research method, but are **not implemented in the current notebook prototype yet**. Their status is tracked in the [roadmap](docs/roadmap.md).

### Phase 2: Internal mechanisms (planned)

The later phase will look inside receiving models to identify components involved in processing a peer's answer. Attention heads are the initial focus. Planned experiments include activation patching and ablation to test whether identified components are necessary or sufficient for an agent to follow information from another agent.

This is future work; the current experiments use model outputs only and do not inspect internal activations.

## Experimental setup

### Datasets

| Dataset | Description | How it is used |
|---|---|---|
| [StrategyQA](https://allenai.org/data/strategyqa) | Yes/no questions requiring implicit multi-step reasoning | Current experiment option |
| [BoolQ](https://github.com/google-research-datasets/boolean-questions) | Yes/no questions based on Wikipedia passages | Can be run with or without showing the passage to the agents |
| Built-in questions | 28 hand-written yes/no questions | Fallback if dataset loading fails and for pipeline checks |

The notebook samples questions using a seed. For BoolQ, set `USE_PASSAGE = True` to include the passage in the prompt.

### Model presets in the notebook

The notebook currently defines these presets:

| Preset | Models | Approx. GPU memory for weights |
|---|---|---:|
| `small_open` | Qwen2.5-1.5B-Instruct, SmolLM2-1.7B-Instruct, Granite-3.1-2B-Instruct | ~11–12 GB |
| `small` | Qwen2.5-1.5B-Instruct, Llama-3.2-1B-Instruct, Gemma-2-2B-it | ~11 GB |
| `main` | Llama-3.1-8B-Instruct, Qwen2.5-7B-Instruct, Gemma-2-9B-it | ~50 GB |

These are experiment presets, not benchmark results. Memory figures are estimates for model weights; input length, batch size and runtime overhead require additional memory. Llama and Gemma checkpoints are gated and may require accepting the model licence and authenticating with a Hugging Face token. The broader experiment plan also discusses a `main_open` preset; it is not currently listed in the notebook's preset configuration.

### Interaction graphs

The notebook includes the following communication patterns:

- **No exchange:** each agent sees only its own previous answer.
- **Complete:** every agent reads the previous answer from every other agent.
- **Chain:** answers pass along an ordered sequence of agents.
- **Ring:** agents pass answers around a cycle.
- **Star:** a central agent exchanges answers with the other agents.
- **Broadcast:** one agent's answer is read by all the other agents, without reading theirs in return.
- **Custom schedules:** define the edges yourself or change the graph between rounds.

A self-loop means an agent also sees its own previous answer. The notebook supports `MEMORY = "prev"` (previous round) and `MEMORY = "all"` (earlier answers from agents it follows).

The research method uses a no-exchange schedule as the comparison baseline, since the prompt format changes after round 0 even when agents do not read one another. The current notebook's graph summary also reports the change from round-0 majority accuracy to the final majority accuracy for each schedule. The planned method specifies a paired graph effect against the no-exchange schedule; see [docs/method.md](docs/method.md) for the formal definition.

## Getting started

### Requirements

- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/)
- Git

### Clone the repository

```bash
git clone https://github.com/adammounir/MAS-Interpretability.git
cd MAS-Interpretability
```

### Create an environment

**Windows (PowerShell)**

```powershell
uv venv --python 3.11
.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
uv venv --python 3.11
source .venv/bin/activate
```

Install the package and development dependencies:

```bash
uv pip install -e ".[dev]"
```

For the notebook and model experiments, install the relevant extras:

```bash
# Hugging Face models and datasets
uv pip install -e ".[dev,hf,notebook]"

# Optional 4-bit quantization support for CUDA
uv pip install -e ".[dev,hf,notebook,quant]"
```

The `whitebox` extra is reserved for the planned mechanistic-interpretability phase.

### Launch the notebook

```bash
jupyter lab
```

Open `notebooks/debate_exploration.ipynb` and run the cells in order. The main settings are in **2. Configuration** near the top of the notebook:

```python
MODE = "mock"          # "mock" or "hf"
PRESET = "small_open"
DATASET = "strategyqa" # "strategyqa", "boolq" or "builtin"
USE_PASSAGE = False    # BoolQ only
N_QUESTIONS = 200
N_ROUNDS = 3
MEMORY = "prev"        # "prev" or "all"
```

Use `MODE = "mock"` first to check the notebook and its plots without downloading models or requiring a GPU. To run real models, change the mode to `"hf"`. The notebook checks for `HF_TOKEN` in the environment and also supports a Colab secret with that name. Open models in `small_open` do not require a token; gated models require access approval and authentication.

The notebook installation cell also shows a direct `%pip install` route. When using the repository environment, the `uv` extras above install the dependencies listed in `pyproject.toml`.

### Run the available checks

```bash
pytest -q
ruff check .
ruff format --check .
```

The default pytest configuration excludes tests marked `slow` and `gpu`. The current tests cover package import and the shared plotting-style utilities. The GitHub Actions workflow runs linting, formatting checks and the default test suite.

## Hardware and model loading

The notebook can run in mock mode without a GPU. For real models, the approximate memory requirements in the model table are a useful starting point, but actual usage will be higher because of activations, tokenized inputs and framework overhead.

The project compute notes give the following rough guidance:

| Setup | Approx. memory for model weights | Guidance |
|---|---:|---|
| Three 1.5–2B models in bf16/fp16 | 11–12 GB | Around 16 GB of GPU memory is a practical starting point |
| Three 3–4B models in bf16 | 20–24 GB | A 24 GB GPU may be tight |
| Three 7–9B models in bf16 | 48–50 GB | Use a larger GPU or multiple GPUs |
| Three 7–9B models in 4-bit | 15–18 GB | A 24 GB GPU may work; report quantization in experiment results |

For repeated or larger runs, the compute guide explains how to keep a persistent Hugging Face model cache and run jobs on a SLURM GPU cluster. See [docs/compute.md](docs/compute.md).

## Results and reproducibility

The notebook saves individual debate results as JSON and graph comparison tables as CSV under a local `results/` directory. The saved debate data includes model IDs, dataset settings, calibration settings, schedules, answers, `P(Yes)`, Yes/No mass and the prompts shown to agents.

For comparisons, use the same question sample and model settings across schedules. Record model revisions, software versions, hardware, precision or quantization, seeds and calibration settings. The research plan calls for paired comparisons and bootstrap confidence intervals over questions. Report negative and inconclusive results as well as positive ones.

Do not treat the planned hypotheses, model presets or evaluation metrics as research findings. Findings should be reported only after the corresponding experiments have been run and checked.

## Repository structure

```text
MAS-Interpretability/
├── .github/workflows/       # GitHub Actions checks
├── docs/                    # Method, experiments, architecture and project notes
├── experiments/configs/     # Reserved for experiment configuration files
├── figures/
│   ├── src/                 # TikZ diagram sources
│   └── style/               # Shared diagram style
├── notebooks/
│   └── debate_exploration.ipynb  # Current working debate prototype
├── src/masinterp/
│   └── analysis/style.py    # Shared Matplotlib plotting style
├── tests/                   # Current smoke and plotting-style tests
└── pyproject.toml            # Package metadata and optional dependencies
```

The architecture document describes the intended future library layout, including the debate runner, interventions, attribution methods and command-line interface. Those modules are not all present yet. In particular, the `masinterp run --config ...` command shown in the architecture and compute notes is a planned interface, not a command available in the current checkout.

## Documentation

| Document | Contents |
|---|---|
| [Method](docs/method.md) | Research question, hypotheses, notation and influence definitions |
| [Experiments](docs/experiments.md) | Datasets, model presets, experiment plan and metrics |
| [Architecture](docs/architecture.md) | Intended package structure, interfaces and data flow |
| [Compute](docs/compute.md) | Hardware estimates, model caching and cluster guidance |
| [Roadmap](docs/roadmap.md) | Completed work and planned milestones |
| [Design decisions](docs/decisions.md) | Recorded decisions and open technical questions |
| [Related work](docs/related_work.md) | Relevant research papers and methods |
| [Figure conventions](docs/figures.md) | Shared style for diagrams and plots |

## Team

MSc AI project, CentraleSupélec — MICS Lab.

- Adam Mounir
- Sreevalli Yelisetti
- Kishan Chilakalapalli

**Supervisor:** Céline Hudelot
