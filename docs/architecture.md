# Software architecture

Implements `docs/method.md`; section numbers (§) refer to that file.
This is a target design, built stage by stage (`docs/roadmap.md`). Deviations are recorded in `docs/decisions.md`.

## 1. Package layout
```
pyproject.toml                # extras: dev, hf, notebook, quant, whitebox
src/masinterp/
  types.py          # frozen dataclasses: AgentSpec, TaskInstance, Answer, Message, Schedule, Unit, Transcript, Cost
  config.py         # pydantic models for experiment configs (YAML)
  seeds.py          # derive_seed(base_seed, *keys) -> int (stable across runs and platforms)
  io.py             # transcripts (JSONL), results directories, run metadata
  cli.py            # `masinterp run|intervene|attribute|report --config ...`
  llm/
    base.py         # LLMBackend protocol
    cache.py        # disk cache keyed by request hash
    mock.py         # MockBackend: simulated agents for tests (no torch)
    hf.py           # transformers backend: label log-probs from one forward pass; lazy torch import
    labels.py       # Yes/No token sets per tokenizer (all spellings)
  tasks/
    base.py         # Task protocol: load(split, n, seed) -> list[TaskInstance]
    builtin.py  strategyqa.py  boolq.py      # later: fever.py, commonmt.py, anli.py
  protocols/
    graphs.py       # graph constructors (none, complete, chain, ring, star, broadcast, custom) and validation
    schedule.py     # Schedule = one graph per exchange + memory (prev | all)
    phi.py          # input builder Φ (§4.2): template rendering with each model's chat template
    templates/      # versioned prompt templates (yesno_v1.txt, ...) and few-shot example sets
    debate.py       # run_debate(instance, agents, schedule) -> Transcript
    aggregate.py    # decision rules (§5.1) and target v (§5.2)
    bias.py         # optional per-model bias offset (§5.3)
  interventions/
    delete.py       # remove units from inputs (§7.2)
    frozen.py       # frozen deletion: re-read with other outputs fixed
    rerun.py        # re-run deletion: regenerate later rounds with the original seeds
  attribution/
    base.py         # Attributor protocol -> AttributionResult(scores: dict[unit_id, float], cost: Cost)
    contextcite.py  # random subsets + sparse linear fit (local shares and direct effects, §7.3)
    loo.py          # leave-one-out baseline
    interpreto_adapters.py   # single-model baselines via Interpreto
    composed.py     # propagation along the debate (§7.3)
  metrics/
    behaviour.py    # accuracy per round, answer changes, disagreement, bias report, graph effect (§6)
    stats.py        # paired bootstrap intervals
    faithfulness.py # Spearman vs TE, precision@k, origin share (§7.3)
  analysis/
    tables.py  plots.py      # includes drawing a schedule as rounds x agents
  whitebox/         # phase 2, and the competing credits of P-014 (D-028); nothing else imports it
experiments/configs/          # one YAML per experiment
tests/                        # unit tests (MockBackend), tests/slow, tests/gpu
notebooks/                    # exploration and prototypes
```

## 2. Core types (sketch)
```python
@dataclass(frozen=True)
class AgentSpec:
    agent_id: int                     # 1..N
    name: str                         # name shown to other agents
    model_id: str                     # Hugging Face id
    system_prompt: str                # template id
    bias_offset: float = 0.0          # b_i (§5.3), 0 = off
    access: Literal["logits", "activations"] = "logits"

@dataclass(frozen=True)
class TaskInstance:
    instance_id: str
    task: str                         # "strategyqa", "boolq", ...
    question: str
    gold: str                         # "Yes" | "No"
    context: str | None = None        # shared context c (e.g. BoolQ paragraph)
    private: dict[int, tuple[str, ...]] = field(default_factory=dict)   # π_i (later)
    meta: dict = field(default_factory=dict)

@dataclass(frozen=True)
class Answer:                         # O_i^t in the current step (§3)
    label: str                        # "Yes" | "No" after the offset
    p_yes: float                      # p_i^t, before the offset
    yes_no_mass: float                # m_i^t

@dataclass(frozen=True)
class Schedule:                       # §4.1
    graphs: tuple[frozenset[tuple[int, int]], ...]   # E_1..E_T, edges (j, i): i reads j
    memory: Literal["prev", "all"] = "prev"

@dataclass(frozen=True)
class Message:
    agent_id: int
    round: int
    input_text: str                   # exact rendered prompt I_i^t
    answer: Answer
    seed: int

@dataclass(frozen=True)
class Transcript:
    instance: TaskInstance
    agents: tuple[AgentSpec, ...]
    schedule: Schedule
    protocol_version: str
    messages: tuple[Message, ...]
    decision: str                     # ŷ
    v: float                          # support for ŷ (§5.2)
    provenance: dict                  # git commit, versions, parent transcript + intervention if counterfactual
```

## 3. Backend interface
```python
class LLMBackend(Protocol):
    def label_logprobs(self, requests: Sequence[LabelRequest]) -> list[dict[str, float]]: ...
        # one forward pass per prompt; log P(label set) at the next position, summed over each set's tokens
    def generate(self, requests: Sequence[GenRequest]) -> list[GenResult]: ...
        # needed later (justifications)
```
- All calls go through `llm/cache.py`: key = hash(backend, model_id, revision, chat template, prompt, label sets, seed).
- Batched forward passes with left padding; a slow test checks that P(Yes) is the same alone and in a batch.
- `MockBackend` simulates agents (e.g. "answer from a fixed belief, follow the majority with some probability") so that graphs, interventions and attribution can be tested offline, including a chain with known laundering.
- Models are loaded once per run and shared by all agents that use them.

## 4. Determinism
- `seed = derive_seed(base_seed, instance_id, agent_id, round)` for anything random (subsets, sampling when enabled).
- The current readout is deterministic (no sampling); re-run deletion reuses the original seeds, so differences come from the intervention only.
- Library versions and hardware are recorded; batch effects are measured, not hidden.

## 5. Data and results layout
```
data/<task>/...                       # downloaded data (gitignored)
results/<exp_id>/<timestamp>/
  config.resolved.yaml
  run_meta.json                       # git commit + dirty flag, versions, GPU, seeds, Yes/No token sets
  transcripts.jsonl                   # one debate per line
  interventions/<method>.jsonl        # counterfactual transcripts or re-reads
  attributions/<method>.jsonl         # {instance_id, unit_id, score} + cost
  metrics.json  tables/  figures/
```
Runs save incrementally (one schedule or batch at a time) so that an interrupted job can resume.

## 6. Config (example)
```yaml
exp_id: E2_graphs_strategyqa
task: {name: strategyqa, split: train, n: 200, seed: 13}
agents:
  - {name: A, model_id: Qwen/Qwen2.5-7B-Instruct}
  - {name: B, model_id: ibm-granite/granite-3.1-8b-instruct}
  - {name: C, model_id: allenai/OLMo-2-1124-7B-Instruct}
prompt: {template: yesno_v1, few_shot: balanced4, protocol_version: 1}
bias_offset: {method: none}             # none | median | content_free
rounds: 3
schedules:
  - {name: no_exchange, graph: none}
  - {name: complete, graph: complete}
  - {name: chain, graph: chain, order: [1, 2, 3]}
  - {name: star_then_complete, graphs: [star, complete]}
memory: prev
decision: majority
load: {dtype: bfloat16, quantization: none}   # or 4bit
base_seed: 1234
```

## 7. Tests
- Default (`pytest -q`, offline, < 60 s): graph constructors and validation, schedules, Φ rendering (golden files), decision rule and ties, bootstrap, metrics, interventions on MockBackend (on a mock chain: DE = 0 and TE > 0), propagation exact on a linear mock.
- `-m slow`: `Qwen/Qwen2.5-0.5B-Instruct` end-to-end on a few built-in questions; P(Yes) alone vs batched; Yes/No mass above a threshold.
- `-m gpu`: one debate with a 7-9B preset; determinism of a re-run.

## 8. Phase 2 notes
- White-box code lives in `whitebox/` and is only imported by phase-2 experiments and by P-014 (D-028).
- Head-level access with nnsight or TransformerLens (check support for the chosen models); decided when phase 2 starts and recorded in `docs/decisions.md`.
- Patching metric: fraction of the logit difference restored, `(m_patched - m_corrupt) / (m_clean - m_corrupt)`, with `m = logit(P(Yes))`.
