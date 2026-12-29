# Compute

How to run experiments on a laptop and on a SLURM GPU cluster.
Cluster-specific values (account, partition names, paths) are not stored here: keep them in `CLAUDE.local.md` or `.env` (gitignored).

## 1. Memory budget
All agents' models are kept in memory during a debate (one forward pass per agent and round, no generation).

| Setting | Weights in memory | Where it runs |
|---|---|---|
| three ~1.5-2B models, bf16 / fp16 | ~11-12 GB | laptop (Apple MPS, 16 GB) or any GPU >= 16 GB |
| three ~3-4B models, bf16 | ~20-24 GB | one 24 GB GPU (tight) or two GPUs |
| three 7-9B models, bf16 | ~48-50 GB | one >= 80 GB GPU, or several GPUs (`device_map="auto"`) |
| three 7-9B models, 4-bit | ~15-18 GB | one 24 GB GPU (results must report the quantization) |

Keep `logits_to_keep=1` (only the last position's logits are computed). Long inputs (BoolQ paragraphs, `memory: all`) need extra memory for activations; reduce the batch size first.

## 2. Model cache
- Set `HF_HOME` to a persistent directory with enough space (outside a small or slow home directory if possible; a shared team directory if available).
- Download models once, from a node with internet access: `huggingface-cli download <model_id>` (gated models need `HF_TOKEN` in the environment, never in a file).
- Then run jobs offline: `HF_HUB_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`.
- Datasets: download once into `data/` or the Hugging Face datasets cache.
- Optionally copy the weights to the node's local disk (`$TMPDIR`) at the start of a job when the shared filesystem is slow.

## 3. Environment
- Python 3.11 virtual environment (uv or conda) with the `hf` extra, plus `quant` for 4-bit loading.
- Check: `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"`.

## 4. Jobs
- Interactive session for debugging and smoke tests (a few questions, small models).
- Batch jobs (`sbatch`) for full runs: one job runs one config (`masinterp run --config ...`) or one parameterized notebook:
  `papermill notebooks/debate_phase1_cluster.ipynb results/papermill/<run>.ipynb -p MODE hf -p PRESET main_open -p DATASET strategyqa -p N_QUESTIONS 200 -p SCHEDULE_SET full`.
  Parameter names are those of the cell tagged `parameters` (upper case). Running the same command again resumes the run from its saved steps.
- Request one GPU unless the setting needs more (§1); set a time limit with a margin; write logs and results to persistent storage.
- Runs save incrementally and can resume (see `docs/architecture.md` §5).
- Ask the team before a run expected to take more than ~1 GPU-hour.

## 5. Laptop
- Apple MPS works for the small presets (fp16 / bf16). Close other memory-heavy applications.
- Use small question samples for exploration; full runs go to the cluster.
