#!/bin/bash
# One P-007 / P-008 step as a SLURM job, from the repository root:
#   sbatch [options] scripts/run_relay.sbatch <config> run <run name> [more run names]
#   sbatch [options] scripts/run_relay.sbatch <config> analyze <arguments of analyze_relay.py>
#   sbatch [options] scripts/run_relay.sbatch <config> posthoc | analyze_more
# SMOKE_N=8 RESULTS_DIR=<other folder>: a test on the first 8 questions, never in results/.
# Paths come from .env (MASINTERP_VENV, HF_HOME), as in run_notebook.sbatch. Finished cells are kept, so
# submitting again resumes. No token is needed: everything is read offline.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
set -a
# shellcheck disable=SC1091
. ./.env
set +a
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HUB_KERNELS=NO
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTHONPATH="$PWD/src"
# shellcheck disable=SC1091
source "$MASINTERP_VENV/bin/activate"
CONFIG="$1"
MODE="$2"
shift 2
if [ -n "${SMOKE_N:-}" ] && [ -z "${RESULTS_DIR:-}" ]; then echo "SMOKE_N needs RESULTS_DIR" >&2; exit 1; fi
RESULTS="${RESULTS_DIR:-$PWD/results}/$(basename "$CONFIG" | cut -d_ -f1)"
echo "job ${SLURM_JOB_ID:-local} on $(hostname), $(date -Is), git $(git rev-parse HEAD), $CONFIG $MODE $*"
if [ "$MODE" = analyze ]; then
    python scripts/analyze_relay.py --config "$CONFIG" --results "$RESULTS" "$@"
elif [ "$MODE" = posthoc ]; then
    python -m scripts.analyze_relay_posthoc --config "$CONFIG" --results "$RESULTS"
elif [ "$MODE" = analyze_more ]; then
    python -m scripts.analyze_relay_more --config "$CONFIG" --results "$RESULTS"
else
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    for RUN in "$@"; do
        [ -f "$RESULTS/$RUN/DONE" ] || python scripts/run_relay.py --config "$CONFIG" --results "$RESULTS" --run "$RUN" ${SMOKE_N:+--n "$SMOKE_N"}
    done
fi
