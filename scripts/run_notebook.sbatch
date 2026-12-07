#!/bin/bash
# Run the phase-1 notebook with papermill as a SLURM batch job (docs/compute.md §4).
#
# Usage, from the repository root (partition, node type and time limit are sbatch options):
#   mkdir -p logs
#   sbatch -p <partition> [-C <node feature>] -t <time> -J <job name> \
#       scripts/run_notebook.sbatch <RUN_NAME> [papermill options, e.g. -p PRESET main_open -p N_QUESTIONS 10]
#
# - <RUN_NAME> names the run folder <RESULTS_DIR>/<RUN_NAME>; submitting again with the same name and
#   parameters resumes the run from its saved steps (the notebook refuses a different configuration).
# - The executed notebook and the logs of this job go to <RESULTS_DIR>/<RUN_NAME>/jobs/<job id>/.
# - Machine-specific paths come from the environment or from `.env` at the repository root (gitignored):
#     MASINTERP_VENV  virtual environment to activate (required)
#     HF_HOME         Hugging Face cache holding the models and datasets (required)
#     RESULTS_DIR     results root (default: results/ in the repository)
#   Never put a token or password in `.env`: models and datasets are read offline.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

if [ $# -lt 1 ] || [[ "$1" == -* ]]; then
    echo "usage: sbatch [sbatch options] scripts/run_notebook.sbatch <RUN_NAME> [papermill options]" >&2
    exit 2
fi
RUN_NAME="$1"
shift

REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
if [ ! -f "$REPO/pyproject.toml" ] || [ ! -f "$REPO/notebooks/debate_phase1_cluster.ipynb" ]; then
    echo "submit from the repository root (got $REPO)" >&2
    exit 2
fi
cd "$REPO"
if [ -f .env ]; then
    set -a
    # shellcheck disable=SC1091
    . ./.env
    set +a
fi
: "${MASINTERP_VENV:?set MASINTERP_VENV (in .env or the environment)}"
: "${HF_HOME:?set HF_HOME (in .env or the environment)}"
RESULTS_DIR="${RESULTS_DIR:-$REPO/results}"

export HF_HOME
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export USE_HUB_KERNELS=NO   # transformers 5 would otherwise fetch kernels from the Hub on CUDA
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
# shellcheck disable=SC1091
source "$MASINTERP_VENV/bin/activate"

JOB="${SLURM_JOB_ID:-local-$(date +%Y%m%d-%H%M%S)}"
JOB_DIR="$RESULTS_DIR/$RUN_NAME/jobs/$JOB"
mkdir -p "$JOB_DIR"
SLURM_LOG="$REPO/logs/${SLURM_JOB_NAME:-job}-$JOB.out"
# keep a copy of the SLURM log next to the run, even when the job fails or hits its time limit
trap 'cp -f "$SLURM_LOG" "$JOB_DIR/slurm.out" 2>/dev/null || true' EXIT

# Copy the run's models once to the node's local disk ($TMPDIR, erased at the end of the job), so that the
# notebook's reloads at every (round, agent) step do not read the shared NFS home again. Same snapshots, so the
# configuration is unchanged; falls back to the shared cache if staging is not possible. STAGE_MODELS=0 disables it.
HF_HOME_SHARED="$HF_HOME"
if [ "${STAGE_MODELS:-1}" != "0" ] && [ -n "${TMPDIR:-}" ] && [ -d "${TMPDIR:-}" ]; then
    HF_HOME="$(python scripts/stage_hf_cache.py --src "$HF_HOME" --dst "$TMPDIR/hf_home" -- "$@" \
        2> >(tee "$JOB_DIR/stage.log" >&2) | tail -1)"
    export HF_HOME
fi

{
    echo "job $JOB on $(hostname), partition ${SLURM_JOB_PARTITION:-none}, start $(date -Is)"
    echo "repo $REPO, git $(git rev-parse HEAD) on $(git rev-parse --abbrev-ref HEAD), dirty: $(git status --porcelain | grep -q . && echo yes || echo no)"
    echo "python $(command -v python), HF_HOME $HF_HOME (shared: $HF_HOME_SHARED), RESULTS_DIR $RESULTS_DIR, TMPDIR ${TMPDIR:-unset}"
    echo "args: $*"
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
} | tee "$JOB_DIR/job.txt"

set +e
papermill notebooks/debate_phase1_cluster.ipynb "$JOB_DIR/notebook.ipynb" \
    --cwd "$REPO" --log-output --request-save-on-cell-execute \
    -p RUN_NAME "$RUN_NAME" -p RESULTS_DIR "$RESULTS_DIR" "$@" 2>&1 | tee "$JOB_DIR/papermill.log"
STATUS=${PIPESTATUS[0]}
set -e
echo "end $(date -Is), papermill exit status $STATUS" | tee -a "$JOB_DIR/job.txt"
exit "$STATUS"
