#!/bin/bash
# One P-007 / P-008 step as a SLURM job, from the repository root:
#   sbatch [options] scripts/run_relay.sbatch <config> run <run name> [more run names]
#   sbatch [options] scripts/run_relay.sbatch <config> analyze <arguments of analyze_relay.py>
#   sbatch [options] scripts/run_relay.sbatch <config> posthoc | analyze_more | analyze_trios
#   sbatch [options] scripts/run_relay.sbatch <config> prepare <model> | select   (P-011)
#   sbatch [options] scripts/run_relay.sbatch <config> pilot <run name>           (P-012: run, then gate)
#   sbatch [options] scripts/run_relay.sbatch <config> credit <run name> [more] | analyze_credit <group>  (P-014)
#   sbatch [options] scripts/run_relay.sbatch <config> analyze_coupled <step>    (P-015)
#   sbatch [options] scripts/run_relay.sbatch <config> analyze_fresh <step>      (P-016)
#   sbatch [options] scripts/run_relay.sbatch <config> fever <run name> [more] | fever_gate | analyze_fever <step>  (P-018)
#   sbatch [options] scripts/run_relay.sbatch <config> heads <run name> [more] | analyze_heads  (P-019)
#   sbatch [options] scripts/run_relay.sbatch <config> forms <run name> [more] | analyze_forms  (P-020)
#   sbatch [options] scripts/run_relay.sbatch <config> caveat <run name> [more] | analyze_caveat  (P-022)
#   sbatch [options] scripts/run_relay.sbatch - archive <name> <folders of results/>
# SMOKE_N=8 RESULTS_DIR=<other folder>: a test on the first 8 questions, never in results/.
# Paths come from .env (MASINTERP_VENV, HF_HOME), as in run_notebook.sbatch. Finished cells are kept, so
# submitting again resumes. No token is needed: everything is read offline.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=logs/%x-%j.out
#SBATCH --open-mode=append
#SBATCH --requeue
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# Some `sh` nodes have a GPU that this torch build does not support: go back in the queue, elsewhere.
case "${2:-}" in
run | pilot | prepare | credit | fever | heads | forms | caveat)
    GPU="$(nvidia-smi --query-gpu=name --format=csv,noheader || true)"
    # RTX 20 (half precision without bf16): only for the tests, so that all results share one precision
    [ -n "${SMOKE_N:-}" ] && [[ "$GPU" = *"RTX 20"* ]] && GPU="$GPU, as good as RTX 30 for a test"
    if [[ "$GPU" != *"RTX 50"* && "$GPU" != *"RTX 30"* && -n "${SLURM_JOB_ID:-}" ]]; then
        BAD="$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/.*ExcNodeList=//p' | grep -v null || true)"
        echo "$(hostname -s): '$GPU' is not supported, back to the queue"
        trap '' TERM CONT
        scontrol requeue "$SLURM_JOB_ID"
        for _ in $(seq 20); do  # refused while the job still counts as running
            scontrol update jobid="$SLURM_JOB_ID" excnodelist="${BAD:+$BAD,}$(hostname -s)" && break
            sleep 1
        done
        sleep 120
        exit 1
    fi
    ;;
esac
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
elif [ "$MODE" = analyze_trios ]; then
    python -m scripts.analyze_trios --config "$CONFIG" --results "$RESULTS"
elif [ "$MODE" = select ]; then
    python scripts/prepare_model.py --config "$CONFIG" --results "$RESULTS" --select
elif [ "$MODE" = prepare ]; then
    # the only step that downloads; the original weights stay on the node's local disk
    unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
    export TMPDIR="${TMPDIR:-/tmp/$USER-$SLURM_JOB_ID}"
    mkdir -p "$TMPDIR"
    trap 'rm -rf "$TMPDIR/hf_new" "$TMPDIR/xet"' EXIT
    export HF_XET_CACHE="$TMPDIR/xet"
    df -h "$TMPDIR" | tail -1
    python scripts/prepare_model.py --config "$CONFIG" --results "$RESULTS" --model "$1"
elif [ "$MODE" = credit ]; then
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    for RUN in "$@"; do
        [ -f "$RESULTS/$RUN/DONE" ] || python -m scripts.run_credit --config "$CONFIG" --results "$RESULTS" --run "$RUN" ${SMOKE_N:+--n "$SMOKE_N"}
    done
elif [ "$MODE" = analyze_credit ]; then
    python -m scripts.analyze_credit --config "$CONFIG" --results "$RESULTS" --group "$1"
elif [ "$MODE" = analyze_coupled ]; then
    python -m scripts.analyze_coupled --config "$CONFIG" --results "$RESULTS" --step "$1"
elif [ "$MODE" = analyze_fresh ]; then
    python -m scripts.analyze_fresh --config "$CONFIG" --results "$RESULTS" --step "$1"
elif [ "$MODE" = fever ] || [ "$MODE" = heads ] || [ "$MODE" = forms ] || [ "$MODE" = caveat ]; then
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    for RUN in "$@"; do
        [ -f "$RESULTS/$RUN/DONE" ] || python -m "scripts.run_$MODE" --config "$CONFIG" --results "$RESULTS" --run "$RUN" ${SMOKE_N:+--n "$SMOKE_N"}
    done
elif [ "$MODE" = fever_gate ]; then
    python -m scripts.run_fever --config "$CONFIG" --results "$RESULTS" --gate
elif [ "$MODE" = analyze_fever ]; then
    python -m scripts.analyze_fever --config "$CONFIG" --results "$RESULTS" --step "$1"
elif [ "$MODE" = analyze_heads ]; then
    python -m scripts.analyze_heads --config "$CONFIG" --results "$RESULTS"
elif [ "$MODE" = analyze_forms ]; then
    python -m scripts.analyze_forms --config "$CONFIG" --results "$RESULTS"
elif [ "$MODE" = analyze_caveat ]; then
    python -m scripts.analyze_caveat --config "$CONFIG" --results "$RESULTS"
elif [ "$MODE" = archive ]; then
    bash scripts/archive_results.sh "$@"
elif [ "$MODE" = pilot ]; then
    [ -f "$RESULTS/$1/DONE" ] || python scripts/run_relay.py --config "$CONFIG" --results "$RESULTS" --run "$1"
    python -m scripts.analyze_trios --config "$CONFIG" --results "$RESULTS" --gate "$1"
else
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    for RUN in "$@"; do
        [ -f "$RESULTS/$RUN/DONE" ] || python scripts/run_relay.py --config "$CONFIG" --results "$RESULTS" --run "$RUN" ${SMOKE_N:+--n "$SMOKE_N"}
    done
fi
