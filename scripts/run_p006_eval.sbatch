#!/bin/bash
# P-006 evaluation job: gets the protocol-v3 prompt chosen on the pilot runs (D-021,
# scripts/select_prompt_variant.py; computed once, by the first evaluation job that starts, then read from
# <RESULTS_DIR>/pilot_v3/choice.json) and runs the notebook with it through scripts/run_notebook.sbatch.
# Usage, from the repository root: sbatch [sbatch options] scripts/run_p006_eval.sbatch <RUN_NAME> [papermill options]
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
if [ -f .env ]; then
    set -a
    # shellcheck disable=SC1091
    . ./.env
    set +a
fi
: "${MASINTERP_VENV:?set MASINTERP_VENV (in .env or the environment)}"
RESULTS_DIR="${RESULTS_DIR:-$PWD/results}"
mkdir -p "$RESULTS_DIR/pilot_v3"
VARIANT="$(flock "$RESULTS_DIR/pilot_v3/.lock" "$MASINTERP_VENV/bin/python" scripts/select_prompt_variant.py \
    --results "$RESULTS_DIR" --out "$RESULTS_DIR/pilot_v3" | tail -1)"
echo "prompt variant (D-021): $VARIANT"
RUN_NAME="$1"
shift
exec bash scripts/run_notebook.sbatch "$RUN_NAME" -p PROMPT_VARIANT "$VARIANT" "$@"
