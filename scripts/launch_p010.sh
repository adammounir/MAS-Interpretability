#!/bin/bash
# Submits P-010 (docs/decisions.md) from the repository root on the cluster.
#   bash scripts/launch_p010.sh smoke   one run per dataset on 8 questions, in $SMOKE_DIR
#   bash scripts/launch_p010.sh full    the 12 runs, each with a job that resumes it, then the analyses
set -euo pipefail
cd "$(dirname "$0")/.."
NIGHT="${NIGHT:--p gpu_prod_night -C dani}"
SMOKE_DIR="${SMOKE_DIR:-$HOME/setup/smoke_p010}"
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "uncommitted changes: stop" >&2; exit 1; }
if squeue -h -u "$USER" -o %j | grep -q '^p010'; then echo "p010 jobs are already queued" >&2; exit 1; fi
export EXPECT_COMMIT="$(git rev-parse HEAD)"
mkdir -p logs
for f in p010y p010o; do
    CONFIG="experiments/configs/${f}_frozen.yaml"
    mapfile -t RUNS < <(grep -oE "^  ${f}_main_[a-z]+_perm[0-9]+" "$CONFIG" | tr -d " ")
    # shellcheck disable=SC2086
    if [ "$1" = smoke ]; then
        SMOKE_N=8 RESULTS_DIR="$SMOKE_DIR" sbatch $NIGHT -t 00:40:00 -J "${f}_smoke" \
            scripts/run_relay.sbatch "$CONFIG" run "${RUNS[0]}" "${RUNS[1]}"
    elif [ "$1" = full ]; then
        IDS=()
        for r in "${RUNS[@]}"; do
            ID="$(sbatch --parsable $NIGHT -t 08:00:00 -J "$r" scripts/run_relay.sbatch "$CONFIG" run "$r")"
            ID="$(sbatch --parsable $NIGHT -t 08:00:00 -J "${r}_cont" "--dependency=afterany:$ID" \
                scripts/run_relay.sbatch "$CONFIG" run "$r")"
            IDS+=("$ID")
        done
        sbatch $NIGHT -t 01:00:00 -J "${f}_analyze" --kill-on-invalid-dep=yes \
            "--dependency=afterok:$(IFS=:; echo "${IDS[*]}")" scripts/run_relay.sbatch "$CONFIG" analyze_more
    else
        echo "unknown step $1" >&2; exit 2
    fi
done | tee -a logs/launch_p010.txt
