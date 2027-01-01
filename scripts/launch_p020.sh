#!/bin/bash
# Submits P-020 (docs/decisions.md), from the repository root on the cluster: test on 6 items per
# family and the eight models -> one run per model -> analysis -> archive. DRY_RUN=1 prints the commands.
set -euo pipefail
cd "$(dirname "$0")/.."
TEST="${TEST:--p gpu_inter -C sh|dani|tx}"
OPTS="${OPTS:--p gpu_inter,gpu_prod_night,gpu_prod_long -C sh|dani}"
CPU="${CPU:--p cpu_prod}"
SMOKE_DIR="${SMOKE_DIR:-$HOME/setup/smoke_p020_$(git rev-parse --short HEAD)}"
DRY="${DRY_RUN:-0}"
F=experiments/configs/p020_forms.yaml
MODELS="qwen granite olmo mistral falcon yi apertus glm"
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "uncommitted changes: stop" >&2; exit 1; }
if [ "$DRY" != 1 ] && squeue -h -u "$USER" -o %j | grep -q '^p020'; then
    echo "P-020 jobs are already queued" >&2
    exit 1
fi
export EXPECT_COMMIT="$(git rev-parse HEAD)"
mkdir -p logs
LIST="$(mktemp)"
trap 'echo "submission failed, cancelling" >&2; [ "$DRY" = 1 ] || xargs scancel < "$LIST"; exit 1' ERR
set -E
submit() {  # <partition options> <name> <time> <dependency or ""> <arguments of run_relay.sbatch>
    local where="$1" name="$2" time="$3" dep="$4"
    shift 4
    # shellcheck disable=SC2206
    local cmd=(sbatch --parsable $where -t "$time" -J "$name")
    [ -z "$dep" ] || cmd+=("--dependency=$dep" --kill-on-invalid-dep=yes)
    cmd+=(scripts/run_relay.sbatch "$@")
    if [ "$DRY" = 1 ]; then ID="$name"; echo "${cmd[*]}"; else ID="$("${cmd[@]}")"; echo "$ID" >> "$LIST"; echo "$ID $name"; fi
}
RUNS=""
for m in $MODELS; do RUNS="$RUNS p020_$m"; done
# shellcheck disable=SC2086
SMOKE_N=6 RESULTS_DIR="$SMOKE_DIR" submit "$TEST" p020_smoke 01:00:00 "" "$F" forms $RUNS
SMOKE="$ID"
DONE=""
for m in $MODELS; do
    submit "$OPTS" "p020_$m" 02:00:00 "afterok:$SMOKE" "$F" forms "p020_$m"
    DONE="$DONE:$ID"
done
submit "$CPU" p020_analysis 01:00:00 "afterok$DONE" "$F" analyze_forms
submit "$CPU" p020_archive 02:00:00 "afterok:$ID" - archive "p020_$(date +%F)" p020
trap - ERR
[ "$DRY" = 1 ] || { echo "submitted: $(tr '\n' ' ' < "$LIST")" | tee -a logs/launch_p020.txt; }
