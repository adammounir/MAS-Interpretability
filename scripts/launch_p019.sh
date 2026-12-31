#!/bin/bash
# Submits P-019 alone (docs/decisions.md), from the repository root on the cluster: test on 6 claims ->
# one run per model -> analysis -> archive. The backward pass needs the 16 GB of the `dani` nodes.
# DRY_RUN=1 prints the commands.
set -euo pipefail
cd "$(dirname "$0")/.."
TEST="${TEST:--p gpu_inter -C dani}"
OPTS="${OPTS:--p gpu_prod_night -C dani}"
CPU="${CPU:--p cpu_prod}"
SMOKE_DIR="${SMOKE_DIR:-$HOME/setup/smoke_p019_$(git rev-parse --short HEAD)}"
DRY="${DRY_RUN:-0}"
H=experiments/configs/p019_heads.yaml
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "uncommitted changes: stop" >&2; exit 1; }
if [ "$DRY" != 1 ] && squeue -h -u "$USER" -o %j | grep -q '^p019'; then
    echo "P-019 jobs are already queued" >&2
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
SMOKE_N=6 RESULTS_DIR="$SMOKE_DIR" submit "$TEST" p019_smoke 01:00:00 "" "$H" heads p019_qwen p019_granite p019_olmo
SMOKE="$ID"
HEADS=""
for m in qwen granite olmo; do
    submit "$OPTS" "p019_$m" 06:00:00 "afterok:$SMOKE" "$H" heads "p019_$m"
    HEADS="$HEADS:$ID"
done
submit "$CPU" p019_analysis 01:00:00 "afterok$HEADS" "$H" analyze_heads
submit "$CPU" p019_archive 02:00:00 "afterok:$ID" - archive "p019_$(date +%F)" p019
trap - ERR
[ "$DRY" = 1 ] || { echo "submitted: $(tr '\n' ' ' < "$LIST")" | tee -a logs/launch_p019.txt; }
