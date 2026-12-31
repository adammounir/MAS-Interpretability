#!/bin/bash
# Submits P-018 and P-019 (docs/decisions.md), from the repository root on the cluster.
# P-018: test on 6 claims -> pilots -> gate -> influence runs -> analysis; the arms of H3 need the test only.
# P-019: test on 6 claims -> one run per model -> analysis. Then one archive.
# The CPU steps go to cpu_prod. DRY_RUN=1 prints the commands.
set -euo pipefail
cd "$(dirname "$0")/.."
OPTS="${OPTS:--p gpu_prod_long -C sh -x sh10,sh11,sh12,sh15,sh16 --nice=1500}"
TEST="${TEST:--p gpu_inter -C sh -x sh10,sh11,sh12,sh15,sh16}"
CPU="${CPU:--p cpu_prod}"
SMOKE_DIR="${SMOKE_DIR:-$HOME/setup/smoke_p018_$(git rev-parse --short HEAD)}"
DRY="${DRY_RUN:-0}"
F=experiments/configs/p018_fever.yaml
H=experiments/configs/p019_heads.yaml
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "uncommitted changes: stop" >&2; exit 1; }
if [ "$DRY" != 1 ] && squeue -h -u "$USER" -o %j | grep -qE '^p01[89]'; then
    echo "P-018 / P-019 jobs are already queued" >&2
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
join() { local IFS=:; echo "$*"; }

SMOKE_N=6 RESULTS_DIR="$SMOKE_DIR" submit "$TEST" p018_smoke 01:00:00 "" "$F" fever p018_arms_perm0 p018_influence_perm0
S18="$ID"
SMOKE_N=6 RESULTS_DIR="$SMOKE_DIR" submit "$TEST" p019_smoke 01:00:00 "" "$H" heads p019_qwen p019_granite p019_olmo
S19="$ID"
submit "$OPTS" p018_pilot 04:00:00 "afterok:$S18" "$F" fever p018_pilot_perm0 p018_pilot_perm1 p018_pilot_perm2
submit "$CPU" p018_gate 00:30:00 "afterok:$ID" "$F" fever_gate
GATE="$ID"
INF=() ARMS=() HEADS=()
for k in 0 1 2; do
    submit "$OPTS" "p018_influence$k" 12:00:00 "afterok:$GATE" "$F" fever "p018_influence_perm$k"
    submit "$OPTS" "p018_influence${k}_cont" 12:00:00 "afterok:$GATE,afterany:$ID" "$F" fever "p018_influence_perm$k"
    INF+=("$ID")
    submit "$OPTS" "p018_arms$k" 12:00:00 "afterok:$S18" "$F" fever "p018_arms_perm$k"
    submit "$OPTS" "p018_arms${k}_cont" 12:00:00 "afterok:$S18,afterany:$ID" "$F" fever "p018_arms_perm$k"
    ARMS+=("$ID")
done
for m in qwen granite olmo; do
    submit "$OPTS" "p019_$m" 08:00:00 "afterok:$S19" "$H" heads "p019_$m"
    HEADS+=("$ID")
done
submit "$CPU" p018_h3 01:00:00 "afterok:$(join "${ARMS[@]}")" "$F" analyze_fever h3
A1="$ID"
submit "$CPU" p018_influence 01:00:00 "afterok:$(join "${INF[@]}")" "$F" analyze_fever influence
A2="$ID"
submit "$CPU" p019_analysis 01:00:00 "afterok:$(join "${HEADS[@]}")" "$H" analyze_heads
submit "$CPU" p018_archive 02:00:00 "afterany:$A1:$A2:$ID" - archive "p018-p019_$(date +%F)" p018 p019
trap - ERR
[ "$DRY" = 1 ] || { echo "submitted: $(tr '\n' ' ' < "$LIST")" | tee -a logs/launch_p018.txt; }
