#!/bin/bash
# Submits the jobs of P-007, P-008 or P-009 from the repository root on the cluster.
#   bash scripts/launch_relay.sh <config> pilot   pilot runs, then the gate
#   bash scripts/launch_relay.sh <config> full    everything else; refused unless the gate has passed
# DRY_RUN=1 prints the commands only. NIGHT: sbatch options of the GPU partition.
# If one submission fails, the jobs already submitted by this call are cancelled.
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG="$1"
STEP="$2"
P="$(basename "$CONFIG" | cut -d_ -f1)"
NIGHT="${NIGHT:--p gpu_prod_night -C dani}"
RESULTS="${RESULTS_DIR:-$PWD/results}/$P"
GATE="$RESULTS/analysis/${P}_pilot/gate.json"
DRY="${DRY_RUN:-0}"
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "uncommitted changes: stop" >&2; exit 1; }
if [ "$DRY" != 1 ] && squeue -h -u "$USER" -o %j | grep -q "^$P"; then
    echo "$P jobs are already queued: two jobs must not write the same run" >&2
    exit 1
fi
if [ "$STEP" = full ] && [ "$DRY" != 1 ] && ! grep -q '"pass": true' "$GATE"; then
    echo "$GATE: the gate has not passed" >&2
    exit 1
fi
export EXPECT_COMMIT="$(git rev-parse HEAD)"   # a job stops if the checkout has changed since
mkdir -p logs
LIST="$(mktemp)"
trap 'echo "submission failed, cancelling" >&2; [ "$DRY" = 1 ] || xargs scancel < "$LIST"; exit 1' ERR
set -E
submit() {  # <name> <time> <dependency or ""> <script args...>
    local name="$1" time="$2" dep="$3" id
    shift 3
    # shellcheck disable=SC2206
    local cmd=(sbatch --parsable $NIGHT -t "$time" -J "$name")
    [ -z "$dep" ] || cmd+=("--dependency=$dep" --kill-on-invalid-dep=yes)
    cmd+=(scripts/run_relay.sbatch "$CONFIG" "$@")
    echo "${cmd[*]}" >&2
    if [ "$DRY" = 1 ]; then ID="$name"; else ID="$("${cmd[@]}")"; echo "$ID" >> "$LIST"; fi
}
runs() { grep -oE "^  ${P}_$1_[a-z]+_perm[0-9]" "$CONFIG"; }
join() { local IFS=:; echo "$*"; }

if [ "$STEP" = pilot ]; then
    IDS=()
    for r in $(runs pilot); do submit "$r" 02:00:00 "" run "$r"; IDS+=("$ID"); done
    submit "${P}_gate" 00:20:00 "afterok:$(join "${IDS[@]}")" analyze --group pilot --gate
elif [ "$STEP" = full ]; then
    ALL=()
    for g in main $(sed -n 's/^checks: \[\(.*\)\]/\1/p' "$CONFIG" | tr -d ','); do
        IDS=()
        for r in $(runs "$g"); do
            submit "$r" 08:00:00 "" run "$r"
            # resumes the run if the first job failed or hit its time limit; exits at once if it is done
            submit "${r}_cont" 08:00:00 "afterany:$ID" run "$r"
            IDS+=("$ID")
        done
        submit "${P}_analyze_$g" 00:30:00 "afterok:$(join "${IDS[@]}")" analyze --group "$g"
        ALL+=("$ID")
    done
    # a check that fails must not cancel the report: it lists the missing ones
    submit "${P}_report" 00:10:00 "afterany:$(join "${ALL[@]}")" analyze --report
else
    echo "unknown step $STEP" >&2
    exit 2
fi
trap - ERR
[ "$DRY" = 1 ] || { echo "submitted: $(tr '\n' ' ' < "$LIST")" | tee -a "logs/launch_$P.txt"; }
