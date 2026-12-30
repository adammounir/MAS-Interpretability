#!/bin/bash
# Submits P-017 (docs/decisions.md), from the repository root on the cluster: test on 8 questions of every
# mode -> one chain of jobs per dataset (4 draws, 3 rotations) -> analysis -> archive.
# DRY_RUN=1 prints the commands.
set -euo pipefail
cd "$(dirname "$0")/.."
OPTS="${OPTS:--p gpu_prod_long -C sh -x sh10,sh12,sh15,sh16 --nice=2000}"
LIMIT="${LIMIT:-10:00:00}"
SMOKE_DIR="${SMOKE_DIR:-$HOME/setup/smoke_p017_$(git rev-parse --short HEAD)}"
DRY="${DRY_RUN:-0}"
CONF=experiments/configs/p017
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "uncommitted changes: stop" >&2; exit 1; }
if [ "$DRY" != 1 ] && squeue -h -u "$USER" -o %j | grep -q '^p017'; then
    echo "P-017 jobs are already queued" >&2
    exit 1
fi
export EXPECT_COMMIT="$(git rev-parse HEAD)"
mkdir -p logs
LIST="$(mktemp)"
trap 'echo "submission failed, cancelling" >&2; [ "$DRY" = 1 ] || xargs scancel < "$LIST"; exit 1' ERR
set -E
submit() {  # <name> <time> <dependency or ""> <arguments of run_relay.sbatch>
    local name="$1" time="$2" dep="$3"
    shift 3
    # shellcheck disable=SC2206
    local cmd=(sbatch --parsable $OPTS -t "$time" -J "$name")
    [ -z "$dep" ] || cmd+=("--dependency=$dep" --kill-on-invalid-dep=yes)
    cmd+=(scripts/run_relay.sbatch "$@")
    if [ "$DRY" = 1 ]; then ID="$name"; echo "${cmd[*]}"; else ID="$("${cmd[@]}")"; echo "$ID" >> "$LIST"; echo "$ID $name"; fi
}
runs() { grep -oE "^  p017_[a-z0-9]+_$1_perm[0-9]" "$2" | tr -d ' '; }
join() { local IFS=:; echo "$*"; }
SMOKES=()
for m in y o; do
    first=$([ $m = y ] && echo boolq || echo musique)
    SMOKE_N=8 RESULTS_DIR="$SMOKE_DIR" submit "p017_smoke_$m" 01:00:00 "" \
        "${CONF}_$m.yaml" run "p017_draw0_${first}_perm0" "p017_draw1_${first}_perm0"
    SMOKES+=("$ID")
done
SMOKE="$(join "${SMOKES[@]}")"
IDS=()
for ds in strategyqa boolq musique hotpotqa; do
    case $ds in strategyqa | boolq) m=y ;; *) m=o ;; esac
    # shellcheck disable=SC2207
    R=($(runs "$ds" "${CONF}_$m.yaml"))
    submit "p017_$ds" "$LIMIT" "afterok:$SMOKE" "${CONF}_$m.yaml" run "${R[@]}"
    # finished cells are kept: this one exits at once if there is nothing left
    submit "p017_${ds}_cont" "$LIMIT" "afterok:$SMOKE,afterany:$ID" "${CONF}_$m.yaml" run "${R[@]}"
    IDS+=("$ID")
done
submit p017_analysis 01:00:00 "afterok:$(join "${IDS[@]}")" "${CONF}_analysis.yaml" analyze_fresh draws
submit p017_archive 01:00:00 "afterany:$ID" - archive "p017_$(date +%F)" p017
trap - ERR
[ "$DRY" = 1 ] || { echo "submitted: $(tr '\n' ' ' < "$LIST")" | tee -a logs/launch_p017.txt; }
