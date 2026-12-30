#!/bin/bash
# Submits P-016 (docs/decisions.md), from the repository root on the cluster: test on 8 questions of every
# kind of run -> new questions and other wordings, one chain of jobs per dataset -> two analyses -> archive.
# DRY_RUN=1 prints the commands.
set -euo pipefail
cd "$(dirname "$0")/.."
OPTS="${OPTS:--p gpu_prod_long -C sh --nice=1000}"
LIMIT="${LIMIT:-10:00:00}"
SMOKE_DIR="${SMOKE_DIR:-$HOME/setup/smoke_p016_$(git rev-parse --short HEAD)}"
DRY="${DRY_RUN:-0}"
CONF=experiments/configs/p016
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "uncommitted changes: stop" >&2; exit 1; }
if [ "$DRY" != 1 ] && squeue -h -u "$USER" -o %j | grep -q '^p016'; then
    echo "P-016 jobs are already queued" >&2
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
runs() { grep -oE "^  p016_[a-z]+_$1_perm[0-9]" "$2" | tr -d ' '; }
join() { local IFS=:; echo "$*"; }
SMOKES=()
END=()
for m in y o; do
    first=$([ $m = y ] && echo boolq || echo musique)
    # shellcheck disable=SC2046
    SMOKE_N=8 RESULTS_DIR="$SMOKE_DIR" submit "p016_smoke_${m}_fresh" 00:45:00 "" \
        "${CONF}_${m}_fresh.yaml" run "p016_fresh_${first}_perm0"
    SMOKES+=("$ID")
    # shellcheck disable=SC2046
    SMOKE_N=8 RESULTS_DIR="$SMOKE_DIR" submit "p016_smoke_${m}_words" 01:30:00 "" \
        "${CONF}_${m}_words.yaml" run $(runs "$first" "${CONF}_${m}_words.yaml" | grep perm0)
    SMOKES+=("$ID")
done
SMOKE="$(join "${SMOKES[@]}")"
for kind in fresh words; do
    IDS=()
    for ds in strategyqa boolq musique hotpotqa; do
        case $ds in strategyqa | boolq) m=y ;; *) m=o ;; esac
        C="${CONF}_${m}_${kind}.yaml"
        # shellcheck disable=SC2207
        R=($(runs "$ds" "$C"))
        submit "p016_${ds}_$kind" "$LIMIT" "afterok:$SMOKE" "$C" run "${R[@]}"
        # finished cells are kept: this one exits at once if there is nothing left
        submit "p016_${ds}_${kind}_cont" "$LIMIT" "afterok:$SMOKE,afterany:$ID" "$C" run "${R[@]}"
        IDS+=("$ID")
    done
    DEP="afterok:$(join "${IDS[@]}")"
    [ $kind = fresh ] || DEP="$DEP:$FRESH"  # the first wording is that of the new questions
    [ $kind = words ] || FRESH="$(join "${IDS[@]}")"
    submit "p016_analysis_$kind" 01:00:00 "$DEP" "${CONF}_analysis.yaml" analyze_fresh $kind
    END+=("$ID")
done
submit p016_archive 01:00:00 "afterany:$(join "${END[@]}")" - archive "p016_$(date +%F)" p016
trap - ERR
[ "$DRY" = 1 ] || { echo "submitted: $(tr '\n' ' ' < "$LIST")" | tee -a logs/launch_p016.txt; }
