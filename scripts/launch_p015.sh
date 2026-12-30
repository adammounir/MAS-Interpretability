#!/bin/bash
# Submits P-015 (credits that do not write B's message again, docs/decisions.md), from the repository root on the
# cluster: test on 8 questions, all model families -> rotations and trios, one job per dataset -> choice of
# the method on the questions already seen -> analysis of the held-out ones -> archive.
# --nice: the jobs already in the queue go first. DRY_RUN=1 prints the commands.
set -euo pipefail
cd "$(dirname "$0")/.."
OPTS="${OPTS:--p gpu_inter,gpu_prod_night -C dani --nice=1000}"
SMOKE_DIR="${SMOKE_DIR:-$HOME/setup/smoke_p015_$(git rev-parse --short HEAD)}"
DRY="${DRY_RUN:-0}"
CONF=experiments/configs/p015
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "uncommitted changes: stop" >&2; exit 1; }
grep -q '^MASINTERP_4BIT=' .env || { echo ".env: MASINTERP_4BIT is missing" >&2; exit 1; }
[ -f results/p011/families.json ] || { echo "results/p011/families.json is missing" >&2; exit 1; }
for s in $(grep -ohE 'import_run: [a-z0-9_]+' ${CONF}_*.yaml | cut -d' ' -f2); do
    [ -f "results/${s%%_*}/$s/DONE" ] || [ -f "results/p011/$s/DONE" ] || { echo "$s: not finished" >&2; exit 1; }
done
if [ "$DRY" != 1 ] && squeue -h -u "$USER" -o %j | grep -q '^p015'; then
    echo "P-015 jobs are already queued" >&2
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
runs() { grep -oE "^  p015_$1[0-9]" "$2" | tr -d ' '; }
join() { local IFS=:; echo "$*"; }
SMOKES=()
for m in y o; do
    first=$([ $m = y ] && echo strategyqa || echo musique)
    SMOKE_N=8 RESULTS_DIR="$SMOKE_DIR" submit "p015_smoke_${m}_perm" 00:30:00 "" \
        "${CONF}_${m}_rotation.yaml" run "p015_${first}_perm0"
    SMOKES+=("$ID")
    # shellcheck disable=SC2046
    SMOKE_N=16 RESULTS_DIR="$SMOKE_DIR" submit "p015_smoke_${m}_trio" 01:00:00 "" \
        "${CONF}_${m}_trio.yaml" run $(runs "${first}_trio" "${CONF}_${m}_trio.yaml")
    SMOKES+=("$ID")
done
SMOKE="$(join "${SMOKES[@]}")"
for g in perm trio; do
    IDS=()
    for ds in strategyqa boolq musique hotpotqa; do
        case $ds in strategyqa | boolq) m=y ;; *) m=o ;; esac
        [ $g = perm ] && C="${CONF}_${m}_rotation.yaml" || C="${CONF}_${m}_trio.yaml"
        # shellcheck disable=SC2207
        R=($(runs "${ds}_$g" "$C"))
        submit "p015_${ds}_$g" 02:00:00 "afterok:$SMOKE" "$C" run "${R[@]}"
        for _ in 1 2; do  # finished cells are kept: these exit at once if there is nothing left
            submit "p015_${ds}_${g}_cont" 02:00:00 "afterok:$SMOKE,afterany:$ID" "$C" run "${R[@]}"
        done
        IDS+=("$ID")
    done
    if [ $g = perm ]; then
        submit p015_choose 01:00:00 "afterok:$(join "${IDS[@]}")" "${CONF}_analysis.yaml" analyze_coupled choose
        CHOICE="$ID"
        submit p015_rotation 01:00:00 "afterok:$CHOICE" "${CONF}_analysis.yaml" analyze_coupled rotation
        END=("$ID")
    else
        submit p015_trio 01:00:00 "afterok:$CHOICE:$(join "${IDS[@]}")" "${CONF}_analysis.yaml" analyze_coupled trio
        END+=("$ID")
    fi
done
submit p015_archive 01:00:00 "afterany:$(join "${END[@]}")" - archive "p015_$(date +%F)" p015
trap - ERR
[ "$DRY" = 1 ] || { echo "submitted: $(tr '\n' ' ' < "$LIST")" | tee -a logs/launch_p015.txt; }
