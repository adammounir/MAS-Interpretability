#!/bin/bash
# Submits P-014 (attention and gradient credits, docs/decisions.md), from the repository root on the
# cluster: test on 8 questions, all model families -> one job per dataset and group -> analyses -> archive.
# --nice: the jobs already in the queue go first. DRY_RUN=1 prints the commands.
set -euo pipefail
cd "$(dirname "$0")/.."
OPTS="${OPTS:--p gpu_inter,gpu_prod_night -C dani --nice=1000}"
SMOKE_DIR="${SMOKE_DIR:-$HOME/setup/smoke_p014}"
DRY="${DRY_RUN:-0}"
C=experiments/configs/p014_credit.yaml
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "uncommitted changes: stop" >&2; exit 1; }
grep -q '^MASINTERP_4BIT=' .env || { echo ".env: MASINTERP_4BIT is missing" >&2; exit 1; }
SOURCES="$(grep -oE 'source: [a-z0-9_/]+' "$C" | cut -d' ' -f2)"
for s in $SOURCES; do [ -f "results/$s/DONE" ] || { echo "results/$s: not finished" >&2; exit 1; }; done
if [ "$DRY" != 1 ] && squeue -h -u "$USER" -o %j | grep -q '^p014'; then
    echo "P-014 jobs are already queued" >&2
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
runs() { grep -oE "^  p014_$1[0-9]" "$C" | tr -d ' '; }
join() { local IFS=:; echo "$*"; }
# shellcheck disable=SC2046
SMOKE_N=8 RESULTS_DIR="$SMOKE_DIR" submit p014_smoke 01:00:00 "" "$C" credit \
    p014_strategyqa_perm0 $(runs musique_trio)
SMOKE="$ID"
END=()
for g in perm trio; do
    IDS=()
    for ds in strategyqa boolq musique hotpotqa; do
        # shellcheck disable=SC2207
        R=($(runs "${ds}_$g"))
        submit "p014_${ds}_$g" 02:00:00 "afterok:$SMOKE" "$C" credit "${R[@]}"
        submit "p014_${ds}_${g}_cont" 02:00:00 "afterok:$SMOKE,afterany:$ID" "$C" credit "${R[@]}"
        IDS+=("$ID")
    done
    GROUP=rotation
    [ "$g" = perm ] || GROUP=trio
    submit "p014_analyze_$GROUP" 01:00:00 "afterok:$(join "${IDS[@]}")" "$C" analyze_credit "$GROUP"
    END+=("$ID")
done
submit p014_archive 01:00:00 "afterany:$(join "${END[@]}")" - archive "p014_$(date +%F)" p014
trap - ERR
[ "$DRY" = 1 ] || { echo "submitted: $(tr '\n' ' ' < "$LIST")" | tee -a logs/launch_p014.txt; }
