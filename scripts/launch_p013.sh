#!/bin/bash
# Submits P-013 (debate read by a silent judge, docs/decisions.md), from the repository root on the
# cluster: pilot and gate per dataset -> 3 runs of that dataset -> analysis -> archive.
# DRY_RUN=1 prints the commands. If one submission fails, the jobs of this call are cancelled.
set -euo pipefail
cd "$(dirname "$0")/.."
# sh12, sh15, sh16: GPU not supported by torch; run_relay.sbatch leaves any other such node by itself
OPTS="${OPTS:--p gpu_inter,gpu_prod_night,gpu_prod_long -C dani|sh --exclude=sh12,sh15,sh16}"
DRY="${DRY_RUN:-0}"
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "uncommitted changes: stop" >&2; exit 1; }
grep -q '^MASINTERP_4BIT=' .env || { echo ".env: MASINTERP_4BIT is missing" >&2; exit 1; }
if [ "$DRY" != 1 ] && squeue -h -u "$USER" -o %j | grep -qE '^p013'; then
    echo "P-013 jobs are already queued" >&2
    exit 1
fi
export EXPECT_COMMIT="$(git rev-parse HEAD)"
mkdir -p logs
LIST="$(mktemp)"
trap 'echo "submission failed, cancelling" >&2; [ "$DRY" = 1 ] || xargs scancel < "$LIST"; exit 1' ERR
set -E
submit() {  # <name> <time> <dependency or ""> <config> <mode and arguments...>
    local name="$1" time="$2" dep="$3"
    shift 3
    # shellcheck disable=SC2206
    local cmd=(sbatch --parsable $OPTS -t "$time" -J "$name")
    [ -z "$dep" ] || cmd+=("--dependency=$dep" --kill-on-invalid-dep=yes)
    cmd+=(scripts/run_relay.sbatch "$@")
    if [ "$DRY" = 1 ]; then ID="$name"; echo "${cmd[*]}"; else ID="$("${cmd[@]}")"; echo "$ID" >> "$LIST"; echo "$ID $name"; fi
}
runs() { grep -oE "^  $2[a-z0-9_]*" "experiments/configs/$1.yaml" | tr -d ' '; }
join() { local IFS=:; echo "$*"; }
twice() {  # <run> <config> <job that must succeed first>; the second job resumes the first
    submit "$1" 02:00:00 "afterok:$3" "$2" run "$1"
    submit "$1_cont" 02:00:00 "afterok:$3,afterany:$ID" "$2" run "$1"
}
END=()
declare -A GATE
for x in y o; do
    C="experiments/configs/p013_$x.yaml"
    for p in $(runs "p013_$x" "p013${x}_pilot_"); do
        submit "$p" 01:30:00 "" "$C" pilot "$p"
        submit "${p}_cont" 01:30:00 "afterany:$ID" "$C" pilot "$p"  # same gate again, or resume
        GATE["${p##*_}"]="$ID"
    done
done
for x in y o; do
    C="experiments/configs/p013_$x.yaml"
    IDS=()
    for r in $(runs "p013_$x" "p013${x}_main_"); do
        ds="${r#*_main_}"
        twice "$r" "$C" "${GATE[${ds%_perm*}]}"
        IDS+=("$ID")
    done
    submit "p013${x}_analyze" 01:00:00 "afterany:$(join "${IDS[@]}")" "$C" analyze_trios
    END+=("$ID")
done
submit p013_archive 01:00:00 "afterany:$(join "${END[@]}")" - archive "p013_$(date +%F)" p013
trap - ERR
[ "$DRY" = 1 ] || { echo "submitted: $(tr '\n' ' ' < "$LIST")" | tee -a logs/launch_p013.txt; }
