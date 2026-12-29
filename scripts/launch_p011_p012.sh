#!/bin/bash
# Submits P-012 (debate) and P-011 (model trios) of docs/decisions.md, from the repository root on the
# cluster. Everything is chained: nothing has to be done by hand between the steps.
#   P-012: pilot and gate per dataset -> 3 runs of that dataset -> analysis
#   P-011: 8 preflights -> list of the families that passed -> 8 trios x 4 datasets -> analysis
#   then the archives (P-010 included if $AFTER holds its analysis jobs, "id:id")
# DRY_RUN=1 prints the commands. If one submission fails, the jobs of this call are cancelled.
set -euo pipefail
cd "$(dirname "$0")/.."
# sh12, sh15, sh16: GPU not supported by torch; run_relay.sbatch leaves any other such node by itself
OPTS="${OPTS:--p gpu_inter,gpu_prod_night,gpu_prod_long -C dani|sh --exclude=sh12,sh15,sh16}"
DRY="${DRY_RUN:-0}"
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "uncommitted changes: stop" >&2; exit 1; }
grep -q '^MASINTERP_4BIT=' .env || { echo ".env: MASINTERP_4BIT is missing" >&2; exit 1; }
if [ "$DRY" != 1 ] && squeue -h -u "$USER" -o %j | grep -qE '^p01[12]'; then
    echo "P-011 or P-012 jobs are already queued" >&2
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
    C="experiments/configs/p012_$x.yaml"
    for p in $(runs "p012_$x" "p012${x}_pilot_"); do
        submit "$p" 01:30:00 "" "$C" pilot "$p"
        submit "${p}_cont" 01:30:00 "afterany:$ID" "$C" pilot "$p"  # same gate again, or resume
        GATE["${p##*_}"]="$ID"
    done
done
FIRST=()
for m in $(sed -n 's/^  - //p' experiments/configs/p011_y.yaml); do
    n="p011_prepare_$(basename "$m" | cut -c1-12)"
    submit "$n" 01:30:00 "" experiments/configs/p011_y.yaml prepare "$m"
    submit "${n}_cont" 01:30:00 "afterany:$ID" experiments/configs/p011_y.yaml prepare "$m"
    FIRST+=("$ID")
done
submit p011_select 00:10:00 "afterany:$(join "${FIRST[@]}")" experiments/configs/p011_y.yaml select
SELECT="$ID"
for x in y o; do
    C="experiments/configs/p012_$x.yaml"
    IDS=()
    for r in $(runs "p012_$x" "p012${x}_main_"); do
        ds="${r#*_main_}"
        twice "$r" "$C" "${GATE[${ds%_perm*}]}"
        IDS+=("$ID")
    done
    # afterany: a dataset stopped by its gate must not hide the other one
    submit "p012${x}_analyze" 01:00:00 "afterany:$(join "${IDS[@]}")" "$C" analyze_trios
    END+=("$ID")
done
for x in y o; do
    C="experiments/configs/p011_$x.yaml"
    IDS=()
    for r in $(runs "p011_$x" "p011${x}_"); do
        twice "$r" "$C" "$SELECT"
        IDS+=("$ID")
    done
    submit "p011${x}_analyze" 01:00:00 "afterany:$(join "${IDS[@]}")" "$C" analyze_trios
    END+=("$ID")
done
DAY="$(date +%F)"
if [ -n "${AFTER:-}" ]; then
    submit p010_archive 01:00:00 "afterany:$AFTER" - archive "p010_$DAY" p010y p010o
fi
submit p011_p012_archive 01:00:00 "afterany:$(join "${END[@]}")" - archive "p011-p012_$DAY" p011 p012
trap - ERR
[ "$DRY" = 1 ] || { echo "submitted: $(tr '\n' ' ' < "$LIST")" | tee -a logs/launch_p011_p012.txt; }
