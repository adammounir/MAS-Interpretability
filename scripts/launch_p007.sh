#!/bin/bash
# Submits all P-007 jobs from the repository root on the cluster: pilot -> gate -> evaluation runs -> analysis.
# The evaluation runs depend on the gate job (afterok): if the gate fails, SLURM cancels them.
# DRY_RUN=1 prints the commands only. NIGHT: sbatch options of the GPU partition.
set -euo pipefail
cd "$(dirname "$0")/.."
NIGHT="${NIGHT:--p gpu_prod_night -C dani}"
CONFIG=experiments/configs/p007_relay.yaml
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "uncommitted changes: stop" >&2; exit 1; }
mkdir -p logs
N=0
submit() {  # <name> <time> <dependency or ""> <script args...>
    local name="$1" time="$2" dep="$3"
    shift 3
    local cmd=(sbatch --parsable $NIGHT -t "$time" -J "$name")
    [ -z "$dep" ] || cmd+=("--dependency=$dep" --kill-on-invalid-dep=yes)
    cmd+=(scripts/run_relay.sbatch "$@")
    echo "${cmd[*]}" >&2
    if [ "${DRY_RUN:-0}" = 1 ]; then echo "$name"; else "${cmd[@]}"; fi
}
runs() { grep -o "p007_$1_[a-z]*_perm[0-9]" "$CONFIG"; }
join() { local IFS=:; echo "$*"; }

PILOT=()
for p in 0 1 2; do
    PILOT+=("$(submit "p007_pilot_$p" 02:00:00 "" run "p007_pilot_strategyqa_perm$p" "p007_pilot_boolq_perm$p")")
done
GATE="$(submit p007_gate 00:20:00 "afterok:$(join "${PILOT[@]}")" analyze pilot --gate)"
for g in main small alt int8; do
    IDS=()
    for r in $(runs "$g"); do
        first="$(submit "$r" 10:00:00 "afterok:$GATE" run "$r")"
        # (after the gate too) resumes the run if the first job failed or hit its time limit; exits at once if it is done
        IDS+=("$(submit "${r}_cont" 10:00:00 "afterok:$GATE,afterany:$first" run "$r")")
    done
    submit "p007_analyze_$g" 00:20:00 "afterok:$(join "${IDS[@]}")" analyze "$g" >/dev/null
done
