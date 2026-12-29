#!/bin/bash
# Submit every run of P-006 (docs/decisions.md) on the DCE, from the repository root on the login node:
#   bash scripts/launch_p006.sh            # submit
#   DRY_RUN=1 bash scripts/launch_p006.sh  # print the sbatch commands only
# 10 pilot runs first; the evaluation runs wait for all of them (afterany) and use the prompt chosen by the
# pre-registered rule. Each evaluation run gets a continuation job that runs only if the first job fails or hits
# its time limit (afternotok), and resumes the run from its saved steps. At most 4 jobs run at a time (QoS).
set -euo pipefail
mkdir -p logs
PART=(-p gpu_prod_night -C dani)
submit() {  # submit <sbatch args...>; prints the job id
    if [ "${DRY_RUN:-0}" = 1 ]; then echo "sbatch $*" >&2; echo "$RANDOM"; else sbatch --parsable "$@"; fi
}

PILOTS=()
for v in v2 v3a v3b v3c v3d; do
    for ds in strategyqa boolq; do
        PILOTS+=("$(submit "${PART[@]}" -t 03:00:00 -J "pilot_${v}_${ds}" scripts/run_notebook.sbatch \
            "pilot_v3_${v}_${ds}" -p PRESET main_open -p LOAD_IN_4BIT True -p DATASET "$ds" \
            -p QUESTION_SET pilot -p N_QUESTIONS 300 -p PROMPT_VARIANT "$v")")
    done
done
DEP="afterany:$(IFS=:; echo "${PILOTS[*]}")"

COMMON=(-p N_QUESTIONS 0 -p N_ROUNDS 5 -p DECISION_ROUND 2 -p SCHEDULE_SET extended)
eval_run() {  # eval_run <run name> <papermill options...>
    local name="$1"; shift
    local id
    id="$(submit "${PART[@]}" -t 12:00:00 -J "$name" --dependency="$DEP" scripts/run_p006_eval.sbatch \
        "$name" "${COMMON[@]}" "$@")"
    submit "${PART[@]}" -t 12:00:00 -J "${name}_cont" --dependency="afternotok:$id" --kill-on-invalid-dep=yes \
        scripts/run_p006_eval.sbatch "$name" "${COMMON[@]}" "$@" >/dev/null
    echo "$name $id"
}
main_runs() {  # main_runs <perm>
    for ev in none private all; do
        for ds in strategyqa boolq; do
            eval_run "p006_main_open_${ds}_ev-${ev}_perm$1" -p PRESET main_open -p LOAD_IN_4BIT True \
                -p DATASET "$ds" -p EVIDENCE "$ev" -p AGENT_PERM "$1"
        done
    done
}
main_runs 0
for ds in strategyqa boolq; do
    eval_run "p006_main_open_${ds}_ev-none_perm0_median-heldout" -p PRESET main_open -p LOAD_IN_4BIT True \
        -p DATASET "$ds" -p CALIBRATION median -p CALIB_SOURCE heldout
done
main_runs 1
main_runs 2
for perm in 0 1 2; do
    for ev in none private all; do
        for ds in strategyqa boolq; do
            eval_run "p006_small_open_${ds}_ev-${ev}_perm${perm}" -p PRESET small_open -p DATASET "$ds" \
                -p EVIDENCE "$ev" -p AGENT_PERM "$perm"
        done
    done
done
