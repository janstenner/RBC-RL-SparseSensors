#!/usr/bin/env bash
# Queue scheduler of the extended test set. Normally started by launch_tmux.sh
# inside its own tmux session.
#
#   run_queue.sh STAGE PARALLEL OPENBLAS_THREADS OMP_THREADS PROJECT_ROOT OUTPUT_ROOT "GROUPS" [RESULT_STAGE]
#
# STAGE bases: writes the seed plan, then generates the 3 x 8 new test basis
#              states (worker sessions "etsb_<ra>_<index>").
# STAGE tests: runs every job of results/jobs.tsv whose group is in GROUPS
#              (worker sessions "etst_<job id>"); GROUPS "all" selects all.
# RESULT_STAGE (tests only, default empty = main stage in results/): a named
# stage such as seed_replicates reads results/<stage>/jobs.tsv, keeps its queue in
# results/<stage>/queue and names its workers "etsr_<job id>".
# At most PARALLEL worker sessions run at once (counted over all "etsb_"/"etst_"/
# "etsr_" sessions). A job is skipped when its done marker exists or its session is
# already running, so relaunching retries exactly the failed or interrupted
# jobs; their completed episodes are kept.
set -uo pipefail

stage="$1"
parallel="$2"
openblas_threads="$3"
omp_threads="$4"
project_root="$5"
output_root="$6"
groups="${7:-all}"
result_stage="${8:-}"
results_dir="${output_root}/results${result_stage:+/${result_stage}}"

poll_seconds="${ETS_QUEUE_POLL_SECONDS:-30}"
stagger_seconds="${ETS_QUEUE_STAGGER_SECONDS:-10}"
state_dir="${results_dir}/queue"
log_dir="${state_dir}/logs"
done_dir="${state_dir}/done"
mkdir -p "$log_dir" "$done_dir"
script_dir="Extended_Test_Set"

timestamp() { date '+%Y-%m-%d %H:%M:%S'; }
running_workers() {
    tmux list-sessions -F '#S' 2>/dev/null | grep -cE '^ets[btr]_' || true
}

jobs=()
case "$stage" in
    bases)
        session_prefix="etsb"
        echo "[$(timestamp)] Writing or verifying the seed plan."
        (cd "$project_root" && julia --project=. "${script_dir}/generate_test_bases.jl" --plan --output-root "$output_root") ||
            { echo "[$(timestamp)] ERROR: seed plan failed." >&2; exit 1; }
        for ra in ra1e4 ra5e4 ra1e5; do
            for index in 1 2 3 4 5 6 7 8; do
                jobs+=("base_${ra}_${index}")
            done
        done
        ;;
    tests)
        session_prefix="etst"
        [[ -n "$result_stage" ]] && session_prefix="etsr"
        jobs_file="${results_dir}/jobs.tsv"
        [[ -f "$jobs_file" ]] || { echo "Job list $jobs_file is missing; run prepare_manifest.jl." >&2; exit 1; }
        while IFS=$'\t' read -r job_id group _; do
            [[ "$job_id" == "job_id" ]] && continue
            if [[ "$groups" == "all" || " $groups " == *" $group "* ]]; then
                jobs+=("$job_id")
            fi
        done < "$jobs_file"
        ;;
    *) echo "Unknown stage $stage" >&2; exit 2 ;;
esac

echo "[$(timestamp)] Queue (${stage}): ${#jobs[@]} jobs, groups='${groups}', parallel=${parallel}, OPENBLAS_NUM_THREADS=${openblas_threads}, OMP_NUM_THREADS=${omp_threads}"

started=0
skipped=0
for job in "${jobs[@]}"; do
    session="${session_prefix}_${job}"
    done_file="${done_dir}/${job}.done"
    log_file="${log_dir}/${job}.log"
    if [[ -f "$done_file" ]]; then
        skipped=$((skipped + 1))
        continue
    fi
    if tmux has-session -t "=${session}" 2>/dev/null; then
        echo "[$(timestamp)] skip ${job}: session already running"
        skipped=$((skipped + 1))
        continue
    fi
    while (( $(running_workers) >= parallel )); do
        sleep "$poll_seconds"
    done
    if [[ "$stage" == "bases" ]]; then
        IFS=_ read -r _ ra index <<< "$job"
        printf -v worker_command 'cd %q && export OPENBLAS_NUM_THREADS=%q OMP_NUM_THREADS=%q && julia --project=. %q --ra %q --index %q --output-root %q --done-file %q >> %q 2>&1' \
            "$project_root" "$openblas_threads" "$omp_threads" "${script_dir}/generate_test_bases.jl" "$ra" "$index" "$output_root" "$done_file" "$log_file"
    else
        printf -v worker_command 'cd %q && export OPENBLAS_NUM_THREADS=%q OMP_NUM_THREADS=%q && julia --project=. %q --job %q --output-root %q --stage %q --done-file %q >> %q 2>&1' \
            "$project_root" "$openblas_threads" "$omp_threads" "${script_dir}/run_job.jl" "$job" "$output_root" "${result_stage}" "$done_file" "$log_file"
    fi
    echo "[$(timestamp)] start ${job} ($(( started + skipped + 1 ))/${#jobs[@]}, running before start: $(running_workers))" | tee -a "$log_file"
    if ! tmux new-session -d -s "$session" "$worker_command"; then
        echo "[$(timestamp)] ERROR: could not start tmux session ${session}" | tee -a "$log_file"
        continue
    fi
    started=$((started + 1))
    sleep "$stagger_seconds"
done

echo "[$(timestamp)] All ${stage} jobs started or skipped (started=${started}, skipped=${skipped}). Waiting for running workers."
while tmux list-sessions -F '#S' 2>/dev/null | grep -q "^${session_prefix}_"; do
    sleep "$poll_seconds"
done

completed=0
for job in "${jobs[@]}"; do
    [[ -f "${done_dir}/${job}.done" ]] && completed=$((completed + 1))
done
echo "[$(timestamp)] Finished ${stage}. Done markers: ${completed}/${#jobs[@]}."
if (( completed < ${#jobs[@]} )); then
    echo "Jobs without done marker failed or were interrupted; see ${log_dir}. Relaunching retries exactly those jobs."
    exit 1
fi
