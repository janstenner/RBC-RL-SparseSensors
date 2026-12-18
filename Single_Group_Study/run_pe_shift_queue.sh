#!/usr/bin/env bash
# Scheduler of the PE-shift scan. Normally started by launch_pe_shift_tmux.sh
# inside its own tmux session.
#
# Every group has two jobs: training (train_fixed_mask.jl --pe-channel, worker
# sessions "rmpeq_<channel>_sc<index>") and, once its training done marker
# exists, the extended closed-loop test (test_pe_shift_extended.jl, workers
# "rmpet_<channel>_sc<index>"). Both kinds share the PARALLEL limit, counted over
# all "rmpeq_"/"rmpet_" sessions. Tests of finished trainings are started
# first. A job is skipped when its done marker exists or its session is running.
# A job whose worker ends without a done marker is not retried in the same run;
# relaunching retries exactly those jobs. With RUN_TESTS=false only training runs.
set -uo pipefail

channel="$1"
groups="$2"
parallel="$3"
updates="$4"
replicate="$5"
openblas_threads="$6"
omp_threads="$7"
project_root="$8"
state_dir="$9"
run_tests="${10:-true}"

poll_seconds="${RM_QUEUE_POLL_SECONDS:-30}"
stagger_seconds="${RM_QUEUE_STAGGER_SECONDS:-15}"
log_dir="${state_dir}/logs"
done_dir="${state_dir}/done"
mkdir -p "$log_dir" "$done_dir"
replicate_tag="r$(printf '%02d' "$replicate")"

running_workers() {
    tmux list-sessions -F '#S' 2>/dev/null | grep -c '^rmpe[qt]_' || true
}
timestamp() { date '+%Y-%m-%d %H:%M:%S'; }

declare -A attempted=()
group_list=($groups)
echo "[$(timestamp)] PE-shift queue: channel=${channel}, ${#group_list[@]} groups, parallel=${parallel}, updates=${updates}, replicate=${replicate}, tests=${run_tests}, OPENBLAS_NUM_THREADS=${openblas_threads}, OMP_NUM_THREADS=${omp_threads}"

start_job() {  # start_job MODE INDEX
    local mode="$1" index="$2" tag session done_file log_file worker_command
    tag=$(printf '%s_sc%03d_%s' "$channel" "$index" "$replicate_tag")
    [[ "$mode" == "train" ]] && session="rmpeq_${tag}" || session="rmpet_${tag}"
    done_file="${done_dir}/${mode}_${tag}.done"
    log_file="${log_dir}/${mode}_${tag}.log"
    if [[ "$mode" == "train" ]]; then
        printf -v worker_command 'cd %q && export OPENBLAS_NUM_THREADS=%q OMP_NUM_THREADS=%q && julia --project=. Single_Group_Study/train_fixed_mask.jl --protocol varying --architecture ippo --grouping sc --group %q --replicate %q --max-updates %q --pe-channel %q --done-file %q >> %q 2>&1' \
            "$project_root" "$openblas_threads" "$omp_threads" "$index" "$replicate" "$updates" "$channel" "$done_file" "$log_file"
    else
        printf -v worker_command 'cd %q && export OPENBLAS_NUM_THREADS=%q OMP_NUM_THREADS=%q && julia --project=. Single_Group_Study/test_pe_shift_extended.jl --architecture ippo --grouping sc --group %q --replicate %q --pe-channel %q --done-file %q >> %q 2>&1' \
            "$project_root" "$openblas_threads" "$omp_threads" "$index" "$replicate" "$channel" "$done_file" "$log_file"
    fi
    echo "[$(timestamp)] start ${mode} ${tag} (running before start: $(running_workers))" | tee -a "$log_file"
    if ! tmux new-session -d -s "$session" "$worker_command"; then
        echo "[$(timestamp)] ERROR: could not start tmux session ${session}" | tee -a "$log_file"
    fi
    attempted["${mode}_${index}"]=1
    sleep "$stagger_seconds"
}

while true; do
    open=0
    for mode in test train; do
        [[ "$mode" == "test" && "$run_tests" != true ]] && continue
        for index in "${group_list[@]}"; do
            tag=$(printf '%s_sc%03d_%s' "$channel" "$index" "$replicate_tag")
            [[ -f "${done_dir}/${mode}_${tag}.done" ]] && continue
            if [[ "$mode" == "test" && ! -f "${done_dir}/train_${tag}.done" ]]; then
                # Waits for its training unless that already failed in this run.
                [[ -n "${attempted[train_${index}]:-}" ]] && ! tmux has-session -t "=rmpeq_${tag}" 2>/dev/null || open=$((open + 1))
                continue
            fi
            session=$([[ "$mode" == "train" ]] && echo "rmpeq_${tag}" || echo "rmpet_${tag}")
            if tmux has-session -t "=${session}" 2>/dev/null; then
                open=$((open + 1))
                continue
            fi
            [[ -n "${attempted[${mode}_${index}]:-}" ]] && continue      # failed in this run
            open=$((open + 1))
            if (( $(running_workers) < parallel )); then
                start_job "$mode" "$index"
            fi
        done
    done
    (( open == 0 )) && break
    sleep "$poll_seconds"
done

trained=$(find "$done_dir" -name "train_${channel}_sc*_${replicate_tag}.done" | wc -l)
tested=$(find "$done_dir" -name "test_${channel}_sc*_${replicate_tag}.done" | wc -l)
echo "[$(timestamp)] Finished. Training done markers: ${trained}/${#group_list[@]}, test done markers: ${tested}/${#group_list[@]}."
if (( trained < ${#group_list[@]} )) || { [[ "$run_tests" == true ]] && (( tested < ${#group_list[@]} )); }; then
    echo "Jobs without done marker failed or were interrupted; see ${log_dir}. Relaunching retries exactly those jobs."
fi
