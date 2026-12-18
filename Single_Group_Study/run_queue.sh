#!/usr/bin/env bash
# Queue scheduler for the fixed-mask scan. Normally started by launch_tmux.sh
# inside its own tmux session.
#
# MODE train runs train_fixed_mask.jl (sessions "rmq_"), MODE test runs the
# closed-loop test test_fixed_mask.jl on the trained masks (sessions "rmt_").
# PROTOCOLS is a space-separated list (for example "ra5e4 ra1e5"); its jobs
# are queued one protocol after the other. ARCHITECTURE (argument 11) is mat
# (default) or ippo; ippo jobs carry the tag "<protocol>_ippo_...". It keeps at most PARALLEL worker
# sessions alive (counted over all "rmq_"/"rmt_" sessions, so two schedulers of
# the same mode share the limit). Whenever a worker session ends, the next job
# of the queue is started, until all jobs have been started. A job is skipped
# when its done marker exists (complete run) or when its tmux session is
# already running.
set -uo pipefail

protocols="$1"
parallel="$2"
updates="$3"
replicate="$4"
openblas_threads="$5"
omp_threads="$6"
groupings="$7"
project_root="$8"
state_dir="$9"
mode="${10:-train}"
architecture="${11:-mat}"
case "$architecture" in
    mat) architecture_suffix="" ;;
    ippo) architecture_suffix="_ippo" ;;
    *) echo "Unknown architecture $architecture" >&2; exit 2 ;;
esac

case "$mode" in
    train) session_prefix="rmq" ;;
    test) session_prefix="rmt" ;;
    *) echo "Unknown mode $mode" >&2; exit 2 ;;
esac
poll_seconds="${RM_QUEUE_POLL_SECONDS:-30}"
stagger_seconds="${RM_QUEUE_STAGGER_SECONDS:-15}"
log_dir="${state_dir}/logs"
done_dir="${state_dir}/done"
mkdir -p "$log_dir" "$done_dir"

group_total() {
    case "$1" in
        gc) echo 32 ;;
        sc) echo 96 ;;
        *) echo "Unknown grouping $1" >&2; exit 2 ;;
    esac
}

running_workers() {
    tmux list-sessions -F '#S' 2>/dev/null | grep -c "^${session_prefix}_" || true
}

timestamp() { date '+%Y-%m-%d %H:%M:%S'; }

jobs=()
for protocol in $protocols; do
    for grouping in $groupings; do
        total=$(group_total "$grouping")
        for index in $(seq 1 "$total"); do
            jobs+=("${protocol}:${grouping}:${index}")
        done
    done
done

echo "[$(timestamp)] Queue (${mode}): ${#jobs[@]} jobs, protocols='${protocols}', architecture=${architecture}, parallel=${parallel}, updates=${updates}, replicate=${replicate}, OPENBLAS_NUM_THREADS=${openblas_threads}, OMP_NUM_THREADS=${omp_threads}"

started=0
skipped=0
for job in "${jobs[@]}"; do
    IFS=: read -r protocol grouping index <<< "$job"
    tag=$(printf '%s%s_%s%03d_r%02d' "$protocol" "$architecture_suffix" "$grouping" "$index" "$replicate")
    session="${session_prefix}_${tag}"
    done_file="${done_dir}/${tag}.done"
    log_file="${log_dir}/${tag}.log"

    if [[ -f "$done_file" ]]; then
        echo "[$(timestamp)] skip ${tag}: complete"
        skipped=$((skipped + 1))
        continue
    fi
    if tmux has-session -t "=${session}" 2>/dev/null; then
        echo "[$(timestamp)] skip ${tag}: session already running"
        skipped=$((skipped + 1))
        continue
    fi

    while (( $(running_workers) >= parallel )); do
        sleep "$poll_seconds"
    done

    if [[ "$mode" == "train" ]]; then
        printf -v worker_command 'cd %q && export OPENBLAS_NUM_THREADS=%q OMP_NUM_THREADS=%q && julia --project=. Single_Group_Study/train_fixed_mask.jl --protocol %q --grouping %q --group %q --replicate %q --max-updates %q --architecture %q --done-file %q >> %q 2>&1' \
            "$project_root" "$openblas_threads" "$omp_threads" "$protocol" "$grouping" "$index" "$replicate" "$updates" "$architecture" "$done_file" "$log_file"
    else
        printf -v worker_command 'cd %q && export OPENBLAS_NUM_THREADS=%q OMP_NUM_THREADS=%q && julia --project=. Single_Group_Study/test_fixed_mask.jl --protocol %q --grouping %q --group %q --replicate %q --architecture %q --done-file %q >> %q 2>&1' \
            "$project_root" "$openblas_threads" "$omp_threads" "$protocol" "$grouping" "$index" "$replicate" "$architecture" "$done_file" "$log_file"
    fi
    echo "[$(timestamp)] start ${tag} ($(( started + skipped + 1 ))/${#jobs[@]}, running before start: $(running_workers))" | tee -a "$log_file"
    if ! tmux new-session -d -s "$session" "$worker_command"; then
        echo "[$(timestamp)] ERROR: could not start tmux session ${session}" | tee -a "$log_file"
        continue
    fi
    started=$((started + 1))
    sleep "$stagger_seconds"
done

echo "[$(timestamp)] All jobs started or skipped (started=${started}, skipped=${skipped}). Waiting for running workers."
while (( $(running_workers) > 0 )); do
    sleep "$poll_seconds"
done

completed=0
for protocol in $protocols; do
    count=$(find "$done_dir" -name "${protocol}${architecture_suffix}_[gs]c[0-9]*_r$(printf '%02d' "$replicate").done" | wc -l)
    echo "[$(timestamp)] ${protocol}${architecture_suffix}: ${count} done markers."
    completed=$((completed + count))
done
echo "[$(timestamp)] Finished. Done markers: ${completed}/${#jobs[@]}."
if (( completed < ${#jobs[@]} )); then
    echo "Jobs without done marker failed or were interrupted; see ${log_dir}. Relaunching retries exactly those jobs."
fi
