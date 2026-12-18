#!/usr/bin/env bash
# Starts the fixed-mask scan: one detached tmux session "rm_scheduler" runs
# run_queue.sh, which keeps up to --parallel worker sessions ("rmq_...") alive
# and starts the next GC/SC mask whenever a worker finishes. When all training
# jobs have finished, the same session runs the closed-loop tests of the
# trained masks (test queue, "rmt_..." workers), so one command does both.
#
#   bash Single_Group_Study/launch_tmux.sh                              # Varying Ra=1e4: train, then test
#   bash Single_Group_Study/launch_tmux.sh --protocol "ra5e4 ra1e5"     # both Higher-Ra settings in one queue
#   bash Single_Group_Study/launch_tmux.sh --architecture ippo          # dense IPPO-style apprentice, Ra=1e4
#   bash Single_Group_Study/launch_tmux.sh --dry-run                    # print the plan only
#   bash Single_Group_Study/launch_tmux.sh --no-test                    # training only
#   bash Single_Group_Study/launch_tmux.sh --test                       # tests only (session "rm_test_scheduler")
#
# Every training job trains one single-group mask for exactly --updates
# updates (no target MSE, no early stopping). Relaunching skips jobs with a
# done marker, so failed or interrupted jobs are retried; this holds for both
# phases. With several protocols the jobs are queued one protocol after the
# other. Tests run eight held-out test episodes per mask with the
# best-validation model and keep their logs and done markers in
# results/queue_test. Fixed IC has no closed-loop test and is skipped there.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd "${script_dir}/.." && pwd)"

protocols="varying"
parallel=15
test_parallel=""
updates=100000
replicate=1
openblas_threads=3
omp_threads=1
groupings="gc sc"
scheduler_session="rm_scheduler"
dry_run=false
mode="train"
then_test=true
architecture="mat"

usage() {
    cat <<USAGE
Usage: bash Single_Group_Study/launch_tmux.sh [options]
  --protocol "P ..."         fixed|varying|ra5e4|ra1e5, several separated by spaces, default: ${protocols}
  --parallel N               concurrent workers, default: ${parallel}
  --test-parallel N          concurrent test workers, default: same as --parallel
  --updates N                exact updates per mask, default: ${updates}
  --replicate 1|2|3          seed replicate of the regularized study, default: ${replicate}
  --openblas-threads N       default: ${openblas_threads}
  --omp-threads N            default: ${omp_threads}
  --groupings "gc sc"        default: "${groupings}"
  --architecture mat|ippo    apprentice: MAT or parameter-matched dense IPPO-style network, default: ${architecture}
  --no-test                  train only, do not start the tests afterwards
  --test                     run only the closed-loop tests of already trained masks
  --dry-run                  print the plan without starting anything
USAGE
}

while (($# > 0)); do
    case "$1" in
        --protocol|--protocols) protocols="$2"; shift 2 ;;
        --parallel) parallel="$2"; shift 2 ;;
        --test-parallel) test_parallel="$2"; shift 2 ;;
        --updates) updates="$2"; shift 2 ;;
        --replicate) replicate="$2"; shift 2 ;;
        --openblas-threads) openblas_threads="$2"; shift 2 ;;
        --omp-threads) omp_threads="$2"; shift 2 ;;
        --groupings) groupings="$2"; shift 2 ;;
        --architecture) architecture="$2"; shift 2 ;;
        --no-test) then_test=false; shift ;;
        --test) mode="test"; shift ;;
        --dry-run) dry_run=true; shift ;;
        --help|-h) usage; exit 0 ;;
        *) echo "Unknown option $1" >&2; usage >&2; exit 2 ;;
    esac
done
test_parallel="${test_parallel:-$parallel}"

[[ -n "${protocols// /}" ]] || { echo "No protocol given." >&2; exit 2; }
case "$architecture" in
    mat) architecture_suffix="" ;;
    ippo) architecture_suffix="_ippo" ;;
    *) echo "Invalid architecture $architecture (mat or ippo)." >&2; exit 2 ;;
esac
test_protocols=""
for protocol in $protocols; do
    case "$protocol" in
        fixed|varying|ra5e4|ra1e5) ;;
        *) echo "Invalid protocol $protocol" >&2; exit 2 ;;
    esac
    if [[ "$protocol" == "fixed" ]]; then
        [[ "$mode" == "test" ]] && { echo "Closed-loop tests exist for varying, ra5e4, and ra1e5 only." >&2; exit 2; }
    else
        test_protocols="${test_protocols:+$test_protocols }$protocol"
    fi
done
for value in "$parallel" "$test_parallel" "$updates" "$replicate" "$openblas_threads" "$omp_threads"; do
    [[ "$value" =~ ^[1-9][0-9]*$ ]] || { echo "Expected a positive integer, got '$value'." >&2; exit 2; }
done
for grouping in $groupings; do
    [[ "$grouping" == "gc" || "$grouping" == "sc" ]] || { echo "Invalid grouping $grouping" >&2; exit 2; }
done
[[ "$mode" == "test" ]] && then_test=false
[[ -z "$test_protocols" ]] && then_test=false

train_state_dir="${script_dir}/results/queue"
test_state_dir="${script_dir}/results/queue_test"
if [[ "$mode" == "test" ]]; then
    scheduler_session="rm_test_scheduler"
fi
masks_per_protocol=0
for grouping in $groupings; do
    [[ "$grouping" == "gc" ]] && masks_per_protocol=$((masks_per_protocol + 32)) || masks_per_protocol=$((masks_per_protocol + 96))
done
replicate_tag="r$(printf '%02d' "$replicate")"

complete_count() {  # complete_count STATE_DIR PROTOCOLS
    local total=0 protocol count
    for protocol in $2; do
        count=$(find "$1/done" -name "${protocol}${architecture_suffix}_[gs]c[0-9]*_${replicate_tag}.done" 2>/dev/null | wc -l)
        total=$((total + count))
    done
    echo "$total"
}

echo "Fixed-mask scan"
echo "  protocols='${protocols}' architecture=${architecture} groupings='${groupings}' replicate=${replicate}"
echo "  OPENBLAS_NUM_THREADS=${openblas_threads} OMP_NUM_THREADS=${omp_threads}; scheduler session: ${scheduler_session}"
if [[ "$mode" == "train" ]]; then
    echo "  1. training: $((masks_per_protocol * $(wc -w <<< "$protocols"))) masks, ${updates} updates each, parallel=${parallel}," \
         "already complete: $(complete_count "$train_state_dir" "$protocols")  (workers rmq_<protocol>${architecture_suffix}_<grouping><index>_${replicate_tag}, ${train_state_dir})"
fi
if [[ "$mode" == "test" || "$then_test" == true ]]; then
    step=$([[ "$mode" == "test" ]] && echo 1 || echo 2)
    echo "  ${step}. closed-loop tests: $((masks_per_protocol * $(wc -w <<< "$test_protocols"))) masks of '${test_protocols}', 8 episodes each, parallel=${test_parallel}," \
         "already complete: $(complete_count "$test_state_dir" "$test_protocols")  (workers rmt_..., ${test_state_dir})"
    [[ "$mode" == "train" ]] && echo "     starts automatically once every training worker has finished"
elif [[ "$mode" == "train" ]]; then
    echo "  no closed-loop tests afterwards"
fi

if [[ "$dry_run" == true ]]; then
    echo "Dry run: nothing started."
    exit 0
fi

command -v tmux >/dev/null || { echo "tmux is not installed." >&2; exit 1; }
if tmux has-session -t "=${scheduler_session}" 2>/dev/null; then
    echo "Scheduler session ${scheduler_session} is already running." >&2
    exit 1
fi

stamp=$(date '+%Y%m%dT%H%M%S')
queue_command() {  # queue_command MODE PROTOCOLS PARALLEL STATE_DIR -> one shell command with its own log
    local log="$4/logs/scheduler_${stamp}.log"
    mkdir -p "$4/logs"
    printf 'bash %q %q %q %q %q %q %q %q %q %q %q %q 2>&1 | tee -a %q' \
        "${script_dir}/run_queue.sh" "$2" "$3" "$updates" "$replicate" \
        "$openblas_threads" "$omp_threads" "$groupings" "$project_root" "$4" "$1" "$architecture" "$log"
}

if [[ "$mode" == "test" ]]; then
    scheduler_command=$(queue_command test "$test_protocols" "$test_parallel" "$test_state_dir")
    logs="${test_state_dir}/logs/scheduler_${stamp}.log"
else
    scheduler_command=$(queue_command train "$protocols" "$parallel" "$train_state_dir")
    logs="${train_state_dir}/logs/scheduler_${stamp}.log"
    if [[ "$then_test" == true ]]; then
        # The test phase starts after the training queue has waited for all its
        # workers. Masks whose training failed have no model; their test fails
        # quickly and gets no done marker.
        scheduler_command="${scheduler_command}; echo; echo \"[\$(date '+%Y-%m-%d %H:%M:%S')] Training phase finished, starting closed-loop tests.\"; $(queue_command test "$test_protocols" "$test_parallel" "$test_state_dir")"
        logs="${logs} and ${test_state_dir}/logs/scheduler_${stamp}.log"
    fi
fi
tmux new-session -d -s "$scheduler_session" "$scheduler_command"
echo "Started. Follow with: tmux attach -t ${scheduler_session}   (logs: ${logs})"
