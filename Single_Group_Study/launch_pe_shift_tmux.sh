#!/usr/bin/env bash
# Starts the PE-shift scan: the dense IPPO-style
# apprentice of the Varying-IC Ra=1e4 scan, trained on single SC groups of one
# channel with the positional encoding moved from temperature to that channel.
# One detached tmux session "rmpe_scheduler_<channel>" runs run_pe_shift_queue.sh,
# which trains every group (workers "rmpeq_...") and tests each trained group on
# the 40 episodes of the extended test set (workers "rmpet_...") in one run.
#
#   bash Single_Group_Study/launch_pe_shift_tmux.sh --dry-run     # plan, local checks, nothing started
#   bash Single_Group_Study/launch_pe_shift_tmux.sh               # train + test, channel w
#   bash Single_Group_Study/launch_pe_shift_tmux.sh --pe-channel u
#
# The default channel w is that of the single group of the Varying-IC sparsity GR-SC
# selection at Ra=1e4 (SC group 23: row 2, offset -1, vertical velocity); the
# dry run prints this selection. Setup as in the dense scan: same corpus,
# replicate-1 seeds, 100,000 updates, no regularizer, validation every 25
# updates, best-validation model for the test.
#
# Everything (runs, queue logs, done markers) lives in
# results/varying_ippo_pe_<channel>/; existing result folders are not touched.
# Relaunching skips jobs with a done marker and retries failed ones.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd "${script_dir}/.." && pwd)"

channel="w"
parallel=20
updates=100000
replicate=1
openblas_threads=3
omp_threads=1
groups=""
run_tests=true
dry_run=false

usage() {
    cat <<USAGE
Usage: bash Single_Group_Study/launch_pe_shift_tmux.sh [options]
  --pe-channel T|w|u      channel that carries the positional encoding, default: ${channel}
  --parallel N            concurrent workers (training and tests together), default: ${parallel}
  --updates N             exact updates per group, default: ${updates}
  --replicate 1|2|3       seed replicate of the dense scan, default: ${replicate}
  --openblas-threads N    default: ${openblas_threads}
  --omp-threads N         default: ${omp_threads}
  --groups "I ..."        SC group indices, default: all 32 groups of the channel
  --no-test               train only
  --dry-run               print the plan and the GR-SC selection, start nothing
USAGE
}

while (($# > 0)); do
    case "$1" in
        --pe-channel) channel="$2"; shift 2 ;;
        --parallel) parallel="$2"; shift 2 ;;
        --updates) updates="$2"; shift 2 ;;
        --replicate) replicate="$2"; shift 2 ;;
        --openblas-threads) openblas_threads="$2"; shift 2 ;;
        --omp-threads) omp_threads="$2"; shift 2 ;;
        --groups) groups="$2"; shift 2 ;;
        --no-test) run_tests=false; shift ;;
        --dry-run) dry_run=true; shift ;;
        --help|-h) usage; exit 0 ;;
        *) echo "Unknown option $1" >&2; usage >&2; exit 2 ;;
    esac
done

case "$channel" in
    T|t) channel="T"; first=1 ;;
    w) first=2 ;;
    u) first=3 ;;
    *) echo "Invalid PE channel $channel (T, w, or u)." >&2; exit 2 ;;
esac
channel_groups=$(seq "$first" 3 96 | tr '\n' ' ')
groups="${groups:-$channel_groups}"
for value in "$parallel" "$updates" "$replicate" "$openblas_threads" "$omp_threads"; do
    [[ "$value" =~ ^[1-9][0-9]*$ ]] || { echo "Expected a positive integer, got '$value'." >&2; exit 2; }
done
for index in $groups; do
    [[ " $channel_groups " == *" $index "* ]] || { echo "SC group $index does not belong to channel $channel." >&2; exit 2; }
done

scan="varying_ippo_pe_${channel}"
results_dir="${script_dir}/results/${scan}"
state_dir="${results_dir}/queue"
scheduler_session="rmpe_scheduler_${channel}"
replicate_tag="r$(printf '%02d' "$replicate")"
count_done() { (find "${state_dir}/done" -name "$1_${channel}_sc*_${replicate_tag}.done" 2>/dev/null || true) | wc -l; }
n_groups=$(wc -w <<< "$groups")

echo "PE-shift scan: positional encoding on channel ${channel}, dense IPPO-style apprentice, Varying IC, Ra=1e4"
echo "  ${n_groups} SC groups, ${updates} updates each, replicate ${replicate}, parallel=${parallel}," \
     "OPENBLAS_NUM_THREADS=${openblas_threads} OMP_NUM_THREADS=${omp_threads}"
echo "  training done: $(count_done train)/${n_groups}   (workers rmpeq_${channel}_sc<index>_${replicate_tag})"
if [[ "$run_tests" == true ]]; then
    echo "  extended tests (40 episodes) done: $(count_done test)/${n_groups}   (workers rmpet_${channel}_sc<index>_${replicate_tag}; each starts when its training is done)"
else
    echo "  no tests"
fi
echo "  results, logs, done markers: ${results_dir}"
echo "  scheduler session: ${scheduler_session}"

if [[ "$dry_run" == true ]]; then
    echo "Checking the GR-SC selection and the extended test set ..."
    (cd "$project_root" && julia --project=. -e '
        include("Single_Group_Study/SingleGroupStudy.jl"); using .SingleGroupStudy
        include("Extended_Test_Set/ExtendedTestSet.jl"); import .ExtendedTestSet as ETS
        s = selected_candidate(:varying, "gr-sc")
        for g in s.groups
            c = group_coordinates(:sc, g)
            println("  Varying-IC sparsity GR-SC selection: SC group $g (row $(c.row), phase $(c.phase)) -> channel $(PE_CHANNEL_CODES[c.channel]) ($(CHANNEL_NAMES[c.channel]))")
        end
        root = ETS.output_root(nothing)
        manifest = ETS.load_manifest(root)
        println("  extended test set: $(length(manifest["cases"][:ra1e4])) Ra=1e4 cases in $(ETS.manifest_path(root))")
        expert = ETS.job_result_path(root, "ra1e4-expert")
        println("  expert result for the comparison: ", isfile(expert) ? "present" : "missing ($expert)")
        missing_old = [g for g in parse.(Int, split(ARGS[1])) for tag in ("rm", "rmippo")
                       if !isfile(ETS.job_result_path(root, "ra1e4-$(tag)-sc$(lpad(g, 3, "0"))"))]
        println("  earlier MAT/dense scan results of these groups on 40 episodes: ",
                isempty(missing_old) ? "all present" : "missing for groups $(unique(missing_old))")
    ' "$groups") 2>&1 | grep -v "Activating"
    echo "Dry run: nothing started."
    exit 0
fi

command -v tmux >/dev/null || { echo "tmux is not installed." >&2; exit 1; }
if tmux has-session -t "=${scheduler_session}" 2>/dev/null; then
    echo "Scheduler session ${scheduler_session} is already running." >&2
    exit 1
fi
mkdir -p "${state_dir}/logs"
log="${state_dir}/logs/scheduler_$(date '+%Y%m%dT%H%M%S').log"
printf -v scheduler_command 'bash %q %q %q %q %q %q %q %q %q %q %q 2>&1 | tee -a %q' \
    "${script_dir}/run_pe_shift_queue.sh" "$channel" "$groups" "$parallel" "$updates" "$replicate" \
    "$openblas_threads" "$omp_threads" "$project_root" "$state_dir" "$run_tests" "$log"
tmux new-session -d -s "$scheduler_session" "$scheduler_command"
echo "Started. Follow with: tmux attach -t ${scheduler_session}   (log: ${log})"
echo "Afterwards: julia --project=. Single_Group_Study/summarize_pe_shift.jl --pe-channel ${channel}"
