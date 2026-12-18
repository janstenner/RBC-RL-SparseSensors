#!/usr/bin/env bash
# Starts the extended Varying-IC test set in one detached tmux session
# "ets_scheduler":
#   1. bases  seed plan + 3 x 8 new test basis states (spin-up to t = 300)
#   2.        prepare_manifest.jl: controller registry and job list
#   3. tests  every controller on its 40 test episodes, at most --parallel at once
#
#   bash Extended_Test_Set/launch_tmux.sh                         # all stages
#   bash Extended_Test_Set/launch_tmux.sh --dry-run               # plan + check of all selections/checkpoints
#   bash Extended_Test_Set/launch_tmux.sh --stage tests --groups "baselines sparsity"
#
# Relaunching skips everything with a done marker (results/queue/done), so an
# interrupted run continues where it stopped; finished episodes of interrupted
# jobs are reused. Afterwards: julia --project=. Extended_Test_Set/summarize.jl
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd "${script_dir}/.." && pwd)"

stage="all"
parallel=20
openblas_threads=3
omp_threads=1
groups="all"
output_root="${script_dir}"
prepare=true
strict=true
dry_run=false
scheduler_session="ets_scheduler"
known_groups="baselines sparsity go_sensitivity dense_apprentice higher_ra noise single_group"

usage() {
    cat <<USAGE
Usage: bash Extended_Test_Set/launch_tmux.sh [options]
  --stage all|bases|tests    default: ${stage} (all = bases, manifest, tests)
  --parallel N               concurrent worker sessions, default: ${parallel}
  --openblas-threads N       default: ${openblas_threads}
  --omp-threads N            default: ${omp_threads}
  --groups "G ..."           test groups to run, default: all
                             (${known_groups})
  --no-prepare               tests stage: reuse the existing results/manifest.jld2
  --allow-missing            start the tests even if prepare_manifest.jl reports missing
                             selections or checkpoints (default: stop before the tests)
  --output-root PATH         default: ${output_root}
  --dry-run                  print the plan and run prepare_manifest.jl --preview, which
                             resolves every selection and checks every checkpoint (SHA-256);
                             nothing is written or started
USAGE
}

while (($# > 0)); do
    case "$1" in
        --stage) stage="$2"; shift 2 ;;
        --parallel) parallel="$2"; shift 2 ;;
        --openblas-threads) openblas_threads="$2"; shift 2 ;;
        --omp-threads) omp_threads="$2"; shift 2 ;;
        --groups) groups="$2"; shift 2 ;;
        --no-prepare) prepare=false; shift ;;
        --allow-missing) strict=false; shift ;;
        --output-root) output_root="$2"; shift 2 ;;
        --dry-run) dry_run=true; shift ;;
        --help|-h) usage; exit 0 ;;
        *) echo "Unknown option $1" >&2; usage >&2; exit 2 ;;
    esac
done

case "$stage" in all|bases|tests) ;; *) echo "Invalid stage $stage" >&2; exit 2 ;; esac
for value in "$parallel" "$openblas_threads" "$omp_threads"; do
    [[ "$value" =~ ^[1-9][0-9]*$ ]] || { echo "Expected a positive integer, got '$value'." >&2; exit 2; }
done
if [[ "$groups" != "all" ]]; then
    for group in $groups; do
        [[ " $known_groups " == *" $group "* ]] || { echo "Unknown group $group" >&2; exit 2; }
    done
fi
[[ "$dry_run" == true ]] || mkdir -p "${output_root}/results/queue/done"
[[ -d "$output_root" ]] && output_root="$(cd "$output_root" && pwd)"
done_dir="${output_root}/results/queue/done"
jobs_file="${output_root}/results/jobs.tsv"

echo "Extended Varying-IC test set (output: ${output_root})"
echo "  stage=${stage} parallel=${parallel} OPENBLAS_NUM_THREADS=${openblas_threads} OMP_NUM_THREADS=${omp_threads} groups='${groups}'"
echo "  bases: $(find "$done_dir" -name 'base_*.done' 2>/dev/null | wc -l)/24 done"
if [[ -f "$jobs_file" ]]; then
    total=$(($(wc -l < "$jobs_file") - 1))
    complete=$( (find "$done_dir" -name '*.done' ! -name 'base_*' 2>/dev/null || true) | wc -l)
    echo "  tests: ${complete}/${total} jobs done (40 episodes each; current ${jobs_file})"
    awk -F'\t' 'NR > 1 {count[$2 " " $3]++} END {for (key in count) printf "    %-24s %4d jobs\n", key, count[key]}' "$jobs_file" | sort
else
    echo "  tests: job list not yet prepared (prepare_manifest.jl runs before the tests stage)"
fi

if [[ "$dry_run" == true ]]; then
    echo
    echo "Checking all selections and checkpoints (prepare_manifest.jl --preview) ..."
    (cd "$project_root" && julia --project=. "${script_dir}/prepare_manifest.jl" --preview --output-root "$output_root") ||
        { echo "Preview failed." >&2; exit 1; }
    echo "Dry run: nothing started."
    exit 0
fi

command -v tmux >/dev/null || { echo "tmux is not installed." >&2; exit 1; }
if tmux has-session -t "=${scheduler_session}" 2>/dev/null; then
    echo "Scheduler session ${scheduler_session} is already running." >&2
    exit 1
fi

stamp=$(date '+%Y%m%dT%H%M%S')
log="${output_root}/results/queue/logs/scheduler_${stamp}.log"
mkdir -p "$(dirname "$log")"
queue() {  # queue STAGE
    printf 'bash %q %q %q %q %q %q %q %q' "${script_dir}/run_queue.sh" "$1" "$parallel" "$openblas_threads" \
        "$omp_threads" "$project_root" "$output_root" "$groups"
}
# With --strict (default) a missing selection or checkpoint stops the run before the tests.
printf -v prepare_command 'cd %q && julia --project=. %q --output-root %q %s' \
    "$project_root" "${script_dir}/prepare_manifest.jl" "$output_root" "$([[ "$strict" == true ]] && echo --strict)"

steps=()
[[ "$stage" == "all" || "$stage" == "bases" ]] && steps+=("$(queue bases)")
if [[ "$stage" == "all" || "$stage" == "tests" ]]; then
    if [[ "$prepare" == true || ! -f "${output_root}/results/manifest.jld2" ]]; then
        steps+=("$prepare_command")
    fi
    steps+=("$(queue tests)")
fi
# Each step runs only if the previous one succeeded (all bases done, manifest written).
scheduler_command="{ $(printf '%s && ' "${steps[@]}") echo \"[\$(date '+%Y-%m-%d %H:%M:%S')] All stages finished.\"; } 2>&1 | tee -a $(printf '%q' "$log")"
tmux new-session -d -s "$scheduler_session" "$scheduler_command"
echo "Started. Follow with: tmux attach -t ${scheduler_session}   (log: ${log})"
