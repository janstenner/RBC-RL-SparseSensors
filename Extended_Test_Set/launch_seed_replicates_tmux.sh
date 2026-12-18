#!/usr/bin/env bash
# Seed-replicate variability on the extended test set, in its own detached tmux
# session "ets_seed_replicates" (separate from the main launch_tmux.sh):
#   1. select_seed_replicates.jl --strict: selects and freezes one candidate per
#      non-paper seed replicate (validation data only, checkpoint SHA-256) and
#      writes results/seed_replicates/{selections.jld2,manifest.jld2,jobs.tsv}
#   2. tests: every new replicate candidate on the 40 extended test episodes
#      (run_queue.sh with result stage seed_replicates, workers "etsr_<job id>")
#
#   bash Extended_Test_Set/launch_seed_replicates_tmux.sh --dry-run   # selections + missing checkpoints
#   bash Extended_Test_Set/launch_seed_replicates_tmux.sh
#   julia --project=. Extended_Test_Set/summarize_seed_replicates.jl # afterwards
#
# Needs the main stage's new basis states (bases/) and its results/manifest.jld2;
# the paper candidates and the experts are read from the main-stage results,
# which are never modified. Relaunching skips jobs with a done marker
# (results/seed_replicates/queue/done) and resumes interrupted jobs episode by
# episode. The worker limit counts all "etsb_"/"etst_"/"etsr_" sessions, so it is
# shared with a concurrently running main queue.
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd "${script_dir}/.." && pwd)"

result_stage="seed_replicates"
parallel=20
openblas_threads=3
omp_threads=1
groups="all"
output_root="${script_dir}"
select=true
strict=true
dry_run=false
scheduler_session="ets_seed_replicates"
known_groups="sparsity higher_ra dense_apprentice"

usage() {
    cat <<USAGE
Usage: bash Extended_Test_Set/launch_seed_replicates_tmux.sh [options]
  --parallel N               concurrent worker sessions, default: ${parallel}
  --openblas-threads N       default: ${openblas_threads}
  --omp-threads N            default: ${omp_threads}
  --groups "G ..."           test groups to run, default: all (${known_groups})
  --no-select                reuse the existing results/${result_stage}/manifest.jld2
  --allow-missing            start the tests even if checkpoints or evaluation archives are
                             missing (their replicates are skipped; default: stop)
  --output-root PATH         default: ${output_root}
  --dry-run                  run select_seed_replicates.jl --preview: print every replicate
                             selection and list missing checkpoints; nothing is written or started
USAGE
}

while (($# > 0)); do
    case "$1" in
        --parallel) parallel="$2"; shift 2 ;;
        --openblas-threads) openblas_threads="$2"; shift 2 ;;
        --omp-threads) omp_threads="$2"; shift 2 ;;
        --groups) groups="$2"; shift 2 ;;
        --no-select) select=false; shift ;;
        --allow-missing) strict=false; shift ;;
        --output-root) output_root="$2"; shift 2 ;;
        --dry-run) dry_run=true; shift ;;
        --help|-h) usage; exit 0 ;;
        *) echo "Unknown option $1" >&2; usage >&2; exit 2 ;;
    esac
done

for value in "$parallel" "$openblas_threads" "$omp_threads"; do
    [[ "$value" =~ ^[1-9][0-9]*$ ]] || { echo "Expected a positive integer, got '$value'." >&2; exit 2; }
done
if [[ "$groups" != "all" ]]; then
    for group in $groups; do
        [[ " $known_groups " == *" $group "* ]] || { echo "Unknown group $group" >&2; exit 2; }
    done
fi
[[ -d "$output_root" ]] && output_root="$(cd "$output_root" && pwd)"
results_dir="${output_root}/results/${result_stage}"
done_dir="${results_dir}/queue/done"
jobs_file="${results_dir}/jobs.tsv"

echo "Extended test set, seed replicates (output: ${results_dir})"
echo "  parallel=${parallel} OPENBLAS_NUM_THREADS=${openblas_threads} OMP_NUM_THREADS=${omp_threads} groups='${groups}'"
[[ -f "${output_root}/results/manifest.jld2" ]] ||
    { echo "Main-stage manifest ${output_root}/results/manifest.jld2 is missing; run the main stage first." >&2; exit 1; }
if [[ -f "$jobs_file" ]]; then
    total=$(($(wc -l < "$jobs_file") - 1))
    complete=$( (find "$done_dir" -name '*.done' 2>/dev/null || true) | wc -l)
    echo "  tests: ${complete}/${total} jobs done (40 episodes each; current ${jobs_file})"
    awk -F'\t' 'NR > 1 {count[$2 " " $3]++} END {for (key in count) printf "    %-24s %4d jobs\n", key, count[key]}' "$jobs_file" | sort
else
    echo "  tests: job list not yet prepared (select_seed_replicates.jl runs first)"
fi

if [[ "$dry_run" == true ]]; then
    echo
    echo "Selecting the replicate candidates (select_seed_replicates.jl --preview) ..."
    (cd "$project_root" && julia --project=. "${script_dir}/select_seed_replicates.jl" --preview --output-root "$output_root") ||
        { echo "Preview failed." >&2; exit 1; }
    echo "Dry run: nothing started."
    exit 0
fi

command -v tmux >/dev/null || { echo "tmux is not installed." >&2; exit 1; }
if tmux has-session -t "=${scheduler_session}" 2>/dev/null; then
    echo "Scheduler session ${scheduler_session} is already running." >&2
    exit 1
fi

mkdir -p "${results_dir}/queue/logs" "$done_dir"
stamp=$(date '+%Y%m%dT%H%M%S')
log="${results_dir}/queue/logs/scheduler_${stamp}.log"
steps=()
if [[ "$select" == true || ! -f "${results_dir}/manifest.jld2" ]]; then
    printf -v select_command 'cd %q && julia --project=. %q --output-root %q %s' \
        "$project_root" "${script_dir}/select_seed_replicates.jl" "$output_root" "$([[ "$strict" == true ]] && echo --strict)"
    steps+=("$select_command")
fi
printf -v queue_command 'bash %q tests %q %q %q %q %q %q %q' "${script_dir}/run_queue.sh" "$parallel" "$openblas_threads" \
    "$omp_threads" "$project_root" "$output_root" "$groups" "$result_stage"
steps+=("$queue_command")
scheduler_command="{ $(printf '%s && ' "${steps[@]}") echo \"[\$(date '+%Y-%m-%d %H:%M:%S')] Seed-replicate tests finished.\"; } 2>&1 | tee -a $(printf '%q' "$log")"
tmux new-session -d -s "$scheduler_session" "$scheduler_command"
echo "Started. Follow with: tmux attach -t ${scheduler_session}   (log: ${log})"
echo "Afterwards: julia --project=. Extended_Test_Set/summarize_seed_replicates.jl"
