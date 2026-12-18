# Summary of the seed-replicate variability on the extended test set.
#
#   julia --project=. Extended_Test_Set/summarize_seed_replicates.jl [--bootstrap 10000]
#
# Reads results/seed_replicates/manifest.jld2 (written by select_seed_replicates.jl),
# the new replicate jobs in results/seed_replicates/jobs/ and, for the paper
# replicates, reused candidates and the experts, the main-stage results in
# results/jobs/. Per replicate candidate it reports the mean state_Nu over the
# 40 extended episodes and the deviation from the expert of the same Ra in
# percent with the 95% interval of the same paired cluster bootstrap as
# summarize.jl (10 basis states as clusters, same seed, so the paper replicate
# reproduces the main summary exactly). Per configuration it adds the mean,
# range and sample standard deviation over the replicates.
#
# Output: results/seed_replicates/summary/{replicates.csv, configurations.csv, summary.md}
using Dates
using JLD2
using Printf
using Random
using StableRNGs
using Statistics

include(joinpath(@__DIR__, "ExtendedTestSet.jl"))
using .ExtendedTestSet

# Reuse the bootstrap of the main summary (its main() only runs as a script).
module MainSummary
include(joinpath(@__DIR__, "summarize.jl"))
end

const SRS_STAGE = "seed_replicates"

function srs_parse_options(arguments)
    values = Dict{String, Any}("output_root" => nothing, "bootstrap" => "10000")
    for index in 1:2:length(arguments)
        key = replace(replace(arguments[index], r"^--" => ""), "-" => "_")
        haskey(values, key) && index < length(arguments) || error("Invalid argument $(arguments[index]).")
        values[key] = arguments[index + 1]
    end
    return (; root = output_root(values["output_root"]), bootstrap = parse(Int, values["bootstrap"]))
end

function load_job(root, job_id, stage, cache)
    isempty(job_id) && return nothing
    return get!(cache, (job_id, stage)) do
        path = job_result_path(root, job_id; stage)
        isfile(path) ? JLD2.load(path) : nothing
    end
end

function replicate_row(item, root, expert, cache, replicates)
    row = Dict{Symbol, Any}(
        :experiment => item[:experiment], :ra => item[:ra], :configuration => item[:configuration],
        :replicate => item[:replicate], :role => item[:role], :status => item[:status],
        :candidate_id => get(item, :candidate_id, ""), :active_inputs => get(item, :active_inputs, missing),
        :active_groups => get(item, :active_groups, missing), :validation_matching => get(item, :validation_matching, missing),
        :regularization_strength => get(item, :regularization_strength, missing), :update => get(item, :update, missing),
        :threshold_id => get(item, :threshold_id, ""), :job_id => get(item, :job_id, ""),
        :result_stage => get(item, :result_stage, ""), :grid => get(item, :grid, "original"),
    )
    result = load_job(root, row[:job_id], row[:result_stage], cache)
    (isnothing(result) || isnothing(expert)) && return row
    result["case_ids"] == expert["case_ids"] || error("Case order of $(row[:job_id]) differs from the expert.")
    values = Float64.(result["mean_state_nusselt"])
    reference = Float64.(expert["mean_state_nusselt"])
    bases = Int.(result["base_seeds"])
    row[:n_episodes] = length(values)
    row[:nu_mean_40] = mean(values)
    row[:expert_mean_40] = mean(reference)
    row[:rel_pct] = 100 * (row[:nu_mean_40] - row[:expert_mean_40]) / row[:expert_mean_40]
    intervals = MainSummary.cluster_bootstrap(MainSummary.by_base(values, bases), MainSummary.by_base(reference, bases),
                                              replicates, StableRNG(MainSummary.BOOTSTRAP_SEED))
    row[:rel_lo], row[:rel_hi] = intervals.rel
    row[:nu_lo], row[:nu_hi] = intervals.mean
    return row
end

function configuration_row(rows)
    first_row = first(rows)
    tested = filter(row -> haskey(row, :rel_pct), rows)
    deltas = Float64[row[:rel_pct] for row in tested]
    nusselt = Float64[row[:nu_mean_40] for row in tested]
    summary = Dict{Symbol, Any}(
        :experiment => first_row[:experiment], :ra => first_row[:ra], :configuration => first_row[:configuration],
        :replicates_tested => length(tested), :replicates_not_reached => count(row -> row[:status] === :not_reached, rows),
    )
    for row in rows
        summary[Symbol("rel_pct_r$(row[:replicate])")] = get(row, :rel_pct, missing)
        summary[Symbol("groups_r$(row[:replicate])")] = get(row, :active_groups, missing)
    end
    isempty(tested) && return summary
    summary[:rel_mean] = mean(deltas)
    summary[:rel_min], summary[:rel_max] = extrema(deltas)
    summary[:rel_range] = summary[:rel_max] - summary[:rel_min]
    summary[:rel_sd] = length(deltas) > 1 ? std(deltas) : missing
    summary[:nu_mean] = mean(nusselt)
    summary[:nu_sd] = length(nusselt) > 1 ? std(nusselt) : missing
    paper = [row[:rel_pct] for row in tested if row[:role] === :paper]
    summary[:paper_rel_pct] = isempty(paper) ? missing : only(paper)
    return summary
end

csv_value(value) = ismissing(value) || (value isa AbstractFloat && isnan(value)) ? "" :
                   value isa AbstractString ? "\"" * replace(value, "\"" => "\"\"") * "\"" : string(value)

function write_csv(path, rows, columns)
    mkpath(dirname(path))
    open(path, "w") do io
        println(io, join(string.(columns), ','))
        for row in rows
            println(io, join((csv_value(get(row, column, missing)) for column in columns), ','))
        end
    end
end

const REPLICATE_COLUMNS = (:experiment, :ra, :configuration, :replicate, :role, :status, :candidate_id, :active_inputs,
                           :active_groups, :validation_matching, :regularization_strength, :update, :threshold_id,
                           :grid, :job_id, :result_stage, :n_episodes, :nu_mean_40, :nu_lo, :nu_hi, :expert_mean_40,
                           :rel_pct, :rel_lo, :rel_hi)
const CONFIGURATION_COLUMNS = (:experiment, :ra, :configuration, :replicates_tested, :replicates_not_reached,
                               :rel_pct_r1, :rel_pct_r2, :rel_pct_r3, :groups_r1, :groups_r2, :groups_r3,
                               :paper_rel_pct, :rel_mean, :rel_min, :rel_max, :rel_range, :rel_sd, :nu_mean, :nu_sd)

fmt(value, digits = 2) = ismissing(value) || (value isa AbstractFloat && isnan(value)) ? "–" : @sprintf("%.*f", digits, value)
signed(value) = ismissing(value) || isnan(value) ? "–" : @sprintf("%+.2f", value)

function markdown(io, replicate_rows, configuration_rows)
    for experiment in unique(row[:experiment] for row in configuration_rows)
        println(io, "## $experiment\n")
        println(io, "| Ra | Configuration | Replicate | Role | Inputs | Groups | Validation MSE | Nu (40) | Δ vs expert % [95% CI] |")
        println(io, "|---|---|---:|---|---:|---:|---:|---:|---:|")
        for row in filter(row -> row[:experiment] == experiment, replicate_rows)
            ci = haskey(row, :rel_lo) ? " [$(signed(row[:rel_lo])), $(signed(row[:rel_hi]))]" : ""
            status = row[:status] === :selected ? "" : " ($(row[:status]))"
            println(io, "| $(row[:ra]) | $(row[:configuration]) | $(row[:replicate]) | $(row[:role])$status | ",
                    "$(coalesce(row[:active_inputs], "–")) | $(coalesce(row[:active_groups], "–")) | ",
                    "$(ismissing(row[:validation_matching]) ? "–" : @sprintf("%.2e", row[:validation_matching])) | ",
                    "$(fmt(get(row, :nu_mean_40, missing), 4)) | $(signed(get(row, :rel_pct, missing)))$ci |")
        end
        println(io)
        println(io, "| Ra | Configuration | Δ r1 % | Δ r2 % | Δ r3 % | Mean Δ % | Range (pp) | SD (pp) | Mean Nu | SD Nu |")
        println(io, "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for row in filter(row -> row[:experiment] == experiment, configuration_rows)
            println(io, "| $(row[:ra]) | $(row[:configuration]) | $(signed(get(row, :rel_pct_r1, missing))) | ",
                    "$(signed(get(row, :rel_pct_r2, missing))) | $(signed(get(row, :rel_pct_r3, missing))) | ",
                    "$(signed(get(row, :rel_mean, missing))) | $(fmt(get(row, :rel_range, missing))) | ",
                    "$(fmt(get(row, :rel_sd, missing))) | $(fmt(get(row, :nu_mean, missing), 4)) | $(fmt(get(row, :nu_sd, missing), 4)) |")
        end
        println(io)
    end
end

function main(arguments = ARGS)
    options = srs_parse_options(arguments)
    manifest = load_manifest(options.root; stage = SRS_STAGE)
    cache = Dict{Any, Any}()
    experts = Dict(ra => load_job(options.root, job_id, "", cache) for (ra, job_id) in manifest["reference_job_ids"])
    selections = manifest["selections"]
    replicate_rows = [replicate_row(item, options.root, experts[item[:ra]], cache, options.bootstrap) for item in selections]
    keys_in_order = unique((row[:experiment], row[:ra], row[:configuration]) for row in replicate_rows)
    configuration_rows = [configuration_row(sort(filter(row -> (row[:experiment], row[:ra], row[:configuration]) == key,
                                                        replicate_rows); by = row -> row[:replicate]))
                          for key in keys_in_order]
    directory = joinpath(results_directory(options.root, SRS_STAGE), "summary")
    write_csv(joinpath(directory, "replicates.csv"), replicate_rows, REPLICATE_COLUMNS)
    write_csv(joinpath(directory, "configurations.csv"), configuration_rows, CONFIGURATION_COLUMNS)
    tested = count(row -> haskey(row, :rel_pct), replicate_rows)
    open(joinpath(directory, "summary.md"), "w") do io
        println(io, "# Extended test set: seed-replicate variability\n")
        println(io, "Generated $(Dates.now()). Replicate candidates with results: $tested / $(length(replicate_rows)). ",
                "Bootstrap: $(options.bootstrap) paired resamples of the 10 basis states per Ra, seed ",
                "$(MainSummary.BOOTSTRAP_SEED) (as in summary.md).\n")
        println(io, "Paper = the paper candidate and its main-stage result; replicate = selected with the paper rule on ",
                "that replicate's validation evaluations only. Δ % = (candidate − expert) / expert over the 40 episodes. ",
                "Range and SD are taken over the replicates with results (SD with n − 1).\n")
        extended = unique(string(row[:ra], " ", row[:configuration]) for row in replicate_rows if row[:grid] == "extended")
        isempty(extended) || println(io, "Selected from the extended strength grid (original plus extension strengths, as ",
                                     "the pooled analysis_extended of the paper): ", join(extended, ", "), ".\n")
        markdown(io, replicate_rows, configuration_rows)
    end
    println("Replicate candidates with results: $tested / $(length(replicate_rows)). Wrote $directory.")
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main()
