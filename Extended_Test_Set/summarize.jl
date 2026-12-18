# Compares the extended-test-set results with the original eight-episode tests.
#
#   julia --project=. Extended_Test_Set/summarize.jl [--bootstrap 10000]
#
# For every study entry of the manifest it reports
#   old_mean_8          mean state_Nu of the original terminal test (8 episodes, from the study's own result file)
#   new_mean_8          the same 8 cases recomputed here, and repro_max_abs (largest per-case difference to the old test)
#   new_mean_40         mean over all 40 extended episodes (10 bases x 2 mirrors x offsets 0/20)
#   expert_mean_40      the reference (the expert of the same Ra; Noise Study: the expert at the same noise level)
#   diff / rel_pct      controller minus reference (absolute and in % of the reference mean)
#   *_lo / *_hi         95% percentile intervals of a paired cluster bootstrap: the 10 basis states are
#                       resampled with replacement, the 4 episodes of a basis state (and, for the Noise Study,
#                       all its noise replicates) form one cluster, and controller and reference are resampled
#                       together.
# Entries whose jobs are incomplete are reported with missing new values.
#
# Output: results/summary/all_entries.csv, results/summary/<study>.csv, results/summary/summary.md
using Dates
using JLD2
using Printf
using Random
using StableRNGs
using Statistics

include(joinpath(@__DIR__, "ExtendedTestSet.jl"))
using .ExtendedTestSet

const BOOTSTRAP_SEED = 20_261_216

function parse_options(arguments)
    values = Dict{String, Any}("output_root" => nothing, "bootstrap" => "10000")
    for index in 1:2:length(arguments)
        key = replace(replace(arguments[index], r"^--" => ""), "-" => "_")
        haskey(values, key) && index < length(arguments) || error("Invalid argument $(arguments[index]).")
        values[key] = arguments[index + 1]
    end
    return (; root = output_root(values["output_root"]), bootstrap = parse(Int, values["bootstrap"]))
end

# --- old eight-episode results -------------------------------------------------

episode_mean(episode) = hasproperty(episode, :mean_state_nusselt) ? Float64(episode.mean_state_nusselt) :
                        mean(Float64.(episode.state_nusselt))

function read_old(source)
    path = relocate(string(source.path))
    isfile(path) || return (mean = NaN, cases = Dict{String, Float64}())
    if source.format in (:baseline, :test_results)
        loaded = JLD2.load(path)
        cases = Dict{String, Float64}(string(episode.case_id) => episode_mean(episode) for episode in loaded["episodes"])
        value = haskey(loaded, "mean_state_nusselt") ? Float64(loaded["mean_state_nusselt"]) : mean(values(cases))
        return (mean = value, cases)
    elseif source.format === :go_csv
        sums = Dict{String, Vector{Float64}}()
        for line in Iterators.drop(eachline(path), 1)
            fields = split(line, ',')
            fields[1] == source.controller || continue
            matched = match(r"^test_b(\d+)_m(\d)_o(\d+)$", fields[3])
            case_id = "base_$(matched[1])_mirror_$(matched[2])_offset_$(matched[3])"
            push!(get!(sums, case_id, Float64[]), parse(Float64, fields[6]))
        end
        cases = Dict(case_id => mean(values) for (case_id, values) in sums)
        return (mean = isempty(cases) ? NaN : mean(values(cases)), cases)
    elseif source.format === :noise_result
        summaries = JLD2.load(path, "summaries")
        grouped = Dict{String, Vector{Float64}}()
        for summary in summaries
            push!(get!(grouped, string(summary.case_id), Float64[]), Float64(summary.mean_state_nusselt))
        end
        cases = Dict(case_id => mean(values) for (case_id, values) in grouped)
        return (mean = mean(Float64(summary.mean_state_nusselt) for summary in summaries), cases)
    end
    error("Unknown old result format $(source.format).")
end

# --- new 40-episode results ------------------------------------------------------

function job_values(root, job_ids, cache)
    results = map(job_ids) do job_id
        get!(cache, job_id) do
            path = job_result_path(root, job_id)
            isfile(path) ? JLD2.load(path) : nothing
        end
    end
    any(isnothing, results) && return nothing
    first_result = first(results)
    all(result -> result["case_ids"] == first_result["case_ids"], results) || error("Case order differs between jobs.")
    # Average over replicate jobs (Noise Study) case by case.
    values = mean(reduce(hcat, [Float64.(result["mean_state_nusselt"]) for result in results]); dims = 2)[:, 1]
    return (; values, case_ids = String.(first_result["case_ids"]), base_seeds = Int.(first_result["base_seeds"]),
            original = Bool.(first_result["original"]))
end

function by_base(values, base_seeds)
    bases = unique(base_seeds)
    return [mean(values[base_seeds .== base]) for base in bases]
end

function cluster_bootstrap(controller, reference, replicates, rng)
    n = length(controller)
    diffs = Vector{Float64}(undef, replicates)
    relatives = similar(diffs)
    means = similar(diffs)
    for replicate in 1:replicates
        indices = rand(rng, 1:n, n)
        c = mean(@view controller[indices])
        r = mean(@view reference[indices])
        diffs[replicate] = c - r
        relatives[replicate] = 100 * (c - r) / r
        means[replicate] = c
    end
    interval(values) = (quantile(values, 0.025), quantile(values, 0.975))
    return (diff = interval(diffs), rel = interval(relatives), mean = interval(means))
end

function summarize_entry(entry, root, cache, old_reference, replicates)
    old = read_old(entry[:old_source])
    row = Dict{Symbol, Any}(
        :study => entry[:study], :ra => entry[:ra], :label => entry[:label],
        :active_inputs => get(entry[:metadata], :active_inputs, missing),
        :active_groups => get(entry[:metadata], :active_groups, missing),
        :validation_matching => get(entry[:metadata], :validation_matching, missing),
        :jobs => length(entry[:job_ids]), :old_mean_8 => old.mean,
        :old_rel_pct_8 => 100 * (old.mean - old_reference) / old_reference,
    )
    new = job_values(root, entry[:job_ids], cache)
    reference = job_values(root, entry[:reference_job_ids], cache)
    (isnothing(new) || isnothing(reference)) && return row
    new.case_ids == reference.case_ids || error("Case order differs between controller and reference.")
    original = new.original
    row[:new_mean_8] = mean(new.values[original])
    differences = [abs(value - old.cases[case_id]) for (value, case_id) in zip(new.values[original], new.case_ids[original])
                   if haskey(old.cases, case_id)]
    row[:repro_max_abs] = isempty(differences) ? NaN : maximum(differences)
    controller_bases = by_base(new.values, new.base_seeds)
    reference_bases = by_base(reference.values, reference.base_seeds)
    row[:n_bases] = length(controller_bases)
    row[:new_mean_40] = mean(new.values)
    row[:expert_mean_40] = mean(reference.values)
    row[:diff] = row[:new_mean_40] - row[:expert_mean_40]
    row[:rel_pct] = 100 * row[:diff] / row[:expert_mean_40]
    row[:new_mean_new_32] = mean(new.values[.!original])
    intervals = cluster_bootstrap(controller_bases, reference_bases, replicates, StableRNG(BOOTSTRAP_SEED))
    row[:diff_lo], row[:diff_hi] = intervals.diff
    row[:rel_lo], row[:rel_hi] = intervals.rel
    row[:mean_lo], row[:mean_hi] = intervals.mean
    return row
end

const COLUMNS = (:study, :ra, :label, :active_inputs, :active_groups, :validation_matching, :jobs, :n_bases,
                 :old_mean_8, :new_mean_8, :repro_max_abs, :new_mean_new_32, :new_mean_40, :mean_lo, :mean_hi,
                 :expert_mean_40, :diff, :diff_lo, :diff_hi, :rel_pct, :rel_lo, :rel_hi, :old_rel_pct_8)

csv_value(value) = ismissing(value) || (value isa AbstractFloat && isnan(value)) ? "" :
                   value isa AbstractString ? "\"" * replace(value, "\"" => "\"\"") * "\"" : string(value)

function write_csv(path, rows)
    mkpath(dirname(path))
    open(path, "w") do io
        println(io, join(string.(COLUMNS), ','))
        for row in rows
            println(io, join((csv_value(get(row, column, missing)) for column in COLUMNS), ','))
        end
    end
end

format(value, digits = 4) = ismissing(value) || isnan(value) ? "–" : @sprintf("%.*f", digits, value)
format_ci(row, low, high, digits) = haskey(row, low) ? " [$(format(row[low], digits)), $(format(row[high], digits))]" : ""

function markdown_table(io, rows)
    println(io, "| Ra | Controller | Inputs | Old mean (8) | New mean (8) | Repro. max abs | New mean (40) [95% CI] | ",
            "Expert (40) | Δ vs expert % (40) [95% CI] | Old Δ % (8) |")
    println(io, "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in rows
        println(io, "| $(row[:ra]) | $(row[:label]) | $(coalesce(row[:active_inputs], "")) | ",
                "$(format(row[:old_mean_8])) | $(format(get(row, :new_mean_8, NaN))) | ",
                "$(haskey(row, :repro_max_abs) ? @sprintf("%.1e", row[:repro_max_abs]) : "–") | ",
                "$(format(get(row, :new_mean_40, NaN)))$(format_ci(row, :mean_lo, :mean_hi, 4)) | ",
                "$(format(get(row, :expert_mean_40, NaN))) | ",
                "$(format(get(row, :rel_pct, NaN), 2))$(format_ci(row, :rel_lo, :rel_hi, 2)) | ",
                "$(format(row[:old_rel_pct_8], 2)) |")
    end
end

function random_mask_overview(io, rows)
    println(io, "| Scan | Ra | Masks with results | ≤1% above expert old/new | ≤5% old/new | CI upper bound ≤5% | ",
            "Spearman old vs new Δ% |")
    println(io, "|---|---|---:|---:|---:|---:|---:|")
    for study in unique(row[:study] for row in rows), ra in unique(row[:ra] for row in rows)
        selected = filter(row -> row[:study] == study && row[:ra] == ra && haskey(row, :rel_pct), rows)
        isempty(selected) && continue
        old = [row[:old_rel_pct_8] for row in selected]
        new = [row[:rel_pct] for row in selected]
        rank(values) = invperm(sortperm(values))
        spearman = cor(Float64.(rank(old)), Float64.(rank(new)))
        println(io, "| $study | $ra | $(length(selected)) | $(count(<=(1), old))/$(count(<=(1), new)) | ",
                "$(count(<=(5), old))/$(count(<=(5), new)) | $(count(row -> row[:rel_hi] <= 5, selected)) | ",
                "$(format(spearman, 3)) |")
    end
end

function main(arguments = ARGS)
    options = parse_options(arguments)
    manifest = load_manifest(options.root)
    entries = manifest["entries"]
    cache = Dict{String, Any}()
    complete_jobs = count(controller -> isfile(job_result_path(options.root, controller[:job_id])), manifest["controllers"])
    # Old reference means: the old result of the entry whose jobs are the reference jobs.
    old_reference = Dict{Vector{String}, Float64}()
    for entry in entries
        entry[:job_ids] == entry[:reference_job_ids] && (old_reference[entry[:job_ids]] = read_old(entry[:old_source]).mean)
    end
    rows = [summarize_entry(entry, options.root, cache, get(old_reference, entry[:reference_job_ids], NaN), options.bootstrap)
            for entry in entries]
    directory = joinpath(options.root, "results", "summary")
    write_csv(joinpath(directory, "all_entries.csv"), rows)
    studies = unique(row[:study] for row in rows)
    for study in studies
        write_csv(joinpath(directory, "$study.csv"), filter(row -> row[:study] == study, rows))
    end
    open(joinpath(directory, "summary.md"), "w") do io
        println(io, "# Extended Varying-IC test set: summary\n")
        println(io, "Generated $(Dates.now()). Complete jobs: $complete_jobs / $(length(manifest["controllers"])). ",
                "Bootstrap: $(options.bootstrap) paired resamples of the 10 basis states per Ra ",
                "(4 episodes per basis state as one cluster), seed $BOOTSTRAP_SEED.\n")
        println(io, "Old = original terminal test on 2 basis states (8 episodes). New (8) = the same 8 cases recomputed; ",
                "New (40) = all 10 basis states. Δ % = (controller − expert) / expert; for the Noise Study the reference ",
                "is the expert at the same noise level.\n")
        for study in studies
            selected = filter(row -> row[:study] == study, rows)
            println(io, "## $study\n")
            if startswith(study, "single_group")
                random_mask_overview(io, selected)
                println(io, "\nAll masks: `$study.csv`.\n")
            else
                markdown_table(io, selected)
                println(io)
            end
        end
    end
    println("Complete jobs: $complete_jobs / $(length(manifest["controllers"])). Wrote $directory.")
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main()
