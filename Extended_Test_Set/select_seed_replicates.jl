# Seed-replicate variability on the extended test set.
#
#   julia --project=. Extended_Test_Set/select_seed_replicates.jl --preview
#   julia --project=. Extended_Test_Set/select_seed_replicates.jl [--strict]
#
# Every GO/GR configuration (and, optionally included, the Group Lasso / GrOWL
# baselines of the Ra=1e4 study) was trained with three seed replicates. The
# paper candidate comes from one of them. For the two other replicates this
# script selects one candidate each with the paper's rule, restricted to the
# evaluations of that replicate:
#
#   Pareto front (active inputs vs. validation MSE) over all checkpoints,
#   strengths and mask thresholds of the replicate, then the sparsest front
#   point under the study's validation threshold (ties: fewer groups, smaller
#   validation MSE, earlier update; the studies' own sort key).
#
# The studies' own analysis code does the work (record loading, threshold
# filtering, pareto_front, selection), so the rule is exactly the paper's. As a
# check the rule is also applied to the paper replicate alone, where it must
# return the paper candidate.
#
#   experiment        study / Ra              threshold   configurations
#   sparsity_varying  Varying-IC sparsity    0.03       GO/GR + Group Lasso/GrOWL
#   higher_ra         Higher-Ra GO/GR study   0.03       GO/GR, Ra=5e4 and Ra=1e5
#   dense_apprentice  Simple-NNA             0.02       GO/GR (dense IPPO-style apprentice)
#
# Group Lasso-GC/-SC and GrOWL-GC are selected from their extended strength grids
# (original strengths plus VARYING_SPARSITY_EXTENSION_GRIDS, as in the pooled analysis
# <config>/analysis_extended that the paper reports). Their paper candidates are the
# main-stage entries "sparsity_extension".
#
# Selection uses training and validation data only. The selections are frozen
# in results/seed_replicates/selections.jld2 with the checkpoint SHA-256 before
# any test runs; a later run recomputes them and stops if a candidate changed.
# The paper replicate keeps its paper candidate and its existing main-stage test
# result. A replicate candidate identical to a controller of the main stage
# (same Ra, checkpoint SHA-256 and mask) reuses that main-stage result.
#
# Output (not with --preview): results/seed_replicates/{selections.jld2,
# selections.csv, manifest.jld2, jobs.tsv}. --preview prints the selections and
# lists every candidate checkpoint that is missing. --strict stops on any missing checkpoint or evaluation archive.
using Dates
using JLD2
using Printf
using SHA

include(joinpath(@__DIR__, "ExtendedTestSet.jl"))
using .ExtendedTestSet
include(joinpath(@__DIR__, "..", "experiment_ids.jl"))

module VaryingSparsitySelection
include(joinpath(@__DIR__, "..", "VaryingIC_Ra1e4_Sparsity", "analyze_configuration_worker.jl"))
end
module HRSelection
include(joinpath(@__DIR__, "..", "Higher_Ra_Study", "GO_GR_Study", "analyze_configuration_worker.jl"))
end
module SNNSelection
include(joinpath(@__DIR__, "..", "Simple_NNA_Study", "analyze_configuration_worker.jl"))
end

const SR_STAGE = "seed_replicates"
const SR_SCHEMA_VERSION = 2
const SR_VARYING_SPARSITY_ROOT = joinpath(ETS_PROJECT_ROOT, "VaryingIC_Ra1e4_Sparsity", "results")
const SR_VARYING_SPARSITY_EXPERIMENT_ID = EXPERIMENT_IDS.varying_sparsity
const SR_HR_ROOT = joinpath(ETS_PROJECT_ROOT, "Higher_Ra_Study", "GO_GR_Study", "results")
const SR_HR_EXPERIMENT_ID = EXPERIMENT_IDS.higher_ra
const SR_HR_QUALITY_THRESHOLD = 0.03
const SR_SNN_ROOT = joinpath(ETS_PROJECT_ROOT, "Simple_NNA_Study", "results")
const SR_SNN_EXPERIMENT_ID = EXPERIMENT_IDS.dense_apprentice
const SR_SNN_QUALITY_THRESHOLD = 0.02
const SR_GO_GR = ("go-gc", "go-sc", "gr-gc", "gr-sc")
const SR_BASELINES = ("group-lasso-gc", "group-lasso-sc", "growl-gc", "growl-sc")
# Varying-IC sparsity configurations selected from the extended strength grid (see the header).
const SR_VARYING_SPARSITY_EXTENDED = ("group-lasso-gc", "group-lasso-sc", "growl-gc")
sr_grid(configuration) = configuration in SR_VARYING_SPARSITY_EXTENDED ? "extended" : "original"
const SR_REPLICATES = 1:3

const SR_SPECS = vcat(
    [(experiment = "sparsity_varying", tag = sr_grid(c) == "extended" ? "vsext" : "vs", group = "sparsity", ra = :ra1e4,
      configuration = c, architecture = :mat, quality_threshold = 0.03, grid = sr_grid(c))
     for c in (SR_GO_GR..., SR_BASELINES...)],
    [(experiment = "higher_ra", tag = "hr", group = "higher_ra", ra = ra, configuration = c,
      architecture = :mat, quality_threshold = SR_HR_QUALITY_THRESHOLD, grid = "original")
     for ra in (:ra5e4, :ra1e5) for c in SR_GO_GR],
    [(experiment = "dense_apprentice", tag = "snn", group = "dense_apprentice", ra = :ra1e4, configuration = c,
      architecture = :simple_nna, quality_threshold = SR_SNN_QUALITY_THRESHOLD, grid = "original") for c in SR_GO_GR],
)

function sr_parse_options(arguments)
    options = Dict{String, Any}("preview" => false, "strict" => false, "output_root" => nothing)
    index = 1
    while index <= length(arguments)
        argument = arguments[index]
        if argument in ("--preview", "--strict")
            options[argument[3:end]] = true
            index += 1
        elseif argument == "--output-root" && index < length(arguments)
            options["output_root"] = arguments[index + 1]
            index += 2
        else
            error("Invalid argument $argument.")
        end
    end
    return (; preview = options["preview"], strict = options["strict"], root = output_root(options["output_root"]))
end

# --- replicate records with the studies' own code ------------------------------------

function sr_jobs_and_options(spec, replicate)
    configuration = spec.configuration
    if spec.experiment == "sparsity_varying"
        M = VaryingSparsitySelection
        experiment_id = SR_VARYING_SPARSITY_EXPERIMENT_ID
        jobs = [M.job_for(experiment_id, configuration, strength, replicate)
                for strength in M.VARYING_SPARSITY_STRENGTH_GRIDS[configuration]]
        if spec.grid == "extended"
            append!(jobs, [M.job_for(experiment_id, configuration, strength, replicate)
                           for strength in M.VARYING_SPARSITY_EXTENSION_GRIDS[configuration]])
        end
        return M, jobs, (; results_root = SR_VARYING_SPARSITY_ROOT, expected_updates = M.VARYING_SPARSITY_UPDATES, experiment_id)
    elseif spec.experiment == "higher_ra"
        M = HRSelection
        jobs = [M.job_for(spec.ra, SR_HR_EXPERIMENT_ID, configuration, strength, replicate)
                for strength in M.HR_STRENGTH_GRIDS[configuration]]
        return M, jobs, (; study = spec.ra, experiment_id = SR_HR_EXPERIMENT_ID, results_root = SR_HR_ROOT,
                         expected_updates = M.HR_UPDATES)
    else
        M = SNNSelection
        jobs = [M.job_for(SR_SNN_EXPERIMENT_ID, configuration, strength, replicate)
                for strength in M.SNN_STRENGTH_GRIDS[configuration]]
        return M, jobs, (; experiment_id = SR_SNN_EXPERIMENT_ID, results_root = SR_SNN_ROOT,
                         expected_updates = M.SNN_UPDATES)
    end
end

function sr_select(spec, M, front)
    if spec.experiment == "sparsity_varying"
        return M.select_sparse_test_candidate(front)
    elseif spec.experiment == "higher_ra"
        selection = M.select_quality_candidates(front)
        entry = only(filter(item -> Float64(item[:quality_threshold]) == SR_HR_QUALITY_THRESHOLD,
                            selection.threshold_selections))
        isnothing(entry[:candidate_index]) && return nothing
        return selection.unique_candidates[entry[:candidate_index]][:candidate]
    end
    return M.select_sparse_test_candidate(front; quality_threshold = SR_SNN_QUALITY_THRESHOLD)
end

"""
Select the candidate of one replicate. Returns a Dict with the selected record
(or status :not_reached / :unavailable) and the checkpoint state.
"""
function select_replicate(spec, replicate, problems)
    M, jobs, options = sr_jobs_and_options(spec, replicate)
    records = Dict{Symbol, Any}[]
    for job in jobs
        try
            append!(records, Base.invokelatest(M.load_run_records, options, job))
        catch exception
            message = "$(spec.experiment) $(spec.ra) $(spec.configuration) r$(replicate): run $(job.id) unavailable " *
                      "($(project_relative(M.run_directory(options.results_root, job)))): " * sprint(showerror, exception)
            push!(problems, message)
            return Dict{Symbol, Any}(:status => :unavailable, :message => message)
        end
    end
    front = Base.invokelatest(M.pareto_front, records)
    selected = Base.invokelatest(sr_select, spec, M, front)
    isnothing(selected) && return Dict{Symbol, Any}(:status => :not_reached, :evaluations => length(records),
                                                    :front_points => length(front))
    run_directory = string(selected[:source_run_directory])
    checkpoint = Base.invokelatest(M.candidate_checkpoint_for_record, run_directory, selected)
    result = Dict{Symbol, Any}(
        :status => :selected, :evaluations => length(records), :front_points => length(front),
        :candidate_id => string(selected[:candidate_id]), :run_id => string(selected[:run_id]),
        :run_directory => project_relative(run_directory),
        :regularization_strength => Float64(selected[:regularization_strength]),
        :update => Int(selected[:update]), :threshold_id => string(selected[:threshold_id]),
        :threshold_value => Float64(selected[:threshold_value]), :active_inputs => Int(selected[:active_inputs]),
        :active_groups => Int(selected[:active_groups]), :validation_matching => Float64(selected[:validation_matching]),
        :checkpoint_path => project_relative(checkpoint), :checkpoint_sha256 => "", :mask => Float32[],
    )
    if isfile(checkpoint)
        candidate = Base.invokelatest(M.hydrate_candidate_record, selected, run_directory)
        result[:mask] = Float32.(collect(candidate[:mask]))
        # Local agent-window mask (360 inputs); active_inputs counts global sensor inputs.
        length(result[:mask]) == 360 && any(!iszero, result[:mask]) ||
            error("Mask of $(result[:candidate_id]) is not a nonempty 360-input window mask.")
        result[:checkpoint_sha256] = file_sha256(checkpoint)
    end
    return result
end

# --- paper candidates from the main-stage manifest -------------------------------------

function paper_entry(spec, main_entries)
    matches = filter(main_entries) do entry
        entry[:ra] === spec.ra || return false
        metadata = entry[:metadata]
        if spec.experiment == "sparsity_varying" && spec.grid == "extended"
            return entry[:study] == "sparsity_extension" && entry[:label] == "$(spec.configuration) (extended grid)"
        elseif spec.experiment == "sparsity_varying"
            return entry[:study] == "sparsity_varying" && entry[:label] == spec.configuration
        elseif spec.experiment == "higher_ra"
            return entry[:study] == "higher_ra" && get(metadata, :configuration, "") == spec.configuration &&
                   SR_HR_QUALITY_THRESHOLD in get(metadata, :quality_thresholds, Float64[])
        end
        return entry[:study] == "dense_apprentice" && get(metadata, :configuration, "") == spec.configuration &&
               Symbol(get(metadata, :role, :none)) === :quality_threshold
    end
    length(matches) == 1 || return nothing
    return only(matches)
end

function paper_replicate(controller)
    matched = match(r"/r(\d{2})/candidates/", replace(string(controller[:checkpoint_path]), '\\' => '/'))
    isnothing(matched) && error("Cannot read the replicate of $(controller[:job_id]) from its checkpoint path.")
    return parse(Int, matched[1])
end

# --- frozen selections -----------------------------------------------------------------

selection_key(item) = (item[:experiment], item[:ra], item[:configuration], item[:replicate])

function check_against_frozen!(selections, frozen_path)
    isfile(frozen_path) || return nothing
    frozen = Dict(selection_key(item) => item for item in JLD2.load(frozen_path, "selections"))
    for item in selections
        key = selection_key(item)
        haskey(frozen, key) || error("Selection $key is not in the frozen file $frozen_path.")
        old = frozen[key]
        # Evaluation data missing now: keep the frozen selection as it is.
        item[:status] === :unavailable && (merge!(item, old); continue)
        # Frozen while its data were missing: it is selected now for the first time.
        old[:status] === :unavailable && continue
        old[:status] === item[:status] && get(old, :candidate_id, nothing) == get(item, :candidate_id, nothing) ||
            error("Selection $key changed (frozen $(get(old, :candidate_id, old[:status])), now " *
                  "$(get(item, :candidate_id, item[:status]))). The frozen selection is not replaced.")
        old_sha = string(get(old, :checkpoint_sha256, ""))
        new_sha = string(get(item, :checkpoint_sha256, ""))
        isempty(old_sha) || isempty(new_sha) || old_sha == new_sha ||
            error("Checkpoint of $key changed since freezing (SHA-256 $old_sha -> $new_sha).")
        if isempty(new_sha) && !isempty(old_sha)
            item[:checkpoint_sha256] = old_sha
            item[:mask] = old[:mask]
        end
        item[:frozen_at] = get(old, :frozen_at, string(Dates.now()))
    end
    length(frozen) == length(selections) || error("Frozen file $frozen_path has a different set of selections.")
    return nothing
end

# --- main ---------------------------------------------------------------------------------

function sr_label(item)
    item[:status] === :selected || return string(item[:status])
    return @sprintf("%3d inputs %2d groups  MSE %.3e  λ=%-9.4g u=%6d %-14s", item[:active_inputs],
                    item[:active_groups], item[:validation_matching], get(item, :regularization_strength, NaN),
                    get(item, :update, 0), get(item, :threshold_id, "-"))
end

function main(arguments = ARGS)
    options = sr_parse_options(arguments)
    main_manifest = load_manifest(options.root)
    main_entries = main_manifest["entries"]
    main_controllers = Dict(controller[:job_id] => controller for controller in main_manifest["controllers"])
    problems = String[]
    selections = Dict{Symbol, Any}[]
    now = string(Dates.now())
    println("Selecting one candidate per seed replicate (validation data only) ...")
    for spec in SR_SPECS
        entry = paper_entry(spec, main_entries)
        if isnothing(entry)
            push!(problems, "No unique main-stage paper entry for $(spec.experiment) $(spec.ra) $(spec.configuration).")
            continue
        end
        paper_job = only(entry[:job_ids])
        paper_controller = main_controllers[paper_job]
        paper_rep = paper_replicate(paper_controller)
        paper_id = string(entry[:metadata][:candidate_id])
        println(@sprintf("\n%s %s %s (paper: replicate %d, main job %s%s)", spec.experiment, spec.ra, spec.configuration,
                         paper_rep, paper_job, spec.grid == "extended" ? ", extended strength grid" : ""))
        for replicate in SR_REPLICATES
            selected = select_replicate(spec, replicate, problems)
            item = merge(Dict{Symbol, Any}(
                :experiment => spec.experiment, :tag => spec.tag, :group => spec.group, :ra => spec.ra,
                :configuration => spec.configuration, :replicate => replicate, :architecture => spec.architecture,
                :quality_threshold => spec.quality_threshold, :paper_candidate_id => paper_id,
                :paper_job_id => paper_job, :role => replicate == paper_rep ? :paper : :replicate,
                :frozen_at => now, :selection_uses_test_data => false, :grid => spec.grid,
            ), selected)
            if item[:role] === :paper
                # The paper candidate stays; the replicate-only rule must reproduce it.
                consistent = get(item, :candidate_id, nothing) == paper_id
                item[:rule_reproduces_paper_candidate] = consistent
                consistent || item[:status] === :unavailable ||
                    push!(problems, "Replicate-only rule does not reproduce the paper candidate of $(spec.experiment) " *
                                    "$(spec.ra) $(spec.configuration) (paper $paper_id, rule $(get(item, :candidate_id, item[:status]))).")
                metadata = entry[:metadata]
                merge!(item, Dict{Symbol, Any}(
                    :status => :selected, :candidate_id => paper_id, :job_id => paper_job, :result_stage => "",
                    :checkpoint_sha256 => string(paper_controller[:checkpoint_sha256]),
                    :checkpoint_path => project_relative(paper_controller[:checkpoint_path]),
                    :mask => Float32.(paper_controller[:input_mask]),
                    :active_inputs => Int(metadata[:active_inputs]), :active_groups => Int(metadata[:active_groups]),
                    :validation_matching => Float64(metadata[:validation_matching]),
                ))
                println(@sprintf("  r%02d paper      %s  (rule reproduces paper candidate: %s)", replicate, sr_label(item),
                                 consistent ? "yes" : "NO"))
            else
                checkpoint_state = item[:status] !== :selected ? "" :
                                   isempty(item[:checkpoint_sha256]) ? "  checkpoint MISSING" : "  checkpoint ok"
                println(@sprintf("  r%02d replicate  %s%s", replicate, sr_label(item), checkpoint_state))
            end
            push!(selections, item)
        end
    end

    frozen_path = joinpath(results_directory(options.root, SR_STAGE), "selections.jld2")
    check_against_frozen!(selections, frozen_path)

    # Reuse main-stage results of identical controllers, otherwise create a job.
    main_by_identity = Dict((controller[:ra], controller[:checkpoint_sha256], controller[:model_key],
                             Float32.(controller[:input_mask])) => controller[:job_id]
                            for controller in main_manifest["controllers"]
                            if controller[:kind] === :apprentice && controller[:noise_level] == 0)
    # Controllers already in the seed-replicate stage (tested or queued) keep their job.
    previous_manifest = manifest_path(options.root; stage = SR_STAGE)
    previous_controllers = isfile(previous_manifest) ? JLD2.load(previous_manifest, "controllers") : Dict{Symbol, Any}[]
    stage_by_identity = Dict((controller[:ra], controller[:checkpoint_sha256], controller[:model_key],
                              Float32.(controller[:input_mask])) => controller for controller in previous_controllers)
    controllers = Dict{Symbol, Any}[]
    missing_checkpoints = String[]
    for item in selections
        item[:role] === :replicate && item[:status] === :selected || continue
        if isempty(item[:checkpoint_sha256])
            push!(missing_checkpoints, item[:checkpoint_path])
            item[:job_id] = ""
            item[:result_stage] = SR_STAGE
            continue
        end
        identity = (item[:ra], item[:checkpoint_sha256], "model_payload", item[:mask])
        if haskey(main_by_identity, identity)
            item[:job_id] = main_by_identity[identity]
            item[:result_stage] = ""
            continue
        end
        if haskey(stage_by_identity, identity)
            controller = stage_by_identity[identity]
            item[:job_id] = controller[:job_id]
            item[:result_stage] = SR_STAGE
            push!(controllers, controller)
            continue
        end
        job_id = @sprintf("%s-sr-%s-%s-r%02d", item[:ra], item[:tag], item[:configuration], item[:replicate])
        any(controller -> controller[:job_id] == job_id, previous_controllers) &&
            error("Job id $job_id belongs to a different controller in the existing seed-replicate manifest.")
        item[:job_id] = job_id
        item[:result_stage] = SR_STAGE
        push!(controllers, Dict{Symbol, Any}(
            :job_id => job_id, :ra => item[:ra], :kind => :apprentice, :group => item[:group],
            :architecture => item[:architecture], :checkpoint_path => joinpath(ETS_PROJECT_ROOT, item[:checkpoint_path]),
            :checkpoint_sha256 => item[:checkpoint_sha256], :model_key => "model_payload", :input_mask => item[:mask],
            :active_inputs => count(!iszero, item[:mask]), :noise_level => 0.0, :noise_replicate => 0,
            :noise_base_kind => :none,
        ))
    end

    replicate_items = filter(item -> item[:role] === :replicate, selections)
    reused = count(item -> get(item, :result_stage, SR_STAGE) == "" && !isempty(get(item, :job_id, "")), replicate_items)
    println("\nReplicate candidates: $(length(replicate_items)) ($(count(item -> item[:status] === :selected, replicate_items)) selected, ",
            "$(count(item -> item[:status] === :not_reached, replicate_items)) without a point under the threshold, ",
            "$(count(item -> item[:status] === :unavailable, replicate_items)) unavailable)")
    untested = filter(controller -> !isfile(job_result_path(options.root, controller[:job_id]; stage = SR_STAGE)), controllers)
    println("  seed-replicate test jobs: $(length(controllers)) (40 episodes each), $(length(untested)) without a result ",
            "(the launcher runs only these), reused main-stage results: $reused")
    foreach(controller -> println("    to run: ", controller[:job_id]), untested)
    for group in ("sparsity", "higher_ra", "dense_apprentice")
        println(@sprintf("    %-17s %3d jobs", group, count(controller -> controller[:group] == group, controllers)))
    end
    if !isempty(missing_checkpoints)
        println("\nMissing candidate checkpoints ($(length(missing_checkpoints))) (paths relative to the project root):")
        foreach(path -> println("  ", path), missing_checkpoints)
        push!(problems, "$(length(missing_checkpoints)) selected candidate checkpoint(s) are missing.")
    end
    plan = load_or_create_seed_plan(options.root; create = false)
    for ra in ETS_RAS
        missing_bases = count(seed -> !isfile(base_path(options.root, ra, seed)), plan[ra].new_test_seeds)
        missing_bases > 0 && push!(problems, "$missing_bases new $ra basis states are missing (run the main base stage first).")
    end
    if !isempty(problems)
        println("\n$(length(problems)) problem(s):")
        foreach(problem -> println("  - ", problem), problems)
    end
    options.preview && return println("\nPreview only; nothing written.")
    options.strict && !isempty(problems) && error("Unresolved problems (--strict).")

    directory = results_directory(options.root, SR_STAGE)
    order = Dict("sparsity" => 1, "dense_apprentice" => 2, "higher_ra" => 3)
    sort!(controllers; by = controller -> order[controller[:group]], alg = MergeSort)
    atomic_save(frozen_path; schema_version = SR_SCHEMA_VERSION, selections, selection_uses_test_data = false,
                frozen_before_test = true, updated_at = string(Dates.now()),
                selection_rule = "per-replicate Pareto front, sparsest point under the study's validation threshold")
    open(joinpath(directory, "selections.csv"), "w") do io
        println(io, "experiment,ra,configuration,replicate,role,status,candidate_id,active_inputs,active_groups,",
                "validation_matching,regularization_strength,update,threshold_id,job_id,result_stage,checkpoint_sha256,checkpoint_path")
        for item in selections
            println(io, join((item[:experiment], item[:ra], item[:configuration], item[:replicate], item[:role],
                              item[:status], get(item, :candidate_id, ""), get(item, :active_inputs, ""),
                              get(item, :active_groups, ""), get(item, :validation_matching, ""),
                              get(item, :regularization_strength, ""), get(item, :update, ""), get(item, :threshold_id, ""),
                              get(item, :job_id, ""), get(item, :result_stage, ""), get(item, :checkpoint_sha256, ""),
                              get(item, :checkpoint_path, "")), ','))
        end
    end
    atomic_save(manifest_path(options.root; stage = SR_STAGE);
        schema_version = SR_SCHEMA_VERSION, created_at = string(Dates.now()), stage = SR_STAGE, plan,
        cases = Dict(ra => extended_cases(plan, ra) for ra in ETS_RAS), controllers, selections,
        reference_job_ids = Dict(ra => "$(ra)-expert" for ra in ETS_RAS),
        main_manifest_sha256 = file_sha256(manifest_path(options.root)),
        noise_channel_scales = Float64[], problems, test_steps = ETS_TEST_STEPS, run_seed = ETS_RUN_SEED,
        selection_uses_test_data = false)
    open(jobs_file_path(options.root; stage = SR_STAGE), "w") do io
        println(io, "job_id\tgroup\tra\tkind")
        for controller in controllers
            println(io, join((controller[:job_id], controller[:group], controller[:ra], controller[:kind]), '\t'))
        end
    end
    println("\nWrote $frozen_path, selections.csv, manifest.jld2 and jobs.tsv in $directory.")
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main()
