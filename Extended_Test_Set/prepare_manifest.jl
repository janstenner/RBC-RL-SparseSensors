# Builds the controller registry and job list of the extended test set.
#
#   julia --project=. Extended_Test_Set/prepare_manifest.jl [--preview] [--strict]
#
# Every controller comes from the frozen selection artifacts of its study
# (selection uses training and validation data only), never from test results:
#
#   baselines           expert and unactuated run, all three Rayleigh numbers
#   go_sensitivity      Varying-IC C_match / C_sparse (GO_Sensitivity candidate manifest)
#   sparsity_varying    eight Varying-IC sparsity selections (analysis/selected_test_candidate.jld2)
#   sparsity_extension  extended Group-Lasso/GrOWL grids (analysis_extended)
#   dense_apprentice    all Simple-NNA selections incl. the seven GR-SC sweep candidates
#   higher_ra           all frozen Higher-Ra GO/GR candidates (Ra=5e4, 1e5)
#   noise               Varying-IC Noise Study (expert, sparse, C_match x levels x replicates)
#   single_group        Single_Group_Study single-group scans (MAT x 3 Ra, dense varying_ippo)
#
# Identical controllers (same Ra, checkpoint SHA-256, model entry, mask and
# noise setting) share one job, e.g. the Noise-Study clean controllers and the
# Varying-IC sparsity GR-SC / GO C_match selections. Each job tests one controller on all
# 40 extended test cases of its Rayleigh number.
#
# Output: results/manifest.jld2 and results/jobs.tsv (job id, group, Ra, kind),
# ordered by priority: baselines, sparsity, go_sensitivity, dense_apprentice,
# higher_ra, noise, single_group.
using Dates
using JLD2
using Printf

include(joinpath(@__DIR__, "ExtendedTestSet.jl"))
using .ExtendedTestSet
include(joinpath(@__DIR__, "..", "Noise_Study", "NoiseStudy.jl"))

include(joinpath(@__DIR__, "..", "experiment_ids.jl"))

const VARYING_SPARSITY_STUDY = joinpath(ETS_PROJECT_ROOT, "VaryingIC_Ra1e4_Sparsity")
const VARYING_SPARSITY_ROOT = experiment_directory(VARYING_SPARSITY_STUDY, EXPERIMENT_IDS.varying_sparsity)
const VARYING_SPARSITY_CONFIGURATIONS = ("go-gc", "go-sc", "gr-gc", "gr-sc", "group-lasso-gc", "group-lasso-sc", "growl-gc", "growl-sc")
# Pooled analyses of the original and the extended strength grids (launch_tmux.sh --extension).
const VARYING_SPARSITY_EXTENSION_ANALYSES = (
    ("group-lasso-gc", joinpath(VARYING_SPARSITY_ROOT, "group-lasso-gc", "analysis_extended")),
    ("group-lasso-sc", joinpath(VARYING_SPARSITY_ROOT, "group-lasso-sc", "analysis_extended")),
    ("growl-gc", joinpath(VARYING_SPARSITY_ROOT, "growl-gc", "analysis_extended")),
)
const GO_ROOT = joinpath(ETS_PROJECT_ROOT, "GO_Sensitivity", "results", "study", "varying")
const SNN_ROOT = joinpath(ETS_PROJECT_ROOT, "Simple_NNA_Study", "results", EXPERIMENT_IDS.dense_apprentice)
const HR_ROOT = joinpath(ETS_PROJECT_ROOT, "Higher_Ra_Study", "GO_GR_Study", "results")
const HR_EXPERIMENT_ID = EXPERIMENT_IDS.higher_ra
const GO_GR_CONFIGURATIONS = ("go-gc", "go-sc", "gr-gc", "gr-sc")
const NOISE_EXPERIMENT_ID = EXPERIMENT_IDS.noise
const NOISE_ROOT = joinpath(ETS_PROJECT_ROOT, "Noise_Study", "results", NOISE_EXPERIMENT_ID)
const SINGLE_GROUP_ROOT = joinpath(ETS_PROJECT_ROOT, "Single_Group_Study", "results")
const SINGLE_GROUP_SCANS = (
    (subdirectory = "varying", ra = :ra1e4, architecture = :mat, study = "single_group_mat", tag = "rm"),
    (subdirectory = "ra5e4", ra = :ra5e4, architecture = :mat, study = "single_group_mat", tag = "rm"),
    (subdirectory = "ra1e5", ra = :ra1e5, architecture = :mat, study = "single_group_mat", tag = "rm"),
    (subdirectory = "varying_ippo", ra = :ra1e4, architecture = :simple_nna, study = "single_group_ippo", tag = "rmippo"),
)
# Entries per study of the complete paper study (Noise: 3 controllers x 10 levels;
# Single_Group_Study: 32 GC + 96 SC masks per scan).
const EXPECTED_ENTRIES = (
    "baselines" => 6, "sparsity_varying" => 8, "sparsity_extension" => 3, "go_sensitivity" => 2,
    "dense_apprentice" => 11, "higher_ra" => 12, "noise" => 30, "single_group_mat" => 384,
    "single_group_ippo" => 128,
)
const GROUP_ORDER = ("baselines", "sparsity", "go_sensitivity", "dense_apprentice", "higher_ra", "noise", "single_group")

function parse_options(arguments)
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

mutable struct Registry
    controllers::Vector{Dict{Symbol, Any}}
    by_key::Dict{Any, String}
    by_id::Dict{String, Dict{Symbol, Any}}
    entries::Vector{Dict{Symbol, Any}}
    problems::Vector{String}
    hashes::Dict{String, String}
end
Registry() = Registry(Dict{Symbol, Any}[], Dict{Any, String}(), Dict{String, Dict{Symbol, Any}}(),
                      Dict{Symbol, Any}[], String[], Dict{String, String}())

problem!(registry, message) = (push!(registry.problems, message); @warn message; nothing)

function cached_sha(registry, path)
    return get!(registry.hashes, path) do
        file_sha256(path)
    end
end

safe_id(value) = replace(lowercase(string(value)), r"[^a-z0-9_-]+" => "-")

"""
Register one controller and return its job id. Identical controllers are
registered once.
"""
function add_controller!(registry, job_id; ra, kind, group, checkpoint_path = "", expected_sha256 = "",
                         model_key = "", mask = Float32[], architecture = :mat, noise_level = 0.0,
                         noise_replicate = 0, noise_base_kind = :none)
    checkpoint_sha256 = ""
    if kind !== :unactuated
        path = relocate(checkpoint_path)
        isfile(path) || (problem!(registry, "Checkpoint missing for $job_id: $checkpoint_path"); return nothing)
        checkpoint_sha256 = cached_sha(registry, path)
        isempty(expected_sha256) || expected_sha256 == checkpoint_sha256 ||
            (problem!(registry, "Checkpoint SHA-256 mismatch for $job_id: $path"); return nothing)
        checkpoint_path = path
    end
    mask = Float32.(collect(mask))
    key = (ra, kind, checkpoint_sha256, model_key, mask, Float64(noise_level), Int(noise_replicate))
    haskey(registry.by_key, key) && return registry.by_key[key]
    job_id = safe_id(job_id)
    haskey(registry.by_id, job_id) && error("Duplicate job id $job_id for different controllers.")
    controller = Dict{Symbol, Any}(
        :job_id => job_id, :ra => ra, :kind => kind, :group => group, :architecture => architecture,
        :checkpoint_path => checkpoint_path, :checkpoint_sha256 => checkpoint_sha256, :model_key => model_key,
        :input_mask => mask, :active_inputs => isempty(mask) ? 1152 : count(!iszero, mask),
        :noise_level => Float64(noise_level), :noise_replicate => Int(noise_replicate),
        :noise_base_kind => noise_base_kind,
    )
    push!(registry.controllers, controller)
    registry.by_key[key] = job_id
    registry.by_id[job_id] = controller
    return job_id
end

function add_entry!(registry, study, ra, label, job_ids; reference_job_ids, old_source, metadata...)
    any(isnothing, job_ids) && (problem!(registry, "Entry $study/$ra/$label skipped (controller unavailable)."); return)
    push!(registry.entries, Dict{Symbol, Any}(
        :study => study, :ra => ra, :label => label, :job_ids => collect(String, job_ids),
        :reference_job_ids => collect(String, reference_job_ids), :old_source => old_source,
        :metadata => Dict{Symbol, Any}(metadata),
    ))
end

expert_job(ra) = "$(ra)-expert"

function load_dict(path)
    return Dict{Symbol, Any}(Symbol(key) => value for (key, value) in JLD2.load(path))
end

function add_baselines!(registry)
    for ra in ETS_RAS
        info = ra_info(ra)
        expert = add_controller!(registry, expert_job(ra); ra, kind = :expert, group = "baselines",
                                 checkpoint_path = info.expert)
        isnothing(expert) && error("Expert of $ra is missing; nothing can be evaluated.")
        unactuated = add_controller!(registry, "$(ra)-unactuated"; ra, kind = :unactuated, group = "baselines")
        add_entry!(registry, "baselines", ra, "Expert", [expert]; reference_job_ids = [expert],
                   old_source = (format = :baseline, path = info.expert_baseline), role = :expert, active_inputs = 1152)
        add_entry!(registry, "baselines", ra, "Unactuated", [unactuated]; reference_job_ids = [expert],
                   old_source = (format = :baseline, path = info.unactuated_baseline), role = :unactuated, active_inputs = 0)
    end
end

function selected_candidate(registry, directory)
    path = joinpath(directory, "selected_test_candidate.jld2")
    isfile(path) || (problem!(registry, "Selection missing: $path"); return nothing)
    selection = load_dict(path)
    Bool(selection[:frozen_before_test]) && !Bool(selection[:selection_uses_test_data]) ||
        error("Selection $path is not a frozen validation-only selection.")
    return selection
end

# Checkpoint <strength>/<replicate>/candidates/<file> next to the analysis directory of
# its selection (results/ or the shipped paper_snapshot/), otherwise the stored path.
function study_checkpoint(directory, stored_path)
    components = split(replace(string(stored_path), '\\' => '/'), '/')
    path = joinpath(dirname(directory), components[max(end - 3, 1):end]...)
    return isfile(path) ? path : string(stored_path)
end

candidate_metadata(candidate) = (
    configuration = string(candidate[:configuration]),
    active_inputs = Int(candidate[:active_inputs]),
    active_groups = Int(candidate[:active_groups]),
    validation_matching = Float64(candidate[:validation_matching]),
    candidate_id = string(candidate[:candidate_id]),
)

function add_varying_sparsity!(registry)
    expert = expert_job(:ra1e4)
    for configuration in VARYING_SPARSITY_CONFIGURATIONS
        directory = joinpath(VARYING_SPARSITY_ROOT, configuration, "analysis")
        selection = selected_candidate(registry, directory)
        isnothing(selection) && continue
        candidate = symbolize(selection[:candidate])
        job = add_controller!(registry, "ra1e4-vs-$configuration"; ra = :ra1e4, kind = :apprentice, group = "sparsity",
            checkpoint_path = study_checkpoint(directory, selection[:checkpoint_path]), expected_sha256 = string(selection[:checkpoint_sha256]),
            model_key = "model_payload", mask = candidate[:mask])
        add_entry!(registry, "sparsity_varying", :ra1e4, configuration, [job]; reference_job_ids = [expert],
                   old_source = (format = :test_results, path = joinpath(directory, "test", "test_results.jld2")),
                   candidate_metadata(candidate)...)
    end
    for (configuration, directory) in VARYING_SPARSITY_EXTENSION_ANALYSES
        selection = selected_candidate(registry, directory)
        isnothing(selection) && continue
        candidate = symbolize(selection[:candidate])
        job = add_controller!(registry, "ra1e4-vsext-$configuration"; ra = :ra1e4, kind = :apprentice, group = "sparsity",
            checkpoint_path = study_checkpoint(directory, selection[:checkpoint_path]), expected_sha256 = string(selection[:checkpoint_sha256]),
            model_key = "model_payload", mask = candidate[:mask])
        add_entry!(registry, "sparsity_extension", :ra1e4, "$configuration (extended grid)", [job];
                   reference_job_ids = [expert],
                   old_source = (format = :test_results, path = joinpath(directory, "test", "test_results.jld2")),
                   candidate_metadata(candidate)..., strength = Float64(candidate[:regularization_strength]))
    end
end

function go_checkpoint(candidate)
    filename = "checkpoint_" * lpad(string(Int(candidate[:update])), 12, '0') * ".jld2"
    return joinpath(GO_ROOT, string(candidate[:method]), @sprintf("s%02d", Int(candidate[:strength_index])),
                    @sprintf("r%02d", Int(candidate[:replicate])), "candidates", filename)
end

function add_go_sensitivity!(registry)
    path = joinpath(GO_ROOT, "analysis", "candidate_manifest.jld2")
    isfile(path) || (problem!(registry, "GO candidate manifest missing: $path"); return)
    manifest = load_dict(path)
    Bool(manifest[:frozen_before_test]) && !Bool(manifest[:selection_uses_test_data]) || error("GO manifest not frozen.")
    for raw in manifest[:candidates]
        candidate = symbolize(raw)
        checkpoint = go_checkpoint(candidate)
        isfile(checkpoint) || (problem!(registry, "GO checkpoint missing: $checkpoint"); continue)
        mask = haskey(candidate, :mask) ? candidate[:mask] :
               NoiseStudy.checkpoint_metadata(checkpoint, candidate[:candidate_id])[:mask]
        role = string(candidate[:selection_role])
        job = add_controller!(registry, "ra1e4-go-$role"; ra = :ra1e4, kind = :apprentice, group = "go_sensitivity",
            checkpoint_path = checkpoint, model_key = "model_payload", mask)
        add_entry!(registry, "go_sensitivity", :ra1e4, role, [job]; reference_job_ids = [expert_job(:ra1e4)],
                   old_source = (format = :go_csv, path = joinpath(GO_ROOT, "analysis", "test", "test_episodes.csv"),
                                 controller = string(candidate[:candidate_id])),
                   configuration = "go-sc", active_inputs = Int(candidate[:active_inputs]),
                   active_groups = Int(candidate[:active_groups]),
                   validation_matching = Float64(candidate[:validation_matching]),
                   candidate_id = string(candidate[:candidate_id]))
    end
end

# Simple-NNA and Higher-Ra analyzers freeze a list of candidates.
function frozen_candidate_list(registry, directory)
    plural = joinpath(directory, "selected_test_candidates.jld2")
    singular = joinpath(directory, "selected_test_candidate.jld2")
    if isfile(plural)
        selection = load_dict(plural)
        Bool(selection[:frozen_before_test]) && !Bool(selection[:selection_uses_test_data]) || error("$plural not frozen.")
        return [(
            index = Int(item[:candidate_index]), checkpoint_path = string(item[:checkpoint_path]),
            checkpoint_sha256 = string(item[:checkpoint_sha256]), candidate = symbolize(item[:candidate]),
            role = Symbol(get(item, :selection_role, :quality_threshold)),
            quality_thresholds = Float64.(collect(get(item, :quality_thresholds, Float64[]))),
            old_result = joinpath(directory, "test", @sprintf("candidate_%02d", Int(item[:candidate_index])), "test_results.jld2"),
        ) for item in (symbolize(raw) for raw in selection[:candidates])]
    elseif isfile(singular)
        selection = selected_candidate(registry, directory)
        return [(
            index = 1, checkpoint_path = string(selection[:checkpoint_path]),
            checkpoint_sha256 = string(selection[:checkpoint_sha256]), candidate = symbolize(selection[:candidate]),
            role = :quality_threshold, quality_thresholds = [Float64(selection[:quality_threshold])],
            old_result = joinpath(directory, "test", "test_results.jld2"),
        )]
    end
    problem!(registry, "No frozen candidates in $directory")
    return NamedTuple[]
end

function add_simple_nna!(registry)
    for configuration in GO_GR_CONFIGURATIONS
        for item in frozen_candidate_list(registry, joinpath(SNN_ROOT, configuration, "analysis"))
            job = add_controller!(registry, @sprintf("ra1e4-snn-%s-c%02d", configuration, item.index);
                ra = :ra1e4, kind = :apprentice, group = "dense_apprentice", architecture = :simple_nna,
                checkpoint_path = item.checkpoint_path, expected_sha256 = item.checkpoint_sha256,
                model_key = "model_payload", mask = item.candidate[:mask])
            label = @sprintf("%s c%02d (%s, %d groups)", configuration, item.index, item.role,
                             Int(item.candidate[:active_groups]))
            add_entry!(registry, "dense_apprentice", :ra1e4, label, [job]; reference_job_ids = [expert_job(:ra1e4)],
                       old_source = (format = :test_results, path = item.old_result), role = item.role,
                       candidate_metadata(item.candidate)...)
        end
    end
end

function add_higher_ra!(registry)
    for ra in (:ra5e4, :ra1e5), configuration in GO_GR_CONFIGURATIONS
        directory = joinpath(HR_ROOT, string(ra), HR_EXPERIMENT_ID, configuration, "analysis")
        for item in frozen_candidate_list(registry, directory)
            job = add_controller!(registry, @sprintf("%s-hr-%s-c%02d", ra, configuration, item.index);
                ra, kind = :apprentice, group = "higher_ra",
                checkpoint_path = item.checkpoint_path, expected_sha256 = item.checkpoint_sha256,
                model_key = "model_payload", mask = item.candidate[:mask])
            label = @sprintf("%s c%02d (q=%s)", configuration, item.index, join(item.quality_thresholds, "/"))
            add_entry!(registry, "higher_ra", ra, label, [job]; reference_job_ids = [expert_job(ra)],
                       old_source = (format = :test_results, path = item.old_result),
                       quality_thresholds = item.quality_thresholds, candidate_metadata(item.candidate)...)
        end
    end
end

function add_noise!(registry, plan)
    path = joinpath(NOISE_ROOT, "manifests", "varying.jld2")
    isfile(path) || (problem!(registry, "Noise manifest missing: $path"); return nothing)
    manifest = NoiseStudy.load_protocol_manifest(path)
    scales = Float64.(collect(manifest[:channel_scales].scales))
    # Noise seeds depend on the case index; the original cases must keep theirs.
    original_cases = filter(case -> case.original, extended_cases(plan, :ra1e4))
    [(Int(case.index), string(case.case_id)) for case in manifest[:cases]] ==
        [(case.index, case.case_id) for case in original_cases] ||
        error("Noise-Study case order differs from the original extended cases.")
    controllers = Dict(Symbol(symbolize(raw)[:kind]) => symbolize(raw) for raw in manifest[:controllers])
    for level in NoiseStudy.NOISE_LEVELS
        jobs_by_controller = Dict{Symbol, Vector{Any}}()
        for kind in NoiseStudy.NOISE_CONTROLLERS
            controller = controllers[kind]
            base_kind = kind === :expert ? :expert : :apprentice
            mask = kind === :expert ? Float32[] : controller[:input_mask]
            common = (ra = :ra1e4, checkpoint_path = controller[:checkpoint_path],
                      expected_sha256 = string(controller[:checkpoint_sha256]),
                      model_key = kind === :expert ? "" : "model_payload", mask)
            jobs_by_controller[kind] = if level == 0
                # Clean level: identical to the deterministic controller test.
                [add_controller!(registry, "ra1e4-noise-$kind-clean"; kind = base_kind, group = "noise", common...)]
            else
                [add_controller!(registry, "ra1e4-noise-$kind-$(NoiseStudy.level_tag(level))-r$(lpad(replicate, 2, '0'))";
                                 kind = :noisy, group = "noise", noise_level = level, noise_replicate = replicate,
                                 noise_base_kind = base_kind, common...)
                 for replicate in 1:NoiseStudy.NOISE_REPLICATES]
            end
        end
        for kind in NoiseStudy.NOISE_CONTROLLERS
            controller = controllers[kind]
            add_entry!(registry, "noise", :ra1e4, "$kind @ $(level)", jobs_by_controller[kind];
                       reference_job_ids = jobs_by_controller[:expert],
                       old_source = (format = :noise_result,
                                     path = joinpath(NOISE_ROOT, "varying", string(kind), NoiseStudy.level_tag(level), "result.jld2")),
                       controller = kind, noise_level = level, configuration = string(controller[:configuration]),
                       active_inputs = Int(controller[:active_inputs]), active_groups = Int(controller[:active_groups]))
        end
    end
    return scales
end

function add_single_group!(registry)
    for scan in SINGLE_GROUP_SCANS
        root = joinpath(SINGLE_GROUP_ROOT, scan.subdirectory)
        isdir(root) || (problem!(registry, "Single_Group_Study scan missing: $root"); continue)
        for label in sort!(filter(name -> isdir(joinpath(root, name)) && occursin(r"^[gs]c_g\d+", name), readdir(root)))
            run_directory = joinpath(root, label, "r01")
            results_path = joinpath(run_directory, "results.jld2")
            isfile(results_path) || (problem!(registry, "Single_Group_Study result missing: $results_path"); continue)
            result = load_dict(results_path)
            result[:status] === :complete || (problem!(registry, "Single_Group_Study run incomplete: $results_path"); continue)
            group = only(result[:groups])
            grouping = string(result[:grouping])
            job = add_controller!(registry, @sprintf("%s-%s-%s%03d", scan.ra, scan.tag, grouping, group);
                ra = scan.ra, kind = :apprentice, group = "single_group", architecture = scan.architecture,
                checkpoint_path = joinpath(run_directory, "models.jld2"), model_key = "best_model",
                mask = result[:mask])
            add_entry!(registry, scan.study, scan.ra, label, [job]; reference_job_ids = [expert_job(scan.ra)],
                       old_source = (format = :test_results, path = joinpath(run_directory, "test_best", "test_results.jld2")),
                       grouping, group, active_inputs = Int(result[:active_inputs]),
                       validation_matching = Float64(result[:best_validation_mse]))
        end
    end
end

function main(arguments = ARGS)
    options = parse_options(arguments)
    # A preview also works before the base stage: the seed plan is deterministic.
    plan = options.preview && !isfile(seed_plan_path(options.root)) ? compute_seed_plan() :
           load_or_create_seed_plan(options.root; create = false)
    registry = Registry()
    println("Collecting controllers ...")
    add_baselines!(registry)
    add_varying_sparsity!(registry)
    add_go_sensitivity!(registry)
    add_simple_nna!(registry)
    add_higher_ra!(registry)
    noise_scales = add_noise!(registry, plan)
    add_single_group!(registry)

    order = Dict(group => index for (index, group) in enumerate(GROUP_ORDER))
    controllers = sort(registry.controllers; by = controller -> order[controller[:group]], alg = MergeSort)
    cases = Dict(ra => extended_cases(plan, ra) for ra in ETS_RAS)

    println("\nStudy entries (found / expected):")
    for (study, expected) in EXPECTED_ENTRIES
        found = count(entry -> entry[:study] == study, registry.entries)
        found == expected || problem!(registry, "Study $study has $found of $expected expected entries.")
        println(@sprintf("  %-20s %4d / %4d%s", study, found, expected, found == expected ? "" : "   <-- incomplete"))
    end
    println("\nJobs (one controller x 40 episodes each):")
    for group in GROUP_ORDER, ra in ETS_RAS
        count = sum(controller -> controller[:group] == group && controller[:ra] === ra, controllers; init = 0)
        count > 0 && println(@sprintf("  %-17s %-6s %4d jobs", group, ra, count))
    end
    episodes = sum(length(cases[controller[:ra]]) for controller in controllers)
    println(@sprintf("  total %d jobs, %d episodes", length(controllers), episodes))
    if !isempty(registry.problems)
        println("\n$(length(registry.problems)) problem(s):")
        foreach(problem -> println("  - ", problem), registry.problems)
        options.strict && error("Unresolved problems (--strict).")
    end
    for ra in ETS_RAS
        missing_bases = count(seed -> !isfile(base_path(options.root, ra, seed)), plan[ra].new_test_seeds)
        missing_bases > 0 && println("Note: $missing_bases of $ETS_NEW_BASES new $ra basis states do not exist yet ",
                                     "(run the base stage before the tests).")
    end
    options.preview && return println("\nPreview only; nothing written.")

    atomic_save(manifest_path(options.root);
        schema_version = 1, created_at = string(Dates.now()), plan, cases, controllers, entries = registry.entries,
        noise_channel_scales = something(noise_scales, Float64[]), noise_experiment_id = NOISE_EXPERIMENT_ID,
        problems = registry.problems, test_steps = ETS_TEST_STEPS, run_seed = ETS_RUN_SEED,
        selection_uses_test_data = false)
    open(jobs_file_path(options.root), "w") do io
        println(io, "job_id\tgroup\tra\tkind")
        for controller in controllers
            println(io, join((controller[:job_id], controller[:group], controller[:ra], controller[:kind]), '\t'))
        end
    end
    println("\nWrote $(manifest_path(options.root)) and $(jobs_file_path(options.root)).")
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main()
