module VaryingICRa1e4SparsityStudy

using Dates
using JLD2
using Printf
using SHA
using StableRNGs

export VARYING_SPARSITY_SCHEMA_VERSION, VARYING_SPARSITY_MASTER_SEED, VARYING_SPARSITY_UPDATES, VARYING_SPARSITY_BATCH_SIZE,
       VARYING_SPARSITY_VALIDATION_BATCH_SIZE, VARYING_SPARSITY_LEARNING_RATE, VARYING_SPARSITY_EVALUATION_INTERVAL,
       VARYING_SPARSITY_RESUME_INTERVAL, VARYING_SPARSITY_GARBAGE_COLLECTION_INTERVAL, VARYING_SPARSITY_REPLICATES,
       VARYING_SPARSITY_THRESHOLDS, VARYING_SPARSITY_QUALITY_THRESHOLD, VARYING_SPARSITY_CONFIGURATION_NAMES, VARYING_SPARSITY_STRENGTH_GRIDS,
       VARYING_SPARSITY_EXTENSION_GRIDS, VARYING_SPARSITY_EXTENSION_THRESHOLDS, VARYING_SPARSITY_EXTENSION_ANALYSIS,
       extension_variants, extension_thresholds,
       configuration, normalize_configuration, normalize_experiment_id, seed_plan, seed_plan_hash,
       selected_variants, resolved_thresholds, study_jobs, job_for, run_directory, analysis_directory,
       status_path, analysis_status_path, atomic_save, load_status, write_status!,
       canonical_string, fingerprint, strength_tag, expected_evaluation_updates

const VARYING_SPARSITY_SCHEMA_VERSION = 2
const VARYING_SPARSITY_MASTER_SEED = 20_260_851
const VARYING_SPARSITY_UPDATES = 100_000
const VARYING_SPARSITY_BATCH_SIZE = 100
const VARYING_SPARSITY_VALIDATION_BATCH_SIZE = 512
const VARYING_SPARSITY_LEARNING_RATE = 2e-4
const VARYING_SPARSITY_EVALUATION_INTERVAL = 25
const VARYING_SPARSITY_RESUME_INTERVAL = 100
const VARYING_SPARSITY_GARBAGE_COLLECTION_INTERVAL = 5
const VARYING_SPARSITY_REPLICATES = 1:3
const VARYING_SPARSITY_THRESHOLDS = (0.0, 0.003, 0.006, 0.012)
const VARYING_SPARSITY_QUALITY_THRESHOLD = 3e-2

function resolved_thresholds(values = Float64[])
    isempty(values) && return collect(VARYING_SPARSITY_THRESHOLDS)
    custom = sort!(unique(Float64.(values)))
    all(value -> isfinite(value) && value > 0, custom) || throw(ArgumentError(
        "Custom mask thresholds must be finite and positive; native threshold 0.0 is automatic.",
    ))
    return vcat(0.0, custom)
end

const VARYING_SPARSITY_CONFIGURATION_NAMES = (
    "go-gc", "go-sc", "gr-gc", "gr-sc",
    "group-lasso-gc", "group-lasso-sc", "growl-gc", "growl-sc",
)

const VARYING_SPARSITY_STRENGTH_GRIDS = Dict(
    "go-gc" => (0.008, 0.02, 0.05),                    # inherited Varying default: 0.025
    "go-sc" => (0.016, 0.04, 0.1),                     # inherited Varying default: 0.025
    "gr-gc" => (0.000024, 0.00006, 0.00015),           # inherited Varying default: 0.0001
    "gr-sc" => (0.000048, 0.00012, 0.0003),            # inherited Varying default: 0.0001
    "group-lasso-gc" => (0.000032, 0.00008, 0.0002),   # inherited Varying default: 0.00012
    "group-lasso-sc" => (0.000064, 0.00016, 0.0004),   # inherited Varying default: 0.00012
    "growl-gc" => (0.000048, 0.00012, 0.0003),         # inherited Varying default: 0.0004
    "growl-sc" => (0.000096, 0.00024, 0.0006),         # inherited Varying default: 0.0004
)

# Baseline extension (launch_tmux.sh --extension): additional strengths for the Group
# Lasso and GrOWL baselines whose selected candidates lay at the edge of the
# original grids. Only these strengths are trained; the extension analysis pools
# them with the original grid in `VARYING_SPARSITY_EXTENSION_ANALYSIS`, so the paper
# `analysis` directories stay untouched.
const VARYING_SPARSITY_EXTENSION_GRIDS = Dict(
    "group-lasso-gc" => (0.0005, 0.00125),
    "group-lasso-sc" => (0.001,),
    "growl-gc" => (0.00019, 0.00075),
)
# Nonzero mask thresholds of the original launch where it deviated from the
# defaults (growl-gc is launched with --threshold 0.02 0.04 0.08). Extension
# runs must reuse them so that original and extension strengths stay comparable.
const VARYING_SPARSITY_EXTENSION_THRESHOLDS = Dict(
    "growl-gc" => (0.02, 0.04, 0.08),
)
const VARYING_SPARSITY_EXTENSION_ANALYSIS = "analysis_extended"

const VARYING_SPARSITY_CONFIGURATIONS = Dict(
    "go-gc" => (method = :go, grouping = :grouped_channels, group_channels = true),
    "go-sc" => (method = :go, grouping = :separate_channels, group_channels = false),
    "gr-gc" => (method = :gr, grouping = :grouped_channels, group_channels = true),
    "gr-sc" => (method = :gr, grouping = :separate_channels, group_channels = false),
    "group-lasso-gc" => (method = :group_lasso, grouping = :grouped_channels, group_channels = true),
    "group-lasso-sc" => (method = :group_lasso, grouping = :separate_channels, group_channels = false),
    "growl-gc" => (method = :growl, grouping = :grouped_channels, group_channels = true),
    "growl-sc" => (method = :growl, grouping = :separate_channels, group_channels = false),
)

function normalize_configuration(value)::String
    name = lowercase(strip(string(value)))
    haskey(VARYING_SPARSITY_CONFIGURATIONS, name) || throw(ArgumentError(
        "Unknown Varying-IC sparsity configuration '$value'. Available: $(join(VARYING_SPARSITY_CONFIGURATION_NAMES, ", ")).",
    ))
    return name
end

configuration(value) = VARYING_SPARSITY_CONFIGURATIONS[normalize_configuration(value)]

function normalize_experiment_id(value)::String
    identifier = strip(string(value))
    occursin(r"^[A-Za-z0-9][A-Za-z0-9_-]*$", identifier) || throw(ArgumentError(
        "Experiment ID '$value' must contain only letters, digits, underscores, and hyphens.",
    ))
    return identifier
end

function seed_plan(replicate::Integer)
    replicate in VARYING_SPARSITY_REPLICATES || throw(ArgumentError("Replicate must be in 1:3."))
    planner = StableRNG(VARYING_SPARSITY_MASTER_SEED)
    apprentice_seed = 0
    batch_seed = 0
    for _ in 1:replicate
        apprentice_seed = rand(planner, 1:2_000_000_000)
        batch_seed = rand(planner, 1:2_000_000_000)
    end
    return (; replicate = Int(replicate), apprentice_seed, batch_seed)
end

function canonical_string(value)
    if value isa AbstractDict
        entries = sort!(collect(pairs(value)); by = pair -> string(first(pair)))
        return "{" * join((canonical_string(first(entry)) * ":" * canonical_string(last(entry)) for entry in entries), ",") * "}"
    elseif value isa NamedTuple
        return canonical_string(Dict(pairs(value)))
    elseif value isa Tuple || value isa AbstractVector || value isa AbstractRange
        return "[" * join(canonical_string.(collect(value)), ",") * "]"
    elseif value isa Symbol
        return ":" * string(value)
    elseif value isa AbstractString
        return repr(String(value))
    elseif value === nothing
        return "nothing"
    end
    return repr(value)
end

fingerprint(value) = bytes2hex(SHA.sha256(codeunits(canonical_string(value))))
seed_plan_hash(replicate::Integer) = fingerprint(seed_plan(replicate))

function strength_tag(strength::Real)
    value = Float64(strength)
    isfinite(value) && value > 0 || throw(ArgumentError("Strength must be finite and positive."))
    canonical = lowercase(@sprintf("%.12g", value))
    safe = replace(canonical, "." => "p", "+" => "", "-" => "m")
    return "s_" * safe
end

function selected_variants(selection = "all", strengths = Float64[])
    if lowercase(string(selection)) == "all"
        isempty(strengths) || throw(ArgumentError("Explicit strengths require exactly one --config."))
        return [(name = name, strength = strength) for name in VARYING_SPARSITY_CONFIGURATION_NAMES for strength in VARYING_SPARSITY_STRENGTH_GRIDS[name]]
    end
    name = normalize_configuration(selection)
    values = isempty(strengths) ? collect(VARYING_SPARSITY_STRENGTH_GRIDS[name]) : unique(Float64.(strengths))
    all(value -> isfinite(value) && value > 0, values) || throw(ArgumentError("Strengths must be finite and positive."))
    return [(name, strength = value) for value in values]
end

function extension_variants(selection = "all")
    names = if lowercase(string(selection)) == "all"
        [name for name in VARYING_SPARSITY_CONFIGURATION_NAMES if haskey(VARYING_SPARSITY_EXTENSION_GRIDS, name)]
    else
        name = normalize_configuration(selection)
        haskey(VARYING_SPARSITY_EXTENSION_GRIDS, name) || throw(ArgumentError(
            "Configuration '$name' has no extension grid. Available: $(join(sort!(collect(keys(VARYING_SPARSITY_EXTENSION_GRIDS))), ", ")).",
        ))
        [name]
    end
    rows = NamedTuple{(:name, :strength, :train), Tuple{String, Float64, Bool}}[]
    for name in names
        original = Float64.(collect(VARYING_SPARSITY_STRENGTH_GRIDS[name]))
        extension = Float64.(collect(VARYING_SPARSITY_EXTENSION_GRIDS[name]))
        isempty(intersect(original, extension)) || error("Extension strengths of $name repeat original strengths.")
        append!(rows, [(name = name, strength = value, train = false) for value in original])
        append!(rows, [(name = name, strength = value, train = true) for value in extension])
    end
    return rows
end

custom_extension_thresholds(name) = Float64.(collect(get(VARYING_SPARSITY_EXTENSION_THRESHOLDS, normalize_configuration(name), ())))
extension_thresholds(name) = resolved_thresholds(custom_extension_thresholds(name))

function job_for(experiment_id, configuration_name, strength::Real, replicate::Integer; updates::Integer = VARYING_SPARSITY_UPDATES)
    experiment = normalize_experiment_id(experiment_id)
    name = normalize_configuration(configuration_name)
    config = configuration(name)
    seeds = seed_plan(replicate)
    tag = strength_tag(strength)
    replicate_tag = @sprintf("r%02d", replicate)
    relative_path = joinpath(experiment, name, tag, replicate_tag)
    return (
        experiment_id = experiment,
        configuration = name,
        config...,
        regularization_strength = Float64(strength),
        strength_tag = tag,
        replicate = Int(replicate),
        seeds...,
        pairing_hash = seed_plan_hash(replicate),
        updates = Int(updates),
        id = "vs_$(experiment)_$(replace(name, "-" => "_"))_$(tag)_$(replicate_tag)",
        relative_path,
    )
end

function study_jobs(experiment_id, selection = "all", strengths = Float64[]; updates::Integer = VARYING_SPARSITY_UPDATES)
    return [
        job_for(experiment_id, variant.name, variant.strength, replicate; updates)
        for variant in selected_variants(selection, strengths)
        for replicate in VARYING_SPARSITY_REPLICATES
    ]
end

run_directory(results_root::AbstractString, job) = joinpath(abspath(results_root), job.relative_path)
analysis_directory(results_root::AbstractString, experiment_id, configuration_name, name::AbstractString = "analysis") =
    joinpath(abspath(results_root), normalize_experiment_id(experiment_id), normalize_configuration(configuration_name), name)
status_path(results_root::AbstractString, job) = joinpath(run_directory(results_root, job), "status.jld2")
analysis_status_path(results_root::AbstractString, experiment_id, configuration_name, name::AbstractString = "analysis") =
    joinpath(analysis_directory(results_root, experiment_id, configuration_name, name), "status.jld2")

function atomic_save(path::AbstractString; entries...)
    mkpath(dirname(path))
    temporary = path * ".tmp.$(getpid()).$(time_ns())"
    try
        JLD2.jldopen(temporary, "w") do file
            for (key, value) in pairs(entries)
                file[string(key)] = value
            end
        end
        mv(temporary, path; force = true)
    finally
        isfile(temporary) && rm(temporary; force = true)
    end
    return abspath(path)
end

function load_status(path::AbstractString)
    isfile(path) || return nothing
    return Dict{Symbol, Any}(Symbol(key) => value for (key, value) in JLD2.load(path))
end

function write_status!(path::AbstractString; entries...)
    return atomic_save(path; schema_version = VARYING_SPARSITY_SCHEMA_VERSION, entries...)
end

expected_evaluation_updates(updates::Integer = VARYING_SPARSITY_UPDATES) = collect(0:VARYING_SPARSITY_EVALUATION_INTERVAL:Int(updates))

end
