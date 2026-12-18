# Shared definitions of the extended Varying-IC test set.
#
# The extended test set keeps the two original test basis states of every
# Rayleigh number unchanged and adds eight new, independently seeded basis
# states generated exactly like the corpus states (VaryingICCorpus*.jl). Every
# basis state yields four test episodes (both mirror choices x offsets 0 and 20),
# so each controller is tested on 40 episodes per Rayleigh number.
#
# Case order: the eight original cases keep their original order and episode
# indices 1..8 (and therefore their original evaluation and noise seeds); the
# new cases follow as indices 9..40 in the same (base, mirror, offset) order.
#
# This module is environment-free: it never includes a run file. Workers
# include Expert_Apprentice.jl themselves and then call `augment_test_corpus!`.
module ExtendedTestSet

using Dates
using JLD2
using Printf
using Random
using SHA
using StableRNGs
using UUIDs

export ETS_RAS, ETS_NEW_BASES, ETS_TEST_STEPS, ETS_RUN_SEED, ETS_PROJECT_ROOT, ETS_DIRECTORY,
       ra_info, normalize_ra, output_root, base_directory, base_path, seed_plan_path,
       load_or_create_seed_plan, compute_seed_plan, extended_cases, load_new_bases,
       augment_test_corpus!, relocate, project_relative, file_sha256, atomic_save, symbolize,
       manifest_path, jobs_file_path, job_directory, episode_path, job_result_path,
       done_directory, load_manifest, results_directory, ETS_STAGES

const ETS_SCHEMA_VERSION = 1
const ETS_RAS = (:ra1e4, :ra5e4, :ra1e5)
const ETS_NEW_BASES = 8
const ETS_TEST_STEPS = 200
const ETS_OFFSETS = (0, 20)
const ETS_MIRRORS = (false, true)
# Seeds of the new basis states are drawn from StableRNG(ETS_SEED_MASTER + k)
# with k = 1, 2, 3 for ra1e4, ra5e4, ra1e5, using the corpus distribution
# rand(rng, 1:typemax(Int32)) and rejecting every seed of the three existing
# corpora (all splits) and every seed drawn before.
const ETS_SEED_MASTER = 20_261_215
# Run seed for the included run file. The test episodes are deterministic and
# do not depend on it; it only initializes the throw-away fresh MAT.
const ETS_RUN_SEED = 600_600

const ETS_DIRECTORY = @__DIR__
const ETS_PROJECT_ROOT = normpath(joinpath(@__DIR__, ".."))
const ETS_STUDY_DIRECTORIES = (
    "Baselines", "Expert_Apprentice_Distillation", "Extended_Test_Set", "FixedIC_Ra1e4_Sparsity",
    "GO_Sensitivity", "Higher_Ra_Study", "Noise_Study", "Simple_NNA_Study", "Single_Group_Study",
    "VaryingIC_Corpus", "VaryingIC_Ra1e4_Sparsity",
)

function ra_info(ra)
    tag = normalize_ra(ra)
    corpus_directory = joinpath(ETS_PROJECT_ROOT, "VaryingIC_Corpus")
    higher_ra = joinpath(ETS_PROJECT_ROOT, "Higher_Ra_Study")
    if tag === :ra1e4
        return (
            tag, index = 1, rayleigh = 1.0e4,
            # Protocol name of Single_Group_Study / the distillation code for this setting.
            protocol = :varying,
            corpus_code = joinpath(corpus_directory, "VaryingICCorpus.jl"),
            corpus_data = joinpath(corpus_directory, "varying_ic_corpus.jld2"),
            run_file = joinpath(ETS_PROJECT_ROOT, "Run_Files", "VaryingIC_MAT.jl"),
            expert = joinpath(ETS_PROJECT_ROOT, "Expert_Apprentice_Distillation", "experts", "varying", "agent.jld2"),
            expert_baseline = joinpath(ETS_PROJECT_ROOT, "Baselines", "results", "varying", "expert.jld2"),
            unactuated_baseline = joinpath(ETS_PROJECT_ROOT, "Baselines", "results", "varying", "unactuated.jld2"),
            # VaryingICRa1e4SparsityStudy.VARYING_SPARSITY_MASTER_SEED (also Simple-NNA and Single_Group_Study).
            evaluation_seed_base = 20_260_851,
        )
    end
    name = tag === :ra5e4 ? "Ra5e4" : "Ra1e5"
    return (
        tag, index = tag === :ra5e4 ? 2 : 3, rayleigh = tag === :ra5e4 ? 5.0e4 : 1.0e5,
        protocol = tag,
        corpus_code = joinpath(corpus_directory, "VaryingICCorpus_$name.jl"),
        corpus_data = joinpath(corpus_directory, "varying_ic_corpus_$name.jld2"),
        run_file = joinpath(ETS_PROJECT_ROOT, "Run_Files", "VaryingIC_MAT_$name.jl"),
        expert = joinpath(higher_ra, "experts", string(tag), "expert.jld2"),
        expert_baseline = joinpath(higher_ra, "Baselines", string(tag), "expert.jld2"),
        unactuated_baseline = joinpath(higher_ra, "Baselines", string(tag), "unactuated.jld2"),
        # HigherRaGOStudy.HR_MASTER_SEED.
        evaluation_seed_base = 20_260_904,
    )
end

function normalize_ra(value)::Symbol
    tag = Symbol(lowercase(string(value)))
    tag = get(Dict(:varying => :ra1e4, :ra10000 => :ra1e4, :ra50000 => :ra5e4, :ra100000 => :ra1e5), tag, tag)
    tag in ETS_RAS || throw(ArgumentError("Rayleigh setting must be one of $(join(ETS_RAS, ", ")), got '$value'."))
    return tag
end

# All generated data live below the output root (default: this folder). The
# local mini-test passes a scratch directory instead.
output_root(value = nothing) = abspath(isnothing(value) || isempty(string(value)) ?
    get(ENV, "ETS_OUTPUT_ROOT", ETS_DIRECTORY) : string(value))

base_directory(root, ra) = joinpath(root, "bases", string(normalize_ra(ra)))
base_path(root, ra, seed::Integer) = joinpath(base_directory(root, ra), "base_$(Int(seed)).jld2")
seed_plan_path(root) = joinpath(root, "bases", "seed_plan.jld2")
# Result stages. The main stage ("") lives directly in results/; a named stage
# such as "seed_replicates" keeps its own manifest, jobs, queue and summary in
# results/<stage>/ and never touches the main results.
const ETS_STAGES = ("", "seed_replicates")
function results_directory(root, stage = "")
    stage = string(stage)
    stage in ETS_STAGES || throw(ArgumentError("Unknown result stage '$stage'."))
    return isempty(stage) ? joinpath(root, "results") : joinpath(root, "results", stage)
end
manifest_path(root; stage = "") = joinpath(results_directory(root, stage), "manifest.jld2")
jobs_file_path(root; stage = "") = joinpath(results_directory(root, stage), "jobs.tsv")
job_directory(root, job_id; stage = "") = joinpath(results_directory(root, stage), "jobs", string(job_id))
episode_path(root, job_id, index::Integer; stage = "") =
    joinpath(job_directory(root, job_id; stage), "episodes", @sprintf("episode_%02d.jld2", index))
job_result_path(root, job_id; stage = "") = joinpath(job_directory(root, job_id; stage), "result.jld2")
done_directory(root; stage = "") = joinpath(results_directory(root, stage), "queue", "done")

file_sha256(path::AbstractString) = open(path, "r") do io
    bytes2hex(SHA.sha256(io))
end

symbolize(value::AbstractDict) = Dict{Symbol, Any}(Symbol(key) => item for (key, item) in value)
symbolize(value::NamedTuple) = Dict{Symbol, Any}(pairs(value))

function atomic_save(path::AbstractString; entries...)
    mkpath(dirname(path))
    temporary = joinpath(dirname(path), ".$(basename(path)).$(getpid()).$(uuid4()).tmp")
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

"""
    project_relative(path)

Path below the repository root, for artifacts written by this or another
checkout: everything from the first component that is a study directory of this
checkout. Paths without such a component are returned unchanged.
"""
function project_relative(path)
    normalized = replace(string(path), '\\' => '/')
    root = rstrip(replace(ETS_PROJECT_ROOT, '\\' => '/'), '/') * "/"
    startswith(normalized, root) && return normalized[ncodeunits(root) + 1:end]
    components = split(normalized, '/')
    position = findlast(name -> !isempty(name) && name in ETS_STUDY_DIRECTORIES, components)
    isnothing(position) && return normalized
    return join(components[position:end], '/')
end

"""
    relocate(path)

Result artifacts store absolute paths of the machine that wrote them. Return the
path itself if it exists, otherwise the same path below this checkout.
"""
function relocate(path)
    path = string(path)
    (isfile(path) || isdir(path)) && return path
    return joinpath(ETS_PROJECT_ROOT, split(project_relative(path), '/')...)
end

function corpus_seeds(path)
    corpus = JLD2.load(path, "corpus")
    split_seeds(split) = sort!(Int.(collect(keys(haskey(corpus, split) ? corpus[split] : corpus[string(split)]))))
    return (train = split_seeds(:train), validation = split_seeds(:validation), test = split_seeds(:test))
end

"""
    compute_seed_plan()

Deterministic seeds of the eight new test basis states per Rayleigh number.
They collide with no seed of any split of the three existing corpora and with
no other new seed.
"""
function compute_seed_plan()
    existing = Dict(ra => corpus_seeds(ra_info(ra).corpus_data) for ra in ETS_RAS)
    used = Set{Int}()
    for ra in ETS_RAS, split in (:train, :validation, :test)
        union!(used, getfield(existing[ra], split))
    end
    plan = Dict{Symbol, Any}()
    for ra in ETS_RAS
        info = ra_info(ra)
        rng = StableRNG(ETS_SEED_MASTER + info.index)
        new_seeds = Int[]
        while length(new_seeds) < ETS_NEW_BASES
            seed = rand(rng, 1:typemax(Int32))
            seed in used && continue
            push!(used, seed)
            push!(new_seeds, seed)
        end
        plan[ra] = (
            original_test_seeds = existing[ra].test,
            new_test_seeds = new_seeds,
            corpus_data = info.corpus_data,
            corpus_sha256 = file_sha256(info.corpus_data),
        )
    end
    return plan
end

function load_or_create_seed_plan(root; create::Bool = true)
    path = seed_plan_path(root)
    computed = compute_seed_plan()
    if isfile(path)
        stored = JLD2.load(path, "plan")
        for ra in ETS_RAS
            stored[ra].original_test_seeds == computed[ra].original_test_seeds &&
                stored[ra].new_test_seeds == computed[ra].new_test_seeds ||
                error("Stored seed plan $path differs from the recomputed plan for $ra.")
        end
        return stored
    end
    create || error("Seed plan is missing: $path. Run generate_test_bases.jl --plan first.")
    atomic_save(path; schema_version = ETS_SCHEMA_VERSION, plan = computed, seed_master = ETS_SEED_MASTER,
                new_bases_per_ra = ETS_NEW_BASES, created_at = string(Dates.now()))
    return computed
end

"""
    extended_cases(plan, ra)

The 40 test cases of one Rayleigh number. Indices 1..8 are the original
cases in the order of the original terminal tests, so that their evaluation
seeds (`evaluation_seed_base + index`) and the Noise-Study noise seeds stay
unchanged. Indices 9..40 are the new basis states in sorted seed order.
"""
function extended_cases(plan, ra)
    tag = normalize_ra(ra)
    info = ra_info(tag)
    entry = plan[tag]
    cases = NamedTuple[]
    for (group, seeds) in ((:original, sort(entry.original_test_seeds)), (:new, sort(entry.new_test_seeds)))
        for choice in vec([(base_seed, mirror, offset) for base_seed in seeds, mirror in ETS_MIRRORS, offset in ETS_OFFSETS])
            index = length(cases) + 1
            push!(cases, (
                index, split = :test, base_seed = choice[1], mirror = choice[2], offset = choice[3],
                original = group === :original,
                evaluation_seed = info.evaluation_seed_base + index,
                case_id = "base_$(choice[1])_mirror_$(choice[2] ? 1 : 0)_offset_$(choice[3])",
            ))
        end
    end
    length(cases) == 4 * (length(entry.original_test_seeds) + ETS_NEW_BASES) || error("Unexpected case count.")
    return cases
end

function load_new_bases(root, plan, ra)
    tag = normalize_ra(ra)
    info = ra_info(tag)
    snapshots = Dict{Int, Any}()
    for seed in plan[tag].new_test_seeds
        path = base_path(root, tag, seed)
        isfile(path) || error("New test basis state is missing: $path. Run the base stage first.")
        loaded = JLD2.load(path)
        Int(loaded["seed"]) == seed || error("Seed mismatch in $path.")
        Float64(loaded["rayleigh"]) == info.rayleigh || error("Rayleigh mismatch in $path.")
        snapshots[seed] = loaded["snapshot"]
    end
    return snapshots
end

"""
    augment_test_corpus!(corpus, root, plan, ra)

Add the new basis states to the in-memory test split of the corpus that the
included run file loaded. Nothing is written to the corpus file.
"""
function augment_test_corpus!(corpus, root, plan, ra)
    tag = normalize_ra(ra)
    entry = plan[tag]
    sort!(Int.(collect(keys(corpus[:test])))) == sort(entry.original_test_seeds) ||
        error("Loaded test split does not contain exactly the original test bases of $tag.")
    for seed in entry.new_test_seeds, split in (:train, :validation, :test)
        haskey(corpus[split], seed) && error("New seed $seed already exists in split $split.")
    end
    for (seed, snapshot) in load_new_bases(root, plan, tag)
        corpus[:test][seed] = snapshot
    end
    length(corpus[:test]) == length(entry.original_test_seeds) + ETS_NEW_BASES || error("Test split augmentation failed.")
    return corpus
end

function load_manifest(root; stage = "")
    path = manifest_path(root; stage)
    isfile(path) || error("Manifest is missing: $path. Run prepare_manifest.jl first.")
    return JLD2.load(path)
end

end
