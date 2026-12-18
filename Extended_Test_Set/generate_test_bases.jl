# Corpus worker of the extended Varying-IC test set.
#
#   julia --project=. Extended_Test_Set/generate_test_bases.jl --plan
#   julia --project=. Extended_Test_Set/generate_test_bases.jl --ra ra1e4 --index 3
#
# --plan writes (or verifies) bases/seed_plan.jld2 and prints the seeds.
# --verify-original --ra R regenerates the first original test basis state of R
# with the same generator and reports its deviation from the stored corpus
# snapshot (nothing is written).
# --ra/--index generates the index-th new basis state (1..8) of one Rayleigh
# number with the unchanged corpus generator of that Rayleigh number
# (VaryingIC_Corpus/VaryingICCorpus*.jl: Gaussian perturbation 0.2, spin-up to
# t = 300, same grid, solver and time step) and stores it atomically in
# bases/<ra>/base_<seed>.jld2. The corpus files themselves are never written.
using Dates
using JLD2
using Printf

include(joinpath(@__DIR__, "ExtendedTestSet.jl"))
using .ExtendedTestSet

function parse_options(arguments)
    values = Dict{String, Any}("ra" => nothing, "index" => nothing, "output_root" => nothing,
                               "done_file" => nothing, "plan" => false, "verify_original" => false)
    index = 1
    while index <= length(arguments)
        argument = arguments[index]
        if argument in ("--plan", "--verify-original")
            values[replace(argument[3:end], "-" => "_")] = true
            index += 1
            continue
        end
        key = replace(replace(argument, r"^--" => ""), "-" => "_")
        haskey(values, key) && index < length(arguments) || error("Invalid argument $argument.")
        values[key] = arguments[index + 1]
        index += 2
    end
    root = output_root(values["output_root"])
    values["plan"] && return (; plan_only = true, root)
    values["verify_original"] && return (; plan_only = false, verify = true, root, ra = normalize_ra(values["ra"]))
    (isnothing(values["ra"]) || isnothing(values["index"])) && error("--ra and --index are required (or --plan).")
    base_index = parse(Int, values["index"])
    1 <= base_index <= ETS_NEW_BASES || error("--index must be in 1:$ETS_NEW_BASES.")
    done_file = isnothing(values["done_file"]) ? nothing : abspath(string(values["done_file"]))
    return (; plan_only = false, verify = false, root, ra = normalize_ra(values["ra"]), base_index, done_file)
end

function mark_done(options, path)
    isnothing(options.done_file) && return
    mkpath(dirname(options.done_file))
    write(options.done_file, path * "\n")
end

function main(arguments = ARGS)
    options = parse_options(arguments)
    # Only --plan may create the plan, so parallel workers never race on it.
    plan = load_or_create_seed_plan(options.root; create = options.plan_only)
    if options.plan_only
        for ra in ETS_RAS
            println("$ra: original test seeds $(plan[ra].original_test_seeds), new test seeds $(plan[ra].new_test_seeds)")
        end
        println("Seed plan: $(seed_plan_path(options.root))")
        return
    end
    info = ra_info(options.ra)
    options.verify && return verify_original(options, plan, info)
    seed = plan[options.ra].new_test_seeds[options.base_index]
    path = base_path(options.root, options.ra, seed)
    if isfile(path)
        println("Basis state already exists: $path")
        mark_done(options, path)
        return
    end
    # The corpus generator of this Rayleigh number (loads its corpus read-only).
    include(info.corpus_code)
    corpus = Base.invokelatest(() -> CORPUS)
    rayleigh = Base.invokelatest(() -> RA)
    Float64(rayleigh) == info.rayleigh || error("Corpus code $(info.corpus_code) has Ra=$rayleigh.")
    sort!(Int.(collect(keys(corpus[:test])))) == sort(plan[options.ra].original_test_seeds) ||
        error("Corpus test seeds differ from the seed plan.")
    any(haskey(corpus[split], seed) for split in (:train, :validation, :test)) &&
        error("Seed $seed already belongs to the corpus.")
    println(@sprintf("Generating %s new test basis %d/%d (seed %d, Ra=%.0e)", options.ra, options.base_index,
                     ETS_NEW_BASES, seed, info.rayleigh))
    started = time()
    snapshot = Base.invokelatest(() -> generate_basis_snapshot(seed; show_progress = true))
    atomic_save(path;
        schema_version = 1, seed, ra = options.ra, rayleigh = info.rayleigh, base_index = options.base_index,
        snapshot, simulation_config = Base.invokelatest(() -> SIMULATION_CONFIG),
        corpus_code = info.corpus_code, corpus_code_sha256 = file_sha256(info.corpus_code),
        corpus_data_sha256 = file_sha256(info.corpus_data), elapsed_seconds = time() - started,
        created_at = string(Dates.now()))
    println(@sprintf("Saved %s (%.0f s, t = %.2f, iteration %d)", path, time() - started,
                     snapshot[:simulation_time], snapshot[:iteration]))
    mark_done(options, path)
end

function verify_original(options, plan, info)
    include(info.corpus_code)
    seed = first(plan[options.ra].original_test_seeds)
    stored = Base.invokelatest(() -> CORPUS[:test][seed])
    println("Regenerating original $(options.ra) test basis $seed ...")
    snapshot = Base.invokelatest(() -> generate_basis_snapshot(seed; show_progress = false))
    for field in (:u, :w, :b)
        difference = maximum(abs.(Float64.(snapshot[field]) .- Float64.(stored[field])))
        println(@sprintf("  %s: max |regenerated - corpus| = %.3e (max |corpus| = %.3f)", field, difference,
                         maximum(abs.(stored[field]))))
    end
    println("  iteration $(snapshot[:iteration]) (corpus $(stored[:iteration])), ",
            "time $(snapshot[:simulation_time]) (corpus $(stored[:simulation_time]))")
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main()
