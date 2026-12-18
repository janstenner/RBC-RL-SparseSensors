using Dates

include(joinpath(@__DIR__, "VaryingICRa1e4SparsityStudy.jl"))
using .VaryingICRa1e4SparsityStudy

function parse_arguments(arguments)
    output = nothing
    experiment_id = nothing
    selection = "all"
    strengths = Float64[]
    thresholds = Float64[]
    results_root = joinpath(@__DIR__, "results")
    print_variants = false
    extension = false
    index = 1
    while index <= length(arguments)
        argument = arguments[index]
        argument == "--help" && begin
            println("Usage: prepare_manifest.jl [--print-variants] [--output PATH --experiment-id ID] [--config all|NAME] [--strength VALUE ...] [--threshold VALUE ...] [--results-dir PATH] [--extension]")
            return nothing
        end
        if argument == "--print-variants"
            print_variants = true
            index += 1
            continue
        end
        if argument == "--extension"
            extension = true
            index += 1
            continue
        end
        index == length(arguments) && error("Missing value after $argument.")
        value = arguments[index + 1]
        if argument == "--output"
            output = value
        elseif argument == "--experiment-id"
            experiment_id = value
        elseif argument == "--config"
            selection = value
        elseif argument == "--strength"
            push!(strengths, parse(Float64, value))
        elseif argument == "--threshold"
            push!(thresholds, parse(Float64, value))
        elseif argument == "--results-dir"
            results_root = value
        else
            error("Unknown option '$argument'.")
        end
        index += 2
    end
    extension && (!isempty(strengths) || !isempty(thresholds)) && error(
        "--extension uses the configured extension grid and default thresholds; omit --strength and --threshold.",
    )
    if print_variants
        lowercase(string(selection)) == "all" && !isempty(thresholds) && error(
            "Explicit mask thresholds require exactly one --config.",
        )
        return (; output = nothing, experiment_id = nothing, selection, strengths, thresholds,
                results_root = abspath(results_root), print_variants, extension)
    end
    isnothing(output) && error("--output is required.")
    isnothing(experiment_id) && error("--experiment-id is required.")
    lowercase(string(selection)) == "all" && !isempty(thresholds) && error(
        "Explicit mask thresholds require exactly one --config.",
    )
    return (; output = abspath(output), experiment_id = normalize_experiment_id(experiment_id),
            selection, strengths, thresholds, results_root = abspath(results_root), print_variants, extension)
end

function prepare_manifest(options)
    variants, jobs = if options.extension
        trained = [(name = row.name, strength = row.strength) for row in extension_variants(options.selection) if row.train]
        trained, [job_for(options.experiment_id, variant.name, variant.strength, replicate)
                  for variant in trained for replicate in VARYING_SPARSITY_REPLICATES]
    else
        selected_variants(options.selection, options.strengths),
        study_jobs(options.experiment_id, options.selection, options.strengths)
    end
    thresholds = resolved_thresholds(options.thresholds)
    length(unique(job.id for job in jobs)) == length(jobs) || error("Duplicate Varying-IC sparsity run IDs.")
    length(unique(job.relative_path for job in jobs)) == length(jobs) || error("Duplicate Varying-IC sparsity run paths.")
    atomic_save(
        options.output;
        schema_version = VARYING_SPARSITY_SCHEMA_VERSION,
        experiment = :varying_sparsity_regularizer_comparison,
        experiment_id = options.experiment_id,
        protocol = :varying,
        training_data_split = :train,
        validation_data_split = :validation,
        terminal_data_split = :test,
        master_seed = VARYING_SPARSITY_MASTER_SEED,
        seed_plan = [seed_plan(replicate) for replicate in VARYING_SPARSITY_REPLICATES],
        threshold_values = thresholds,
        threshold_mode = :absolute,
        threshold_importance_mode = :max_input_l1,
        threshold_group_aggregation = :maximum,
        threshold_minimum_active_groups = 1,
        extension = options.extension,
        extension_pooled_variants = options.extension ? extension_variants(options.selection) : nothing,
        extension_threshold_values = options.extension ?
            Dict(variant.name => extension_thresholds(variant.name) for variant in variants) : nothing,
        variants,
        jobs,
        results_root = options.results_root,
        created_at = string(Dates.now()),
    )
    return (variants, jobs)
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    options = parse_arguments(ARGS)
    if !isnothing(options)
        if options.print_variants && options.extension
            # Third column: train = new extension strength, pool = existing original-grid strength.
            # Fourth column: comma-separated custom mask thresholds of the original launch (may be empty).
            for row in extension_variants(options.selection)
                custom = join(VaryingICRa1e4SparsityStudy.custom_extension_thresholds(row.name), ",")
                println("$(row.name)\t$(row.strength)\t$(row.train ? "train" : "pool")\t$custom")
            end
        elseif options.print_variants
            for variant in selected_variants(options.selection, options.strengths)
                println("$(variant.name)\t$(variant.strength)")
            end
        else
            variants, jobs = prepare_manifest(options)
            println("Wrote $(length(jobs)) training jobs for $(length(variants)) Varying-IC sparsity variant(s).")
        end
    end
end
