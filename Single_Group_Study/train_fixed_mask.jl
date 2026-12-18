# Distills one apprentice from the dense MAT expert with a fixed input mask.
#
# The mask consists of overlap-consistent GC or SC groups and stays fixed for
# the whole run. No regularizer and no proximal step are used. The training
# data, batch size, learning rate, validation corpus, and validation metric
# (autoregressive expert-action MSE) are those of the Fixed-IC/Varying-IC sparsity runs.
# --architecture mat (default) trains the MAT apprentice; --architecture ippo
# trains the parameter-matched, parameter-sharing dense apprentice with the
# IPPO actor layout of the Simple-NNA (dense-apprentice) study, with the same
# seeds, data, and budget. Its validation MSE is the plain per-agent MSE
# (no autoregression), exactly as in that study.
#
# --pe-channel T|w|u (PE-shift scan) moves the positional encoding, which the
# stored corpus carries on the temperature channel, to the given channel before
# the local windows are built (SingleGroupStudy.shift_pe_global!). Results go to
# results/<protocol>[_ippo]_pe_<channel>/. Before training, the shifted data
# path is checked: with T it reproduces the original observations bit for bit
# (PEShift.jl). Without --pe-channel nothing changes.
#
# Stopping rule: if a target validation MSE is given, training stops after
# ceil((1 + extra_fraction) * U) updates, where U is the first validated update
# with MSE <= target. Without a target, or if the target is never reached,
# training runs for --max-updates updates.
#
# Examples (from the OceananigansTest project root):
#   julia --project=. Single_Group_Study/train_fixed_mask.jl --protocol varying --selected go-gc
#   julia --project=. Single_Group_Study/train_fixed_mask.jl --protocol varying --selected gr-sc
#   julia --project=. Single_Group_Study/train_fixed_mask.jl --protocol varying --grouping sc --group 23
#   julia --project=. Single_Group_Study/train_fixed_mask.jl --protocol varying --architecture ippo --grouping sc --group 23 --pe-channel w
using Dates
using JLD2
using Printf
using StableRNGs
using Statistics

include(joinpath(@__DIR__, "SingleGroupStudy.jl"))
using .SingleGroupStudy
include(joinpath(@__DIR__, "PEShift.jl"))

const RM_PROJECT_ROOT = normpath(joinpath(@__DIR__, ".."))
const RM_DISTILLATION_DIRECTORY = joinpath(RM_PROJECT_ROOT, "Expert_Apprentice_Distillation")
const RM_DEFAULT_RESULTS_ROOT = joinpath(@__DIR__, "results")

function usage(io::IO = stdout)
    println(io, """
    Fixed-mask apprentice distillation.

    Usage:
      julia --project=. Single_Group_Study/train_fixed_mask.jl --protocol fixed|varying|ra5e4|ra1e5
          (--selected CONFIG | --grouping gc|sc --group INDEX [--group INDEX ...])
          [--target-mse VALUE] [--extra-fraction 0.5] [--replicate 1|2|3]
          [--max-updates N] [--evaluation-interval N] [--save-interval N]
          [--results-dir PATH] [--done-file PATH] [--overwrite] [--architecture mat|ippo]
          [--pe-channel T|w|u]

    --selected CONFIG (fixed|varying only) uses the frozen Fixed-IC/Varying-IC sparsity candidate of CONFIG (go-gc,
    go-sc, gr-gc, gr-sc, ...). Its validation MSE is the default target and its
    replicate the default seed replicate.
    Without a target the run performs exactly --max-updates updates.
    --done-file PATH is created after a complete run; the queue scheduler uses
    it to skip finished jobs without starting Julia.
    --pe-channel moves the positional encoding from temperature to the given
    channel (PE-shift scan; results in results/<protocol>[_ippo]_pe_<channel>).
    """)
end

function parse_options(arguments)
    values = Dict{String, Any}(
        "protocol" => nothing, "selected" => nothing, "grouping" => nothing,
        "target_mse" => nothing, "extra_fraction" => "0.5", "replicate" => nothing,
        "max_updates" => nothing, "evaluation_interval" => nothing, "save_interval" => "1000",
        "results_dir" => RM_DEFAULT_RESULTS_ROOT, "done_file" => nothing, "overwrite" => false,
        "architecture" => "mat", "pe_channel" => nothing,
    )
    groups = Int[]
    index = 1
    while index <= length(arguments)
        argument = arguments[index]
        if argument == "--help"
            usage()
            return nothing
        elseif argument == "--overwrite"
            values["overwrite"] = true
            index += 1
            continue
        end
        startswith(argument, "--") && index < length(arguments) || error("Invalid or incomplete argument '$argument'.")
        key = replace(argument[3:end], "-" => "_")
        if key == "group"
            push!(groups, parse(Int, arguments[index + 1]))
        else
            haskey(values, key) || error("Unknown option '$argument'.")
            values[key] = arguments[index + 1]
        end
        index += 2
    end

    isnothing(values["protocol"]) && error("--protocol is required.")
    protocol = SingleGroupStudy.normalize_protocol(values["protocol"])
    settings = PROTOCOL_SETTINGS[protocol]

    selection = nothing
    if !isnothing(values["selected"])
        isempty(groups) && isnothing(values["grouping"]) || error("--selected cannot be combined with --grouping/--group.")
        selection = selected_candidate(protocol, lowercase(string(values["selected"])))
        grouping = selection.grouping
        groups = selection.groups
    else
        isnothing(values["grouping"]) && error("--grouping is required without --selected.")
        grouping = SingleGroupStudy.normalize_grouping(values["grouping"])
        isempty(groups) && error("At least one --group is required without --selected.")
    end
    groups = sort!(unique(groups))
    all(group -> 1 <= group <= group_count(grouping), groups) || error("Group indices must be in 1:$(group_count(grouping)).")

    target_mse = if !isnothing(values["target_mse"])
        parse(Float64, values["target_mse"])
    elseif !isnothing(selection)
        selection.validation_mse
    else
        nothing
    end
    isnothing(target_mse) || (isfinite(target_mse) && target_mse > 0) || error("--target-mse must be positive.")

    replicate = if !isnothing(values["replicate"])
        parse(Int, values["replicate"])
    elseif !isnothing(selection)
        selection.replicate
    else
        1
    end

    extra_fraction = parse(Float64, values["extra_fraction"])
    extra_fraction >= 0 || error("--extra-fraction must be nonnegative.")
    max_updates = isnothing(values["max_updates"]) ? settings.max_updates : parse(Int, values["max_updates"])
    evaluation_interval = isnothing(values["evaluation_interval"]) ? settings.evaluation_interval :
                          parse(Int, values["evaluation_interval"])
    save_interval = parse(Int, values["save_interval"])
    max_updates > 0 && evaluation_interval > 0 && save_interval > 0 || error("Update counts must be positive.")

    label = length(groups) == 1 ? group_label(grouping, only(groups)) :
            "$(grouping)_groups_" * join(groups, "-")
    isnothing(selection) || (label = "selected_$(selection.configuration)__" * label)
    architecture = normalize_architecture(values["architecture"])
    pe_channel = isnothing(values["pe_channel"]) ? nothing : normalize_pe_channel(values["pe_channel"])
    subdirectory = isnothing(pe_channel) ? results_subdirectory(protocol, architecture) :
                   pe_results_subdirectory(protocol, architecture, pe_channel)
    directory = joinpath(abspath(string(values["results_dir"])), subdirectory, label, @sprintf("r%02d", replicate))

    return (
        protocol, architecture, settings, grouping, groups, selection, target_mse, extra_fraction, replicate,
        seeds = seed_plan(protocol, replicate), max_updates, evaluation_interval, save_interval,
        label, directory, pe_channel, overwrite = Bool(values["overwrite"]),
        done_file = isnothing(values["done_file"]) ? nothing : abspath(string(values["done_file"])),
    )
end

function configure_environment!(options)
    # Higher-Ra protocols use the Varying-IC corpus code with their own run file,
    # expert, and distillation shards (as Higher_Ra_Study/GO_GR_Study does).
    protocol = string(options.settings.distillation_protocol)
    sources = protocol_sources(options.protocol)
    ENV["DISTILLATION_PROTOCOL"] = protocol
    ENV["DISTILLATION_APPRENTICE_ARCHITECTURE"] = architecture_environment(options.architecture)
    ENV["DISTILLATION_AUTOLOAD_PROTOCOL"] = protocol
    ENV["DISTILLATION_SKIP_AUTOLOAD"] = "false"
    ENV["DISTILLATION_GROUP_CHANNELS"] = string(options.grouping === :gc)
    ENV["REVISION_RUN_SEED"] = string(options.seeds.apprentice_seed)
    isnothing(sources.run_file) || (ENV["DISTILLATION_RUN_FILE"] = sources.run_file)
    ENV["DISTILLATION_$(uppercase(protocol))_EXPERT_PATH"] = sources.expert
    ENV["DISTILLATION_WORKER_DIRECTORY"] = sources.worker_directory
    ENV["DISTILLATION_ALLOW_FRESH_EXPERT"] = "false"
    ENV["REVISION_RUN_DIRECTORY"] = joinpath(options.directory, "runtime")
    ENV["DISTILLATION_OUTPUT_DIRECTORY"] = joinpath(options.directory, "apprentice_output")
    return nothing
end

# --- Everything below runs after Expert_Apprentice.jl has been included. ---

function build_fixed_mask(options)
    row_groups = regularizer_groups(apprentice; group_rows_by_overlap = true, group_channels = options.grouping === :gc)
    length(row_groups) == group_count(options.grouping) || error("Unexpected number of $(options.grouping) groups.")
    for group in options.groups
        sort(row_groups[group]) == group_local_indices(options.grouping, group) || error(
            "Group $group of get_row_groups does not match the documented (channel, phase, row) layout.",
        )
    end
    active_groups = falses(length(row_groups))
    active_groups[options.groups] .= true
    mask = local_input_mask(row_groups, active_groups, size(env.state, 1))
    if !isnothing(options.selection)
        mask == options.selection.mask || error("Rebuilt mask differs from the frozen selected mask.")
    end
    global_mask = global_input_mask(mask)
    return (; mask, active_groups, global_mask, active_inputs = count(global_mask), local_active_inputs = count(!iszero, mask))
end

# Dense apprentice: same step as train_apprentice! for SimpleNNAPolicy. (The
# type exists only after Expert_Apprentice.jl is included, so no method
# signature may name it.)
function dense_training_step!(model, observations, expert_actions)
    batch_loss = Ref(NaN)
    model_gradient = only(Flux.gradient(model) do trial_model
        loss = mean(abs2, trial_model.mean_network(observations) .- expert_actions)
        Zygote.ignore() do
            batch_loss[] = Float64(loss)
        end
        return loss
    end)
    Flux.update!(model.optimizer_state, model, model_gradient)
    return batch_loss[]
end

function training_step!(model, observations, expert_actions)
    model isa SimpleNNAPolicy && return dense_training_step!(model, observations, expert_actions)
    batch_loss = Ref(NaN)
    encoder_gradient, decoder_gradient = Flux.gradient(model.encoder, model.decoder) do trial_encoder, trial_decoder
        representation, _ = trial_encoder(observations)
        action_dimension = size(trial_decoder.embedding.weight, 2)
        shifted_actions = cat(
            zeros(Float32, action_dimension, 1, size(observations, 3)),
            expert_actions[:, 1:end-1, :];
            dims = 2,
        )
        predicted_actions, _ = trial_decoder(shifted_actions, representation)
        loss = mean(abs2, predicted_actions .- expert_actions)
        Zygote.ignore() do
            batch_loss[] = Float64(loss)
        end
        return loss
    end
    Flux.update!(model.encoder_state_tree, model.encoder, encoder_gradient)
    Flux.update!(model.decoder_state_tree, model.decoder, decoder_gradient)
    return batch_loss[]
end

function save_progress!(options, fixed_mask, history; status, model = nothing, best_model = nothing)
    entries = (
        status = status,
        saved_at = string(Dates.now()),
        protocol = options.protocol,
        grouping = options.grouping,
        groups = options.groups,
        group_descriptions = [group_coordinates(options.grouping, group) for group in options.groups],
        label = options.label,
        selected_source = isnothing(options.selection) ? nothing : Dict(pairs(options.selection)),
        architecture = options.architecture,
        apprentice_parameter_count = sum(length, Flux.trainables(apprentice); init = 0),
        replicate = options.replicate,
        apprentice_seed = options.seeds.apprentice_seed,
        batch_seed = options.seeds.batch_seed,
        expert_identifier = string(DISTILLATION_EXPERT_METADATA[:identifier]),
        batch_size = options.settings.batch_size,
        validation_batch_size = options.settings.validation_batch_size,
        learning_rate = Float64(learning_rate),
        evaluation_interval = options.evaluation_interval,
        max_updates = options.max_updates,
        target_mse = options.target_mse,
        extra_fraction = options.extra_fraction,
        mask = fixed_mask.mask,
        global_mask = BitArray(fixed_mask.global_mask),
        active_inputs = fixed_mask.active_inputs,
        local_active_inputs = fixed_mask.local_active_inputs,
        training_loss = history.training_loss,
        validation_updates = history.validation_updates,
        validation_mse = history.validation_mse,
        validation_elapsed_seconds = history.validation_elapsed_seconds,
        hit_update = history.hit_update[],
        stop_update = history.stop_update[],
        best_validation_mse = history.best_mse[],
        best_validation_update = history.best_update[],
        training_seconds = history.training_seconds[],
        validation_seconds = history.validation_seconds[],
    )
    if !isnothing(options.pe_channel)
        entries = merge(entries, (pe_channel = pe_channel_code(options.pe_channel),
            pe_shift = "joon PE subtracted from temperature and added to $(CHANNEL_NAMES[options.pe_channel]) before the windows are built",
            pe_check = history.pe_check))
    end
    atomic_save(joinpath(options.directory, "results.jld2"); entries...)
    if !isnothing(model)
        atomic_save(joinpath(options.directory, "models.jld2");
            final_model = model, final_update = length(history.training_loss),
            best_model = best_model, best_update = history.best_update[], mask = fixed_mask.mask)
    end
    return nothing
end

function write_validation_csv(options, history)
    open(joinpath(options.directory, "validation.csv"), "w") do io
        println(io, "update,validation_mse,elapsed_seconds")
        for (update, mse, seconds) in zip(history.validation_updates, history.validation_mse, history.validation_elapsed_seconds)
            @printf(io, "%d,%.10g,%.3f\n", update, mse, seconds)
        end
    end
end

function mark_done(options)
    isnothing(options.done_file) && return nothing
    mkpath(dirname(options.done_file))
    write(options.done_file, options.directory * "\n")
    return nothing
end

function run_fixed_mask(options)
    results_path = joinpath(options.directory, "results.jld2")
    if isfile(results_path) && !options.overwrite && JLD2.load(results_path, "status") === :complete
        println("Skipping complete run: $(options.directory)")
        mark_done(options)
        return nothing
    end
    Float64(learning_rate) == options.settings.learning_rate || error("Unexpected apprentice learning rate $learning_rate.")
    string(EXPERT_APPRENTICE_ARCHITECTURE) == architecture_environment(options.architecture) ||
        error("Loaded apprentice architecture $EXPERT_APPRENTICE_ARCHITECTURE does not match $(options.architecture).")
    options.architecture === :ippo && !(apprentice isa SimpleNNAPolicy) && error("Expected the dense SimpleNNA apprentice.")
    Float64(Ra) == options.settings.rayleigh || error("Loaded run file has Ra=$(Ra); expected $(options.settings.rayleigh).")

    corpus_protocol = options.settings.distillation_protocol
    train_dataset = distillation_dataset(corpus_protocol, :train)
    validation_dataset = distillation_dataset(corpus_protocol, :validation)
    for split in (:train, :validation)
        coverage = distillation_coverage(corpus_protocol, split)
        coverage.complete || error("Incomplete $(options.protocol)/$split corpus: $(coverage.actual) of $(coverage.expected).")
    end
    string(train_dataset[:expert_identifier]) == string(DISTILLATION_EXPERT_METADATA[:identifier]) ||
        error("Training corpus and loaded expert differ.")
    string(validation_dataset[:expert_identifier]) == string(DISTILLATION_EXPERT_METADATA[:identifier]) ||
        error("Validation corpus and loaded expert differ.")
    expert_path = protocol_sources(options.protocol).expert
    string(DISTILLATION_EXPERT_METADATA[:identifier]) == "sha256:$(SingleGroupStudy.HigherRaGOStudy.file_sha256(expert_path))" ||
        error("Loaded expert is not $(expert_path).")

    pe_check = nothing
    if !isnothing(options.pe_channel)
        # Checks on the validation corpus and 2000 training samples, then the
        # shift of both corpora in place (this process only; files are untouched).
        pe_check_function()
        check_rng = StableRNG(options.seeds.batch_seed + 1)
        train_check = sort!(unique(rand(check_rng, 1:Int(train_dataset[:sample_count]), 2000)))
        validation_report = pe_check_dataset(validation_dataset, 1:Int(validation_dataset[:sample_count]); label = "validation")
        train_report = pe_check_dataset(train_dataset, train_check; label = "training")
        pe_check = (function_matches_featurize = true, t_bit_identical = true, global_equals_local = true,
                    validation_max_encoding_error = validation_report, training_max_encoding_error = train_report,
                    training_samples_checked = length(train_check))
        shift_pe_global!(train_dataset[:observations], options.pe_channel)
        shift_pe_global!(validation_dataset[:observations], options.pe_channel)
        println("PE shift to $(pe_channel_code(options.pe_channel)): checks passed (T bit-identical; global = local shift; ",
                "max encoding error $(maximum(values(validation_report); init = 0.0)))")
    end

    fixed_mask = build_fixed_mask(options)
    model = apprentice
    # Masked inputs are zero, so their embedding weights never receive a gradient.
    # Zeroing them makes the stored model itself carry the mask.
    embedding = input_embedding_weight(model)
    embedding[:, iszero.(fixed_mask.mask)] .= 0

    println("Fixed-mask apprentice: $(options.label)")
    println("  protocol/architecture: $(options.protocol) / $(options.architecture) ",
            "($(sum(length, Flux.trainables(model); init = 0)) trainable parameters)")
    println("  grouping/groups: $(options.grouping) / $(options.groups)")
    println("  global/local active inputs: $(fixed_mask.active_inputs) / $(fixed_mask.local_active_inputs)")
    println("  replicate/seeds: $(options.replicate) / $(options.seeds.apprentice_seed), $(options.seeds.batch_seed)")
    println("  batch/validation batch: $(options.settings.batch_size) / $(options.settings.validation_batch_size)")
    println("  target MSE: $(something(options.target_mse, "none")); extra fraction: $(options.extra_fraction); cap: $(options.max_updates)")
    isnothing(options.pe_channel) || println("  positional encoding on: $(CHANNEL_NAMES[options.pe_channel])")
    println("  output: $(options.directory)")

    history = (
        training_loss = Float64[], validation_updates = Int[], validation_mse = Float64[],
        validation_elapsed_seconds = Float64[], hit_update = Ref{Union{Nothing, Int}}(nothing),
        stop_update = Ref(options.max_updates), best_mse = Ref(Inf), best_update = Ref(0),
        training_seconds = Ref(0.0), validation_seconds = Ref(0.0), pe_check,
    )
    best_model = deepcopy(model)
    # Same batch-order construction as train_apprentice! in the Fixed-IC/Varying-IC sparsity runs.
    training_rng = StableRNG(options.seeds.batch_seed)
    sampler = DistillationBatchSampler(Int(train_dataset[:sample_count]), training_rng)
    broadcast_mask = reshape(fixed_mask.mask, :, 1, 1)
    started = time()

    function validate!(update)
        validation_started = time()
        mse = evaluate_expert_matching(model, validation_dataset, fixed_mask.mask;
            batch_size = options.settings.validation_batch_size, prediction_mode = :autoregressive)
        history.validation_seconds[] += time() - validation_started
        push!(history.validation_updates, update)
        push!(history.validation_mse, mse)
        push!(history.validation_elapsed_seconds, time() - started)
        if mse < history.best_mse[]
            history.best_mse[] = mse
            history.best_update[] = update
            best_model = deepcopy(model)
        end
        if !isnothing(options.target_mse) && isnothing(history.hit_update[]) && mse <= options.target_mse
            history.hit_update[] = update
            history.stop_update[] = min(options.max_updates, max(update, ceil(Int, (1 + options.extra_fraction) * update)))
            @printf("  target reached at update %d (MSE %.4e); stopping at update %d\n", update, mse, history.stop_update[])
        end
        return mse
    end

    validate!(0)
    update = 0
    while update < history.stop_update[]
        update += 1
        indices = next_batch_indices!(sampler, options.settings.batch_size, training_rng)
        batch = distillation_batch(train_dataset, indices; actuator_sensor_indices = actuators_to_sensors, window_size)
        step_started = time()
        loss = training_step!(model, batch.observations .* broadcast_mask, batch.expert_actions)
        history.training_seconds[] += time() - step_started
        isfinite(loss) && model_is_finite(model) || error("Non-finite loss or parameters at update $update.")
        push!(history.training_loss, loss)

        if mod(update, options.evaluation_interval) == 0 || update == history.stop_update[]
            mse = validate!(update)
            if mod(update, 20 * options.evaluation_interval) == 0
                @printf("  update %7d  train %.4e  validation %.4e  best %.4e  %.1f s\n",
                    update, loss, mse, history.best_mse[], time() - started)
            end
        end
        mod(update, options.save_interval) == 0 && save_progress!(options, fixed_mask, history; status = :running)
    end

    all(iszero, input_embedding_weight(model)[:, iszero.(fixed_mask.mask)]) || error("Masked embedding weights became nonzero.")
    isnothing(options.target_mse) && update != options.max_updates &&
        error("Run without target stopped after $update instead of $(options.max_updates) updates.")
    save_progress!(options, fixed_mask, history; status = :complete, model, best_model)
    write_validation_csv(options, history)
    mark_done(options)
    @printf("Completed %d updates in %.1f s (training %.1f s, validation %.1f s). Target hit: %s\n",
        update, time() - started, history.training_seconds[], history.validation_seconds[],
        something(history.hit_update[], "no"))
    return nothing
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    options = parse_options(ARGS)
    if !isnothing(options)
        configure_environment!(options)
        include(joinpath(RM_DISTILLATION_DIRECTORY, "Expert_Apprentice.jl"))
        # `using PlotlyJS` in the run file starts a headless Chromium (Kaleido)
        # in every worker. Training never plots, so stop it again.
        try
            Base.invokelatest(PlotlyJS.PlotlyKaleido.kill_kaleido)
        catch exception
            @warn "Could not stop Kaleido." exception
        end
        Base.invokelatest(run_fixed_mask, options)
    end
end
