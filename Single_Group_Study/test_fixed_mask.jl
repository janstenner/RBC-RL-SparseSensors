# Closed-loop test of one trained fixed-mask apprentice on the eight held-out
# Varying-IC test episodes (2 test bases x 2 mirrors x offsets 0/20, 200
# control steps each) of its protocol: varying (Ra=1e4), ra5e4, or ra1e5. The
# Higher-Ra protocols use their own run file, expert, test bases, and the
# evaluation seeds of Higher_Ra_Study/GO_GR_Study/analyze_configuration_worker.jl. The procedure is that of the Varying-IC sparsity terminal test
# (VaryingIC_Ra1e4_Sparsity/analyze_configuration_worker.jl: run_masked_test_episode): the
# deterministic apprentice mean action of the masked observation is applied and
# the full-state Nusselt number state_Nu is recorded after every step.
#
# The tested model is chosen without test data: by default the checkpoint with
# the best validation MSE (--model best), alternatively the final model.
# Every episode is saved on its own, so an interrupted test resumes.
#
#   julia --project=. Single_Group_Study/test_fixed_mask.jl --protocol varying --grouping sc --group 23
using Dates
using JLD2
using Printf
using Random
using Statistics

include(joinpath(@__DIR__, "SingleGroupStudy.jl"))
using .SingleGroupStudy

const RMT_PROJECT_ROOT = normpath(joinpath(@__DIR__, ".."))
const RMT_DISTILLATION_DIRECTORY = joinpath(RMT_PROJECT_ROOT, "Expert_Apprentice_Distillation")
const RMT_RESULTS_ROOT = joinpath(@__DIR__, "results")
const RMT_TEST_STEPS = 200

function parse_options(arguments)
    values = Dict{String, Any}(
        "protocol" => "varying", "grouping" => nothing, "group" => nothing, "replicate" => "1",
        "model" => "best", "results_dir" => RMT_RESULTS_ROOT, "done_file" => nothing, "architecture" => "mat",
    )
    for index in 1:2:length(arguments)
        key = replace(arguments[index], r"^--" => "", "-" => "_")
        haskey(values, key) && index < length(arguments) || error("Invalid argument $(arguments[index]).")
        values[key] = arguments[index + 1]
    end
    protocol = SingleGroupStudy.normalize_protocol(values["protocol"])
    protocol === :fixed && error("The closed-loop mask test is implemented for the Varying-IC protocols (varying, ra5e4, ra1e5) only.")
    (isnothing(values["grouping"]) || isnothing(values["group"])) && error("--grouping and --group are required.")
    grouping = SingleGroupStudy.normalize_grouping(values["grouping"])
    group = parse(Int, values["group"])
    1 <= group <= group_count(grouping) || error("Group must be in 1:$(group_count(grouping)).")
    replicate = parse(Int, values["replicate"])
    model_choice = Symbol(values["model"])
    model_choice in (:best, :final) || error("--model must be best or final.")
    label = group_label(grouping, group)
    architecture = normalize_architecture(values["architecture"])
    run_directory = joinpath(abspath(string(values["results_dir"])), results_subdirectory(protocol, architecture),
                             label, @sprintf("r%02d", replicate))
    return (
        protocol, architecture, settings = PROTOCOL_SETTINGS[protocol], sources = protocol_sources(protocol),
        grouping, group, replicate, model_choice, label, run_directory,
        test_directory = joinpath(run_directory, "test_$(model_choice)"),
        done_file = isnothing(values["done_file"]) ? nothing : abspath(string(values["done_file"])),
    )
end

function load_training_result(options)
    results_path = joinpath(options.run_directory, "results.jld2")
    isfile(results_path) && isfile(joinpath(options.run_directory, "models.jld2")) ||
        error("Training result missing in $(options.run_directory).")
    result = JLD2.load(results_path)
    result["status"] === :complete || error("Training run is not complete: $results_path")
    result["protocol"] === options.protocol || error("Training run belongs to protocol $(result["protocol"]): $results_path")
    Symbol(get(result, "architecture", :mat)) === options.architecture ||
        error("Training run uses architecture $(get(result, "architecture", :mat)): $results_path")
    result["groups"] == [options.group] || error("Unexpected groups $(result["groups"]) in $results_path.")
    return (; result, mask = Float32.(result["mask"]))
end

# The MAT policy types come from the RL package, so the models are loaded only
# after Expert_Apprentice.jl (and with it RL) has been included.
function load_model(options, training)
    models = JLD2.load(joinpath(options.run_directory, "models.jld2"))
    Float32.(models["mask"]) == training.mask || error("Mask mismatch between results.jld2 and models.jld2.")
    return options.model_choice === :best ?
        (model = models["best_model"], update = models["best_update"]) :
        (model = models["final_model"], update = models["final_update"])
end

function configure_environment!(options, training)
    ENV["DISTILLATION_PROTOCOL"] = string(options.settings.distillation_protocol)
    ENV["DISTILLATION_APPRENTICE_ARCHITECTURE"] = architecture_environment(options.architecture)
    ENV["DISTILLATION_SKIP_AUTOLOAD"] = "true"           # the test needs no distillation corpus
    ENV["DISTILLATION_GROUP_CHANNELS"] = string(options.grouping === :gc)
    ENV["DISTILLATION_ALLOW_FRESH_EXPERT"] = "false"
    # Higher-Ra protocols: their own run file (Ra, state corpus with the test bases) and expert.
    isnothing(options.sources.run_file) || (ENV["DISTILLATION_RUN_FILE"] = options.sources.run_file)
    ENV["DISTILLATION_VARYING_EXPERT_PATH"] = options.sources.expert
    ENV["REVISION_RUN_SEED"] = string(training.result["apprentice_seed"])
    ENV["REVISION_RUN_DIRECTORY"] = joinpath(options.test_directory, "runtime")
    ENV["DISTILLATION_OUTPUT_DIRECTORY"] = joinpath(options.test_directory, "apprentice_output")
    return nothing
end

# --- Everything below runs after Expert_Apprentice.jl has been included. ---

function test_cases(options)
    base_seeds = sort!(Int.(collect(keys(CORPUS[:test]))))
    length(base_seeds) == 2 || error("Expected two Varying test bases, found $(length(base_seeds)).")
    choices = vec([(split = :test, base_seed, mirror, offset)
                   for base_seed in base_seeds, mirror in (false, true), offset in (0, 20)])
    # Seeds of the Varying-IC sparsity / Higher-Ra terminal tests: master seed + episode index.
    return [merge(choice, (
        episode = index,
        evaluation_seed = options.sources.evaluation_seed_base + index,
        case_id = "base_$(choice.base_seed)_mirror_$(choice.mirror ? 1 : 0)_offset_$(choice.offset)",
    )) for (index, choice) in enumerate(choices)]
end

function run_episode(model, mask, case)
    Random.seed!(case.evaluation_seed)
    generate_random_init(; split = case.split, base_seed = case.base_seed, mirror = case.mirror, offset = case.offset)
    RL.reset!(env)
    rewards = Vector{Float64}(undef, RMT_TEST_STEPS)
    state_nusselt = Vector{Float64}(undef, RMT_TEST_STEPS)
    actions = Matrix{Float32}(undef, RMT_TEST_STEPS, actuators)
    for step in 1:RMT_TEST_STEPS
        action = RL.prob(model, env.state .* mask, nothing).μ[:, :, 1]
        actions[step, :] .= vec(Float32.(Array(action)))
        env(action)
        rewards[step] = mean(Float64.(env.reward))
        state_nusselt[step] = Float64(state_Nu(env))
        isfinite(rewards[step]) && isfinite(state_nusselt[step]) ||
            error("Non-finite reward or state_Nu in $(case.case_id), step $step.")
    end
    return (; case.case_id, case.base_seed, case.mirror, case.offset, case.episode, case.evaluation_seed,
            rewards, state_nusselt, actions, reward_sum = sum(rewards),
            sum_state_nusselt = sum(state_nusselt), mean_state_nusselt = mean(state_nusselt))
end

function run_tests(options, training)
    string(DISTILLATION_EXPERT_METADATA[:identifier]) == string(training.result["expert_identifier"]) ||
        error("Loaded expert differs from the expert used for training this mask.")
    Float64(Ra) == options.settings.rayleigh || error("Loaded run file has Ra=$(Ra); expected $(options.settings.rayleigh).")
    loaded = load_model(options, training)
    model = loaded.model
    model_update = loaded.update
    Flux.testmode!(model)
    length(training.mask) == size(env.state, 1) || error("Mask has the wrong length.")
    cases = test_cases(options)
    episode_directory = joinpath(options.test_directory, "episodes")
    mkpath(episode_directory)
    started = time()
    episodes = map(cases) do case
        path = joinpath(episode_directory, @sprintf("episode_%02d.jld2", case.episode))
        if isfile(path)
            stored = JLD2.load(path, "episode")
            stored.case_id == case.case_id || error("Stored episode $path belongs to another case.")
            return stored
        end
        episode_started = time()
        episode = run_episode(model, training.mask, case)
        atomic_save(path; episode, elapsed_seconds = time() - episode_started)
        @printf("  %-36s mean state_Nu %.4f  (%.0f s)\n", case.case_id, episode.mean_state_nusselt, time() - episode_started)
        return episode
    end
    mean_nusselt = mean(episode.mean_state_nusselt for episode in episodes)
    atomic_save(joinpath(options.test_directory, "test_results.jld2");
        status = :complete, completed_at = string(Dates.now()), protocol = options.protocol,
        architecture = options.architecture,
        grouping = options.grouping, group = options.group, label = options.label, replicate = options.replicate,
        model_choice = options.model_choice, model_update,
        best_validation_mse = training.result["best_validation_mse"],
        mask = training.mask, active_inputs = training.result["active_inputs"],
        expert_identifier = string(DISTILLATION_EXPERT_METADATA[:identifier]),
        selection_uses_test_data = false, steps = RMT_TEST_STEPS, cases,
        episodes, mean_state_nusselt = mean_nusselt,
        case_mean_state_nusselt = Float64[episode.mean_state_nusselt for episode in episodes],
        elapsed_seconds = time() - started)
    if !isnothing(options.done_file)
        mkpath(dirname(options.done_file))
        write(options.done_file, options.test_directory * "\n")
    end
    @printf("Completed %s (%s model, update %d): mean state_Nu %.4f\n", options.label, options.model_choice,
        model_update, mean_nusselt)
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    options = parse_options(ARGS)
    if isfile(joinpath(options.test_directory, "test_results.jld2"))
        println("Skipping complete test: $(options.test_directory)")
        isnothing(options.done_file) || (mkpath(dirname(options.done_file)); write(options.done_file, options.test_directory * "\n"))
    else
        training = load_training_result(options)
        configure_environment!(options, training)
        println("Closed-loop test: $(options.label) r$(lpad(options.replicate, 2, '0')), $(options.architecture) apprentice, $(options.model_choice) model")
        include(joinpath(RMT_DISTILLATION_DIRECTORY, "Expert_Apprentice.jl"))
        try
            Base.invokelatest(PlotlyJS.PlotlyKaleido.kill_kaleido)
        catch exception
            @warn "Could not stop Kaleido." exception
        end
        Base.invokelatest(run_tests, options, training)
    end
end
