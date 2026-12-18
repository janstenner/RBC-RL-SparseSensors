# Closed-loop test of one PE-shift apprentice (train_fixed_mask.jl --pe-channel)
# on the 40 episodes of the extended Varying-IC test set at Ra=1e4
# (Extended_Test_Set: 2 original + 8 new test bases x 2 mirrors x
# offsets 0/20, 200 control steps each).
#
# The procedure is that of Extended_Test_Set/run_job.jl, whose functions are
# reused: same cases and evaluation seeds, same run file, expert and run seed,
# deterministic mean action of the masked observation, full-state Nusselt
# number state_Nu after every step. The only difference is the apprentice
# input: the positional encoding of env.state is moved from temperature to the
# scan's channel (SingleGroupStudy.shift_pe_local!) before the mask is applied. The
# expert is not involved. Every step checks that this input equals the
# training-side shift of the encoded sensor tensor (PEShift.jl).
#
# The tested model is chosen without test data: the best-validation checkpoint.
# Every episode is saved on its own, so an interrupted test resumes. Results:
# results/<scan>/<label>/r01/test_extended_best/{episodes/, test_results.jld2}.
#
#   julia --project=. Single_Group_Study/test_pe_shift_extended.jl --pe-channel w --group 23
#   julia --project=. Single_Group_Study/test_pe_shift_extended.jl --pe-channel w --group 23 --episodes 1
using Dates
using JLD2
using Printf
using Random
using Statistics

include(joinpath(@__DIR__, "SingleGroupStudy.jl"))
using .SingleGroupStudy
include(joinpath(@__DIR__, "PEShift.jl"))
# Extended test set: ExtendedTestSet (as ETS) and the episode helpers etsj_*.
include(joinpath(@__DIR__, "..", "Extended_Test_Set", "run_job.jl"))

const RMPE_RESULTS_ROOT = joinpath(@__DIR__, "results")
const RMPE_RA = :ra1e4

function rmpe_parse_options(arguments)
    values = Dict{String, Any}(
        "pe_channel" => nothing, "grouping" => "sc", "group" => nothing, "replicate" => "1",
        "architecture" => "ippo", "results_dir" => RMPE_RESULTS_ROOT, "done_file" => nothing,
        "episodes" => nothing, "ets_root" => nothing,
    )
    for index in 1:2:length(arguments)
        key = replace(arguments[index], r"^--" => "", "-" => "_")
        haskey(values, key) && index < length(arguments) || error("Invalid argument $(arguments[index]).")
        values[key] = arguments[index + 1]
    end
    isnothing(values["pe_channel"]) && error("--pe-channel is required.")
    isnothing(values["group"]) && error("--group is required.")
    channel = normalize_pe_channel(values["pe_channel"])
    grouping = SingleGroupStudy.normalize_grouping(values["grouping"])
    group = parse(Int, values["group"])
    1 <= group <= group_count(grouping) || error("Group must be in 1:$(group_count(grouping)).")
    replicate = parse(Int, values["replicate"])
    architecture = normalize_architecture(values["architecture"])
    label = group_label(grouping, group)
    scan = pe_results_subdirectory(:varying, architecture, channel)
    run_directory = joinpath(abspath(string(values["results_dir"])), scan, label, @sprintf("r%02d", replicate))
    episodes = isnothing(values["episodes"]) ? nothing : parse.(Int, split(string(values["episodes"]), ','))
    return (
        channel, grouping, group, replicate, architecture, label, scan, run_directory, episodes,
        test_directory = joinpath(run_directory, "test_extended_best"),
        ets_root = ETS.output_root(values["ets_root"]),
        done_file = isnothing(values["done_file"]) ? nothing : abspath(string(values["done_file"])),
    )
end

function rmpe_load_training(options)
    results_path = joinpath(options.run_directory, "results.jld2")
    isfile(results_path) && isfile(joinpath(options.run_directory, "models.jld2")) ||
        error("Training result missing in $(options.run_directory).")
    result = JLD2.load(results_path)
    result["status"] === :complete || error("Training run is not complete: $results_path")
    result["protocol"] === :varying || error("Training run belongs to protocol $(result["protocol"]).")
    Symbol(result["architecture"]) === options.architecture || error("Training run uses architecture $(result["architecture"]).")
    result["groups"] == [options.group] || error("Unexpected groups $(result["groups"]) in $results_path.")
    get(result, "pe_channel", nothing) == pe_channel_code(options.channel) ||
        error("Training run has PE channel $(get(result, "pe_channel", "none")), expected $(pe_channel_code(options.channel)).")
    return (; result, mask = Float32.(result["mask"]))
end

function rmpe_configure_environment!(options, training, info)
    ENV["DISTILLATION_PROTOCOL"] = "varying"
    ENV["DISTILLATION_APPRENTICE_ARCHITECTURE"] = architecture_environment(options.architecture)
    ENV["DISTILLATION_SKIP_AUTOLOAD"] = "true"           # the test needs no distillation corpus
    ENV["DISTILLATION_GROUP_CHANNELS"] = "false"         # only affects apprentice construction
    ENV["DISTILLATION_ALLOW_FRESH_EXPERT"] = "false"
    ENV["DISTILLATION_RUN_FILE"] = info.run_file
    ENV["DISTILLATION_VARYING_EXPERT_PATH"] = info.expert
    ENV["REVISION_RUN_SEED"] = string(ETS.ETS_RUN_SEED)
    ENV["REVISION_RUN_DIRECTORY"] = joinpath(options.test_directory, "runtime")
    ENV["DISTILLATION_OUTPUT_DIRECTORY"] = joinpath(options.test_directory, "apprentice_output")
    return nothing
end

# --- Everything below runs after Expert_Apprentice.jl has been included. ---

# As etsj_run_episode for an apprentice, with the shifted input.
function rmpe_run_episode(model, mask, channel, case)
    etsj_initialize!(case)
    steps = ETS.ETS_TEST_STEPS
    rewards = Vector{Float64}(undef, steps)
    state_nusselt = Vector{Float64}(undef, steps)
    simulation_times = Vector{Float64}(undef, steps)
    actions = Matrix{Float32}(undef, steps, 12)
    for step in 1:steps
        input = pe_shifted_state(channel)
        pe_check_state(channel, input)
        action = RL.prob(model, input .* mask, nothing).μ[:, :, 1]
        actions[step, :] .= etsj_normalize_action(action)
        env(action)
        rewards[step] = mean(Float64.(env.reward))
        state_nusselt[step] = Float64(state_Nu(env))
        simulation_times[step] = Float64(simulation.model.clock.time)
        isfinite(rewards[step]) && isfinite(state_nusselt[step]) ||
            error("Non-finite reward or state_Nu in $(case.case_id), step $step.")
    end
    return (; case.case_id, case.index, case.base_seed, case.mirror, case.offset, case.original,
            case.evaluation_seed, rewards, state_nusselt, simulation_times, actions,
            reward_sum = sum(rewards), mean_reward = mean(rewards), sum_state_nusselt = sum(state_nusselt),
            mean_state_nusselt = mean(state_nusselt))
end

function rmpe_stored_episode(path, case)
    isfile(path) || return nothing
    episode = JLD2.load(path, "episode")
    episode.case_id == case.case_id || error("Stored episode $path belongs to another case.")
    return episode
end

function rmpe_run(options, training, manifest)
    info = ETS.ra_info(RMPE_RA)
    Float64(Ra) == info.rayleigh || error("Loaded run file has Ra=$(Ra); expected $(info.rayleigh).")
    expert = only(filter(controller -> controller[:job_id] == "$(RMPE_RA)-expert", manifest["controllers"]))
    string(DISTILLATION_EXPERT_METADATA[:checkpoint_sha256]) == expert[:checkpoint_sha256] ||
        error("Loaded expert differs from the expert of the extended test set.")
    string(DISTILLATION_EXPERT_METADATA[:identifier]) == string(training.result["expert_identifier"]) ||
        error("Loaded expert differs from the expert used for training this mask.")
    ETS.augment_test_corpus!(CORPUS, options.ets_root, manifest["plan"], RMPE_RA)
    pe_check_function()
    models = JLD2.load(joinpath(options.run_directory, "models.jld2"))
    Float32.(models["mask"]) == training.mask || error("Mask mismatch between results.jld2 and models.jld2.")
    model = models["best_model"]
    model_update = models["best_update"]
    Flux.testmode!(model)
    length(training.mask) == size(env.state, 1) || error("Mask has the wrong length.")

    cases = manifest["cases"][RMPE_RA]
    selected = isnothing(options.episodes) ? cases : [cases[index] for index in options.episodes]
    episode_path(case) = joinpath(options.test_directory, "episodes", @sprintf("episode_%02d.jld2", case.index))
    started = time()
    for case in selected
        isnothing(rmpe_stored_episode(episode_path(case), case)) || continue
        episode_started = time()
        episode = rmpe_run_episode(model, training.mask, options.channel, case)
        atomic_save(episode_path(case); episode, elapsed_seconds = time() - episode_started,
                    pe_channel = pe_channel_code(options.channel), created_at = string(Dates.now()))
        @printf("  %2d %-40s mean state_Nu %.4f  (%.0f s)\n", case.index, case.case_id, episode.mean_state_nusselt,
                time() - episode_started)
    end
    episodes = [rmpe_stored_episode(episode_path(case), case) for case in cases]
    if any(isnothing, episodes)
        println("$(options.label): $(count(!isnothing, episodes))/$(length(episodes)) episodes complete.")
        return nothing
    end
    values = Float64[episode.mean_state_nusselt for episode in episodes]
    original = Bool[episode.original for episode in episodes]
    atomic_save(joinpath(options.test_directory, "test_results.jld2");
        status = :complete, completed_at = string(Dates.now()), protocol = :varying, ra = RMPE_RA,
        architecture = options.architecture, pe_channel = pe_channel_code(options.channel),
        grouping = options.grouping, group = options.group, label = options.label, replicate = options.replicate,
        model_choice = :best, model_update, best_validation_mse = training.result["best_validation_mse"],
        mask = training.mask, active_inputs = training.result["active_inputs"],
        case_ids = String[episode.case_id for episode in episodes], case_index = Int[episode.index for episode in episodes],
        base_seeds = Int[episode.base_seed for episode in episodes], original,
        mean_state_nusselt = values, reward_sum = Float64[episode.reward_sum for episode in episodes],
        mean_state_nusselt_all = mean(values), mean_state_nusselt_original = mean(values[original]),
        expert_sha256 = string(DISTILLATION_EXPERT_METADATA[:checkpoint_sha256]),
        run_file = info.run_file, run_file_sha256 = ETS.file_sha256(info.run_file),
        steps = ETS.ETS_TEST_STEPS, selection_uses_test_data = false, elapsed_seconds = time() - started)
    if !isnothing(options.done_file)
        mkpath(dirname(options.done_file))
        write(options.done_file, options.test_directory * "\n")
    end
    @printf("Completed %s (PE on %s, best model of update %d): mean state_Nu %.4f over %d episodes\n",
            options.label, pe_channel_code(options.channel), model_update, mean(values), length(values))
    return nothing
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    rmpe_options = rmpe_parse_options(ARGS)
    result_path = joinpath(rmpe_options.test_directory, "test_results.jld2")
    if isfile(result_path)
        println("Skipping complete test: $(rmpe_options.test_directory)")
        isnothing(rmpe_options.done_file) || (mkpath(dirname(rmpe_options.done_file)); write(rmpe_options.done_file, rmpe_options.test_directory * "\n"))
    else
        rmpe_training = rmpe_load_training(rmpe_options)
        rmpe_manifest = ETS.load_manifest(rmpe_options.ets_root)
        rmpe_configure_environment!(rmpe_options, rmpe_training, ETS.ra_info(RMPE_RA))
        println("Extended closed-loop test: $(rmpe_options.scan)/$(rmpe_options.label), ",
                "$(isnothing(rmpe_options.episodes) ? 40 : length(rmpe_options.episodes)) of 40 episodes")
        include(joinpath(ETSJ_DISTILLATION_DIRECTORY, "Expert_Apprentice.jl"))
        try
            Base.invokelatest(PlotlyJS.PlotlyKaleido.kill_kaleido)
        catch exception
            @warn "Could not stop Kaleido." exception
        end
        Base.invokelatest(rmpe_run, rmpe_options, rmpe_training, rmpe_manifest)
    end
end
