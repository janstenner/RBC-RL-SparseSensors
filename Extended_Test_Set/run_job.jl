# Tests one controller of the manifest on the 40 extended test cases of its
# Rayleigh number.
#
#   julia --project=. Extended_Test_Set/run_job.jl --job ra1e4-vs-go-gc [--episodes 1,9] [--done-file PATH]
#   julia --project=. Extended_Test_Set/run_job.jl --stage seed_replicates --job ra1e4-sr-vs-go-gc-r02
#
# --stage selects the result stage (default: the main stage in results/; seed_replicates:
# results/seed_replicates/, written by select_seed_replicates.jl).
#
# The procedure is the terminal test of the studies:
#   apprentices  VaryingIC_Ra1e4_Sparsity/analyze_configuration_worker.jl (run_masked_test_episode):
#                deterministic mean action of RL.prob(model, env.state .* mask, nothing)
#   expert       Baselines/run_baseline.jl: RL.prob(agent.policy, env).μ, clamped if clip1
#   unactuated   zero action
#   noisy        Noise_Study/run_worker.jl (run_noisy_episode): channel-scaled Gaussian
#                noise on the global physical sensor tensor, seeds from NoiseStudy.noise_seed
# Every episode runs 200 control steps and records the full-state Nusselt
# number state_Nu after each step. The included run file loads the original
# corpus; the eight new test bases are added to its test split in memory only.
#
# Each episode is saved on its own, so an interrupted job resumes. The job
# result and the done marker are written once all 40 episodes exist.
using Dates
using JLD2
using Printf
using Random
using StableRNGs
using Statistics

include(joinpath(@__DIR__, "ExtendedTestSet.jl"))
import .ExtendedTestSet as ETS
include(joinpath(@__DIR__, "..", "Noise_Study", "NoiseStudy.jl"))

const ETSJ_DISTILLATION_DIRECTORY = joinpath(ETS.ETS_PROJECT_ROOT, "Expert_Apprentice_Distillation")

function etsj_parse_options(arguments)
    values = Dict{String, Any}("job" => nothing, "episodes" => nothing, "output_root" => nothing, "done_file" => nothing, "stage" => "")
    for index in 1:2:length(arguments)
        key = replace(replace(arguments[index], r"^--" => ""), "-" => "_")
        haskey(values, key) && index < length(arguments) || error("Invalid argument $(arguments[index]).")
        values[key] = arguments[index + 1]
    end
    isnothing(values["job"]) && error("--job is required.")
    root = ETS.output_root(values["output_root"])
    episodes = if isnothing(values["episodes"])
        nothing
    else
        text = string(values["episodes"])
        occursin(':', text) ? collect(range(parse.(Int, split(text, ':'))...)) : parse.(Int, split(text, ','))
    end
    done_file = isnothing(values["done_file"]) ? joinpath(ETS.done_directory(root; stage = string(values["stage"])), "$(values["job"]).done") :
                abspath(string(values["done_file"]))
    return (; job_id = string(values["job"]), episodes, root, done_file, stage = string(values["stage"]))
end

function etsj_mark_done(options, text)
    mkpath(dirname(options.done_file))
    write(options.done_file, text * "\n")
end

function etsj_job_context(options)
    manifest = ETS.load_manifest(options.root; options.stage)
    matches = filter(controller -> controller[:job_id] == options.job_id, manifest["controllers"])
    length(matches) == 1 || error("Job $(options.job_id) is not in the manifest.")
    controller = only(matches)
    ra = controller[:ra]
    cases = manifest["cases"][ra]
    selected = isnothing(options.episodes) ? cases : [cases[index] for index in options.episodes]
    return (; manifest, controller, ra, info = ETS.ra_info(ra), plan = manifest["plan"], cases, selected)
end

function etsj_configure_environment!(options, context)
    directory = ETS.job_directory(options.root, options.job_id; options.stage)
    ENV["DISTILLATION_PROTOCOL"] = "varying"
    ENV["DISTILLATION_APPRENTICE_ARCHITECTURE"] = context.controller[:architecture] === :simple_nna ? "simple_nna" : "mat"
    ENV["DISTILLATION_SKIP_AUTOLOAD"] = "true"           # the test needs no distillation corpus
    ENV["DISTILLATION_GROUP_CHANNELS"] = "false"         # only affects apprentice construction
    ENV["DISTILLATION_ALLOW_FRESH_EXPERT"] = "false"
    ENV["DISTILLATION_RUN_FILE"] = context.info.run_file
    ENV["DISTILLATION_VARYING_EXPERT_PATH"] = context.info.expert
    ENV["REVISION_RUN_SEED"] = string(ETS.ETS_RUN_SEED)
    ENV["REVISION_RUN_DIRECTORY"] = joinpath(directory, "runtime")
    ENV["DISTILLATION_OUTPUT_DIRECTORY"] = joinpath(directory, "apprentice_output")
    return nothing
end

# --- Everything below runs after Expert_Apprentice.jl has been included. ---

function etsj_load_policy(controller)
    kind = controller[:kind]
    kind === :unactuated && return (; kind, model = nothing, mask = nothing)
    base_kind = kind === :noisy ? controller[:noise_base_kind] : kind
    if base_kind === :expert
        string(DISTILLATION_EXPERT_METADATA[:checkpoint_sha256]) == controller[:checkpoint_sha256] ||
            error("Loaded expert differs from the manifest expert.")
        model = agent.policy
        kind === :noisy && Flux.testmode!(model)   # as in the Noise Study worker
        return (; kind, base_kind, model, mask = nothing)
    end
    path = ETS.relocate(controller[:checkpoint_path])
    ETS.file_sha256(path) == controller[:checkpoint_sha256] || error("Checkpoint hash mismatch: $path")
    model = JLD2.load(path, controller[:model_key])
    Flux.testmode!(model)
    mask = Float32.(controller[:input_mask])
    length(mask) == size(env.state, 1) || error("Mask length $(length(mask)) does not match the observation.")
    return (; kind, base_kind, model, mask)
end

function etsj_initialize!(case)
    Random.seed!(case.evaluation_seed)
    generate_random_init(; split = case.split, base_seed = case.base_seed, mirror = case.mirror, offset = case.offset)
    RL.reset!(env)
    return nothing
end

function etsj_normalize_action(action)
    values = Float32.(Array(action))
    ndims(values) == 3 && size(values, 3) == 1 && (values = dropdims(values; dims = 3))
    length(values) == 12 || error("Expected twelve actuator actions, got $(size(values)).")
    return vec(values)
end

function etsj_clean_action(policy)
    if policy.kind === :unactuated
        return zeros(Float32, 1, 12)
    elseif policy.kind === :expert
        action = RL.prob(policy.model, env).μ
        hasproperty(policy.model, :clip1) && policy.model.clip1 && clamp!(action, -1.0f0, 1.0f0)
        return action
    end
    return RL.prob(policy.model, env.state .* policy.mask, nothing).μ[:, :, 1]
end

function etsj_noisy_action(policy, noise_rng, level, scales)
    physical = global_sensor_observation(env.y; horizontal_indices = sensor_positions[1],
        vertical_indices = sensor_positions[2], add_joon_position_encoding = false)
    encoded = NoiseStudy.noisy_encoded_global_observation(physical, noise_rng, level, scales)
    observation = local_mat_observation(encoded; actuator_sensor_indices = actuators_to_sensors, window_size = window_size)
    input = isnothing(policy.mask) ? observation : observation .* policy.mask
    action = RL.prob(policy.model, input, nothing).μ
    return ndims(action) == 3 ? action[:, :, 1] : action
end

function etsj_run_episode(controller, policy, case, scales)
    etsj_initialize!(case)
    noisy = controller[:kind] === :noisy
    level = controller[:noise_level]
    noise_seed = noisy ? NoiseStudy.noise_seed(:varying, level, controller[:noise_replicate], case.index) : 0
    noise_rng = StableRNG(max(noise_seed, 1))
    steps = ETS.ETS_TEST_STEPS
    rewards = Vector{Float64}(undef, steps)
    state_nusselt = Vector{Float64}(undef, steps)
    simulation_times = Vector{Float64}(undef, steps)
    actions = Matrix{Float32}(undef, steps, 12)
    for step in 1:steps
        action = noisy ? etsj_noisy_action(policy, noise_rng, level, scales) : etsj_clean_action(policy)
        actions[step, :] .= etsj_normalize_action(action)
        env(action)
        rewards[step] = mean(Float64.(env.reward))
        state_nusselt[step] = Float64(state_Nu(env))
        simulation_times[step] = Float64(simulation.model.clock.time)
        isfinite(rewards[step]) && isfinite(state_nusselt[step]) ||
            error("Non-finite reward or state_Nu in $(case.case_id), step $step.")
    end
    return (; case.case_id, case.index, case.base_seed, case.mirror, case.offset, case.original,
            case.evaluation_seed, noise_seed, rewards, state_nusselt, simulation_times, actions,
            reward_sum = sum(rewards), mean_reward = mean(rewards), sum_state_nusselt = sum(state_nusselt),
            mean_state_nusselt = mean(state_nusselt))
end

function etsj_stored_episode(path, job_id, case)
    isfile(path) || return nothing
    stored = JLD2.load(path)
    stored["job_id"] == job_id && stored["episode"].case_id == case.case_id || error("Stored episode $path belongs to another job or case.")
    return stored["episode"]
end

function etsj_run(options, context)
    controller = context.controller
    Float64(Ra) == context.info.rayleigh || error("Loaded run file has Ra=$(Ra); expected $(context.info.rayleigh).")
    ETS.augment_test_corpus!(CORPUS, options.root, context.plan, context.ra)
    policy = etsj_load_policy(controller)
    scales = Float64.(context.manifest["noise_channel_scales"])
    controller[:kind] === :noisy && length(scales) != 3 && error("Noise channel scales are missing in the manifest.")
    started = time()
    for case in context.selected
        path = ETS.episode_path(options.root, options.job_id, case.index; options.stage)
        isnothing(etsj_stored_episode(path, options.job_id, case)) || continue
        episode_started = time()
        episode = etsj_run_episode(controller, policy, case, scales)
        ETS.atomic_save(path; job_id = options.job_id, episode, elapsed_seconds = time() - episode_started,
                        checkpoint_sha256 = controller[:checkpoint_sha256], created_at = string(Dates.now()))
        @printf("  %2d %-40s mean state_Nu %.4f  (%.0f s)\n", case.index, case.case_id, episode.mean_state_nusselt,
                time() - episode_started)
    end
    episodes = [etsj_stored_episode(ETS.episode_path(options.root, options.job_id, case.index; options.stage), options.job_id, case)
                for case in context.cases]
    if any(isnothing, episodes)
        println("Job $(options.job_id): $(count(!isnothing, episodes))/$(length(episodes)) episodes complete.")
        return nothing
    end
    values = Float64[episode.mean_state_nusselt for episode in episodes]
    original = Bool[episode.original for episode in episodes]
    ETS.atomic_save(ETS.job_result_path(options.root, options.job_id; options.stage);
        schema_version = 1, status = :complete, job_id = options.job_id, ra = context.ra, controller,
        case_ids = String[episode.case_id for episode in episodes], case_index = Int[episode.index for episode in episodes],
        base_seeds = Int[episode.base_seed for episode in episodes], original,
        mean_state_nusselt = values, reward_sum = Float64[episode.reward_sum for episode in episodes],
        mean_state_nusselt_all = mean(values), mean_state_nusselt_original = mean(values[original]),
        expert_sha256 = string(DISTILLATION_EXPERT_METADATA[:checkpoint_sha256]),
        run_file = context.info.run_file, run_file_sha256 = ETS.file_sha256(context.info.run_file),
        steps = ETS.ETS_TEST_STEPS, selection_uses_test_data = false, completed_at = string(Dates.now()),
        elapsed_seconds = time() - started)
    etsj_mark_done(options, ETS.job_result_path(options.root, options.job_id; options.stage))
    @printf("Completed %s: mean state_Nu %.4f over %d episodes (original 8: %.4f)\n", options.job_id,
            mean(values), length(values), mean(values[original]))
    return nothing
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    etsj_options = etsj_parse_options(ARGS)
    if isfile(ETS.job_result_path(etsj_options.root, etsj_options.job_id; etsj_options.stage))
        println("Skipping complete job: $(etsj_options.job_id)")
        etsj_mark_done(etsj_options, ETS.job_result_path(etsj_options.root, etsj_options.job_id; etsj_options.stage))
    else
        etsj_context = etsj_job_context(etsj_options)
        etsj_configure_environment!(etsj_options, etsj_context)
        println("Extended test: $(etsj_options.job_id) ($(etsj_context.ra), $(etsj_context.controller[:kind]), ",
                "$(length(etsj_context.selected)) of $(length(etsj_context.cases)) episodes)")
        include(joinpath(ETSJ_DISTILLATION_DIRECTORY, "Expert_Apprentice.jl"))
        try
            Base.invokelatest(PlotlyJS.PlotlyKaleido.kill_kaleido)
        catch exception
            @warn "Could not stop Kaleido." exception
        end
        Base.invokelatest(etsj_run, etsj_options, etsj_context)
    end
end
