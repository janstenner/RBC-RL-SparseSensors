# Shared, environment-free helpers for the fixed-mask apprentice experiments.
#
# A "fixed mask" is a set of overlap-consistent input groups (the same groups
# that GO/GR prune) that is chosen before training and never changes. The
# apprentice is distilled from the dense expert with this mask and without any
# regularizer.
module SingleGroupStudy

using JLD2
using Printf

include(joinpath(@__DIR__, "..", "FixedIC_Ra1e4_Sparsity", "FixedICRa1e4SparsityStudy.jl"))
include(joinpath(@__DIR__, "..", "VaryingIC_Ra1e4_Sparsity", "VaryingICRa1e4SparsityStudy.jl"))
include(joinpath(@__DIR__, "..", "Higher_Ra_Study", "GO_GR_Study", "HigherRaGOStudy.jl"))

export PROTOCOL_SETTINGS, CHANNEL_NAMES, WINDOW_SIZE, WINDOW_CENTER, AGENT_DELTA,
       VERTICAL_SENSORS, group_count, group_coordinates, group_index, group_local_indices,
       group_label, seed_plan, selected_candidate, reference_groups, protocol_sources,
       normalize_architecture, results_subdirectory, architecture_environment, atomic_save,
       PE_CHANNEL_CODES, normalize_pe_channel, pe_channel_code, pe_results_subdirectory, joon_pe_value,
       shift_pe_global!, shift_pe_local!

const PROJECT_ROOT = normpath(joinpath(@__DIR__, ".."))
const DISTILLATION_DIRECTORY = joinpath(PROJECT_ROOT, "Expert_Apprentice_Distillation")
# Experiments whose frozen selections are shown as references in the maps.
include(joinpath(PROJECT_ROOT, "experiment_ids.jl"))
const SIMPLE_NNA_SELECTION_ROOT = joinpath(PROJECT_ROOT, "Simple_NNA_Study", "results", EXPERIMENT_IDS.dense_apprentice)
const REFERENCE_CONFIGURATIONS = ("go-gc", "gr-gc", "go-sc", "gr-sc")

# Apprentice architectures. :mat is the MAT apprentice of the Fixed-IC/Varying-IC sparsity studies and the
# Higher-Ra study. :ippo is the parameter-sharing dense apprentice with the
# Varying-IC IPPO actor layout of the Simple-NNA (dense-apprentice) study,
# parameter-matched to the MAT actor (Expert_Apprentice.jl, `simple_nna`).
function normalize_architecture(value)::Symbol
    architecture = Symbol(lowercase(strip(string(value))))
    architecture === :simple_nna && return :ippo
    architecture in (:mat, :ippo) || throw(ArgumentError("Architecture must be mat or ippo, got '$value'."))
    return architecture
end

# Value of DISTILLATION_APPRENTICE_ARCHITECTURE for Expert_Apprentice.jl.
architecture_environment(architecture) = normalize_architecture(architecture) === :mat ? "mat" : "simple_nna"

# results/<subdirectory>: the protocol name for MAT, "<protocol>_ippo" otherwise,
# so MAT results keep their original location.
function results_subdirectory(protocol, architecture = :mat)
    p = string(normalize_protocol(protocol))
    return normalize_architecture(architecture) === :mat ? p : p * "_ippo"
end

const CHANNEL_NAMES = ("temperature", "vertical_velocity", "horizontal_velocity")
const WINDOW_SIZE = 15
const WINDOW_CENTER = 8
const AGENT_DELTA = 4
const VERTICAL_SENSORS = 8

# Settings of the regularized runs that the fixed-mask runs mirror: Fixed-IC sparsity
# (Fixed IC), Varying-IC sparsity (Varying IC, Ra=1e4), and the Higher-Ra GO/GR study
# (Varying IC, Ra=5e4 and Ra=1e5). `max_updates` is the regularized budget.
# `distillation_protocol` is the corpus protocol of Expert_Apprentice.jl.
function higher_ra_settings(tag::Symbol)
    source = HigherRaGOStudy.study(tag)
    return (
        batch_size = HigherRaGOStudy.HR_BATCH_SIZE,
        validation_batch_size = HigherRaGOStudy.HR_VALIDATION_BATCH_SIZE,
        learning_rate = HigherRaGOStudy.HR_LEARNING_RATE,
        evaluation_interval = HigherRaGOStudy.HR_EVALUATION_INTERVAL,
        max_updates = HigherRaGOStudy.HR_UPDATES,
        selection_root = joinpath(HigherRaGOStudy.DEFAULT_RESULTS_ROOT, string(tag), EXPERIMENT_IDS.higher_ra),
        experiments = (:higher_ra_go_gr_comparison,),
        distillation_protocol = :varying,
        rayleigh = source.rayleigh,
    )
end

const PROTOCOL_SETTINGS = Dict(
    :fixed => (
        batch_size = FixedICRa1e4SparsityStudy.FIXED_SPARSITY_BATCH_SIZE,
        validation_batch_size = FixedICRa1e4SparsityStudy.FIXED_SPARSITY_VALIDATION_BATCH_SIZE,
        learning_rate = FixedICRa1e4SparsityStudy.FIXED_SPARSITY_LEARNING_RATE,
        evaluation_interval = FixedICRa1e4SparsityStudy.FIXED_SPARSITY_EVALUATION_INTERVAL,
        max_updates = FixedICRa1e4SparsityStudy.FIXED_SPARSITY_UPDATES,
        selection_root = experiment_directory(joinpath(PROJECT_ROOT, "FixedIC_Ra1e4_Sparsity"), EXPERIMENT_IDS.fixed_sparsity),
        # The shipped paper_snapshot keeps the original identifier.
        experiments = (:fixed_sparsity_regularizer_comparison, :package7_fixed_regularizer_comparison),
        distillation_protocol = :fixed,
        rayleigh = 1.0e4,
    ),
    :varying => (
        batch_size = VaryingICRa1e4SparsityStudy.VARYING_SPARSITY_BATCH_SIZE,
        validation_batch_size = VaryingICRa1e4SparsityStudy.VARYING_SPARSITY_VALIDATION_BATCH_SIZE,
        learning_rate = VaryingICRa1e4SparsityStudy.VARYING_SPARSITY_LEARNING_RATE,
        evaluation_interval = VaryingICRa1e4SparsityStudy.VARYING_SPARSITY_EVALUATION_INTERVAL,
        max_updates = VaryingICRa1e4SparsityStudy.VARYING_SPARSITY_UPDATES,
        selection_root = experiment_directory(joinpath(PROJECT_ROOT, "VaryingIC_Ra1e4_Sparsity"), EXPERIMENT_IDS.varying_sparsity),
        experiments = (:varying_sparsity_regularizer_comparison, :package8_varying_regularizer_comparison),
        distillation_protocol = :varying,
        rayleigh = 1.0e4,
    ),
    :ra5e4 => higher_ra_settings(:ra5e4),
    :ra1e5 => higher_ra_settings(:ra1e5),
)

is_higher_ra(protocol) = normalize_protocol(protocol) in (:ra5e4, :ra1e5)

function normalize_protocol(value)::Symbol
    protocol = Symbol(lowercase(strip(string(value))))
    haskey(PROTOCOL_SETTINGS, protocol) || throw(ArgumentError(
        "Protocol must be fixed, varying, ra5e4, or ra1e5, got '$value'.",
    ))
    return protocol
end

# Files a worker needs: run file (nothing = default Ra=1e4 run file), expert
# checkpoint, distillation worker directory, terminal-test baselines, and the
# seed base of the eight terminal-test episodes (seed base + episode index, as
# in the Varying-IC sparsity and Higher-Ra terminal tests).
function protocol_sources(protocol)
    p = normalize_protocol(protocol)
    if is_higher_ra(p)
        source = HigherRaGOStudy.study(p)
        return (
            run_file = source.run_file,
            expert = source.expert,
            worker_directory = joinpath(source.distillation_root, "varying"),
            expert_baseline = source.expert_baseline,
            unactuated_baseline = source.unactuated_baseline,
            evaluation_seed_base = HigherRaGOStudy.HR_MASTER_SEED,
        )
    end
    name = string(p)
    return (
        run_file = nothing,
        expert = joinpath(DISTILLATION_DIRECTORY, "experts", name, "agent.jld2"),
        worker_directory = joinpath(DISTILLATION_DIRECTORY, "worker_results", name),
        expert_baseline = joinpath(PROJECT_ROOT, "Baselines", "results", name, "expert.jld2"),
        unactuated_baseline = joinpath(PROJECT_ROOT, "Baselines", "results", name, "unactuated.jld2"),
        evaluation_seed_base = VaryingICRa1e4SparsityStudy.VARYING_SPARSITY_MASTER_SEED,
    )
end

function normalize_grouping(value)::Symbol
    grouping = Symbol(lowercase(strip(string(value))))
    grouping in (:gc, :sc) || throw(ArgumentError("Grouping must be gc or sc, got '$value'."))
    return grouping
end

# Same apprentice-initialization and batch-order seeds as the regularized
# replicates (Fixed-IC sparsity, Varying-IC sparsity, or Higher-Ra GO/GR study).
function seed_plan(protocol, replicate::Integer)
    p = normalize_protocol(protocol)
    p === :fixed && return FixedICRa1e4SparsityStudy.seed_plan(replicate)
    p === :varying && return VaryingICRa1e4SparsityStudy.seed_plan(replicate)
    plan = HigherRaGOStudy.seed_plan(replicate)
    return (; replicate = plan.replicate, apprentice_seed = plan.apprentice_seed, batch_seed = plan.batch_seed)
end

group_count(grouping) = normalize_grouping(grouping) === :gc ?
    AGENT_DELTA * VERTICAL_SENSORS : length(CHANNEL_NAMES) * AGENT_DELTA * VERTICAL_SENSORS

# Group numbering follows `get_row_groups` in Expert_Apprentice.jl: the stencil is
# reshaped column-major as (channel, phase, row) for SC and (phase, row) for GC.
# `phase` in 0:3 selects the window columns WINDOW_CENTER + phase + 4k.
function group_coordinates(grouping, index::Integer)
    g = normalize_grouping(grouping)
    1 <= index <= group_count(g) || throw(ArgumentError("Group index $index is outside 1:$(group_count(g))."))
    zero_based = index - 1
    if g === :gc
        phase = zero_based % AGENT_DELTA
        row = zero_based ÷ AGENT_DELTA + 1
        return (channel = nothing, phase, row)
    end
    channel = zero_based % 3 + 1
    phase = (zero_based ÷ 3) % AGENT_DELTA
    row = zero_based ÷ (3 * AGENT_DELTA) + 1
    return (; channel, phase, row)
end

function group_index(grouping; channel = nothing, phase::Integer, row::Integer)
    g = normalize_grouping(grouping)
    0 <= phase < AGENT_DELTA || throw(ArgumentError("phase must be in 0:3."))
    1 <= row <= VERTICAL_SENSORS || throw(ArgumentError("row must be in 1:$VERTICAL_SENSORS."))
    g === :gc && return 1 + phase + AGENT_DELTA * (row - 1)
    channel isa Integer && 1 <= channel <= 3 || throw(ArgumentError("SC groups need channel in 1:3."))
    return channel + 3 * phase + 3 * AGENT_DELTA * (row - 1)
end

# Independent construction of the local (360-entry) input indices of one group.
# The worker asserts that this agrees with `get_row_groups`.
function group_local_indices(grouping, index::Integer)
    coordinates = group_coordinates(grouping, index)
    channels = isnothing(coordinates.channel) ? (1:3) : (coordinates.channel:coordinates.channel)
    columns = [column for column in 1:WINDOW_SIZE if mod(column - WINDOW_CENTER - coordinates.phase, AGENT_DELTA) == 0]
    linear = LinearIndices((3, WINDOW_SIZE, VERTICAL_SENSORS))
    return sort!([linear[channel, column, coordinates.row] for channel in channels for column in columns])
end

function group_label(grouping, index::Integer)
    c = group_coordinates(grouping, index)
    channel = isnothing(c.channel) ? "all_channels" : CHANNEL_NAMES[c.channel]
    return @sprintf("%s_g%02d_row%d_phase%d_%s", lowercase(string(normalize_grouping(grouping))), index, c.row, c.phase, channel)
end

# Reads the frozen, validation-selected candidate of a Fixed-IC/Varying-IC sparsity configuration
# (for example "go-gc"). Only validation information is used: the returned
# target is the candidate's validation MSE.
function selected_candidate(protocol, configuration::AbstractString)
    is_higher_ra(protocol) && error("--selected is implemented for the Fixed-IC/Varying-IC sparsity protocols only.")
    settings = PROTOCOL_SETTINGS[normalize_protocol(protocol)]
    path = abspath(joinpath(settings.selection_root, configuration, "analysis", "selected_test_candidate.jld2"))
    isfile(path) || error("Frozen selection is missing: $path")
    selection = JLD2.load(path)
    Bool(selection["frozen_before_test"]) || error("Selection was not frozen before testing: $path")
    Bool(get(selection, "selection_uses_test_data", false)) && error("Selection used test data: $path")
    Symbol(selection["experiment"]) in settings.experiments || error("Unexpected experiment in $path")
    candidate = selection["candidate"]
    string(candidate[:configuration]) == configuration || error("Configuration mismatch in $path")
    group_mask = Bool.(collect(candidate[:group_mask]))
    return (
        path,
        configuration,
        grouping = endswith(configuration, "-gc") ? :gc : :sc,
        groups = findall(group_mask),
        mask = Float32.(collect(candidate[:mask])),
        validation_mse = Float64(candidate[:validation_matching]),
        replicate = Int(candidate[:replicate]),
        update = Int(candidate[:update]),
        threshold_value = Float64(candidate[:threshold_value]),
        regularization_strength = Float64(candidate[:regularization_strength]),
        candidate_id = string(candidate[:candidate_id]),
    )
end

# Groups of the validation-selected GO/GR masks, for orientation in the maps:
# Dict((grouping, group index) => ["GO", ...]). Fixed-IC/Varying-IC sparsity use the frozen
# selection of each configuration; the Higher-Ra and Simple-NNA studies freeze
# one or several candidates per configuration, of which the sparsest one (the
# standard validation-selected candidate) is used. For the IPPO-style dense
# apprentice the references come from the Simple-NNA (dense-apprentice) study.
function sparsest_frozen_groups(analysis_directory)
    plural = joinpath(analysis_directory, "selected_test_candidates.jld2")
    path = isfile(plural) ? plural : joinpath(analysis_directory, "selected_test_candidate.jld2")
    selection = JLD2.load(path)
    Bool(selection["frozen_before_test"]) && !Bool(get(selection, "selection_uses_test_data", false)) ||
        error("Selection in $path is not a validation-only frozen selection.")
    candidates = haskey(selection, "candidates") ?
        [entry[:candidate] for entry in selection["candidates"]] : [selection["candidate"]]
    sparsest = candidates[argmin([Int(candidate[:active_inputs]) for candidate in candidates])]
    return findall(Bool.(collect(sparsest[:group_mask])))
end

# With single_group_only = true, only selections that consist of exactly one
# group are returned (paper figures of the single-group scan).
function reference_groups(protocol, architecture = :mat; single_group_only::Bool = false)
    p = normalize_protocol(protocol)
    a = normalize_architecture(architecture)
    references = Dict{Tuple{Symbol, Int}, Vector{String}}()
    for configuration in REFERENCE_CONFIGURATIONS
        method = uppercase(first(split(configuration, "-")))
        grouping = endswith(configuration, "-gc") ? :gc : :sc
        groups = try
            if a === :ippo
                p === :varying || error("Dense-apprentice references exist for Varying IC, Ra=1e4 only.")
                sparsest_frozen_groups(joinpath(SIMPLE_NNA_SELECTION_ROOT, configuration, "analysis"))
            elseif is_higher_ra(p)
                sparsest_frozen_groups(joinpath(PROTOCOL_SETTINGS[p].selection_root, configuration, "analysis"))
            else
                selected_candidate(p, configuration).groups
            end
        catch exception
            @warn "No reference selection for $p $configuration." exception
            Int[]
        end
        single_group_only && length(groups) != 1 && continue
        for group in groups
            push!(get!(references, (grouping, group), String[]), method)
        end
    end
    return references
end

# --- Positional-encoding shift (PE-shift scan) ---------------------------------
#
# The observations carry the sinusoidal positional encoding of jeon2024 added to
# the temperature channel of the global sensor tensor: sin(2π h / 48) on
# horizontal sensor h, for all eight rows (featurize in the run files and
# global_sensor_observation in DistillationCorpus.jl). The PE-shift scan moves
# this encoding to another channel: subtract it from temperature and add it,
# with the same amplitude, to the target channel. Nothing else changes.
#
# Each shifted value is computed in Float64 from the stored Float32 value and
# the Float64 encoding and rounded to Float32 once, as the original encoding was
# added. For the target channel T the shift is the identity by definition
# (subtracting and re-adding in floating point is not guaranteed to be bit-exact);
# the scan's checks verify that the complete shifted data path then reproduces
# the original observations bit for bit.
const PE_CHANNEL_CODES = ("T", "w", "u")            # order of CHANNEL_NAMES
const PE_HORIZONTAL_SENSORS = 48

function normalize_pe_channel(value)::Int
    text = lowercase(strip(string(value)))
    for (index, (code, name)) in enumerate(zip(PE_CHANNEL_CODES, CHANNEL_NAMES))
        text in (lowercase(code), name) && return index
    end
    throw(ArgumentError("PE channel must be T, w, or u (temperature, vertical_velocity, horizontal_velocity), got '$value'."))
end

pe_channel_code(channel::Integer) = PE_CHANNEL_CODES[channel]

# results/<protocol>[_ippo]_pe_<channel>, next to the unshifted scans.
pe_results_subdirectory(protocol, architecture, channel::Integer) =
    results_subdirectory(protocol, architecture) * "_pe_" * pe_channel_code(channel)

# Same expression as featurize and global_sensor_observation.
joon_pe_value(horizontal_index::Integer) = sin((2 * pi / PE_HORIZONTAL_SENSORS) * horizontal_index)

shifted(value::Float32, change::Float64) = Float32(Float64(value) + change)

# Global sensor tensors 3 x 48 x 8 (x samples), in place.
function shift_pe_global!(observations::AbstractArray{Float32}, channel::Integer)
    1 <= channel <= 3 || throw(ArgumentError("PE channel must be in 1:3."))
    size(observations, 1) == 3 && size(observations, 2) == PE_HORIZONTAL_SENSORS ||
        error("Expected a 3 x $PE_HORIZONTAL_SENSORS x ... global sensor tensor, got $(size(observations)).")
    channel == 1 && return observations
    trailing = ntuple(_ -> Colon(), ndims(observations) - 2)
    for horizontal in 1:PE_HORIZONTAL_SENSORS
        encoding = joon_pe_value(horizontal)
        temperature = view(observations, 1, horizontal, trailing...)
        target = view(observations, channel, horizontal, trailing...)
        temperature .= shifted.(temperature, -encoding)
        target .= shifted.(target, encoding)
    end
    return observations
end

# Local agent observations 360 x 12 (x samples), in place. Rows are the
# column-major (channel, window column, sensor row) layout of featurize and
# local_mat_observation; window column k of the agent at sensor index i is the
# horizontal sensor mod1(i + k - 8, 48).
function shift_pe_local!(observations::AbstractArray{Float32}, channel::Integer;
                         actuator_sensor_indices, window_size::Integer = WINDOW_SIZE)
    1 <= channel <= 3 || throw(ArgumentError("PE channel must be in 1:3."))
    linear = LinearIndices((3, window_size, VERTICAL_SENSORS))
    size(observations, 1) == length(linear) && size(observations, 2) == length(actuator_sensor_indices) ||
        error("Expected $(length(linear)) x $(length(actuator_sensor_indices)) local observations, got $(size(observations)).")
    channel == 1 && return observations
    half = fld(window_size, 2)
    for (actor, sensor) in enumerate(actuator_sensor_indices), (column, offset) in enumerate(-half:half)
        encoding = joon_pe_value(mod1(Int(sensor) + offset, PE_HORIZONTAL_SENSORS))
        for row in 1:VERTICAL_SENSORS, sample in 1:size(observations, 3)
            observations[linear[1, column, row], actor, sample] = shifted(observations[linear[1, column, row], actor, sample], -encoding)
            observations[linear[channel, column, row], actor, sample] = shifted(observations[linear[channel, column, row], actor, sample], encoding)
        end
    end
    return observations
end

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

end
