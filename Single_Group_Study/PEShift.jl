# Checks of the positional-encoding shift (PE-shift scan) that need the loaded
# run file and corpus. Included by train_fixed_mask.jl and test_pe_shift_extended.jl
# after SingleGroupStudy.jl; the functions use the globals of Expert_Apprentice.jl (featurize, local_mat_observation, distillation_batch,
# env, actuators_to_sensors, window_size) and are called only after it has been
# included.
#
# The shift itself (shift_pe_global!, shift_pe_local!) lives in SingleGroupStudy.jl.

# The encoding of SingleGroupStudy.joon_pe_value is the one of the run file:
# featurize of an all-zero state contains only the encoding.
function pe_check_function()
    encoding_only = featurize(zeros(size(env.y)))
    global_encoding = zeros(Float32, 3, sensors[1], sensors[2])
    for horizontal in 1:sensors[1]
        global_encoding[1, horizontal, :] .= Float32(joon_pe_value(horizontal))
    end
    expected = local_mat_observation(global_encoding; actuator_sensor_indices = actuators_to_sensors, window_size)
    encoding_only == expected || error("joon_pe_value differs from the encoding of featurize.")
    return true
end

# Applies the scan's shift to copies of the stored global observations of the
# given samples and returns the local windows the apprentice is trained on.
function pe_shifted_batch(dataset, indices, channel)
    global_batch = shift_pe_global!(Array(view(dataset[:observations], :, :, :, indices)), channel)
    return local_mat_observation_batch(global_batch; actuator_sensor_indices = actuators_to_sensors, window_size)
end

# 1. For T: the shifted data path reproduces the original windows bit for bit.
# 2. For every channel: shifting the global tensor before building the windows
#    (training) equals shifting the windows (closed-loop test) bit for bit.
# 3. For every channel: temperature loses and the target channel gains exactly
#    the encoding, up to Float32 rounding; the other channel is unchanged.
function pe_check_dataset(dataset, indices; channels = 1:3, label = "")
    original = distillation_batch(dataset, indices; actuator_sensor_indices = actuators_to_sensors, window_size).observations
    pe_shifted_batch(dataset, indices, 1) == original ||
        error("PE shift to T does not reproduce the original $label observations bit for bit.")
    stored = Array(view(dataset[:observations], :, :, :, indices))
    report = Dict{String, Float64}()
    for channel in channels
        channel == 1 && continue
        global_path = pe_shifted_batch(dataset, indices, channel)
        local_path = shift_pe_local!(copy(original), channel; actuator_sensor_indices = actuators_to_sensors, window_size)
        global_path == local_path || error("Global and local PE shift to $(pe_channel_code(channel)) differ on $label samples.")
        moved = shift_pe_global!(copy(stored), channel)
        encoding = reshape(Float64[joon_pe_value(h) for h in 1:size(stored, 2)], 1, :, 1, 1)
        removed = maximum(abs, Float64.(stored[1:1, :, :, :]) .- Float64.(moved[1:1, :, :, :]) .- encoding)
        added = maximum(abs, Float64.(moved[channel:channel, :, :, :]) .- Float64.(stored[channel:channel, :, :, :]) .- encoding)
        other = only(setdiff(2:3, channel))
        moved[other, :, :, :] == stored[other, :, :, :] || error("PE shift changed the untouched channel.")
        max(removed, added) < 1.0e-5 || error("PE shift to $(pe_channel_code(channel)) deviates by $(max(removed, added)) from the encoding.")
        report[pe_channel_code(channel)] = max(removed, added)
    end
    return report
end

# Closed loop: the apprentice input of the current state. The original
# observation env.state is never modified.
function pe_shifted_state(channel)
    return shift_pe_local!(copy(env.state), channel; actuator_sensor_indices = actuators_to_sensors, window_size)
end

# Closed loop, every step: env.state is the window reconstruction of the
# encoded global tensor (as when the corpus was recorded), and the shifted
# input equals the training-side shift of that tensor.
function pe_check_state(channel, shifted_input)
    encoded = global_sensor_observation(env.y; horizontal_indices = sensor_positions[1],
        vertical_indices = sensor_positions[2], add_joon_position_encoding = true)
    local_mat_observation(encoded; actuator_sensor_indices = actuators_to_sensors, window_size) == env.state ||
        error("env.state is not the window reconstruction of the encoded sensor tensor.")
    expected = local_mat_observation(shift_pe_global!(encoded, channel); actuator_sensor_indices = actuators_to_sensors, window_size)
    shifted_input == expected || error("Closed-loop PE shift differs from the training-side shift.")
    return true
end
