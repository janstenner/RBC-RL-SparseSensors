ENV["GKSwstype"] = get(ENV, "GKSwstype", "100")

using Dates
using JLD2
using PlotlyJS
using Printf
using Statistics

include(joinpath(@__DIR__, "MATStabilityExperiment.jl"))
using .MATStabilityExperiment

const CONFIG_NAMES = Tuple(config.name for config in MAT_CONFIGS)
const PROTOCOLS = (:fixed, :varying)
const FINAL_WINDOW = 100
# Display names (Non-modified, Modified 1-4) come from MATStabilityExperiment.
# Non-modified, Modified 3, and Modified 4 keep their previous colors.
const CONFIG_RGB = Dict(
    :python_like => (39, 125, 161),
    :modified_value_branch => (67, 170, 139),
    :modified_attention_order => (123, 94, 167),
    :modified_half => (242, 161, 58),
    :modified_full => (180, 26, 92),
)
const CONFIG_COLORS = Dict(
    name => @sprintf("#%02X%02X%02X", rgb...) for (name, rgb) in CONFIG_RGB
)
const CONFIG_RUN_COLORS = Dict(
    name => "rgba($(rgb[1]), $(rgb[2]), $(rgb[3]), 0.22)" for (name, rgb) in CONFIG_RGB
)
const CONFIG_RIBBON_COLORS = Dict(
    name => "rgba($(rgb[1]), $(rgb[2]), $(rgb[3]), 0.18)" for (name, rgb) in CONFIG_RGB
)
const PROTOCOL_DISPLAY_NAMES = Dict(:fixed => "Fixed IC", :varying => "Varying IC")
const WINDOW = 50

function usage(io::IO = stdout)
    println(
        io,
        """
        Usage:
          julia --project=. MAT_Stability/collect_results.jl [options]

        Options:
          --results-dir DIR  Result root (default: MAT_Stability/results).
          --output-dir DIR   Collector output directory (default: <results>/collected).
          --help             Show this message.

        Missing protocols, replicates, and configurations are ignored. Every
        complete, valid result file that is present is collected.
        """,
    )
end

function parse_arguments(arguments)
    options = Dict{String, Any}(
        "results_dir" => joinpath(@__DIR__, "results"),
        "output_dir" => nothing,
    )

    index = 1
    while index <= length(arguments)
        argument = arguments[index]
        if argument == "--help"
            usage()
            return nothing
        elseif argument in ("--results-dir", "--output-dir")
            index == length(arguments) && error("Missing value after $argument.")
            options[replace(argument[3:end], "-" => "_")] = arguments[index + 1]
            index += 1
        else
            error("Unknown argument '$argument'. Use --help for usage.")
        end
        index += 1
    end

    options["results_dir"] = abspath(options["results_dir"])
    if isnothing(options["output_dir"])
        options["output_dir"] = joinpath(options["results_dir"], "collected")
    else
        options["output_dir"] = abspath(options["output_dir"])
    end
    return options
end

function result_path(results_directory, protocol, replicate, config_name)
    return joinpath(
        results_directory,
        string(protocol),
        @sprintf("replicate_%02d", replicate),
        string(config_name) * ".jld2",
    )
end

function load_record(path)
    return JLD2.jldopen(path, "r") do file
        status = read(file, "status")
        status == "complete" || return (
            status = status,
            error_message = haskey(file, "error_message") ?
                            read(file, "error_message") : "unknown failure",
        )
        (
            status = status,
            protocol = Symbol(read(file, "protocol")),
            replicate = Int(read(file, "replicate")),
            config_name = Symbol(read(file, "config_name")),
            run_seed = Int(read(file, "run_seed")),
            ic_seed = Int(read(file, "ic_seed")),
            episode_target = Int(read(file, "episode_target")),
            episodes_completed = Int(read(file, "episodes_completed")),
            elapsed_seconds = Float64(read(file, "elapsed_seconds")),
            shared_initial_hash = read(file, "shared_initial_hash"),
            full_initial_hash = read(file, "full_initial_hash"),
            policy_rng_probe = read(file, "policy_rng_probe"),
            initial_condition_probe = read(file, "initial_condition_probe"),
            initial_condition_trace = read(file, "initial_condition_trace"),
            rewards = Float64.(read(file, "rewards")),
            rewards_all_timesteps = Float64.(read(file, "rewards_all_timesteps")),
            errored_episodes = Int.(read(file, "errored_episodes")),
            best_reward = Float64(read(file, "best_reward")),
            best_episode = Int(read(file, "best_episode")),
        )
    end
end

function validate_record(record, protocol, replicate, config_name)
    record.protocol == protocol || error("Protocol mismatch for $protocol/$replicate/$config_name.")
    record.replicate == replicate || error("Replicate mismatch for $protocol/$replicate/$config_name.")
    record.config_name == config_name || error("Config mismatch for $protocol/$replicate/$config_name.")
    expected_episodes = MATStabilityExperiment.DEFAULT_EPISODES[protocol]
    record.episode_target == expected_episodes || error(
        "$protocol/$replicate/$config_name targeted $(record.episode_target), " *
        "expected $expected_episodes episodes.",
    )
    record.episodes_completed == expected_episodes || error(
        "$protocol/$replicate/$config_name completed $(record.episodes_completed), " *
        "expected $expected_episodes episodes.",
    )
    length(record.rewards) == expected_episodes || error(
        "$protocol/$replicate/$config_name contains $(length(record.rewards)) rewards.",
    )
    return
end

function validate_pairing(records, protocol, replicate)
    available = [
        records[(protocol, replicate, config)]
        for config in CONFIG_NAMES
        if haskey(records, (protocol, replicate, config))
    ]
    isempty(available) && return

    reference = first(available)
    for record in Iterators.drop(available, 1)
        record.run_seed == reference.run_seed || error(
            "Run seeds are not paired for $protocol replicate $replicate.",
        )
        record.ic_seed == reference.ic_seed || error(
            "IC seeds are not paired for $protocol replicate $replicate.",
        )
        record.shared_initial_hash == reference.shared_initial_hash || error(
            "Shared initial weights differ for $protocol replicate $replicate.",
        )
        record.policy_rng_probe == reference.policy_rng_probe || error(
            "Policy RNG states differ for $protocol replicate $replicate.",
        )
        record.initial_condition_probe == reference.initial_condition_probe || error(
            "Initial-condition probes differ for $protocol replicate $replicate.",
        )
        if protocol === :varying
            record.initial_condition_trace == reference.initial_condition_trace || error(
                "Varying-IC sequences differ for replicate $replicate.",
            )
        end
    end

    # All configurations with a separate value branch (Modified 1-4) have the
    # same parameter set and must start from byte-identical complete networks.
    value_branch_records = [
        records[(protocol, replicate, config.name)]
        for config in MAT_CONFIGS
        if config.useSeparateValueChain && haskey(records, (protocol, replicate, config.name))
    ]
    for record in Iterators.drop(value_branch_records, 1)
        record.full_initial_hash == first(value_branch_records).full_initial_hash || error(
            "Value-branch configurations start from different initial networks for " *
            "$protocol replicate $replicate.",
        )
    end
    return
end

function collect_records(results_directory)
    records = Dict{Tuple{Symbol, Int, Symbol}, Any}()
    problems = String[]

    for protocol in PROTOCOLS, replicate in 1:5, config_name in CONFIG_NAMES
        path = result_path(results_directory, protocol, replicate, config_name)
        isfile(path) || continue

        record = try
            load_record(path)
        catch error_value
            push!(problems, "unreadable: $path ($(sprint(showerror, error_value)))")
            continue
        end
        if record.status != "complete"
            push!(problems, "failed: $path ($(record.error_message))")
            continue
        end

        try
            validate_record(record, protocol, replicate, config_name)
            records[(protocol, replicate, config_name)] = record
        catch error_value
            push!(problems, "invalid: $path ($(sprint(showerror, error_value)))")
        end
    end

    if !isempty(problems)
        println(stderr, join(problems, "\n"))
        println(stderr, "Ignored $(length(problems)) present but unusable result file(s).")
    end

    for protocol in PROTOCOLS, replicate in 1:5
        validate_pairing(records, protocol, replicate)
    end
    return records, problems
end

function metric_rows(records)
    rows = NamedTuple[]
    for protocol in PROTOCOLS, replicate in 1:5, config_name in CONFIG_NAMES
        key = (protocol, replicate, config_name)
        haskey(records, key) || continue
        record = records[key]
        window = min(FINAL_WINDOW, length(record.rewards))
        final_rewards = @view record.rewards[end-window+1:end]
        push!(
            rows,
            (
                protocol = protocol,
                replicate = replicate,
                config = config_name,
                run_seed = record.run_seed,
                ic_seed = record.ic_seed,
                episodes = record.episodes_completed,
                final_window = window,
                final_reward_mean = mean(final_rewards),
                final_reward_std = std(final_rewards; corrected = false),
                last_reward = last(record.rewards),
                best_reward = record.best_reward,
                best_episode = record.best_episode,
                errored_episode_count = length(record.errored_episodes),
                elapsed_seconds = record.elapsed_seconds,
            ),
        )
    end
    return rows
end

function write_csv(path, rows)
    open(path, "w") do io
        println(
            io,
            "protocol,replicate,config,run_seed,ic_seed,episodes,final_window," *
            "final_reward_mean,final_reward_std,last_reward,best_reward,best_episode," *
            "errored_episode_count,elapsed_seconds",
        )
        for row in rows
            println(
                io,
                join(
                    (
                        row.protocol,
                        row.replicate,
                        row.config,
                        row.run_seed,
                        row.ic_seed,
                        row.episodes,
                        row.final_window,
                        row.final_reward_mean,
                        row.final_reward_std,
                        row.last_reward,
                        row.best_reward,
                        row.best_episode,
                        row.errored_episode_count,
                        row.elapsed_seconds,
                    ),
                    ",",
                ),
            )
        end
    end
    return path
end

rolling_mean(values, width = WINDOW) = length(values) < width ? Float64[] : [
    mean(@view values[(index - width + 1):index]) for index in width:length(values)
]

function preserved_subplot_axis(plot_handle, key::Symbol, styling)
    existing = get(plot_handle.plot.layout.fields, key, Dict{Any, Any}())
    fields = Dict{Symbol, Any}(Symbol(name) => value for (name, value) in existing)
    merge!(fields, styling.fields)
    return attr(; fields...)
end

function plot_learning_curves(records, output_directory)
    plot_handle = make_subplots(
        rows = 1,
        cols = 2,
        horizontal_spacing = 0.08,
        subplot_titles = reshape(["(a) Fixed IC", "(b) Varying IC"], :, 1),
    )
    trace_count = 0
    for (column, protocol) in enumerate(PROTOCOLS)
        for (config_index, config_name) in enumerate(CONFIG_NAMES)
            series = [
                rolling_mean(records[(protocol, replicate, config_name)].rewards)
                for replicate in 1:5
                if haskey(records, (protocol, replicate, config_name))
            ]
            filter!(!isempty, series)
            isempty(series) && continue
            episode_count = minimum(length, series)
            episode_count == 0 && continue
            values = reduce(hcat, [run[1:episode_count] for run in series])
            means = vec(mean(values; dims = 2))
            medians = [median(@view values[index, :]) for index in 1:episode_count]
            q25 = [quantile(@view(values[index, :]), 0.25) for index in 1:episode_count]
            q75 = [quantile(@view(values[index, :]), 0.75) for index in 1:episode_count]
            episodes = collect(WINDOW:(WINDOW + episode_count - 1))
            add_trace!(
                plot_handle,
                scatter(
                    x = episodes,
                    y = q25,
                    mode = "lines",
                    line = attr(width = 0),
                    hoverinfo = "skip",
                    showlegend = false,
                ),
                row = 1,
                col = column,
            )
            add_trace!(
                plot_handle,
                scatter(
                    x = episodes,
                    y = q75,
                    mode = "lines",
                    line = attr(width = 0),
                    fill = "tonexty",
                    fillcolor = CONFIG_RIBBON_COLORS[config_name],
                    hoverinfo = "skip",
                    showlegend = false,
                ),
                row = 1,
                col = column,
            )
            for (index, run) in enumerate(series)
                add_trace!(
                    plot_handle,
                    scatter(
                        x = episodes,
                        y = run[1:episode_count],
                        mode = "lines",
                        name = "$(CONFIG_DISPLAY_NAMES[config_name]) runs (n=$(length(series)))",
                        legendgroup = "$(config_name)_runs",
                        legendrank = 10 * config_index,
                        showlegend = false,
                        line = attr(
                            color = CONFIG_RUN_COLORS[config_name],
                            width = 1.25,
                        ),
                        hoverinfo = "skip",
                    ),
                    row = 1,
                    col = column,
                )
            end
            add_trace!(
                plot_handle,
                scatter(
                    x = episodes,
                    y = medians,
                    mode = "lines",
                    name = CONFIG_DISPLAY_NAMES[config_name],
                    legendgroup = "$(config_name)_median",
                    legendrank = config_index,
                    showlegend = column == 1,
                    line = attr(color = CONFIG_COLORS[config_name], width = 3),
                    hovertemplate = "Episode %{x}<br>Median %{y:.2f}<extra>%{fullData.name}</extra>",
                ),
                row = 1,
                col = column,
            )
            add_trace!(
                plot_handle,
                scatter(
                    x = episodes,
                    y = means,
                    mode = "lines",
                    name = "$(CONFIG_DISPLAY_NAMES[config_name]) mean",
                    legendgroup = "$(config_name)_mean",
                    legendrank = 100 + config_index,
                    showlegend = false,
                    line = attr(color = CONFIG_COLORS[config_name], width = 2, dash = "dash"),
                    hovertemplate = "Episode %{x}<br>Mean %{y:.2f}<extra>%{fullData.name}</extra>",
                ),
                row = 1,
                col = column,
            )
            trace_count += 1
        end
    end
    trace_count == 0 && return String[]

    for (name, rank, line_style) in (
        ("Individual runs", 10, attr(color = "rgba(70, 70, 70, 0.30)", width = 1.25)),
        ("Median + IQR", 11, attr(color = "#555555", width = 3)),
        ("Arithmetic mean", 12, attr(color = "#555555", width = 2, dash = "dash")),
    )
        add_trace!(
            plot_handle,
            scatter(
                x = [NaN],
                y = [NaN],
                mode = "lines",
                name = name,
                legendrank = rank,
                showlegend = true,
                line = line_style,
                hoverinfo = "skip",
            ),
            row = 1,
            col = 1,
        )
    end

    xaxis_style = attr(
        title = attr(text = "Episode", standoff = 12),
        showline = true,
        mirror = true,
        linecolor = "#3A3A3A",
        linewidth = 1,
        ticks = "outside",
        gridcolor = "#E6E6E6",
        zeroline = false,
    )
    yaxis_style = attr(
        showline = true,
        mirror = true,
        linecolor = "#3A3A3A",
        linewidth = 1,
        ticks = "outside",
        gridcolor = "#E6E6E6",
        zeroline = false,
    )
    yaxis_fields = Dict{Symbol, Any}(yaxis_style.fields)
    yaxis_fields[:title] = attr(text = "Reward ($WINDOW-episode rolling mean)", standoff = 12)
    yaxis_with_title = attr(; yaxis_fields...)
    left_xaxis_fields = Dict{Symbol, Any}(xaxis_style.fields)
    left_xaxis_fields[:domain] = [0.0, 0.46]
    left_xaxis = attr(; left_xaxis_fields...)
    right_xaxis_fields = Dict{Symbol, Any}(xaxis_style.fields)
    right_xaxis_fields[:domain] = [0.54, 1.0]
    right_xaxis = attr(; right_xaxis_fields...)
    subplot_annotations = plot_handle.plot.layout.fields[:annotations]
    subplot_annotations[1].fields[:x] = 0.23
    subplot_annotations[1].fields[:font] = attr(size = 30, color = "#252525")
    subplot_annotations[2].fields[:x] = 0.77
    subplot_annotations[2].fields[:font] = attr(size = 30, color = "#252525")
    relayout!(
        plot_handle,
        template = "plotly_white",
        paper_bgcolor = "white",
        plot_bgcolor = "white",
        width = 1500,
        height = 700,
        margin = attr(l = 125, r = 35, t = 85, b = 175),
        font = attr(family = "Arial, sans-serif", size = 26, color = "#303030"),
        xaxis = preserved_subplot_axis(plot_handle, :xaxis, left_xaxis),
        xaxis2 = preserved_subplot_axis(plot_handle, :xaxis2, right_xaxis),
        yaxis = preserved_subplot_axis(plot_handle, :yaxis, yaxis_with_title),
        yaxis2 = preserved_subplot_axis(plot_handle, :yaxis2, yaxis_style),
        legend = attr(
            orientation = "h",
            x = 0.5,
            y = -0.24,
            xanchor = "center",
            yanchor = "top",
            traceorder = "normal",
            bgcolor = "rgba(255, 255, 255, 0.92)",
            bordercolor = "#CFCFCF",
            borderwidth = 1,
            font = attr(size = 24),
        ),
        hovermode = "x unified",
    )
    output = joinpath(output_directory, "learning_curves_combined.svg")
    PlotlyJS.savefig(plot_handle, output; width = 1500, height = 700)
    pdf_output = splitext(output)[1] * ".pdf"
    PlotlyJS.savefig(plot_handle, pdf_output; width = 1500, height = 700)
    return [output, pdf_output]
end

function plot_final_performance(rows, output_directory)
    plot_handle = make_subplots(
        rows = 1,
        cols = 2,
        horizontal_spacing = 0.10,
        subplot_titles = reshape(["(a) Fixed IC", "(b) Varying IC"], :, 1),
    )
    trace_count = 0
    for (column, protocol) in enumerate(PROTOCOLS)
        protocol_rows = filter(row -> row.protocol === protocol, rows)
        isempty(protocol_rows) && continue
        for (index, config_name) in enumerate(CONFIG_NAMES)
            values = [
                row.final_reward_mean
                for row in protocol_rows
                if row.config === config_name
            ]
            isempty(values) && continue
            positions = index .+ collect(range(-0.07, 0.07; length = length(values)))
            add_trace!(
                plot_handle,
                scatter(
                    x = positions,
                    y = values,
                    mode = "markers",
                    name = "Individual runs",
                    legendgroup = "individual",
                    showlegend = column == 1 && index == 1,
                    marker = attr(
                        color = CONFIG_COLORS[config_name],
                        size = 10,
                        opacity = 0.85,
                        line = attr(color = "white", width = 1),
                    ),
                    text = ["run $replicate" for replicate in 1:length(values)],
                    hovertemplate = "%{text}<br>Final-100 mean %{y:.2f}<extra></extra>",
                ),
                row = 1,
                col = column,
            )
            add_trace!(
                plot_handle,
                scatter(
                    x = [index],
                    y = [mean(values)],
                    mode = "markers",
                    name = "Arithmetic mean",
                    legendgroup = "mean",
                    showlegend = column == 1 && index == 1,
                    marker = attr(
                        color = CONFIG_COLORS[config_name],
                        symbol = "diamond",
                        size = 15,
                        line = attr(color = "#202020", width = 1.5),
                    ),
                    hovertemplate = "Arithmetic mean %{y:.2f}<extra></extra>",
                ),
                row = 1,
                col = column,
            )
            trace_count += 1
        end
    end
    trace_count == 0 && return String[]

    xaxis_style = attr(
        title = attr(text = "Configuration", standoff = 14),
        tickmode = "array",
        tickvals = collect(1:length(CONFIG_NAMES)),
        ticktext = [CONFIG_DISPLAY_NAMES[name] for name in CONFIG_NAMES],
        range = [0.55, length(CONFIG_NAMES) + 0.45],
        showline = true,
        mirror = true,
        linecolor = "#3A3A3A",
        ticks = "outside",
        showgrid = false,
        zeroline = false,
    )
    yaxis_style = attr(
        showline = true,
        mirror = true,
        linecolor = "#3A3A3A",
        ticks = "outside",
        gridcolor = "#E6E6E6",
        zeroline = false,
    )
    yaxis_fields = Dict{Symbol, Any}(yaxis_style.fields)
    yaxis_fields[:title] = attr(text = "Mean episode reward", standoff = 12)
    yaxis_with_title = attr(; yaxis_fields...)
    left_xaxis_fields = Dict{Symbol, Any}(xaxis_style.fields)
    left_xaxis_fields[:domain] = [0.0, 0.46]
    left_xaxis = attr(; left_xaxis_fields...)
    right_xaxis_fields = Dict{Symbol, Any}(xaxis_style.fields)
    right_xaxis_fields[:domain] = [0.54, 1.0]
    right_xaxis = attr(; right_xaxis_fields...)
    subplot_annotations = plot_handle.plot.layout.fields[:annotations]
    subplot_annotations[1].fields[:x] = 0.23
    subplot_annotations[1].fields[:font] = attr(size = 30, color = "#252525")
    subplot_annotations[2].fields[:x] = 0.77
    subplot_annotations[2].fields[:font] = attr(size = 30, color = "#252525")
    relayout!(
        plot_handle,
        template = "plotly_white",
        paper_bgcolor = "white",
        plot_bgcolor = "white",
        width = 1400,
        height = 650,
        margin = attr(l = 125, r = 35, t = 85, b = 160),
        font = attr(family = "Arial, sans-serif", size = 26, color = "#303030"),
        xaxis = preserved_subplot_axis(plot_handle, :xaxis, left_xaxis),
        xaxis2 = preserved_subplot_axis(plot_handle, :xaxis2, right_xaxis),
        yaxis = preserved_subplot_axis(plot_handle, :yaxis, yaxis_with_title),
        yaxis2 = preserved_subplot_axis(plot_handle, :yaxis2, yaxis_style),
        legend = attr(
            orientation = "h",
            x = 0.5,
            y = -0.28,
            xanchor = "center",
            yanchor = "top",
            bgcolor = "rgba(255, 255, 255, 0.92)",
            bordercolor = "#CFCFCF",
            borderwidth = 1,
            font = attr(size = 24),
        ),
    )
    output = joinpath(output_directory, "final_performance_combined.svg")
    PlotlyJS.savefig(plot_handle, output; width = 1400, height = 650)
    return [output]
end

function plot_runtimes(rows, output_directory)
    outputs = String[]
    for protocol in PROTOCOLS
        protocol_rows = filter(row -> row.protocol === protocol, rows)
        isempty(protocol_rows) && continue
        traces = PlotlyJS.GenericTrace[]
        for (index, config_name) in enumerate(CONFIG_NAMES)
            values = [
                row.elapsed_seconds / 3600
                for row in protocol_rows
                if row.config === config_name
            ]
            isempty(values) && continue
            positions = index .+ collect(range(-0.07, 0.07; length = length(values)))
            push!(
                traces,
                scatter(
                    x = positions,
                    y = values,
                    mode = "markers",
                    name = "Individual runs",
                    legendgroup = "individual",
                    showlegend = index == 1,
                    marker = attr(
                        color = CONFIG_COLORS[config_name],
                        size = 10,
                        opacity = 0.85,
                        line = attr(color = "white", width = 1),
                    ),
                    text = ["run $replicate" for replicate in 1:length(values)],
                    hovertemplate = "%{text}<br>Runtime %{y:.2f} h<extra></extra>",
                ),
            )
            push!(
                traces,
                scatter(
                    x = [index],
                    y = [mean(values)],
                    mode = "markers",
                    name = "Arithmetic mean",
                    legendgroup = "mean",
                    showlegend = index == 1,
                    marker = attr(
                        color = CONFIG_COLORS[config_name],
                        symbol = "diamond",
                        size = 15,
                        line = attr(color = "#202020", width = 1.5),
                    ),
                    hovertemplate = "Arithmetic mean %{y:.2f} h<extra></extra>",
                ),
            )
        end
        plot_handle = Plot(
            traces,
            Layout(
                template = "plotly_white",
                title = attr(
                    text = "Training runtime - $(PROTOCOL_DISPLAY_NAMES[protocol])",
                    x = 0.5,
                    xanchor = "center",
                    font = attr(size = 22, color = "#252525"),
                ),
                paper_bgcolor = "white",
                plot_bgcolor = "white",
                width = 900,
                height = 560,
                margin = attr(l = 90, r = 30, t = 80, b = 85),
                font = attr(family = "Arial, sans-serif", size = 15, color = "#303030"),
                xaxis = attr(
                    title = attr(text = "Configuration", standoff = 14),
                    tickmode = "array",
                    tickvals = collect(1:length(CONFIG_NAMES)),
                    ticktext = [CONFIG_DISPLAY_NAMES[name] for name in CONFIG_NAMES],
                    range = [0.55, length(CONFIG_NAMES) + 0.45],
                    showline = true,
                    mirror = true,
                    linecolor = "#3A3A3A",
                    ticks = "outside",
                    showgrid = false,
                    zeroline = false,
                ),
                yaxis = attr(
                    title = attr(text = "Hours", standoff = 12),
                    showline = true,
                    mirror = true,
                    linecolor = "#3A3A3A",
                    ticks = "outside",
                    gridcolor = "#E6E6E6",
                    zeroline = false,
                ),
                legend = attr(
                    x = 0.985,
                    y = 0.02,
                    xanchor = "right",
                    yanchor = "bottom",
                    bgcolor = "rgba(255, 255, 255, 0.92)",
                    bordercolor = "#CFCFCF",
                    borderwidth = 1,
                    font = attr(size = 13),
                ),
            ),
        )
        output = joinpath(output_directory, "runtimes_$(protocol).svg")
        PlotlyJS.savefig(plot_handle, output; width = 900, height = 560)
        push!(outputs, output)
    end
    return outputs
end

function main(arguments = ARGS)
    options = parse_arguments(arguments)
    isnothing(options) && return
    results_directory = options["results_dir"]
    output_directory = options["output_dir"]
    mkpath(output_directory)

    records, problems = collect_records(results_directory)
    rows = metric_rows(records)
    csv_path = write_csv(joinpath(output_directory, "metrics.csv"), rows)

    for protocol in PROTOCOLS
        for prefix in ("learning_curves", "final_performance", "runtimes")
            for extension in ("png", "svg")
                rm(joinpath(output_directory, "$(prefix)_$(protocol).$(extension)"); force = true)
            end
        end
    end
    for prefix in ("learning_curves_combined", "final_performance_combined")
        for extension in ("png", "svg")
            rm(joinpath(output_directory, "$(prefix).$(extension)"); force = true)
        end
    end

    plot_paths = vcat(
        plot_learning_curves(records, output_directory),
        plot_final_performance(rows, output_directory),
        plot_runtimes(rows, output_directory),
    )
    summary_path = joinpath(output_directory, "summary.jld2")
    JLD2.jldsave(
        summary_path;
        schema_version = 1,
        collected_at = string(now()),
        results_directory = results_directory,
        complete_result_count = length(records),
        maximum_design_result_count = length(PROTOCOLS) * 5 * length(CONFIG_NAMES),
        problems = problems,
        metrics = rows,
        generated_plots = plot_paths,
    )

    println("Collected $(length(records)) complete result file(s).")
    println("Metrics: $csv_path")
    println("Summary: $summary_path")
    for path in plot_paths
        println("Plot: $path")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    try
        main()
    catch error_value
        Base.display_error(stderr, error_value, catch_backtrace())
        exit(1)
    end
end
