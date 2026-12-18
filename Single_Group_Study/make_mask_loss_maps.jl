# Agent-window maps and summary of the fixed-mask scan.
#
#   julia --project=. Single_Group_Study/make_mask_loss_maps.jl [--protocol varying] [--replicate 1]
#
# Each map shows the 4 x 8 spatial groups of one agent window: the four sensor
# columns of the agent's own actuator segment (window columns 6-9, i.e. offsets
# -2..+1 from the agent's centre column) times the eight sensor rows. Every
# group repeats with period 4 across the 15-column window. The GC map has one
# field per group; the SC map splits every field into temperature, vertical
# velocity, and horizontal velocity.
#
# Validation maps (always): best validation MSE within 100,000 updates.
# Test maps (once closed-loop tests exist, test_fixed_mask.jl): mean full-state
# Nusselt number on the eight test episodes of the protocol, as percent above
# the dense expert on the same episodes (Baselines/results/varying for Ra=1e4,
# Higher_Ra_Study/Baselines/<ra> for ra5e4/ra1e5). Missing tests stay empty. A
# scatter plot relates validation MSE and test deviation.
#
# Protocols: varying (Ra=1e4), ra5e4, ra1e5. The validation-selected GO/GR
# masks of the protocol (Varying-IC sparsity, or the sparsest frozen Higher-Ra candidate)
# are outlined for orientation.
#
# Outputs below results/<protocol>/plots: mask_loss_map_gc/sc,
# mask_test_map_gc/sc, validation_vs_test (.png/.pdf/.html), and
# results/<protocol>/scan_summary_rXX.csv.
#
# --extended-test-set (Varying IC only) uses the 40-episode extended test set
# instead (Extended_Test_Set/results/summary, percent above the MAT expert of
# the same Ra, also for --architecture ippo) and writes
#   results/<scan>/plots_extended/        exploratory maps as above
#   results/<scan>/scan_summary_rXX_extended.csv   incl. 95% bootstrap interval
#   results/<scan>/paper/                 paper panels without titles, ~7.5 pt
#       test_map_gc_extended, test_map_sc_extended (no colour bar),
#       test_map_colorbar_extended, test_map_gc_sc_extended (.pdf/.svg),
#       latex_widths.txt (\textwidth fraction that keeps the text size)
#   results/paper/test_map_mat_vs_dense_ra1e4_extended (with --architecture ippo
#       at Ra=1e4: MAT and dense apprentice, GC and SC, panels (a)-(d)).
# The validation maps are not redrawn in this mode.
using JLD2
using PlotlyJS
using Printf
using Statistics

include(joinpath(@__DIR__, "SingleGroupStudy.jl"))
using .SingleGroupStudy

const RAYLEIGH_LABEL = Dict("fixed" => "Fixed IC, Ra=1e4", "varying" => "Varying IC, Ra=1e4",
                            "ra5e4" => "Varying IC, Ra=5e4", "ra1e5" => "Varying IC, Ra=1e5")

function parse_arguments(arguments)
    values = Dict("protocol" => "varying", "replicate" => "1", "architecture" => "mat")
    extended_test_set = false
    index = 1
    while index <= length(arguments)
        if arguments[index] == "--extended-test-set"
            extended_test_set = true
            index += 1
            continue
        end
        key = replace(arguments[index], r"^--" => "")
        haskey(values, key) && index < length(arguments) || error("Invalid argument $(arguments[index]).")
        values[key] = arguments[index + 1]
        index += 2
    end
    protocol = string(SingleGroupStudy.normalize_protocol(values["protocol"]))
    architecture = normalize_architecture(values["architecture"])
    extended_test_set && !haskey(EXTENDED_RA, protocol) && error("The extended test set covers Varying IC only.")
    return (; protocol, architecture, replicate = parse(Int, values["replicate"]), extended_test_set)
end

# --- MAT versus dense IPPO-style apprentice on identical masks ---------------

function comparison_figures(mat_rows, ippo_rows, setting, output)
    key(r) = (r.grouping, r.index)
    mat = Dict(key(r) => r for r in mat_rows)
    pairs_ = [(mat[key(r)], r) for r in ippo_rows if haskey(mat, key(r))]
    classes = (("GC", r -> r.grouping === :gc, "#555555"), ("SC: T", r -> r.channel == 1, "#277DA1"),
               ("SC: w", r -> r.channel == 2, "#F2A13A"), ("SC: u", r -> r.channel == 3, "#C0306A"))
    for (stem, field, axis_type, title) in (
            ("mat_vs_ippo_validation", :best_mse, "log", "Best validation MSE"),
            ("mat_vs_ippo_test", :test_deviation_percent, "linear", "Test mean Nu above expert (%)"))
        traces = AbstractTrace[]
        values = Float64[]
        for (name, predicate, color) in classes
            subset = [(m, d) for (m, d) in pairs_ if predicate(d) && isfinite(getfield(m, field)) && isfinite(getfield(d, field))]
            isempty(subset) && continue
            x = [getfield(m, field) for (m, _) in subset]
            y = [getfield(d, field) for (_, d) in subset]
            append!(values, x, y)
            push!(traces, scatter(x = x, y = y, mode = "markers", name = name, text = [d.label for (_, d) in subset],
                hoverinfo = "text+x+y", marker = attr(color = color, size = 9, opacity = 0.85)))
        end
        isempty(values) && continue
        low, high = extrema(values)
        push!(traces, scatter(x = [low, high], y = [low, high], mode = "lines", name = "equal",
                              line = attr(color = "black", dash = "dash")))
        layout = Layout(
            title = attr(text = "Identical single-group masks, MAT vs. dense apprentice<br><sub>$title, $setting</sub>",
                         font = attr(size = 16)),
            width = 900, height = 750, template = "plotly_white",
            xaxis = attr(title = "MAT apprentice: $title", type = axis_type, exponentformat = "power"),
            yaxis = attr(title = "Dense IPPO-style apprentice: $title", type = axis_type, exponentformat = "power"),
        )
        save_figure(plot(traces, layout), joinpath(output, stem), 900, 750)
    end
end

function print_comparison(mat_rows, ippo_rows)
    key(r) = (r.grouping, r.index)
    mat = Dict(key(r) => r for r in mat_rows)
    println("MAT versus dense IPPO-style apprentice on identical masks:")
    classes = (("GC", r -> r.grouping === :gc), ("SC", r -> r.grouping === :sc), ("SC: T", r -> r.channel == 1),
               ("SC: w", r -> r.channel == 2), ("SC: u", r -> r.channel == 3))
    for (name, predicate) in classes
        subset = [(mat[key(r)], r) for r in ippo_rows if predicate(r) && haskey(mat, key(r))]
        isempty(subset) && continue
        ratio = median([d.best_mse / m.best_mse for (m, d) in subset])
        @printf("  %-6s n=%2d  median MSE ratio dense/MAT %.2f", name, length(subset), ratio)
        tested = [(m, d) for (m, d) in subset if isfinite(m.test_deviation_percent) && isfinite(d.test_deviation_percent)]
        if !isempty(tested)
            within(rows, limit) = count(r -> r.test_deviation_percent <= limit, rows)
            mats = first.(tested)
            denses = last.(tested)
            @printf("  | within 1%%: MAT %2d, dense %2d  within 5%%: MAT %2d, dense %2d  | MAT<=1%% but dense>5%%: %d, dense<=1%% but MAT>5%%: %d",
                within(mats, 1), within(denses, 1), within(mats, 5), within(denses, 5),
                count(((m, d),) -> m.test_deviation_percent <= 1 && d.test_deviation_percent > 5, tested),
                count(((m, d),) -> d.test_deviation_percent <= 1 && m.test_deviation_percent > 5, tested))
        end
        println()
    end
end

# Spatial left-to-right order of the phases inside the actuator segment.
# Phase p addresses window columns 8 + p + 4k; within the own segment these
# are the offsets -2 (p=2), -1 (p=3), 0 (p=0), +1 (p=1).
const PHASE_ORDER = (2, 3, 0, 1)
const PHASE_OFFSET = Dict(2 => -2, 3 => -1, 0 => 0, 1 => 1)
const CHANNEL_SHORT = ("T", "w", "u")
# Groups of the validation-selected GO/GR masks of the protocol, for orientation
# only: (grouping, index) => "GO", "GR", or "GO/GR". Set in main().
const REFERENCES = Dict{Tuple{Symbol, Int}, String}()

function load_baseline(protocol, controller)
    sources = protocol_sources(protocol)
    data = JLD2.load(controller == "expert" ? sources.expert_baseline : sources.unactuated_baseline)
    data["status"] == "complete" || data["status"] === :complete || error("Incomplete $controller baseline.")
    episodes = data["episodes"]
    return (
        case_ids = [string(episode.case_id) for episode in episodes],
        mean_state_nusselt = mean(episode.mean_state_nusselt for episode in episodes),
    )
end

function load_test(path, expert)
    isfile(path) || return nothing
    test = JLD2.load(path)
    test["status"] === :complete || return nothing
    case_ids = [string(episode.case_id) for episode in test["episodes"]]
    sort(case_ids) == sort(expert.case_ids) || error("Test cases in $path differ from the expert baseline.")
    return (nusselt = Float64(test["mean_state_nusselt"]), model_update = Int(test["model_update"]))
end

function load_rows(root, replicate, expert)
    rows = NamedTuple[]
    for grouping in (:gc, :sc), index in 1:group_count(grouping)
        run_directory = joinpath(root, group_label(grouping, index), @sprintf("r%02d", replicate))
        path = joinpath(run_directory, "results.jld2")
        isfile(path) || error("Missing result: $path")
        result = JLD2.load(path)
        result["status"] === :complete || error("Incomplete result: $path")
        updates = result["validation_updates"]
        mse = result["validation_mse"]
        coordinates = group_coordinates(grouping, index)
        last_window = mse[updates .> last(updates) - 1000]
        best_at(update) = minimum(mse[updates .<= update])
        test = load_test(joinpath(run_directory, "test_best", "test_results.jld2"), expert)
        test_nusselt = isnothing(test) ? NaN : test.nusselt
        push!(rows, (
            grouping, index, row = coordinates.row, phase = coordinates.phase,
            channel = coordinates.channel, label = group_label(grouping, index),
            best_mse = result["best_validation_mse"], best_update = result["best_validation_update"],
            final_mse_mean_last_1000 = mean(last_window),
            best_drop_last_10000 = (best_at(last(updates) - 10_000) - result["best_validation_mse"]) /
                                   best_at(last(updates) - 10_000),
            max_mse_after_10000 = maximum(mse[updates .>= 10_000]),
            updates = length(result["training_loss"]),
            wall_minutes = (result["training_seconds"] + result["validation_seconds"]) / 60,
            test_nusselt,
            test_deviation_percent = 100 * (test_nusselt - expert.mean_state_nusselt) / expert.mean_state_nusselt,
        ))
    end
    return rows
end

function write_summary(rows, path)
    open(path, "w") do io
        println(io, "grouping,index,label,row,phase,channel,best_mse,best_update,final_mse_mean_last_1000,best_drop_last_10000,max_mse_after_10000,updates,wall_minutes,test_mean_state_nusselt,test_deviation_from_expert_percent")
        for r in rows
            @printf(io, "%s,%d,%s,%d,%d,%s,%.6e,%d,%.6e,%.6f,%.6e,%d,%.2f,%s,%s\n", r.grouping, r.index, r.label, r.row, r.phase,
                isnothing(r.channel) ? "all" : CHANNEL_SHORT[r.channel], r.best_mse, r.best_update,
                r.final_mse_mean_last_1000, r.best_drop_last_10000, r.max_mse_after_10000, r.updates, r.wall_minutes,
                isnan(r.test_nusselt) ? "" : @sprintf("%.6f", r.test_nusselt),
                isnan(r.test_nusselt) ? "" : @sprintf("%.4f", r.test_deviation_percent))
        end
    end
end

short(value) = replace(@sprintf("%.1e", value), "e-0" => "e-", "e+0" => "e")

# Colour range: at least 2e-4 to 0.2 (the Ra=1e4 scan), widened to the data.
function validation_metric(rows)
    low = min(log10(2e-4), floor(2 * log10(minimum(r.best_mse for r in rows))) / 2)
    high = max(log10(0.2), ceil(2 * log10(maximum(r.best_mse for r in rows))) / 2)
    decades = ceil(Int, low):floor(Int, high)
    superscript = Dict(zip("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return (
        stem = "mask_loss_map",
        value = r -> log10(r.best_mse),
        text = r -> short(r.best_mse),
        zrange = (low, high),
        colorbar = attr(title = attr(text = "Best validation MSE", side = "right"),
                        tickvals = collect(decades),
                        ticktext = ["10" * map(c -> superscript[c], string(d)) for d in decades],
                        len = 0.9, thickness = 18),
        title_suffix = "best validation MSE",
    )
end

test_metric(unactuated_percent) = (
    stem = "mask_test_map",
    value = r -> r.test_deviation_percent,
    text = r -> isnan(r.test_nusselt) ? "–" : @sprintf("%+.1f%%", r.test_deviation_percent),
    zrange = (0.0, unactuated_percent),
    colorbar = attr(title = attr(text = @sprintf("Test Nu above expert (%%; unactuated = %.1f%%)", unactuated_percent),
                                 side = "right"), len = 0.9, thickness = 18),
    title_suffix = "closed-loop test, mean Nu relative to the expert",
)

function map_figure(rows, grouping, metric, setting)
    selected = filter(r -> r.grouping === grouping, rows)
    channels = grouping === :gc ? 1 : 3
    slots = channels + (grouping === :gc ? 0 : 1)          # one empty slot separates SC fields
    columns = 4 * slots
    z = fill(NaN, 8, columns)
    text = fill("", 8, columns)
    hover = fill("", 8, columns)
    annotations = []
    for r in selected
        field = findfirst(==(r.phase), PHASE_ORDER) - 1
        slot = grouping === :gc ? 1 : r.channel
        x = field * slots + slot
        z[r.row, x] = metric.value(r)
        text[r.row, x] = metric.text(r)
        hover[r.row, x] = @sprintf("group %d<br>row %d, offset %+d%s<br>best MSE %.3e (update %d)<br>test mean Nu %s",
            r.index, r.row, PHASE_OFFSET[r.phase], isnothing(r.channel) ? "" : ", " * CHANNEL_NAMES[r.channel],
            r.best_mse, r.best_update,
            isnan(r.test_nusselt) ? "missing" : @sprintf("%.4f (%+.2f%%)", r.test_nusselt, r.test_deviation_percent))
        reference = get(REFERENCES, (grouping, r.index), nothing)
        isnothing(reference) || push!(annotations, (x, r.row, reference))
    end
    heat = heatmap(
        x = 1:columns, y = 1:8, z = z,
        # Row vectors: PlotlyJS would transpose string matrices.
        text = [text[row, :] for row in 1:8], hovertext = [hover[row, :] for row in 1:8], hoverinfo = "text",
        texttemplate = "%{text}", textfont = attr(size = grouping === :gc ? 15 : 10, color = "black"),
        colorscale = "Viridis", reversescale = true, zmin = metric.zrange[1], zmax = metric.zrange[2],
        xgap = 2, ygap = 2, colorbar = metric.colorbar,
    )
    shapes = [rect(x0 = x - 0.5, x1 = x + 0.5, y0 = row - 0.5, y1 = row + 0.5,
                   line = attr(color = "#d4145a", width = 4), fillcolor = "rgba(0,0,0,0)")
              for (x, row, _) in annotations]
    labels = [attr(x = x, y = row + 0.36, text = "<b>$name</b>", showarrow = false,
                   font = attr(size = 11, color = "#d4145a"))
              for (x, row, name) in annotations]
    field_centres = [field * slots + (slots + 1) / 2 - (grouping === :gc ? 0 : 0.5) for field in 0:3]
    tick_text = ["offset $(PHASE_OFFSET[p] >= 0 ? "+" : "")$(PHASE_OFFSET[p])" for p in PHASE_ORDER]
    if grouping === :sc
        for field in 0:3, channel in 1:3
            push!(labels, attr(x = field * slots + channel, y = 8.75, text = CHANNEL_SHORT[channel],
                               showarrow = false, font = attr(size = 13)))
        end
    end
    title = (grouping === :gc ? "GC (36 global inputs per mask): " : "SC (12 global inputs per mask): ") *
            metric.title_suffix * " — " * setting
    layout = Layout(
        title = attr(text = title, font = attr(size = 16)),
        width = grouping === :gc ? 760 : 1250, height = 760,
        xaxis = attr(tickvals = field_centres, ticktext = tick_text, title = "Sensor column within the actuator segment (offset to the agent's centre column)",
                     showgrid = false, zeroline = false, range = [0.5, columns + 0.5]),
        yaxis = attr(tickvals = 1:8, title = "Sensor row (1 = bottom, heated/actuated wall)", showgrid = false,
                     zeroline = false, range = [0.5, grouping === :sc ? 9.1 : 8.5]),
        shapes = shapes, annotations = labels, plot_bgcolor = "white",
        margin = attr(l = 80, r = 40, t = 70, b = 80),
    )
    return plot(heat, layout)
end

function scatter_figure(rows, unactuated_percent, setting)
    tested = filter(r -> !isnan(r.test_nusselt), rows)
    traces = AbstractTrace[]
    groups = (("GC", r -> r.grouping === :gc, "#555555"), ("SC: T", r -> r.channel == 1, "#277DA1"),
              ("SC: w", r -> r.channel == 2, "#F2A13A"), ("SC: u", r -> r.channel == 3, "#C0306A"))
    for (name, predicate, color) in groups
        subset = filter(predicate, tested)
        isempty(subset) && continue
        push!(traces, scatter(
            x = [r.best_mse for r in subset], y = [r.test_deviation_percent for r in subset], mode = "markers",
            name = name, marker = attr(color = color, size = 9, opacity = 0.85),
            text = [r.label for r in subset], hoverinfo = "text+x+y",
        ))
    end
    references = filter(r -> haskey(REFERENCES, (r.grouping, r.index)), tested)
    push!(traces, scatter(
        x = [r.best_mse for r in references], y = [r.test_deviation_percent for r in references],
        mode = "markers+text", name = "Group of a selected GO/GR mask",
        text = [REFERENCES[(r.grouping, r.index)] * "-" * uppercase(string(r.grouping)) for r in references],
        textposition = "top center", marker = attr(symbol = "star", size = 16, color = "#d4145a",
        line = attr(color = "white", width = 1)),
    ))
    layout = Layout(
        title = "Validation MSE versus closed-loop test performance ($(length(tested)) masks, $setting)",
        width = 1000, height = 650, template = "plotly_white",
        xaxis = attr(title = "Best validation MSE", type = "log", exponentformat = "power"),
        yaxis = attr(title = "Test mean Nu above expert (%)"),
        shapes = [hline(0; line = attr(color = "black", dash = "dash")),
                  hline(unactuated_percent; line = attr(color = "gray", dash = "dot"))],
        annotations = [attr(x = 1, xref = "paper", y = unactuated_percent, text = "unactuated",
                            showarrow = false, xanchor = "right", yanchor = "bottom")],
    )
    return plot(traces, layout)
end

# --- extended test set (40 episodes) ----------------------
#
# --extended-test-set replaces the eight-episode test of every mask by the mean
# over the 40 episodes of the extended Varying-IC test set (10 basis states),
# taken from Extended_Test_Set/results/summary/single_group_<architecture>.csv
# (summarize.jl). The deviation is `rel_pct`: percent above the MAT expert of the
# same Ra on the same 40 episodes (also for the dense apprentice), with its
# paired cluster-bootstrap interval `rel_lo`/`rel_hi` (CSV only, not drawn). The
# colour range ends at the 40-episode unactuated level (baselines.csv).

const EXTENDED_SUMMARY_DIRECTORY = normpath(joinpath(@__DIR__, "..", "Extended_Test_Set", "results", "summary"))
const EXTENDED_RA = Dict("varying" => "ra1e4", "ra5e4" => "ra5e4", "ra1e5" => "ra1e5")

function split_csv_line(line)
    fields = String[]
    buffer = IOBuffer()
    quoted = false
    for character in line
        if character == '"'
            quoted = !quoted
        elseif character == ',' && !quoted
            push!(fields, String(take!(buffer)))
        else
            write(buffer, character)
        end
    end
    push!(fields, String(take!(buffer)))
    return fields
end

# study/ra-filtered rows of a summarize.jl CSV as Dicts keyed by column name.
function read_summary_csv(path, study, ra)
    isfile(path) || error("Extended-test-set summary is missing: $path")
    lines = collect(eachline(path))
    header = split_csv_line(first(lines))
    records = Dict{String, Dict{String, String}}()
    for line in Iterators.drop(lines, 1)
        isempty(strip(line)) && continue
        record = Dict(zip(header, split_csv_line(line)))
        record["study"] == study && record["ra"] == ra || continue
        haskey(records, record["label"]) && error("Duplicate entry $(record["label"]) in $path.")
        records[record["label"]] = record
    end
    return records
end

function required_number(record, column)
    value = get(record, column, "")
    isempty(value) && error("Entry $(record["label"]): $column is empty (incomplete extended-test-set jobs).")
    return parse(Float64, value)
end

function load_extended_baselines(protocol)
    records = read_summary_csv(joinpath(EXTENDED_SUMMARY_DIRECTORY, "baselines.csv"), "baselines", EXTENDED_RA[protocol])
    value(label) = required_number(records[label], "new_mean_40")
    return (expert = (mean_state_nusselt = value("Expert"),), unactuated = (mean_state_nusselt = value("Unactuated"),))
end

function apply_extended_test_set(rows, protocol, architecture, expert)
    study = "single_group_$(architecture)"
    path = joinpath(EXTENDED_SUMMARY_DIRECTORY, "$study.csv")
    records = read_summary_csv(path, study, EXTENDED_RA[protocol])
    length(records) == length(rows) || error("$path has $(length(records)) $study entries for $protocol, expected $(length(rows)).")
    largest_difference = 0.0
    extended = map(rows) do r
        haskey(records, r.label) || error("$path has no entry $(r.label).")
        record = records[r.label]
        Int(required_number(record, "n_bases")) == 10 || error("$(r.label): expected 10 test basis states.")
        reference = required_number(record, "expert_mean_40")
        isapprox(reference, expert.mean_state_nusselt; rtol = 1e-12) ||
            error("$(r.label): reference $reference is not the 40-episode MAT expert $(expert.mean_state_nusselt).")
        # The first eight extended episodes are the original test cases.
        if !isnan(r.test_nusselt)
            difference = abs(required_number(record, "new_mean_8") - r.test_nusselt)
            difference <= 1e-7 * r.test_nusselt || error("$(r.label): the eight original episodes are not reproduced ($difference).")
            largest_difference = max(largest_difference, difference)
        end
        return merge(r, (
            test_nusselt = required_number(record, "new_mean_40"),
            test_deviation_percent = required_number(record, "rel_pct"),
            test_lo = required_number(record, "rel_lo"),
            test_hi = required_number(record, "rel_hi"),
            test_8_deviation_percent = r.test_deviation_percent,
        ))
    end
    @printf("Extended test set (%s, %s): 40-episode means from %s; the 8 original episodes reproduce the earlier tests (largest difference %.1e).\n",
        study, EXTENDED_RA[protocol], path, largest_difference)
    return extended
end

function write_extended_summary(rows, path)
    open(path, "w") do io
        println(io, "grouping,index,label,row,phase,channel,best_mse,test_mean_state_nusselt_40,test_deviation_from_mat_expert_percent_40,ci95_low,ci95_high,test_deviation_from_expert_percent_8")
        for r in rows
            @printf(io, "%s,%d,%s,%d,%d,%s,%.6e,%.6f,%.4f,%.4f,%.4f,%s\n", r.grouping, r.index, r.label, r.row, r.phase,
                isnothing(r.channel) ? "all" : CHANNEL_SHORT[r.channel], r.best_mse, r.test_nusselt,
                r.test_deviation_percent, r.test_lo, r.test_hi,
                isnan(r.test_8_deviation_percent) ? "" : @sprintf("%.4f", r.test_8_deviation_percent))
        end
    end
end

function print_extended_counts(rows)
    @printf("Extended test (40 episodes): within 1%%: %d, within 5%%: %d, CI upper bound <= 5%%: %d of %d masks (8-episode test: %d / %d)\n",
        count(r -> r.test_deviation_percent <= 1, rows), count(r -> r.test_deviation_percent <= 5, rows),
        count(r -> r.test_hi <= 5, rows), length(rows),
        count(r -> r.test_8_deviation_percent <= 1, rows), count(r -> r.test_8_deviation_percent <= 5, rows))
end

# --- paper panels -------------------------------------------------------------
#
# Same agent-window layout and colour scale as the exploratory test maps, but
# with the typography of the other paper figures: PAPER_DESIGN_WIDTH pixels are
# \textwidth, so 26 px text is about 7.5 pt. All panels share one pixel scale
# per cell, so every file keeps the same text size when it is included at
# (its pixel width / PAPER_DESIGN_WIDTH)\textwidth; paper/latex_widths.txt lists
# these widths. No titles; the colour bar is one horizontal row below.

const PAPER_DESIGN_WIDTH = 1500
const PAPER_CELL_WIDTH = 68
const PAPER_CELL_HEIGHT = 50
const PAPER_FONT_SIZE = 26
const PAPER_PANEL_LABEL_SIZE = 30
const PAPER_COLORBAR_TICK_SIZE = 24
const PAPER_CELL_FONT_SIZE = 20
const PAPER_REFERENCE_FONT_SIZE = 13
const PAPER_LEFT = 95
const PAPER_RIGHT = 25
const PAPER_TOP_PAD = 8
const PAPER_COLUMN_GAP = 70
const PAPER_LABEL_HEIGHT = 44
const PAPER_CHANNEL_HEADER = 40
const PAPER_BOTTOM = 82
const PAPER_COLORBAR_HEIGHT = 140
const PAPER_TEXT_COLOR = "#303030"
const PAPER_REFERENCE_COLOR = "#d4145a"
# Paper notation: temperature T, vertical velocity v, horizontal velocity u.
const PAPER_CHANNEL_LABELS = ("<i>T</i>", "<i>v</i>", "<i>u</i>")
const PAPER_OFFSET_LABELS = ("−2", "−1", "0", "+1")         # PHASE_ORDER

paper_columns(grouping) = grouping === :gc ? 4 : 15
paper_x(grouping, r) = grouping === :gc ? findfirst(==(r.phase), PHASE_ORDER) :
                       4 * (findfirst(==(r.phase), PHASE_ORDER) - 1) + r.channel
paper_field_centres(grouping) = grouping === :gc ? collect(1.0:4.0) : [4.0 * field + 2 for field in 0:3]

function paper_cell_text(value)
    isnan(value) && return ""
    text = abs(value) >= 9.95 ? @sprintf("%+.0f", value) : @sprintf("%+.1f", value)
    text in ("+0.0", "-0.0") && return "0.0"
    return replace(text, "-" => "−")
end

function paper_colorbar_ticks(upper)
    step = upper > 20 ? 10 : 5
    regular = filter(value -> value <= upper - 0.4 * step, collect(0:step:upper))
    return (tickvals = vcat(Float64.(regular), upper),
            ticktext = vcat(string.(Int.(regular)), @sprintf("%.1f (unactuated)", upper)))
end

axis_name(prefix, k) = k == 1 ? prefix : "$prefix$k"

function paper_base_layout(upper, width, height, colorbar)
    ticks = paper_colorbar_ticks(upper)
    return Dict{Symbol, Any}(
        :width => width, :height => height, :template => "plotly_white",
        :paper_bgcolor => "white", :plot_bgcolor => "white",
        :font => attr(family = "Arial, sans-serif", size = PAPER_FONT_SIZE, color = PAPER_TEXT_COLOR),
        :margin => attr(l = 0, r = 0, t = 0, b = 0),
        :coloraxis => attr(
            colorscale = "Viridis", reversescale = true, cmin = 0.0, cmax = upper, showscale = colorbar,
            colorbar = attr(
                orientation = "h", x = 0.5, xanchor = "center", y = 22 / height, yanchor = "bottom",
                len = min(700, width - 2 * PAPER_RIGHT) / width, lenmode = "fraction", thickness = 18,
                outlinewidth = 0, tickvals = ticks.tickvals, ticktext = ticks.ticktext, ticks = "outside",
                tickfont = attr(size = PAPER_COLORBAR_TICK_SIZE),
                title = attr(text = "Mean Nu above the MAT expert (%)", side = "top", font = attr(size = PAPER_FONT_SIZE)),
            ),
        ),
    )
end

# Colour bar alone, for composing separately included panels.
function paper_colorbar_figure(upper)
    width, height = 1000, PAPER_COLORBAR_HEIGHT
    layout = paper_base_layout(upper, width, height, true)
    # One finite cell (needed for the colour bar), outside the visible axis range.
    layout[:xaxis] = attr(visible = false, domain = [0, 0.01], range = [5, 6])
    layout[:yaxis] = attr(visible = false, domain = [0.99, 1], range = [5, 6])
    trace = heatmap(x = [1], y = [1], z = [[0.0]], coloraxis = "coloraxis", hoverinfo = "skip")
    return plot([trace], Layout(; layout...)), width, height
end

# grid: matrix of panels (rows, grouping, references, label) or `nothing`.
# Returns the figure and its pixel size.
function paper_map_figure(grid, upper; colorbar = true)
    nrows, ncols = size(grid)
    panels_in(column) = [p for p in grid[:, column] if !isnothing(p)]
    column_cells = [isempty(panels_in(c)) ? 4 : maximum(paper_columns(p.grouping) for p in panels_in(c)) for c in 1:ncols]
    labelled = any(p -> !isnothing(p) && !isempty(p.label), grid)
    sc_row = [any(p -> !isnothing(p) && p.grouping === :sc, grid[r, :]) for r in 1:nrows]
    row_top(r) = (labelled ? PAPER_LABEL_HEIGHT : 0) + (sc_row[r] ? PAPER_CHANNEL_HEADER : 14)
    row_height(r) = row_top(r) + 8 * PAPER_CELL_HEIGHT + PAPER_BOTTOM
    width = PAPER_LEFT + sum(column_cells) * PAPER_CELL_WIDTH + PAPER_COLUMN_GAP * (ncols - 1) + PAPER_RIGHT
    height = PAPER_TOP_PAD + sum(row_height, 1:nrows) + (colorbar ? PAPER_COLORBAR_HEIGHT : 0)
    layout = paper_base_layout(upper, width, height, colorbar)
    traces = AbstractTrace[]
    shapes = []
    annotations = []
    k = 0
    for r in 1:nrows, c in 1:ncols
        panel = grid[r, c]
        isnothing(panel) && continue
        k += 1
        columns = paper_columns(panel.grouping)
        x0 = PAPER_LEFT + sum(column_cells[1:(c - 1)]; init = 0) * PAPER_CELL_WIDTH + (c - 1) * PAPER_COLUMN_GAP
        x1 = x0 + columns * PAPER_CELL_WIDTH
        y0 = PAPER_TOP_PAD + sum(row_height, 1:(r - 1); init = 0) + row_top(r)
        y1 = y0 + 8 * PAPER_CELL_HEIGHT
        xa, ya = axis_name("x", k), axis_name("y", k)
        z = fill(NaN, 8, columns)
        text = fill("", 8, columns)
        hover = fill("", 8, columns)
        for row in filter(row -> row.grouping === panel.grouping, panel.rows)
            x = paper_x(panel.grouping, row)
            z[row.row, x] = row.test_deviation_percent
            text[row.row, x] = paper_cell_text(row.test_deviation_percent)
            hover[row.row, x] = @sprintf("%s<br>%+.2f%% [%+.2f, %+.2f]", row.label, row.test_deviation_percent,
                                         get(row, :test_lo, NaN), get(row, :test_hi, NaN))
            reference = get(panel.references, (panel.grouping, row.index), nothing)
            isnothing(reference) && continue
            push!(shapes, attr(type = "rect", xref = xa, yref = ya, x0 = x - 0.5, x1 = x + 0.5, y0 = row.row - 0.5,
                               y1 = row.row + 0.5, line = attr(color = PAPER_REFERENCE_COLOR, width = 4),
                               fillcolor = "rgba(0,0,0,0)"))
            push!(annotations, attr(xref = xa, yref = ya, x = x, y = row.row + 0.36, text = "<b>$reference</b>",
                                    showarrow = false, font = attr(size = PAPER_REFERENCE_FONT_SIZE, color = PAPER_REFERENCE_COLOR)))
        end
        push!(traces, heatmap(
            x = 1:columns, y = 1:8, z = z, coloraxis = "coloraxis", xaxis = xa, yaxis = ya,
            # Row vectors: PlotlyJS would transpose string matrices.
            text = [text[row, :] for row in 1:8], hovertext = [hover[row, :] for row in 1:8], hoverinfo = "text",
            texttemplate = "%{text}", textfont = attr(size = PAPER_CELL_FONT_SIZE), xgap = 2, ygap = 2,
        ))
        layout[Symbol(axis_name("xaxis", k))] = attr(
            domain = [x0 / width, x1 / width], anchor = ya, range = [0.5, columns + 0.5],
            tickmode = "array", tickvals = paper_field_centres(panel.grouping), ticktext = collect(PAPER_OFFSET_LABELS),
            title = attr(text = "Column offset", standoff = 8, font = attr(size = PAPER_FONT_SIZE)),
            tickfont = attr(size = PAPER_FONT_SIZE), showgrid = false, zeroline = false, ticks = "", fixedrange = true,
        )
        layout[Symbol(axis_name("yaxis", k))] = attr(
            domain = [1 - y1 / height, 1 - y0 / height], anchor = xa, range = [0.5, 8.5],
            tickmode = "array", tickvals = collect(1:8),
            title = attr(text = c == 1 ? "Sensor row" : "", standoff = 8, font = attr(size = PAPER_FONT_SIZE)),
            tickfont = attr(size = PAPER_FONT_SIZE), showgrid = false, zeroline = false, ticks = "", fixedrange = true,
        )
        if panel.grouping === :sc
            for field in 0:3, channel in 1:3
                # Domain-referenced y: data-referenced annotations above the axis range are not drawn.
                push!(annotations, attr(xref = xa, yref = "$ya domain", x = 4 * field + channel, y = 1, yanchor = "bottom", yshift = 2,
                                        text = PAPER_CHANNEL_LABELS[channel], showarrow = false,
                                        font = attr(size = PAPER_FONT_SIZE)))
            end
        end
        # Panel labels start left of the panel's y tick labels.
        isempty(panel.label) || push!(annotations, attr(
            xref = "paper", yref = "paper", x = (c == 1 ? 10 : x0 - 45) / width, xanchor = "left",
            y = 1 - (PAPER_TOP_PAD + sum(row_height, 1:(r - 1); init = 0)) / height, yanchor = "top",
            text = panel.label, showarrow = false, font = attr(size = PAPER_PANEL_LABEL_SIZE, color = "#252525"),
        ))
    end
    layout[:shapes] = shapes
    layout[:annotations] = annotations
    return plot(traces, Layout(; layout...)), width, height
end

function keep_first_pdf_page!(path)
    pdfseparate = Sys.which("pdfseparate")
    if isnothing(pdfseparate)
        @warn "pdfseparate is unavailable; leaving the raw Kaleido PDF unchanged." path
        return path
    end
    mktempdir() do temporary
        run(`$pdfseparate -f 1 -l 1 $path $(joinpath(temporary, "page-%d.pdf"))`)
        mv(joinpath(temporary, "page-1.pdf"), path; force = true)
    end
    return path
end

function save_paper_figure(figure, width, height, stem, widths)
    for extension in (".svg", ".pdf")
        PlotlyJS.savefig(figure, stem * extension; width, height)
    end
    keep_first_pdf_page!(stem * ".pdf")
    push!(widths, (basename(stem) * ".pdf", width, height))
end

function write_latex_widths(directory, widths, note)
    open(joinpath(directory, "latex_widths.txt"), "w") do io
        println(io, "# $note")
        println(io, "# Include each PDF at the listed fraction of \\textwidth to get about 7.5 pt text in every panel.")
        for (file, width, height) in widths
            @printf(io, "%-48s width=%.3f\\textwidth  (%d x %d px)\n", file, width / PAPER_DESIGN_WIDTH, width, height)
        end
    end
end

panel(rows, grouping, references; label = "") = (; rows, grouping, references, label)

function write_paper_panels(rows, references, upper, directory, note)
    mkpath(directory)
    widths = Tuple{String, Int, Int}[]
    for grouping in (:gc, :sc)
        figure, width, height = paper_map_figure(reshape([panel(rows, grouping, references)], 1, 1), upper; colorbar = false)
        save_paper_figure(figure, width, height, joinpath(directory, "test_map_$(grouping)_extended"), widths)
    end
    figure, width, height = paper_colorbar_figure(upper)
    save_paper_figure(figure, width, height, joinpath(directory, "test_map_colorbar_extended"), widths)
    figure, width, height = paper_map_figure(
        reshape(Any[panel(rows, :gc, references), panel(rows, :sc, references)], 1, 2), upper)
    save_paper_figure(figure, width, height, joinpath(directory, "test_map_gc_sc_extended"), widths)
    write_latex_widths(directory, widths, note)
    println("Wrote paper panels to $directory")
end

function write_paper_comparison(mat_rows, mat_references, dense_rows, dense_references, upper, directory)
    mkpath(directory)
    widths = Tuple{String, Int, Int}[]
    grid = Any[
        panel(mat_rows, :gc, mat_references; label = "(a) MAT apprentice, GC") panel(mat_rows, :sc, mat_references; label = "(b) MAT apprentice, SC");
        panel(dense_rows, :gc, dense_references; label = "(c) Dense apprentice, GC") panel(dense_rows, :sc, dense_references; label = "(d) Dense apprentice, SC")
    ]
    figure, width, height = paper_map_figure(grid, upper)
    save_paper_figure(figure, width, height, joinpath(directory, "test_map_mat_vs_dense_ra1e4_extended"), widths)
    figure, width, height = paper_scatter_figure(mat_rows, mat_references, dense_rows, dense_references, upper)
    save_paper_figure(figure, width, height, joinpath(directory, "single_group_scatter_ra1e4_extended"), widths)
    write_latex_widths(directory, widths,
        "Single-group masks, Varying IC, Ra=1e4, extended test set (40 episodes): MAT vs dense apprentice, both relative to the MAT expert.")
    println("Wrote MAT-vs-dense comparison and validation-vs-test scatter to $directory")
end

# --- paper scatter: validation MSE versus 40-episode test deviation -----------

const PAPER_GC_COLOR = "#7F7F7F"
# Channel colours of the Fixed-IC/Varying-IC sparsity mask figures (temperature, vertical, horizontal velocity).
const PAPER_CHANNEL_COLORS = ("#277DA1", "#F2A13A", "#B41A5C")
const PAPER_CHANNEL_NAMES = ("Temperature", "Vertical velocity", "Horizontal velocity")
const PAPER_STAR_COLOR = "#B41A5C"                       # selected-candidate stars of the Pareto figures
const PAPER_LEGEND_SIZE = 24
const PE_SHIFT_GROUPS = joinpath(@__DIR__, "results", "varying_ippo_pe_w", "summary", "groups.csv")
# Validation-quality thresholds of Varying-IC sparsity (MAT) and the Simple-NNA study (dense).
const PAPER_VALIDATION_THRESHOLDS = (mat = 0.03, dense = 0.02)
# Label offsets (pixels, Plotly annotation ax/ay) of the stars. The MAT GO-GC and
# GR-GC groups lie almost on top of each other near (3e-4, 0), so their labels
# go to opposite sides with short leader lines.
const PAPER_STAR_LABEL_OFFSETS = Dict(
    (:mat, "GO-GC") => (-22, -78), (:mat, "GR-GC") => (30, -122), (:mat, "GR-SC") => (62, -58),
    (:dense, "GO-GC") => (-48, -62), (:dense, "GR-GC") => (22, -108), (:dense, "GR-SC") => (62, -58),
    (:dense, "GO-SC") => (62, -100), (:mat, "GO-SC") => (62, -100),
)

decade_ticks(low, high) = (tickvals = [10.0^k for k in low:high],
    ticktext = ["10<sup>" * replace(string(k), "-" => "−") * "</sup>" for k in low:high])

function load_pe_shift_groups(path = PE_SHIFT_GROUPS)
    records = read_summary_csv_plain(path)
    return [(mse = parse(Float64, r["pe_shift_validation_mse"]), deviation = parse(Float64, r["pe_shift_rel_pct"]),
             label = r["label"]) for r in records]
end

function read_summary_csv_plain(path)
    isfile(path) || error("Missing CSV: $path")
    lines = collect(eachline(path))
    header = split_csv_line(first(lines))
    return [Dict(zip(header, split_csv_line(line))) for line in Iterators.drop(lines, 1) if !isempty(strip(line))]
end

# Stars: groups that are complete single-group GO/GR selections.
function selection_stars(rows, references)
    stars = NamedTuple[]
    for r in rows, (key, methods) in references
        key == (r.grouping, r.index) || continue
        for method in split(methods, "/")
            push!(stars, (; r.best_mse, r.test_deviation_percent, name = "$method-$(uppercase(string(r.grouping)))"))
        end
    end
    return stars
end

function paper_scatter_figure(mat_rows, mat_references, dense_rows, dense_references, unactuated_percent)
    width, height = PAPER_DESIGN_WIDTH, 720
    left, right, gap, top, bottom = 120, 30, 95, 62, 190
    panel_width = (width - left - right - gap) / 2
    y_range = [-3.0, 46.0]
    x_decades = (-4, 0)
    ticks = decade_ticks(x_decades...)
    pe_groups = load_pe_shift_groups()
    traces = AbstractTrace[]
    annotations = []
    layout = Dict{Symbol, Any}(
        :width => width, :height => height, :template => "plotly_white",
        :paper_bgcolor => "white", :plot_bgcolor => "white",
        :font => attr(family = "Arial, sans-serif", size = PAPER_FONT_SIZE, color = PAPER_TEXT_COLOR),
        :margin => attr(l = 0, r = 0, t = 0, b = 0),
        :showlegend => true,
        :legend => attr(orientation = "h", x = 0.5, xanchor = "center", y = 12 / height, yanchor = "bottom",
                        font = attr(size = PAPER_LEGEND_SIZE), itemsizing = "constant", traceorder = "normal",
                        bgcolor = "rgba(255,255,255,0.92)", bordercolor = "#CFCFCF", borderwidth = 1),
    )
    panels = ((:mat, mat_rows, mat_references, "(a) MAT apprentice", PAPER_VALIDATION_THRESHOLDS.mat),
              (:dense, dense_rows, dense_references, "(b) Dense apprentice", PAPER_VALIDATION_THRESHOLDS.dense))
    for (k, (architecture, rows, references, label, threshold)) in enumerate(panels)
        xa, ya = k == 1 ? ("x", "y") : ("x2", "y2")
        x0 = left + (k - 1) * (panel_width + gap)
        layout[k == 1 ? :xaxis : :xaxis2] = attr(
            domain = [x0 / width, (x0 + panel_width) / width], anchor = ya, type = "log",
            range = collect(Float64.(x_decades)), tickmode = "array", tickvals = ticks.tickvals, ticktext = ticks.ticktext,
            title = attr(text = "Best validation MSE", standoff = 10, font = attr(size = PAPER_FONT_SIZE)),
            tickfont = attr(size = PAPER_FONT_SIZE), showline = true, mirror = true, linecolor = "#3A3A3A",
            ticks = "outside", gridcolor = "#E6E6E6", zeroline = false,
        )
        layout[k == 1 ? :yaxis : :yaxis2] = attr(
            domain = [bottom / height, 1 - top / height], anchor = xa, range = y_range,
            tickmode = "linear", tick0 = 0, dtick = 10,
            title = attr(text = k == 1 ? "Mean Nu above the MAT expert (%)" : "", standoff = 10,
                         font = attr(size = PAPER_FONT_SIZE)),
            tickfont = attr(size = PAPER_FONT_SIZE), showline = true, mirror = true, linecolor = "#3A3A3A",
            ticks = "outside", gridcolor = "#E6E6E6", zeroline = false,
        )
        push!(annotations, attr(xref = "paper", yref = "paper", x = (k == 1 ? 8 : x0 - 60) / width, xanchor = "left",
                                y = 1 - 6 / height, yanchor = "top", text = label, showarrow = false,
                                font = attr(size = PAPER_PANEL_LABEL_SIZE, color = "#252525")))
        # Reference lines (drawn first, below the points): expert level, unactuated level, validation threshold.
        line(x, y, style) = push!(traces, scatter(x = x, y = y, mode = "lines", xaxis = xa, yaxis = ya,
                                                  showlegend = false, hoverinfo = "skip", line = style))
        line([10.0^x_decades[1], 10.0^x_decades[2]], [0.0, 0.0], attr(color = "#8C8C8C", width = 1.2))
        line([10.0^x_decades[1], 10.0^x_decades[2]], [unactuated_percent, unactuated_percent],
             attr(color = "#555555", width = 2, dash = "dot"))
        line([threshold, threshold], y_range, attr(color = "#555555", width = 2, dash = "dash"))
        classes = (("GC", r -> r.grouping === :gc, PAPER_GC_COLOR),
                   (PAPER_CHANNEL_NAMES[1], r -> r.channel == 1, PAPER_CHANNEL_COLORS[1]),
                   (PAPER_CHANNEL_NAMES[2], r -> r.channel == 2, PAPER_CHANNEL_COLORS[2]),
                   (PAPER_CHANNEL_NAMES[3], r -> r.channel == 3, PAPER_CHANNEL_COLORS[3]))
        for (name, predicate, color) in classes
            subset = filter(predicate, rows)
            push!(traces, scatter(
                x = [r.best_mse for r in subset], y = [r.test_deviation_percent for r in subset], mode = "markers",
                name = name, legendgroup = name, showlegend = k == 1, xaxis = xa, yaxis = ya,
                text = [r.label for r in subset], hoverinfo = "text+x+y",
                marker = attr(color = color, size = 10, opacity = 0.9, line = attr(color = "white", width = 0.8)),
            ))
        end
        if architecture === :dense
            push!(traces, scatter(
                x = [g.mse for g in pe_groups], y = [g.deviation for g in pe_groups], mode = "markers",
                name = "Vertical velocity with PE", legendgroup = "pe", showlegend = true,
                xaxis = xa, yaxis = ya, text = [g.label for g in pe_groups], hoverinfo = "text+x+y",
                marker = attr(symbol = "circle-open", color = PAPER_CHANNEL_COLORS[2], size = 11,
                              line = attr(color = PAPER_CHANNEL_COLORS[2], width = 2)),
            ))
        end
        stars = selection_stars(rows, references)
        push!(traces, scatter(
            x = [s.best_mse for s in stars], y = [s.test_deviation_percent for s in stars], mode = "markers",
            name = "GO/GR selection", legendgroup = "stars", showlegend = k == 1,
            xaxis = xa, yaxis = ya, text = [s.name for s in stars], hoverinfo = "text+x+y",
            marker = attr(symbol = "star", color = PAPER_STAR_COLOR, size = 14, line = attr(color = "white", width = 1.2)),
        ))
        for s in stars
            offset = get(PAPER_STAR_LABEL_OFFSETS, (architecture, s.name), (40, -60))
            # Annotation positions on a log axis are given in log10 units.
            push!(annotations, attr(xref = xa, yref = ya, x = log10(s.best_mse), y = s.test_deviation_percent,
                                    text = s.name, showarrow = true, arrowhead = 0, arrowwidth = 1.5,
                                    arrowcolor = PAPER_STAR_COLOR, ax = offset[1], ay = offset[2], standoff = 7,
                                    font = attr(size = 22, color = PAPER_STAR_COLOR),
                                    bgcolor = "rgba(255,255,255,0.85)", borderpad = 1))
        end
    end
    layout[:annotations] = annotations
    return plot(traces, Layout(; layout...)), width, height
end

function save_figure(figure, stem, width, height)
    PlotlyJS.savefig(figure, stem * ".html")
    for extension in (".png", ".pdf")
        PlotlyJS.savefig(figure, stem * extension; width, height, scale = extension == ".png" ? 2 : 1)
    end
end

ranks(values) = (order = sortperm(values); result = similar(order, Float64); result[order] = 1:length(values); result)

function print_test_summary(rows, expert, unactuated)
    tested = filter(r -> !isnan(r.test_nusselt), rows)
    @printf("Closed-loop tests: %d / %d masks. Expert %.4f, unactuated %.4f (%+.1f%%)\n", length(tested), length(rows),
        expert.mean_state_nusselt, unactuated.mean_state_nusselt,
        100 * (unactuated.mean_state_nusselt - expert.mean_state_nusselt) / expert.mean_state_nusselt)
    isempty(tested) && return
    for (name, subset) in (("GC", filter(r -> r.grouping === :gc, tested)), ("SC", filter(r -> r.grouping === :sc, tested)))
        isempty(subset) && continue
        deviations = [r.test_deviation_percent for r in subset]
        @printf("%s: deviation min %+.2f%% median %+.2f%% max %+.2f%% | within 1%%: %d, 2%%: %d, 5%%: %d of %d\n", name,
            minimum(deviations), median(deviations), maximum(deviations), count(<=(1), deviations),
            count(<=(2), deviations), count(<=(5), deviations), length(deviations))
        length(subset) > 2 && @printf("    Spearman(validation MSE, test Nu) = %.3f\n",
            cor(ranks([r.best_mse for r in subset]), ranks([r.test_nusselt for r in subset])))
    end
    for r in filter(r -> haskey(REFERENCES, (r.grouping, r.index)), tested)
        @printf("Selected %s-%s mask, group %d alone: test %+.2f%%\n", REFERENCES[(r.grouping, r.index)], uppercase(string(r.grouping)),
            r.index, r.test_deviation_percent)
    end
end

# Extended mode: exploratory maps in plots_extended/, paper panels in paper/,
# and for the dense scan at Ra=1e4 also results/paper/ (MAT vs dense).
function main_extended(options, setting)
    PlotlyJS.PlotlyKaleido.kill_kaleido()
    PlotlyJS.PlotlyKaleido.start(plotlyjs = PlotlyJS._js_path, mathjax = false)
    root = joinpath(@__DIR__, "results", results_subdirectory(options.protocol, options.architecture))
    baselines = load_extended_baselines(options.protocol)
    expert, unactuated = baselines.expert, baselines.unactuated
    unactuated_percent = 100 * (unactuated.mean_state_nusselt - expert.mean_state_nusselt) / expert.mean_state_nusselt
    original_expert = load_baseline(options.protocol, "expert")
    rows = apply_extended_test_set(load_rows(root, options.replicate, original_expert), options.protocol,
                                   options.architecture, expert)
    write_extended_summary(rows, joinpath(root, @sprintf("scan_summary_r%02d_extended.csv", options.replicate)))
    output = joinpath(root, "plots_extended")
    mkpath(output)
    metric = merge(test_metric(unactuated_percent), (stem = "mask_test_map_extended",
        title_suffix = "extended test set (40 episodes), mean Nu relative to the MAT expert"))
    for (grouping, width) in ((:gc, 760), (:sc, 1250))
        save_figure(map_figure(rows, grouping, metric, setting), joinpath(output, "$(metric.stem)_$(grouping)"), width, 760)
    end
    save_figure(scatter_figure(rows, unactuated_percent, setting * ", extended test set"),
                joinpath(output, "validation_vs_test_extended"), 1000, 650)
    print_test_summary(rows, expert, unactuated)
    print_extended_counts(rows)
    # Paper outlines and stars: only GO/GR selections that are a single group.
    single_group(architecture) = Dict(key => join(sort(unique(methods)), "/")
        for (key, methods) in reference_groups(options.protocol, architecture; single_group_only = true))
    references = single_group(options.architecture)
    println("Single-group GO/GR selections outlined in the paper panels: ", sort(collect(references)))
    write_paper_panels(rows, references, unactuated_percent, joinpath(root, "paper"),
        "Single-group masks, $setting, extended test set (40 episodes), mean Nu above the MAT expert of the same Ra.")
    mat_root = joinpath(@__DIR__, "results", results_subdirectory(options.protocol, :mat))
    if options.architecture === :ippo && isdir(mat_root)
        mat_rows = apply_extended_test_set(load_rows(mat_root, options.replicate, original_expert), options.protocol, :mat, expert)
        print_comparison(mat_rows, rows)
        comparison_figures(mat_rows, rows, RAYLEIGH_LABEL[options.protocol] * ", extended test set", output)
        mat_references = single_group(:mat)
        println("Single-group MAT GO/GR selections: ", sort(collect(mat_references)))
        write_paper_comparison(mat_rows, mat_references, rows, references, unactuated_percent,
                               joinpath(@__DIR__, "results", "paper"))
    end
    println("Wrote maps to $output")
end

function main()
    options = parse_arguments(ARGS)
    setting = RAYLEIGH_LABEL[options.protocol] *
              (options.architecture === :ippo ? ", dense IPPO-style apprentice" : "")
    empty!(REFERENCES)
    for (key, methods) in reference_groups(options.protocol, options.architecture)
        REFERENCES[key] = join(sort(unique(methods)), "/")
    end
    options.extended_test_set && return main_extended(options, setting)
    root = joinpath(@__DIR__, "results", results_subdirectory(options.protocol, options.architecture))
    expert = load_baseline(options.protocol, "expert")
    unactuated = load_baseline(options.protocol, "unactuated")
    unactuated_percent = 100 * (unactuated.mean_state_nusselt - expert.mean_state_nusselt) / expert.mean_state_nusselt
    rows = load_rows(root, options.replicate, expert)
    output = joinpath(root, "plots")
    mkpath(output)
    write_summary(rows, joinpath(root, @sprintf("scan_summary_r%02d.csv", options.replicate)))
    validation = validation_metric(rows)
    for (grouping, width) in ((:gc, 760), (:sc, 1250))
        save_figure(map_figure(rows, grouping, validation, setting),
            joinpath(output, "$(validation.stem)_$(grouping)"), width, 760)
    end
    if any(r -> !isnan(r.test_nusselt), rows)
        metric = test_metric(unactuated_percent)
        for (grouping, width) in ((:gc, 760), (:sc, 1250))
            save_figure(map_figure(rows, grouping, metric, setting), joinpath(output, "$(metric.stem)_$(grouping)"), width, 760)
        end
        save_figure(scatter_figure(rows, unactuated_percent, setting), joinpath(output, "validation_vs_test"), 1000, 650)
    end
    print_test_summary(rows, expert, unactuated)
    mat_root = joinpath(@__DIR__, "results", results_subdirectory(options.protocol, :mat))
    if options.architecture === :ippo && isdir(mat_root)
        mat_rows = load_rows(mat_root, options.replicate, expert)
        print_comparison(mat_rows, rows)
        comparison_figures(mat_rows, rows, RAYLEIGH_LABEL[options.protocol], output)
    end
    println("Wrote maps to $output")
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main()
