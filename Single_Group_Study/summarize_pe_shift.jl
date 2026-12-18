# Summary of the PE-shift scan on the extended test set.
#
#   julia --project=. Single_Group_Study/summarize_pe_shift.jl [--pe-channel w] [--bootstrap 10000] [--results-dir PATH]
#
# --results-dir only moves the PE-shift scan (default: results/); the dense and
# MAT comparison runs are always read from results/ and the extended test set.
#
# For every SC group of the channel it compares three apprentices on the same
# 40 extended Varying-IC episodes at Ra=1e4:
#   pe_shift   dense IPPO-style apprentice, positional encoding on the channel
#              (results/varying_ippo_pe_<channel>, test_pe_shift_extended.jl)
#   dense      the same dense apprentice with the encoding on temperature
#              (results/varying_ippo; extended test job ra1e4-rmippo-sc<index>)
#   mat        the MAT apprentice of the scan (results/varying; job ra1e4-rm-sc<index>)
# Reported per group and apprentice: best validation MSE, mean state_Nu over the
# 40 episodes, and the deviation from the MAT expert (job ra1e4-expert) in
# percent with the 95% interval of the paired cluster bootstrap of
# Extended_Test_Set/summarize.jl (10 basis states as clusters, same seed).
# Counts within 1% and 5% of the expert, and an agent-window map of the three
# apprentices in the layout of make_mask_loss_maps.jl.
#
# Output: results/varying_ippo_pe_<channel>/summary/{groups.csv, pe_shift_map.(html|png|pdf)}
# and the note results/varying_ippo_pe_<channel>/pe_shift_results.md.
# Groups without a test result are listed as missing.
using Dates
using JLD2
using PlotlyJS
using Printf
using StableRNGs
using Statistics

include(joinpath(@__DIR__, "SingleGroupStudy.jl"))
using .SingleGroupStudy
include(joinpath(@__DIR__, "..", "Extended_Test_Set", "ExtendedTestSet.jl"))
import .ExtendedTestSet as ETS
module MainSummary
include(joinpath(@__DIR__, "..", "Extended_Test_Set", "summarize.jl"))
end

const PES_RESULTS = joinpath(@__DIR__, "results")
const PES_PLACEHOLDER = "To be written once the results are complete; the outcome is reported as it is."
const PES_KINDS = (:pe_shift, :dense, :mat)
const PES_TITLES = Dict(:pe_shift => "Dense, PE on target channel", :dense => "Dense, PE on T", :mat => "MAT, PE on T")
# Spatial order of the phases inside the actuator segment (make_mask_loss_maps.jl).
const PES_PHASE_ORDER = (2, 3, 0, 1)
const PES_PHASE_OFFSET = Dict(2 => -2, 3 => -1, 0 => 0, 1 => 1)

function pes_parse_options(arguments)
    values = Dict{String, Any}("pe_channel" => "w", "bootstrap" => "10000", "ets_root" => nothing, "replicate" => "1",
                                  "results_dir" => PES_RESULTS)
    for index in 1:2:length(arguments)
        key = replace(arguments[index], r"^--" => "", "-" => "_")
        haskey(values, key) && index < length(arguments) || error("Invalid argument $(arguments[index]).")
        values[key] = arguments[index + 1]
    end
    channel = normalize_pe_channel(values["pe_channel"])
    scan = pe_results_subdirectory(:varying, :ippo, channel)
    return (; channel, scan, scan_directory = joinpath(abspath(string(values["results_dir"])), scan), replicate = parse(Int, values["replicate"]),
            bootstrap = parse(Int, values["bootstrap"]), ets_root = ETS.output_root(values["ets_root"]))
end

function pes_validation(directory)
    path = joinpath(directory, "results.jld2")
    isfile(path) || return (mse = NaN, update = 0)
    result = JLD2.load(path)
    result["status"] === :complete || return (mse = NaN, update = 0)
    return (mse = Float64(result["best_validation_mse"]), update = Int(result["best_validation_update"]))
end

function pes_test(path)
    isfile(path) || return nothing
    test = JLD2.load(path)
    test["status"] === :complete || return nothing
    return (values = Float64.(test["mean_state_nusselt"]), case_ids = String.(test["case_ids"]),
            base_seeds = Int.(test["base_seeds"]))
end

function pes_row(options, group, expert)
    label = group_label(:sc, group)
    replicate = @sprintf("r%02d", options.replicate)
    sources = Dict(
        :pe_shift => (joinpath(options.scan_directory, label, replicate),
                      joinpath(options.scan_directory, label, replicate, "test_extended_best", "test_results.jld2")),
        :dense => (joinpath(PES_RESULTS, "varying_ippo", label, "r01"),
                   ETS.job_result_path(options.ets_root, @sprintf("ra1e4-rmippo-sc%03d", group))),
        :mat => (joinpath(PES_RESULTS, "varying", label, "r01"),
                 ETS.job_result_path(options.ets_root, @sprintf("ra1e4-rm-sc%03d", group))),
    )
    coordinates = group_coordinates(:sc, group)
    row = Dict{Symbol, Any}(:group => group, :label => label, :row => coordinates.row, :phase => coordinates.phase,
                            :offset => PES_PHASE_OFFSET[coordinates.phase])
    expert_bases = MainSummary.by_base(expert.values, expert.base_seeds)
    for kind in PES_KINDS
        directory, test_path = sources[kind]
        validation = pes_validation(directory)
        row[Symbol(kind, :_mse)] = validation.mse
        test = pes_test(test_path)
        if isnothing(test)
            foreach(key -> row[Symbol(kind, key)] = NaN, (:_nu, :_rel, :_lo, :_hi))
            continue
        end
        test.case_ids == expert.case_ids || error("Case order of $test_path differs from the expert.")
        bases = MainSummary.by_base(test.values, test.base_seeds)
        intervals = MainSummary.cluster_bootstrap(bases, expert_bases, options.bootstrap, StableRNG(MainSummary.BOOTSTRAP_SEED))
        row[Symbol(kind, :_nu)] = mean(test.values)
        row[Symbol(kind, :_rel)] = 100 * (mean(test.values) - mean(expert.values)) / mean(expert.values)
        row[Symbol(kind, :_lo)], row[Symbol(kind, :_hi)] = intervals.rel
    end
    return row
end

pes_fmt(value, pattern = "%.3f") = value isa Number && isfinite(value) ? Printf.format(Printf.Format(pattern), value) : ""
interval_text(row, kind) = isfinite(row[Symbol(kind, :_rel)]) ?
    @sprintf("%+.2f [%+.2f, %+.2f]", row[Symbol(kind, :_rel)], row[Symbol(kind, :_lo)], row[Symbol(kind, :_hi)]) : "missing"

function pes_write_csv(path, rows)
    open(path, "w") do io
        columns = ["group", "label", "row", "offset"]
        for kind in PES_KINDS, field in ("validation_mse", "mean_state_nu_40", "rel_pct", "rel_lo", "rel_hi")
            push!(columns, "$(kind)_$(field)")
        end
        println(io, join(columns, ","))
        for row in rows
            values = Any[row[:group], row[:label], row[:row], row[:offset]]
            for kind in PES_KINDS
                push!(values, pes_fmt(row[Symbol(kind, :_mse)], "%.6e"), pes_fmt(row[Symbol(kind, :_nu)], "%.6f"),
                      pes_fmt(row[Symbol(kind, :_rel)], "%.4f"), pes_fmt(row[Symbol(kind, :_lo)], "%.4f"),
                      pes_fmt(row[Symbol(kind, :_hi)], "%.4f"))
            end
            println(io, join(string.(values), ","))
        end
    end
end

counts(rows, kind, limit) = count(row -> isfinite(row[Symbol(kind, :_rel)]) && row[Symbol(kind, :_rel)] <= limit, rows)
tested(rows, kind) = count(row -> isfinite(row[Symbol(kind, :_rel)]), rows)

function pes_map(rows, options, unactuated_rel, highlighted)
    # Three blocks of 4 x 8 fields (offset -2..+1 x rows), one empty column between blocks.
    columns = 3 * 4 + 2
    z = fill(NaN, 8, columns)
    text = fill("", 8, columns)
    hover = fill("", 8, columns)
    shapes = []
    for (block, kind) in enumerate(PES_KINDS), row in rows
        x = (block - 1) * 5 + findfirst(==(row[:phase]), PES_PHASE_ORDER)
        value = row[Symbol(kind, :_rel)]
        z[row[:row], x] = value
        text[row[:row], x] = isfinite(value) ? @sprintf("%+.1f", value) : "–"
        hover[row[:row], x] = @sprintf("%s<br>group %d, row %d, offset %+d<br>validation MSE %s<br>Δ to expert %s %%",
            PES_TITLES[kind], row[:group], row[:row], row[:offset], pes_fmt(row[Symbol(kind, :_mse)], "%.3e"), interval_text(row, kind))
        if row[:group] in highlighted
            push!(shapes, rect(x0 = x - 0.5, x1 = x + 0.5, y0 = row[:row] - 0.5, y1 = row[:row] + 0.5,
                               line = attr(color = "#d4145a", width = 4), fillcolor = "rgba(0,0,0,0)"))
        end
    end
    heat = heatmap(x = 1:columns, y = 1:8, z = z, text = [text[r, :] for r in 1:8], hovertext = [hover[r, :] for r in 1:8],
        hoverinfo = "text", texttemplate = "%{text}", textfont = attr(size = 11, color = "black"),
        colorscale = "Viridis", reversescale = true, zmin = 0.0, zmax = max(unactuated_rel, 5.0), xgap = 2, ygap = 2,
        colorbar = attr(title = attr(text = @sprintf("Nu above expert (%%), 40 episodes; unactuated = %.1f%%", unactuated_rel),
                                     side = "right"), len = 0.9, thickness = 18))
    ticks = Float64[]
    labels = String[]
    annotations = []
    for (block, kind) in enumerate(PES_KINDS)
        for (field, phase) in enumerate(PES_PHASE_ORDER)
            push!(ticks, (block - 1) * 5 + field)
            push!(labels, @sprintf("%+d", PES_PHASE_OFFSET[phase]))
        end
        push!(annotations, attr(x = (block - 1) * 5 + 2.5, y = 8.85, text = "<b>$(PES_TITLES[kind])</b>",
                                showarrow = false, font = attr(size = 13)))
    end
    code = pe_channel_code(options.channel)
    layout = Layout(
        title = attr(text = "Single $(code)-groups (SC, $(CHANNEL_NAMES[options.channel])): closed-loop Nu relative to the MAT expert, " *
                            "Varying IC, Ra=1e4", font = attr(size = 15)),
        width = 1300, height = 720, plot_bgcolor = "white", shapes = shapes, annotations = annotations,
        xaxis = attr(tickvals = ticks, ticktext = labels, title = "Sensor column within the actuator segment (offset to the agent's centre column)",
                     showgrid = false, zeroline = false, range = [0.5, columns + 0.5]),
        yaxis = attr(tickvals = 1:8, title = "Sensor row (1 = bottom, heated/actuated wall)", showgrid = false,
                     zeroline = false, range = [0.5, 9.2]),
        margin = attr(l = 80, r = 40, t = 70, b = 80),
    )
    return plot(heat, layout)
end

function pes_note(path, rows, options, expert, unactuated_rel, highlighted, figure_written)
    code = pe_channel_code(options.channel)
    name = CHANNEL_NAMES[options.channel]
    # A written interpretation survives a rerun; only the generated part is refreshed.
    interpretation = PES_PLACEHOLDER
    if isfile(path)
        parts = split(read(path, String), "## Interpretation\n"; limit = 2)
        length(parts) == 2 && !isempty(strip(parts[2])) && (interpretation = strip(parts[2]))
    end
    open(path, "w") do io
        println(io, "# PE-shift scan: positional encoding on $name ($code)")
        println(io)
        println(io, "Generated by `summarize_pe_shift.jl` on $(Dates.format(now(), "yyyy-mm-dd HH:MM")).")
        println(io)
        println(io, "Question: the dense, parameter-matched apprentice reaches no single SC group within 1% ",
                    "of the expert when the positional encoding (PE) sits on temperature. Does it work when the PE sits on the ",
                    "channel of the single group?")
        println(io)
        println(io, "Setup: dense IPPO-style apprentice (Simple-NNA layout), Varying IC, Ra = 1e4, same corpus and replicate-1 seeds ",
                    "as the dense scan, 100,000 updates, no regularizer, validation MSE every 25 updates, best-validation model. ",
                    "The PE (sin(2π h/48)) is subtracted from temperature and added to $name before the local windows are built, ",
                    "in training and in the closed-loop test; the expert is unchanged. With PE on T the shifted data path ",
                    "reproduces the original observations bit for bit (checked in every run).")
        println(io)
        println(io, @sprintf("Test: 40 extended episodes (10 basis states). MAT expert mean state_Nu %.4f; unactuated %+.1f%%. ",
                             mean(expert.values), unactuated_rel),
                    "Δ = mean Nu above the expert in percent, 95% paired cluster bootstrap over the basis states.")
        println(io)
        println(io, "## Counts")
        println(io)
        println(io, "| Apprentice | tested | Δ ≤ 1% | Δ ≤ 5% | best group (Δ) |")
        println(io, "|---|---:|---:|---:|---|")
        for kind in PES_KINDS
            n = tested(rows, kind)
            available = filter(row -> isfinite(row[Symbol(kind, :_rel)]), rows)
            best = isempty(available) ? "–" : (b = available[argmin([row[Symbol(kind, :_rel)] for row in available])];
                                                @sprintf("%d (%+.2f%%)", b[:group], b[Symbol(kind, :_rel)]))
            println(io, "| $(PES_TITLES[kind]) | $n/$(length(rows)) | $(counts(rows, kind, 1.0)) | $(counts(rows, kind, 5.0)) | $best |")
        end
        println(io)
        isempty(highlighted) || println(io, "Group $(join(highlighted, ", ")) is the single group of the Varying-IC sparsity GR-SC selection (outlined in the map).\n")
        figure_written && println(io, "Map: `summary/pe_shift_map.png` (and .pdf/.html).\n")
        println(io, "## Per group")
        println(io)
        println(io, "| Group | row | offset | val. MSE PE-shift | Δ PE-shift (%) | val. MSE dense | Δ dense (%) | val. MSE MAT | Δ MAT (%) |")
        println(io, "|---:|---:|---:|---:|---|---:|---|---:|---|")
        for row in rows
            println(io, "| $(row[:group])$(row[:group] in highlighted ? "*" : "") | $(row[:row]) | $(@sprintf("%+d", row[:offset])) | ",
                    "$(pes_fmt(row[:pe_shift_mse], "%.2e")) | $(interval_text(row, :pe_shift)) | ",
                    "$(pes_fmt(row[:dense_mse], "%.2e")) | $(interval_text(row, :dense)) | ",
                    "$(pes_fmt(row[:mat_mse], "%.2e")) | $(interval_text(row, :mat)) |")
        end
        println(io)
        println(io, "## Interpretation")
        println(io)
        println(io, interpretation)
    end
end

function main(arguments = ARGS)
    options = pes_parse_options(arguments)
    expert_result = JLD2.load(ETS.job_result_path(options.ets_root, "ra1e4-expert"))
    expert = (values = Float64.(expert_result["mean_state_nusselt"]), case_ids = String.(expert_result["case_ids"]),
              base_seeds = Int.(expert_result["base_seeds"]))
    unactuated = pes_test(ETS.job_result_path(options.ets_root, "ra1e4-unactuated"))
    unactuated_rel = isnothing(unactuated) ? 41.8 : 100 * (mean(unactuated.values) - mean(expert.values)) / mean(expert.values)
    highlighted = try
        filter(group -> group_coordinates(:sc, group).channel == options.channel, selected_candidate(:varying, "gr-sc").groups)
    catch exception
        @warn "Varying-IC sparsity GR-SC selection not available." exception
        Int[]
    end
    groups = collect(options.channel:3:group_count(:sc))
    rows = [pes_row(options, group, expert) for group in groups]
    summary_directory = joinpath(options.scan_directory, "summary")
    mkpath(summary_directory)
    pes_write_csv(joinpath(summary_directory, "groups.csv"), rows)
    figure_written = false
    try
        figure = pes_map(rows, options, unactuated_rel, highlighted)
        stem = joinpath(summary_directory, "pe_shift_map")
        PlotlyJS.savefig(figure, stem * ".html")
        for extension in (".png", ".pdf")
            PlotlyJS.savefig(figure, stem * extension; width = 1300, height = 720, scale = extension == ".png" ? 2 : 1)
        end
        figure_written = true
    catch exception
        @warn "Could not write the map." exception
    end
    note = joinpath(options.scan_directory, "pe_shift_results.md")
    pes_note(note, rows, options, expert, unactuated_rel, highlighted, figure_written)
    for kind in PES_KINDS
        @printf("%-28s tested %2d/%d  within 1%%: %2d  within 5%%: %2d\n", PES_TITLES[kind], tested(rows, kind), length(rows),
                counts(rows, kind, 1.0), counts(rows, kind, 5.0))
    end
    println("Wrote $(joinpath(summary_directory, "groups.csv")), the map, and $note")
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main()
