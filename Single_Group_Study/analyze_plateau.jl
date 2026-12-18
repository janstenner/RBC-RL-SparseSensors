# Plateau check for the fixed-mask scan.
#
#   julia --project=. Single_Group_Study/analyze_plateau.jl [--protocol varying] [--replicate 1] [--window 10000]
#
# For every complete run it measures how much the validation MSE still drops
# over the last WINDOW updates (default 10,000 of 100,000):
#   best_drop   relative drop of the running-best validation MSE,
#               (best(U-W) - best(U)) / best(U-W), always >= 0
#   smooth_drop relative drop of the validation MSE smoothed by a rolling
#               mean over 1,000 updates (40 evaluations); can be negative
# It writes plateau.csv below results/<protocol>/ and prints the largest values.
using JLD2
using Printf
using Statistics

include(joinpath(@__DIR__, "SingleGroupStudy.jl"))
using .SingleGroupStudy

function parse_arguments(arguments)
    values = Dict("protocol" => "varying", "replicate" => "1", "window" => "10000", "smoothing" => "1000")
    for index in 1:2:length(arguments)
        key = replace(arguments[index], r"^--" => "", "-" => "_")
        haskey(values, key) && index < length(arguments) || error("Invalid argument $(arguments[index]).")
        values[key] = arguments[index + 1]
    end
    return (
        protocol = values["protocol"],
        replicate = parse(Int, values["replicate"]),
        window = parse(Int, values["window"]),
        smoothing = parse(Int, values["smoothing"]),
    )
end

value_at(updates, values, update) = values[findlast(<=(update), updates)]

function plateau_metrics(result, window, smoothing)
    updates = result["validation_updates"]
    mse = result["validation_mse"]
    final_update = last(updates)
    start_update = final_update - window
    running_best = accumulate(min, mse)
    interval = updates[2] - updates[1]
    smoothing_points = max(1, smoothing ÷ interval)
    smoothed = [mean(@view mse[max(1, i - smoothing_points + 1):i]) for i in eachindex(mse)]
    best_start = value_at(updates, running_best, start_update)
    smooth_start = value_at(updates, smoothed, start_update)
    return (
        final_update,
        best_start,
        best_final = last(running_best),
        best_drop = (best_start - last(running_best)) / best_start,
        smooth_start,
        smooth_final = last(smoothed),
        smooth_drop = (smooth_start - last(smoothed)) / smooth_start,
        final_mse = last(mse),
    )
end

function main()
    options = parse_arguments(ARGS)
    root = joinpath(@__DIR__, "results", options.protocol)
    rows = []
    for grouping in (:gc, :sc), index in 1:group_count(grouping)
        path = joinpath(root, group_label(grouping, index), @sprintf("r%02d", options.replicate), "results.jld2")
        if !isfile(path)
            push!(rows, (; grouping, index, label = group_label(grouping, index), status = :missing))
            continue
        end
        result = JLD2.load(path)
        status = result["status"]
        if status !== :complete
            push!(rows, (; grouping, index, label = group_label(grouping, index), status))
            continue
        end
        metrics = plateau_metrics(result, options.window, options.smoothing)
        push!(rows, (; grouping, index, label = group_label(grouping, index), status, metrics...))
    end

    complete = filter(row -> row.status === :complete, rows)
    csv_path = joinpath(root, @sprintf("plateau_r%02d.csv", options.replicate))
    mkpath(root)
    open(csv_path, "w") do io
        println(io, "grouping,index,label,status,final_update,best_start,best_final,best_drop,smooth_start,smooth_final,smooth_drop,final_mse")
        for row in rows
            if row.status === :complete
                @printf(io, "%s,%d,%s,%s,%d,%.6e,%.6e,%.6f,%.6e,%.6e,%.6f,%.6e\n", row.grouping, row.index, row.label,
                    row.status, row.final_update, row.best_start, row.best_final, row.best_drop,
                    row.smooth_start, row.smooth_final, row.smooth_drop, row.final_mse)
            else
                @printf(io, "%s,%d,%s,%s,,,,,,,,\n", row.grouping, row.index, row.label, row.status)
            end
        end
    end

    println("Complete runs: $(length(complete)) / $(length(rows)); window: last $(options.window) updates")
    isempty(complete) && return
    for (name, field) in (("running-best", :best_drop), ("smoothed", :smooth_drop))
        values = [getfield(row, field) for row in complete]
        @printf("%-12s drop: max %6.2f%%  median %6.2f%%  runs above 1%%: %d\n",
            name, 100 * maximum(values), 100 * median(values), count(>(0.01), values))
    end
    println("Largest running-best drops:")
    for row in first(sort(complete; by = row -> -row.best_drop), min(10, length(complete)))
        @printf("  %-40s best %.3e -> %.3e  (%.2f%%), smoothed %.2f%%\n", row.label,
            row.best_start, row.best_final, 100 * row.best_drop, 100 * row.smooth_drop)
    end
    println("CSV: $csv_path")
end

main()
