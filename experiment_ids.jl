# Experiment IDs of the runs that the follow-up studies read their frozen apprentice
# selections from (Extended_Test_Set and Single_Group_Study).
#
# The defaults are the IDs of the paper runs. Either launch the studies with these
# IDs (`--experiment-id ID`) or enter your own IDs here.
const EXPERIMENT_IDS = (
    fixed_sparsity = "260830_173924",            # FixedIC_Ra1e4_Sparsity/results/<ID>
    varying_sparsity = "260830_231109",          # VaryingIC_Ra1e4_Sparsity/results/<ID>
    dense_apprentice = "260908_164659",          # Simple_NNA_Study/results/<ID>
    higher_ra = "higher_ra_prod_01",             # Higher_Ra_Study/GO_GR_Study/results/<ra>/<ID>
    noise = "260901_130952",                     # Noise_Study/results/<ID>
)

# results/<ID> of a study, or the shipped paper_snapshot/<ID> if the study has not been run.
function experiment_directory(study_directory::AbstractString, experiment_id::AbstractString)
    results = joinpath(study_directory, "results", experiment_id)
    snapshot = joinpath(study_directory, "paper_snapshot", experiment_id)
    return !isdir(results) && isdir(snapshot) ? snapshot : results
end
