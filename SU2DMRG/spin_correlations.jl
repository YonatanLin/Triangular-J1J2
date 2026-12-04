# <S_i.S_j> of the saved state of SU(2) DMRG runs (for example the checkpoint of a run still going), as the end of
# run_su2_dmrg.jl writes it:
#
#   julia --project=<SU2DMRG dir> spin_correlations.jl <case_dir> <out_dir> [<case_dir> <out_dir> ...]
#
# reads case_dir/geometry.json and case_dir/psi.jld2, writes out_dir/spin_corr_x.csv (np.loadtxt format), from which
# correlations_output.py makes the correlation outputs and figures of the tenpy runs. Several runs in one julia process
# compile once.

isdefined(Main, :save_matrix) || include(joinpath(@__DIR__, "run_su2_dmrg.jl"))
using Printf

function main_correlations(args)
    @assert !isempty(args) && iseven(length(args)) "usage: spin_correlations.jl <case_dir> <out_dir> [...]"
    for (case_dir, out_dir) in Iterators.partition(args, 2)
        geom = load_geometry(joinpath(case_dir, "geometry.json"))
        ψ = JLD2.load(joinpath(case_dir, "psi.jld2"), "psi")
        mkpath(out_dir)
        t = @elapsed C = spin_correlations(ψ, geom.N_sites_correlations)
        save_matrix(C, joinpath(out_dir, "spin_corr_x.csv"))
        @printf("%s: spin correlations of %d sites in %.0f s\n", case_dir, geom.N_sites_correlations, t)
        flush(stdout)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main_correlations(ARGS)
end
