# Small SU(2) DMRG states exported by export_u1.jl, and their values computed with SU(2) symmetry, for the checks of
# ../../test_su2_state_to_tenpy.py (pytest runs this):
#
#   julia --project=<SU2DMRG dir> export_u1_cases.jl <out_dir>
#
# writes out_dir/<name>/u1_mps.{json,bin} for each state and out_dir/reference.json: per state its energy per site,
# <S_i.S_j> of the first N_sites_correlations sites, its U(1) bond dimension and (iMPS) sector; the overlaps of pairs of
# states (finite: <a|b>; infinite: the dominant eigenvalue of the mixed transfer matrix, per unit cell).

using SU2DMRG, MPSKit, TensorKit, JSON3
include(joinpath(@__DIR__, "..", "export_u1.jl"))

out_dir = only(ARGS)
geometries = joinpath(@__DIR__, "..", "geometries")
J2 = 0.125
finite = load_geometry(joinpath(geometries, "triangular_YC_finite_Lx3_Ly4.json"))
infinite = load_geometry(joinpath(geometries, "triangular_YC_infinite_Lx2_Ly4.json"))

# truncated (D below the 64 of the exact 12 site state), so that the Schmidt values matter
states = Dict(
    "finite_a" => (finite, first(run_finite_dmrg(finite, J2; D_list=[8], sweeps_per_D=2))),
    "finite_b" => (finite, first(run_finite_dmrg(finite, J2; D_list=[16, 40], sweeps_per_D=2))),
    "infinite_a" => (infinite, first(run_infinite_dmrg(infinite, J2; D_list=[16], iters_per_D=3))),
    "infinite_b" => (infinite, first(run_infinite_dmrg(infinite, J2; D_list=[16, 32], iters_per_D=3))),
    "infinite_sector1" => (infinite, first(run_infinite_dmrg(infinite, J2; D_list=[16, 32], iters_per_D=3,
                                                             sector=1))))

reference = Dict{String,Any}("J2" => J2, "states" => Dict{String,Any}(), "overlaps" => Any[])
for (name, (geom, ψ)) in states
    export_u1(ψ, joinpath(out_dir, name))
    C = spin_correlations(ψ, geom.N_sites_correlations)
    reference["states"][name] = Dict(
        "geometry" => geom.bc_MPS == "finite" ? "triangular_YC_finite_Lx3_Ly4.json" : "triangular_YC_infinite_Lx2_Ly4.json",
        "E_per_site" => first(energy_per_site(ψ, geom, J2)),
        "spin_correlations" => [C[i, :] for i in axes(C, 1)],
        "max_bond_dimension" => maximum(dim(left_virtualspace(ψ, i)) for i in 1:length(ψ)),
        "sector" => ψ isa InfiniteMPS ? mps_sector(ψ) : nothing)
end
for (a, b) in (("finite_a", "finite_b"), ("infinite_a", "infinite_b"))
    ov = dot(last(states[a]), last(states[b]))
    push!(reference["overlaps"], Dict("a" => a, "b" => b, "re" => real(ov), "im" => imag(ov)))
end
open(f -> JSON3.write(f, reference), joinpath(out_dir, "reference.json"), "w")
println("exported $(join(sort(collect(keys(states))), ", ")) to $out_dir")
