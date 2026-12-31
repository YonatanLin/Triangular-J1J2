# the finite state machine MPO (j1j2_hamiltonian) against MPSKit's generic one (j1j2_hamiltonian_generic) and the
# bond by bond energy, on random SU(2) MPS. The triangular iMPS have bonds longer than the unit cell (up to ~3 unit
# cells on YC6 with Lx = 1), which the infinite MPO carries in several copies of a channel.
include(joinpath(@__DIR__, "common.jl"))

const MPO_CASES = [(name, J2) for name in ("kagome_finite_Lx4_Ly2.json", "kagome_infinite_Lx2_Ly4.json")
                   for J2 in (-0.02, 0.1)]
append!(MPO_CASES, [(name, J2) for name in ("triangular_YC_finite_Lx3_Ly4.json",
                                             "triangular_YC_finite_Lx3_Ly4_rm_edges.json",
                                             "triangular_XC_finite_Lx2_Ly3.json",
                                             "triangular_YC_infinite_Lx2_Ly4.json",
                                             "triangular_YC_infinite_Lx1_Ly6.json",
                                             "triangular_XC_infinite_Lx1_Ly3.json",
                                             "triangular_YC_finite_Lx3_Ly4_J1e2_1.2.json",  # J1_e2 = 1.2
                                             "triangular_YC_infinite_Lx1_Ly6_J1e2_1.2.json")
                    for J2 in (0.0, 0.125)])

@testset "MPO $name, J2 = $J2" for (name, J2) in MPO_CASES
    geom = geometry(name)
    H = j1j2_hamiltonian(geom, J2)
    H_gen = j1j2_hamiltonian_generic(geom, J2)
    ψ = initial_mps(geom)
    E_fsm = energy_per_site_mpo(ψ, H, geom)
    @test E_fsm ≈ energy_per_site_mpo(ψ, H_gen, geom) atol = 1e-10
    @test E_fsm ≈ energy_per_site(ψ, geom, J2)[1] atol = 1e-10
    # one channel per open source site instead of one per bond
    dims(H) = [dim(left_virtualspace(H[i])) for i in 1:length(H)]
    @test maximum(dims(H)) <= maximum(dims(H_gen))
end
