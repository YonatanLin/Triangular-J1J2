# the finite state machine MPO (kagome_hamiltonian) against MPSKit's generic one (kagome_hamiltonian_generic) and the
# bond by bond energy, on random SU(2) MPS
include(joinpath(@__DIR__, "common.jl"))

@testset "MPO $name, J2 = $J2" for (name, J2) in (("kagome_finite_Lx4_Ly2.json", -0.02),
                                                  ("kagome_finite_Lx4_Ly2.json", 0.1),
                                                  ("kagome_infinite_Lx2_Ly4.json", -0.02),
                                                  ("kagome_infinite_Lx2_Ly4.json", 0.1))
    geom = geometry(name)
    H = kagome_hamiltonian(geom, J2)
    H_gen = kagome_hamiltonian_generic(geom, J2)
    ψ = initial_mps(geom)
    E_fsm = energy_per_site_mpo(ψ, H, geom)
    @test E_fsm ≈ energy_per_site_mpo(ψ, H_gen, geom) atol = 1e-10
    @test E_fsm ≈ energy_per_site(ψ, geom, J2)[1] atol = 1e-10
    # one channel per open source site instead of one per bond
    dims(H) = [dim(left_virtualspace(H[i])) for i in 1:length(H)]
    @test maximum(dims(H)) < maximum(dims(H_gen))
end
