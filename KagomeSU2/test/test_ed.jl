# finite SU(2) DMRG against exact diagonalization of the tenpy model (12 sites, Lx = 2, Ly = 2, open-periodic)
include(joinpath(@__DIR__, "common.jl"))

# ED ground state energies of Main.GenerateJ1J2SpinModel on this lattice
const E_ED = Dict(0.0 => -5.244214434089, -0.02 => -5.275285247942, 0.1 => -5.150082437863)

@testset "finite DMRG vs exact diagonalization, J2 = $J2" for (J2, E_exact) in sort(collect(E_ED))
    geom = geometry("kagome_finite_Lx2_Ly2.json")
    N = geom.N_sites
    ψ, log = run_finite_dmrg(geom, J2; D_list=[64, 128], svd_min=1e-12, sweeps_per_D=6, tol=1e-12, verbosity=0)
    @test log[end].E * N ≈ E_exact atol = 1e-8
    # the same energy from <S_i.S_j> of the nn and nnn bonds of the geometry file
    E_bonds, e_nn, e_nnn = energy_per_site(ψ, geom, J2)
    @test E_bonds * N ≈ E_exact atol = 1e-8
    @test length(e_nn) == length(geom.bonds_nn) && length(e_nnn) == length(geom.bonds_nnn)
    # an SU(2) MPS with a spin 0 boundary is a singlet: S_tot^2 = 3N/4 + 2 sum_{i<j} <S_i.S_j> = 0
    all_pairs = [(i, j, 1) for i in 1:N for j in (i + 1):N]
    @test 3N / 4 + 2 * sum(bond_energies(ψ, all_pairs)) ≈ 0 atol = 1e-8
end
