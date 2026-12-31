# finite SU(2) DMRG against exact diagonalization of the tenpy model, on 10-12 site clusters (open-periodic)
include(joinpath(@__DIR__, "common.jl"))

# ED ground state energies (Sz = 0 sector) of Main.GenerateJ1J2SpinModel on the lattices of the geometry files
const E_ED = [
    ("kagome_finite_Lx2_Ly2.json", 0.0, -5.244214434089),
    ("kagome_finite_Lx2_Ly2.json", -0.02, -5.275285247942),
    ("kagome_finite_Lx2_Ly2.json", 0.1, -5.150082437863),
    ("triangular_YC_finite_Lx3_Ly4.json", 0.0, -6.266209823307),
    ("triangular_YC_finite_Lx3_Ly4.json", 0.125, -6.215837489148),
    ("triangular_YC_finite_Lx3_Ly4_rm_edges.json", 0.0, -4.769508513300),  # 2 edge sites removed (remove_sites)
    ("triangular_YC_finite_Lx3_Ly4_rm_edges.json", 0.125, -4.612917526539),
    ("triangular_YC_finite_Lx3_Ly4_J1e2_1.2.json", 0.0, -7.394460733226),  # J1_e2 = 1.2
    ("triangular_YC_finite_Lx3_Ly4_J1e2_1.2.json", 0.125, -7.358714018253),
    ("triangular_XC_finite_Lx2_Ly3.json", 0.0, -5.821666088594),
    ("triangular_XC_finite_Lx2_Ly3.json", 0.125, -5.517523419055),
]

@testset "finite DMRG vs exact diagonalization, $name, J2 = $J2" for (name, J2, E_exact) in E_ED
    geom = geometry(name)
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

    # the correlation matrix of the output: symmetric, <S_i.S_i> = 3/4, rows summing to <S_i.S_tot> = 0 (a singlet),
    # the bond energies on the bonds
    @test geom.N_sites_correlations == N
    C = spin_correlations(ψ, N)
    @test size(C) == (N, N) && C == C' && all(diag(C) .== 3 / 4)
    @test maximum(abs.(sum(C; dims=2))) < 1e-7
    @test [C[i, j] for (i, j, _) in geom.bonds_nn] ≈ e_nn atol = 1e-10
    @test [C[i, j] for (i, j, _) in geom.bonds_nnn] ≈ e_nnn atol = 1e-10
    @test [C[i, j] for (i, j, _) in all_pairs] ≈ bond_energies(ψ, all_pairs) atol = 1e-10
end
