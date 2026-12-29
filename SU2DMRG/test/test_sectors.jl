# the integer / half integer spin sectors of the infinite MPS (initial_mps, mps_sector), kept by IDMRG2, and the
# U(1) equivalent truncation
include(joinpath(@__DIR__, "common.jl"))

# (geometry, J2, a sensible window of the energy per site after a few IDMRG2 sweeps at D = 32)
const SECTOR_CASES = [
    ("kagome_infinite_Lx2_Ly4.json", -0.02, (-0.46, -0.36)),       # tenpy chi = 100: -0.4315
    ("triangular_YC_infinite_Lx2_Ly4.json", 0.125, (-0.56, -0.44)),  # YC4: bonds longer than the unit cell
]

Random.seed!(20261128)  # the random initial states

@testset "infinite MPS $name, sector $sector" for (name, J2, (E_lo, E_hi)) in SECTOR_CASES, sector in (0, 1)
    geom = geometry(name)
    ψ = initial_mps(geom; sector=sector)
    @test mps_sector(ψ) == sector
    @test scalartype(ψ.AL[1]) == Float64
    # the bond left of site i has integer spins iff i - 1 + sector is even (each spin-1/2 site flips it)
    for i in 1:geom.N_sites
        @test all(isinteger(c.j) == iseven(i - 1 + sector) for c in sectors(left_virtualspace(ψ, i)))
    end
    @test all(isodd(Int(2 * c.j)) == (sector == 1) for c in keys(entanglement_spectrum(ψ)))

    D_list = [16, 32]
    ψ, log = run_infinite_dmrg(geom, J2; D_list=D_list, iters_per_D=2, sector=sector, verbosity=0)
    @test mps_sector(ψ) == sector
    @test [s.D for s in log] == D_list
    # truncrank counts 2j+1 states per multiplet: at most D U(1) states, fewer multiplets
    Dmult, DU1 = bond_dimensions(ψ)
    @test maximum(DU1) <= D_list[end]
    @test all(Dmult .< DU1)
    @test all(s.DU1 <= s.D for s in log)
    # a sensible energy (few sweeps here) and the same from the bonds
    @test E_lo < log[end].E < E_hi
    @test energy_per_site(ψ, geom, J2)[1] ≈ log[end].E atol = 1e-8
    ξ = correlation_lengths(ψ)
    @test 0 < ξ.S0 < Inf && 0 < ξ.S1 < Inf

    # the spin correlations on the window of the iMPS: translation invariant by the unit cell, the bond energies on the
    # bonds inside it (up to the IDMRG2 gauge error)
    N, Nc = geom.N_sites, geom.N_sites_correlations
    @test Nc >= 2N && Nc % N == 0
    C = spin_correlations(ψ, Nc)
    @test C == C' && all(diag(C) .== 3 / 4)
    @test C[1:N, 1:N] ≈ C[(N + 1):(2N), (N + 1):(2N)] atol = 1e-10
    inside = [(i, j, w) for (i, j, w) in geom.bonds_nn if j <= Nc]
    @test [C[i, j] for (i, j, _) in inside] ≈ bond_energies(ψ, inside) atol = 1e-6
    # the bond energies against MPSKit's expectation_value, which divides by the norm; and with the correlations C at
    # hand, also on a window too small for some of the bonds
    bonds = [geom.bonds_nn; geom.bonds_nnn]
    SS = SU2DMRG.spin_exchange()
    e = [real(expectation_value(ψ, (i, j) => SS)) for (i, j, _) in bonds]
    @test bond_energies(ψ, bonds) ≈ e atol = 1e-6
    @test bond_energies(ψ, bonds; C=C) ≈ e atol = 1e-6
    @test any(j > N for (_, j, _) in bonds) && any(j <= N for (_, j, _) in bonds)
    @test bond_energies(ψ, bonds; C=C[1:N, 1:N]) ≈ e atol = 1e-6
    # the stage's energy (from the environments of the IDMRG2) and correlation lengths against new ones
    @test energy_per_site_mpo(ψ, j1j2_hamiltonian(geom, J2), geom) ≈ log[end].E atol = 1e-10
    @test ξ.S0 ≈ log[end].xi_S0 rtol = 1e-6
    @test ξ.S1 ≈ log[end].xi_S1 rtol = 1e-6
    @test ξ.S1 ≈ N * correlation_length(ψ; sector=SU2Irrep(1)) rtol = 1e-6
end

@testset "correlation lengths of a single multiplet MPS" begin
    # one spin 0 (sector 0) / spin 1/2 (sector 1) multiplet on the bond left of site 1: the transfer matrix there has
    # only the leading eigenvalue in its spin 0 sector, and no spin 1 sector for sector 0 (MPSKit's correlation_length
    # fails on both)
    geom = geometry("triangular_YC_infinite_Lx2_Ly4.json")
    ψ0 = initial_mps(geom; D0=1, jmax=0, sector=0)
    @test correlation_lengths(ψ0) == (S0=0.0, S1=0.0)
    ψ1 = initial_mps(geom; D0=1, jmax=0, sector=1)
    @test correlation_lengths(ψ1).S0 == 0.0 && correlation_lengths(ψ1).S1 >= 0
end
