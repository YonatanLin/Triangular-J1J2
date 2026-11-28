# the integer / half integer spin sectors of the infinite MPS (initial_mps, mps_sector), kept by IDMRG2, and the
# U(1) equivalent truncation
include(joinpath(@__DIR__, "common.jl"))

@testset "infinite MPS sector $sector" for sector in (0, 1)
    geom = geometry("kagome_infinite_Lx2_Ly4.json")
    ψ = initial_mps(geom; sector=sector)
    @test mps_sector(ψ) == sector
    @test scalartype(ψ.AL[1]) == Float64
    # the bond left of site i has integer spins iff i - 1 + sector is even (each spin-1/2 site flips it)
    for i in 1:geom.N_sites
        @test all(isinteger(c.j) == iseven(i - 1 + sector) for c in sectors(left_virtualspace(ψ, i)))
    end
    @test all(isodd(Int(2 * c.j)) == (sector == 1) for c in keys(entanglement_spectrum(ψ)))

    D_list = [16, 32]
    ψ, log = run_infinite_dmrg(geom, -0.02; D_list=D_list, iters_per_D=2, sector=sector, verbosity=0)
    @test mps_sector(ψ) == sector
    @test [s.D for s in log] == D_list
    # truncrank counts 2j+1 states per multiplet: at most D U(1) states, fewer multiplets
    Dmult, DU1 = bond_dimensions(ψ)
    @test maximum(DU1) <= D_list[end]
    @test all(Dmult .< DU1)
    @test all(s.DU1 <= s.D for s in log)
    # a sensible energy (tenpy chi = 100: -0.4315; few sweeps here) and the same from the bonds
    @test -0.46 < log[end].E < -0.38
    @test energy_per_site(ψ, geom, -0.02)[1] ≈ log[end].E atol = 1e-8
    ξ = correlation_lengths(ψ)
    @test 0 < ξ.S0 < Inf && 0 < ξ.S1 < Inf
end
