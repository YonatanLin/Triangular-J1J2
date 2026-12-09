# the convergence log of every sweep (SU2DMRG: RecordedTruncation, idmrg2_logged, dmrg2_sweep_logger) against
# MPSKit's own drivers: logging must not change the state. idmrg2_logged replaces MPSKit's find_groundstate for
# IDMRG2 (its outer loop, around MPSKit's own sweep), so it is compared with the original find_groundstate here; a
# change of MPSKit (its version is pinned by the Manifest) that breaks this shows up as a failure of these tests.
include(joinpath(@__DIR__, "common.jl"))
using LinearAlgebra: norm, dot
using SU2DMRG: RecordedTruncation, idmrg2_logged, dmrg2_sweep_logger, truncation, j1j2_hamiltonian

# the same order of operations in both runs of a comparison (no threads), so that they agree to rounding
function serial(f)
    MPSKit.Defaults.set_scheduler!(:serial)
    try
        return f()
    finally
        MPSKit.Defaults.set_scheduler!()
    end
end

@testset "RecordedTruncation: the strategy's truncation, and the error of the SVD" begin
    V = SU2Space(0 => 6, 1 // 2 => 5, 1 => 4, 3 // 2 => 2)
    Random.seed!(3)
    t = randn(Float64, V ⊗ V ← V ⊗ V)
    t /= norm(t)
    strategy = truncation(20, 1e-9)
    rec = RecordedTruncation(strategy)
    U, S, Vᴴ, ϵ = svd_trunc(t; trunc=strategy)
    Ur, Sr, Vᴴr, ϵr = svd_trunc(t; trunc=rec)
    @test space(Sr) == space(S) && Sr ≈ S && ϵr == ϵ
    @test rec.errors == [ϵ] && 0 < ϵ < 1
    # ϵ^2: the discarded weight of the normalized t (multiplets weighted by 2j+1)
    @test ϵ^2 ≈ 1 - norm(S)^2
end

@testset "idmrg2_logged = MPSKit's find_groundstate (IDMRG2), D = $D, $iters sweeps" for (D, iters) in ((48, 6),
                                                                                                    (64, 1))
    geom = geometry("triangular_YC_infinite_Lx2_Ly4.json")
    H = j1j2_hamiltonian(geom, 0.125)
    serial() do
        Random.seed!(1)
        ψ0, _ = find_groundstate(initial_mps(geom), H, IDMRG2(; trscheme=truncation(16, 1e-9), maxiter=3,
                                                                verbosity=0))
        ψa, _, δa = find_groundstate(ψ0, H, IDMRG2(; trscheme=truncation(D, 1e-9), maxiter=iters, tol=1e-12,
                                                   verbosity=0))
        ψb, _, δb, sweeps = idmrg2_logged(ψ0, H, IDMRG2(; trscheme=RecordedTruncation(truncation(D, 1e-9)),
                                                        maxiter=iters, tol=1e-12, verbosity=0), geom.N_sites)
        @test all(space(ψa.AR[i]) == space(ψb.AR[i]) for i in 1:length(ψa))
        @test maximum(norm(ψa.C[i] - ψb.C[i]) for i in 1:length(ψa)) < 1e-12
        @test maximum(norm(ψa.AR[i] - ψb.AR[i]) for i in 1:length(ψa)) < 1e-12
        @test δa == δb

        @test [s.sweep for s in sweeps] == 1:iters
        @test isnothing(sweeps[1].E) && isnothing(sweeps[1].dE_rel)  # the first sweep has no energy
        @test sweeps[end].err == δb
        @test all(s -> s.trunc_max > 0 && s.trunc_mean <= s.trunc_max, sweeps)
        if iters > 2
            E = real(expectation_value(ψb, H)) / geom.N_sites
            @test sweeps[end].E ≈ E atol = 1e-6  # the iDMRG energy of the last sweep, near the converged state's
            @test sweeps[end].dE_rel ≈ abs(sweeps[end].E - sweeps[end-1].E) / abs(sweeps[end].E)
            @test sweeps[end].dE_rel < sweeps[3].dE_rel
        end
    end
end

@testset "dmrg2_sweep_logger: the same state as MPSKit's DMRG2" begin
    geom = geometry("triangular_YC_finite_Lx3_Ly4.json")
    H = j1j2_hamiltonian(geom, 0.125)
    serial() do
        Random.seed!(2)
        ψ0 = initial_mps(geom)
        ψa, _, δa = find_groundstate(ψ0, H, DMRG2(; trscheme=truncation(24, 1e-9), maxiter=3, verbosity=0))
        rec = RecordedTruncation(truncation(24, 1e-9))
        sweeps = NamedTuple[]
        ψb, _, δb = find_groundstate(ψ0, H, DMRG2(; trscheme=rec, maxiter=3, verbosity=0,
                                                 finalize=dmrg2_sweep_logger(rec, geom.N_sites, sweeps, 0)))
        @test abs(1 - abs(dot(ψa, ψb))) < 1e-12
        @test δa == δb
        @test length(sweeps) == 3 && isnothing(sweeps[1].dE_rel)
        @test sweeps[end].E ≈ real(expectation_value(ψb, H)) / geom.N_sites atol = 1e-12
        @test all(s -> s.trunc_max > 0, sweeps)
    end
end
