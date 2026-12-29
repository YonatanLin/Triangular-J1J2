"""
SU(2) symmetric DMRG of the J1-J2 Heisenberg model with MPSKit / TensorKit, on the Kagome and triangular (YC / XC)
cylinders of the tenpy runs.

The lattice comes from a geometry JSON written by export_geometry.py from the tenpy lattice of the tenpy runs
(Main.BuildKagomeLattice, Main.BuildTriangularLattice), so the bonds and the MPS site order are the ones of the tenpy
wavefunctions. Nothing here depends on the lattice beyond its bond list.

    H = sum_<ij> S_i.S_j + J2 sum_<<ij>> S_i.S_j      (J1 = 1)
"""
module SU2DMRG

using TensorKit
using MPSKit
using MPSKitModels: S_exchange
using JSON3
using JLD2
using LinearAlgebra
using Printf
using PrecompileTools: @setup_workload, @compile_workload
import Logging

export load_geometry, physical_space, j1j2_hamiltonian, initial_mps, run_finite_dmrg, run_infinite_dmrg, mps_sector,
       correlation_lengths, spin_correlations,
       bond_energies, energy_per_site

# ---------------------------------------------------------------------------------------------------------------- #
# geometry and Hamiltonian

struct Geometry
    lattice::String    # Kagome, YC, XC (triangular)
    N_sites::Int
    bc_MPS::String
    Lx::Int
    Ly::Int
    bonds_nn::Vector{Tuple{Int,Int,Float64}}   # 1-based (i, j, multiplicity); j > N_sites for infinite: later cell
    bonds_nnn::Vector{Tuple{Int,Int,Float64}}
    positions::Vector{Vector{Float64}}
    # the spin correlations are computed on the first N_sites_correlations MPS sites (a window of the iMPS, as in
    # the tenpy runs, see export_geometry.py)
    N_sites_correlations::Int
end

function load_geometry(path::AbstractString)
    d = JSON3.read(read(path, String))
    to_bonds(bs) = [(Int(b[1]) + 1, Int(b[2]) + 1, Float64(b[3])) for b in bs]
    # geometry files without "lattice" are from the Kagome-only version of export_geometry.py
    return Geometry(String(get(d, :lattice, "Kagome")), d.N_sites, String(d.bc_MPS), d.Lx, d.Ly,
                    to_bonds(d.bonds_nn), to_bonds(d.bonds_nnn), [Float64.(collect(p)) for p in d.positions],
                    get(d, :N_sites_correlations, d.N_sites))
end

physical_space() = SU2Space(1 // 2 => 1)

"S_i . S_j as an SU(2) symmetric two-site operator (P ⊗ P ← P ⊗ P)"
spin_exchange() = S_exchange(Float64, SU2Irrep; spin=1 // 2)

function bond_terms(geom::Geometry, J2::Real)
    SS = spin_exchange()
    terms = [(i, j) => w * SS for (i, j, w) in geom.bonds_nn]
    if J2 != 0
        append!(terms, [(i, j) => (J2 * w) * SS for (i, j, w) in geom.bonds_nnn])
    end
    return terms
end

"""
The MPO from MPSKit's generic constructor out of two-site terms. It opens a separate spin-1 channel for every bond
crossing a cut (MPO dimension ~90 on the Lx = 2, Ly = 4 infinite Kagome cylinder, vs ~41 of tenpy); kept for checks of
j1j2_hamiltonian.
"""
function j1j2_hamiltonian_generic(geom::Geometry, J2::Real)
    P = physical_space()
    terms = bond_terms(geom, J2)
    if geom.bc_MPS == "finite"
        return FiniteMPOHamiltonian(fill(P, geom.N_sites), terms...)
    else
        return InfiniteMPOHamiltonian(PeriodicVector(fill(P, geom.N_sites)), terms...)
    end
end

"""
{i => [(j, J_ij), ...]} the couplings of every site i (1-based, in the unit cell for infinite) to the later sites j > i
"""
function forward_couplings(geom::Geometry, J2::Real)
    couplings = Dict{Int,Dict{Int,Float64}}()
    for (bonds, J) in ((geom.bonds_nn, 1.0), (geom.bonds_nnn, Float64(J2)))
        J == 0 && continue
        for (i, j, w) in bonds
            @assert j > i
            d = get!(couplings, i, Dict{Int,Float64}())
            d[j] = get(d, j, 0.0) + J * w
        end
    end
    return Dict(i => sort(collect(d)) for (i, d) in couplings)
end

"""
The pieces of S_i.S_j = S_left_i * S_right_j as MPO tensors with a spin-1 channel A in between (as in MPSKitModels'
S_exchange for SU2Irrep): S_left: U ⊗ P ← P ⊗ A, S_right: A ⊗ P ← P ⊗ U, U the trivial space.
"""
function exchange_halves()
    P, A, U = physical_space(), SU2Space(1 => 1), SU2Space(0 => 1)
    spin = 1 // 2
    S_left = ones(Float64, U ⊗ P ← P ⊗ A)
    S_right = -(spin^2 + spin) * ones(Float64, A ⊗ P ← P ⊗ U)
    return S_left, S_right
end

"""
The Heisenberg MPO as a finite state machine with one spin-1 channel per site i that still has couplings to sites
beyond the cut (as tenpy builds it): opened at i with S_i, carried by identities, closed with J_ij S_j at every
partner j. Levels: 1 = nothing yet, end = complete.
"""
function j1j2_hamiltonian(geom::Geometry, J2::Real)
    S_left, S_right = exchange_halves()
    couplings = forward_couplings(geom, J2)
    N = geom.N_sites
    last_partner = Dict(i => cs[end][1] for (i, cs) in couplings)
    T = Union{Missing,Float64,typeof(S_left),typeof(S_right)}

    if geom.bc_MPS == "finite"
        # channels open across cut c (between sites c and c + 1): sources i <= c < last partner of i
        open_at(c) = sort([i for (i, jmax) in last_partner if i <= c < jmax])
        Ws = Matrix{T}[]
        for m in 1:N
            left, right = open_at(m - 1), open_at(m)
            nl, nr = length(left) + 2, length(right) + 2
            W = Matrix{T}(missing, nl, nr)
            W[1, 1] = 1.0
            W[nl, nr] = 1.0
            haskey(last_partner, m) && (W[1, 1 + findfirst(==(m), right)] = S_left)
            for (a, i) in enumerate(left)
                J = Dict(couplings[i])
                haskey(J, m) && (W[1 + a, nr] = J[m] * S_right)
                b = findfirst(==(i), right)
                isnothing(b) || (W[1 + a, 1 + b] = 1.0)
            end
            push!(Ws, W)
        end
        # the boundary levels: only "nothing yet" on the left, only "complete" on the right
        Ws[1] = Ws[1][1:1, :]
        Ws[end] = Ws[end][:, end:end]
        return FiniteMPOHamiltonian(Ws)
    else
        # Levels (i, c): the channel of source site i (of the unit cell) on a bond of the unit cell c cells after the
        # source's. The channel of the source at the absolute site i (sites 1..N: cell 0) lives on the bonds right of
        # the absolute sites b, i <= b < last partner of i, and that bond is the level (i, cell(b)). The bonds can be
        # longer than the unit cell (the triangular cylinders, whose nnn bonds span ~2 columns), so that a channel
        # crosses the same bond of the unit cell in several cells: the cell offset keeps those copies apart.
        cell(b) = fld(b - 1, N)
        levels = [(i, c) for i in sort(collect(keys(couplings))) for c in 0:cell(last_partner[i] - 1)]
        level = Dict(l => 1 + k for (k, l) in enumerate(levels))
        nlvl = length(levels) + 2
        Ws = [Matrix{T}(missing, nlvl, nlvl) for _ in 1:N]
        for W in Ws
            W[1, 1] = 1.0
            W[nlvl, nlvl] = 1.0
        end
        # the channels are carried by explicit identity tensors rather than the scalar 1: for a channel wrapping
        # around the unit cell, MPSKit's deduction of the virtual spaces otherwise meets a scalar with both spaces
        # still unknown (TypeError: non-boolean (Missing) used in boolean context)
        A, P = SU2Space(1 => 1), physical_space()
        carry = permute(id(A ⊗ P), ((1, 2), (4, 3)))  # A ⊗ P ← P ⊗ A
        for (i, cs) in couplings
            Ws[i][1, level[(i, 0)]] = S_left
            J = Dict(cs)
            for m in (i + 1):last_partner[i]
                mm = mod1(m, N)
                l_in = level[(i, cell(m - 1))]  # the bond left of the absolute site m
                haskey(J, m) && (Ws[mm][l_in, nlvl] = J[m] * S_right)
                m < last_partner[i] && (Ws[mm][l_in, level[(i, cell(m))]] = carry)
            end
        end
        return InfiniteMPOHamiltonian(Ws)
    end
end

# ---------------------------------------------------------------------------------------------------------------- #
# initial states

"""
The SU(2) virtual space with D0 multiplets of each spin up to jmax, of integer (half_integer = false) or half integer
spins. On a chain of spin-1/2 sites the virtual spins alternate between integer and half integer.
"""
function virtual_space(D0::Int, jmax, half_integer::Bool)
    js = half_integer ? (1 // 2:1:jmax) : (0:1:jmax)
    return SU2Space((j => D0 for j in js)...)
end

"""
A random real MPS. Finite: the total spin 0 (N_sites even) sector. Infinite: `sector` selects whether the virtual
spins of the bond between unit cells (left of site 1, MPSKit's bond 0, the bond of entanglement_spectrum(ψ)) are
integer (0) or half integer (1); the two are distinct sectors of a spin-1/2 iMPS with an even unit cell (on a gapped
spin liquid cylinder, the sectors without / with a spinon at the cut).
"""
function initial_mps(geom::Geometry; D0::Int=4, jmax=2, sector::Int=0)
    P = physical_space()
    N = geom.N_sites
    if geom.bc_MPS == "finite"
        @assert iseven(N) "the finite MPS is a total spin 0 state, which needs an even number of spin-1/2 sites"
        Vmax = SU2Space((j => D0 for j in 0 // 2:1 // 2:jmax)...)
        return FiniteMPS(rand, Float64, N, P, Vmax)
    else
        @assert iseven(N) "the infinite unit cell must have an even number of spin-1/2 sites (an SU(2) iMPS of spin-1/2 sites alternates between integer and half integer bonds): double Lx"
        # MPSKit: Vs[i] is the virtual space right of site i, so Vs[N] is the bond left of site 1
        half_integer(i) = isodd(i + sector)
        Vs = [virtual_space(D0, jmax + (half_integer(i) ? 1 // 2 : 0), half_integer(i)) for i in 1:N]
        return InfiniteMPS(rand, Float64, fill(P, N), Vs)
    end
end

"the sector of an infinite MPS: 0 / 1 for integer / half integer spins on the bond left of site 1"
function mps_sector(ψ::InfiniteMPS)
    js = [c.j for c in sectors(left_virtualspace(ψ, 1))]
    @assert all(isinteger, js) || all(!isinteger, js)
    return all(isinteger, js) ? 0 : 1
end

"""
correlation lengths of the spin-0 (dimers, energy) and spin-1 (spin) sectors of the transfer matrix, in units of
sites as tenpy's MPS.correlation_length (MPSKit's are in unit cells); tenpy's (Sz = 0 sector) is the larger of the two
"""
function correlation_lengths(ψ::InfiniteMPS)
    return (S0=sector_correlation_length(ψ, 0), S1=sector_correlation_length(ψ, 1))
end

"""
correlation length (sites) of the spin j sector of the transfer matrix; 0 if the sector has no eigenvalue below the
leading 1 (a small bond dimension, e.g. a bond of spin 0 multiplets only, which has no spin 1 sector), where MPSKit's
correlation_length fails (marek_gap indexes the empty list of the other eigenvalues)
"""
function sector_correlation_length(ψ::InfiniteMPS, j)
    sector = SU2Irrep(j)
    V = left_virtualspace(ψ, 1)
    dim(fuse(V * V'), sector) == 0 && return 0.0
    spectrum = MPSKit.transfer_spectrum(ψ; sector=sector)
    any(λ -> abs(λ) < 1 - 1e-12, spectrum) || return 0.0
    return length(ψ) * correlation_length(spectrum)  # of this spectrum: with ψ MPSKit would compute it again
end

# ---------------------------------------------------------------------------------------------------------------- #
# observables

"""
⟨S_i.S_j⟩ of all pairs of the sites 1..N (an N x N matrix, ⟨S_i.S_i⟩ = 3/4), the "total" spin correlations of the
tenpy runs (WaveFunctionProperties.CalculateSpinSpinCorrelationComponents); for an infinite MPS N may exceed its
unit cell. One pass to the right per site i (MPSKit's correlator), O(N^2) transfer matrix steps. SU(2) symmetry:
⟨S^a_i S^b_j⟩ = δ_ab ⟨S_i.S_j⟩ / 3.
"""
function spin_correlations(ψ, N::Int)
    ψ isa FiniteMPS && @assert N <= length(ψ)
    SS = spin_exchange()
    C = zeros(N, N)
    for i in 1:N
        C[i, i] = 3 / 4
        i < N || continue
        js = (i + 1):N
        for (j, c) in zip(js, correlator(ψ, SS, i, js))
            C[i, j] = C[j, i] = real(c)
        end
    end
    return C
end

"""
⟨S_i.S_j⟩ of every bond (i, j, _), i < j, in bonds. C: the spin_correlations(ψ, N) if at hand, read for the bonds inside
their N sites. The others are computed with one pass to the right per site i (MPSKit's correlator, as spin_correlations),
not with MPSKit's expectation_value: for an infinite MPS it divides by dot(ψ, ψ) (= 1), an eigenvalue problem of the
transfer matrix for every bond (9 hours for the 108 bonds of YC9 at D = 18000).
"""
function bond_energies(ψ, bonds; C=nothing)
    N = isnothing(C) ? 0 : size(C, 1)
    last_partner = Dict{Int,Int}()  # site i -> its last partner j, of the bonds that are not in C
    for (i, j, _) in bonds
        @assert i < j "bond ($i, $j): i < j expected"
        j <= N || (last_partner[i] = max(get(last_partner, i, 0), j))
    end
    SS = spin_exchange()
    computed = Dict(i => real.(correlator(ψ, SS, i, (i + 1):j_last)) for (i, j_last) in last_partner)
    return Float64[j <= N ? C[i, j] : computed[i][j - i] for (i, j, _) in bonds]
end

"(energy per site, ⟨S_i.S_j⟩ of the nn bonds, of the nnn bonds), from the bonds of geom; C: see bond_energies"
function energy_per_site(ψ, geom::Geometry, J2::Real; C=nothing)
    e_nn = bond_energies(ψ, geom.bonds_nn; C=C)
    e_nnn = bond_energies(ψ, geom.bonds_nnn; C=C)
    w_nn = [b[3] for b in geom.bonds_nn]
    w_nnn = [b[3] for b in geom.bonds_nnn]
    return (sum(w_nn .* e_nn) + J2 * sum(w_nnn .* e_nnn)) / geom.N_sites, e_nn, e_nnn
end

"""
energy per site from the MPO; for an infinite MPS MPSKit gives the energy of each site of the unit cell (each
bond assigned to one of its sites), summed here over the unit cell. envs: the environments of ψ and H (by default
computed here, for an infinite MPS a heavy step)
"""
function energy_per_site_mpo(ψ, H, geom::Geometry, envs=environments(ψ, H))
    return real(sum(expectation_value(ψ, H, envs))) / geom.N_sites
end

"multiplets (SU(2) bond dimension) and U(1) equivalent dimension of each virtual bond"
function bond_dimensions(ψ)
    Vs = [left_virtualspace(ψ, i) for i in 1:length(ψ)]
    return [sum(dim(V, c) for c in sectors(V)) for V in Vs], [dim(V) for V in Vs]
end

# ---------------------------------------------------------------------------------------------------------------- #
# convergence data of every sweep: energy and truncation

const MAK = TensorKit.MatrixAlgebraKit

"""
A truncation strategy (see truncation) that keeps, in errors, the truncation error of every SVD done with it: the norm
of its discarded Schmidt values, the multiplets weighted by their dimension 2j+1 (as U(1) states). The SVDs of the
DMRG2 / IDMRG2 sweeps are of the normalized two-site ground state of the local update, so the square of the error is
the discarded weight of the update. MPSKit's SVD (svd_trunc!) computes the error, but MPSKit drops it.
"""
struct RecordedTruncation{T<:MAK.TruncationStrategy} <: MAK.TruncationStrategy
    strategy::T
    errors::Vector{Float64}
end
RecordedTruncation(strategy) = RecordedTruncation(strategy, Float64[])

function record_truncation!(s::RecordedTruncation, values, ind)
    push!(s.errors, MAK.truncation_error(values, ind))
    return ind
end
MAK.findtruncated(values::TensorKit.SectorVector, s::RecordedTruncation) =
    record_truncation!(s, values, MAK.findtruncated(values, s.strategy))
MAK.findtruncated_svd(values::TensorKit.SectorVector, s::RecordedTruncation) =
    record_truncation!(s, values, MAK.findtruncated_svd(values, s.strategy))

"""
the discarded weights of the two-site updates recorded in s since the last call (one sweep), (max, mean), and
forgets them; nothing for both if there are none
"""
function take_discarded_weights!(s::RecordedTruncation)
    w = s.errors .^ 2
    empty!(s.errors)
    return isempty(w) ? (nothing, nothing) : (maximum(w), sum(w) / length(w))
end

"|E - E_prev| / |E|, nothing if either is missing"
relative_change(E, E_prev) = isnothing(E) || isnothing(E_prev) ? nothing : abs(E - E_prev) / abs(E)

fmt(x) = isnothing(x) ? "-" : @sprintf("%.3e", x)

"""
MPSKit's find_groundstate for IDMRG2 (MPSKit 0.13.13, src/algorithms/groundstate/idmrg.jl, with its internals), that
also logs every sweep (iteration) of it, in place of MPSKit's log; alg.trscheme must be a RecordedTruncation.
Returns ψ, envs, δ and a list of one NamedTuple per sweep:
  sweep
  E: the energy per site: MPSKit's energy per unit cell (the growth of the two-site eigenvalue over the sweep, the
     obj of its log) / N_sites. Nothing for the first sweep, where MPSKit compares the eigenvalue with the energy of
     the initial state, a meaningless number (e.g. -5.95 instead of -7.70 per unit cell for YC7).
  dE_rel: |E - E of the previous sweep| / |E|
  err: MPSKit's error, the change of the bond 0 center matrix over the second half of the sweep (δ of the last one)
  trunc_max, trunc_mean: the largest and mean discarded weight of the 2 N_sites two-site updates of the sweep
  time (s)
"""
function idmrg2_logged(ψ, H, alg::IDMRG2, N_sites::Int)
    recorder = alg.trscheme::RecordedTruncation
    envs = environments(ψ, H)
    ψ = copy(ψ)
    ϵ = MPSKit.calc_galerkin(ψ, H, ψ, envs)
    E = zero(MPSKit.TensorOperations.promote_contract(scalartype(ψ), scalartype(H))) +
        expectation_value(ψ, H, envs)
    timeroutput = MPSKit.TimerOutput("IDMRG2")
    MPSKit.disable_timer!(timeroutput)
    it = MPSKit.IterativeSolver(alg, MPSKit.IDMRGState(ψ, H, envs, 0, ϵ, E, timeroutput))
    sweeps = NamedTuple[]
    E_prev = nothing
    empty!(recorder.errors)
    t = time()
    for (_, _, ϵ, ΔE) in it
        n = it.state.iter
        E_n = n == 1 ? nothing : real(ΔE) / N_sites
        trunc_max, trunc_mean = take_discarded_weights!(recorder)
        t_n = time() - t
        push!(sweeps, (sweep=n, E=E_n, dE_rel=relative_change(E_n, E_prev), err=ϵ, trunc_max=trunc_max,
                       trunc_mean=trunc_mean, time=t_n))
        if alg.verbosity >= 3
            @printf("IDMRG2 sweep %d: E/N = %s, ΔE/|E| = %s, err = %.3e, discarded weight max %s mean %s, %.1f min\n",
                    n, isnothing(E_n) ? "-" : @sprintf("%.12f", E_n), fmt(sweeps[end].dE_rel), ϵ, fmt(trunc_max),
                    fmt(trunc_mean), t_n / 60)
            flush(stdout)
        end
        E_prev = E_n
        t = time()
        (ϵ <= alg.tol || n >= alg.maxiter) && break
    end
    alg_gauge = MPSKit.updatetol(alg.alg_gauge, it.state.iter, it.state.ϵ)
    ψ′ = InfiniteMPS(it.state.mps.AR; alg_gauge.tol, alg_gauge.maxiter)
    envs = MPSKit.recalculate!(it.state.envs, ψ′, it.state.operator, ψ′)
    return ψ′, envs, it.state.ϵ, sweeps
end

"""
the finalize callback of DMRG2 (called after every sweep) that logs the sweep, as idmrg2_logged, into sweeps: E (the
energy per site, the obj of MPSKit's log / N_sites), dE_rel, trunc_max, trunc_mean (of the 2 N_sites - 3 two-site
updates), time; MPSKit's error isn't passed to it (it's in MPSKit's log)
"""
function dmrg2_sweep_logger(recorder::RecordedTruncation, N_sites::Int, sweeps, verbosity)
    t = Ref(time())
    return function (iter, ψ, H, envs)
        E = real(expectation_value(ψ, H, envs)) / N_sites
        E_prev = isempty(sweeps) ? nothing : sweeps[end].E
        trunc_max, trunc_mean = take_discarded_weights!(recorder)
        t_n = time() - t[]
        push!(sweeps, (sweep=iter, E=E, dE_rel=relative_change(E, E_prev), trunc_max=trunc_max,
                       trunc_mean=trunc_mean, time=t_n))
        if verbosity >= 3
            @printf("DMRG2 sweep %d: E/N = %.12f, ΔE/|E| = %s, discarded weight max %s mean %s, %.1f min\n",
                    iter, E, fmt(sweeps[end].dE_rel), fmt(trunc_max), fmt(trunc_mean), t_n / 60)
            flush(stdout)
        end
        t[] = time()
        return ψ, envs
    end
end

# ---------------------------------------------------------------------------------------------------------------- #
# DMRG drivers

"""
Finite DMRG2 with an increasing list of bond dimensions D_list (U(1) equivalent, see truncation); returns ψ and a
log of (D, E per site, ...) per stage. sweeps_per_D: the maximum number of sweeps of every stage, or one per D in
D_list. log: the stages of an earlier run to append to (when resuming); on_stage(ψ, log) is called after every stage
(checkpoints).
"""
function run_finite_dmrg(geom::Geometry, J2::Real; D_list=[50, 100, 200], svd_min=1e-7, sweeps_per_D=4,
                         tol=1e-9, ψ0=nothing, verbosity=1, log=[], on_stage=nothing)
    H = j1j2_hamiltonian(geom, J2)
    ψ = isnothing(ψ0) ? initial_mps(geom) : ψ0
    for (D, sweeps) in zip(D_list, per_stage(sweeps_per_D, D_list))
        recorder = RecordedTruncation(truncation(D, svd_min))
        sweep_log = NamedTuple[]
        alg = DMRG2(; trscheme=recorder, maxiter=sweeps, tol=tol, verbosity=verbosity,
                    finalize=dmrg2_sweep_logger(recorder, geom.N_sites, sweep_log, verbosity))
        stats = @timed ψ, envs, δ = find_groundstate(ψ, H, alg)
        t, t_gc = stats.time, stats.gctime  # t_gc: the garbage collection's part of t
        E = real(expectation_value(ψ, H, envs)) / geom.N_sites
        Dmult, Du1 = bond_dimensions(ψ)
        mem = maxrss_MB()
        @printf("D = %d: E/N = %.12f, max bond: %d multiplets (%d U(1) states), δ = %.2e, discarded weight %s, %.0f s (GC %.0f s), max RSS %.0f MB\n",
                D, E, maximum(Dmult), maximum(Du1), δ, fmt(sweep_log[end].trunc_max), t, t_gc, mem)
        flush(stdout)
        push!(log, (D=D, iters=sweeps, E=E, Dmult=maximum(Dmult), DU1=maximum(Du1), delta=δ,
                    trunc_max=sweep_log[end].trunc_max, time=t, gc_time=t_gc, maxrss_MB=mem, sweeps=sweep_log))
        isnothing(on_stage) || on_stage(ψ, log)
    end
    return ψ, log
end

"""
Infinite DMRG2 (IDMRG2), then optionally VUMPS at fixed bond dimension, with an increasing list of bond dimensions
D_list (U(1) equivalent, see truncation). iters_per_D: the maximum number of IDMRG2 iterations of every stage, or one
per D in D_list. sector: see initial_mps. log, on_stage: see run_finite_dmrg.
"""
function run_infinite_dmrg(geom::Geometry, J2::Real; D_list=[50, 100, 200], svd_min=1e-7, iters_per_D=10,
                           tol=1e-8, sector::Int=0, ψ0=nothing, vumps=false, verbosity=1, log=[],
                           on_stage=nothing)
    H = j1j2_hamiltonian(geom, J2)
    ψ = isnothing(ψ0) ? initial_mps(geom; sector=sector) : ψ0
    for (D, iters) in zip(D_list, per_stage(iters_per_D, D_list))
        alg = IDMRG2(; trscheme=RecordedTruncation(truncation(D, svd_min)), maxiter=iters, tol=tol,
                     verbosity=verbosity)
        local sweep_log
        stats = @timed begin
            ψ, envs, δ, sweep_log = idmrg2_logged(ψ, H, alg, geom.N_sites)
            if vumps
                ψ, envs, δ = find_groundstate(ψ, H, VUMPS(; maxiter=50, tol=tol, verbosity=verbosity))
            end
        end
        t, t_gc = stats.time, stats.gctime
        # idmrg2_logged solved envs for its final ψ; those of VUMPS are only up to its looser tolerance
        E = vumps ? energy_per_site_mpo(ψ, H, geom) : energy_per_site_mpo(ψ, H, geom, envs)
        Dmult, Du1 = bond_dimensions(ψ)
        ξ = correlation_lengths(ψ)
        mem = maxrss_MB()
        @printf("D = %d: E/N = %.12f, max bond: %d multiplets (%d U(1) states), ξ(S=0) = %.3f, ξ(S=1) = %.3f sites, δ = %.2e, discarded weight %s, %.0f s (GC %.0f s), max RSS %.0f MB\n",
                D, E, maximum(Dmult), maximum(Du1), ξ.S0, ξ.S1, δ, fmt(sweep_log[end].trunc_max), t, t_gc, mem)
        flush(stdout)
        push!(log, (D=D, iters=iters, E=E, Dmult=maximum(Dmult), DU1=maximum(Du1), xi_S0=ξ.S0, xi_S1=ξ.S1, delta=δ,
                    trunc_max=sweep_log[end].trunc_max, time=t, gc_time=t_gc, maxrss_MB=mem, sweeps=sweep_log))
        isnothing(on_stage) || on_stage(ψ, log)
    end
    return ψ, log
end

"the number of sweeps of each stage of D_list: n for every stage, or a list of one per stage"
function per_stage(n, D_list)
    n isa Integer && return fill(n, length(D_list))
    @assert length(n) == length(D_list) "$(length(n)) sweep numbers $n for the $(length(D_list)) stages D = $D_list"
    return collect(n)
end

"peak resident memory of the process so far, MB"
maxrss_MB() = Sys.maxrss() / 2^20

"""
truncation to a bond dimension of at most D U(1) equivalent states (TensorKit's truncrank weighs each multiplet by its
dimension 2j+1, so D is comparable to tenpy's chi_max) and Schmidt values above svd_min (tenpy's svd_min)
"""
truncation(D, svd_min) = truncrank(D) & trunctol(; atol=svd_min)

# ---------------------------------------------------------------------------------------------------------------- #
# precompilation: small finite and infinite runs as run_su2_dmrg.jl does them, so that the methods of the SU(2)
# tensors are compiled once into the package cache (the ~minutes of compilation of every julia process before);
# with both MPSKit schedulers (serial: 1 julia thread, dynamic: several)

@setup_workload begin
    geometries = joinpath(@__DIR__, "..", "geometries")
    @compile_workload begin
        Logging.with_logger(Logging.NullLogger()) do
            redirect_stdout(devnull) do
                for scheduler in (:serial, :dynamic)
                    MPSKit.Defaults.set_scheduler!(scheduler)
                    # verbosity 3: the log of every sweep, as run_su2_dmrg.jl
                    for (name, run) in (("triangular_YC_finite_Lx3_Ly4.json",
                                         geom -> run_finite_dmrg(geom, 0.125; D_list=[16, 32], sweeps_per_D=2,
                                                                 verbosity=3)),
                                        ("triangular_YC_infinite_Lx2_Ly4.json",
                                         geom -> run_infinite_dmrg(geom, 0.125; D_list=[16, 32], iters_per_D=2,
                                                                   verbosity=3)))
                        geom = load_geometry(joinpath(geometries, name))
                        ψ, _ = run(geom)
                        energy_per_site(ψ, geom, 0.125)
                        spin_correlations(ψ, geom.N_sites_correlations)
                        if ψ isa InfiniteMPS
                            mps_sector(ψ)
                            entanglement_spectrum(ψ)
                        end
                        path = tempname() * ".jld2"  # the checkpoints of run_su2_dmrg.jl
                        jldsave(path; psi=ψ)
                        JLD2.load(path, "psi")
                        rm(path)
                    end
                end
                MPSKit.Defaults.set_scheduler!()
            end
        end
    end
end

end # module
