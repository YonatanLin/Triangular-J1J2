# A finite or infinite SU(2) DMRG state as a U(1) (S^z conserving) MPS, for tenpy (SU2StateToTenpy.py, e.g. overlaps
# with the Gutzwiller projected states):
#
#   julia --project=<SU2DMRG dir> export_u1.jl <psi.jld2> <out_dir> [<psi.jld2> <out_dir> ...]
#
# Each SU(2) tensor is expanded with its Clebsch-Gordan coefficients (TensorKit's convert(Array, t)): a multiplet of
# spin j on a bond becomes its 2j+1 states of S^z = j, ..., -j, so the bond dimension is the D of the run (the U(1)
# equivalent number of states). The tensors are taken in the Schmidt gauge, right canonical as tenpy's 'B' form
# (B[i] = Vh[i-1] AR[i] Vh[i]', with the SVD C[i] = U[i] S[i] Vh[i] of MPSKit's bond tensors; for an iMPS bond 0, left
# of site 1, is bond N). The 2S^z charge of each bond state is 2m of its multiplet state; the bond states are sorted
# by charge, and only the nonzero blocks (charges qR = qL + 2s of the physical state s) are written:
#   out_dir/u1_mps.bin    the blocks and the Schmidt values (column major), one after another
#   out_dir/u1_mps.json   their offsets and shapes, and the charges of each bond (block_charges, block_sizes)
# The physical states of the blocks are given by their 2S^z ("p": 1 up, -1 down). A finite state must have total
# spin 0 (spin 0 edges, as the runs of SU2DMRG); the bond between the unit cells of an iMPS has even charges in sector
# 0, odd charges in sector 1 (half integer spins).

using MPSKit, TensorKit, JLD2, JSON3
using LinearAlgebra: diag, norm

const TWO_SZ = (1, -1)  # the physical states of the dense spin 1/2 index: m = j, ..., -j (TensorKit's fusiontensor)

"""
the 2S^z of the states of the SU(2) space V in the dense arrays of convert(Array, t): the sectors in their order (axes
(V, c)), each the copies of m = j, ..., -j of its multiplet (the Clebsch-Gordan index fastest, TensorKit's _kron)
"""
function dense_two_sz(V)
    @assert !isdual(V) "a dual space"
    q = zeros(Int, dim(V))
    for c in sectors(V)
        two_j = Int(2 * c.j)
        q[axes(V, c)] = repeat(two_j:-2:-two_j, dim(V, c))
    end
    return q
end

"contiguous ranges of equal values of the sorted vector q: [(value, range)]"
function charge_blocks(q)
    starts = [1; findall(diff(q) .!= 0) .+ 1]
    stops = [starts[2:end] .- 1; length(q)]
    return [(q[a], a:b) for (a, b) in zip(starts, stops)]
end

"(S, Vh) of the SVD of the bond tensor C[i] (the bond right of site i)"
function bond_svd(ψ, i)
    _, S, Vh = svd_compact(ψ.C[i])
    return S, Vh
end

function export_u1(ψ::Union{FiniteMPS,InfiniteMPS}, out_dir)
    N = length(ψ)
    infinite = ψ isa InfiniteMPS
    if !infinite
        edges = dim.((space(ψ.C[0], 1), space(ψ.C[N], 1)))
        @assert edges == (1, 1) "edges of dimensions $edges: not a state of total spin 0"
    end
    T = scalartype(ψ.AR[1])
    @assert T in (Float64, ComplexF64) "scalar type $T"
    mkpath(out_dir)
    rm(joinpath(out_dir, "u1_mps.json"); force=true)  # written last: an export killed midway leaves none

    bonds = Vector{Any}(undef, N + 1)
    sites = Vector{Any}(undef, N)
    open(joinpath(out_dir, "u1_mps.bin"), "w") do io
        function write_array(x)
            offset = position(io)
            write(io, x)
            return offset
        end
        "the bond i in the order of its charges: (charges, permutation of the dense states)"
        function write_bond(i, S, Vh)
            q = dense_two_sz(codomain(Vh)[1])
            perm = sortperm(q)
            s = diag(convert(Array, S))[perm]
            bonds[i+1] = Dict("block_charges" => [c for (c, _) in charge_blocks(q[perm])],
                              "block_sizes" => [length(r) for (_, r) in charge_blocks(q[perm])],
                              "S_offset" => write_array(Float64.(s ./ norm(s))))
            return q[perm], perm
        end

        S0, Vh0 = bond_svd(ψ, 0)
        bond0 = (Vh0, write_bond(0, S0, Vh0)...)
        Vhl, qL, permL = bond0
        for i in 1:N
            if infinite && i == N
                Vhr, qR, permR = bond0
                bonds[N+1] = bonds[1]
            else
                S, Vh = bond_svd(ψ, i)
                Vhr, qR, permR = Vh, write_bond(i, S, Vh)...
            end
            Vr = Vhr'
            AR = ψ.AR[i]
            @tensor B[-1 -2; -3] := Vhl[-1; 1] * AR[1 -2; 2] * Vr[2; -3]
            A = convert(Array, B)[permL, :, permR]  # (left, physical, right), the bonds sorted by charge
            @assert size(A, 2) == 2 "physical dimension $(size(A, 2))"

            right_blocks = Dict(c => (br, rr) for (br, (c, rr)) in enumerate(charge_blocks(qR)))
            blocks = Any[]
            norm2 = 0.0
            for (s, two_sz) in enumerate(TWO_SZ), (bl, (c, rl)) in enumerate(charge_blocks(qL))
                haskey(right_blocks, c + two_sz) || continue
                br, rr = right_blocks[c+two_sz]
                block = A[rl, s, rr]
                norm2 += sum(abs2, block)
                push!(blocks, Dict("p" => two_sz, "l" => bl - 1, "r" => br - 1, "shape" => collect(size(block)),
                                   "offset" => write_array(block)))
            end
            # all the weight in the blocks qR = qL + 2s: checks the charges
            @assert isapprox(norm2, sum(abs2, A); rtol=1e-12) "site $i: entries outside the U(1) blocks"
            sites[i] = Dict("blocks" => blocks)
            Vhl, qL, permL = Vhr, qR, permR
        end
    end
    # the export uses AR and C only; MPSKit's iMPS satisfy AL[i] C[i] = C[i-1] AR[i] up to its gauge tolerance
    gauge_error = maximum(1:N) do i
        AL, C, Cl, AR = ψ.AL[i], ψ.C[i], ψ.C[i-1], ψ.AR[i]
        @tensor X[-1 -2; -3] := AL[-1 -2; 1] * C[1; -3] - Cl[-1; 1] * AR[1 -2; -3]
        return norm(X)
    end
    index = Dict("N_sites" => N, "bc" => infinite ? "infinite" : "finite", "gauge_error" => gauge_error,
                 "dtype" => T == Float64 ? "float64" : "complex128", "charges" => "2*Sz",
                 "bond_dimensions" => [sum(b["block_sizes"]) for b in bonds], "bonds" => bonds, "sites" => sites)
    open(f -> JSON3.write(f, index), joinpath(out_dir, "u1_mps.json"), "w")
    return index
end

function main_export(args)
    @assert !isempty(args) && iseven(length(args)) "usage: export_u1.jl <psi.jld2> <out_dir> [...]"
    for (psi_path, out_dir) in Iterators.partition(args, 2)
        ψ = JLD2.load(psi_path, "psi")
        t = @elapsed index = export_u1(ψ, out_dir)
        println("$psi_path: $(index["bc"]), $(index["N_sites"]) sites, bond dimensions up to ",
                "$(maximum(index["bond_dimensions"])), gauge error $(index["gauge_error"]) -> $out_dir ",
                "($(round(t; digits=1)) s)")
        flush(stdout)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main_export(ARGS)
end
