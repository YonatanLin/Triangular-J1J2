# SU(2) symmetric DMRG of the J1-J2 model (Kagome / triangular, from the geometry file of export_geometry.py), from
# the command line:
#
#   julia --project=<SU2DMRG dir> run_su2_dmrg.jl <geometry.json> <J2> <out_dir> [options]
#
# The nematicity J1_e2 (the NN coupling around the YC cylinder) is in the geometry file, as the couplings of its NN bonds
# (export_geometry.py --J1_e2).
#
# options:
#   --D 500,1000,2000     bond dimensions (U(1) equivalent states, as tenpy's chi_max), one DMRG stage each
#   --svd_min 1e-7        Schmidt value cutoff
#   --iters 10            maximum (i)DMRG sweeps per stage: one number for all, or one per D (e.g. 6,4,2)
#   --tol 1e-8            convergence tolerance
#   --sector 0            infinite only: 0 / 1 for integer / half integer spins on the bond left of site 1
#   --vumps               infinite only: VUMPS after every IDMRG2 stage
#   --init <psi.jld2>     initial state from an earlier run (its psi.jld2)
#   --blas_threads n      BLAS threads (default: the julia threads, julia -t n)
#   --block_threads       loop over the SU(2) blocks of each tensor with the julia threads (TensorKit blockscheduler)
#   --fresh               start over even if out_dir has a checkpoint
#   --no_corr             skip the spin correlations at the end
#   --no_u1               skip the U(1) export at the end
#   --verbosity 3         3 logs every sweep (energy, its relative change, discarded weight, MPSKit's error and time:
#                         SU2DMRG's line, and MPSKit's for finite), 2 the converged stages, 1 warnings
#
# writes to out_dir: psi.jld2 (the MPS), results.json (energies per stage, bond dimensions, nn / nnn bond energies
# <S_i.S_j>, entanglement spectrum per SU(2) sector at bond 0 (left of site 1), sector, correlation lengths, J1_e2).
# Both are written after every stage (results.json with "status": "running"), and a rerun with the same out_dir continues
# from the last finished stage, skipping the leading D values already done; it stops with an error if the checkpoint is
# of another model (J2, bonds or their couplings), unless --fresh. After the last stage psi.jld2 is final, and
# results.json is written once more ("status": "done") after the correlations, with the bond energies read from them.
# At the end also spin_corr_x.csv: <S_i.S_j> of all pairs of the first N_sites_correlations sites of the geometry (the
# whole lattice for finite, a window of the iMPS for infinite), in the format of the tenpy runs (np.loadtxt), from
# which correlations_output.py makes their other correlation outputs and figures. Then the state as a U(1) (S^z
# conserving) MPS in out_dir/u1 (export_u1.jl: u1_mps.json, u1_mps.bin), which ../SU2StateToTenpy.py loads as a tenpy
# MPS.

# SU2DMRG (src/SU2DMRG.jl): the package where the environment has it (--project=. here, precompiled), else its source
# (cluster_env on the cluster: nothing is compiled into the cluster's depot, which isn't writable; julia compiles it in
# the run, a few minutes)
if isnothing(Base.find_package("SU2DMRG"))
    include(joinpath(@__DIR__, "src", "SU2DMRG.jl"))
    using .SU2DMRG
else
    using SU2DMRG
end
using MPSKit, TensorKit
using JLD2, JSON3
using LinearAlgebra: BLAS
# MKL instead of OpenBLAS where the environment has it (cluster_env); SU2DMRG_BLAS=openblas keeps OpenBLAS
if !isnothing(Base.find_package("MKL")) && get(ENV, "SU2DMRG_BLAS", "") != "openblas"
    using MKL
end
using Printf
using Logging: ConsoleLogger, global_logger
isdefined(Main, :export_u1) || include(joinpath(@__DIR__, "export_u1.jl"))

function parse_args(args)
    @assert length(args) >= 3 "usage: run_su2_dmrg.jl <geometry.json> <J2> <out_dir> [options]"
    opts = Dict{String,Any}("geometry" => args[1], "J2" => parse(Float64, args[2]), "out_dir" => args[3],
                            "D" => [500, 1000, 2000], "svd_min" => 1e-7, "iters" => 10, "tol" => 1e-8,
                            "sector" => 0, "vumps" => false, "init" => nothing,
                            "blas_threads" => Threads.nthreads(), "block_threads" => false, "fresh" => false,
                            "no_corr" => false, "no_u1" => false, "verbosity" => 3)
    i = 4
    while i <= length(args)
        key = lstrip(args[i], '-')
        if key in ("vumps", "block_threads", "fresh", "no_corr", "no_u1")
            opts[key] = true
            i += 1
            continue
        end
        val = args[i+1]
        opts[key] = key in ("D", "iters") ? parse.(Int, split(val, ",")) :
                    key in ("svd_min", "tol") ? parse(Float64, val) :
                    key in ("sector", "blas_threads", "verbosity") ? parse(Int, val) :
                    key == "init" ? val : error("unknown option $(args[i])")
        i += 2
    end
    opts["iters"] isa Integer && (opts["iters"] = [opts["iters"]])
    length(opts["iters"]) == 1 && (opts["iters"] = fill(only(opts["iters"]), length(opts["D"])))
    @assert length(opts["iters"]) == length(opts["D"]) "--iters $(opts["iters"]): one number, or one per D $(opts["D"])"
    return opts
end

"entanglement spectrum at bond 0: {\"2j\": [Schmidt values]}"
function schmidt_spectrum(ψ)
    spec = entanglement_spectrum(ψ)
    return Dict(string(Int(2 * c.j)) => collect(real.(v)) for (c, v) in pairs(spec))
end

"""
writes data to path through a temporary file, so a job killed while writing leaves the previous checkpoint. A path
that is a symlink (psi.jld2 moved away by JobUtilities/move_su2_heavy_files.py) is written where it points, and stays
a symlink.
"""
function write_atomic(write_to, path)
    islink(path) && (path = realpath(path))  # an error if the link is broken, rather than a new file in its place
    tmp = path * ".tmp"
    write_to(tmp)
    mv(tmp, path; force=true)
end

function save_psi(ψ, out_dir)
    write_atomic(tmp -> jldsave(tmp; psi=ψ), joinpath(out_dir, "psi.jld2"))
end

"the matrix as np.savetxt writes it (np.loadtxt reads it)"
function save_matrix(M, path)
    write_atomic(path) do tmp
        open(tmp, "w") do f
            for i in axes(M, 1)
                println(f, join((@sprintf("%.18e", x) for x in M[i, :]), " "))
            end
        end
    end
end

function save_results(results, out_dir)
    write_atomic(tmp -> open(f -> JSON3.pretty(f, results), tmp, "w"), joinpath(out_dir, "results.json"))
end

"the Hamiltonian of a run, for results.json: J2 and the bonds [i, j, w] (0-based; w: the coupling over J1 or J2)"
function model_record(geom, J2)
    bonds(bs) = [[i - 1, j - 1, w] for (i, j, w) in bs]
    return Dict{String,Any}("bc_MPS" => geom.bc_MPS, "N_sites" => geom.N_sites, "J2" => J2,
                            "bonds_nn" => bonds(geom.bonds_nn), "bonds_nnn" => bonds(geom.bonds_nnn))
end

"""
what differs between the model of a checkpoint with these results (its results.json) and that of geom, J2: a list of
descriptions, empty if they are the same. Results without "model" (runs before it was added) are compared by what they
have; those runs had only the isotropic J1, so NN couplings other than 1 count as a difference.
"""
function model_differences(results, geom, J2)
    differences = String[]
    compare(name, old, new) = old == new || push!(differences, "$name = $old in the checkpoint, $new now")
    same_J(a, b) = isapprox(a, b; atol=1e-10)
    old_J2 = haskey(results, :model) ? results.model.J2 : results.options.J2
    same_J(old_J2, J2) || compare("J2", old_J2, J2)
    if haskey(results, :model)
        old = results.model
        compare("bc_MPS", old.bc_MPS, geom.bc_MPS)
        compare("N_sites", old.N_sites, geom.N_sites)
        for (name, old_bonds, bonds) in (("nn", old.bonds_nn, geom.bonds_nn), ("nnn", old.bonds_nnn, geom.bonds_nnn))
            old_w = Dict((Int(b[1]), Int(b[2])) => Float64(b[3]) for b in old_bonds)
            new_w = Dict((i - 1, j - 1) => w for (i, j, w) in bonds)
            if keys(old_w) != keys(new_w)
                push!(differences, "other $name bonds")
                continue
            end
            changed = sort([b for b in keys(new_w) if !same_J(old_w[b], new_w[b])])
            isempty(changed) && continue
            b = changed[1]
            push!(differences, "other couplings on $(length(changed)) $name bonds (e.g. $b: $(old_w[b]) in the " *
                               "checkpoint, $(new_w[b]) now)")
        end
    else
        haskey(results, :lattice) && compare("lattice", results.lattice, geom.lattice)
        haskey(results, :geometry_bc_MPS) && compare("bc_MPS", results.geometry_bc_MPS, geom.bc_MPS)
        for (key, name, bonds) in ((:bonds_nn, "nn", geom.bonds_nn), (:bonds_nnn, "nnn", geom.bonds_nnn))
            haskey(results, key) || continue  # only in the results of finished runs
            Set((b[1], b[2]) for b in results[key]) == Set((i - 1, j - 1) for (i, j, _) in bonds) ||
                push!(differences, "other $name bonds")
        end
        all(same_J(w, 1) for (_, _, w) in geom.bonds_nn) ||
            push!(differences, "NN couplings other than 1 now, and the checkpoint is from before they were recorded")
    end
    return differences
end

"""
the checkpoint in out_dir, if its stages are the leading stages of D_list: (ψ, stages); else (nothing, []). An error if
it is of another model than geom, J2 (model_differences), whatever its stages: nothing is continued or overwritten.
"""
function load_checkpoint(out_dir, D_list, geom, J2)
    psi_path, results_path = joinpath(out_dir, "psi.jld2"), joinpath(out_dir, "results.json")
    # not a fresh start over a checkpoint whose heavy files went missing
    islink(psi_path) && !isfile(psi_path) && error("$psi_path: a broken symlink (to $(readlink(psi_path)))")
    (isfile(psi_path) && isfile(results_path)) || return nothing, Any[]
    results = JSON3.read(read(results_path, String))
    differences = model_differences(results, geom, J2)
    isempty(differences) ||
        error("the checkpoint in $out_dir is of another model: $(join(differences, "; ")). Use another output " *
              "directory, or --fresh to start over and overwrite it (--init starts from the state of another model)")
    stages = Any[Dict{String,Any}(string(k) => v for (k, v) in pairs(stage)) for stage in results.stages]
    done_D = [stage["D"] for stage in stages]
    if isempty(stages) || length(done_D) > length(D_list) || done_D != D_list[1:length(done_D)]
        println("checkpoint in $out_dir has stages D = $done_D, not leading stages of D = $D_list: ignored")
        return nothing, Any[]
    end
    ψ = JLD2.load(psi_path, "psi")
    length(ψ) == geom.N_sites || error("$psi_path has $(length(ψ)) sites, the geometry $(geom.N_sites)")
    println("continuing from the checkpoint in $out_dir after stages D = $done_D")
    return ψ, stages
end

"a value of a stage of the log: a NamedTuple, or a Dict if it was read from results.json"
stage_value(stage, key::Symbol) = stage isa AbstractDict ? stage[string(key)] : stage[key]

"the nematicity J1_e2 of a geometry file (left out there for the isotropic model); only for the output, H has the bonds"
geometry_J1_e2(path) = Float64(get(JSON3.read(read(path, String)), :J1_e2, 1.0))

function main(args)
    opts = parse_args(args)
    geom = load_geometry(opts["geometry"])
    J1_e2 = geometry_J1_e2(opts["geometry"])
    J2 = opts["J2"]
    out_dir = opts["out_dir"]
    mkpath(out_dir)
    BLAS.set_num_threads(opts["blas_threads"])
    global_logger(ConsoleLogger(stdout))  # MPSKit's log of the sweeps into the run's output, with the stages
    println("$(geom.lattice) J1-J2 SU(2) DMRG: $(geom.bc_MPS), Lx = $(geom.Lx), Ly = $(geom.Ly), $(geom.N_sites) sites, ",
            "J2 = $J2, ", J1_e2 == 1 ? "" : "J1_e2 = $J1_e2, ", "D = $(opts["D"])")
    blas_libs = join(unique(basename(lib.libname) for lib in BLAS.get_config().loaded_libs), ", ")
    gc_threads = isdefined(Threads, :ngcthreads) ? Threads.ngcthreads() : "?"
    println("julia threads: $(Threads.nthreads()), GC threads: $gc_threads, ",
            "BLAS threads: $(BLAS.get_num_threads()) ($blas_libs), block threads: $(opts["block_threads"])")
    flush(stdout)

    ψ0, stages = opts["fresh"] ? (nothing, Any[]) : load_checkpoint(out_dir, opts["D"], geom, J2)
    if isnothing(ψ0) && !isnothing(opts["init"])
        println("initial state: $(abspath(opts["init"]))")
        flush(stdout)
        ψ0 = JLD2.load(opts["init"], "psi")
    end
    D_todo, iters_todo = opts["D"][length(stages)+1:end], opts["iters"][length(stages)+1:end]
    infinite = geom.bc_MPS == "infinite"
    base_results() = Dict{String,Any}("options" => opts, "lattice" => geom.lattice, "geometry_bc_MPS" => geom.bc_MPS,
                                      "model" => model_record(geom, J2), "J1_e2" => J1_e2)

    function checkpoint(ψ, log)
        save_psi(ψ, out_dir)
        results = base_results()
        results["status"] = "running"
        results["stages"] = log
        results["E_per_site"] = stage_value(log[end], :E)
        if infinite
            results["entanglement_spectrum_bond0"] = schmidt_spectrum(ψ)
            results["sector"] = mps_sector(ψ)
        end
        save_results(results, out_dir)
    end

    run() = if !infinite
        run_finite_dmrg(geom, J2; D_list=D_todo, svd_min=opts["svd_min"], sweeps_per_D=iters_todo,
                        tol=opts["tol"], verbosity=opts["verbosity"], ψ0=ψ0, log=stages, on_stage=checkpoint)
    else
        run_infinite_dmrg(geom, J2; D_list=D_todo, svd_min=opts["svd_min"], iters_per_D=iters_todo,
                          tol=opts["tol"], verbosity=opts["verbosity"], sector=opts["sector"], ψ0=ψ0,
                          vumps=opts["vumps"], log=stages, on_stage=checkpoint)
    end
    ψ, log = opts["block_threads"] ? TensorKit.with_blockscheduler(run) : run()

    # psi.jld2 already has this ψ, from the checkpoint of the last stage (of this run, or of the one it continues)
    C = nothing
    if !opts["no_corr"]
        N_corr = geom.N_sites_correlations
        t = @elapsed C = spin_correlations(ψ, N_corr)
        save_matrix(C, joinpath(out_dir, "spin_corr_x.csv"))
        @printf("spin correlations of %d sites: %.0f s\n", N_corr, t)
        flush(stdout)
    end

    E, e_nn, e_nnn = energy_per_site(ψ, geom, J2; C=C)  # the bonds from C
    results = base_results()
    merge!(results, Dict("status" => "done", "E_per_site" => E, "stages" => log,
                         "bonds_nn" => [[i - 1, j - 1] for (i, j, _) in geom.bonds_nn], "SS_nn" => e_nn,
                         "bonds_nnn" => [[i - 1, j - 1] for (i, j, _) in geom.bonds_nnn], "SS_nnn" => e_nnn,
                         "entanglement_spectrum_bond0" => infinite ? schmidt_spectrum(ψ) : nothing,
                         "sector" => infinite ? mps_sector(ψ) : nothing,
                         "correlation_lengths_sites" => infinite ? (S0=stage_value(log[end], :xi_S0),
                                                                    S1=stage_value(log[end], :xi_S1)) : nothing))
    save_results(results, out_dir)
    println("E per site: $E")
    flush(stdout)

    if !opts["no_u1"]
        u1_dir = joinpath(out_dir, "u1")
        t = @elapsed index = export_u1(ψ, u1_dir)
        @printf("U(1) export to %s: bond dimensions up to %d, gauge error %.1e, %.0f s\n", u1_dir,
                maximum(index["bond_dimensions"]), index["gauge_error"], t)
        flush(stdout)
    end
end

# run from the command line (the tests include this file and call main themselves)
if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
