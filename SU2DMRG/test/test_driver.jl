# the command line driver run_su2_dmrg.jl: outputs, checkpoints after every stage, resuming, --fresh, --init; and a
# nematic run against the U(1) DMRG, run by tenpy_nematic_reference.py with the python of the tenpy runs (ENV PYTHON, or
# python)
include(joinpath(@__DIR__, "common.jl"))
isdefined(Main, :load_checkpoint) || include(joinpath(@__DIR__, "..", "run_su2_dmrg.jl"))
using JLD2, JSON3

read_results(dir) = JSON3.read(read(joinpath(dir, "results.json"), String))
stage_Ds(r) = [s.D for s in r.stages]
"""
starts tenpy_nematic_reference.py (the U(1) DMRG) in run_dir, in the background: a function that waits for it and returns
its reference.json
"""
function start_tenpy_reference(run_dir)
    mkpath(run_dir)
    script, log = joinpath(@__DIR__, "tenpy_nematic_reference.py"), joinpath(run_dir, "stderr.log")
    process = run(pipeline(`$(get(ENV, "PYTHON", "python")) $script $run_dir`; stdout=joinpath(run_dir, "stdout.log"),
                           stderr=log); wait=false)
    atexit(() -> process_running(process) && kill(process))
    return function ()
        wait(process)
        success(process) || error("tenpy_nematic_reference.py failed:\n$(read(log, String))")
        return JSON3.read(read(joinpath(run_dir, "reference.json"), String))
    end
end

"the matrix of a file np.savetxt writes"
read_matrix(path) = permutedims(reduce(hcat, [parse.(Float64, split(line)) for line in readlines(path)]))
Random.seed!(20261128)  # the random initial states

@testset "driver options" begin
    opts = parse_args(["g.json", "-0.02", "out", "--D", "100,200", "--iters", "3", "--sector", "1", "--vumps",
                       "--svd_min", "1e-9", "--block_threads"])
    @test opts["D"] == [100, 200] && opts["iters"] == [3, 3] && opts["sector"] == 1 && opts["svd_min"] == 1e-9
    @test opts["vumps"] && opts["block_threads"] && !opts["fresh"] && opts["J2"] == -0.02
    @test_throws ErrorException parse_args(["g.json", "0", "out", "--bogus", "1"])
    # sweeps per D: one number for all, or one per D (in any order of the options); 10 by default
    @test parse_args(["g.json", "0", "out", "--iters", "4,3,2", "--D", "10,20,30"])["iters"] == [4, 3, 2]
    @test parse_args(["g.json", "0", "out", "--D", "10,20"])["iters"] == [10, 10]
    @test parse_args(["g.json", "0", "out"])["verbosity"] == 3  # the time of every sweep
    @test parse_args(["g.json", "0", "out", "--verbosity", "1"])["verbosity"] == 1
    @test_throws AssertionError parse_args(["g.json", "0", "out", "--D", "10,20", "--iters", "4,3,2"])
end

@testset "driver: finite run, checkpoints and resume" begin
    finite = geometry_path("kagome_finite_Lx2_Ly2.json")
    mktempdir() do dir
        out = joinpath(dir, "finite")
        main([finite, "0.1", out, "--D", "16,32", "--iters", "2"])
        r1 = read_results(out)
        @test r1.status == "done"
        @test stage_Ds(r1) == [16, 32]
        @test length(r1.SS_nn) == length(r1.bonds_nn) == 20 && length(r1.SS_nnn) == length(r1.bonds_nnn) == 16
        @test r1.E_per_site ≈ r1.stages[end].E atol = 1e-8  # from the bonds and from the MPO
        @test JLD2.load(joinpath(out, "psi.jld2"), "psi") isa FiniteMPS
        @test !any(endswith(".tmp"), readdir(out))
        C = read_matrix(joinpath(out, "spin_corr_x.csv"))
        @test size(C) == (12, 12) && all(diag(C) .== 3 / 4)
        @test [C[i + 1, j + 1] for (i, j) in r1.bonds_nn] ≈ r1.SS_nn atol = 1e-10
        # the U(1) export of the final state (its checks: ../../test_su2_state_to_tenpy.py)
        u1 = JSON3.read(read(joinpath(out, "u1", "u1_mps.json"), String))
        @test u1.bc == "finite" && u1.N_sites == 12 && isfile(joinpath(out, "u1", "u1_mps.bin"))
        @test u1.bond_dimensions[1] == u1.bond_dimensions[end] == 1 && maximum(u1.bond_dimensions) <= 32

        @test [s.iters for s in r1.stages] == [2, 2]

        # a longer D list continuing the finished one: only D = 48 runs, with its own number of sweeps
        main([finite, "0.1", out, "--D", "16,32,48", "--iters", "2,2,1"])
        r2 = read_results(out)
        @test stage_Ds(r2) == [16, 32, 48]
        @test r2.stages[3].iters == 1
        @test r2.stages[1] == r1.stages[1] && r2.stages[2] == r1.stages[2]
        @test r2.stages[3].E <= r2.stages[2].E + 1e-10

        # a D list that doesn't continue the checkpoint: starts over
        main([finite, "0.1", out, "--D", "24", "--iters", "2"])
        r3 = read_results(out)
        @test stage_Ds(r3) == [24]

        # all stages done: nothing runs again and the state is not written again, unless --fresh
        psi_time = mtime(joinpath(out, "psi.jld2"))
        main([finite, "0.1", out, "--D", "24", "--iters", "2"])
        r4 = read_results(out)
        @test r4.stages == r3.stages && r4.status == "done"
        @test r4.E_per_site ≈ r3.E_per_site atol = 1e-12
        @test mtime(joinpath(out, "psi.jld2")) == psi_time
        main([finite, "0.1", out, "--D", "24", "--iters", "2", "--fresh"])
        r5 = read_results(out)
        @test stage_Ds(r5) == [24] && r5.stages[1].time != r3.stages[1].time
    end
end

@testset "driver: a checkpoint of another model is an error" begin
    finite = geometry_path("kagome_finite_Lx2_Ly2.json")
    mktempdir() do dir
        out, args = joinpath(dir, "run"), ["--iters", "1", "--no_corr", "--no_u1", "--D"]
        main([finite, "0.1", out, args..., "8"])
        files = joinpath.(out, ["psi.jld2", "results.json"])
        saved = read.(files)
        # the same lattice with another coupling on one NN bond (as a nematicity gives)
        g = copy(JSON3.read(read(finite, String)))
        g[:bonds_nn] = [n == 1 ? Any[b[1], b[2], 1.05] : b for (n, b) in enumerate(g[:bonds_nn])]
        changed = joinpath(dir, "changed.json")
        write(changed, JSON3.write(g))
        message(a) = try main(a); "" catch e; sprint(showerror, e) end

        @test occursin("other couplings on 1 nn bonds", message([changed, "0.1", out, args..., "8"]))
        @test occursin("J2 = 0.1 in the checkpoint, 0.2 now", message([finite, "0.2", out, args..., "8"]))
        @test occursin("N_sites", message([geometry_path("kagome_finite_Lx4_Ly2.json"), "0.1", out, args..., "8"]))
        # also where the D list would start over
        @test occursin("another model", message([changed, "0.1", out, args..., "12"]))
        @test read.(files) == saved  # nothing was overwritten

        # the results of runs before "model": continued, but not with anisotropic couplings or another J2
        r = copy(JSON3.read(read(files[2], String)))
        delete!(r, :model)
        old_done = JSON3.read(JSON3.write(r))
        foreach(k -> delete!(r, k), (:bonds_nn, :bonds_nnn, :SS_nn, :SS_nnn))
        old_running = JSON3.read(JSON3.write(r))
        @test haskey(old_done, :bonds_nn) && !haskey(old_running, :bonds_nn)
        for old in (old_done, old_running)
            @test isempty(model_differences(old, load_geometry(finite), 0.1))
            @test length(model_differences(old, load_geometry(changed), 0.1)) == 1
            @test length(model_differences(old, load_geometry(finite), 0.2)) == 1
        end

        # --fresh starts over with the new model, and its checkpoint is continued with that model only
        main([changed, "0.1", out, args..., "8", "--fresh"])
        @test read_results(out).model.bonds_nn[1][3] == 1.05
        @test message([changed, "0.1", out, args..., "8"]) == ""
        @test occursin("another model", message([finite, "0.1", out, args..., "8"]))
    end
end

@testset "driver: infinite run, sector and --init" begin
    infinite = geometry_path("kagome_infinite_Lx2_Ly4.json")
    mktempdir() do dir
        out = joinpath(dir, "infinite")
        main([infinite, "-0.02", out, "--D", "8,16", "--iters", "1", "--sector", "1"])
        r = read_results(out)
        @test r.status == "done" && stage_Ds(r) == [8, 16]
        @test r.sector == 1
        @test all(isodd(parse(Int, string(k))) for k in keys(r.entanglement_spectrum_bond0))
        @test r.correlation_lengths_sites.S0 > 0 && r.correlation_lengths_sites.S1 > 0
        @test length(r.SS_nn) == 48 && length(r.SS_nnn) == 48
        # the correlations on the window of the tenpy runs: 2 unit cells
        @test size(read_matrix(joinpath(out, "spin_corr_x.csv"))) == (48, 48)
        @test r.E_per_site ≈ r.stages[end].E atol = 1e-8
        ψ = JLD2.load(joinpath(out, "psi.jld2"), "psi")
        @test ψ isa InfiniteMPS && mps_sector(ψ) == 1
        # the saved state is the one of the final results
        @test energy_per_site(ψ, load_geometry(infinite), -0.02)[1] ≈ r.E_per_site atol = 1e-10
        ξ = correlation_lengths(ψ)
        @test ξ.S0 ≈ r.correlation_lengths_sites.S0 rtol = 1e-6
        @test ξ.S1 ≈ r.correlation_lengths_sites.S1 rtol = 1e-6
        u1 = JSON3.read(read(joinpath(out, "u1", "u1_mps.json"), String))
        @test u1.bc == "infinite" && u1.N_sites == 24
        @test all(isodd, u1.bonds[1].block_charges)  # sector 1: half integer spins on bond 0

        # rerun with all stages done: the correlation lengths of the stages in results.json; --no_corr: the bond energies
        # without the correlations
        main([infinite, "-0.02", out, "--D", "8,16", "--iters", "1", "--sector", "1", "--no_corr", "--no_u1"])
        r_again = read_results(out)
        @test r_again.status == "done" && r_again.correlation_lengths_sites == r.correlation_lengths_sites
        @test r_again.SS_nn ≈ r.SS_nn atol = 1e-10
        @test r_again.SS_nnn ≈ r.SS_nnn atol = 1e-10

        # a new run from that state keeps its sector (not the --sector default 0)
        out_init = joinpath(dir, "from_init")
        main([infinite, "-0.02", out_init, "--D", "24", "--iters", "1", "--init", joinpath(out, "psi.jld2")])
        r_init = read_results(out_init)
        @test stage_Ds(r_init) == [24] && r_init.sector == 1
    end
end

@testset "driver: infinite nematic run vs tenpy, from the isotropic state" begin
    mktempdir() do dir
        tenpy_reference = start_tenpy_reference(joinpath(dir, "tenpy"))  # while the SU(2) runs go
        args = ["--no_corr", "--no_u1", "--verbosity", "1"]
        isotropic, nematic = joinpath(dir, "isotropic"), joinpath(dir, "nematic")
        main([geometry_path("triangular_YC_infinite_Lx2_Ly4.json"), "0.125", isotropic, "--D", "32", "--iters", "5",
              args...])
        # as following a state in J1_e2: --init is of another J1_e2, which isn't an error (as resuming it would be)
        main([geometry_path("triangular_YC_infinite_Lx2_Ly4_J1e2_1.2.json"), "0.125", nematic, "--D", "64,128",
              "--iters", "25", "--init", joinpath(isotropic, "psi.jld2"), args...])
        r = read_results(nematic)
        # the tolerances: at a bond dimension of 64 the values change by 6e-6 (E) and 4e-5 (e2), in the isotropic model by
        # 0.09 and 0.03
        tenpy = tenpy_reference()
        @test tenpy.J1_e2 == 1.2 && tenpy.J2 == 0.125 && tenpy.chi == 128
        @test read_results(isotropic).J1_e2 == 1 && r.J1_e2 == 1.2 && r.sector == 0
        @test stage_Ds(r) == [64, 128]
        @test r.E_per_site ≈ tenpy.E atol = 1e-7
        @test r.E_per_site ≈ r.stages[end].E atol = 1e-8
        is_e2 = [b[3] == 1.2 for b in r.model.bonds_nn]
        SS_e2, SS_others = collect(r.SS_nn)[is_e2], collect(r.SS_nn)[.!is_e2]
        @test length(SS_e2) == 8 && length(SS_others) == 16  # one e2 bond per site
        @test sum(SS_e2) / 8 ≈ tenpy.SS_e2 atol = 3e-6
        @test sum(SS_others) / 16 ≈ tenpy.SS_others atol = 3e-6
    end
end

@testset "driver: triangular lattice" begin
    mktempdir() do dir
        # YC6 with a one column unit cell: bonds up to ~3 unit cells long
        out = joinpath(dir, "yc6")
        main([geometry_path("triangular_YC_infinite_Lx1_Ly6.json"), "0.125", out, "--D", "8,16", "--iters", "1"])
        r = read_results(out)
        @test r.status == "done" && r.lattice == "YC" && r.sector == 0 && r.J1_e2 == 1
        @test length(r.SS_nn) == 18 && length(r.SS_nnn) == 18
        # bonds vs MPO on an unconverged iMPS (one sweep, AL C = C AR only up to the IDMRG2 error)
        @test r.E_per_site ≈ r.stages[end].E atol = 1e-6

        # a finite YC cylinder with the edge sites removed
        out = joinpath(dir, "yc_rm_edges")
        main([geometry_path("triangular_YC_finite_Lx3_Ly4_rm_edges.json"), "0.125", out, "--D", "32", "--iters", "2",
              "--no_corr", "--no_u1"])
        r = read_results(out)
        @test r.status == "done" && r.lattice == "YC"
        @test !isfile(joinpath(out, "spin_corr_x.csv")) && !isdir(joinpath(out, "u1"))
        @test r.E_per_site * 10 ≈ -4.612917526539 atol = 1e-6  # exact diagonalization, see test_ed.jl

        # a nematicity: in the geometry file; the directory of an isotropic run is refused
        out, args = joinpath(dir, "yc_nematic"), ["--D", "64", "--iters", "4", "--no_corr", "--no_u1"]
        nematic = geometry_path("triangular_YC_finite_Lx3_Ly4_J1e2_1.2.json")
        main([nematic, "0.125", out, args...])
        r = read_results(out)
        @test r.J1_e2 == 1.2 && count(b[3] == 1.2 for b in r.model.bonds_nn) == 12  # one e2 bond per site
        @test r.E_per_site * 12 ≈ -7.358714018253 atol = 1e-6  # exact diagonalization, see test_ed.jl
        isotropic = geometry_path("triangular_YC_finite_Lx3_Ly4.json")
        @test_throws "other couplings on 12 nn bonds" main([isotropic, "0.125", out, args...])
    end
end
