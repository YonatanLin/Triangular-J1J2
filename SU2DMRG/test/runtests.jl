# all tests of SU2DMRG, from the SU2DMRG directory (a few minutes with SU2DMRG precompiled):
#   julia --project=. -t 4 test/runtests.jl
# on the cluster: julia --project=cluster_env -t 4 test/runtests.jl
# test_driver.jl also runs the U(1) DMRG, with the python of the tenpy runs: set PYTHON to it if it isn't python.
# The python side (geometry export, condor case files, the job wrapper) is tested by ../test_su2_dmrg_input.py.
using Test

@testset "SU2DMRG" begin
    for file in ("test_ed.jl", "test_mpo.jl", "test_sectors.jl", "test_sweep_log.jl", "test_driver.jl")
        include(joinpath(@__DIR__, file))
    end
end
