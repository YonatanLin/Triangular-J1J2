# all tests of KagomeSU2, from the KagomeSU2 directory (~15 min, most of it compilation):
#   julia --project=. -t 4 test/runtests.jl
# on the cluster: julia --project=cluster_env -t 4 test/runtests.jl
# The python side (geometry export, condor case files, the job wrapper) is tested by ../test_kagome_su2_input.py.
using Test

@testset "KagomeSU2" begin
    for file in ("test_ed.jl", "test_mpo.jl", "test_sectors.jl", "test_driver.jl")
        include(joinpath(@__DIR__, file))
    end
end
