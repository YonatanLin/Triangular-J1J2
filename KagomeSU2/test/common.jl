# included by every test file, so that each also runs on its own:  julia --project=. test/test_ed.jl  (from KagomeSU2)
using Test
isdefined(Main, :KagomeSU2DMRG) || include(joinpath(@__DIR__, "..", "KagomeSU2DMRG.jl"))
using .KagomeSU2DMRG
using .KagomeSU2DMRG: kagome_hamiltonian_generic, energy_per_site_mpo, bond_dimensions, bond_energies
using MPSKit, TensorKit

geometry_path(name) = joinpath(@__DIR__, "..", "geometries", name)
geometry(name) = load_geometry(geometry_path(name))
