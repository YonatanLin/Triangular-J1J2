# included by every test file, so that each also runs on its own:  julia --project=. test/test_ed.jl  (from SU2DMRG)
using Test
using Random
using LinearAlgebra: diag
isdefined(Main, :SU2DMRG) || include(joinpath(@__DIR__, "..", "SU2DMRG.jl"))
using .SU2DMRG
using .SU2DMRG: j1j2_hamiltonian_generic, energy_per_site_mpo, bond_dimensions, bond_energies
using MPSKit, TensorKit

geometry_path(name) = joinpath(@__DIR__, "..", "geometries", name)
geometry(name) = load_geometry(geometry_path(name))
