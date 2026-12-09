"""
The spin correlation output of the tenpy J1J2 DMRG (Main.J1J2CorrelationsOutput: data files and figures) for a run of
the SU(2) DMRG (run_su2_dmrg.jl), from the <S_i.S_j> matrix spin_corr_x.csv it writes into its out_dir:

    python SU2DMRG/correlations_output.py <out_dir>

run by JobUtilities/RunSU2DMRG.sh after the julia run. Reads out_dir/geometry.json (the lattice, written by
export_geometry.py; or --geometry), results.json (J2, for the lattice figure) and spin_corr_x.csv, and writes into
out_dir what the tenpy runs write (Main.SaveSimulationOutput, WaveFunctionProperties.SaveSpinComponentsOutput):
    spin_corr_x.csv (rewritten, the same), spin_corr_xx_x.csv, spin_corr_zz_x.csv, spin_corr_k.csv, ks.csv, ks_xx.csv,
    ks_zz.csv, special_points_structure_factor.csv, spin_components_structure_factor.csv,
    spin_components_vs_distance.csv, momentum_space_correlations.png, lattice.png, lattice.pkl

The SU(2) symmetric ground state has <S^a_i S^b_j> = delta_ab <S_i.S_j> / 3, so the transverse (xx) and longitudinal
(zz) correlations are spin_corr_x / 3 (their diagonal 1/4, as tenpy's).
"""
import argparse
import json
import os
import sys

os.environ.setdefault("MPLBACKEND", "Agg")  # no display on the cluster

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib.pyplot as plt  # noqa: E402
from Main import GenerateJ1J2SpinModel, J1J2CorrelationsOutput, PlotLattice  # noqa: E402
from export_geometry import BuildCorrelationsLattice, BuildLattice, LatticeSpec  # noqa: E402


def SU2CorrelationComponents(spin_corr_x):
    """ the correlation matrices of WaveFunctionProperties.CalculateSpinSpinCorrelationComponents of an SU(2)
        symmetric state from its <S_i.S_j> matrix """
    spin_corr_x = np.asarray(spin_corr_x, dtype=float)
    return {"total": spin_corr_x, "transverse": 2 * spin_corr_x / 3, "xx": spin_corr_x / 3,
            "longitudinal": spin_corr_x / 3}


def SU2CorrelationsOutput(out_dir, geometry_path=None, J2=None):
    geometry_path = os.path.join(out_dir, "geometry.json") if geometry_path is None else geometry_path
    with open(geometry_path) as f:
        geometry = json.load(f)
    if J2 is None:
        with open(os.path.join(out_dir, "results.json")) as f:
            J2 = float(json.load(f)["options"]["J2"])

    lattice, Lx, Ly, bc_MPS, bc, remove_sites = (geometry[key] for key in ("lattice", "Lx", "Ly", "bc_MPS", "bc",
                                                                         "remove_sites"))
    spec = LatticeSpec(lattice, remove_sites)
    # S(k) as Voronoi cells of the k points, never interpolated (the triangular spec of the tenpy runs interpolates)
    spec.structure_factor_plot_mode = "voronoi"
    # with the neighbouring periods of S(k), cropped to the square they cover (one period leaves the corners empty)
    spec.structure_factor_n_repeat = max(spec.structure_factor_n_repeat, 1)
    lat =BuildLattice(lattice, Lx, Ly, bc_MPS, bc, remove_sites)
    lat_for_corr = BuildCorrelationsLattice(lattice, Lx, Ly, bc_MPS, bc, remove_sites)

    spin_corr_x = np.loadtxt(os.path.join(out_dir, "spin_corr_x.csv"), ndmin=2)
    assert spin_corr_x.shape == (lat_for_corr.N_sites, lat_for_corr.N_sites), \
        f"spin_corr_x.csv is {spin_corr_x.shape}, the correlations lattice has {lat_for_corr.N_sites} sites"

    # the lattice figure of the tenpy runs (Main.J1J2DMRG), with the nnn bonds
    _, nnn_couplings_list = GenerateJ1J2SpinModel(J2, 1.0, lat)
    fig_lat, ax_lat = plt.subplots(figsize=(6, 5))
    PlotLattice(lat, ax_lat, additional_couplings_to_plot=nnn_couplings_list)

    results_dir = os.path.join(out_dir, "")
    J1J2CorrelationsOutput(spec, lat, lat_for_corr, SU2CorrelationComponents(spin_corr_x), fig_lat, results_dir)
    plt.close("all")
    print(f"correlation output of {lat_for_corr.N_sites} sites written to {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir")
    parser.add_argument("--geometry", default=None, help="default <out_dir>/geometry.json")
    parser.add_argument("--J2", type=float, default=None, help="default from <out_dir>/results.json")
    args = parser.parse_args()
    SU2CorrelationsOutput(args.out_dir, args.geometry, args.J2)
