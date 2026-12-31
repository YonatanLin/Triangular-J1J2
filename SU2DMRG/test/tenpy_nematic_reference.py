"""
The U(1) DMRG (Main.TriangularJ1J2DMRG, as the cluster runs) of the nematic infinite test of test_driver.jl, which runs
this script and compares the SU(2) DMRG with it: YC4 (Lx 2, Ly 4, infinite), J2 = 0.125, with the NN coupling J1_e2
around the cylinder.

    python SU2DMRG/test/tenpy_nematic_reference.py <run_dir> [--J1_e2 1.2] [--chi 128] [--max_sweeps 20]

The DMRG writes its usual output into run_dir (created if needed), and from it this script writes run_dir/reference.json:
    E: the energy per site (the last of Energies.txt)
    SS_e2, SS_others: the mean <S_i.S_j> of the NN bonds around the cylinder (e2) and of the other NN bonds, from
        spin_corr_x.csv
    chi: the largest bond dimension
"""
import argparse
import json
import os
import sys

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from tenpy.networks.site import SpinHalfSite  # noqa: E402
import Main  # noqa: E402
from ResultsIO import LoadPsi  # noqa: E402

LX, LY, J2 = 2, 4, 0.125


def NNBondMeans(spin_corr_x):
    """ (mean of the e2 bonds, of the other NN bonds) of one unit cell of the iMPS, from <S_i.S_j> of its first sites """
    lat = Main.BuildTriangularLattice(LX, LY, SpinHalfSite("Sz"), "infinite", ("periodic", "periodic"), "YC")
    N = lat.N_sites
    e2, others = [], []
    for u1, u2, dx in lat.pairs["nearest_neighbors"]:
        i, j, _, _ = lat.possible_couplings(u1, u2, dx)
        for a, b in zip(i, j):
            a, b = sorted((int(a), int(b)))
            shift = (a // N) * N
            is_e2 = tuple(int(d) for d in dx) == Main.YC_CIRCUMFERENCE_DX
            (e2 if is_e2 else others).append(spin_corr_x[a - shift, b - shift])
    assert len(e2) == N and len(others) == 2 * N, "not one bond of each NN direction per site"
    return float(np.mean(e2)), float(np.mean(others))


def TenpyNematicReference(run_dir, J1_e2=1.2, chi=128, max_sweeps=20):
    os.makedirs(run_dir, exist_ok=True)
    os.chdir(run_dir)
    Main.local = False  # results in the working directory, no plt.show()
    # stripe0: S^z alternates around the cylinder, the integer spin sector (sector 0 of the SU(2) DMRG)
    Main.TriangularJ1J2DMRG(LX, LY, "periodic-periodic", "infinite", geometry="YC", conserve=True,
                            initial_state="stripe0", J2=J2, chi_max=chi, max_sweeps=max_sweeps, ramp=False, J1_e2=J1_e2)
    SS_e2, SS_others = NNBondMeans(np.loadtxt("spin_corr_x.csv"))
    return {"J1_e2": J1_e2, "J2": J2, "E": float(np.loadtxt("Energies.txt")[-1]), "SS_e2": SS_e2, "SS_others": SS_others,
            "chi": int(max(LoadPsi(".", "psi_gs.pkl").chi))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    parser.add_argument("--J1_e2", type=float, default=1.2)
    parser.add_argument("--chi", type=int, default=128)
    parser.add_argument("--max_sweeps", type=int, default=20)
    args = parser.parse_args()
    reference = TenpyNematicReference(args.run_dir, args.J1_e2, args.chi, args.max_sweeps)
    with open("reference.json", "w") as f:  # the DMRG runs in run_dir
        json.dump(reference, f, indent=1)
    print(json.dumps(reference))
