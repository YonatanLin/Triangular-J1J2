"""
Exports the bonds of the J1J2 Heisenberg model, as tenpy builds it (Main.GenerateJ1J2SpinModel) on the Kagome
(Main.BuildKagomeLattice) or triangular (Main.BuildTriangularLattice, YC / XC) lattice, to a JSON file read by the
SU(2) DMRG of SU2DMRG (MPSKit).

The bonds are taken from the tenpy model itself, so the Julia code uses exactly the lattice, boundary conditions
and MPS site ordering of the tenpy runs (needed to compare / convert the wavefunctions later).

    python SU2DMRG/export_geometry.py <Kagome|YC|XC> Lx Ly bc_MPS out.json [--bc open-periodic] [--remove_sites edges]
                                      [--J1_e2 1.02]

lattice: Kagome, or the triangular lattice of geometry YC / XC (Lx, Ly in unit cells of that lattice, as in the
tenpy runs). bc: default DefaultBC(bc_MPS), open-periodic (finite) / periodic-periodic (infinite).
remove_sites: triangular finite only, see Main.ParseRemovedSites.
J1_e2: the nematicity, the NN coupling around the cylinder (e2 bonds), 1 on the other NN bonds; YC only (Main.ResolveJ1e2).

JSON content:
    lattice, N_sites, bc_MPS, Lx, Ly, bc, remove_sites
    J1_e2: only if not 1 (left out for the isotropic model)
    Lx_correlations, N_sites_correlations: the lattice the spin correlations are computed on, as in the tenpy runs
           (Main.CorrelationsLattice): the lattice itself for a finite MPS, a window of Lx_correlations columns
           (the first N_sites_correlations MPS sites) of an infinite one
    bonds_nn, bonds_nnn: [[i, j, w], ...]  0-based MPS indices, i < j, w the number of nn / nnn bonds between i and j
           (> 1 only on narrow cylinders), an e2 nn bond counted J1_e2 times; H = sum_nn w S_i.S_j + J2 sum_nnn w S_i.S_j.
           bc_MPS == "infinite": i in [0, N_sites), j may be >= N_sites (a bond to a later unit cell, possibly more
           than one unit cell away).
    positions: [[x, y], ...] the lattice positions of the MPS sites (of the unit cell, for infinite)
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from tenpy.networks.site import SpinHalfSite  # noqa: E402
from Main import (CorrelationsLattice, GenerateJ1J2SpinModel, KagomeDMRGSpec, RemovedSitesDisabled,  # noqa: E402
                  ResolveJ1e2, TriangularDMRGSpec)

LATTICES = ("Kagome", "YC", "XC")


def DefaultBC(bc_MPS):
    """ the cylinder of the tenpy runs: open along x for a finite MPS, periodic (as tenpy needs) for an infinite one
        (Main.KagomeCylinderBC) """
    return ("open", "periodic") if bc_MPS == "finite" else ("periodic", "periodic")


def ParseBC(bc, bc_MPS):
    """ bc as a tuple; None / "None" / "default": DefaultBC(bc_MPS); a string like open-periodic """
    if bc is None or bc in ("None", "default"):
        return DefaultBC(bc_MPS)
    if isinstance(bc, str):
        bc = tuple(bc.split("-"))
    assert len(bc) == 2 and all(b in ("open", "periodic") for b in bc), f"bad bc {bc}"
    return tuple(bc)


def LatticeSpec(lattice, remove_sites=None):
    """ the Main.DMRGLatticeSpec of the tenpy runs on lattice """
    assert lattice in LATTICES, f"bad lattice {lattice}, expected one of {LATTICES}"
    if lattice == "Kagome":
        assert RemovedSitesDisabled(remove_sites), "remove_sites is implemented for the triangular lattice only"
        return KagomeDMRGSpec()
    return TriangularDMRGSpec(lattice, remove_sites)


def BuildLattice(lattice, Lx, Ly, bc_MPS, bc=None, remove_sites=None):
    """ the tenpy lattice of the J1J2 runs (Sz conserving spin 1/2 sites) """
    return LatticeSpec(lattice, remove_sites).lattice(SpinHalfSite(conserve="Sz"), Lx, Ly, bc_MPS, ParseBC(bc, bc_MPS))


def BuildCorrelationsLattice(lattice, Lx, Ly, bc_MPS, bc=None, remove_sites=None):
    """ the lattice the spin correlations of the tenpy runs are computed on (Main.CorrelationsLattice) """
    return CorrelationsLattice(LatticeSpec(lattice, remove_sites), SpinHalfSite(conserve="Sz"), Lx, Ly, bc_MPS,
                               ParseBC(bc, bc_MPS))


def HeisenbergBonds(model, N_sites, bc_MPS):
    """ {(i, j): J} of the S_i . S_j couplings of the SU(2) symmetric J1J2 model, read off its Sz Sz terms, checking
        that the Sp Sm and Sm Sp terms are J / 2 (so that the model is SU(2) symmetric) """
    term_list = model.all_coupling_terms().to_TermList()
    by_ops = defaultdict(dict)
    for term, strength in zip(term_list.terms, term_list.strength):
        assert len(term) == 2, f"unexpected term {term}"
        (op1, i), (op2, j) = term
        i, j = int(i), int(j)
        if i > j:
            (op1, i), (op2, j) = (op2, j), (op1, i)
        assert i != j, f"on site term {term}"
        if bc_MPS == "infinite":
            shift = (i // N_sites) * N_sites
            i, j = i - shift, j - shift
        key = (i, j)
        by_ops[(op1, op2)][key] = by_ops[(op1, op2)].get(key, 0.0) + float(np.real(strength))

    zz = by_ops.pop(("Sz", "Sz"))
    pm = by_ops.pop(("Sp", "Sm"), {})
    mp = by_ops.pop(("Sm", "Sp"), {})
    assert not by_ops, f"unexpected operators {list(by_ops)}"
    for key, J in zz.items():
        assert np.isclose(pm.get(key, 0.0), J / 2) and np.isclose(mp.get(key, 0.0), J / 2), \
            f"bond {key} is not SU(2) symmetric: zz {J}, pm {pm.get(key)}, mp {mp.get(key)}"
    assert set(pm) <= set(zz) and set(mp) <= set(zz)
    return {key: J for key, J in zz.items() if J != 0.0}


def ExportGeometry(lattice, Lx, Ly, bc_MPS, out_path, bc=None, remove_sites=None, verbose=True, J1_e2=None):
    J1_e2 = ResolveJ1e2(J1_e2, lattice)  # None: isotropic
    bc = ParseBC(bc, bc_MPS)
    lat = BuildLattice(lattice, Lx, Ly, bc_MPS, bc, remove_sites)
    # the nn bonds from the J2 = 0 model, the nnn bonds as the difference to the J2 = 1 model; on narrow cylinders a
    # pair of sites can be connected by several bonds, hence the weights w
    nn = HeisenbergBonds(GenerateJ1J2SpinModel(0.0, 1.0, lat)[0], lat.N_sites, bc_MPS)
    full = HeisenbergBonds(GenerateJ1J2SpinModel(1.0, 1.0, lat)[0], lat.N_sites, bc_MPS)
    nnn = {key: full[key] - nn.get(key, 0.0) for key in full if not np.isclose(full[key], nn.get(key, 0.0))}
    assert set(nn) <= set(full)
    if J1_e2 is not None:  # the same bonds, those around the cylinder with the coupling J1_e2
        isotropic = nn
        nn = HeisenbergBonds(GenerateJ1J2SpinModel(0.0, 1.0, lat, J1_e2=J1_e2)[0], lat.N_sites, bc_MPS)
        assert set(nn) == set(isotropic)

    positions = [np.asarray(lat.position(lat.mps2lat_idx(i))).tolist() for i in range(lat.N_sites)]
    lat_corr = BuildCorrelationsLattice(lattice, Lx, Ly, bc_MPS, bc, remove_sites)
    data = {"lattice": lattice, "N_sites": int(lat.N_sites), "bc_MPS": bc_MPS, "Lx": Lx, "Ly": Ly, "bc": list(bc),
            "remove_sites": None if RemovedSitesDisabled(remove_sites) else remove_sites,
            "Lx_correlations": int(lat_corr.Ls[0]), "N_sites_correlations": int(lat_corr.N_sites),
            "bonds_nn": [[i, j, w] for (i, j), w in sorted(nn.items())],
            "bonds_nnn": [[i, j, w] for (i, j), w in sorted(nnn.items())],
            "positions": positions}
    if J1_e2 is not None:
        data["J1_e2"] = J1_e2
    if verbose:
        print(f"{lattice} {bc_MPS} Lx {Lx} Ly {Ly}: {lat.N_sites} sites, nn bonds on {len(nn)} pairs (total coupling "
              f"{sum(nn.values()):g}), nnn bonds on {len(nnn)} pairs (total {sum(nnn.values()):g})"
              + ("" if J1_e2 is None else f", J1_e2 = {J1_e2}"))
    with open(out_path, "w") as f:
        json.dump(data, f, indent=1)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("lattice", choices=LATTICES)
    parser.add_argument("Lx", type=int)
    parser.add_argument("Ly", type=int)
    parser.add_argument("bc_MPS", choices=["finite", "infinite"])
    parser.add_argument("out")
    parser.add_argument("--bc", default=None, help="e.g. open-periodic; default DefaultBC(bc_MPS)")
    parser.add_argument("--remove_sites", default=None, help="triangular finite: edges (Main.ParseRemovedSites)")
    parser.add_argument("--J1_e2", type=float, default=None, help="YC: the NN coupling around the cylinder (default 1)")
    args = parser.parse_args()
    ExportGeometry(args.lattice, args.Lx, args.Ly, args.bc_MPS, args.out, bc=args.bc, remove_sites=args.remove_sites,
                   J1_e2=args.J1_e2)
