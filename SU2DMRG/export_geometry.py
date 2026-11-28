"""
Exports the bonds of the J1J2 Heisenberg model, as tenpy builds it (Main.GenerateJ1J2SpinModel) on the Kagome
(Main.BuildKagomeLattice) or triangular (Main.BuildTriangularLattice, YC / XC) lattice, to a JSON file read by the
SU(2) DMRG of SU2DMRG (MPSKit).

The bonds are taken from the tenpy model itself, so the Julia code uses exactly the lattice, boundary conditions
and MPS site ordering of the tenpy runs (needed to compare / convert the wavefunctions later).

    python SU2DMRG/export_geometry.py <Kagome|YC|XC> Lx Ly bc_MPS out.json [--bc open-periodic] [--remove_sites edges]

lattice: Kagome, or the triangular lattice of geometry YC / XC (Lx, Ly in unit cells of that lattice, as in the
tenpy runs). bc: default DefaultBC(bc_MPS), open-periodic (finite) / periodic-periodic (infinite).
remove_sites: triangular finite only, see Main.ParseRemovedSites.

JSON content:
    lattice, N_sites, bc_MPS, Lx, Ly, bc, remove_sites
    bonds_nn, bonds_nnn: [[i, j, w], ...]  0-based MPS indices, i < j, w the number of nn / nnn bonds between i and j
           (> 1 only on narrow cylinders); H = sum_nn w S_i.S_j + J2 sum_nnn w S_i.S_j.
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
from Main import BuildKagomeLattice, BuildTriangularLattice, GenerateJ1J2SpinModel, RemovedSitesDisabled  # noqa: E402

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


def BuildLattice(lattice, Lx, Ly, bc_MPS, bc=None, remove_sites=None):
    """ the tenpy lattice of the J1J2 runs (Sz conserving spin 1/2 sites) """
    assert lattice in LATTICES, f"bad lattice {lattice}, expected one of {LATTICES}"
    bc = ParseBC(bc, bc_MPS)
    site = SpinHalfSite(conserve="Sz")
    if lattice == "Kagome":
        assert RemovedSitesDisabled(remove_sites), "remove_sites is implemented for the triangular lattice only"
        return BuildKagomeLattice(Lx, Ly, site, bc_MPS, bc=bc)
    return BuildTriangularLattice(Lx, Ly, site, bc_MPS, bc, geometry=lattice,
                                  remove_sites=None if RemovedSitesDisabled(remove_sites) else remove_sites)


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


def ExportGeometry(lattice, Lx, Ly, bc_MPS, out_path, bc=None, remove_sites=None, verbose=True):
    bc = ParseBC(bc, bc_MPS)
    lat = BuildLattice(lattice, Lx, Ly, bc_MPS, bc, remove_sites)
    # the nn bonds from the J2 = 0 model, the nnn bonds as the difference to the J2 = 1 model; on narrow cylinders a
    # pair of sites can be connected by several bonds, hence the weights w
    nn = HeisenbergBonds(GenerateJ1J2SpinModel(0.0, 1.0, lat)[0], lat.N_sites, bc_MPS)
    full = HeisenbergBonds(GenerateJ1J2SpinModel(1.0, 1.0, lat)[0], lat.N_sites, bc_MPS)
    nnn = {key: full[key] - nn.get(key, 0.0) for key in full if not np.isclose(full[key], nn.get(key, 0.0))}
    assert set(nn) <= set(full)

    positions = [np.asarray(lat.position(lat.mps2lat_idx(i))).tolist() for i in range(lat.N_sites)]
    data = {"lattice": lattice, "N_sites": int(lat.N_sites), "bc_MPS": bc_MPS, "Lx": Lx, "Ly": Ly, "bc": list(bc),
            "remove_sites": None if RemovedSitesDisabled(remove_sites) else remove_sites,
            "bonds_nn": [[i, j, w] for (i, j), w in sorted(nn.items())],
            "bonds_nnn": [[i, j, w] for (i, j), w in sorted(nnn.items())],
            "positions": positions}
    if verbose:
        print(f"{lattice} {bc_MPS} Lx {Lx} Ly {Ly}: {lat.N_sites} sites, {sum(nn.values()):g} nn bonds on {len(nn)} "
              f"pairs, {sum(nnn.values()):g} nnn bonds on {len(nnn)} pairs")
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
    args = parser.parse_args()
    ExportGeometry(args.lattice, args.Lx, args.Ly, args.bc_MPS, args.out, bc=args.bc, remove_sites=args.remove_sites)
