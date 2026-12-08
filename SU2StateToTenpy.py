"""
Finite and infinite SU(2) DMRG states (SU2DMRG, MPSKit) as tenpy MPS with S^z conservation, e.g. for overlaps with
the Gutzwiller projected states. SU2DMRG/export_u1.jl writes the U(1) blocks of a state (u1_mps.json, u1_mps.bin):

    julia --project=SU2DMRG SU2DMRG/export_u1.jl <run_dir>/psi.jld2 <export_dir>

and LoadSU2StateAsMPS(export_dir, sites) makes the tenpy MPS (canonical 'B' form, with its Schmidt values), e.g.

    psi = LoadSU2StateAsMPS(export_dir, sites=psi_gutzwiller.sites)
    abs(psi.overlap(psi_gutzwiller))  # iMPS: per unit cell (understood_infinite=True)

An iMPS has the unit cell of the SU(2) run (psi.enlarge_mps_unit_cell to match a longer one). The charges of its bond
between unit cells are odd in sector 1; tenpy's overlap looks for the dominant eigenvector of the mixed transfer
matrix in all charge sectors (charge_sector=None), so offsets of the bond charges between two iMPS don't matter.
"""
import json
from pathlib import Path

import numpy as np
from tenpy.linalg import np_conserved as npc
from tenpy.networks.mps import MPS
from tenpy.networks.site import SpinHalfSite


def LoadSU2StateAsMPS(export_dir, sites=None):
    """
        The tenpy MPS of the state export_u1.jl wrote to export_dir. sites: the tenpy sites, spin 1/2 with S^z
        conservation (e.g. the sites of the MPS to compare with); default SpinHalfSite(conserve="Sz").
    """
    export_dir = Path(export_dir)
    index = json.loads((export_dir / "u1_mps.json").read_text())
    N = index["N_sites"]
    sites = [SpinHalfSite(conserve="Sz")] * N if sites is None else list(sites)
    assert len(sites) == N, f"{len(sites)} sites for a state of {N} sites"
    dtype = np.dtype(index["dtype"])
    data = np.fromfile(export_dir / "u1_mps.bin", dtype=np.uint8)

    def read(offset, shape, dtype):
        count = int(np.prod(shape))
        return np.frombuffer(data, dtype=dtype, count=count, offset=offset).reshape(shape, order="F")

    chinfo = sites[0].leg.chinfo
    assert chinfo.names == ["2*Sz"], f"sites with charges {chinfo.names}, expected 2*Sz"
    legs, block_slices, SVs = [], [], []
    for bond in index["bonds"]:
        bounds = np.cumsum([0] + bond["block_sizes"])
        legs.append(npc.LegCharge.from_qind(chinfo, bounds, np.array(bond["block_charges"]).reshape(-1, 1)))
        block_slices.append([slice(a, b) for a, b in zip(bounds[:-1], bounds[1:])])
        SVs.append(read(bond["S_offset"], (bounds[-1],), np.float64).copy())
    bc = index["bc"]
    if bc == "infinite":
        legs[-1] = legs[0]  # the bond between the unit cells

    Bs = []
    for i, (site, entry) in enumerate(zip(sites, index["sites"])):
        # the physical index of each 2S^z (tenpy may sort the states of the site by charge)
        p_index = {int(q): k for k, q in enumerate(site.leg.to_qflat()[:, 0])}
        assert sorted(p_index) == [-1, 1], f"site {i}: charges {sorted(p_index)}, expected spin 1/2"
        B = np.zeros((legs[i].ind_len, site.dim, legs[i + 1].ind_len), dtype)
        for block in entry["blocks"]:
            B[block_slices[i][block["l"]], p_index[block["p"]], block_slices[i + 1][block["r"]]] = \
                read(block["offset"], block["shape"], dtype)
        Bs.append(npc.Array.from_ndarray(B, [legs[i], site.leg, legs[i + 1].conj()], dtype=dtype,
                                         labels=["vL", "p", "vR"]))
        del B
    psi = MPS(sites, Bs, SVs, bc=bc, form="B")
    psi.test_sanity()
    return psi
