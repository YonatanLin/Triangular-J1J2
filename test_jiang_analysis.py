"""Checks of the J1-J2 energies of the Jiang analysis (JiangAnalysis.J1J2Energies) of an infinite MPS, from the
<S_i.S_j> on the bonds of one unit cell, against the MPO expectation value (Main.calculateGutzwillerEnergiesJ1J2):

- from the saved correlations (spin_corr_xx_x.csv, spin_corr_zz_x.csv on lattice.pkl) when their block of columns
  covers the bonds of a unit cell: YC6 and XC4 (Lx = 2, blocks of 6 and 8 columns);
- from psi otherwise: the helical YC5-1 (a block of 4 columns, too short for the bonds crossing its seam, which shift
  by a column), and every lattice with the correlation files hidden.

The states are small Dirac pi flux Gutzwiller iMPS, at Delz != 1 to check the weight of <SzSz>.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from tenpy.networks.site import SpinHalfSite

import JiangAnalysis
from JiangAnalysis import J1J2Energies, _ColumnsLattice, _UnitCellJ1J2Bonds
from Main import calculateGutzwillerEnergiesJ1J2, LatticeOfMPSByRings
from ResultsIO import LoadLattice, LoadPsi

J2S = (0.0, 0.125, 1.0)
DELZ = 0.7
# (Ly, geometry, helical, whether the saved block covers the bonds of a unit cell)
CASES = {"YC6": (6, "YC", False, True), "XC4": (4, "XC", False, True), "YC5-1": (5, "YC", True, False)}


@pytest.fixture(scope="module", params=list(CASES))
def infinite_run(request, tmp_path_factory):
    """ (results dir, psi, covered) of a Lx = 2 Gutzwiller iMPS of CASES """
    import Gutzwiller

    Ly, geometry, helical, covered = CASES[request.param]
    results_dir = tmp_path_factory.mktemp(request.param)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(Gutzwiller, "local", False)  # results in the working directory
        mp.chdir(results_dir)
        Gutzwiller.SpinonTriangularLatticeMeanFieldGutzwillerProjection(Ly, geometry, "infinite", 0, "Dirac", Lx=2,
                                                                        chi_max=16, flux=0.0, virtual_parity=0,
                                                                        helical=helical)
    plt.close("all")
    return results_dir, LoadPsi(results_dir, "psi_gutzwiller.pkl"), covered


def MPOEnergies(psi, results_dir):
    lat_pkl = LoadLattice(results_dir)
    site = SpinHalfSite(conserve=psi.sites[0].conserve)
    lat = LatticeOfMPSByRings(psi, lambda Lx: _ColumnsLattice(lat_pkl, Lx, site), lat_pkl.Ls[1])
    return np.real(calculateGutzwillerEnergiesJ1J2(psi, lat, J2S, DELZ))


def test_saved_block_covers_unit_cell_bonds(infinite_run):
    results_dir, psi, covered = infinite_run
    lat_pkl = LoadLattice(results_dir)
    assert (_UnitCellJ1J2Bonds(lat_pkl, psi.L // lat_pkl.N_sites_per_ring) is not None) == covered


@pytest.mark.parametrize("hide_files", [False, True])
def test_infinite_energies_match_mpo(infinite_run, hide_files, monkeypatch):
    results_dir, psi, _ = infinite_run
    if hide_files:  # the energies from psi
        monkeypatch.setattr(JiangAnalysis, "CORR_FILES", {"xx": "missing_xx.csv", "zz": "missing_zz.csv"})
    energies = J1J2Energies(psi, results_dir, J2S, DELZ)
    assert np.allclose(energies, MPOEnergies(psi, results_dir), atol=1e-12, rtol=0)
