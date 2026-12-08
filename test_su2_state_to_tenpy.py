"""Checks of SU2StateToTenpy / SU2DMRG/export_u1.jl: small finite and infinite SU(2) DMRG states, exported to U(1) by
SU2DMRG/test/export_u1_cases.jl (julia, ~1 min with SU2DMRG precompiled) and loaded as tenpy MPS, against the values
of the SU(2) states: <S_i.S_j>, the energy, the overlaps of pairs of states (finite: <a|b>; infinite: per unit cell),
the norm, and the charges of the bond between the unit cells of an iMPS (sector 0 / 1). Also the overlap of a finite
state with a state without SU(2) symmetry (a Neel state), against its dense wave function.

    python -m pytest test_su2_state_to_tenpy.py
"""
import json
import shutil
import subprocess
import warnings
from pathlib import Path

import numpy as np
import pytest
from tenpy.networks.mps import MPS

from SU2StateToTenpy import LoadSU2StateAsMPS

CODE_DIR = Path(__file__).resolve().parent
JULIA = shutil.which("julia")
pytestmark = pytest.mark.skipif(JULIA is None, reason="no julia")
TOL = 1e-10


@pytest.fixture(scope="module")
def cases(tmp_path_factory):
    """ (out_dir, reference): the exported states and their SU(2) values """
    out_dir = tmp_path_factory.mktemp("u1_export")
    result = subprocess.run([JULIA, f"--project={CODE_DIR / 'SU2DMRG'}", "-t", "2",
                             str(CODE_DIR / "SU2DMRG" / "test" / "export_u1_cases.jl"), str(out_dir)],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    return out_dir, json.loads((out_dir / "reference.json").read_text())


def Load(cases, name):
    out_dir, reference = cases
    return LoadSU2StateAsMPS(out_dir / name), reference["states"][name]


def SpinCorrelations(psi, N):
    """ <S_i.S_j> of the sites 0..N-1 """
    sites = range(N)
    return (psi.correlation_function("Sz", "Sz", sites, sites)
            + 0.5 * (psi.correlation_function("Sp", "Sm", sites, sites)
                     + psi.correlation_function("Sm", "Sp", sites, sites))).real


def EnergyPerSite(C, geometry, J2):
    """ the energy per site from the correlations of the bonds of the geometry (of one unit cell for an iMPS) """
    e = sum(w * C[i, j] for i, j, w in geometry["bonds_nn"]) + J2 * sum(w * C[i, j] for i, j, w in geometry["bonds_nnn"])
    return e / geometry["N_sites"]


def Overlap(psi_a, psi_b):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # tenpy's warning that the iMPS overlap is per unit cell
        return psi_a.overlap(psi_b, understood_infinite=True)


@pytest.mark.parametrize("name", ["finite_a", "finite_b", "infinite_a", "infinite_b", "infinite_sector1"])
def test_state_matches_su2(cases, name):
    psi, ref = Load(cases, name)
    _, reference = cases
    geometry = json.loads((CODE_DIR / "SU2DMRG" / "geometries" / ref["geometry"]).read_text())
    assert psi.bc == geometry["bc_MPS"] and psi.L == geometry["N_sites"]
    assert max(psi.chi) == ref["max_bond_dimension"]
    assert abs(Overlap(psi, psi) - 1) < TOL
    C_ref = np.array(ref["spin_correlations"])
    C = SpinCorrelations(psi, len(C_ref))
    # MPSKit's AL, C, AR of an iMPS agree up to its gauge tolerance (~1e-12 - 1e-9 here; finite: 1e-15): the export
    # uses AR and C, its correlations use all three
    gauge_error = json.loads((cases[0] / name / "u1_mps.json").read_text())["gauge_error"]
    tol = max(TOL, 10 * gauge_error)
    assert np.abs(C - C_ref).max() < tol
    assert abs(EnergyPerSite(C, geometry, reference["J2"]) - ref["E_per_site"]) < tol


def test_overlaps_match_su2(cases):
    _, reference = cases
    for overlap in reference["overlaps"]:
        psi_a, _ = Load(cases, overlap["a"])
        psi_b, _ = Load(cases, overlap["b"])
        ov_ref = overlap["re"] + 1j * overlap["im"]
        assert abs(ov_ref) > 0.1  # a nontrivial overlap
        if psi_a.finite:
            assert abs(Overlap(psi_a, psi_b) - ov_ref) < TOL
        else:  # the dominant eigenvalue of the transfer matrix, up to its phase
            assert abs(abs(Overlap(psi_a, psi_b)) - abs(ov_ref)) < 1e-8


def test_infinite_sector_charges(cases):
    # 2S^z of the states of the bond between the unit cells: 2m of integer / half integer spins
    for name in ("infinite_a", "infinite_sector1"):
        psi, ref = Load(cases, name)
        charges = psi.get_B(0).get_leg("vL").to_qflat()[:, 0]
        assert np.all(charges % 2 == ref["sector"]), (name, ref["sector"], np.unique(charges))


def test_overlap_with_neel_state(cases):
    # a state without SU(2) symmetry: tenpy's overlap against the amplitude of the dense wave function
    psi, _ = Load(cases, "finite_b")
    labels = ["up", "down"] * (psi.L // 2)
    neel = MPS.from_product_state(psi.sites, labels, "finite")
    psi_dense = psi.get_theta(0, psi.L).to_ndarray().reshape(-1)
    index = [site.state_index(label) for site, label in zip(psi.sites, labels)]
    amplitude = psi_dense[np.ravel_multi_index(index, [site.dim for site in psi.sites])]
    assert abs(amplitude) > 0.01
    assert abs(Overlap(neel, psi) - amplitude) < TOL
