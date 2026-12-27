"""
The complex initial states of the DMRG (<initial state>_complex, Main.ComplexRandomizedMPS), for a time reversal breaking
that the real Hamiltonian allows but a real initial state never reaches: the sectors they keep, the names, and that on a
small odd cylinder with a degenerate pair of ground states only the complex start gives a state with scalar chirality.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from tenpy.networks.site import SpinHalfSite

import Main
from Main import (BuildTriangularLattice, GetLatticeInitialState, MPSTwoSz, SplitComplexInitialState, TriangularDMRGSpec,
                  TriangularJ1J2DMRG)
from ResultsIO import LoadPsi
from WaveFunctionProperties import compute_chirality_map


def _max_imag(psi):
    return max(np.abs(np.imag(psi.get_B(i).to_ndarray())).max() for i in range(psi.L))


def _initial(name, lat, abs_magz=0):
    return GetLatticeInitialState(name, lat, None, abs_magz, TriangularDMRGSpec("YC").ordered_initial_states())


def _virtual_parity(psi, i):
    """ 2 S^z mod 2 of the virtual leg on the left of site i """
    parity = np.unique(psi.get_B(i).get_leg("vL").to_qflat() % 2)
    assert len(parity) == 1
    return parity[0]


def test_names():
    assert SplitComplexInitialState("stripe0_complex") == ("stripe0", True)
    assert SplitComplexInitialState("Random") == ("Random", False)
    assert SplitComplexInitialState("from_file_stripe0_complex") == ("from_file_stripe0_complex", False)
    lat = BuildTriangularLattice(2, 4, SpinHalfSite("Sz"), "infinite", ("periodic", "periodic"), "YC")
    with pytest.raises(ValueError, match="unrecognized"):
        _initial("stripe7_complex", lat)


@pytest.mark.parametrize("bc_MPS", ["finite", "infinite"])
@pytest.mark.parametrize("name", ["Random", "stripe0", "stripe60"])
def test_charges_kept(bc_MPS, name):
    np.random.seed(0)
    bc = ("periodic" if bc_MPS == "infinite" else "open", "periodic")
    lat = BuildTriangularLattice(2, 6, SpinHalfSite("Sz"), bc_MPS, bc, "YC")
    real, psi = _initial(name, lat), _initial(name + "_complex", lat)
    assert real.dtype.kind == "f" and psi.dtype.kind == "c" and _max_imag(psi) > 1e-2
    assert MPSTwoSz(psi) == MPSTwoSz(real) == 0
    np.testing.assert_allclose(psi.norm_test(), 0, atol=1e-8)
    if name != "Random":
        for i in range(lat.N_sites):
            assert _virtual_parity(psi, i) == _virtual_parity(real, i)


def test_magnetized_random():
    np.random.seed(0)
    lat = BuildTriangularLattice(3, 4, SpinHalfSite("Sz"), "finite", ("open", "periodic"), "YC")
    assert MPSTwoSz(_initial("Random_complex", lat, abs_magz=2)) == 4


def _run(tmp_path, monkeypatch, name, Lx, Ly, bc, bc_MPS, **kwargs):
    case_dir = Path(tmp_path) / name
    case_dir.mkdir()
    monkeypatch.setattr(Main, "local", False)  # results in the working directory, no plt.show()
    monkeypatch.chdir(case_dir)
    TriangularJ1J2DMRG(Lx, Ly, bc, bc_MPS, geometry="YC", initial_state=name, ramp=False, **kwargs)
    Main.plt.close("all")
    return LoadPsi(case_dir, "psi_gs.pkl"), np.loadtxt(case_dir / "Energies.txt")[-1]


@pytest.mark.parametrize("name", ["Random", "Random_complex"])
def test_spontaneous_chirality(tmp_path, monkeypatch, name):
    """ YC 5 x 3, J2 = 0: the exact ground states of 2 S^z = -1 are a degenerate pair, with chiral superpositions """
    np.random.seed(1)
    psi, E = _run(tmp_path, monkeypatch, name, 5, 3, "open-periodic", "finite", J2=0.0, chi_max=128, max_sweeps=8)
    np.testing.assert_allclose(E, -7.84888688, atol=1e-6)  # exact diagonalization
    lat = BuildTriangularLattice(5, 3, SpinHalfSite("Sz"), "finite", ("open", "periodic"), "YC")
    chirality = np.abs([p["chirality"] for p in compute_chirality_map(psi, lat)]).max()
    if name == "Random":
        assert chirality < 1e-12
    else:
        assert 1e-3 < chirality < 0.0451  # the largest one in the exact ground space


def test_infinite_run_and_continuation(tmp_path, monkeypatch):
    """ iDMRG on YC4 from a complex start: the energy of the real start, whose ground state is not chiral here; the state
        and its continuation from file are complex """
    np.random.seed(0)
    args = (1, 4, "periodic-periodic", "infinite")
    _, E_real = _run(tmp_path, monkeypatch, "stripe0", *args, J2=0.1, chi_max=60, max_sweeps=8)
    psi, E = _run(tmp_path, monkeypatch, "stripe0_complex", *args, J2=0.1, chi_max=60, max_sweeps=8)
    # per site; at this chi the energies of different random circuits scatter by up to ~5e-7, also after 30 sweeps
    np.testing.assert_allclose(E, E_real, rtol=0, atol=2e-6)
    monkeypatch.setattr(Main, "chi_1", 20)  # a continuation asserts chi_1 < chi_2 < chi_max
    monkeypatch.setattr(Main, "chi_2", 40)
    cont, _ = _run(tmp_path, monkeypatch, "from_file", *args, J2=0.1, chi_max=60, max_sweeps=3,
                   initial_psi_dir=str(tmp_path / "stripe0_complex") + "/")
    for state in (psi, cont):
        assert state.dtype.kind == "c" and _max_imag(state) > 1e-6
