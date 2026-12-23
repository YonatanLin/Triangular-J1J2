"""
The nematicity J1_e2 of the triangular DMRG runs (Main.TriangularJ1J2DMRG): the case directory names, input files and
continuations, the geometries that refuse it, and that the run and its site_energies post-process use the Hamiltonian
with J1_e2 (against exact diagonalization). The model itself is tested in test_j1e2_ramp.py.
"""
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from tenpy.algorithms.exact_diag import ExactDiag
from tenpy.networks.site import SpinHalfSite

import Main
from ClusterInputConfigurations import (CreateTriangularCaseDirFromInputFile, build_parser, dmrg_input_params,
                                        dmrg_params_excluded_from_dirname, kagome_dmrg_input_params)
from Main import (BuildTriangularLattice, CreateTriangularCaseDir, GenerateJ1J2SpinModel, J1e2FromDirName,
                  TriangularDMRGSpec, TriangularJ1J2CaseDirName)

CODE_DIR = Path(Main.__file__).parent
HEADER = "Lx Ly bc bc_MPS initial_state conserve J2 geometry chi_max max_sweeps norm_magz initial_psi_dir Delz"


def _name(geometry="YC", **kwargs):
    return "".join(TriangularJ1J2CaseDirName(6, 4, ("open", "periodic"), "finite", "Random", 1, 0.1, geometry, 400, 10,
                                             0.0, **kwargs))


@pytest.mark.parametrize("J1_e2", [None, "None", 1, 1.0, "1.0"])
def test_default_is_the_isotropic_run(J1_e2):
    for geometry in ("YC", "XC"):
        assert _name(geometry, J1_e2=J1_e2) == _name(geometry)
        assert TriangularDMRGSpec(geometry, J1_e2=J1_e2).J1_e2 is None
    assert J1e2FromDirName(_name()) == 1.0


@pytest.mark.parametrize("J1_e2", [1.2, "0.85", 1e-05, -0.5])
@pytest.mark.parametrize("Delz", [1.0, 0.7])
def test_dir_name_round_trip(J1_e2, Delz):
    name = _name(J1_e2=J1_e2, Delz=Delz, mixer=False)
    assert "_J1e2_" in name
    assert J1e2FromDirName(name) == float(J1_e2)
    assert Main.DelzFromDirName(name) == Delz


def test_refused_off_plain_yc():
    with pytest.raises(ValueError, match="only for the YC"):
        _name("XC", J1_e2=1.2)
    with pytest.raises(ValueError, match="only for the YC"):  # before the results directory or the lattice
        Main.TriangularJ1J2DMRG(2, 4, "periodic-periodic", "infinite", geometry="XC", J1_e2=1.2)
    with pytest.raises(ValueError, match="J1_e2 = 0"):
        _name(J1_e2=0.0)
    helical = BuildTriangularLattice(2, 4, SpinHalfSite("Sz"), "infinite", ("periodic", -1), "YC")
    with pytest.raises(ValueError, match="helical"):
        GenerateJ1J2SpinModel(0.1, 1.0, helical, J1_e2=1.2)
    GenerateJ1J2SpinModel(0.1, 1.0, helical)  # isotropic: as before
    with pytest.raises(TypeError):
        Main.KagomeJ1J2DMRG(2, 2, "open-periodic", "finite", J1_e2=1.2)
    assert "J1_e2" not in [p[0] for p in kagome_dmrg_input_params]


def _read_cases(path):
    """ the cases with the names of the queue of SendJobs.sub """
    sub = (CODE_DIR / "JobUtilities" / "SendJobs.sub").read_text()
    queue = [name.strip() for name in re.search(r"^queue (.*) from", sub, re.M).group(1).split(",")]
    assert queue == [{"chi_max": "chi"}.get(p[0], p[0]) for p in dmrg_input_params] + ["case_folder_name"]
    assert "--J1_e2 $(J1_e2)" in sub
    return [dict(zip(queue, line.split(" "), strict=True)) for line in path.read_text().splitlines()]


def _cases(tmp_path, header, line):
    (tmp_path / "input.txt").write_text(f"{header}\n{line}\n")
    CreateTriangularCaseDirFromInputFile("res/", "input.txt", dmrg_input_params, dmrg_params_excluded_from_dirname,
                                         CreateTriangularCaseDir, "condor_cases.txt")
    return _read_cases(tmp_path / "condor_cases.txt")


def test_input_file_and_continuation(tmp_path, monkeypatch):
    from CreateTriangularJ1J2DMRGContRuns import AddTriangularCaseDirsToCondorCases

    monkeypatch.chdir(tmp_path)
    line = "2 6 periodic-periodic infinite stripe0 1 0.125 YC 3000 20 0.0 None 1.0"
    old, = _cases(tmp_path, HEADER, line)  # an input file without the column
    new, = _cases(tmp_path, HEADER + " J1_e2", line + " 1.2")
    assert old["J1_e2"] == "1.0" and "J1e2" not in old["case_folder_name"]
    assert new["J1_e2"] == "1.2" and "_J2_0.125_J1e2_1.2_chi_3000_" in new["case_folder_name"]

    AddTriangularCaseDirsToCondorCases("res", condor_cases_file="cont.txt", chi_input="4000", root_dir="/root")
    cont = {case["J1_e2"]: case for case in _read_cases(tmp_path / "cont.txt")}
    assert set(cont) == {"1.0", "1.2"}
    for J1_e2, case in cont.items():
        assert case["chi"] == "4000" and case["J2"] == "0.125" and case["initial_state"] == "from_file"
        assert J1e2FromDirName(case["case_folder_name"]) == float(J1_e2)

    args = build_parser(dmrg_input_params).parse_args(
        [s for p in dmrg_input_params for s in (f"--{p[0]}", new[{"chi_max": "chi"}.get(p[0], p[0])])])
    assert args.J1_e2 == 1.2


@pytest.mark.parametrize("J1_e2", [1.0, 1.5])
def test_dmrg_run_against_ed(tmp_path, monkeypatch, J1_e2):
    """ YC 3 x 4: the DMRG energy is the exact one of H(J1_e2), so are the site energies of the post-process """
    from JiangAnalysis import AnalyzeCaseAsJiang, _case_title
    from PostProcess import DMRG_BULK_ENERGY_FILE, SITE_ENERGIES, PostProcessResults
    from ResultsIO import LoadPsi

    Lx, Ly, J2 = 3, 4, 0.1
    case_dir = Path(CreateTriangularCaseDir(str(tmp_path) + "/", Lx, Ly, ("open", "periodic"), "finite", "Random", True,
                                            J2, "YC", 64, 12, 0.0, J1_e2=J1_e2))
    monkeypatch.setattr(Main, "local", False)  # results in the working directory, no plt.show()
    monkeypatch.chdir(case_dir)
    Main.TriangularJ1J2DMRG(Lx, Ly, "open-periodic", "finite", geometry="YC", conserve=True, initial_state="Random",
                            J2=J2, chi_max=64, max_sweeps=12, ramp=False, J1_e2=J1_e2)
    lat = BuildTriangularLattice(Lx, Ly, SpinHalfSite("Sz"), "finite", ("open", "periodic"), "YC")

    def ground_energy(J1_e2):
        ed = ExactDiag.from_H_mpo(GenerateJ1J2SpinModel(J2, 1.0, lat, J1_e2=J1_e2)[0].H_MPO, charge_sector=[0],
                                   max_size=2e7)
        ed.build_full_H_from_mpo()
        ed.full_diagonalization()
        return ed.E.min()

    E = np.loadtxt(case_dir / "Energies.txt")[-1]
    np.testing.assert_allclose(E, ground_energy(J1_e2), atol=1e-6)
    if J1_e2 != 1.0:
        assert abs(E - ground_energy(1.0)) > 0.1

    PostProcessResults(str(case_dir), SITE_ENERGIES)
    (_, _, E_site, _), = np.loadtxt(case_dir / DMRG_BULK_ENERGY_FILE, ndmin=2)
    np.testing.assert_allclose(E_site, E / (Lx * Ly), atol=1e-7)

    AnalyzeCaseAsJiang(LoadPsi(case_dir, "psi_gs.pkl"), case_dir, J2s=[J2], correlation_row=False)
    assert (case_dir / "energies_vs_J2.txt").exists() == (J1_e2 == 1.0)  # an energy of the isotropic model
    assert ("e_2" in _case_title(case_dir)) == (J1_e2 != 1.0)
    plt.close("all")
