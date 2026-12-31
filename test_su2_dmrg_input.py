"""Checks of the python / condor side of the SU(2) J1J2 DMRG on the Kagome and triangular lattices (SU2DMRG, julia;
its own tests are in SU2DMRG/test):

- export_geometry.py: the exported bonds of the tenpy models are those of the geometry files the julia tests validate
  against exact diagonalization (SU2DMRG/geometries), every site has its 4 (Kagome) / 6 (triangular) nn and nnn bonds
  on an infinite cylinder, and the J1 / J2 bonds are told apart.
- CreateSU2DMRGInput.py: case directory names (the lattice directories of the tenpy runs), memory requests, the cases
  file (one geometry.json per case directory, D lists with "-", absolute init paths) and the input checks.
- The cases file, SendJobsSU2DMRG.sub and RunSU2DMRG.sh agree on the columns / arguments, and RunSU2DMRG.sh passes
  them on to julia, then runs correlations_output.py (run with a fake julia and python).
- correlations_output.py: from the <S_i.S_j> matrix of a tenpy ground state, the same correlation outputs as the tenpy
  run (Main.J1J2CorrelationsOutput) on its correlations, whose xx / zz components are <S_i.S_j> / 3 (SU(2)).
"""
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from CreateSU2DMRGInput import CONDOR_CASES_FILENAME, INPUT_HEADER, CreateSU2DMRGInput, HoldWarning, \
    MPOBondDimensionSum, SU2CaseDirName, SU2DMRGMemoryMB
from Main import J1e2FromDirName
from SU2DMRG.export_geometry import BuildCorrelationsLattice, BuildLattice, ExportGeometry

CODE_DIR = Path(__file__).resolve().parent
GEOMETRIES = CODE_DIR / "SU2DMRG" / "geometries"
SUB_FILE = CODE_DIR / "JobUtilities" / "SendJobsSU2DMRG.sub"
WRAPPER = CODE_DIR / "JobUtilities" / "RunSU2DMRG.sh"
BASH = shutil.which("bash")

# (lattice, Lx, Ly, bc_MPS, remove_sites, geometry file, sites per unit cell, nn bonds per site)
GEOMETRY_CASES = [
    ("Kagome", 2, 2, "finite", None, "kagome_finite_Lx2_Ly2.json", 3, 4),
    ("Kagome", 4, 2, "finite", None, "kagome_finite_Lx4_Ly2.json", 3, 4),
    ("Kagome", 2, 4, "infinite", None, "kagome_infinite_Lx2_Ly4.json", 3, 4),
    ("YC", 3, 4, "finite", None, "triangular_YC_finite_Lx3_Ly4.json", 1, 6),
    ("YC", 3, 4, "finite", "edges", "triangular_YC_finite_Lx3_Ly4_rm_edges.json", 1, 6),
    ("XC", 2, 3, "finite", None, "triangular_XC_finite_Lx2_Ly3.json", 2, 6),
    ("YC", 2, 4, "infinite", None, "triangular_YC_infinite_Lx2_Ly4.json", 1, 6),
    ("YC", 1, 6, "infinite", None, "triangular_YC_infinite_Lx1_Ly6.json", 1, 6),
    ("XC", 1, 3, "infinite", None, "triangular_XC_infinite_Lx1_Ly3.json", 2, 6),
]


def WriteInput(path, lines, header=INPUT_HEADER):
    path.write_text("\n".join([" ".join(header)] + lines) + "\n")


@pytest.mark.parametrize("lattice, Lx, Ly, bc_MPS, remove_sites, name, n_unit_cell, z", GEOMETRY_CASES)
def test_export_matches_validated_geometries(tmp_path, lattice, Lx, Ly, bc_MPS, remove_sites, name, n_unit_cell, z):
    out = tmp_path / "geometry.json"
    ExportGeometry(lattice, Lx, Ly, bc_MPS, str(out), remove_sites=remove_sites, verbose=False)
    exported = json.loads(out.read_text())
    assert exported == json.loads((GEOMETRIES / name).read_text())
    assert exported["lattice"] == lattice and exported["remove_sites"] == remove_sites
    N_removed = 0 if remove_sites is None else 2
    assert exported["N_sites"] == n_unit_cell * Lx * Ly - N_removed
    assert len(exported["positions"]) == exported["N_sites"]
    nn = {(i, j) for i, j, _ in exported["bonds_nn"]}
    nnn = {(i, j) for i, j, _ in exported["bonds_nnn"]}
    assert nn and nnn and not (nn & nnn)
    assert all(i < j for i, j in nn | nnn)
    if bc_MPS == "infinite":
        # every site has z nn and z nnn bonds on the infinite lattice (Kagome 4, triangular 6), each bond counted once
        assert sum(w for *_, w in exported["bonds_nn"]) == z * exported["N_sites"] / 2
        assert sum(w for *_, w in exported["bonds_nnn"]) == z * exported["N_sites"] / 2
        assert all(0 <= i < exported["N_sites"] for i, _ in nn | nnn)
        # the correlations window of the tenpy runs: whole unit cells, in the MPS order of the iMPS
        N, Nc = exported["N_sites"], exported["N_sites_correlations"]
        assert Nc >= 2 * N and Nc % N == 0 and exported["Lx_correlations"] == Lx * Nc // N
        lat = BuildLattice(lattice, Lx, Ly, bc_MPS)
        lat_corr = BuildCorrelationsLattice(lattice, Lx, Ly, bc_MPS)
        assert lat_corr.N_sites == Nc
        for k in range(Nc):
            x, *rest = lat.mps2lat_idx(k % N)
            assert list(lat_corr.mps2lat_idx(k)) == [x + Lx * (k // N), *rest]
    else:
        assert exported["N_sites_correlations"] == exported["N_sites"] and exported["Lx_correlations"] == Lx


@pytest.mark.parametrize("Lx, Ly, bc_MPS, remove_sites, n_e2", [
    (3, 4, "finite", None, 12), (3, 4, "finite", "edges", None), (2, 6, "infinite", None, 12), (1, 6, "infinite", None, 6)])
def test_export_nematicity(tmp_path, Lx, Ly, bc_MPS, remove_sites, n_e2):
    """ J1_e2 multiplies the couplings of the nn bonds around the cylinder (both sites in one column), nothing else """
    def Export(J1_e2):
        return ExportGeometry("YC", Lx, Ly, bc_MPS, str(tmp_path / "geometry.json"), remove_sites=remove_sites,
                              verbose=False, J1_e2=J1_e2)
    isotropic, nematic = Export(None), Export(1.2)
    assert Export(1.0) == Export("None") == isotropic and "J1_e2" not in isotropic
    assert nematic.pop("J1_e2") == 1.2
    lat = BuildLattice("YC", Lx, Ly, bc_MPS, remove_sites=remove_sites)
    N = isotropic["N_sites"]

    def Column(i):
        return lat.mps2lat_idx(i % N)[0] + Lx * (i // N)
    expected = [[i, j, 1.2 if Column(i) == Column(j) else w] for i, j, w in isotropic["bonds_nn"]]
    np.testing.assert_allclose(nematic.pop("bonds_nn"), expected, rtol=0, atol=1e-14)
    assert n_e2 is None or sum(w == 1.2 for *_, w in expected) == n_e2  # one e2 bond per site
    isotropic.pop("bonds_nn")
    assert nematic == isotropic


@pytest.mark.parametrize("Lx, Ly, bc_MPS", [(3, 4, "finite"), (1, 6, "infinite"), (2, 4, "infinite")])
def test_nematic_geometry_files(tmp_path, Lx, Ly, bc_MPS):
    # those of the julia tests (there against exact diagonalization, MPSKit's generic MPO and tenpy's iDMRG)
    nematic = ExportGeometry("YC", Lx, Ly, bc_MPS, str(tmp_path / "geometry.json"), verbose=False, J1_e2=1.2)
    assert nematic == json.loads((GEOMETRIES / f"triangular_YC_{bc_MPS}_Lx{Lx}_Ly{Ly}_J1e2_1.2.json").read_text())


def test_nematicity_refused_off_yc_and_at_zero(tmp_path):
    for lattice, J1_e2 in [("Kagome", 1.2), ("XC", 1.2), ("YC", 0.0)]:
        with pytest.raises(ValueError, match="J1_e2"):
            ExportGeometry(lattice, 2, 4, "infinite", str(tmp_path / "geometry.json"), verbose=False, J1_e2=J1_e2)
        with pytest.raises(ValueError, match="J1_e2"):
            SU2CaseDirName(lattice, 2, 4, "default", "infinite", 0.1, 0, 500, 10, "None", J1_e2=J1_e2)


def test_triangular_bonds_longer_than_unit_cell():
    # the case the infinite MPO of SU2DMRG.j1j2_hamiltonian carries in several copies of a channel
    geometry = json.loads((GEOMETRIES / "triangular_YC_infinite_Lx1_Ly6.json").read_text())
    assert max(j - i for i, j, _ in geometry["bonds_nnn"]) > 2 * geometry["N_sites"]


def test_case_dir_names():
    assert SU2CaseDirName("Kagome", 2, 4, "periodic-periodic", "infinite", -0.02, 1, 4000, 20, "None") == \
        "Kagome_Lx_2_Ly_4_bc_pp/SU2_infinite_J2_-0.02_sector_1_D_4000_iters_20"
    # the sector is an infinite MPS parameter only; bc "default" is open-periodic for a finite MPS
    assert SU2CaseDirName("Kagome", 4, 2, "default", "finite", 0.1, 0, 200, 4, "None") == \
        "Kagome_Lx_4_Ly_2_bc_op/SU2_finite_J2_0.1_D_200_iters_4"
    # the triangular lattice directories of the tenpy runs (Main.TriangularGeometryDirName)
    assert SU2CaseDirName("YC", 18, 6, "open-periodic", "finite", 0.125, 0, 3000, 6, "None", "edges") == \
        "Lx_18_Ly_6_bc_op_YC_rm_edges/SU2_finite_J2_0.125_D_3000_iters_6"
    assert SU2CaseDirName("XC", 1, 3, ("periodic", "periodic"), "infinite", 0.1, 0, 500, 10, "None") == \
        "Lx_1_Ly_3_bc_pp_XC/SU2_infinite_J2_0.1_sector_0_D_500_iters_10"
    assert SU2CaseDirName("YC", 2, 6, "default", "infinite", 0.0, 0, 500, 10, "/a/psi.jld2").endswith(
        "_init_from_file")
    assert SU2CaseDirName("YC", 2, 6, "default", "infinite", 0.1, 0, 500, 10, "None") != \
        SU2CaseDirName("YC", 2, 6, "default", "infinite", 0.1, 1, 500, 10, "None")
    with pytest.raises(AssertionError):
        SU2CaseDirName("Kagome", 4, 2, "default", "finite", 0.1, 0, 200, 4, "None", "edges")
    # a description at the end of the run directory; None / "None": none
    assert SU2CaseDirName("YC", 18, 6, "open-periodic", "finite", 0.125, 0, 3000, 6, "/a/psi.jld2", "edges",
                          "from_D2000.v2") == \
        "Lx_18_Ly_6_bc_op_YC_rm_edges/SU2_finite_J2_0.125_D_3000_iters_6_init_from_file_from_D2000.v2"
    assert SU2CaseDirName("YC", 2, 6, "default", "infinite", 0.1, 0, 500, 10, "None", None, "None") == \
        SU2CaseDirName("YC", 2, 6, "default", "infinite", 0.1, 0, 500, 10, "None")
    for bad in ["a/b", "a,b", ""]:
        with pytest.raises(AssertionError):
            SU2CaseDirName("YC", 2, 6, "default", "infinite", 0.1, 0, 500, 10, "None", None, bad)


def test_memory_request():
    Ds = [100, 1000, 4000, 8000]
    infinite = [SU2DMRGMemoryMB(D, 24, "infinite") for D in Ds]
    assert infinite == sorted(infinite) and len(set(infinite)) == len(Ds)
    assert infinite[0] >= 3500  # julia itself
    # quadratic in D at large D
    assert (infinite[3] - infinite[0]) / (infinite[2] - infinite[0]) == pytest.approx(4, rel=0.05)
    assert all(isinstance(m, int) for m in infinite)
    # infinite: at least 1.3 times the peak memory measured at the final D: Kagome Lx 2 Ly 4 (24 sites, sum of the MPO
    # bond dimensions 362, J2 != 0), YC Lx 2 Ly 7 (14 sites, 138 / 224 at J2 = 0 / 1), YC Lx 2 Ly 8 (16 sites, 174 /
    # 288): the final stages of the runs of 2026-12-08 / 09 and the "logged" ones (D = 2000, 4000: maxrss of a
    # transient, see CreateSU2DMRGInput); within 20% of the highest of YC Ly 7 and 8 (J2 = 1: 49.0, 74.4 GB)
    measured = [(500, 24, 362, 4370.15), (1000, 24, 362, 6799.53), (10000, 24, 362, 87326.66),
                (6000, 14, 138, 41531.40), (6000, 14, 138, 41117.23), (6000, 14, 224, 43045.21),
                (6000, 14, 224, 49016.80), (8000, 16, 174, 62468.80), (8000, 16, 174, 57538.44),
                (8000, 16, 288, 67771.98), (8000, 16, 288, 74402.13)]
    for D, N_sites, mpo_dim_sum, maxrss_MB in measured:
        assert SU2DMRGMemoryMB(D, N_sites, "infinite", mpo_dim_sum) >= 1.3 * maxrss_MB, (D, N_sites, mpo_dim_sum)
    for D, N_sites, mpo_dim_sum, maxrss_MB in [(6000, 14, 224, 49016.80), (8000, 16, 288, 74402.13)]:
        assert SU2DMRGMemoryMB(D, N_sites, "infinite", mpo_dim_sum) <= 1.3 * 1.2 * maxrss_MB, (D, N_sites)
    # it depends on the size: the number of tensors (environments) times their MPO channels, at the same D
    assert SU2DMRGMemoryMB(8000, 16, "infinite", 174) < SU2DMRGMemoryMB(8000, 16, "infinite", 288) \
        < SU2DMRGMemoryMB(8000, 36, "infinite", 760)
    # ... but mostly through the two-site update, which doesn't: 10% for 224 (YC Ly 7, J2 = 1), 35% for 763
    assert SU2DMRGMemoryMB(6000, 14, "infinite", 224) / SU2DMRGMemoryMB(6000, 14, "infinite", 0) == \
        pytest.approx(1.1, abs=0.02)
    assert SU2DMRGMemoryMB(10000, 36, "infinite", 763) / SU2DMRGMemoryMB(10000, 36, "infinite", 0) == \
        pytest.approx(1.35, abs=0.03)
    # without the MPO: that of the J2 != 0 triangular YC Lx 2 cylinder, N_sites * (N_sites + 2), too large for the Kagome
    assert SU2DMRGMemoryMB(8000, 16, "infinite") == SU2DMRGMemoryMB(8000, 16, "infinite", 16 * 18)
    assert SU2DMRGMemoryMB(10000, 24, "infinite") > SU2DMRGMemoryMB(10000, 24, "infinite", 362)
    # finite: at least 1.3 times the peak memory measured on the YC Lx 24 Ly 6 cylinder (144 sites), J2 = 0.125 and 1,
    # and not much more than that of J2 = 0.125 (the larger)
    measured = {0.125: [(500, 4726.76), (1000, 6767.29), (2000, 13837.63)],
                1.0: [(500, 4410.81), (1000, 6498.67), (2000, 10306.32), (4000, 30021.62), (6000, 59461.39)]}
    for J2, points in measured.items():
        for D, maxrss_MB in points:
            assert SU2DMRGMemoryMB(D, 144, "finite") >= 1.3 * maxrss_MB, (J2, D)
    for D, maxrss_MB in measured[0.125]:
        assert SU2DMRGMemoryMB(D, 144, "finite") <= 1.3 * 1.05 * maxrss_MB, D
    finite = [SU2DMRGMemoryMB(D, 144, "finite") for D in Ds]
    assert finite == sorted(finite) and all(isinstance(m, int) for m in finite)
    # the D dependent part proportional to the number of sites
    assert SU2DMRGMemoryMB(4000, 72, "finite") < SU2DMRGMemoryMB(4000, 144, "finite")


def test_mpo_bond_dimension_sum(tmp_path):
    """ the sum over the bonds of the unit cell of the number of spin 1 channels (open sources) + 2, as the infinite MPO
        of SU2DMRG.j1j2_hamiltonian counts them (checked by hand on a chain, then on the cylinders of the runs) """
    # a chain of 2 sites, nn bonds 0-1 and 1-2 (site 0 of the next cell), nnn bonds 0-2 and 1-3: at J2 = 0 every bond
    # is crossed by one channel (2 + 1 each); at J2 != 0 by two (the source of the site left of the bond, and the one
    # of the other site of the cell before, whose partner 2 sites on lies beyond the bond right of site 0 / 1)
    chain = {"N_sites": 2, "bonds_nn": [[0, 1, 1.0], [1, 2, 1.0]], "bonds_nnn": [[0, 2, 1.0], [1, 3, 1.0]]}
    assert MPOBondDimensionSum(chain, 0.0) == 2 * 3
    assert MPOBondDimensionSum(chain, 1.0) == 2 * 4
    # the cylinders measured (YC Lx 2 Ly 7, 8, J2 = 0 / 1) and the Kagome Lx 2 Ly 4 (J2 != 0)
    for Ly, sums in [(7, (138, 224)), (8, (174, 288))]:
        out = tmp_path / f"yc{Ly}.json"
        geometry = ExportGeometry("YC", 2, Ly, "infinite", str(out), verbose=False)
        assert [MPOBondDimensionSum(geometry, J2) for J2 in (0.0, 1.0)] == list(sums)
        assert MPOBondDimensionSum(geometry, 0.125) == sums[1]  # the nnn bonds count for any J2 != 0
    kagome = json.loads((GEOMETRIES / "kagome_infinite_Lx2_Ly4.json").read_text())
    assert MPOBondDimensionSum(kagome, -0.02) == 362


def test_hold_warning():
    # held at 121600 MB (21716 MB used in the first hour), ran at 95104 MB
    assert HoldWarning(121600, "None") is not None
    assert HoldWarning(95104, "None") is None
    # from an initial state the first hour is at a larger D
    assert HoldWarning(121600, "/storage/psi.jld2") is None
    # the YC Ly 9 run (J2 = 1, MPO bond dimension sum 360) at D = 10000 from D = 500 would be held, the YC Ly 8 run at
    # D = 8000 (J2 = 0, 174) not
    assert HoldWarning(SU2DMRGMemoryMB(10000, 18, "infinite", 360), "None") is not None
    assert HoldWarning(SU2DMRGMemoryMB(8000, 16, "infinite", 174), "None") is None


def test_create_input(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "old").mkdir()
    shutil.copyfile(GEOMETRIES / "kagome_infinite_Lx2_Ly4.json", tmp_path / "old" / "psi.jld2")  # any existing file
    WriteInput(tmp_path / "input.txt", [
        "Kagome 2 4 periodic-periodic infinite -0.02 0 500-1000-2000 20 1e-7 None None",
        "Kagome 2 4 periodic-periodic infinite -0.02 1 500-1000-2000 20 1e-7 None None",
        "Kagome 2 4 periodic-periodic infinite 0.02 1 3000 10 1e-8 old/psi.jld2 None",
        "Kagome 4 2 open-periodic finite 0.1 0 100-200 4 1e-7 None None",
        "YC 1 6 periodic-periodic infinite 0.125 1 500-1000 20 1e-7 None None",
        "YC 3 4 open-periodic finite 0.125 0 100-200 4 1e-7 None edges",
        "XC 1 3 default infinite 0.1 0 400 10 1e-7 None None"])
    CreateSU2DMRGInput("SU2Runs/", "input.txt")

    lines = (tmp_path / CONDOR_CASES_FILENAME).read_text().splitlines()
    assert len(lines) == 7
    cases = [line.split() for line in lines]
    assert all(len(case) == 8 for case in cases)  # J2 sector D_list iters svd_min init mem_MB case_folder
    J2, sector, D_list, iters, svd_min, init, mem_MB, case_folder = cases[0]
    # condor splits queue items on commas, so the D lists keep their "-"
    assert (float(J2), sector, D_list, iters, float(svd_min), init) == (-0.02, "0", "500-1000-2000", "20", 1e-7, "None")
    kagome = json.loads((GEOMETRIES / "kagome_infinite_Lx2_Ly4.json").read_text())
    assert int(mem_MB) == SU2DMRGMemoryMB(2000, 24, "infinite", MPOBondDimensionSum(kagome, -0.02))
    assert case_folder == os.path.join("SU2Runs/", SU2CaseDirName("Kagome", 2, 4, "periodic-periodic", "infinite",
                                                                  -0.02, 0, 2000, 20, "None"))
    assert cases[1][1] == "1" and cases[1][7] != cases[0][7]
    # the initial state as an absolute path, so the job finds it from its own directory
    assert cases[2][5] == str(tmp_path / "old" / "psi.jld2") and cases[2][7].endswith("_init_from_file")
    assert cases[2][2] == "3000"
    # the memory request from the number of sites of each lattice (infinite: and the MPO of its bonds)
    yc6 = json.loads((GEOMETRIES / "triangular_YC_infinite_Lx1_Ly6.json").read_text())
    assert int(cases[4][6]) == SU2DMRGMemoryMB(1000, 6, "infinite", MPOBondDimensionSum(yc6, 0.125))
    assert int(cases[5][6]) == SU2DMRGMemoryMB(200, 10, "finite")
    assert cases[5][7] == os.path.join("SU2Runs/", "Lx_3_Ly_4_bc_op_YC_rm_edges/SU2_finite_J2_0.125_D_200_iters_4")

    # every case directory has the geometry of its lattice
    names = ["kagome_infinite_Lx2_Ly4.json"] * 3 + ["kagome_finite_Lx4_Ly2.json", "triangular_YC_infinite_Lx1_Ly6.json",
                                                    "triangular_YC_finite_Lx3_Ly4_rm_edges.json",
                                                    "triangular_XC_infinite_Lx1_Ly3.json"]
    for case, name in zip(cases, names):
        geometry = json.loads((tmp_path / case[7] / "geometry.json").read_text())
        assert geometry == json.loads((GEOMETRIES / name).read_text())


LINE = "YC 2 4 periodic-periodic infinite 0.125 0 500 20 1e-7 None None"


def test_create_input_defaults(tmp_path, monkeypatch):
    # None (or default) for bc, svd_min, init and remove_sites: the defaults
    monkeypatch.chdir(tmp_path)
    WriteInput(tmp_path / "input.txt", ["YC 3 4 None finite 0.125 0 100-200 4 None None None",
                                        "YC 3 4 default finite 0.125 0 100-200 4 1e-9 None edges"])
    CreateSU2DMRGInput("SU2Runs/", "input.txt")
    cases = [line.split() for line in (tmp_path / CONDOR_CASES_FILENAME).read_text().splitlines()]
    # svd_min None is passed on to the job as None, which leaves it to run_su2_dmrg.jl
    assert cases[0][4] == "None" and float(cases[1][4]) == 1e-9
    assert cases[0][7] == os.path.join("SU2Runs/", "Lx_3_Ly_4_bc_op_YC/SU2_finite_J2_0.125_D_200_iters_4")
    assert cases[1][7] == os.path.join("SU2Runs/", "Lx_3_Ly_4_bc_op_YC_rm_edges/SU2_finite_J2_0.125_D_200_iters_4")
    for case, name in zip(cases, ["triangular_YC_finite_Lx3_Ly4.json", "triangular_YC_finite_Lx3_Ly4_rm_edges.json"]):
        assert json.loads((tmp_path / case[7] / "geometry.json").read_text()) == \
            json.loads((GEOMETRIES / name).read_text())


def test_create_input_iters_per_D(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    WriteInput(tmp_path / "input.txt", ["YC 3 4 None finite 0.125 0 100-200-300 6-4-2 None None None",
                                        "YC 3 4 None finite 0.125 0 100-200-300 3-3-3 None None None"])
    CreateSU2DMRGInput("SU2Runs/", "input.txt")
    cases = [line.split() for line in (tmp_path / CONDOR_CASES_FILENAME).read_text().splitlines()]
    assert [case[3] for case in cases] == ["6-4-2", "3"]  # equal numbers: one
    # the run directory has the sweeps of the final D
    assert [os.path.basename(case[7]) for case in cases] == ["SU2_finite_J2_0.125_D_300_iters_2",
                                                             "SU2_finite_J2_0.125_D_300_iters_3"]


def test_create_input_descriptions(tmp_path, monkeypatch):
    # the same parameters from two initial states, told apart by the description column
    monkeypatch.chdir(tmp_path)
    for name in ["a", "b"]:
        (tmp_path / name).mkdir()
        (tmp_path / name / "psi.jld2").write_text("")
    WriteInput(tmp_path / "input.txt", [LINE.replace("1e-7 None", "1e-7 a/psi.jld2") + " from_a",
                                        LINE.replace("1e-7 None", "1e-7 b/psi.jld2") + " from_b",
                                        LINE + " None"], INPUT_HEADER + ["description"])
    CreateSU2DMRGInput("SU2Runs/", "input.txt")
    cases = [line.split() for line in (tmp_path / CONDOR_CASES_FILENAME).read_text().splitlines()]
    assert all(len(case) == 8 for case in cases)  # the cases file is unchanged: the description is in case_folder
    run_dirs = [os.path.basename(case[7]) for case in cases]
    assert run_dirs == ["SU2_infinite_J2_0.125_sector_0_D_500_iters_20_init_from_file_from_a",
                        "SU2_infinite_J2_0.125_sector_0_D_500_iters_20_init_from_file_from_b",
                        "SU2_infinite_J2_0.125_sector_0_D_500_iters_20"]
    assert [case[5] for case in cases] == [str(tmp_path / "a" / "psi.jld2"), str(tmp_path / "b" / "psi.jld2"), "None"]
    assert all((tmp_path / case[7] / "geometry.json").is_file() for case in cases)


def test_create_input_nematicity(tmp_path, monkeypatch):
    # J1_e2 in the directory name (None and 1: left out) and in the couplings of each run's own geometry.json
    monkeypatch.chdir(tmp_path)
    WriteInput(tmp_path / "input.txt", [LINE + " None", LINE + " 1.02", LINE + " 1.05"], INPUT_HEADER + ["J1_e2"])
    CreateSU2DMRGInput("SU2Runs/", "input.txt")
    cases = [line.split() for line in (tmp_path / CONDOR_CASES_FILENAME).read_text().splitlines()]
    assert all(len(case) == 8 for case in cases)  # the cases file is unchanged
    assert [os.path.basename(case[7]) for case in cases] == [
        "SU2_infinite_J2_0.125_sector_0_D_500_iters_20", "SU2_infinite_J2_0.125_J1e2_1.02_sector_0_D_500_iters_20",
        "SU2_infinite_J2_0.125_J1e2_1.05_sector_0_D_500_iters_20"]
    for case, J1_e2 in zip(cases, [1.0, 1.02, 1.05]):
        assert J1e2FromDirName(case[7]) == J1_e2
        geometry = json.loads((tmp_path / case[7] / "geometry.json").read_text())
        assert geometry.get("J1_e2", 1.0) == J1_e2
        assert sum(w for *_, w in geometry["bonds_nn"]) == pytest.approx(8 * (2 + J1_e2), abs=1e-12)

    # with a description; 1 is the isotropic run, so the same directory as None
    WriteInput(tmp_path / "input.txt", [LINE + " 1.02 a"], INPUT_HEADER + ["J1_e2", "description"])
    CreateSU2DMRGInput("SU2Runs/", "input.txt")
    case, = (tmp_path / CONDOR_CASES_FILENAME).read_text().splitlines()
    assert case.endswith("SU2_infinite_J2_0.125_J1e2_1.02_sector_0_D_500_iters_20_a")
    WriteInput(tmp_path / "input.txt", [LINE + " None", LINE + " 1"], INPUT_HEADER + ["J1_e2"])
    with pytest.raises(AssertionError, match="two runs"):
        CreateSU2DMRGInput("SU2Runs/", "input.txt")


@pytest.mark.parametrize("line, header", [
    (LINE + " 1.1 1.2", INPUT_HEADER + ["J1_e2", "J1_e2"]),  # a column twice
    ((LINE + " ") * 2, INPUT_HEADER),  # two lines' tokens on one line
    (LINE + "\n" + LINE, INPUT_HEADER),  # two runs in one directory
    (LINE + " x\n" + LINE + " x", INPUT_HEADER + ["description"]),  # the same description
    (LINE + " a,b", INPUT_HEADER + ["description"]),  # a comma (condor splits on it)
    (LINE.replace(" 20 ", " 20-10 "), INPUT_HEADER),  # 2 sweep numbers for 1 D
    (LINE.replace(" 20 ", " 0 "), INPUT_HEADER),  # no sweeps
    (LINE.replace(" 20 ", " 2.5 "), INPUT_HEADER),  # not an integer
    (LINE, INPUT_HEADER + ["description"]),  # missing description column
    (LINE, INPUT_HEADER[:-1] + ["removed"]),  # bad header
    ("YC 2 4 periodic-periodic infinite 0.125 0 500 20 1e-7 None", INPUT_HEADER),  # missing column
    (LINE.replace("infinite 0.125 0", "infinite 0.125 2"), INPUT_HEADER),  # bad sector
    (LINE.replace("infinite", "cylinder"), INPUT_HEADER),  # bad bc_MPS
    (LINE.replace("YC", "Square"), INPUT_HEADER),  # bad lattice
    (LINE.replace("periodic-periodic", "open-twisted"), INPUT_HEADER),  # bad bc
    (LINE.replace("1e-7 None", "1e-7 missing/psi.jld2"), INPUT_HEADER),  # no initial state
    (LINE.replace("1e-7", "small"), INPUT_HEADER),  # bad svd_min
    (LINE.replace("1e-7", "-1e-7"), INPUT_HEADER),  # negative svd_min
    (LINE.replace("YC 2 4", "YC 1 5"), INPUT_HEADER),  # odd unit cell
    ("Kagome 4 2 open-periodic finite 0.1 0 100 4 1e-7 None edges", INPUT_HEADER),  # no site removal on Kagome
])
def test_create_input_rejects(tmp_path, monkeypatch, line, header):
    monkeypatch.chdir(tmp_path)
    WriteInput(tmp_path / "input.txt", [line], header)
    with pytest.raises((AssertionError, ValueError)):
        CreateSU2DMRGInput("SU2Runs/", "input.txt")


def SubQueueAndArguments():
    sub = SUB_FILE.read_text()
    queue = re.search(r"^queue (.*) from", sub, re.M).group(1)
    arguments = re.search(r"^arguments = (.*)$", sub, re.M).group(1).split()
    return [name.strip() for name in queue.split(",")], arguments


def test_sub_file_matches_cases_and_wrapper():
    queue, arguments = SubQueueAndArguments()
    # the queue variables are the columns of the cases file, in order
    assert queue == ["J2", "sector", "D_list", "iters", "svd_min", "init", "mem_MB", "case_folder_name"]
    # the arguments are those of the wrapper's usage line
    usage = re.search(r"^#\s+RunSU2DMRG.sh (.*)$", WRAPPER.read_text(), re.M).group(1).split()
    assert len(arguments) == len(usage) == 10
    assert arguments == ["$(case_folder)/geometry.json", "$(J2)", "$(sector)", "$(D_list)", "$(iters)",
                         "$(svd_min)", "$(init)", "$(cpus)", "$(mem_MB)", "$(case_folder)"]
    assert usage[0] == "<geometry.json>" and usage[-1] == "<out_dir>"
    sub = SUB_FILE.read_text()
    # the memory request of each job is its column of the cases file, written by CreateSU2DMRGInput
    assert "request_memory = $(mem_MB)" in sub
    assert f"input_file = $(root_dir)/{CONDOR_CASES_FILENAME}" in sub
    assert re.search(r"^executable = .*/JobUtilities/RunSU2DMRG.sh$", sub, re.M)
    assert re.search(r"^cpus = 16$", sub, re.M)


def FakeExecutable(path, exit_code=0):
    """ a script that writes its arguments to <path>_args.txt and exits with exit_code """
    path.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$0_args.txt"\nprintf "%s" "$JULIA_DEPOT_PATH" > "$0_depot.txt"\n'
                    + f"exit {exit_code}\n", newline="\n")
    path.chmod(0o755)
    Path(str(path) + "_args.txt").unlink(missing_ok=True)
    return path


def ReadArgs(path):
    args_file = Path(str(path) + "_args.txt")
    return args_file.read_text().splitlines() if args_file.exists() else None


def RunWrapper(tmp_path, args, julia_exit_code=0, env_update=None):
    """ runs RunSU2DMRG.sh with a fake julia and python (and no julia setup script); returns the result and the
        arguments julia and python got (None if not run). env_update: changes of the job's environment (None values
        removed) """
    fake_julia = FakeExecutable(tmp_path / "julia", julia_exit_code)
    fake_python = FakeExecutable(tmp_path / "python")
    env = dict(os.environ, JULIA=fake_julia.as_posix(), PYTHON=fake_python.as_posix(),
               JULIA_SETUP=(tmp_path / "no_setup.sh").as_posix())
    for key, value in (env_update or {}).items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    result = subprocess.run([BASH, WRAPPER.as_posix()] + args, env=env, capture_output=True, text=True)
    return result, ReadArgs(fake_julia), ReadArgs(fake_python)


def test_wrapper_cluster_paths():
    # the julia setup script and the python of the tenpy runs on the cluster
    wrapper = WRAPPER.read_text()
    assert "JULIA_SETUP=${JULIA_SETUP:-/Local/ph_keselman/julia-1.10.4/bin/setup.sh}" in wrapper
    assert "PYTHON=${PYTHON:-/Local/ph_keselman/anaconda3/envs/tenpy/bin/python}" in wrapper
    # julia's depots are the setup script's only (the cluster admin's rule)
    for script in (WRAPPER, BENCHMARK):
        assert "DEPOT" not in script.read_text(), script


@pytest.mark.skipif(BASH is None, reason="no bash")
def test_wrapper_sources_julia_setup(tmp_path):
    # a setup script that puts julia on the PATH (the job has no JULIA), and records the arguments it got
    bin_dir = tmp_path / "julia_bin"
    bin_dir.mkdir()
    julia_on_path = FakeExecutable(bin_dir / "julia")
    setup = tmp_path / "setup.sh"
    # (the directory from bash itself: a windows path C:/... would break the PATH)
    setup.write_text('echo "$#" > "$(dirname "${BASH_SOURCE[0]}")/setup_nargs.txt"\n'
                     'export PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")/julia_bin" && pwd):$PATH"\n'
                     'export JULIA_DEPOT_PATH=/Local/shared/depot\n', newline="\n")
    args = ["/c/geometry.json", "0.1", "0", "3000", "10", "None", "None", "8", "10000", "/c"]
    result, _, python_args = RunWrapper(tmp_path, args, env_update={"JULIA": None, "JULIA_SETUP": setup.as_posix(),
                                                                    "HOME": "/home/me"})
    assert result.returncode == 0, result.stdout + result.stderr
    assert ReadArgs(julia_on_path)[6:9] == ["/c/geometry.json", "0.1", "/c"]
    assert python_args is not None
    # the setup script doesn't see the job's arguments
    assert (tmp_path / "setup_nargs.txt").read_text().strip() == "0"
    # julia gets the depots of the setup only (the cluster admin's rule: nothing in the home directory)
    assert Path(str(julia_on_path) + "_depot.txt").read_text() == "/Local/shared/depot"

    # no python (a wrong path): fails before the julia run
    julia_on_path = FakeExecutable(bin_dir / "julia")
    result, _, _ = RunWrapper(tmp_path, args, env_update={"JULIA": None, "JULIA_SETUP": setup.as_posix(),
                                                          "PYTHON": (tmp_path / "no_python").as_posix()})
    assert result.returncode == 1 and "no python" in result.stdout and ReadArgs(julia_on_path) is None


@pytest.mark.skipif(BASH is None, reason="no bash")
def test_wrapper_passes_arguments_to_julia(tmp_path):
    out_dir = (tmp_path / "case").as_posix()  # created by the wrapper
    geometry = out_dir + "/geometry.json"
    result, julia_args, python_args = RunWrapper(tmp_path, [geometry, "-0.02", "1", "500-1000-2000", "20", "1e-07",
                                                            "None", "16", "20000", out_dir])
    assert result.returncode == 0, result.stderr
    assert julia_args[0] == "--project=" + (CODE_DIR / "SU2DMRG" / "cluster_env").as_posix()
    # 2 julia threads x cpus / 2 BLAS threads, cpus / 2 GC threads; the heap size hint 90% of the memory request
    assert julia_args[1:5] == ["-t", "2", "--gcthreads=8", "--heap-size-hint=18000M"]
    assert julia_args[5] == (CODE_DIR / "SU2DMRG" / "run_su2_dmrg.jl").as_posix()
    assert julia_args[6:] == [geometry, "-0.02", out_dir, "--D", "500,1000,2000",
                              "--iters", "20", "--svd_min", "1e-07", "--sector", "1", "--blas_threads", "8"]
    # sweeps per D: "-" separated as the D list (condor splits queue items on commas)
    _, julia_args, python_args = RunWrapper(tmp_path, [geometry, "-0.02", "1", "500-1000-2000", "6-4-2", "1e-07",
                                                       "None", "16", "20000", out_dir])
    assert julia_args[julia_args.index("--iters") + 1] == "6,4,2"
    # then the correlation output from the julia run's spin_corr_x.csv
    script = CODE_DIR / "SU2DMRG" / "correlations_output.py"
    assert python_args == [script.as_posix(), out_dir]
    for path in (CODE_DIR / "SU2DMRG" / "cluster_env" / "Project.toml", CODE_DIR / "SU2DMRG" / "run_su2_dmrg.jl",
                 script):
        assert path.is_file()


@pytest.mark.skipif(BASH is None, reason="no bash")
def test_wrapper_init_and_errors(tmp_path):
    out_dir = (tmp_path / "case").as_posix()  # created by the wrapper
    geometry = out_dir + "/geometry.json"
    _, julia_args, _ = RunWrapper(tmp_path, [geometry, "0.1", "0", "3000", "10", "1e-08", "/old/psi.jld2", "8", "10000",
                                             out_dir])
    assert julia_args[-2:] == ["--init", "/old/psi.jld2"]
    # svd_min None: julia's default, no --svd_min
    result, julia_args, _ = RunWrapper(tmp_path, [geometry, "0.1", "0", "3000", "10", "None", "None", "8", "10000",
                                                  out_dir])
    assert result.returncode == 0, result.stderr
    assert "--svd_min" not in julia_args and "None" not in julia_args
    assert julia_args[6:] == [geometry, "0.1", out_dir, "--D", "3000", "--iters", "10", "--sector", "0",
                              "--blas_threads", "4"]
    # julia failed (e.g. killed over memory): the job fails, without the correlation output
    result, julia_args, python_args = RunWrapper(tmp_path, [geometry, "0.1", "0", "3000", "10", "1e-08", "None", "8",
                                                            "10000", out_dir], julia_exit_code=137)
    assert result.returncode == 137 and julia_args is not None
    # python ran at most the memory floor next to julia (killed when julia ends, maybe before it started)
    assert python_args is None or python_args[0].endswith("/JobUtilities/memory_floor.py")
    # one cpu: one julia, BLAS and GC thread
    _, julia_args, _ = RunWrapper(tmp_path, [geometry, "0.1", "0", "3000", "10", "None", "None", "1", "10000", out_dir])
    assert julia_args[1:4] == ["-t", "1", "--gcthreads=1"]
    assert julia_args[julia_args.index("--blas_threads") + 1] == "1"
    # wrong number of arguments: julia isn't run
    result, julia_args, python_args = RunWrapper(tmp_path, ["/c/geometry.json", "0.1", "0"])
    assert result.returncode == 1 and julia_args is None and python_args is None


def TenpyGroundStateCorrelations(lattice, Lx, Ly, bc_MPS, J2, chi):
    """ the correlations (CalculateSpinSpinCorrelationComponents) of the tenpy DMRG ground state on the correlations
        lattice of the tenpy runs, and the energy per site """
    from tenpy.algorithms import dmrg
    from tenpy.networks.mps import MPS
    from Main import GenerateJ1J2SpinModel
    from WaveFunctionProperties import CalculateSpinSpinCorrelationComponents

    lat = BuildLattice(lattice, Lx, Ly, bc_MPS)
    model = GenerateJ1J2SpinModel(J2, 1.0, lat)[0]
    psi = MPS.from_product_state(lat.mps_sites(), ["up", "down"] * (lat.N_sites // 2), bc=bc_MPS)
    info = dmrg.run(psi, model, {"trunc_params": {"chi_max": chi, "svd_min": 1e-12}, "mixer": True,
                                 "max_sweeps": 30, "max_E_err": 1e-12})
    corrs = CalculateSpinSpinCorrelationComponents(psi, BuildCorrelationsLattice(lattice, Lx, Ly, bc_MPS))
    E = info["E"] / (lat.N_sites if bc_MPS == "finite" else 1)
    return corrs, E


def ReadOutputs(results_dir):
    return {path.name: np.loadtxt(path, ndmin=2) for path in sorted(Path(results_dir).glob("*.csv"))}


def test_correlations_output_matches_tenpy_run(tmp_path):
    from Main import CorrelationsLattice, J1J2CorrelationsOutput, PlotLattice  # noqa: F401
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from SU2DMRG.correlations_output import SU2CorrelationsOutput
    from SU2DMRG.export_geometry import BuildLattice as BuildLatticeSU2, LatticeSpec

    # the 12 site YC cylinder of the julia ED test (E_ED = -6.215837489148 at J2 = 0.125): a singlet ground state
    corrs, E = TenpyGroundStateCorrelations("YC", 3, 4, "finite", 0.125, chi=64)
    assert E * 12 == pytest.approx(-6.215837489148, abs=1e-8)
    total = corrs["total"]
    # SU(2): <S^a_i S^b_j> = delta_ab <S_i.S_j> / 3, as correlations_output.py assumes
    np.testing.assert_allclose(corrs["xx"], total / 3, atol=1e-8)
    np.testing.assert_allclose(corrs["longitudinal"], total / 3, atol=1e-8)

    # the tenpy run's output
    tenpy_dir = tmp_path / "tenpy"
    tenpy_dir.mkdir()
    lat = BuildLatticeSU2("YC", 3, 4, "finite")
    fig_lat, _ = plt.subplots()
    J1J2CorrelationsOutput(LatticeSpec("YC"), lat, lat, corrs, fig_lat, str(tenpy_dir) + "/")

    # the SU(2) run's output: from <S_i.S_j> only, as run_su2_dmrg.jl writes it
    su2_dir = tmp_path / "su2"
    su2_dir.mkdir()
    ExportGeometry("YC", 3, 4, "finite", str(su2_dir / "geometry.json"), verbose=False)
    (su2_dir / "results.json").write_text(json.dumps({"options": {"J2": 0.125}}))
    np.savetxt(su2_dir / "spin_corr_x.csv", np.real(total))
    SU2CorrelationsOutput(str(su2_dir))

    tenpy_out, su2_out = ReadOutputs(tenpy_dir), ReadOutputs(su2_dir)
    assert set(su2_out) == set(tenpy_out) and len(su2_out) == 10
    for name in tenpy_out:
        np.testing.assert_allclose(su2_out[name], tenpy_out[name], atol=1e-7, err_msg=name)
    for name in ("momentum_space_correlations.png", "lattice.png", "lattice.pkl"):
        assert (su2_dir / name).is_file() and (tenpy_dir / name).is_file()


def test_correlations_output_infinite(tmp_path):
    from SU2DMRG.correlations_output import SU2CorrelationsOutput

    # an iMPS (YC4, Lx = 2): the correlations on the window of the tenpy runs, here 2 unit cells
    corrs, _ = TenpyGroundStateCorrelations("YC", 2, 4, "infinite", 0.125, chi=32)
    geometry = ExportGeometry("YC", 2, 4, "infinite", str(tmp_path / "geometry.json"), verbose=False)
    assert corrs["total"].shape == (geometry["N_sites_correlations"],) * 2 == (16, 16)
    (tmp_path / "results.json").write_text(json.dumps({"options": {"J2": 0.125}}))
    np.savetxt(tmp_path / "spin_corr_x.csv", np.real(corrs["total"]))
    SU2CorrelationsOutput(str(tmp_path))
    out = ReadOutputs(tmp_path)
    assert out["spin_corr_xx_x.csv"].shape == (16, 16)
    np.testing.assert_allclose(out["spin_corr_zz_x.csv"], out["spin_corr_x.csv"] / 3)
    assert (tmp_path / "momentum_space_correlations.png").is_file()

    # a correlation matrix of the wrong size (e.g. the unit cell only) is rejected
    np.savetxt(tmp_path / "spin_corr_x.csv", np.real(corrs["total"])[:8, :8])
    with pytest.raises(AssertionError):
        SU2CorrelationsOutput(str(tmp_path))


BENCHMARK = CODE_DIR / "JobUtilities" / "BenchmarkSU2Threads.sh"


@pytest.mark.skipif(BASH is None, reason="no bash")
def test_threads_benchmark(tmp_path):
    # a fake julia that appends its BLAS choice and arguments (one per line, then "@@") and prints the lines the summary
    # collects
    fake_julia = tmp_path / "julia"
    fake_julia.write_text('#!/bin/bash\nprintf "%s\\n" "SU2DMRG_BLAS=$SU2DMRG_BLAS" "$@" @@ >> "$0_calls.txt"\n'
                          'echo "julia threads: 1, GC threads: 1, BLAS threads: 16 (libmkl_rt.so)"\n'
                          'echo "DMRG2 cancel 1: err = 1e-6 time = 2 s"\n'
                          'echo "D = 2000: E/N = -0.5, 3 s, max RSS 100 MB"\n', newline="\n")
    fake_julia.chmod(0o755)
    psi = tmp_path / "psi.jld2"
    psi.write_text("state")
    out_dir = tmp_path / "bench"
    env = dict(os.environ, JULIA=fake_julia.as_posix(), JULIA_SETUP=(tmp_path / "no_setup.sh").as_posix())
    result = subprocess.run([BASH, BENCHMARK.as_posix(), psi.as_posix(), "/c/geometry.json", "0.125", "2000", "16",
                             "20000", out_dir.as_posix()], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert (out_dir / "psi_initial.jld2").read_text() == "state"  # a copy: a running job may overwrite psi.jld2
    calls = [call.strip("\n").split("\n") for call in (tmp_path / "julia_calls.txt").read_text().split("@@")][:-1]
    names = ["mkl_gc", "j2", "j4", "j8"]  # the default settings
    assert len(calls) == len(names)
    settings = [(call[0], call[call.index("-t") + 1], call[call.index("--blas_threads") + 1],
                 [a for a in call if a.startswith("--gcthreads")]) for call in calls]
    # julia x BLAS threads = the 16 cpus, cpus / 2 GC threads
    assert settings == [("SU2DMRG_BLAS=mkl", julia_threads, blas_threads, ["--gcthreads=8"])
                        for julia_threads, blas_threads in (("1", "16"), ("2", "8"), ("4", "4"), ("8", "2"))]
    for call, name in zip(calls, names):
        script = call.index((CODE_DIR / "SU2DMRG" / "run_su2_dmrg.jl").as_posix())
        assert call[script + 1:script + 4] == ["/c/geometry.json", "0.125", (out_dir / name).as_posix()]
        assert ["--D", "2000", "--iters", "1"] == call[call.index("--D"):call.index("--D") + 4]
        assert call[call.index("--init") + 1] == (out_dir / "psi_initial.jld2").as_posix()
        assert "--fresh" in call and "--no_corr" in call and "--heap-size-hint=18000M" in call
    summary = result.stdout.split("summary")[1]
    assert all(summary.count(line) == len(names) for line in ("julia threads:", "DMRG2 cancel 1", "D = 2000: E/N"))
    # a subset of the settings, one of the earlier ones (julia threads, block threads)
    result = subprocess.run([BASH, BENCHMARK.as_posix(), psi.as_posix(), "/c/geometry.json", "0.125", "2000", "16",
                             "20000", out_dir.as_posix()], env=dict(env, SETTINGS="blas1_blocks"),
                            capture_output=True, text=True)
    assert result.returncode == 0 and (tmp_path / "julia_calls.txt").read_text().count("@@") == len(names) + 1
    call = (tmp_path / "julia_calls.txt").read_text().split("@@")[-2].strip("\n").split("\n")
    assert call[0] == "SU2DMRG_BLAS=mkl" and call[call.index("-t") + 1] == "16" and "--block_threads" in call
