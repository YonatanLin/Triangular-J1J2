"""Checks of the --shift option of OverlapRunner / JobUtilities/SubmitOverlap.sh: <psi1|T|psi2>, T the translation of the
iMPS psi2 by one column (Ly MPS sites, MPS.roll_mps_unit_cell). Ly is read from the lattice of the psi2 run directory
(mps_lattice.pkl / lattice.pkl) and checked against its directory name (OverlapRunner.ColumnShiftLy); triangular YC
iMPS only. Small random iMPS (Lx = 2, Ly = 3) in mock DMRG and Gutzwiller run directories; psi2 is psi1 rolled back
by one column, so that <psi1|T|psi2> = 1 and <psi1|psi2> is not. Also the errors of a finite MPS, other geometries
(XC, helical YC, Kagome), a lattice that disagrees with its directory name, and the --shift parsing of SubmitOverlap.sh.

    python -m pytest test_overlap_shift.py
"""
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from tenpy.networks.mps import MPS
from tenpy.networks.site import SpinHalfSite

from OverlapRunner import CalculateOverlap, OverlapOutputFile, ShiftByOneColumn
from SU2DMRG.export_geometry import BuildCorrelationsLattice, BuildLattice
from test_overlap_runner_su2 import BASH

CODE_DIR = Path(__file__).resolve().parent
LX, LY = 2, 3
TOL = 1e-10
DMRG_PARAMS_DIR = "init_Random_conserve_1_J2_0.0_chi_8_maxsweeps_10"


def RandomIMPS(L, seed=0):
    """ a random iMPS of L Sz conserving spin 1/2 sites (chi 4), not invariant under the translation by a column """
    np.random.seed(seed)
    sites = [SpinHalfSite(conserve="Sz")] * L
    psi = MPS.from_random_unitary_evolution(sites, 4, ["up", "down"] * (L // 2), bc="infinite")
    psi.canonical_form()
    return psi


def RolledBack(psi, Ly=LY):
    """ psi translated by one column to the left: rolled by Ly, it is psi again """
    psi = psi.copy()
    psi.roll_mps_unit_cell(-Ly)
    return psi


@pytest.fixture(scope="module")
def states():
    """ (psi1, psi2): psi2 = psi1 translated by one column to the left """
    psi1 = RandomIMPS(LX * LY)
    return psi1, RolledBack(psi1)


def Pickle(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def DMRGRunDir(parent, psi, geometry="YC", Ly=LY, bc_MPS="infinite", lat=None, tag=""):
    """ a mock DMRG run dir Lx_<Lx>_Ly_<Ly>_bc_pp_<geometry>/<bc_MPS>_init_...: psi_gs.pkl and lattice.pkl (the
        correlations lattice of geometry, or lat) """
    run_dir = parent / f"Lx_{LX}_Ly_{Ly}_bc_pp_{geometry}" / f"{bc_MPS}_{DMRG_PARAMS_DIR}{tag}"
    Pickle(psi, run_dir / "psi_gs.pkl")
    Pickle(BuildCorrelationsLattice(geometry, LX, Ly, bc_MPS) if lat is None else lat, run_dir / "lattice.pkl")
    return run_dir


def GutzwillerRunDir(parent, psi, geometry="YC", lat="mps"):
    """ a mock Gutzwiller run dir (Main.GutzwillerCaseDirName): psi_gutzwiller.pkl and mps_lattice.pkl ("mps": that of
        geometry YC / XC, None: none, as the older runs, else the lattice lat) """
    run_dir = parent / f"Dirac_infinite_Lx_{LX}_Ly_{LY}_chi_16_flux_0.0_{geometry}_vpar_0"
    Pickle(psi, run_dir / "psi_gutzwiller.pkl")
    if lat is not None:
        Pickle(BuildLattice(geometry, LX, LY, "infinite") if lat == "mps" else lat, run_dir / "mps_lattice.pkl")
    return run_dir


def HelicalLattice():
    from Main import BuildTriangularLattice
    from Gutzwiller import TriangularCylinderBC
    return BuildTriangularLattice(LX, LY, SpinHalfSite(conserve="Sz"), "infinite",
                                  bc=TriangularCylinderBC("infinite", "YC", helical=True), geometry="YC")


def test_shift_is_a_column_translation(states, tmp_path):
    """ psi2 of a DMRG run, of a Gutzwiller run with its mps_lattice.pkl and of an older one without: <psi1|T|psi2> = 1,
        <psi1|psi2> is not, each written to its own file """
    psi1, psi2 = states
    dir1 = DMRGRunDir(tmp_path / "a", psi1)
    for dir2 in (DMRGRunDir(tmp_path / "b", psi2), GutzwillerRunDir(tmp_path / "c", psi2),
                 GutzwillerRunDir(tmp_path / "d", psi2, lat=None)):
        eta = CalculateOverlap(str(dir1), str(dir2))
        eta_T = CalculateOverlap(str(dir1), str(dir2), shift=True)
        assert abs(eta_T - 1) < TOL, (dir2, eta_T)
        assert abs(eta) < 1 - 1e-3, (dir2, eta)
        # |eta|: the phase per unit cell depends on the gauge (canonical_form when loaded)
        assert abs(abs(eta) - abs(psi1.overlap(psi2, understood_infinite=True))) < TOL
        lines = Path(OverlapOutputFile(str(dir1), str(dir2), shift=True)).read_text().splitlines()
        assert lines[2] == f"T: psi2 shifted by one column, Ly = {LY} MPS sites to the right"
        assert lines[3].startswith("<psi1|T|psi2> = ")
        plain = Path(OverlapOutputFile(str(dir1), str(dir2))).read_text()
        assert "<psi1|psi2> = " in plain and "shifted" not in plain


def test_shift_by_one_column_rolls_the_unit_cell(states):
    psi1, psi2 = states
    ShiftByOneColumn(psi2 := psi2.copy(), LY)
    assert abs(psi1.overlap(psi2, understood_infinite=True) - 1) < TOL
    with pytest.raises(AssertionError, match="not whole columns of Ly = 4"):
        ShiftByOneColumn(psi1.copy(), 4)


def test_shift_of_a_finite_mps_is_an_error(tmp_path):
    sites = [SpinHalfSite(conserve="Sz")] * (LX * LY)
    psi = MPS.from_product_state(sites, ["up", "down"] * (LX * LY // 2), bc="finite")
    with pytest.raises(AssertionError, match="needs an infinite MPS"):
        ShiftByOneColumn(psi.copy(), LY)
    dir1, dir2 = (DMRGRunDir(tmp_path / k, psi, bc_MPS="finite") for k in "ab")
    with pytest.raises(AssertionError, match="needs an infinite MPS, .*lattice.pkl is finite"):
        CalculateOverlap(str(dir1), str(dir2), shift=True)
    assert abs(CalculateOverlap(str(dir1), str(dir2)) - 1) < TOL  # without the shift


def test_shift_of_other_geometries_is_an_error(states, tmp_path):
    """ XC, the helical YC cylinder (YC<Ly>-1) and Kagome """
    psi1, psi2 = states
    xc = DMRGRunDir(tmp_path / "xc", psi2, geometry="XC")
    with pytest.raises(ValueError, match="triangular YC cylinder only, .* is XC"):
        CalculateOverlap(str(DMRGRunDir(tmp_path / "xc1", psi1, geometry="XC")), str(xc), shift=True)
    helical = GutzwillerRunDir(tmp_path / "helical", psi2, geometry=f"YC{LY}-1", lat=HelicalLattice())
    with pytest.raises(ValueError, match=f"triangular YC cylinder only, .* is YC{LY}-1"):
        CalculateOverlap(str(DMRGRunDir(tmp_path / "a", psi1)), str(helical), shift=True)
    from Main import BuildKagomeLattice
    kagome_lat = BuildKagomeLattice(1, 2, SpinHalfSite(conserve="Sz"), "infinite", bc=("periodic", "periodic"))
    kagome = tmp_path / "kagome" / "Kagome_Lx_1_Ly_2_bc_pp" / f"infinite_{DMRG_PARAMS_DIR}"
    Pickle(kagome_lat, kagome / "lattice.pkl")
    with pytest.raises(ValueError, match="no triangular geometry and Ly in the name"):
        CalculateOverlap(str(DMRGRunDir(tmp_path / "a", psi1, tag="_k")), str(kagome), shift=True)
    kagome_named_yc = DMRGRunDir(tmp_path / "kagome_yc", psi2, lat=kagome_lat)
    with pytest.raises(ValueError, match="is Kagome with Ly = 2, the directory name .* YC with Ly = 3"):
        CalculateOverlap(str(DMRGRunDir(tmp_path / "a", psi1, tag="_ky")), str(kagome_named_yc), shift=True)


def test_shift_with_a_lattice_unlike_its_directory_name_is_an_error(states, tmp_path):
    psi1, psi2 = states
    dir1 = DMRGRunDir(tmp_path / "a", psi1)
    wrong_Ly = DMRGRunDir(tmp_path / "b", psi2, Ly=4, lat=BuildCorrelationsLattice("YC", LX, LY, "infinite"))
    with pytest.raises(ValueError, match="is YC with Ly = 3, the directory name Lx_2_Ly_4_bc_pp_YC YC with Ly = 4"):
        CalculateOverlap(str(dir1), str(wrong_Ly), shift=True)
    wrong_geometry = GutzwillerRunDir(tmp_path / "c", psi2, lat=BuildLattice("XC", LX, LY, "infinite"))
    with pytest.raises(ValueError, match="is XC with Ly = 3, the directory name .* YC with Ly = 3"):
        CalculateOverlap(str(dir1), str(wrong_geometry), shift=True)
    for d in (wrong_Ly, wrong_geometry):
        assert not Path(OverlapOutputFile(str(dir1), str(d), shift=True)).exists()


def test_command_line_shift(states, tmp_path):
    """ the arguments of JobUtilities/SendJobsOverlap.sub: dir1 dir2 auto auto --shift 0|1 """
    psi1, psi2 = states
    dir1, dir2 = DMRGRunDir(tmp_path / "a", psi1), GutzwillerRunDir(tmp_path / "b", psi2)
    for shift in (0, 1):
        result = subprocess.run([sys.executable, str(CODE_DIR / "OverlapRunner.py"), str(dir1), str(dir2), "auto",
                                 "auto", "--shift", str(shift)], capture_output=True, text=True, cwd=CODE_DIR)
        assert result.returncode == 0, result.stdout + result.stderr
        assert Path(OverlapOutputFile(str(dir1), str(dir2), shift=bool(shift))).exists()
    result = subprocess.run([sys.executable, str(CODE_DIR / "OverlapRunner.py"), str(dir1), str(dir2), "--shift", "2"],
                            capture_output=True, text=True, cwd=CODE_DIR)
    assert result.returncode != 0 and "invalid choice" in result.stderr


SHORT_RUN_NAMES = {
    "infinite_init_stripe60_conserve_1_J2_0.125_chi_3000_maxsweeps_30_mix_0":
        "init_stripe60_conserve_1_J2_0.125_chi_3000_maxsweeps_30_mix_0",
    "Dirac_infinite_Lx_2_Ly_6_chi_3000_flux_0.0_YC_vpar_1": "Dirac_chi_3000_flux_0.0_vpar_1",
    "Dirac_finite_Lx_16_Ly_4_chi_2000_flux_1.0_XC": "Dirac_chi_2000_flux_1.0",
    "Dirac_infinite_Lx_2_Ly_6_chi_3000_flux_0.0_YC6-1_vpar_1": "Dirac_chi_3000_flux_0.0_YC6-1_vpar_1",  # helical: kept
    "Dirac_infinite_Lx_2_Ly_6_chi_600_flux_0.0_YC_guessLx_12": "Dirac_chi_600_flux_0.0_guessLx_12",
    "SU2_infinite_J2_0.125_sector_0_D_2000_iters_20": "SU2_J2_0.125_sector_0_D_2000_iters_20",
    "infinite_Lx_2_Ly_6_YC": "infinite_Lx_2_Ly_6_YC",  # nothing else in it: the full name
    "run2": "run2"}


@pytest.mark.skipif(BASH is None, reason="no bash")
def test_output_and_log_names(tmp_path):
    """ the result file and the log of SubmitOverlap.sh (a mock condor_submit): the same name, without the Lx, Ly, bc_MPS
        and geometry of dir2 """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "condor_submit").write_text('#!/bin/bash\necho "condor_submit $*"\n', newline="\n")
    (bin_dir / "condor_submit").chmod(0o755)
    env = dict(os.environ, PATH=str(bin_dir) + os.pathsep + os.environ["PATH"])
    dir1 = tmp_path / "run1"
    dir1.mkdir()
    for i, (name, short) in enumerate(SHORT_RUN_NAMES.items()):
        dir2 = tmp_path / name
        dir2.mkdir()
        shift = i % 2
        expected = f"overlap_{short}" + "_shifted" * shift
        assert OverlapOutputFile(str(dir1), f"{dir2}/", shift=bool(shift)) == os.path.join(str(dir1), f"{expected}.txt")
        result = subprocess.run([BASH, (CODE_DIR / "JobUtilities" / "SubmitOverlap.sh").as_posix(), dir1.as_posix(),
                                 f"{dir2.as_posix()}/", "--shift", str(shift)], capture_output=True, text=True, env=env)
        assert result.returncode == 0, result.stdout + result.stderr
        assert f" log_name={expected} " in result.stdout, result.stdout


@pytest.mark.skipif(BASH is None, reason="no bash")
def test_submit_overlap_shift_argument(tmp_path):
    """ SubmitOverlap.sh passes --shift to a mock condor_submit as shift=<0|1> (default 0), with the other arguments,
        and refuses another value or a missing one """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "condor_submit").write_text('#!/bin/bash\necho "condor_submit $*"\n', newline="\n")
    (bin_dir / "condor_submit").chmod(0o755)
    env = dict(os.environ, PATH=str(bin_dir) + os.pathsep + os.environ["PATH"])
    dir1, dir2 = tmp_path / "run1", tmp_path / "run2"
    dir1.mkdir()
    dir2.mkdir()

    def submit(*args):
        return subprocess.run([BASH, (CODE_DIR / "JobUtilities" / "SubmitOverlap.sh").as_posix(), dir1.as_posix(),
                               dir2.as_posix(), *args], capture_output=True, text=True, env=env)

    for args, shift in (((), 0), (("--shift", "1"), 1), (("mem=1000", "--shift", "1", "cpus=4"), 1),
                        (("--shift=1",), 1), (("--shift", "0", "mem=1000"), 0)):
        result = submit(*args)
        assert result.returncode == 0, result.stdout + result.stderr
        submitted = result.stdout.strip().splitlines()[-1]
        assert submitted.startswith("condor_submit ") and f" shift={shift}" in submitted, submitted
        assert "--shift" not in submitted
        assert f" log_name=overlap_run2{'_shifted' * shift} " in submitted + " ", submitted
        for arg in args:
            if "=" in arg and not arg.startswith("--"):
                assert f" {arg}" in submitted, submitted
    for args, message in ((("--shift", "2"), "--shift is 0 or 1, not: 2"), (("--shift",), "--shift needs a value"),
                          (("--shift=yes",), "--shift is 0 or 1, not: yes")):
        result = submit(*args)
        assert result.returncode == 1 and message in result.stdout, result.stdout + result.stderr
        assert "condor_submit " not in result.stdout
