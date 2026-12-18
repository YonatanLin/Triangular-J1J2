"""Checks of OverlapRunner / JobUtilities/SubmitOverlap.sh with SU(2) DMRG run directories: the state of a run directory
with psi.jld2 is its U(1) export u1/ (SU2DMRG/export_u1.jl), loaded by SU2StateToTenpy.LoadSU2StateAsMPS. Uses the
small states of SU2DMRG/test/export_u1_cases.jl (julia, ~1 min with SU2DMRG precompiled), in mock run directories:
an SU(2) run (psi.jld2, u1/) against a tenpy run of the same state (psi_gs.pkl), two SU(2) runs against the overlap of
the SU(2) states, and the errors of an SU(2) run without u1/. Also the check that the two runs are on the same lattice
(OverlapRunner.CheckSameLattice): the lattice files of the DMRG and Gutzwiller runs, the lattice of an older Gutzwiller
run from its case dir name, and the errors of different lattices of the same number of sites or of an unknown one.

    python -m pytest test_overlap_runner_su2.py
"""
import json
import os
import pickle
import shutil
import subprocess
from pathlib import Path

import pytest

from OverlapRunner import CalculateOverlap, OverlapOutputFile
from SU2StateToTenpy import LoadSU2StateAsMPS
from SU2DMRG.export_geometry import BuildCorrelationsLattice, BuildLattice

CODE_DIR = Path(__file__).resolve().parent
JULIA = shutil.which("julia")


def FindBash():
    """ bash, on Windows Git's (the bash.exe of system32 is WSL's, without the Windows paths) """
    if os.name != "nt":
        return shutil.which("bash")
    git = shutil.which("git")
    if git is None:
        return None
    # git.exe is in Git/cmd or Git/bin, or in Git/mingw64/bin
    bash = next((d / "bin" / "bash.exe" for d in Path(git).resolve().parents[1:3] if (d / "bin" / "bash.exe").is_file()),
                None)
    return None if bash is None else str(bash)


BASH = FindBash()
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


def GeometryFile(name):
    """ the geometry of the state name of export_u1_cases.jl """
    return CODE_DIR / "SU2DMRG" / "geometries" / ("triangular_YC_finite_Lx3_Ly4.json" if name.startswith("finite")
                                                  else "triangular_YC_infinite_Lx2_Ly4.json")


def SU2RunDir(cases, name, parent, with_u1=True):
    """ a mock SU(2) DMRG run directory of the exported state name: geometry.json, psi.jld2 (empty) and u1/ (if
        with_u1) """
    run_dir = parent / f"su2_{name}{'' if with_u1 else '_no_u1'}"
    run_dir.mkdir()
    shutil.copy(GeometryFile(name), run_dir / "geometry.json")
    (run_dir / "psi.jld2").touch()
    if with_u1:
        shutil.copytree(cases[0] / name, run_dir / "u1")
    return run_dir


def TenpyRunDir(cases, name, parent, lattice="correlations", dir_name=None):
    """ a mock tenpy run directory with the exported state name as psi_gs.pkl, and its lattice: lattice.pkl of the
        correlations (a DMRG run, longer than the iMPS), mps_lattice.pkl ("mps", a Gutzwiller run), none (None), or
        lattice.pkl of the given (geometry, Lx, Ly) """
    run_dir = parent / (dir_name or f"tenpy_{name}")
    run_dir.mkdir(parents=True)
    with open(run_dir / "psi_gs.pkl", "wb") as f:
        pickle.dump(LoadSU2StateAsMPS(cases[0] / name), f)
    g = json.loads(GeometryFile(name).read_text())
    if lattice == "correlations":
        lat, fname = BuildCorrelationsLattice(g["lattice"], g["Lx"], g["Ly"], g["bc_MPS"]), "lattice.pkl"
    elif lattice == "mps":
        lat, fname = BuildLattice(g["lattice"], g["Lx"], g["Ly"], g["bc_MPS"]), "mps_lattice.pkl"
    elif lattice is not None:
        geometry, Lx, Ly = lattice
        lat, fname = BuildLattice(geometry, Lx, Ly, g["bc_MPS"]), "lattice.pkl"
    if lattice is not None:
        with open(run_dir / fname, "wb") as f:
            pickle.dump(lat, f)
    return run_dir


@pytest.mark.parametrize("name", ["finite_a", "infinite_a"])
def test_su2_with_tenpy_of_the_same_state(cases, name, tmp_path):
    su2_dir, tenpy_dir = SU2RunDir(cases, name, tmp_path), TenpyRunDir(cases, name, tmp_path)
    for dir1, dir2 in ((su2_dir, tenpy_dir), (tenpy_dir, su2_dir)):
        eta = CalculateOverlap(str(dir1), str(dir2))
        assert abs(eta - 1) < TOL, (dir1.name, dir2.name, eta)
    lines = Path(OverlapOutputFile(str(su2_dir), str(tenpy_dir))).read_text().splitlines()
    assert lines[0].startswith(f"psi1: {su2_dir / 'u1'} ")
    assert lines[1].startswith(f"psi2: {tenpy_dir / 'psi_gs.pkl'} ")


def test_su2_runs_against_their_su2_overlaps(cases, tmp_path):
    _, reference = cases
    for pair in reference["overlaps"]:
        dir_a, dir_b = (SU2RunDir(cases, pair[k], tmp_path) for k in ("a", "b"))
        eta = CalculateOverlap(str(dir_a), str(dir_b))
        assert abs(eta - complex(pair["re"], pair["im"])) < 1e-8, (pair, eta)


@pytest.mark.parametrize("name", ["finite_a", "infinite_a"])
def test_the_lattice_of_a_gutzwiller_run(cases, name, tmp_path):
    """ the mps_lattice.pkl of a Gutzwiller run, and for one without it the lattice of its case dir name """
    su2_dir = SU2RunDir(cases, name, tmp_path)
    bc_MPS = "finite" if name.startswith("finite") else "infinite"
    Lx = 3 if bc_MPS == "finite" else 2
    for lattice, dir_name in (("mps", None), (None, f"Z2_{bc_MPS}_Lx_{Lx}_Ly_4_chi_16_flux_1.0_YC_vpar_0")):
        tenpy_dir = TenpyRunDir(cases, name, tmp_path / str(lattice), lattice=lattice, dir_name=dir_name)
        assert abs(CalculateOverlap(str(su2_dir), str(tenpy_dir)) - 1) < TOL


def test_different_lattices_are_an_error(cases, tmp_path):
    """ the 12 sites of the finite YC Lx = 3, Ly = 4 state against a lattice of 12 sites of another shape """
    su2_dir = SU2RunDir(cases, "finite_a", tmp_path)
    for lattice in (("YC", 4, 3), ("XC", 2, 3)):
        tenpy_dir = TenpyRunDir(cases, "finite_a", tmp_path / lattice[0], lattice=lattice)
        with pytest.raises(AssertionError, match="different lattices or MPS orders"):
            CalculateOverlap(str(su2_dir), str(tenpy_dir))
        assert not Path(OverlapOutputFile(str(su2_dir), str(tenpy_dir))).exists()


def test_unknown_lattice_is_an_error(cases, tmp_path):
    su2_dir = SU2RunDir(cases, "finite_a", tmp_path)
    tenpy_dir = TenpyRunDir(cases, "finite_a", tmp_path, lattice=None)
    with pytest.raises(FileNotFoundError, match="the lattice of .* is unknown"):
        CalculateOverlap(str(su2_dir), str(tenpy_dir))


def test_su2_run_without_u1_is_an_error(cases, tmp_path):
    su2_dir = SU2RunDir(cases, "finite_a", tmp_path, with_u1=False)
    tenpy_dir = TenpyRunDir(cases, "finite_a", tmp_path)
    for dir1, dir2 in ((su2_dir, tenpy_dir), (tenpy_dir, su2_dir)):
        with pytest.raises(FileNotFoundError, match="u1_mps.json"):
            CalculateOverlap(str(dir1), str(dir2))
    assert not any(p.name.startswith("overlap_with") for p in (*su2_dir.iterdir(), *tenpy_dir.iterdir()))


def test_su2_run_with_a_psi_filename_is_an_error(cases, tmp_path):
    su2_dir, tenpy_dir = SU2RunDir(cases, "finite_a", tmp_path), TenpyRunDir(cases, "finite_a", tmp_path)
    with pytest.raises(AssertionError, match="SU\\(2\\) DMRG run"):
        CalculateOverlap(str(su2_dir), str(tenpy_dir), "psi_gs.pkl")


@pytest.mark.skipif(BASH is None, reason="no bash")
def test_submit_overlap_checks_the_u1_export(cases, tmp_path):
    """ SubmitOverlap.sh submits (a mock condor_submit) with the u1/ of the SU(2) runs, and refuses one without """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "condor_submit").write_text('#!/bin/bash\necho "condor_submit $*"\n', newline="\n")
    (bin_dir / "condor_submit").chmod(0o755)
    env = dict(os.environ, PATH=str(bin_dir) + os.pathsep + os.environ["PATH"])
    runs = tmp_path / "runs"
    runs.mkdir()
    su2_dir, tenpy_dir = SU2RunDir(cases, "finite_a", runs), TenpyRunDir(cases, "finite_a", runs)
    no_u1_dir = SU2RunDir(cases, "finite_a", runs, with_u1=False)

    def submit(dir1, dir2):
        return subprocess.run([BASH, (CODE_DIR / "JobUtilities" / "SubmitOverlap.sh").as_posix(), dir1.as_posix(),
                               dir2.as_posix(), "ovl", "mem=1000"], capture_output=True, text=True, env=env)

    for dir1, dir2 in ((su2_dir, tenpy_dir), (tenpy_dir, su2_dir)):
        result = submit(dir1, dir2)
        assert result.returncode == 0, result.stdout + result.stderr
        assert "SU(2) DMRG run, the U(1) state:" in result.stdout and "condor_submit " in result.stdout
    for dir1, dir2 in ((no_u1_dir, tenpy_dir), (tenpy_dir, no_u1_dir)):
        result = submit(dir1, dir2)
        assert result.returncode == 1 and "without the U(1) state" in result.stdout, result.stdout + result.stderr
        assert "condor_submit " not in result.stdout
