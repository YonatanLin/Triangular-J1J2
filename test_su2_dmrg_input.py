"""Checks of the python / condor side of the SU(2) J1J2 DMRG on the Kagome and triangular lattices (SU2DMRG, julia;
its own tests are in SU2DMRG/test):

- export_geometry.py: the exported bonds of the tenpy models are those of the geometry files the julia tests validate
  against exact diagonalization (SU2DMRG/geometries), every site has its 4 (Kagome) / 6 (triangular) nn and nnn bonds
  on an infinite cylinder, and the J1 / J2 bonds are told apart.
- CreateSU2DMRGInput.py: case directory names (the lattice directories of the tenpy runs), memory requests, the cases
  file (one geometry.json per case directory, D lists with "-", absolute init paths) and the input checks.
- The cases file, SendJobsSU2DMRG.sub and RunSU2DMRG.sh agree on the columns / arguments, and RunSU2DMRG.sh passes
  them on to julia (run with a fake julia).
"""
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from CreateSU2DMRGInput import CONDOR_CASES_FILENAME, INPUT_HEADER, CreateSU2DMRGInput, SU2CaseDirName, SU2DMRGMemoryMB
from SU2DMRG.export_geometry import ExportGeometry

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


def test_memory_request():
    Ds = [100, 1000, 4000, 8000]
    infinite = [SU2DMRGMemoryMB(D, 24, "infinite") for D in Ds]
    assert infinite == sorted(infinite) and len(set(infinite)) == len(Ds)
    assert infinite[0] >= 3500  # julia itself
    assert all(SU2DMRGMemoryMB(D, 24, "finite") < m for D, m in zip(Ds, infinite))
    # quadratic in D at large D
    assert (infinite[3] - infinite[0]) / (infinite[2] - infinite[0]) == pytest.approx(4, rel=0.05)
    assert all(isinstance(m, int) for m in infinite)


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
    assert int(mem_MB) == SU2DMRGMemoryMB(2000, 24, "infinite")
    assert case_folder == os.path.join("SU2Runs/", SU2CaseDirName("Kagome", 2, 4, "periodic-periodic", "infinite",
                                                                  -0.02, 0, 2000, 20, "None"))
    assert cases[1][1] == "1" and cases[1][7] != cases[0][7]
    # the initial state as an absolute path, so the job finds it from its own directory
    assert cases[2][5] == str(tmp_path / "old" / "psi.jld2") and cases[2][7].endswith("_init_from_file")
    assert cases[2][2] == "3000"
    # the memory request from the number of sites of each lattice
    assert int(cases[4][6]) == SU2DMRGMemoryMB(1000, 6, "infinite")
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


@pytest.mark.parametrize("line, header", [
    (LINE, INPUT_HEADER[:-1] + ["removed"]),  # bad header
    ("YC 2 4 periodic-periodic infinite 0.125 0 500 20 1e-7 None", INPUT_HEADER),  # missing column
    (LINE.replace("infinite 0.125 0", "infinite 0.125 2"), INPUT_HEADER),  # bad sector
    (LINE.replace("infinite", "cylinder"), INPUT_HEADER),  # bad bc_MPS
    (LINE.replace("YC", "Square"), INPUT_HEADER),  # bad lattice
    (LINE.replace("periodic-periodic", "open-twisted"), INPUT_HEADER),  # bad bc
    (LINE.replace("1e-7 None", "1e-7 missing/psi.jld2"), INPUT_HEADER),  # no initial state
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


def RunWrapper(tmp_path, args):
    """ runs RunSU2DMRG.sh with a fake julia that writes its arguments to julia_args.txt """
    fake_julia = tmp_path / "julia"
    fake_julia.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$(dirname "$0")/julia_args.txt"\n', newline="\n")
    fake_julia.chmod(0o755)
    env = dict(os.environ, JULIA=fake_julia.as_posix())
    result = subprocess.run([BASH, WRAPPER.as_posix()] + args, env=env, capture_output=True, text=True)
    args_file = tmp_path / "julia_args.txt"
    return result, (args_file.read_text().splitlines() if args_file.exists() else None)


@pytest.mark.skipif(BASH is None, reason="no bash")
def test_wrapper_passes_arguments_to_julia(tmp_path):
    result, julia_args = RunWrapper(tmp_path, ["/runs/case/geometry.json", "-0.02", "1", "500-1000-2000", "20",
                                               "1e-07", "None", "16", "20000", "/runs/case"])
    assert result.returncode == 0, result.stderr
    assert julia_args[0] == "--project=" + (CODE_DIR / "SU2DMRG" / "cluster_env").as_posix()
    assert julia_args[1:4] == ["-t", "16", "--heap-size-hint=18000M"]  # 90% of the memory request
    assert julia_args[4] == (CODE_DIR / "SU2DMRG" / "run_su2_dmrg.jl").as_posix()
    assert julia_args[5:] == ["/runs/case/geometry.json", "-0.02", "/runs/case", "--D", "500,1000,2000",
                              "--iters", "20", "--svd_min", "1e-07", "--sector", "1", "--blas_threads", "16"]
    for path in (CODE_DIR / "SU2DMRG" / "cluster_env" / "Project.toml", CODE_DIR / "SU2DMRG" / "run_su2_dmrg.jl"):
        assert path.is_file()


@pytest.mark.skipif(BASH is None, reason="no bash")
def test_wrapper_init_and_errors(tmp_path):
    _, julia_args = RunWrapper(tmp_path, ["/c/geometry.json", "0.1", "0", "3000", "10", "1e-08", "/old/psi.jld2",
                                          "8", "10000", "/c"])
    assert julia_args[-2:] == ["--init", "/old/psi.jld2"]
    (tmp_path / "julia_args.txt").unlink()
    # wrong number of arguments: julia isn't run
    result, julia_args = RunWrapper(tmp_path, ["/c/geometry.json", "0.1", "0"])
    assert result.returncode == 1 and julia_args is None
