"""Checks of the python / condor side of the SU(2) Kagome DMRG (KagomeSU2, julia; its own tests are in KagomeSU2/test):

- export_kagome_geometry.py: the exported bonds of the tenpy model are those of the geometry files the julia tests
  validate against exact diagonalization (KagomeSU2/geometries), and the J1 / J2 bonds are told apart.
- CreateKagomeSU2Input.py: case directory names, memory requests, the cases file (one geometry.json per case
  directory, D lists with "-", absolute init paths) and the input checks.
- The cases file, SendJobsKagomeSU2.sub and RunKagomeSU2.sh agree on the columns / arguments, and RunKagomeSU2.sh
  passes them on to julia (run with a fake julia).
"""
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from CreateKagomeSU2Input import (CONDOR_CASES_FILENAME, INPUT_HEADER, CreateKagomeSU2Input, SU2CaseDirName,
                                  SU2DMRGMemoryMB)
from KagomeSU2.export_kagome_geometry import ExportKagomeGeometry

CODE_DIR = Path(__file__).resolve().parent
GEOMETRIES = CODE_DIR / "KagomeSU2" / "geometries"
SUB_FILE = CODE_DIR / "JobUtilities" / "SendJobsKagomeSU2.sub"
WRAPPER = CODE_DIR / "JobUtilities" / "RunKagomeSU2.sh"
BASH = shutil.which("bash")


def WriteInput(path, lines, header=INPUT_HEADER):
    path.write_text("\n".join([" ".join(header)] + lines) + "\n")


@pytest.mark.parametrize("Lx, Ly, bc_MPS", [(2, 2, "finite"), (4, 2, "finite"), (2, 4, "infinite")])
def test_export_matches_validated_geometries(tmp_path, Lx, Ly, bc_MPS):
    out = tmp_path / "geometry.json"
    ExportKagomeGeometry(Lx, Ly, bc_MPS, str(out))
    exported = json.loads(out.read_text())
    assert exported == json.loads((GEOMETRIES / f"kagome_{bc_MPS}_Lx{Lx}_Ly{Ly}.json").read_text())
    assert exported["N_sites"] == 3 * Lx * Ly
    nn = {(i, j) for i, j, _ in exported["bonds_nn"]}
    nnn = {(i, j) for i, j, _ in exported["bonds_nnn"]}
    assert nn and nnn and not (nn & nnn)
    assert all(i < j for i, j in nn | nnn)
    if bc_MPS == "infinite":
        # every site has 4 nn and 4 nnn bonds on the infinite kagome lattice
        assert sum(w for *_, w in exported["bonds_nn"]) == 2 * exported["N_sites"]
        assert sum(w for *_, w in exported["bonds_nnn"]) == 2 * exported["N_sites"]


def test_case_dir_names():
    assert SU2CaseDirName(2, 4, "infinite", -0.02, 1, 4000, 20, "None") == \
        "Kagome_Lx_2_Ly_4_bc_pp/SU2_infinite_J2_-0.02_sector_1_D_4000_iters_20"
    # the sector is an infinite MPS parameter only
    assert SU2CaseDirName(4, 2, "finite", 0.1, 0, 200, 4, "None") == "Kagome_Lx_4_Ly_2_bc_op/SU2_finite_J2_0.1_D_200_iters_4"
    assert SU2CaseDirName(2, 4, "infinite", 0.0, 0, 500, 10, "/a/psi.jld2").endswith("_init_from_file")
    assert SU2CaseDirName(2, 4, "infinite", -0.02, 0, 500, 10, "None") != \
        SU2CaseDirName(2, 4, "infinite", -0.02, 1, 500, 10, "None")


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
    WriteInput(tmp_path / "input.txt", ["2 4 infinite -0.02 0 500-1000-2000 20 1e-7 None",
                                        "2 4 infinite -0.02 1 500-1000-2000 20 1e-7 None",
                                        "2 4 infinite 0.02 1 3000 10 1e-8 old/psi.jld2",
                                        "4 2 finite 0.1 0 100-200 4 1e-7 None"])
    CreateKagomeSU2Input("SU2Runs/", "input.txt")

    lines = (tmp_path / CONDOR_CASES_FILENAME).read_text().splitlines()
    assert len(lines) == 4
    cases = [line.split() for line in lines]
    assert all(len(case) == 8 for case in cases)  # J2 sector D_list iters svd_min init mem_MB case_folder
    J2, sector, D_list, iters, svd_min, init, mem_MB, case_folder = cases[0]
    # condor splits queue items on commas, so the D lists keep their "-"
    assert (float(J2), sector, D_list, iters, float(svd_min), init) == (-0.02, "0", "500-1000-2000", "20", 1e-7, "None")
    assert int(mem_MB) == SU2DMRGMemoryMB(2000, 24, "infinite")
    assert case_folder == os.path.join("SU2Runs/", SU2CaseDirName(2, 4, "infinite", -0.02, 0, 2000, 20, "None"))
    assert cases[1][1] == "1" and cases[1][7] != cases[0][7]
    # the initial state as an absolute path, so the job finds it from its own directory
    assert cases[2][5] == str(tmp_path / "old" / "psi.jld2") and cases[2][7].endswith("_init_from_file")
    assert cases[2][2] == "3000"

    # every case directory has the geometry of its lattice
    for case, name in zip(cases, ["kagome_infinite_Lx2_Ly4.json"] * 3 + ["kagome_finite_Lx4_Ly2.json"]):
        geometry = json.loads((tmp_path / case[7] / "geometry.json").read_text())
        assert geometry == json.loads((GEOMETRIES / name).read_text())


@pytest.mark.parametrize("line, header", [
    ("2 4 infinite -0.02 0 500 20 1e-7 None", INPUT_HEADER[:-1] + ["initial"]),  # bad header
    ("2 4 infinite -0.02 0 500 20 1e-7", INPUT_HEADER),  # missing column
    ("2 4 infinite -0.02 2 500 20 1e-7 None", INPUT_HEADER),  # bad sector
    ("2 4 cylinder -0.02 0 500 20 1e-7 None", INPUT_HEADER),  # bad bc_MPS
    ("2 4 infinite -0.02 0 500 20 1e-7 missing/psi.jld2", INPUT_HEADER),  # no initial state
])
def test_create_input_rejects(tmp_path, monkeypatch, line, header):
    monkeypatch.chdir(tmp_path)
    WriteInput(tmp_path / "input.txt", [line], header)
    with pytest.raises(AssertionError):
        CreateKagomeSU2Input("SU2Runs/", "input.txt")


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
    usage = re.search(r"^#\s+RunKagomeSU2.sh (.*)$", WRAPPER.read_text(), re.M).group(1).split()
    assert len(arguments) == len(usage) == 10
    assert arguments == ["$(case_folder)/geometry.json", "$(J2)", "$(sector)", "$(D_list)", "$(iters)",
                         "$(svd_min)", "$(init)", "$(cpus)", "$(mem_MB)", "$(case_folder)"]
    assert usage[0] == "<geometry.json>" and usage[-1] == "<out_dir>"
    # the memory request of each job is its column of the cases file
    assert "request_memory = $(mem_MB)" in SUB_FILE.read_text()


def RunWrapper(tmp_path, args):
    """ runs RunKagomeSU2.sh with a fake julia that writes its arguments to julia_args.txt """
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
    assert julia_args[0] == "--project=" + (CODE_DIR / "KagomeSU2" / "cluster_env").as_posix()
    assert julia_args[1:4] == ["-t", "16", "--heap-size-hint=18000M"]  # 90% of the memory request
    assert julia_args[4] == (CODE_DIR / "KagomeSU2" / "run_kagome_su2.jl").as_posix()
    assert julia_args[5:] == ["/runs/case/geometry.json", "-0.02", "/runs/case", "--D", "500,1000,2000",
                              "--iters", "20", "--svd_min", "1e-07", "--sector", "1", "--blas_threads", "16"]


@pytest.mark.skipif(BASH is None, reason="no bash")
def test_wrapper_init_and_errors(tmp_path):
    _, julia_args = RunWrapper(tmp_path, ["/c/geometry.json", "0.1", "0", "3000", "10", "1e-08", "/old/psi.jld2",
                                          "8", "10000", "/c"])
    assert julia_args[-2:] == ["--init", "/old/psi.jld2"]
    (tmp_path / "julia_args.txt").unlink()
    # wrong number of arguments: julia isn't run
    result, julia_args = RunWrapper(tmp_path, ["/c/geometry.json", "0.1", "0"])
    assert result.returncode == 1 and julia_args is None
