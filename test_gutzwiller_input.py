""" The cluster input of the Gutzwiller runs: CreateGutzwillerInput.py (case directories and gutz_condor_cases.txt, with
the memory request of each run) and its columns in JobUtilities/SendJobsGutzwiller.sub """
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

import ClusterInputConfigurations as CIC
from CreateGutzwillerInput import GutzwillerMemoryMB

CODE_DIR = Path(__file__).resolve().parent
HEADER = "Lx Ly chi_max flux geometry bc_MPS gs_manifold_index model_type norm_magz monopole_Q svd_min"


def _params(Lx=2, Ly=6, chi_max=20000, geometry="YC", bc_MPS="infinite", gutz_method="temfpy", sector_chi_max=None):
    return dict(Lx=str(Lx), Ly=str(Ly), chi_max=str(chi_max), geometry=geometry, bc_MPS=bc_MPS, gutz_method=gutz_method,
                sector_chi_max=sector_chi_max)


@pytest.mark.parametrize("kwargs, GB", [
    ({}, 3.2e-8 * 20000 ** 2 * 12 + 1),
    ({"geometry": "XC", "Ly": 3}, 3.2e-8 * 20000 ** 2 * 12 + 1),  # XC: two sites per unit cell
    # factorized: chi * chi0^2 per site, chi0 the input or its default (chi / 2 infinite, sqrt(chi) finite)
    ({"gutz_method": "factorized", "chi_max": 1000}, 1.6e-8 * 12 * 1000 * 500 ** 2 + 1),
    ({"gutz_method": "factorized", "chi_max": 1000, "sector_chi_max": "None"}, 1.6e-8 * 12 * 1000 * 500 ** 2 + 1),
    ({"gutz_method": "factorized", "chi_max": 1000, "sector_chi_max": "200"}, 1.6e-8 * 12 * 1000 * 200 ** 2 + 1),
    ({"gutz_method": "factorized", "chi_max": 10000, "bc_MPS": "finite", "Lx": 12}, 1.6e-8 * 72 * 10000 * 100 ** 2 + 1),
])
def test_memory(kwargs, GB):
    mem_MB = GutzwillerMemoryMB(_params(**kwargs))
    assert isinstance(mem_MB, int) and mem_MB == pytest.approx(1024 * GB, abs=1)


def test_input_file_to_submitted_jobs(tmp_path):
    """ the command line of the first step on an input file of different runs, then each line of the cases file through
        the queue, request_memory and arguments of the .sub, to the parser of the runner """
    (tmp_path / "input.txt").write_text(
        HEADER + " gutz_method sector_chi_max onsite_pairing\n"
        "2 6 5000 1.0 YC infinite 0 Z2piA 0.0 0 None temfpy None 0.05\n"
        "2 8 20000 1.0 YC infinite 0 Dirac 0.0 0 None temfpy None 0.0\n"
        "2 6 1000 1.0 YC infinite 0 Dirac 0.0 0 None factorized 300 0.0\n")
    subprocess.run([sys.executable, str(CODE_DIR / "CreateGutzwillerInput.py"), "Gutz_test/", "input.txt"], check=True,
                   cwd=tmp_path)
    lines = (tmp_path / "gutz_condor_cases.txt").read_text().splitlines()

    sub = (CODE_DIR / "JobUtilities" / "SendJobsGutzwiller.sub").read_text()
    queue = [name.strip() for name in re.search(r"^queue (.*) from", sub, re.M).group(1).split(",")]
    # one memory request, per job (condor takes the last of request_memory / RequestMemory)
    assert re.findall(r"^\s*request_?memory\s*=\s*(.*)$", sub, re.M | re.I) == ["$(mem_MB)"]
    arguments = re.search(r"^arguments = (.*)$", sub, re.M).group(1)

    cases = [dict(zip(queue, line.split(" "), strict=True)) for line in lines]
    GB = [3.2e-8 * 5000 ** 2 * 12 + 1, 3.2e-8 * 20000 ** 2 * 16 + 1, 1.6e-8 * 12 * 1000 * 300 ** 2 + 1]
    assert [int(case["mem_MB"]) for case in cases] == [pytest.approx(1024 * x, abs=1) for x in GB]
    for case in cases:
        assert case["case_folder_name"].startswith("Gutz_test/") and (tmp_path / case["case_folder_name"]).is_dir()
        argv = shlex.split(re.sub(r"\$\((\w+)\)", lambda m: case[m.group(1)], arguments))
        args = vars(CIC.build_parser(CIC.gutzwiller_input_params).parse_args(argv))
        assert args["chi_max"] == int(case["chi"]) and args["gutz_method"] == case["gutz_method"]
        assert args["onsite_pairing"] == float(case["onsite_pairing"]) and args["model_type"] == case["model_type"]


def test_other_cases_files_have_no_memory_column(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "input.txt").write_text("Lx Ly\n2 6\n")
    CIC.CreateTriangularCaseDirFromInputFile("r/", "input.txt", [("Lx", int), ("Ly", int)], [],
                                             lambda main_dir, Lx, Ly: f"{main_dir}{Lx}_{Ly}/", "cases.txt")
    assert (tmp_path / "cases.txt").read_text() == "2 6 r/2_6/\n"
