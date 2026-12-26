"""Checks of JobUtilities/SubmitOverlaps.py, an overlap job for each Gutzwiller run listed in a file, with a mock
condor_submit: the forms of the paths in the list, the arguments of the jobs, no job sent if a path is wrong, and the
same list read by OverlapVsTruncation.py.

    python -m pytest test_submit_overlaps.py
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from OverlapRunner import OverlapOutputFile

CODE_DIR = Path(__file__).resolve().parent
BASH = shutil.which("bash")
NAMES = [f"Dirac_infinite_Lx_2_Ly_8_chi_{chi}_flux_1.0_YC_vpar_1" for chi in (100, 200, 300, 400)]


def RunWithPsi(run_dir, fname="psi_gutzwiller.pkl", pkl_dir=None):
    for d in (run_dir, pkl_dir or run_dir):
        d.mkdir(parents=True, exist_ok=True)
    ((pkl_dir or run_dir) / fname).write_bytes(b"\x80")
    return run_dir


@pytest.fixture
def runs(tmp_path):
    """ (dmrg_dir, Gutzwiller directories), the pickles of the last two in their pklFiles_ siblings """
    dmrg_dir = RunWithPsi(tmp_path / "Lx_2_Ly_8_bc_pp_YC" / "infinite_init_chi_100", "psi_gs.pkl")
    gutz = tmp_path / "Gutz"
    return dmrg_dir, [RunWithPsi(gutz / name, pkl_dir=gutz / f"pklFiles_{name}" if i >= 2 else None)
                      for i, name in enumerate(NAMES)]


def Submit(tmp_path, dmrg_dir, lines, *args, newline="\n", fail_on=None):
    """ (completed process, arguments of the calls of the mock condor_submit, joined by |), which fails for the run fail_on """
    bin_dir, calls = tmp_path / "bin", tmp_path / "calls.txt"
    bin_dir.mkdir(exist_ok=True)
    fail = f'case "$*" in *{fail_on}*) exit 1;; esac\n' if fail_on else ""
    (bin_dir / "condor_submit").write_text(f'#!/bin/bash\n{fail}(IFS="|"; echo "$*") >> "{calls.as_posix()}"\n', newline="\n")
    (bin_dir / "condor_submit").chmod(0o755)
    env = dict(os.environ, PATH=os.pathsep.join([str(bin_dir), str(Path(BASH).parent), os.environ["PATH"]]))
    list_file = tmp_path / "list.txt"
    list_file.write_bytes(newline.join(lines).encode())   # no newline after the last line
    result = subprocess.run([sys.executable, str(CODE_DIR / "JobUtilities" / "SubmitOverlaps.py"), str(dmrg_dir),
                             str(list_file), *args], capture_output=True, text=True, env=env, cwd=tmp_path)
    return result, calls.read_text().splitlines() if calls.exists() else []


@pytest.mark.skipif(BASH is None, reason="no bash")
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_a_job_for_each_path(tmp_path, runs, newline):
    """ a directory (relative, with a trailing slash), an MPS file, a pklFiles_ directory and an MPS file in one """
    dmrg_dir, gutz = runs
    pkl_dirs = [d.parent / f"pklFiles_{d.name}" for d in gutz]
    lines = ["# YC8", f"{gutz[0].relative_to(tmp_path).as_posix()}/  ", "", str(gutz[1] / "psi_gutzwiller.pkl"),
             str(pkl_dirs[2]), str(pkl_dirs[3] / "psi_gutzwiller.pkl")]
    result, calls = Submit(tmp_path, dmrg_dir, lines, "--shift", "1", "mem=90000", newline=newline)
    assert result.returncode == 0 and "4 of 4 overlap jobs sent" in result.stdout, result.stdout + result.stderr
    assert len(calls) == 4
    for call, d in zip(calls, gutz):
        sub_file, *args = call.split("|")
        assert sub_file.endswith("SendJobsOverlap.sub")
        args = dict(arg.split("=", 1) for arg in args)
        assert args["dir1"].endswith("/Lx_2_Ly_8_bc_pp_YC/infinite_init_chi_100")
        assert args["dir2"].endswith(f"/Gutz/{d.name}")
        assert args["log_name"] == Path(OverlapOutputFile("", str(d), shift=True)).stem
        assert args["shift"] == "1" and args["mem"] == "90000"


@pytest.mark.skipif(BASH is None, reason="no bash")
def test_no_job_if_a_path_is_wrong(tmp_path, runs):
    dmrg_dir, gutz = runs
    empty = tmp_path / "Gutz" / "empty"
    empty.mkdir()
    (gutz[0] / "lattice.pkl").write_bytes(b"\x80")
    same_name = RunWithPsi(tmp_path / "Gutz_2" / NAMES[0])
    for lines, messages in (([gutz[0], tmp_path / "none", empty], ("line 2: no such file", "line 3: no MPS in")),
                            ([gutz[1], gutz[0] / "lattice.pkl"], ("is not the MPS of",)),
                            ([gutz[0], gutz[1], same_name], ("the same result file",)),
                            ([gutz[0], gutz[0]], ("the same result file",)),
                            (["# none", ""], ("no paths in",))):
        result, calls = Submit(tmp_path, dmrg_dir, [str(line) for line in lines])
        assert result.returncode != 0 and all(m in result.stderr for m in messages), result.stdout + result.stderr
        assert not calls
    result, calls = Submit(tmp_path, empty, [str(gutz[0])])
    assert result.returncode != 0 and "no MPS in" in result.stderr and not calls


@pytest.mark.skipif(BASH is None, reason="no bash")
def test_jobs_not_sent_are_reported(tmp_path, runs):
    dmrg_dir, gutz = runs
    result, calls = Submit(tmp_path, dmrg_dir, [str(d) for d in gutz], fail_on=NAMES[1])
    assert result.returncode != 0 and len(calls) == 3 and "3 of 4 overlap jobs sent" in result.stdout
    assert result.stderr.split("not sent:")[1].split() == [str(gutz[1])]


def test_overlap_vs_truncation_reads_the_list(tmp_path, runs):
    """ the list of the jobs as the argument of OverlapVsTruncation.py: the table from the results of the jobs """
    dmrg_dir, gutz = runs
    kept = "INFO    : 16 Schmidt vectors generated"
    for d, norm in zip(gutz, (0.99, 0.995, 0.999, 0.9995)):
        log = [kept, f"INFO    : Norm of Schmidt values: {norm}", kept]
        for i in range(31):   # the 32 fermion sites of a YC8 cell
            log += [f"INFO    : Site {i}", kept, f"INFO    : Norm of Schmidt values: {norm}"]
        log += ["INFO    : Site 31", "INFO    : Left deviation from unitary: 1.0e-06",
                "INFO    : Left Schmidt value mixing:   1.0e-06"]
        (d / "run.out").write_text("\n".join(log) + "\n")
        Path(OverlapOutputFile(str(dmrg_dir), str(d))).write_text(
            f"psi1: {dmrg_dir / 'psi_gs.pkl'} (bc=infinite, L=16, chi=100)\n"
            f"psi2: {d / 'psi_gutzwiller.pkl'} (bc=infinite, L=16, chi=100)\n"
            f"<psi1|psi2> = {norm}+0.0j, abs = {norm}, abs per site = 0.9 (per unit cell)\n")
    list_file = tmp_path / "list.txt"
    list_file.write_text("\n".join(str(d) for d in gutz[:3]) + f"\n{gutz[3].parent / ('pklFiles_' + gutz[3].name)}\n")
    result = subprocess.run([sys.executable, str(CODE_DIR / "OverlapVsTruncation.py"), str(dmrg_dir), str(list_file)],
                            capture_output=True, text=True, cwd=tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count("using ") == 4 and "from 4 runs" in result.stdout
    table = (dmrg_dir / "overlap_vs_truncation.csv").read_text()
    assert all(f"\n{name}," in table for name in NAMES)
