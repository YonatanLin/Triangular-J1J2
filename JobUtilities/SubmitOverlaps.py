#!/usr/bin/env python
"""
Send an overlap job (SubmitOverlap.sh) of a DMRG run with each of the Gutzwiller runs listed in a file.
    python SubmitOverlaps.py <dmrg_dir> <list file> [--shift 0|1] [mem=<MB>] [cpus=<n>]   (as SubmitOverlap.sh)
The list file has a path per line, a run directory or its psi_gutzwiller.pkl (ResultsIO.ReadRunList). All of the paths
are checked before the first job is sent. The results are <dmrg_dir>/overlap_<run>.txt. When all of the jobs are done:
    python OverlapVsTruncation.py <dmrg_dir> <list file>
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

JOB_UTILITIES = Path(__file__).resolve().parent
sys.path.insert(0, str(JOB_UTILITIES.parent))
from OverlapRunner import IsSU2Run, OverlapOutputFile, SU2U1Dir
from ResultsIO import FindPsi, ReadRunList


def CheckedRuns(dmrg_dir, list_file):
    """ the run directories of list_file; raises if a state is missing or two runs have the same result file """
    if IsSU2Run(dmrg_dir):
        SU2U1Dir(dmrg_dir)
    elif FindPsi(dmrg_dir) is None:
        raise FileNotFoundError(f"no MPS in {dmrg_dir}")
    runs, run_of_result = ReadRunList(list_file), {}
    for run in runs:
        result = OverlapOutputFile(str(dmrg_dir), str(run))
        if result in run_of_result:
            raise ValueError(f"the same result file {result} for {run_of_result[result]} and {run}")
        run_of_result[result] = run
    return runs


def SubmitOverlaps(dmrg_dir, list_file, submit_args=()):
    runs = CheckedRuns(dmrg_dir, list_file)
    failed = []
    for run in runs:
        print(run, flush=True)
        command = [shutil.which("bash"), (JOB_UTILITIES / "SubmitOverlap.sh").as_posix(), Path(dmrg_dir).as_posix(),
                   run.as_posix(), *submit_args]
        if subprocess.run(command).returncode != 0:
            failed.append(str(run))
    print(f"{len(runs) - len(failed)} of {len(runs)} overlap jobs sent")
    if failed:
        sys.exit("\n".join(["not sent:"] + failed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dmrg_dir")
    parser.add_argument("list_file")
    args, submit_args = parser.parse_known_args()
    SubmitOverlaps(os.path.expanduser(args.dmrg_dir), args.list_file, submit_args)
