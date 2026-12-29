import re
import sys
from pathlib import Path

from PostProcess import (IsSupportedPostProcessType, SUPPORTED_POST_PROCESS_TYPES, PARENT_DIR_POST_PROCESS_TYPES,
                         SPIN_CORRELATIONS_LX, CHIRALITY_CORRELATIONS_LX)


_VPAR_BOTH_TAG = re.compile(r"_vpar_both(?=_|$)")


def VirtualParitySectorDirs(case_dir):
    """
    The case dirs holding the results of the job that ran in case_dir: case_dir itself, but for a Gutzwiller job run with
    virtual_parity 'both' its _vpar_0 and _vpar_1 siblings, in which it saved the projected states (the _vpar_both dir
    has only the run log). A missing sibling (a failed sector) is skipped with a warning.
    """
    case_dir = Path(case_dir)
    if not _VPAR_BOTH_TAG.search(case_dir.name):
        return [case_dir]
    sector_dirs = [case_dir.parent / _VPAR_BOTH_TAG.sub(f"_vpar_{parity}", case_dir.name, count=1) for parity in (0, 1)]
    for sector_dir in sector_dirs:
        if not sector_dir.is_dir():
            print(f"warning: {sector_dir} of {case_dir.name} not found, skipped")
    return [sector_dir for sector_dir in sector_dirs if sector_dir.is_dir()]


def WritePostProcessCondorCases(parent_dir, post_process_type, condor_cases_filename="postprocess_condor_cases.txt"):
    """
    Write the condor input of the post-process jobs: a line "<results_dir> <post_process_type>" for every case dir
    (containing run.log) under parent_dir, one condor job per line, a virtual_parity 'both' Gutzwiller case dir giving
    its _vpar_0 and _vpar_1 siblings (VirtualParitySectorDirs); for PARENT_DIR_POST_PROCESS_TYPES a single line
    with results_dir = parent_dir/, the job going over its case dirs itself. results_dir is written as
    parent_dir/<case>/ with parent_dir exactly as given, so give it relative to the cluster root (SendJobsPostProcess.sub
    uses root_dir/results_dir).
    """
    if not IsSupportedPostProcessType(post_process_type):
        raise ValueError(
            f"Unsupported post process type: {post_process_type}. "
            f"Supported types: {sorted(SUPPORTED_POST_PROCESS_TYPES)}, {SPIN_CORRELATIONS_LX}_<Lx>, "
            f"{CHIRALITY_CORRELATIONS_LX}_<Lx>")
    parent_dir_str = str(parent_dir).replace("\\", "/").rstrip("/")
    if post_process_type in PARENT_DIR_POST_PROCESS_TYPES:  # a single job, over the case dirs of parent_dir
        results_dirs = [f"{parent_dir_str}/"]
    else:
        case_dirs = sorted({sector_dir for p in Path(parent_dir).rglob("run.log")
                            for sector_dir in VirtualParitySectorDirs(p.parent)})
        results_dirs = [f"{parent_dir_str}/{case_dir.relative_to(parent_dir).as_posix()}/" for case_dir in case_dirs]
    with open(condor_cases_filename, "w") as f:
        for results_dir in results_dirs:
            f.write(f"{results_dir} {post_process_type}\n")
    print(f"wrote {len(results_dirs)} cases to {condor_cases_filename}")


if __name__ == "__main__":
    # python CreatePostProcessInput.py <parent_dir> <post_process_type> [<condor_cases_filename>]
    WritePostProcessCondorCases(*sys.argv[1:4])
