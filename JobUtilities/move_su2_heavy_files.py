"""
Moves the heavy files of the SU(2) DMRG runs (SU2DMRG/run_su2_dmrg.jl) out of their run directories and leaves
relative symlinks in their place, as move_pkl_files.py does for the pickle files of the tenpy runs: a copy of the
results without the heavyFiles_* directories has the light results only (results.json, run.out, the correlation
files and figures, geometry.json, ...).

    python move_su2_heavy_files.py [base_dir]

base_dir (default: the current directory) is searched for run directories (SU2_*, at any depth); the heavy files of
<lattice_dir>/<run_dir> go to <lattice_dir>/heavyFiles_<run_dir>:
    psi.jld2   the MPS: the checkpoint of the run, and the init of runs continuing it
    u1/        the U(1) export of the final state (u1_mps.bin, u1_mps.json)
Nothing is deleted or overwritten: a heavy file whose destination exists already is left in place (reported as a
conflict), and a u1/ without u1_mps.json (an export being written, or killed) is left until the next time. Safe to
run again: what is a symlink already is skipped, and new heavy files (e.g. u1/ of a run that finished since) are
moved.
Runs can be moved at any time, also while running or held: run_su2_dmrg.jl reads its checkpoint through the symlink
and writes psi.jld2 and u1/ to where the symlinks point, so a restarted job continues from the moved checkpoint and
keeps its heavy files in heavyFiles_<run_dir>.
"""
import os
import shutil
import sys
from pathlib import Path

RUN_PREFIX = "SU2_"
HEAVY_PREFIX = "heavyFiles_"
HEAVY_FILES = ("psi.jld2", "u1")


def MoveRunHeavyFiles(run_dir):
    """ moves the heavy files of one run directory; returns the number moved """
    run_dir = Path(run_dir)
    heavy_dir = run_dir.parent / (HEAVY_PREFIX + run_dir.name)
    moved = 0
    for name in HEAVY_FILES:
        src, dst = run_dir / name, heavy_dir / name
        if src.is_symlink() or not src.exists():  # moved already, or not written (yet)
            continue
        if name == "u1" and not (src / "u1_mps.json").is_file():
            print(f"[SKIP] {src}: no u1_mps.json (an export being written, or killed)")
            continue
        if dst.exists() or dst.is_symlink():
            print(f"[CONFLICT] both {src} and {dst} exist: left as they are")
            continue
        heavy_dir.mkdir(exist_ok=True)
        shutil.move(str(src), str(dst))
        try:
            # relative: the link still works after the lattice directory moves (with its heavyFiles_* directory)
            src.symlink_to(os.path.relpath(str(dst), str(run_dir)), target_is_directory=dst.is_dir())
        except OSError:
            shutil.move(str(dst), str(src))  # no symlink: put it back
            raise
        print(f"  moved {run_dir.name}/{name} -> {heavy_dir.name}/{name}")
        moved += 1
    return moved


def MoveSU2HeavyFiles(base_dir="."):
    """ the heavy files of all the run directories under base_dir (or base_dir itself, a run directory) """
    base_dir = Path(base_dir)
    if base_dir.name.startswith(RUN_PREFIX):
        run_dirs = [base_dir]
    else:
        run_dirs = []
        for dirpath, dirnames, _ in os.walk(str(base_dir)):  # doesn't follow symlinks
            run_dirs += [Path(dirpath) / d for d in dirnames if d.startswith(RUN_PREFIX)]
            # no runs inside runs or inside the heavy files
            dirnames[:] = [d for d in dirnames if not d.startswith((RUN_PREFIX, HEAVY_PREFIX))]
    moved = sum(MoveRunHeavyFiles(d) for d in sorted(run_dirs))
    print(f"{len(run_dirs)} run directories, {moved} heavy files moved")
    return moved


if __name__ == "__main__":
    MoveSU2HeavyFiles(sys.argv[1] if len(sys.argv) > 1 else ".")
