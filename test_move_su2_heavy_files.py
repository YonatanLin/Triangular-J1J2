"""Checks of JobUtilities/move_su2_heavy_files.py: the heavy files of the SU(2) runs move to heavyFiles_* with symlinks
in their place, nothing is lost, the run directories keep the light files, and a run continues from its moved
checkpoint (julia, SU2DMRG/run_su2_dmrg.jl, ~2 min with SU2DMRG precompiled). Needs symlinks (on Windows: Developer
Mode).

    python -m pytest test_move_su2_heavy_files.py
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR / "JobUtilities"))
from move_su2_heavy_files import MoveSU2HeavyFiles  # noqa: E402

JULIA = shutil.which("julia")
LIGHT_FILES = ["results.json", "run.out", "run.err", "spin_corr_x.csv", "geometry.json", "lattice.pkl"]


def SymlinksWork(tmp_path):
    try:
        (tmp_path / "link_probe").symlink_to("target_probe")
    except OSError:
        return False
    (tmp_path / "link_probe").unlink()
    return True


@pytest.fixture
def tmp(tmp_path):
    if not SymlinksWork(tmp_path):
        pytest.skip("no symlinks (on Windows: Developer Mode)")
    return tmp_path


def Contents(root, follow):
    """ {relative path: bytes} of the files under root: through the symlinks (what the paths give), or the files
        themselves (the symlinks not followed, listed as links) """
    files = {}
    for dirpath, dirnames, filenames in os.walk(str(root), followlinks=follow):
        for name in filenames + ([] if follow else [d for d in dirnames if os.path.islink(os.path.join(dirpath, d))]):
            path = Path(dirpath) / name
            rel = path.relative_to(root).as_posix()
            files[rel] = ("link", os.readlink(str(path))) if path.is_symlink() and not follow else path.read_bytes()
    return files


def MakeRun(run_dir, u1="complete", psi=True):
    run_dir.mkdir(parents=True)
    for name in LIGHT_FILES:
        (run_dir / name).write_bytes(f"{run_dir.name} {name}".encode())
    if psi:
        (run_dir / "psi.jld2").write_bytes(os.urandom(1000))
    if u1:
        (run_dir / "u1").mkdir()
        (run_dir / "u1" / "u1_mps.bin").write_bytes(os.urandom(2000))
        if u1 == "complete":
            (run_dir / "u1" / "u1_mps.json").write_text('{"N_sites": 4}')


def test_move_keeps_everything(tmp):
    root = tmp / "SU2DMRG_results"
    MakeRun(root / "Kagome_A" / "SU2_finite_D_100")
    MakeRun(root / "Kagome_A" / "SU2_infinite_D_100", u1="partial")  # an export being written: u1 stays
    MakeRun(root / "YC_B" / "SU2_finite_D_100")  # the same run name in another lattice directory
    MakeRun(root / "YC_B" / "SU2_finite_D_200", u1=None)  # still running: no export yet
    # a destination that exists already: nothing overwritten
    MakeRun(root / "YC_B" / "SU2_conflict", u1=None)
    (root / "YC_B" / "heavyFiles_SU2_conflict").mkdir()
    (root / "YC_B" / "heavyFiles_SU2_conflict" / "psi.jld2").write_bytes(b"older")
    before = Contents(root, follow=True)
    real_before = Contents(root, follow=False)

    assert MoveSU2HeavyFiles(root) == 6  # 4 psi.jld2 + 2 u1 (not the partial u1, not the conflict)
    # every path gives the same contents as before (through the symlinks); the new paths are in heavyFiles_*
    after = Contents(root, follow=True)
    assert {k: after[k] for k in before} == before
    assert all("heavyFiles_" in k for k in set(after) - set(before))
    # nothing removed or duplicated: the same files, moved
    real_after = Contents(root, follow=False)
    files = lambda contents: sorted(v for v in contents.values() if isinstance(v, bytes))
    assert files(real_after) == files(real_before)

    for lattice, run in [("Kagome_A", "SU2_finite_D_100"), ("YC_B", "SU2_finite_D_100")]:
        run_dir, heavy_dir = root / lattice / run, root / lattice / ("heavyFiles_" + run)
        for name in LIGHT_FILES:  # the light files stay, as files
            assert (run_dir / name).is_file() and not (run_dir / name).is_symlink()
        for name in ["psi.jld2", "u1"]:
            assert (run_dir / name).is_symlink() and not (heavy_dir / name).is_symlink()
            assert os.readlink(str(run_dir / name)) == os.path.join("..", "heavyFiles_" + run, name)  # relative
        assert (run_dir / "u1" / "u1_mps.json").read_text() == '{"N_sites": 4}'
    partial = root / "Kagome_A" / "SU2_infinite_D_100"
    assert (partial / "psi.jld2").is_symlink() and not (partial / "u1").is_symlink()
    conflict = root / "YC_B" / "SU2_conflict"
    assert not (conflict / "psi.jld2").is_symlink()
    assert (root / "YC_B" / "heavyFiles_SU2_conflict" / "psi.jld2").read_bytes() == b"older"

    # again: nothing new; then the export finished, the job of the second run wrote its export
    assert MoveSU2HeavyFiles(root) == 0
    (partial / "u1" / "u1_mps.json").write_text("{}")
    MakeRun(root / "YC_B" / "new_dir" / "SU2_late")  # also deeper
    assert MoveSU2HeavyFiles(root) == 3
    assert (partial / "u1").is_symlink() and (partial / "u1" / "u1_mps.bin").read_bytes() == \
        before["Kagome_A/SU2_infinite_D_100/u1/u1_mps.bin"]
    # a run directory given directly
    MakeRun(tmp / "SU2_alone")
    assert MoveSU2HeavyFiles(tmp / "SU2_alone") == 2 and (tmp / "heavyFiles_SU2_alone" / "psi.jld2").is_file()


def RunJulia(geometry, out_dir, *args):
    result = subprocess.run([JULIA, f"--project={CODE_DIR / 'SU2DMRG'}", "-t", "2",
                             str(CODE_DIR / "SU2DMRG" / "run_su2_dmrg.jl"), str(geometry), "0.1", str(out_dir),
                             *args], capture_output=True, text=True, encoding="utf-8")
    return result.returncode, result.stdout + result.stderr


@pytest.mark.skipif(JULIA is None, reason="no julia")
def test_restart_after_move(tmp):
    geometry = CODE_DIR / "SU2DMRG" / "geometries" / "kagome_finite_Lx2_Ly2.json"
    run_dir = tmp / "Kagome_Lx_2_Ly_2" / "SU2_finite_J2_0.1_D_48_iters_2"
    heavy_dir = run_dir.parent / ("heavyFiles_" + run_dir.name)
    code, out = RunJulia(geometry, run_dir, "--D", "16,32", "--iters", "2")
    assert code == 0, out
    results = json.loads((run_dir / "results.json").read_text())
    light = {name: (run_dir / name).read_bytes() for name in ["results.json", "spin_corr_x.csv"]}
    psi_bytes = (run_dir / "psi.jld2").read_bytes()

    assert MoveSU2HeavyFiles(tmp) == 2
    assert sorted(p.name for p in run_dir.iterdir() if not p.is_symlink()) == ["results.json", "spin_corr_x.csv"]
    assert {name: (run_dir / name).read_bytes() for name in light} == light
    assert (heavy_dir / "psi.jld2").read_bytes() == psi_bytes

    # the job restarted with a longer D list: continues from the moved checkpoint, writes through the symlinks
    code, out = RunJulia(geometry, run_dir, "--D", "16,32,48", "--iters", "2,2,1")
    assert code == 0, out
    assert "continuing from the checkpoint" in out
    results2 = json.loads((run_dir / "results.json").read_text())
    assert [s["D"] for s in results2["stages"]] == [16, 32, 48]
    assert results2["stages"][:2] == results["stages"]  # not run again
    for name in ["psi.jld2", "u1"]:  # still symlinks, the new files in heavyFiles_*
        assert (run_dir / name).is_symlink() and not (heavy_dir / name).is_symlink()
    assert (heavy_dir / "psi.jld2").read_bytes() != psi_bytes
    assert 32 < max(json.loads((heavy_dir / "u1" / "u1_mps.json").read_text())["bond_dimensions"]) <= 48
    assert not any(p.name.endswith(".tmp") for d in (run_dir, heavy_dir) for p in d.iterdir())

    # the heavy files gone (e.g. a copy without them): an error, not a fresh run over the results
    shutil.move(str(heavy_dir), str(tmp / "elsewhere"))
    code, out = RunJulia(geometry, run_dir, "--D", "16,32,48,64", "--iters", "1")
    assert code != 0 and "broken symlink" in out
    assert json.loads((run_dir / "results.json").read_text()) == results2
