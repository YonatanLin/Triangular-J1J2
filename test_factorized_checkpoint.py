"""Restart checkpoints of the factorized Gutzwiller projection (factorized_gutzwiller.checkpoint): a cluster job that
is stopped after the sector Slater (i)MPS and the fit's starting state are built, then rerun, takes them from the
checkpoint files and gives the same projected state as a job that ran through."""
import glob
import json
import os
import pickle
import warnings

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest

warnings.simplefilter("ignore")
import Gutzwiller as G
from factorized_gutzwiller import core
from factorized_gutzwiller import infinite as fg_inf
from factorized_gutzwiller.checkpoint import CHECKPOINT_PREFIX, StageCheckpoint, matrix_fingerprint


class Interrupted(Exception):
    """stands for the job being stopped (held / evicted) during the fit"""


def _job(directory, monkeypatch, bc_MPS):
    """the whole pipeline as a cluster job in directory (results in the working directory): a YC4 factorized
    (i)MPS, a few fit sweeps"""
    import matplotlib.pyplot as plt
    monkeypatch.setattr(G, "local", False)
    monkeypatch.chdir(directory)
    Lx, chi_max = (2, 32) if bc_MPS == "infinite" else (4, 32)
    try:
        G.SpinonTriangularLatticeMeanFieldGutzwillerProjection(4, "YC", bc_MPS, 0, "Dirac", Lx=Lx, chi_max=chi_max,
                                                               flux=0.3, gutz_method="factorized", fact_max_sweeps=2)
    finally:
        plt.close("all")


def _checkpoint_files(directory):
    return sorted(os.path.basename(p) for p in glob.glob(os.path.join(str(directory), CHECKPOINT_PREFIX + "*.pkl")))


def _dense(psi):
    return [psi.get_B(i, "B").transpose(["vL", "p", "vR"]).to_ndarray() for i in range(psi.L)]


def _load_psi(directory):
    with open(os.path.join(str(directory), "psi_gutzwiller.pkl"), "rb") as f:
        return pickle.load(f)


# per route: the fit (where the job is stopped), the stages that a resumed job must not rebuild, the checkpoint files
ROUTES = {
    "infinite": (fg_inf, "fit_infinite", [(fg_inf, "sector_imps"), (fg_inf, "initial_imps_from_finite")],
                 [CHECKPOINT_PREFIX + "initial_guess.pkl", CHECKPOINT_PREFIX + "sector_imps.pkl"]),
    "finite": (core, "fit_projected", [(core, "sector_mps"), (core, "zipup_project")],
               [CHECKPOINT_PREFIX + "sector_mps.pkl", CHECKPOINT_PREFIX + "zipup.pkl"]),
}


@pytest.mark.parametrize("bc_MPS", ["infinite", "finite"])
def test_restart_from_checkpoint_gives_the_same_state(tmp_path, monkeypatch, bc_MPS):
    fit_module, fit_name, stages, files = ROUTES[bc_MPS]
    reference_dir, job_dir = tmp_path / "reference", tmp_path / "restarted"
    reference_dir.mkdir()
    job_dir.mkdir()

    # the uninterrupted job; its checkpoints are removed once the results are saved
    _job(reference_dir, monkeypatch, bc_MPS)
    assert _checkpoint_files(reference_dir) == []

    # the job stopped in the fit: the stages before it are checkpointed
    with monkeypatch.context() as m:
        def stop(*args, **kwargs):
            raise Interrupted
        m.setattr(fit_module, fit_name, stop)
        with pytest.raises(Interrupted):
            _job(job_dir, monkeypatch, bc_MPS)
    assert _checkpoint_files(job_dir) == files
    assert not (job_dir / "psi_gutzwiller.pkl").exists()

    # the rerun: the checkpointed stages are loaded, not rebuilt
    with monkeypatch.context() as m:
        for module, name in stages:
            def rebuilt(*args, _name=name, **kwargs):
                raise AssertionError(f"{_name} rebuilt despite its checkpoint")
            m.setattr(module, name, rebuilt)
        _job(job_dir, monkeypatch, bc_MPS)
    assert _checkpoint_files(job_dir) == []

    diag = json.loads((job_dir / G.FACTORIZED_DIAGNOSTICS_FILE).read_text())
    reference_diag = json.loads((reference_dir / G.FACTORIZED_DIAGNOSTICS_FILE).read_text())
    assert sorted(diag["resumed_from_checkpoint"]) == sorted(f[len(CHECKPOINT_PREFIX):-len(".pkl")] for f in files)
    assert reference_diag["resumed_from_checkpoint"] == []

    # the same projected state, tensor by tensor (the fit is deterministic), the same fit history and correlations
    psi, reference = _load_psi(job_dir), _load_psi(reference_dir)
    assert psi.L == reference.L and psi.chi == reference.chi
    for a, b in zip(_dense(psi), _dense(reference)):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)
    if bc_MPS == "infinite":
        def untimed(history):
            return [{k: v for k, v in entry.items() if "time" not in k} for entry in history]
        for entry, reference_entry in zip(untimed(diag["sweep_history"]), untimed(reference_diag["sweep_history"]),
                                          strict=True):
            assert entry == pytest.approx(reference_entry, rel=1e-8, abs=1e-12)
    else:
        assert diag["overlap_history"] == pytest.approx(reference_diag["overlap_history"], rel=0, abs=1e-12)
    np.testing.assert_allclose(np.loadtxt(job_dir / "spin_corr_x.csv", dtype=complex),
                               np.loadtxt(reference_dir / "spin_corr_x.csv", dtype=complex), rtol=0, atol=1e-12)


def test_checkpoint_of_other_inputs_is_rebuilt(tmp_path):
    rng = np.random.default_rng(0)
    C = rng.standard_normal((6, 6))
    key = {"C": matrix_fingerprint(C), "chi": 8, "svd_min": 1e-7}
    StageCheckpoint(str(tmp_path)).save("stage", key, "payload")

    # rounding of C (another machine) still matches; another C, chi or svd_min does not
    same = {"C": matrix_fingerprint(C + 1e-14 * rng.standard_normal((6, 6))), "chi": 8, "svd_min": 1e-7}
    assert StageCheckpoint(str(tmp_path)).load("stage", same) == "payload"
    for other in ({"C": matrix_fingerprint(C + 1e-3 * rng.standard_normal((6, 6))), "chi": 8, "svd_min": 1e-7},
                  dict(key, chi=16), dict(key, svd_min=1e-8)):
        assert StageCheckpoint(str(tmp_path)).load("stage", other) is None

    # get_or_build: a miss builds and overwrites, a hit does not build
    calls = []
    cp = StageCheckpoint(str(tmp_path))
    assert cp.get_or_build("stage", dict(key, chi=16), lambda: calls.append(1) or "new") == "new"
    assert cp.get_or_build("stage", dict(key, chi=16), lambda: calls.append(1) or "newer") == "new"
    assert calls == [1] and cp.loaded == ["stage"]


def test_unreadable_checkpoint_is_rebuilt(tmp_path):
    """a file left by a job killed while writing (the rename makes that unlikely) or of another code version"""
    cp = StageCheckpoint(str(tmp_path))
    with open(cp.path("stage"), "wb") as f:
        f.write(b"\x80\x05 truncated")
    assert cp.get_or_build("stage", {"a": 1}, lambda: "built") == "built"
    assert StageCheckpoint(str(tmp_path)).load("stage", {"a": 1}) == "built"


def test_checkpointing_off_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cp = StageCheckpoint(None)
    assert cp.get_or_build("stage", {"a": 1}, lambda: "built") == "built"
    assert os.listdir(tmp_path) == []
