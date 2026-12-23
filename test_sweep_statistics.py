"""
    The per-sweep statistics file of Main.RunDMRG (SWEEP_STATS_FILE): a row per sweep equal to tenpy's sweep_stats, there
    also after a run that was stopped in the middle, with a restarted run added after it, and the same DMRG as dmrg.run.
"""
import copy

import numpy as np
import pytest
from tenpy.algorithms import dmrg
from tenpy.networks.mps import MPS
from tenpy.networks.site import SpinHalfSite

import Main
from Main import BuildTriangularLattice, GenerateJ1J2SpinModel, RunDMRG, SWEEP_STATS_COLUMNS, SWEEP_STATS_FILE

PARAMS = {"mixer": False, "trunc_params": {"chi_max": 30, "svd_min": 1e-7}, "min_sweeps": 4, "max_sweeps": 4,
          "N_sweeps_check": 1,
          "max_trunc_err": 1.0}  # tenpy raises above 1e-4 by default, and chi_max is small here


def _setup(bc_MPS):
    Lx, bc_x = (2, "periodic") if bc_MPS == "infinite" else (3, "open")
    lat = BuildTriangularLattice(Lx, 4, SpinHalfSite("Sz"), bc_MPS, (bc_x, "periodic"), "YC")
    psi = MPS.from_lat_product_state(lat, [[["up"], ["down"]]])
    return GenerateJ1J2SpinModel(0.1, 1.0, lat)[0], psi


def _run(bc_MPS, results_dir):
    model, psi = _setup(bc_MPS)
    return RunDMRG(model, psi, copy.deepcopy(PARAMS), plot_convergence=False, results_dir=str(results_dir) + "/")


@pytest.mark.parametrize("bc_MPS", ["finite", "infinite"])
def test_file_has_the_statistics_of_every_sweep(tmp_path, bc_MPS):
    _, E, _, _, info = _run(bc_MPS, tmp_path)
    stats = info["sweep_statistics"]
    table = np.loadtxt(tmp_path / SWEEP_STATS_FILE)
    assert table.shape == (len(stats["sweep"]), len(SWEEP_STATS_COLUMNS)) and len(table) >= 4
    for column, key in zip(table.T, SWEEP_STATS_COLUMNS):
        np.testing.assert_allclose(column, stats[key], rtol=1e-14)
    assert table[-1, SWEEP_STATS_COLUMNS.index("max_trunc_err")] > 1e-8  # truncated at chi_max

    model, psi = _setup(bc_MPS)
    np.testing.assert_allclose(E, dmrg.run(psi, model, copy.deepcopy(PARAMS))["E"], rtol=1e-12)


def test_stopped_run_keeps_its_sweeps_and_a_restart_appends(tmp_path, monkeypatch):
    class Killed(Exception):
        pass

    run_iteration = Main.SweepStatsDMRGEngine.run_iteration

    def killed_in_third_sweep(self):
        if self.sweeps >= 2:
            raise Killed
        return run_iteration(self)

    with monkeypatch.context() as m:
        m.setattr(Main.SweepStatsDMRGEngine, "run_iteration", killed_in_third_sweep)
        with pytest.raises(Killed):
            _run("finite", tmp_path)
    first = np.loadtxt(tmp_path / SWEEP_STATS_FILE)
    np.testing.assert_array_equal(first[:, 0], [1, 2])

    _run("finite", tmp_path)
    table = np.loadtxt(tmp_path / SWEEP_STATS_FILE)
    np.testing.assert_array_equal(table[:2], first)
    np.testing.assert_array_equal(table[2:6, 0], [1, 2, 3, 4])
    assert (tmp_path / SWEEP_STATS_FILE).read_text().count("# run started") == 2


def test_unwritable_file_does_not_stop_the_dmrg(tmp_path):
    (tmp_path / SWEEP_STATS_FILE).mkdir()
    assert np.isfinite(_run("finite", tmp_path)[1])
