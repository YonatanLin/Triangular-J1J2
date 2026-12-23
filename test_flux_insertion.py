"""
Tests of the adiabatic flux insertion (FluxInsertion.py) and of the J1J2 model with a flux (Main.GenerateJ1J2SpinModel
with theta).

The DMRG tests run on a gapped system: the infinite YC4 cylinder (Lx = 2) of the easy axis J1J2 model, J2 = 0.3,
Delz = 2 (Ising-like stripes), chi = 64, where the flux changes the state smoothly, without a level crossing, so that
the adiabatic state at each flux is the ground state there, and the flux 2 pi brings it back to itself. The finite
test is at J2 = 0.125, Delz = 1, on the XC 2 x 2 cylinder, whose gap stays open (> 0.08) at all fluxes (the small
finite YC cylinders have a level crossing at flux pi).
"""
import csv
import os
import pickle
import shutil

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from tenpy.algorithms import dmrg
from tenpy.algorithms.exact_diag import ExactDiag
from tenpy.models.spins import SpinModel
from tenpy.networks.mps import MPS
from tenpy.networks.site import SpinHalfSite

import FluxInsertion as FI
from Main import BuildKagomeLattice, BuildTriangularLattice, GenerateJ1J2SpinModel

# the gapped iDMRG test system
LX, LY, J2, DELZ, CHI = 2, 4, 0.3, 2.0, 64
BC = "periodic-periodic"
# at chi 64 a step converges in 4 - 7 sweeps at these thresholds
RUN_KW = dict(J2=J2, Delz=DELZ, chi_max=CHI, max_sweeps=8, max_E_err=1e-8, max_S_err=1e-5, n_tm_eigs=4)

SPIN_CORRELATION_FILES = ("spin_corr_x.csv", "spin_corr_k.csv", "ks.csv", "special_points_structure_factor.csv",
                          "lattice.pkl", "momentum_space_correlations.png")
SPECTRUM_FILES = ("entanglement_spectrum.csv", "transfer_matrix_Sz0.csv", "transfer_matrix_Sz1.csv")


def _site():
    return SpinHalfSite(conserve="Sz")


def _stripe_lattice():
    return BuildTriangularLattice(LX, LY, _site(), "infinite", ("periodic", "periodic"), "YC")


def _GroundState(lat, J2, Delz, theta, chi, seed=0):
    """ the DMRG ground state of the J1J2 model on lat (theta None: the model without flux) from a Neel product
        state, with the mixer, as a run without flux insertion """
    np.random.seed(seed)
    psi = MPS.from_product_state(lat.mps_sites(), ["up", "down"] * (lat.N_sites // 2), lat.bc_MPS)
    model = GenerateJ1J2SpinModel(J2, Delz, lat, theta=theta)[0]
    info = dmrg.run(psi, model, {"mixer": True, "trunc_params": {"chi_max": chi, "svd_min": 1e-10},
                                 "max_E_err": 1e-10, "max_S_err": 1e-6, "min_sweeps": 10, "max_sweeps": 40})
    return psi, float(np.real(info["E"]))


def _Run(results_dir, initial_psi_dir, flux_max, flux_step=0.25, **kwargs):
    kw = dict(RUN_KW, save_correlations=False)
    kw.update(kwargs)
    return FI.TriangularFluxInsertionJ1J2DMRG(LX, LY, BC, "infinite", geometry="YC", initial_psi_dir=initial_psi_dir,
                                              flux_max=flux_max, flux_step=flux_step, results_dir=results_dir, **kw)


def _Dir(path):
    return str(path) + "/"


def _ED(model, n=2):
    ed = ExactDiag.from_H_mpo(model.H_MPO, charge_sector=[0], max_size=1e8)
    ed.build_full_H_from_mpo()
    ed.full_diagonalization()
    H = ed.full_H.to_ndarray()
    return np.sort(ed.E)[:n], H


@pytest.fixture(scope="module")
def stripe_init(tmp_path_factory):
    """ the zero flux ground state of the test system, from the model without flux (as the production runs), in
        psi_gs.pkl of its directory """
    init_dir = _Dir(tmp_path_factory.mktemp("stripe_init"))
    psi, _ = _GroundState(_stripe_lattice(), J2, DELZ, None, CHI)
    with open(init_dir + "psi_gs.pkl", "wb") as f:
        pickle.dump(psi, f)
    return init_dir


@pytest.fixture(scope="module")
def stripe_scan(tmp_path_factory, stripe_init):
    """ the flux insertion 0 -> 1.5 pi of the test system, stopped at pi (its state kept) and resumed """
    run_dir = _Dir(tmp_path_factory.mktemp("stripe_scan"))
    _Run(run_dir, stripe_init, 1.0)
    with open(run_dir + FI.CHECKPOINT_FILE, "rb") as f:
        checkpoint_at_pi = pickle.load(f)
    # beyond pi the energy of this state, which 2 pi brings back to itself, falls again: no energy check
    scan = _Run(run_dir, stripe_init, 1.5, max_E_drop=None)
    return {"dir": run_dir, "scan": scan, "checkpoint_at_pi": checkpoint_at_pi}


@pytest.fixture(scope="module")
def e2e_run(tmp_path_factory, stripe_init):
    """ the flux insertion 0 -> 0.5 pi with all the outputs """
    run_dir = _Dir(tmp_path_factory.mktemp("e2e"))
    scan = _Run(run_dir, stripe_init, 0.5, save_correlations=True)
    return run_dir, scan


# ---------------------------------------------------------------- the model with a flux

def _small_lattices():
    site = _site()
    return {"YC": BuildTriangularLattice(2, 4, site, "finite", ("open", "periodic"), "YC"),
            "XC": BuildTriangularLattice(2, 2, site, "finite", ("open", "periodic"), "XC"),
            "Kagome": BuildKagomeLattice(1, 2, site, "finite", ("open", "periodic"))}


@pytest.mark.parametrize("name", ["YC", "XC", "Kagome"])
def test_zero_flux_model_is_the_model_without_flux(name):
    lat = _small_lattices()[name]
    E_flux, H_flux = _ED(GenerateJ1J2SpinModel(0.125, 1.0, lat, theta=0.0)[0], n=6)
    E, H = _ED(GenerateJ1J2SpinModel(0.125, 1.0, lat)[0], n=6)
    np.testing.assert_allclose(H_flux, H, atol=1e-13)


@pytest.mark.parametrize("name", ["YC", "XC", "Kagome"])
def test_flux_model_is_hermitian_and_2pi_periodic(name):
    lat = _small_lattices()[name]
    E0, _ = _ED(GenerateJ1J2SpinModel(0.125, 1.0, lat, theta=0.0)[0], n=8)
    for flux in (0.3, 1.0, 1.7):
        _, H = _ED(GenerateJ1J2SpinModel(0.125, 1.0, lat, theta=np.pi * flux)[0])
        np.testing.assert_allclose(H, H.conj().T, atol=1e-13)
    E_2pi, _ = _ED(GenerateJ1J2SpinModel(0.125, 1.0, lat, theta=2 * np.pi)[0], n=8)
    np.testing.assert_allclose(E_2pi, E0, atol=1e-12)
    # time reversal: the spectrum at -theta is that at theta, and so (2 pi periodic) at 2 pi - theta
    E_a, _ = _ED(GenerateJ1J2SpinModel(0.125, 1.0, lat, theta=0.4 * np.pi)[0], n=8)
    E_b, _ = _ED(GenerateJ1J2SpinModel(0.125, 1.0, lat, theta=1.6 * np.pi)[0], n=8)
    np.testing.assert_allclose(E_a, E_b, atol=1e-12)
    assert not np.allclose(E_a, E0, atol=1e-6)  # the flux does change the spectrum


@pytest.mark.parametrize("name", ["YC", "XC", "Kagome"])
def _CircumferenceWinding(lat, u1, u2, dx):
    """ the fraction of the circumference (axis 1, Ls[1] unit cells) the bond u1 -> u2 (dx) covers: its a_2 coordinate
        difference over Ls[1]; summed over a closed loop, the number of times the loop winds around the cylinder """
    a2_coordinates = np.linalg.solve(np.asarray(lat.basis, dtype=float).T,
                                     np.asarray(lat.unit_cell_positions, dtype=float).T)[1]
    return (dx[1] + a2_coordinates[u2] - a2_coordinates[u1]) / lat.Ls[1]


@pytest.mark.parametrize("name", ["YC", "XC", "Kagome"])
def test_seam_flux_matches_uniform_gauge(name):
    """ the flux of the model (tenpy's coupling_strength_add_ext_flux, all of it on the bonds across the boundary) is
        the flux spread over all the bonds around the cylinder (uniform gauge, built here independently): each bond
        e^{-i theta w}, w its share of the circumference: the same spectrum (which cannot tell theta from -theta,
        time reversal) """
    lat, J2_, theta = _small_lattices()[name], 0.125, 0.7 * np.pi
    uniform = SpinModel({"lattice": lat, "Jx": 0.0, "Jy": 0.0, "Jz": 1.0})
    uniform.manually_call_init_H = True
    for J, pairs in ((1.0, "nearest_neighbors"), (J2_, "next_nearest_neighbors")):
        for u1, u2, dx in lat.pairs[pairs]:
            phase = np.exp(-1j * theta * _CircumferenceWinding(lat, u1, u2, dx))
            uniform.add_coupling(0.5 * J * phase, u1, "Sp", u2, "Sm", dx, plus_hc=True)
            if pairs == "next_nearest_neighbors":
                uniform.add_coupling(J, u1, "Sz", u2, "Sz", dx)
    uniform.init_H_from_terms()
    E_uniform, _ = _ED(uniform, n=8)
    E_seam, _ = _ED(GenerateJ1J2SpinModel(J2_, 1.0, lat, theta=theta)[0], n=8)
    np.testing.assert_allclose(E_seam, E_uniform, atol=1e-12)


# ---------------------------------------------------------------- small pieces of the driver

def test_flux_grid():
    np.testing.assert_allclose(FI.FluxGrid(0.0, 1.0, 0.25), [0.25, 0.5, 0.75, 1.0])
    np.testing.assert_allclose(FI.FluxGrid(0.3, 1.0, 0.25), [0.5, 0.75, 1.0])
    np.testing.assert_allclose(FI.FluxGrid(0.0, 0.9, 0.25), [0.25, 0.5, 0.75, 0.9])
    np.testing.assert_allclose(FI.FluxGrid(0.0, 2.0, 0.1), np.arange(1, 21) * 0.1)
    assert FI.FluxGrid(1.0, 1.0, 0.25) == []


def test_adiabatic_step_check():
    check = FI.AdiabaticStepCheck
    # below min_fidelity
    assert not check(0.9, 0.1, None, 0.95, 10.0, 1e-4)[0]
    # the first step: only min_fidelity
    assert check(0.99, 0.1, None, 0.95, 10.0, 1e-4)[0]
    # smooth: (1 - F) / step^2 as before, also at half the step
    assert check(0.99, 0.1, 1.0, 0.95, 10.0, 1e-4)[0]
    assert check(0.9975, 0.05, 1.0, 0.95, 10.0, 1e-4)[0]
    # a jump: 1 - F that does not shrink with the step, above min_fidelity
    assert not check(0.97, 0.05, 1.0, 0.95, 10.0, 1e-4)[0]
    # truncation noise below the floor is no jump, after a tiny previous infidelity
    assert check(1 - 5e-5, 0.1, 1e-8, 0.95, 10.0, 1e-4)[0]
    # a jump after a tiny previous infidelity
    assert not check(0.99, 0.1, 1e-8, 0.95, 10.0, 1e-4)[0]
    # the jump check off
    assert check(0.97, 0.05, 1.0, 0.95, None, 1e-4)[0]


def test_dmrg_options_count_sweeps_as_tenpy_does():
    options = FI.FluxDMRGOptions(64, 5)
    assert options["max_sweeps"] == 4  # tenpy sweeps until its count exceeds max_sweeps: 5 sweeps
    assert options["mixer"] is False and "chi_list" not in options
    with pytest.raises(ValueError):
        FI.FluxDMRGOptions(64, 1)


def test_minimal_step_energy():
    bound = FI.MinimalStepEnergy
    assert np.isclose(bound("flux", 0.5, -0.5, 1e-7), -0.5 - 1e-7, rtol=0, atol=1e-15)  # per site: absolute
    assert np.isclose(bound("flux", 2.0, -20.0, 1e-7), -20.0 - 2e-6, rtol=0, atol=1e-12)  # a finite MPS: relative
    # no bound: beyond 2 pi, for the J1_e2 ramp (its energy falls), and when it is off
    assert bound("flux", 2.1, -0.5, 1e-7) is None
    assert bound("J1_e2", 1.5, -0.5, 1e-7) is None
    assert bound("flux", 0.5, -0.5, None) is None


# ---------------------------------------------------------------- the energy check of the steps

def _Rejected(run_dir):
    with open(run_dir + FI.FLUX_REJECTED_FILE, newline="") as f:
        return list(csv.DictReader(f))


def test_energy_drop_stops_the_dmrg_and_halves_the_step(stripe_init, stripe_scan, tmp_path):
    """ from the state at pi the energy of the test system really falls: every step is stopped after its third sweep
        (two sweeps below the energy at pi, the first one not counting), the step is halved down to max_refinements,
        and the checkpoint stays at pi. The fidelities of these steps are fine: only the energy rejects them """
    run_dir = _Dir(tmp_path / "drop")
    shutil.copytree(stripe_scan["dir"], run_dir)
    with open(run_dir + FI.CHECKPOINT_FILE, "wb") as f:
        pickle.dump(stripe_scan["checkpoint_at_pi"], f)
    with pytest.raises(FI.AdiabaticityLost, match="energy"):
        _Run(run_dir, stripe_init, 1.5, max_refinements=1)
    rejected = _Rejected(run_dir)
    assert [(float(r["flux_from"]), float(r["flux_to"])) for r in rejected] == [(1.0, 1.25), (1.0, 1.125)]
    E_pi = stripe_scan["scan"]["E"][4]
    for r in rejected:
        assert "after 3 sweeps" in r["reason"] and "max_E_drop" in r["reason"]
        assert float(r["E"]) < E_pi - 1e-5
    assert np.isclose(float(rejected[0]["E"]), stripe_scan["scan"]["E"][5], rtol=0, atol=1e-6)
    assert FI.LoadCheckpoint(run_dir)["flux"] == 1.0
    np.testing.assert_allclose(FI.ReadFluxScan(run_dir)["flux"], [0.0, 0.25, 0.5, 0.75, 1.0])


def test_half_step_is_accepted_after_an_energy_rejection(stripe_init, tmp_path, monkeypatch):
    """ a step of 0.25 stopped by the energy (the bound raised above its energy) is redone, and accepted, as two of
        0.125; the bound of each step comes from the energy of the last accepted flux """
    run_dir, bound, calls = _Dir(tmp_path / "half"), FI.MinimalStepEnergy, []

    def Bound(ramp, value, E_prev, max_E_drop):
        calls.append((value, E_prev))
        return 0.0 if value == 0.25 and len(calls) == 1 else bound(ramp, value, E_prev, max_E_drop)

    monkeypatch.setattr(FI, "MinimalStepEnergy", Bound)
    scan = _Run(run_dir, stripe_init, 0.25)
    np.testing.assert_allclose(scan["flux"], [0.0, 0.125, 0.25])
    assert [float(r["flux_to"]) for r in _Rejected(run_dir)] == [0.25]
    assert [c[0] for c in calls] == [0.25, 0.125, 0.25]
    np.testing.assert_allclose([c[1] for c in calls], scan["E"][[0, 0, 1]], rtol=0, atol=1e-14)


def test_first_sweep_energy_does_not_count(stripe_init):
    """ the energy after the first sweep, with the environments of the previous flux, is below the previous energy
        although the converged energy is above it: the DMRG goes on; from the second sweep on it is above """
    lat = _stripe_lattice()
    with open(stripe_init + "psi_gs.pkl", "rb") as f:
        psi = pickle.load(f)
    run = FI._FluxRun(None, lat, None, None, J2, DELZ, None, False, 0)
    eng, E0, _ = run.run_dmrg(psi, 0.0, FI.FluxDMRGOptions(CHI, 6, start_env=10))
    eng, E, _ = run.run_dmrg(eng.psi.copy(), 0.1, FI.FluxDMRGOptions(CHI, 5, 5), eng.env.get_initialization_data(),
                             FI.MinimalStepEnergy("flux", 0.1, E0, 1e-7))
    energies = np.array(eng.sweep_stats["E"])
    assert energies[0] < E0 - 1e-5
    assert np.all(energies[1:] > E0) and E > E0


# ---------------------------------------------------------------- 1. end to end

def test_end_to_end_run_saves_everything(e2e_run):
    run_dir, scan = e2e_run
    np.testing.assert_allclose(scan["flux"], [0.0, 0.25, 0.5])
    np.testing.assert_array_equal(scan["index"], [0, 1, 2])
    assert np.all(np.isfinite(scan["E"])) and np.all(np.isfinite(scan["S_cut"]))
    assert np.all(scan["fidelity"] > 0.95)
    assert np.all(scan["max_chi"] <= CHI)
    # the energy rises with the flux, away from the time reversal symmetric zero flux
    assert scan["E"][0] < scan["E"][1] < scan["E"][2]
    assert np.all(np.isfinite(scan["minus_log_lambda_Sz0"])) and np.all(scan["minus_log_lambda_Sz1"] > 0)
    for fname in (FI.FLUX_PARAMS_FILE, FI.FLUX_SCAN_FILE, FI.FLUX_STATUS_FILE, FI.CHECKPOINT_FILE,
                  FI.CHECKPOINT_PREV_FILE):
        assert os.path.exists(run_dir + fname), fname
    assert not os.path.exists(run_dir + FI.CHECKPOINT_FILE + ".tmp")
    with open(run_dir + FI.FLUX_STATUS_FILE) as f:
        assert f.readline().strip() == "done"
    for flux_dir in scan["flux_dir"]:
        for fname in SPIN_CORRELATION_FILES + SPECTRUM_FILES:
            assert os.path.exists(run_dir + flux_dir + fname), flux_dir + fname
    # the correlations differ between the fluxes
    corr = [np.loadtxt(run_dir + d + "spin_corr_x.csv") for d in scan["flux_dir"]]
    assert corr[0].shape == corr[2].shape and not np.allclose(corr[0], corr[2])


def test_finite_flux_insertion_follows_exact_ground_state(tmp_path):
    """ a finite MPS at J2 = 0.125, Delz = 1 on the gapped XC 2 x 2 cylinder: the adiabatic energy at every flux,
        through pi, is the exact ground state energy there """
    J2_, lat = 0.125, BuildTriangularLattice(2, 2, _site(), "finite", ("open", "periodic"), "XC")
    init_dir, run_dir = _Dir(tmp_path / "init"), _Dir(tmp_path / "run")
    os.makedirs(init_dir)
    psi, _ = _GroundState(lat, J2_, 1.0, None, 16)
    with open(init_dir + "psi_gs.pkl", "wb") as f:
        pickle.dump(psi, f)
    scan = FI.TriangularFluxInsertionJ1J2DMRG(2, 2, "open-periodic", "finite", geometry="XC", initial_psi_dir=init_dir,
                                              J2=J2_, chi_max=16, flux_max=1.5, flux_step=0.25, results_dir=run_dir,
                                              max_E_err=1e-12, max_S_err=1e-10, max_E_drop=None)
    # the whole overlap of the finite MPS drops below min_fidelity near pi, where the steps are refined
    for flux in np.arange(7) * 0.25:
        assert np.any(np.isclose(scan["flux"], flux)), flux
    E_exact =[_ED(GenerateJ1J2SpinModel(J2_, 1.0, lat, theta=np.pi * f)[0], n=1)[0][0] for f in scan["flux"]]
    np.testing.assert_allclose(scan["E"], E_exact, atol=1e-10)
    assert np.all(scan["converged"] == 1)


# ---------------------------------------------------------------- 2. checkpoints and restarts

def test_checkpoint_holds_the_last_two_accepted_states(e2e_run):
    run_dir, scan = e2e_run
    with open(run_dir + FI.CHECKPOINT_FILE, "rb") as f:
        last = pickle.load(f)
    with open(run_dir + FI.CHECKPOINT_PREV_FILE, "rb") as f:
        prev = pickle.load(f)
    assert (last["flux"], last["index"]) == (0.5, 2) and (prev["flux"], prev["index"]) == (0.25, 1)
    # the saved states are those of the scan: their energies at their fluxes
    lat = _stripe_lattice()
    for state, E in ((last, scan["E"][2]), (prev, scan["E"][1])):
        model = GenerateJ1J2SpinModel(J2, DELZ, lat, theta=np.pi * state["flux"])[0]
        assert abs(np.real(model.H_MPO.expectation_value(state["psi"])) - E) < 1e-6


def test_resume_continues_the_run(stripe_init, stripe_scan, e2e_run, tmp_path):
    """ the run 0 -> 0.5 pi resumed to 1 pi is the uninterrupted run 0 -> 1 pi """
    run_dir = _Dir(tmp_path / "resumed")
    shutil.copytree(e2e_run[0], run_dir)
    scan = _Run(run_dir, stripe_init, 1.0)
    np.testing.assert_allclose(scan["flux"], [0.0, 0.25, 0.5, 0.75, 1.0])
    np.testing.assert_array_equal(scan["index"], np.arange(5))
    reference = stripe_scan["scan"]
    np.testing.assert_allclose(scan["E"], reference["E"][:5], atol=1e-6)


def test_resume_after_a_crash_redoes_the_unsaved_flux(stripe_init, tmp_path, monkeypatch):
    """ a crash between the output of a flux and its checkpoint: the resumed run drops its row and redoes it """
    run_dir = _Dir(tmp_path / "crash")
    save = FI.SaveCheckpoint

    def CrashAtHalfPi(results_dir, state):
        if state["flux"] > 0.4:
            raise RuntimeError("crash")
        save(results_dir, state)

    monkeypatch.setattr(FI, "SaveCheckpoint", CrashAtHalfPi)
    with pytest.raises(RuntimeError, match="crash"):
        _Run(run_dir, stripe_init, 0.5)
    np.testing.assert_allclose(FI.ReadFluxScan(run_dir)["flux"], [0.0, 0.25, 0.5])  # the row before the crash
    monkeypatch.setattr(FI, "SaveCheckpoint", save)
    scan = _Run(run_dir, stripe_init, 0.5)
    np.testing.assert_allclose(scan["flux"], [0.0, 0.25, 0.5])
    np.testing.assert_array_equal(scan["index"], [0, 1, 2])


def test_corrupted_checkpoint_falls_back_to_the_previous(e2e_run, tmp_path):
    run_dir = _Dir(tmp_path / "corrupted")
    shutil.copytree(e2e_run[0], run_dir)
    with open(run_dir + FI.CHECKPOINT_FILE, "wb") as f:
        f.write(b"truncated")
    with pytest.warns(UserWarning, match="flux_checkpoint_prev"):
        state = FI.LoadCheckpoint(run_dir)
    assert state["flux"] == 0.25


def test_adiabaticity_lost_keeps_the_checkpoint_and_resumes(stripe_init, tmp_path):
    """ a step failing the adiabaticity check down to max_refinements halvings stops the run at the last accepted
        state, which a resumed run (here with a realistic min_fidelity) continues from """
    run_dir = _Dir(tmp_path / "lost")
    with pytest.raises(FI.AdiabaticityLost):
        _Run(run_dir, stripe_init, 0.5, min_fidelity=1.0 - 1e-12, max_refinements=1)
    with open(run_dir + FI.FLUX_STATUS_FILE) as f:
        assert f.readline().strip() == "adiabaticity_lost"
    assert FI.LoadCheckpoint(run_dir)["flux"] == 0.0
    np.testing.assert_allclose(FI.ReadFluxScan(run_dir)["flux"], [0.0])
    with open(run_dir + FI.FLUX_REJECTED_FILE) as f:
        rejected = f.read().splitlines()[1:]
    assert [float(r.split(",")[1]) for r in rejected] == [0.25, 0.125]
    scan = _Run(run_dir, stripe_init, 0.5)
    np.testing.assert_allclose(scan["flux"], [0.0, 0.25, 0.5])


def test_resume_refuses_another_model(e2e_run, stripe_init, tmp_path):
    run_dir = _Dir(tmp_path / "other")
    shutil.copytree(e2e_run[0], run_dir)
    with pytest.raises(ValueError, match="J2"):
        _Run(run_dir, stripe_init, 1.0, J2=0.25)


# ---------------------------------------------------------------- the start

def test_start_refuses_an_unconverged_state(tmp_path):
    """ a random product state is not a converged zero flux state: the run does not start """
    init_dir, run_dir = _Dir(tmp_path / "init"), _Dir(tmp_path / "run")
    os.makedirs(init_dir)
    np.random.seed(3)
    lat = _stripe_lattice()
    product = list(np.random.permutation(["up"] * (lat.N_sites // 2) + ["down"] * (lat.N_sites // 2)))
    with open(init_dir + "psi_gs.pkl", "wb") as f:
        pickle.dump(MPS.from_product_state(lat.mps_sites(), product, "infinite"), f)
    with pytest.raises(FI.InitialStateNotConverged):
        _Run(run_dir, init_dir, 0.5, max_sweeps_start=4)
    assert FI.LoadCheckpoint(run_dir) is None


def test_start_refuses_a_state_of_another_lattice(stripe_init, tmp_path):
    with pytest.raises(ValueError, match="sites"):
        FI.TriangularFluxInsertionJ1J2DMRG(LX + 1, LY, BC, "infinite", geometry="YC", initial_psi_dir=stripe_init,
                                           flux_max=0.5, results_dir=_Dir(tmp_path), **RUN_KW)


def test_unconverged_steps_warn(stripe_init, tmp_path):
    with pytest.warns(FI.FluxConvergenceWarning):
        scan = _Run(_Dir(tmp_path), stripe_init, 0.25, max_sweeps=2, max_E_err=1e-15, max_S_err=1e-15)
    assert scan["converged"][-1] == 0 and scan["sweeps"][-1] == 2


# ---------------------------------------------------------------- 3. adiabatic flux pi = the ground state at flux pi

def test_adiabatic_flux_pi_matches_direct_ground_state(stripe_scan):
    """ the state after the adiabatic insertion of flux pi is the ground state of a DMRG at flux pi from a product
        state (no flux insertion): the same energy, fidelity ~ 1 per unit cell """
    checkpoint = stripe_scan["checkpoint_at_pi"]
    assert checkpoint["flux"] == 1.0
    psi_direct, E_direct = _GroundState(_stripe_lattice(), J2, DELZ, np.pi, CHI, seed=5)
    scan = stripe_scan["scan"]
    E_adiabatic = scan["E"][np.argmin(np.abs(scan["flux"] - 1.0))]
    assert abs(E_adiabatic - E_direct) < 1e-6
    assert FI.Fidelity(psi_direct, checkpoint["psi"]) > 0.9999


# ---------------------------------------------------------------- 4. E_A(flux) = E_B(2 pi - flux)

def test_branch_symmetry_at_half_pi(stripe_scan):
    """ E_A(pi/2) = E_B(3 pi/2), B the zero flux state the 2 pi flux takes A to. In the test system the flux 2 pi
        brings the state back to itself (B = A), so the check is on a single insertion through pi: E_A(pi / 2) =
        E_A(3 pi / 2) """
    scan = stripe_scan["scan"]
    fluxes, residuals = FI.FluxBranchSymmetryResiduals(scan, scan, fluxes=[0.5])
    np.testing.assert_allclose(fluxes, [0.5])
    assert abs(residuals[0]) < 1e-6
    # and at all the fluxes of the scan whose mirror 2 - flux it reached
    fluxes, residuals = FI.FluxBranchSymmetryResiduals(scan, scan)
    np.testing.assert_allclose(fluxes, [0.5, 0.75, 1.0, 1.25, 1.5])
    assert np.max(np.abs(residuals)) < 1e-6


# ---------------------------------------------------------------- the cluster input

def test_cluster_input_round_trip(tmp_path, monkeypatch):
    """ the YC6 input file (JobUtilities/flux_input_YC6.txt) through CreateTriangularFluxInput (run directory and
        flux_condor_cases.txt), the arguments line of SendJobsFlux.sub and the parser of TriangularJ1J2FluxRunner: the
        runner gets the parameters of the input file (and the defaults of the others) """
    import re
    import shlex
    from pathlib import Path
    from ClusterInputConfigurations import (CreateTriangularCaseDirFromInputFile, RunFromCommandLine,
                                            flux_dmrg_input_params)

    code_dir = Path(FI.__file__).parent
    monkeypatch.chdir(tmp_path)
    CreateTriangularCaseDirFromInputFile("FluxInsertion_test/", str(code_dir / "JobUtilities" / "flux_input_YC6.txt"),
                                         flux_dmrg_input_params, [], FI.CreateTriangularFluxCaseDir,
                                         "flux_condor_cases.txt")
    lines = (tmp_path / "flux_condor_cases.txt").read_text().splitlines()
    assert len(lines) == 1
    values = lines[0].split(" ")

    sub = (code_dir / "JobUtilities" / "SendJobsFlux.sub").read_text()
    queue = [name.strip() for name in re.search(r"^queue (.*) from", sub, re.M).group(1).split(",")]
    assert queue == [p[0] for p in flux_dmrg_input_params] + ["case_folder_name"]
    case = dict(zip(queue, values, strict=True))
    # Delz and flux_step at their defaults: not in the name
    assert case["case_folder_name"] == ("FluxInsertion_test/Lx_2_Ly_6_bc_pp_YC/"
                                        "infinite_init_stripe60_chi3000_J2_0.125_chi_3000/")
    # the path of the initial state in the run directory
    assert ((tmp_path / case["case_folder_name"] / FI.INITIAL_PSI_DIR_FILE).read_text().strip() ==
            case["initial_psi_dir"])

    arguments = re.search(r"^arguments = (.*)$", sub, re.M).group(1)
    argv = shlex.split(re.sub(r"\$\((\w+)\)", lambda m: case[m.group(1)], arguments))
    assert argv[0].endswith("/TriangularJ1J2FluxRunner.py")
    received = {}
    monkeypatch.setattr("sys.argv", argv)
    RunFromCommandLine(flux_dmrg_input_params, lambda **kwargs: received.update(kwargs))
    assert received["Lx"] == 2 and received["Ly"] == 6 and received["bc"] == "periodic-periodic"
    assert received["bc_MPS"] == "infinite" and received["geometry"] == "YC"
    assert received["initial_psi_dir"].endswith(
        "/TriangularJ1J2DMRG_10_30/Lx_2_Ly_6_bc_pp_YC/infinite_init_stripe60_conserve_1_J2_0.125_chi_3000_maxsweeps_30_mix_0/")
    assert received["init_name"] == "stripe60_chi3000"
    assert received["J2"] == 0.125 and received["chi_max"] == 3000 and received["Delz"] == 1.0
    assert received["flux_max"] == 2.0 and received["flux_step"] == 0.1 and received["max_sweeps"] == 5
    # the defaults of the parameters left out of the input file
    assert received["max_infidelity_ratio"] == 10.0 and received["save_correlations"] is True
    assert received["max_E_drop"] == 1e-7
    assert received["initial_psi_fname"] is None and received["min_start_fidelity"] == 0.999
    # the runner's function takes them all
    import inspect
    signature = inspect.signature(FI.FluxInsertionJ1J2DMRG)
    assert all(name in signature.parameters for name in received if name not in ("geometry",))


def test_case_dir_name_has_delz_and_dflux_only_when_not_default(tmp_path):
    """ _Delz_ and _dflux_ in the run directory name only when not 1.0 and 0.1, as strings from the input file too """
    def name(**kw):
        args = dict(Delz="1.0", flux_step="0.1")
        args.update(kw)
        return FI.CreateTriangularFluxCaseDir(str(tmp_path) + "/", "2", "6", ["periodic", "periodic"], "infinite",
                                              "YC", "/some/initial/run/", "neel", "0.125", "3000", **args)

    base = str(tmp_path) + "/Lx_2_Ly_6_bc_pp_YC/infinite_init_neel_J2_0.125"
    assert name() == base + "_chi_3000/"
    assert name(Delz=1.0, flux_step=0.1) == base + "_chi_3000/"
    assert name(Delz="2.0") == base + "_Delz_2.0_chi_3000/"
    assert name(flux_step="0.05") == base + "_chi_3000_dflux_0.05/"
    assert name(Delz="0.5", flux_step="0.2") == base + "_Delz_0.5_chi_3000_dflux_0.2/"
    assert (tmp_path / "Lx_2_Ly_6_bc_pp_YC/infinite_init_neel_J2_0.125_chi_3000" /
            FI.INITIAL_PSI_DIR_FILE).read_text() == "/some/initial/run/\n"
