"""
The NN coupling J1_e2 around the YC cylinder (Main.GenerateJ1J2SpinModel with J1_e2) and its adiabatic ramp
(FluxInsertion.FluxInsertionJ1J2DMRG with ramp = "J1_e2"):
- product states: the energy is the sum over the bonds, counted here from the geometry of the YC cylinder (not from
  the lattice's pairs), with J1_e2 on the e2 bonds, for the zz part (Sz product states) and the xy part (x polarized);
- exact identities on small cylinders: J1_e2 = 1 is the isotropic model, with and without flux; H is linear in J1_e2,
  and H(J1_e2 + 1) - H(J1_e2) is the Heisenberg model of the rings around the cylinder (ground energy -2 per 4-site
  ring);
- the ramp: a finite ramp follows the exact ground state, an iMPS ramp writes its outputs; run directory names and
  resuming the runs from before the ramp existed.
"""
import json
import os
import pickle

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from tenpy.algorithms import dmrg
from tenpy.algorithms.exact_diag import ExactDiag
from tenpy.networks.mps import MPS
from tenpy.networks.site import SpinHalfSite

import FluxInsertion as FI
from Main import BuildTriangularLattice, GenerateJ1J2SpinModel

YC_NN = [(1, 0), (0, 1), (-1, 1)]  # e1, e2 (around the cylinder), e2 - e1
YC_NNN = [(1, 1), (-1, 2), (-2, 1)]


def _bonds(Lx, Ly, dxs, infinite):
    """ (site, site, direction) of the bonds of the YC cylinder, counted from the geometry: from each site (x, y) to
        (x + dx, y + dy mod Ly), within the cylinder for open x, every bond of the unit cell for an infinite one """
    out = []
    for x in range(Lx):
        for y in range(Ly):
            for dx, dy in dxs:
                x2 = x + dx
                if not infinite and not 0 <= x2 < Lx:
                    continue
                out.append(((x, y), (x2 % Lx, (y + dy) % Ly), (dx, dy)))
    return out


def _product_energy(Lx, Ly, J2, Delz, J1_e2, pair_value, infinite):
    """ the energy (per site for an infinite cylinder) of a product state with <S_i . S_j> = pair_value(i, j, Delz) """
    E = sum((J1_e2 if d == (0, 1) else 1.0) * pair_value(i, j, Delz) for i, j, d in _bonds(Lx, Ly, YC_NN, infinite))
    E += sum(J2 * pair_value(i, j, Delz) for i, j, _ in _bonds(Lx, Ly, YC_NNN, infinite))
    return E / (Lx * Ly) if infinite else E


def _lattice(Lx, Ly, bc_MPS, conserve="Sz"):
    bc = ("periodic", "periodic") if bc_MPS == "infinite" else ("open", "periodic")
    return BuildTriangularLattice(Lx, Ly, SpinHalfSite(conserve=conserve), bc_MPS, bc, "YC")


# product states, as (local state of site (x, y), <S_i . S_j>): Sz eigenstates give Delz Sz_i Sz_j, the spins along
# +-x give Sx_i Sx_j (no zz part)
UP, DOWN = np.array([1.0, 0.0]), np.array([0.0, 1.0])
PLUS, MINUS = np.array([1.0, 1.0]) / np.sqrt(2), np.array([1.0, -1.0]) / np.sqrt(2)
PRODUCT_STATES = {
    "stripes_around": (lambda x, y: UP if y % 2 == 0 else DOWN,  # e2 bonds antiparallel, e1 bonds parallel
                       lambda i, j, Delz: Delz * (0.25 if (i[1] - j[1]) % 2 == 0 else -0.25)),
    "stripes_along": (lambda x, y: UP if x % 2 == 0 else DOWN,  # e2 bonds parallel
                      lambda i, j, Delz: Delz * (0.25 if (i[0] - j[0]) % 2 == 0 else -0.25)),
    "x_polarized": (lambda x, y: PLUS, lambda i, j, Delz: 0.25),
    "x_stripes_around": (lambda x, y: PLUS if y % 2 == 0 else MINUS,
                         lambda i, j, Delz: 0.25 if (i[1] - j[1]) % 2 == 0 else -0.25),
}


@pytest.mark.parametrize("bc_MPS, Lx", [("finite", 4), ("infinite", 2)])
@pytest.mark.parametrize("state", list(PRODUCT_STATES))
@pytest.mark.parametrize("J1_e2", [None, 1.0, 1.7, 0.4])
def test_product_state_energies(bc_MPS, Lx, state, J1_e2):
    Ly, J2, Delz = 4, 0.3, 0.6
    lat = _lattice(Lx, Ly, bc_MPS, conserve=None)
    local, pair_value = PRODUCT_STATES[state]
    psi = MPS.from_product_state(lat.mps_sites(), [local(*lat.mps2lat_idx(i)[:2]) for i in range(lat.N_sites)],
                                 bc_MPS)
    E = GenerateJ1J2SpinModel(J2, Delz, lat, J1_e2=J1_e2)[0].H_MPO.expectation_value(psi)
    expected = _product_energy(Lx, Ly, J2, Delz, 1.0 if J1_e2 is None else J1_e2, pair_value, bc_MPS == "infinite")
    assert np.isclose(np.real(E), expected, rtol=0, atol=1e-12), (np.real(E), expected)


def _full_H(model):
    ed = ExactDiag.from_H_mpo(model.H_MPO, max_size=1e8)
    ed.build_full_H_from_mpo()
    return ed.full_H.to_ndarray()


def test_J1_e2_one_is_the_isotropic_model():
    lat = _lattice(2, 4, "finite")
    J2, Delz = 0.3, 0.7
    for theta in (None, 0.0, 0.4):
        H_iso = _full_H(GenerateJ1J2SpinModel(J2, Delz, lat, theta=theta)[0])
        H_one = _full_H(GenerateJ1J2SpinModel(J2, Delz, lat, theta=theta, J1_e2=1.0)[0])
        assert np.allclose(H_iso, H_one, rtol=0, atol=1e-13), theta


def test_hamiltonian_linear_in_J1_e2_and_the_e2_bonds_are_the_rings():
    """ H(J1_e2) = H(1) + (J1_e2 - 1) R, with R the Heisenberg model of the 4-site rings around the 2 x 4 cylinder:
        lowest eigenvalue 2 x (-2), and the flux model with J1_e2 at theta = 0 is the real one """
    lat = _lattice(2, 4, "finite")
    J2 = 0.3
    H = {a: _full_H(GenerateJ1J2SpinModel(J2, 1.0, lat, J1_e2=a)[0]) for a in (1.0, 2.0, 1.6)}
    R = H[2.0] - H[1.0]
    assert np.allclose(H[1.6], H[1.0] + 0.6 * R, rtol=0, atol=1e-13)
    assert np.allclose(R, R.conj().T) and abs(np.trace(R)) < 1e-10
    assert np.isclose(np.linalg.eigvalsh(R)[0], -4.0, rtol=0, atol=1e-12)
    H_flux0 = _full_H(GenerateJ1J2SpinModel(J2, 1.0, lat, theta=0.0, J1_e2=1.6)[0])
    assert np.allclose(H_flux0, H[1.6], rtol=0, atol=1e-13)


def test_J1_e2_refused_off_yc_and_at_zero():
    xc = BuildTriangularLattice(2, 2, SpinHalfSite(conserve="Sz"), "finite", ("open", "periodic"), "XC")
    with pytest.raises(ValueError, match="YC spin lattice"):
        GenerateJ1J2SpinModel(0.1, 1.0, xc, J1_e2=1.2)
    with pytest.raises(ValueError, match="J1_e2 = 0"):
        GenerateJ1J2SpinModel(0.1, 1.0, _lattice(2, 4, "finite"), J1_e2=0.0)


# ---------------------------------------------------------------- the ramp

def _ground_state(lat, J2, Delz, chi, J1_e2=None):
    np.random.seed(0)
    psi = MPS.from_product_state(lat.mps_sites(), ["up", "down"] * (lat.N_sites // 2), lat.bc_MPS)
    model = GenerateJ1J2SpinModel(J2, Delz, lat, J1_e2=J1_e2)[0]
    info = dmrg.run(psi, model, {"mixer": True, "trunc_params": {"chi_max": chi, "svd_min": 1e-10},
                                 "max_E_err": 1e-12, "max_S_err": 1e-8, "min_sweeps": 10, "max_sweeps": 40})
    return psi, float(np.real(info["E"]))


def _save_init(path, psi):
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "psi_gs.pkl"), "wb") as f:
        pickle.dump(psi, f)
    return str(path) + "/"


def test_finite_J1_e2_ramp_follows_exact_ground_state(tmp_path):
    """ YC 2 x 4, J2 = 0.125: the energy at every J1_e2 of the ramp 1 -> 1.5 is the exact ground state energy """
    J2, lat = 0.125, _lattice(2, 4, "finite")
    psi, _ = _ground_state(lat, J2, 1.0, 16)
    init_dir = _save_init(tmp_path / "init", psi)
    scan = FI.TriangularFluxInsertionJ1J2DMRG(2, 4, "open-periodic", "finite", geometry="YC", initial_psi_dir=init_dir,
                                              J2=J2, chi_max=16, results_dir=str(tmp_path / "run") + "/",
                                              ramp="J1_e2", J1_e2_max=1.5, J1_e2_step=0.25, max_E_err=1e-12,
                                              max_S_err=1e-10, save_correlations=False)
    assert "J1_e2" in scan and "flux" not in scan
    for a in (1.0, 1.25, 1.5):
        assert np.any(np.isclose(scan["J1_e2"], a)), a
    E_exact = []
    for a in scan["J1_e2"]:
        ed = ExactDiag.from_H_mpo(GenerateJ1J2SpinModel(J2, 1.0, lat, J1_e2=a)[0].H_MPO, charge_sector=[0])
        ed.build_full_H_from_mpo()
        ed.full_diagonalization()
        E_exact.append(np.min(ed.E))
    np.testing.assert_allclose(scan["E"], E_exact, atol=1e-10)
    assert np.all(scan["converged"] == 1)


def test_infinite_J1_e2_ramp_writes_its_outputs(tmp_path):
    """ the gapped iMPS of the flux tests (YC4, J2 = 0.3, Delz = 2, chi 64), J1_e2 1 -> 1.1: a row and a directory per
        value, the scan columns renamed, the status done """
    J2, Delz = 0.3, 2.0
    lat = _lattice(2, 4, "infinite")
    psi, _ = _ground_state(lat, J2, Delz, 64)
    init_dir = _save_init(tmp_path / "init", psi)
    run_dir = str(tmp_path / "run") + "/"
    scan = FI.TriangularFluxInsertionJ1J2DMRG(2, 4, "periodic-periodic", "infinite", geometry="YC",
                                              initial_psi_dir=init_dir, J2=J2, Delz=Delz, chi_max=64, max_sweeps=8,
                                              n_tm_eigs=4, results_dir=run_dir, ramp="J1_e2", J1_e2_max=1.1,
                                              J1_e2_step=0.05, save_correlations=False)
    np.testing.assert_allclose(scan["J1_e2"], [1.0, 1.05, 1.1])
    assert list(scan["J1_e2_dir"]) == [FI.RampDirName("J1_e2", a) for a in (1.0, 1.05, 1.1)]
    for d in scan["J1_e2_dir"]:
        for f in ("entanglement_spectrum.csv", "transfer_matrix_Sz0.csv", "transfer_matrix_Sz1.csv"):
            assert os.path.exists(run_dir + d + f), d + f
    assert np.all(np.diff(scan["E"]) < 0)  # stronger antiferromagnetic e2 bonds lower the energy
    assert open(run_dir + FI.FLUX_STATUS_FILE).read().startswith("done\nlast accepted J1_e2 1.1")
    with open(run_dir + FI.CHECKPOINT_FILE, "rb") as f:
        assert np.isclose(pickle.load(f)["flux"], 1.1)


def test_ramp_dir_names(tmp_path):
    def name(**kw):
        return FI.CreateTriangularFluxCaseDir(str(tmp_path) + "/", "2", "6", ["periodic", "periodic"], "infinite",
                                              "YC", "/some/initial/run/", "stripe0", "0.125", "6000", **kw)

    base = str(tmp_path) + "/Lx_2_Ly_6_bc_pp_YC/infinite_init_stripe0_J2_0.125_chi_6000"
    assert name() == base + "/"
    assert name(ramp="flux", flux_step="0.05") == base + "_dflux_0.05/"
    assert name(ramp="J1_e2") == base + "_rampJ1e2/"
    assert name(ramp="J1_e2", J1_e2_step="0.05", flux_step="0.05") == base + "_rampJ1e2/"
    assert name(ramp="J1_e2", J1_e2_step="0.02") == base + "_rampJ1e2_dJ1e2_0.02/"
    with pytest.raises(ValueError, match="ramp must be one of"):
        name(ramp="J2")


def test_resume_params_of_runs_from_before_the_ramp(tmp_path):
    """ a flux_params.json without ramp is a flux insertion: resumed as one, refused as a J1_e2 ramp """
    params = {"lattice": "TriangularDMRGSpec", "geometry": "YC", "Lx": 2, "Ly": 6, "bc": ["periodic", "periodic"],
              "bc_MPS": "infinite", "conserve": True, "J2": 0.125, "Delz": 1.0, "initial_psi_dir": "/x/"}
    results_dir = str(tmp_path) + "/"
    with open(results_dir + FI.FLUX_PARAMS_FILE, "w") as f:
        json.dump(params, f)
    FI._CheckResumeParams(results_dir, dict(params, ramp="flux"))
    with pytest.raises(ValueError, match="ramp"):
        FI._CheckResumeParams(results_dir, dict(params, ramp="J1_e2"))
