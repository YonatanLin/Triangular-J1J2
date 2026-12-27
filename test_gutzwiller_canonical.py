"""The Gutzwiller pipeline (SpinonMeanFieldGutzwillerProjection) saves its projected spin (i)MPS psi_gutzwiller.pkl in
canonical form, for every route: TeMFpy (abrikosov_ph, iMPSAbrikosovPH for both virtual parities), the factorized
projection (finite and infinite) and the zz / xy Jastrow factors applied after it. The later analysis (correlations,
overlaps, entanglement) reads the Schmidt values and B tensors of the saved state as they are."""
import pickle
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

warnings.simplefilter("ignore")
import Gutzwiller

CANONICAL_TOL = 1e-10   # max of MPS.norm_test, the deviation of each site from left and right canonical form
                        # (all routes give ~1e-14)
SCHMIDT_NORM_TOL = 1e-10

FINITE = dict(bc_MPS="finite", Lx=4, chi_max=32)
INFINITE = dict(bc_MPS="infinite", Lx=2, chi_max=16)

CASES = {
    "temfpy_finite": dict(FINITE),
    "temfpy_finite_Z2": dict(FINITE, model_type="Z2"),
    "temfpy_finite_Z2piB": dict(FINITE, model_type="Z2piB", nnn_pairing=0.3),
    "temfpy_infinite_Z2piB": dict(INFINITE, model_type="Z2piB", nnn_pairing=0.3, virtual_parity=1),
    "temfpy_finite_Z2piA": dict(FINITE, model_type="Z2piA", onsite_pairing=0.3),
    "temfpy_infinite_Z2piA": dict(INFINITE, model_type="Z2piA", onsite_pairing=0.3, virtual_parity=1),
    "temfpy_infinite_nematic_Z2piA": dict(INFINITE, model_type="Z2piA", onsite_pairing=0.3, circ_hopping=0.85,
                                          nnn_hopping=-0.1, virtual_parity=0),
    "temfpy_finite_CSL": dict(FINITE, model_type="CSL", csl_theta=0.2),
    "temfpy_infinite_CSL": dict(INFINITE, model_type="CSL", csl_theta=0.2, virtual_parity=1),
    "factorized_finite_CSL": dict(FINITE, gutz_method="factorized", model_type="CSL", csl_theta=0.2),
    # flux 0 on YC4: the edge modes cross zero energy
    "factorized_infinite_CSL": dict(INFINITE, gutz_method="factorized", model_type="CSL", csl_theta=0.2, virtual_parity=1,
                                    fact_max_sweeps=4),
    "temfpy_infinite_vpar0": dict(INFINITE, virtual_parity=0),
    "temfpy_infinite_vpar1": dict(INFINITE, virtual_parity=1),
    "factorized_finite": dict(FINITE, gutz_method="factorized"),
    "factorized_infinite": dict(INFINITE, gutz_method="factorized", virtual_parity=1, fact_max_sweeps=4),
    "zz_jastrow_finite": dict(FINITE, jastrow_nn_zz=0.2),
    "zz_jastrow_infinite": dict(INFINITE, jastrow_nn_zz=0.2),
    # one Trotter step and a small bond dimension: the canonical form is restored after every MPO layer anyway
    "xy_jastrow_finite": dict(FINITE, jastrow_nn_xy=0.1, jastrow_trotter_res=0.1, jastrow_chi_max=32),
    "xy_jastrow_infinite": dict(INFINITE, jastrow_nn_xy=0.1, jastrow_trotter_res=0.1, jastrow_chi_max=32),
}


def _projected_psi(tmp_path, monkeypatch, Ly=4, geometry="YC", model_type="Dirac", bc_MPS="finite", **kwargs):
    """ runs the pipeline as a cluster job (results in the working directory) and loads the saved state """
    monkeypatch.setattr(Gutzwiller, "local", False)
    monkeypatch.chdir(tmp_path)
    Gutzwiller.SpinonTriangularLatticeMeanFieldGutzwillerProjection(Ly, geometry, bc_MPS, 0, model_type, **kwargs)
    plt.close("all")
    with open(tmp_path / "psi_gutzwiller.pkl", "rb") as f:
        return pickle.load(f)


def _assert_canonical(psi):
    psi.test_sanity()
    err = psi.norm_test()
    assert np.max(err) < CANONICAL_TOL, f"not canonical: max norm_test error {np.max(err):.2e} at site " \
                                        f"{np.unravel_index(np.argmax(err), err.shape)}"
    for i in range(psi.L + 1):
        S = psi.get_SL(i) if i < psi.L else psi.get_SR(psi.L - 1)
        assert abs(np.sum(S ** 2) - 1.0) < SCHMIDT_NORM_TOL, f"Schmidt values of bond {i} not normalized"
    assert abs(psi.norm - 1.0) < SCHMIDT_NORM_TOL


@pytest.mark.parametrize("case", list(CASES), ids=list(CASES))
def test_saved_state_is_canonical(tmp_path, monkeypatch, case):
    psi = _projected_psi(tmp_path, monkeypatch, **CASES[case])
    assert psi.finite == (CASES[case]["bc_MPS"] == "finite")
    _assert_canonical(psi)


def test_norm_test_detects_a_non_canonical_state(tmp_path, monkeypatch):
    """ the check is not vacuous: rescaling a physical index of one B tensor (RescaleMPSForGutzwiller does this to the
        Slater MPS, the projection's canonical form step undoes it) breaks it """
    psi = _projected_psi(tmp_path, monkeypatch, **FINITE)
    i = psi.L // 2
    B = psi.get_B(i)
    psi.set_B(i, B.scale_axis(np.array([1.0, 1.3]), axis="p"))
    assert np.max(psi.norm_test()) > CANONICAL_TOL
