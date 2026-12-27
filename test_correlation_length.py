"""
Tests of the transfer_matrix_spectrum post-process and of the extrapolation of the correlation length over the bond
dimension (PostProcess.TransferMatrixSpectrum, FitInverseCorrelationLength, CorrelationLengthExtrapolation), on chains
whose correlation length is known: AKLT, the gapped XXZ and transverse field Ising chains, and the gapless spin-1/2
Heisenberg chain; and of the ring momenta on random iMPS that are translation invariant around the ring.
"""
import pickle

import numpy as np
import pytest
from tenpy.algorithms import dmrg
from tenpy.models.aklt import AKLTChain
from tenpy.models.tf_ising import TFIChain
from tenpy.models.xxz_chain import XXZChain
from tenpy.networks.mps import MPS
from tenpy.networks.site import SpinHalfSite

from Main import BuildTriangularLattice
from PostProcess import (CORRELATION_LENGTH_COLUMNS, CollectPostProcessResults, CorrelationLengthExtrapolation,
                         FitInverseCorrelationLength, IsSupportedPostProcessType, PostProcessResults,
                         TRANSFER_MATRIX_COLUMNS, TRANSFER_MATRIX_FILE, TRANSFER_MATRIX_SPECTRUM,
                         TransferMatrixSpectrum, _FirstNonDegenerate)

J, EPS, PHASE, K, QUALITY = 1, 4, 3, 5, 6  # columns of TransferMatrixSpectrum


# ----------------------------------------------------------------------
# iDMRG of chains, through the case dirs of the post-process
# ----------------------------------------------------------------------
def _write_case(case_dir, psi, lat, E=None):
    case_dir.mkdir()
    for fname, obj in (("psi_gs.pkl", psi), ("mps_lattice.pkl", lat)):
        with open(case_dir / fname, "wb") as f:
            pickle.dump(obj, f)
    if E is not None:
        np.savetxt(case_dir / "Energies.txt", [E])
    return case_dir


def _idmrg_cases(tmp_path, model, initial, chis, max_sweeps=40):
    """The post-processed case dirs of the iDMRG ground states at the bond dimensions chis, each from the previous.
    With 40 sweeps the inverse correlation lengths are converged to a relative error far below that of the fits."""
    psi = MPS.from_product_state(model.lat.mps_sites(), initial, "infinite",
                                 unit_cell_width=model.lat.mps_unit_cell_width)
    case_dirs = []
    for chi in chis:
        engine = dmrg.TwoSiteDMRGEngine(psi, model, {
            "trunc_params": {"chi_max": chi, "svd_min": 1e-10}, "mixer": chi == chis[0], "max_E_err": 1e-13,
            "max_S_err": 1e-8, "max_sweeps": max_sweeps, "N_sweeps_check": 10})
        E, psi = engine.run()
        psi.canonical_form()
        case_dirs.append(_write_case(tmp_path / f"chi_{chi}", psi.copy(), model.lat, E))
        PostProcessResults(str(case_dirs[-1]), TRANSFER_MATRIX_SPECTRUM)
    return case_dirs


def _table(case_dir):
    return np.loadtxt(case_dir / TRANSFER_MATRIX_FILE, ndmin=2)


def _eps_1(case_dirs, two_Sz):
    column = TRANSFER_MATRIX_COLUMNS.index
    return np.array([np.min(t[t[:, column("two_Sz")] == two_Sz, column("inverse_xi")]) for t in map(_table, case_dirs)])


def _xxz_inverse_correlation_length(Delta):
    """Exact, of the gapped phase Delta > 1: -ln k(q^2), Sec. IV B of PRX 8, 041033 (2018) (xi = 21.0729 at 1.5)."""
    n = np.arange(200)
    q2 = np.exp(-2 * np.arccosh(Delta))
    theta_2, theta_3 = 2 * np.sum(q2 ** ((n + 0.5) ** 2)), 1 + 2 * np.sum(q2 ** (n[1:] ** 2.0))
    return -np.log(theta_2 ** 2 / theta_3 ** 2)


# ----------------------------------------------------------------------
# gapped, known correlation length
# ----------------------------------------------------------------------
def _check_aklt(psi):
    """<S_i S_j> ~ (-1/3)^|i-j|: the transfer matrix of a site has the eigenvalues 1 and -1/3 (a triplet), no others."""
    spectrum = TransferMatrixSpectrum(psi, psi.L)
    assert spectrum[:, 0].tolist() == [0, 2]  # a single member of the triplet in each sector
    np.testing.assert_allclose(1 / spectrum[:, EPS], 1 / np.log(3), rtol=1e-6)
    np.testing.assert_allclose(np.abs(spectrum[:, PHASE]), np.pi if psi.L % 2 else 0, atol=1e-6)


@pytest.mark.parametrize("L", [2, 3])
def test_aklt_exact_state(L):
    _check_aklt(AKLTChain({"L": L, "bc_MPS": "infinite"}).psi_AKLT())


def test_aklt_from_dmrg():
    """The ground state of the bilinear-biquadratic chain at the AKLT point, found by iDMRG with a larger chi_max."""
    model = AKLTChain({"L": 2, "bc_MPS": "infinite"})
    psi = MPS.from_product_state(model.lat.mps_sites(), ["up", "down"], "infinite",
                                 unit_cell_width=model.lat.mps_unit_cell_width)
    E, psi = dmrg.TwoSiteDMRGEngine(psi, model, {"trunc_params": {"chi_max": 10, "svd_min": 1e-7}, "mixer": True,
                                                 "max_E_err": 1e-13, "max_sweeps": 200}).run()
    psi.canonical_form()
    assert E == pytest.approx(-2 / 3, abs=1e-10)
    assert psi.chi == [2, 2]
    _check_aklt(psi)


def test_xxz_reference_values():
    """Table I of PRX 8, 041033 (2018)."""
    for Delta, xi in ((1.1, 8482.801), (1.2, 347.131), (1.3, 85.1433), (1.4, 37.0497), (1.5, 21.0729)):
        assert 1 / _xxz_inverse_correlation_length(Delta) == pytest.approx(xi, rel=1e-5)


def test_gapped_xxz_extrapolates_to_the_exact_correlation_length(tmp_path):
    exact = _xxz_inverse_correlation_length(2.0)  # xi = 5.296
    model = XXZChain({"L": 2, "Jxx": 1.0, "Jz": 2.0, "hz": 0.0, "bc_MPS": "infinite"})
    case_dirs = _idmrg_cases(tmp_path, model, ["up", "down"], [16, 24, 32, 48, 64])
    results, _ = CorrelationLengthExtrapolation(case_dirs, tmp_path / "out")
    assert {r["two_Sz"] for r in results} == {0, 2}
    raw_error = _eps_1(case_dirs, 2)[-1] - exact
    assert raw_error > 0.1 * exact  # without the extrapolation 1 / xi is more than 10% too large
    for r in results:
        assert abs(r["eps_inf_linear"] - exact) < 0.05 * exact and abs(r["eps_inf_linear"] - exact) < raw_error / 3
        assert r["eps_inf_linear"] - r["eps_inf_linear_95"] > 0.15  # gapped: 0 is far outside


def test_gapped_ising_without_charge_conservation(tmp_path):
    exact = np.log(1.2)  # paramagnetic phase, xi = 5.48
    model = TFIChain({"L": 2, "J": 1.0, "g": 1.2, "bc_MPS": "infinite", "conserve": None})
    case_dirs = _idmrg_cases(tmp_path, model, ["up", "up"], [6, 8, 12, 16, 20])
    results, _ = CorrelationLengthExtrapolation(case_dirs, tmp_path / "out")
    assert all(np.isnan(r["two_Sz"]) for r in results)
    for r in results[:2]:
        assert r["eps_inf_linear"] == pytest.approx(exact, rel=0.02)


# ----------------------------------------------------------------------
# gapless
# ----------------------------------------------------------------------
def test_gapless_heisenberg_correlation_length_diverges(tmp_path):
    model = XXZChain({"L": 2, "Jxx": 1.0, "Jz": 1.0, "hz": 0.0, "bc_MPS": "infinite"})
    chis = [16, 24, 32, 48, 64]
    case_dirs = _idmrg_cases(tmp_path, model, ["up", "down"], chis)
    results, c = CorrelationLengthExtrapolation(case_dirs, tmp_path / "out")
    eps_1 = _eps_1(case_dirs, 2)
    assert np.all(np.diff(eps_1) < 0)  # xi grows with chi, as a power law: kappa = 1.34 for c = 1 (PRL 102, 255701)
    assert -np.polyfit(np.log(chis), np.log(eps_1), 1)[0] == pytest.approx(1.34, abs=0.2)
    assert c == pytest.approx(1.0, abs=0.1)
    assert len(results) > 0
    for r in results:  # 1 / xi extrapolates to 0: far below that of the runs, 0.0415 to 0.0065
        assert abs(r["eps_inf_linear"]) < 0.3 * eps_1[-1]
    assert (tmp_path / "out.png").exists()
    saved = np.loadtxt(tmp_path / "out.csv", ndmin=2)
    np.testing.assert_allclose(saved, [[r[name] for name in CORRELATION_LENGTH_COLUMNS] for r in results])


# ----------------------------------------------------------------------
# the fit
# ----------------------------------------------------------------------
@pytest.mark.parametrize("eps_inf", [0.0, 0.05])
@pytest.mark.parametrize("b", [0.8, 1.0, 1.2])
def test_fit_recovers_the_power_law(eps_inf, b):
    delta = np.geomspace(0.005, 0.1, 8)
    rng = np.random.default_rng(0)
    eps = eps_inf + 0.7 * delta ** b
    value, half_width, a, exponent = FitInverseCorrelationLength(delta, eps)["power"]
    assert (value, a, exponent) == pytest.approx((eps_inf, 0.7, b), abs=1e-6)
    value, half_width, _, _ = FitInverseCorrelationLength(delta, eps + rng.normal(0, 1e-4, len(delta)))["power"]
    assert 0 < half_width < 0.01 and abs(value - eps_inf) < 2 * half_width
    if b == 1:
        assert FitInverseCorrelationLength(delta, eps)["linear"][0] == pytest.approx(eps_inf, abs=1e-10)


def test_fit_with_few_points():
    assert np.all(np.isnan(FitInverseCorrelationLength([0.1, 0.2], [0.3, 0.4])["linear"]))
    fit = FitInverseCorrelationLength([0.1, 0.2, 0.3], [0.3, 0.4, 0.5])
    assert fit["linear"][0] == pytest.approx(0.2) and np.isnan(fit["power"][0])


def test_first_non_degenerate():
    assert _FirstNonDegenerate(np.array([0.1, 0.12, 0.13])) == 2
    assert _FirstNonDegenerate(np.array([0.2095, 0.2110, 0.2378, 0.2402])) == 3  # XXZ, Delta = 2, 2 Sz = 0
    assert _FirstNonDegenerate(np.array([0.1])) == 2


# ----------------------------------------------------------------------
# ring momentum
# ----------------------------------------------------------------------
def _random_ring_imps(Ly, seed, D=2, d=2):
    """
    A random complex iMPS of columns of Ly spins, exactly translation invariant around the ring and with no other
    symmetry: a random column tensor averaged over the translations, which act on the bond (C^D)^Ly by the cyclic shift
    of its factors; then split into sites.
    """
    rng = np.random.default_rng(seed)
    chi = D ** Ly
    shift = np.eye(chi).reshape((D,) * Ly + (chi,)).transpose([(y - 1) % Ly for y in range(Ly)] + [Ly]).reshape(chi, chi)
    A = rng.normal(size=(chi,) + (d,) * Ly + (chi,)) + 1j * rng.normal(size=(chi,) + (d,) * Ly + (chi,))
    A += 3 * np.eye(chi).reshape((chi,) + (1,) * Ly + (chi,))  # some correlation length
    symmetric = np.zeros_like(A)
    for _ in range(Ly):
        symmetric += A
        A = A.transpose([0] + [1 + (y - 1) % Ly for y in range(Ly)] + [Ly + 1])
        A = np.einsum("ab,b...c,cd->a...d", shift, A, shift.T)
    Bs, rest = [], symmetric
    for _ in range(Ly - 1):
        left = rest.shape[0]
        U, s, V = np.linalg.svd(rest.reshape(left * d, -1), full_matrices=False)
        keep = s > 1e-12 * s[0]
        Bs.append(U[:, keep].reshape(left, d, -1).transpose(1, 0, 2))
        rest = (s[keep, None] * V[keep]).reshape((np.sum(keep),) + rest.shape[2:])
    Bs.append(rest.transpose(1, 0, 2))
    psi = MPS.from_Bflat([SpinHalfSite(conserve=None)] * Ly, Bs, bc="infinite", form=None, unit_cell_width=1)
    psi.canonical_form()
    return psi


@pytest.mark.parametrize("Ly, seed", [(3, 2), (4, 1)])
def test_ring_momentum_of_correlations(Ly, seed):
    """
    The Fourier component C(R, q) = sum_y exp(-i q y) <Sz_(0,0) Sz_(R,y)> at q = 2 pi / Ly is a sum of lambda_j^R over the
    eigenvalues with K_j = q only. Those with K_j = -q are the complex conjugates, which have a different phase in these
    states and don't fit: the sign of K relative to the phase along the cylinder is tested too.
    """
    psi = _random_ring_imps(Ly, seed)
    spectrum = TransferMatrixSpectrum(psi, 1, Ly, n_eigs=40)
    np.testing.assert_allclose(spectrum[:12, QUALITY], 1, atol=1e-6)
    np.testing.assert_allclose(np.exp(1j * Ly * spectrum[:12, K]), 1, atol=1e-6)  # K = 2 pi m / Ly
    R = np.arange(20, 45)
    corr = psi.correlation_function("Sz", "Sz", sites1=[0], sites2=np.arange(Ly * (R[-1] + 1)))[0].reshape(-1, Ly)[R]
    q = 2 * np.pi / Ly
    corr_q = corr @ np.exp(-1j * q * np.arange(Ly))  # without the disconnected part, uniform around the ring
    lambdas = spectrum[:, 2] * np.exp(1j * spectrum[:, PHASE])

    def residual(sign):
        """relative residual of the fit of C(R, q) by the 5 largest eigenvalues with K = sign * q"""
        modes = lambdas[np.abs(np.exp(1j * spectrum[:, K]) - np.exp(1j * sign * q)) < 1e-4][:5]
        weight = np.abs(modes[0]) ** -R.astype(float)
        A = modes[None, :] ** R[:, None] * weight[:, None]
        coeffs = np.linalg.lstsq(A, corr_q * weight, rcond=None)[0]
        return np.linalg.norm(A @ coeffs - corr_q * weight) / np.linalg.norm(corr_q * weight)

    assert residual(1) < 0.01  # goes to 0 with the number of eigenvalues
    assert residual(-1) > 0.2


def test_case_dir_of_a_cylinder(tmp_path):
    """Two columns in the unit cell, through the case dir: the inverse correlation length per column, twice the phase."""
    psi = _random_ring_imps(3, 0)
    column = TransferMatrixSpectrum(psi, 1, 3, n_eigs=4)
    psi.enlarge_mps_unit_cell(2)
    lat = BuildTriangularLattice(2, 3, SpinHalfSite(conserve=None), "infinite", ("periodic", "periodic"), "YC")
    assert IsSupportedPostProcessType(TRANSFER_MATRIX_SPECTRUM)
    table = _table_of_case(tmp_path / "case", psi, lat)
    assert table.shape[1] == len(TRANSFER_MATRIX_COLUMNS)
    np.testing.assert_allclose(table[:, 0], psi.chi[0])
    np.testing.assert_allclose(table[:, 1], psi.entanglement_entropy(bonds=[0])[0])
    spectrum = table[:4, 3:]
    np.testing.assert_allclose(spectrum[:, EPS], column[:, EPS], rtol=1e-8)
    np.testing.assert_allclose(np.exp(1j * np.abs(spectrum[:, PHASE])), np.exp(1j * np.abs(
        np.angle(np.exp(2j * column[:, PHASE])))), atol=1e-6)
    np.testing.assert_allclose(np.cos(spectrum[:, K]), np.cos(column[:, K]), atol=1e-6)
    CollectPostProcessResults(tmp_path, TRANSFER_MATRIX_SPECTRUM, tmp_path / "all.csv")
    collected = np.loadtxt(tmp_path / "all.csv")
    np.testing.assert_allclose(collected[:, 1:], table)


def _table_of_case(case_dir, psi, lat):
    _write_case(case_dir, psi, lat)
    PostProcessResults(str(case_dir), TRANSFER_MATRIX_SPECTRUM)
    return _table(case_dir)


def test_no_ring_momentum_without_translation_invariance():
    psi = MPS.from_random_unitary_evolution([SpinHalfSite(conserve=None)] * 3, 8, ["up", "down", "up"], bc="infinite")
    psi.canonical_form()
    spectrum = TransferMatrixSpectrum(psi, 1, 3, n_eigs=3)
    assert np.all(np.isnan(spectrum[:, [K, QUALITY]])) and np.all(np.isfinite(spectrum[:, EPS]))
