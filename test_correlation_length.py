"""
Tests of the transfer_matrix_spectrum post-process and of the extrapolation of the correlation length over the bond
dimension (PostProcess.TransferMatrixSpectrum, FitInverseCorrelationLength, CorrelationLengthExtrapolation), on chains
whose correlation length is known: AKLT, the gapped XXZ and transverse field Ising chains, and the gapless spin-1/2
Heisenberg chain; and of the ring momenta on random iMPS that are translation invariant around the ring.
"""
import pickle

import numpy as np
import pytest
import tenpy.linalg.np_conserved as npc
from tenpy.algorithms import dmrg
from tenpy.models.aklt import AKLTChain
from tenpy.models.tf_ising import TFIChain
from tenpy.models.xxz_chain import XXZChain
from tenpy.networks.mps import MPS
from tenpy.networks.site import SpinHalfSite

from iMPSBlocks import InjectiveMPS, NumberOfUnitEigenvalues
from Main import BuildTriangularLattice
from PostProcess import (CORRELATION_LENGTH_COLUMNS, CollectPostProcessResults, CorrelationLengthExtrapolation,
                         FitInverseCorrelationLength, IsSupportedPostProcessType, PostProcessResults,
                         TRANSFER_MATRIX_COLUMNS, TRANSFER_MATRIX_FILE, TRANSFER_MATRIX_SPECTRUM,
                         TransferMatrixSpectrum, _FirstNonDegenerate, _Singlets)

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
# iMPS that are a direct sum of several states
# ----------------------------------------------------------------------
def _direct_sum(psi_1, psi_2, theta=0.0, norm_2=1.0, mix=0.0):
    """
    The iMPS with the blocks psi_1 and psi_2 of the same weight, psi_2 multiplied by norm_2 exp(i theta) per unit cell. If
    they are the same state, mix is the angle of a rotation between the copies, which hides the blocks and keeps the
    canonical form. Not brought to the canonical form by tenpy, which can remove one of the blocks.
    """
    Bs = [npc.grid_concat([[psi_1.get_B(i), None], [None, psi_2.get_B(i) * (norm_2 * np.exp(1j * theta) if i == 0 else 1)]],
                          axes=["vL", "vR"]) for i in range(psi_1.L)]
    if mix != 0:
        legs = [psi_1.get_B(0).get_leg("vL"), psi_1.get_B(0).get_leg("vL").conj()]
        one = npc.diag(1.0, legs[0], labels=["vL", "vR"])
        U = npc.grid_concat([[one * np.cos(mix), one * -np.sin(mix)], [one * np.sin(mix), one * np.cos(mix)]],
                            axes=["vL", "vR"])
        U_dagger = npc.grid_concat([[one * np.cos(mix), one * np.sin(mix)], [one * -np.sin(mix), one * np.cos(mix)]],
                                   axes=["vL", "vR"])
        Bs[0] = npc.tensordot(U, Bs[0], axes=["vR", "vL"])
        Bs[-1] = npc.tensordot(Bs[-1], U_dagger, axes=["vR", "vL"])
    S = [np.concatenate([psi_1.get_SL(i), psi_2.get_SL(i)]) / np.sqrt(2) for i in range(psi_1.L)]
    return MPS(psi_1.sites, Bs, S + S[:1], bc="infinite", form="B", unit_cell_width=psi_1.unit_cell_width)


def _random_state(seed, chi=8):
    """A random iMPS with 2 sites per unit cell, conserving Sz: a finite correlation length."""
    lat = XXZChain({"L": 2, "bc_MPS": "infinite", "sort_charge": True}).lat
    np.random.seed(seed)
    psi = MPS.from_random_unitary_evolution(lat.mps_sites(), chi, ["up", "down"], bc="infinite")
    psi.unit_cell_width = lat.mps_unit_cell_width
    psi.canonical_form()
    return psi, lat


@pytest.mark.parametrize("theta", [0.0, 0.01, 2.0686])
def test_copies_of_a_state(tmp_path, theta):
    """
    As in the (unconverged) YC6 iDMRG of J2 = 0.125, chi = 3000, init stripe60: two copies of a gapped state with a relative
    phase theta per unit cell, a "correlation length" of 3e5 columns, and ln(2) more entanglement entropy.
    """
    psi, lat = _random_state(0)
    copies = _direct_sum(psi, psi, theta, 1 - 1e-5, mix=0.7)
    assert abs(copies.entanglement_entropy(bonds=[0])[0] - psi.entanglement_entropy(bonds=[0])[0] - np.log(2)) < 1e-9
    expected = TransferMatrixSpectrum(psi, 2)
    spectrum = TransferMatrixSpectrum(copies, 2)
    assert np.sum(spectrum[:, EPS] < 2e-5) == 3  # of 4 = 2^2, besides the trivial one: the bug
    np.testing.assert_allclose(spectrum[3:7, EPS], expected[0, EPS], atol=1e-4)  # 4 times each of the others

    single = InjectiveMPS(copies)
    assert single.chi[0] == psi.chi[0]
    assert abs(single.entanglement_entropy(bonds=[0])[0] - psi.entanglement_entropy(bonds=[0])[0]) < 1e-6
    assert abs(abs(single.overlap(psi, understood_infinite=True)) - 1) < 1e-6
    np.testing.assert_allclose(TransferMatrixSpectrum(single, 2)[:, EPS], expected[:, EPS], atol=1e-5)
    # the energy of every bond is that of the copies
    model = XXZChain({"L": 2, "Jxx": 1.0, "Jz": 1.7, "hz": 0.3, "bc_MPS": "infinite", "sort_charge": True})
    energies = model.bond_energies(single)
    assert abs(energies[0] - energies[1]) > 1e-3
    np.testing.assert_allclose(energies, model.bond_energies(psi), atol=1e-9)
    norm = (1 + (1 - 1e-5) ** 2) / 2  # <copies|copies> per unit cell, one of the copies is not normalized
    np.testing.assert_allclose(energies, model.bond_energies(copies) / norm, atol=1e-9)

    case_dir = _write_case(tmp_path / "copies", copies, lat)  # through the post-process
    PostProcessResults(str(case_dir), TRANSFER_MATRIX_SPECTRUM)
    table = _table(case_dir)
    assert np.all(table[:, TRANSFER_MATRIX_COLUMNS.index("chi")] == psi.chi[0])
    np.testing.assert_allclose(table[:, TRANSFER_MATRIX_COLUMNS.index("inverse_xi")], expected[:, EPS], atol=1e-5)


@pytest.mark.parametrize("n_copies, theta", [(3, 0.0), (3, 0.9), (4, 0.0), (4, 0.9), (5, 0.9)])
def test_many_copies(n_copies, theta):
    """n copies have n^2 - 1 non-trivial eigenvalues of modulus 1: from 4 copies, more than the 12 that are computed."""
    psi, _ = _random_state(0)
    copies = psi
    for n in range(1, n_copies):  # weights 1/2, 1/4, ...: S is the sum of S of the state and of the entropy of the weights
        copies = _direct_sum(copies, psi, theta * n, 1 - 1e-6 * n)
    weights = 0.5 ** np.array([*range(1, n_copies), n_copies - 1])
    S = psi.entanglement_entropy(bonds=[0])[0]
    assert abs(copies.entanglement_entropy(bonds=[0])[0] - S + np.sum(weights * np.log(weights))) < 1e-9
    single = InjectiveMPS(copies)
    assert single.chi[0] == psi.chi[0]
    assert abs(single.entanglement_entropy(bonds=[0])[0] - S) < 1e-6
    assert abs(abs(single.overlap(psi, understood_infinite=True)) - 1) < 1e-6


def test_superposition_of_different_states():
    """Two states: 2 eigenvalues 1, one state is kept. A single state is returned as it is."""
    psi_1, psi_2 = _random_state(0)[0], _random_state(1)[0]
    assert InjectiveMPS(psi_1) is psi_1
    single = InjectiveMPS(_direct_sum(psi_1, psi_2))
    assert single.chi[0] == psi_1.chi[0]
    overlaps = [abs(single.overlap(psi, understood_infinite=True)) for psi in (psi_1, psi_2)]
    assert abs(max(overlaps) - 1) < 1e-6 and min(overlaps) < 0.9


def test_two_eigenvalues_exactly_1():
    """
    A complex state and its conjugate (two chiralities) in a real iMPS: two eigenvalues exactly 1. The eigensolver finds one
    of them unless the trivial one is removed, and the iMPS would pass for a single state.
    """
    psi = _random_state(0)[0]
    Bs = []
    for i in range(psi.L):
        x, y = [psi.get_B(i).unary_blockwise(part) for part in (np.real, np.imag)]
        Bs.append(npc.grid_concat([[x, -1 * y], [y, x]], axes=["vL", "vR"]))  # x + i y and x - i y
    S = [np.tile(psi.get_SL(i), 2) / np.sqrt(2) for i in (0, 1, 0)]
    both = MPS(psi.sites, Bs, S, bc="infinite", form="B", unit_cell_width=psi.unit_cell_width)
    assert both.dtype.kind == "f"
    single = InjectiveMPS(both)
    assert single.chi == psi.chi and single.dtype.kind == "c"
    np.testing.assert_allclose(TransferMatrixSpectrum(single, 2)[:, EPS], TransferMatrixSpectrum(psi, 2)[:, EPS], atol=1e-5)


def test_states_permuted_by_the_translation(capsys):
    """Two states that alternate from a unit cell to the next: eigenvalues 1 and -1, not a direct sum, left as it is."""
    psi_1 = _random_state(0)[0]
    psi_2 = psi_1.copy()  # the spins of one sublattice rotated around z: another state, on the same virtual legs
    psi_2.set_B(0, psi_1.get_B(0).scale_axis(np.exp([0, 2j]), "p"), form="B")
    assert abs(psi_1.overlap(psi_2, understood_infinite=True)) < 0.9
    psi = _direct_sum(psi_1, psi_2)
    one = npc.diag(1.0, psi_1.get_B(0).get_leg("vL"), labels=["vL", "vR"])
    swap = npc.grid_concat([[None, one], [one, None]], axes=["vL", "vR"])
    psi.set_B(psi.L - 1, npc.tensordot(psi.get_B(psi.L - 1), swap, axes=["vR", "vL"]), form="B")
    assert InjectiveMPS(psi) is psi
    assert "could not separate the blocks" in capsys.readouterr().out


def test_number_of_unit_eigenvalues(tmp_path):
    assert NumberOfUnitEigenvalues([3.02e-6, 3.02e-6, 5.29e-6, 0.636, 0.636]) == 3  # of the YC6 run
    assert NumberOfUnitEigenvalues([0.0, -1e-15, 0.5]) == 2
    assert NumberOfUnitEigenvalues([5e-4, 1.1e-3, 1.5e-3]) == 0  # a long correlation length
    assert NumberOfUnitEigenvalues([0.2, 0.4]) == 0
    assert NumberOfUnitEigenvalues([]) == 0
    assert NumberOfUnitEigenvalues([1e-6] * 12) == 12  # the end of the group is not seen
    # a table saved before InjectiveMPS is left out of the extrapolation
    table = np.zeros((4, len(TRANSFER_MATRIX_COLUMNS)))
    table[:, TRANSFER_MATRIX_COLUMNS.index("inverse_xi")] = [3e-6, 3e-6, 5e-6, 0.6]
    np.savetxt(tmp_path / TRANSFER_MATRIX_FILE, table)
    with pytest.raises(ValueError, match="no runs with a single state"):
        CorrelationLengthExtrapolation([tmp_path], tmp_path / "extrapolation")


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
    for two_Sz in (0, 2):  # the largest n is the least accurate (Sec. III of the paper)
        errors = [abs(r["eps_inf_linear"] - exact) for r in results if r["two_Sz"] == two_Sz]
        assert len(errors) == 3 and max(errors) < 0.05 * exact
        assert max(errors[:2]) < raw_error / 3 and errors[2] < raw_error / 2
    for r in results:
        assert np.isnan(r["S"])  # not SU(2) symmetric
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
# singlets and triplets
# ----------------------------------------------------------------------
def _multiplets_table(singlets, triplets, chi=100, splitting=2e-5):
    """A transfer matrix table with the (inverse_xi, phase) of singlets and triplets, whose two members are split."""
    rows = [(0, eps, phase) for eps, phase in singlets]
    rows += [(two_Sz, eps + (splitting if two_Sz == 2 else 0), phase) for eps, phase in triplets for two_Sz in (0, 2)]
    return np.array([[chi, 0.1 * np.log(chi), -0.5, two_Sz, j + 1, np.exp(-2 * eps), phase, eps, phase, 1.0]
                     for j, (two_Sz, eps, phase) in enumerate(sorted(rows))])


def test_singlets_of_an_SU2_symmetric_state():
    """As the chi = 6000 YC6 run: a singlet at 0.42283 next to a triplet at 0.42472, and a singlet of another momentum."""
    singlets = [(0.15516, 1.047), (0.19443, 0.0), (0.42283, 1.046), (0.42472, 0.0)]
    table = _multiplets_table(singlets, [(0.23233, 0.0), (0.42472, 1.047), (0.6, 0.0)])
    np.testing.assert_allclose(_Singlets(table, 0.3)[:, 7], [eps for eps, _ in singlets])
    # beyond the last 2 Sz = 2 row it is not known
    np.testing.assert_allclose(_Singlets(_multiplets_table(singlets, [(0.23233, 0.0)]), 0.3)[:, 7], [0.15516, 0.19443])
    assert _Singlets(_multiplets_table(singlets, [(0.23233, 0.0)], splitting=0.01), 0.3) is None  # not SU(2) symmetric
    assert _Singlets(table[table[:, 3] == 0], 0.3) is None


def test_extrapolation_does_not_mix_singlets_and_triplets(tmp_path):
    """A triplet crosses the second singlet as chi grows: the delta of the two lowest levels is not of one sector."""
    dirs = []
    for chi, delta, triplet in ((100, 0.3, 0.45), (200, 0.2, 0.42), (400, 0.1, 0.35)):
        eps = 0.05 + 0.5 * delta
        table = _multiplets_table([(eps + m * delta, 0.0) for m in (0, 1, 1.5, 2)],
                                  [(triplet, 0.0), (triplet + 0.2, 0.0), (1.5, 0.0)], chi)
        dirs.append(tmp_path / str(chi))
        dirs[-1].mkdir()
        np.savetxt(dirs[-1] / TRANSFER_MATRIX_FILE, table)
    results, _ = CorrelationLengthExtrapolation(dirs, tmp_path / "out")
    singlets = [r for r in results if r["two_Sz"] == 0]
    assert [r["n"] for r in singlets] == [2, 3, 4] and all(r["S"] == 0 for r in singlets)
    for r in singlets:
        assert r["eps_inf_linear"] == pytest.approx(0.05, abs=1e-9)
    assert all(np.isnan(r["S"]) for r in results if r["two_Sz"] == 2)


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
