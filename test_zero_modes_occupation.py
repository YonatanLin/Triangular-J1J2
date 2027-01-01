"""
    The occupation of the zero modes of the Dirac pi flux ansatz on the XC cylinders (gs_manifold_index 0 to 3: the end
    where the zero modes of the up spinons and of the down holes are left empty, Gutzwiller.getZeroModesDict). The modes
    are at the ends of the long cylinders an iMPS is cut from, so the four options are the same iMPS, once the degenerate
    modes are separated to the two ends (Gutzwiller.SeparateZeroModesBySide): XC with Ly = 3 and flux 1 has two per end
    and spin, of which eigh returns combinations of both ends.
    The Slater iMPS is truncated by svd_min alone (chi_max does not limit it), at a value inside a gap of the Schmidt
    values of all cuts, so that the options keep the same Schmidt states. When chi_max cuts through (nearly) degenerate
    ones, rounding picks which are kept, and the options differ by the truncation error (XC with Ly = 2 and flux 0:
    1 - |overlap| 2e-4, 7e-5, 8e-6 and correlations 2e-3, 2e-3, 3e-4 at chi_max 100, 200, 400).
"""
import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest
from tenpy.networks.site import FermionSite

import Gutzwiller as G
from iMPSCanonicalForm import OverlapPerUnitCell
from Main import CalculateSpinSpinCorrelations, model_type_dirac

# Ly, flux, iMPS_Lx_factor, svd_min, number of zero modes (both spins, both ends)
CASES = [pytest.param(2, 0.0, 30, 1e-2, 4, id="XC4_flux0"), pytest.param(3, 1.0, 40, 0.1, 8, id="XC6_flux1")]
CHI_MAX = 5000   # not reached
OVERLAP_TOL = 1e-10       # 1 - |overlap| per unit cell
CORRELATION_TOL = 1e-9    # max |difference| of <S_i.S_j> within two unit cells


def _spec():
    return G.TriangularGutzwillerSpec("XC", model_type_dirac)


def _overlap(psi_a, psi_b):
    return abs(psi_a.overlap(psi_b, charge_sector=None, understood_infinite=True))


def _canonical_form_error(psi_slater, parity, psi):
    """ 1 - |overlap| of the canonical projected iMPS psi and the projection of psi_slater it was made from. In one
        parity sector the projected iMPS has two blocks of close norms (XC4_flux0: 0, XC6_flux1: 1; second eigenvalue of the
        transfer matrix 0.99 and 0.92 of the first), and for other svd_min (e.g. XC4_flux0 with 3e-3) canonical_form_infinite1
        may return neither of them: a state with an overlap of 0.97, which iMPSAbrikosovPH refuses """
    raw = psi_slater.copy()
    G.gutz.abrikosov_ph(raw, inplace=True, parity=parity, return_canonical=False)
    return 1 - OverlapPerUnitCell(psi, raw)


def _localized_modes(n=40, xi=1.0):
    """ two modes at each end of a chain of n sites, exponentially localized, orthonormal """
    x = np.arange(n)
    left = np.stack([np.exp(-x / xi), np.exp(-x / xi) * (-1.) ** x], axis=1)
    q, _ = np.linalg.qr(np.concatenate([left, left[::-1]], axis=1))
    return q


def test_separation_of_mixed_modes():
    """ any combination of the modes gives the same filled states at each end """
    modes = _localized_modes()
    rng = np.random.default_rng(0)
    projector = {"L": modes[:, :2] @ modes[:, :2].T, "R": modes[:, 2:] @ modes[:, 2:].T}
    for _ in range(5):
        U, _ = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
        separated, sides = G.SeparateZeroModesBySide(modes @ U)
        assert sorted(sides) == ["L", "L", "R", "R"]
        for side, P in projector.items():
            v = separated[:, [s == side for s in sides]]
            assert np.max(np.abs(v @ v.conj().T - P)) < 1e-12


def test_unseparated_modes_are_refused():
    with pytest.raises(AssertionError, match="not separated to the two ends"):
        G.SeparateZeroModesBySide(_localized_modes(xi=30.))


@pytest.mark.parametrize("Ly, flux, factor, svd_min, n_zero_modes", CASES)
def test_mean_field_states(Ly, flux, factor, svd_min, n_zero_modes, capsys):
    """ the options are different half filled Slater determinants, which differ only near the ends """
    Cs = []
    for gs in range(4):
        C, _, _ = G.iMPSChainCMatrix(_spec(), FermionSite("N"), 2, Ly, True, _spec().mean_field_params(flux, 0, True),
                                     factor, gs, True, 1e-9, 0.0)
        assert f"number of zero modes in pi flux model: {n_zero_modes}\n" in capsys.readouterr().out
        assert np.max(np.abs(C @ C - C)) < 1e-12 and np.isclose(np.trace(C).real, C.shape[0] // 2)
        Cs.append(C)
    n = Cs[0].shape[0]
    per_end = n_zero_modes // 4   # zero modes of each spin at each end
    N_left = [np.trace(C[:n // 2, :n // 2]).real - n // 4 for C in Cs]
    assert np.allclose(N_left, [-per_end, 0, 0, per_end], rtol=0, atol=1e-6), N_left
    middle = slice(n // 2 - 4 * Ly, n // 2 + 4 * Ly)   # a column on each side of the cut of the iMPS
    for a in range(4):
        for b in range(a + 1, 4):
            assert np.max(np.abs(Cs[a] - Cs[b])) > 0.1
            assert np.max(np.abs((Cs[a] - Cs[b])[middle, middle])) < 1e-10


@pytest.mark.parametrize("Ly, flux, factor, svd_min, n_zero_modes", CASES)
def test_projected_state_does_not_depend_on_the_occupation(Ly, flux, factor, svd_min, n_zero_modes):
    """ the projected iMPS of the four options, in both virtual parity sectors: overlaps and spin correlations """
    psis, corr = {}, {}
    for gs in range(4):
        psi, _, _ = G.GetFluxSlaterMPS(_spec(), 2, Ly, True, FermionSite("N"),
                                       {"chi_max": CHI_MAX, "svd_min": svd_min, "degeneracy_tol": 1e-12}, "infinite", gs,
                                       flux=flux, iMPS_Lx_factor=factor)
        assert max(psi.chi) < CHI_MAX // 2, "chi_max should not limit the Slater iMPS"
        psi.canonical_form()
        G.RescaleMPSForGutzwiller(psi)
        for parity in (0, 1):
            projected = psi.copy()
            G.iMPSAbrikosovPH(projected, parity)
            assert abs(_canonical_form_error(psi, parity, projected)) < OVERLAP_TOL
            sites = np.arange(2 * projected.L)
            psis[gs, parity] = projected
            corr[gs, parity] = CalculateSpinSpinCorrelations(projected, sites1=sites, sites2=sites)

    infidelity = {(gs, p): 1 - _overlap(psis[0, p], psis[gs, p]) for gs in (1, 2, 3) for p in (0, 1)}
    difference = {(gs, p): np.max(np.abs(corr[0, p] - corr[gs, p])) for gs in (1, 2, 3) for p in (0, 1)}
    print("1 - |overlap|", {k: f"{v:.1e}" for k, v in infidelity.items()})
    print("correlations", {k: f"{v:.1e}" for k, v in difference.items()})
    assert max(np.abs(list(infidelity.values()))) < OVERLAP_TOL, infidelity
    assert max(difference.values()) < CORRELATION_TOL, difference

    # the comparison does tell different states apart: the two parities
    assert _overlap(psis[0, 0], psis[0, 1]) < 0.9
    assert np.max(np.abs(corr[0, 0] - corr[0, 1])) > 1e-2
