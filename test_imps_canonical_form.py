"""iMPSCanonicalForm.CanonicalFormInfinite2, tenpy's canonical_form_infinite2 with a capped and logged fixed point loop:
bit identical to tenpy when the loop converges within the cap, the hooks see every Arnoldi solve of both stages, and
the retry paths (larger Krylov space, relaxed tolerance, a stop in the left stage) end in the same state, in canonical
form, or raise. CheckSameState: the canonical form of another state than the input raises."""
import warnings

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest
import tenpy.linalg.np_conserved as npc
import tenpy.networks.mps as tenpy_mps
from tenpy.algorithms.tebd import RandomUnitaryEvolution
from tenpy.networks.mps import MPS
from tenpy.networks.site import SpinHalfSite, FermionSite

import iMPSCanonicalForm as C

TOL = 1e-12
SAME_STATE_TOL = 1e-12   # 1 - |overlap| and the differences of <Sz_i> between two canonical forms of one state


def _random_imps(L=4, chi=32, scale=1.3, seed=0):
    """ a random Sz conserving iMPS, taken out of canonical form by rescaling the physical leg (as
        RescaleMPSForGutzwiller does); canonical_form_infinite2 needs 8 Arnoldi solves per stage on it """
    np.random.seed(seed)
    sites = [SpinHalfSite("Sz")] * L
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        psi = MPS.from_product_state(sites, ["up", "down"] * (L // 2), bc="infinite")
        RandomUnitaryEvolution(psi, {"N_steps": 10, "trunc_params": {"chi_max": chi}}).run()
    for i in range(L):
        psi.set_B(i, psi.get_B(i).scale_axis(np.array([1.0, scale]), axis="p"))
    return psi


def _gutzwiller_imps(virtual_parity, Ly=4, chi=64):
    """ the projected spin iMPS of the TeMFpy route as iMPSAbrikosovPH has it before canonical_form_infinite2 """
    import temfpy.gutzwiller as gutz
    import Gutzwiller as G
    spec = G.TriangularGutzwillerSpec("YC", "Dirac")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        psi, _, _ = G.GetFluxSlaterMPS(spec, 2, Ly, True, FermionSite(conserve="N"),
                                       {"chi_max": chi, "svd_min": G.svd_min_slater_default, "degeneracy_tol": 1e-12},
                                       "infinite", 0, flux=1.0)
        psi.canonical_form()
        G.RescaleMPSForGutzwiller(psi)
        gutz.abrikosov_ph(psi, inplace=True, parity=virtual_parity, return_canonical=False)
        psi.canonical_form_infinite1()
    return psi


def _assert_identical(psi, ref):
    """ bit identical tensors, Schmidt values and form """
    assert psi.form == ref.form
    for i in range(psi.L):
        B, B_ref = psi.get_B(i, form=None), ref.get_B(i, form=None)
        assert B.get_leg_labels() == B_ref.get_leg_labels()
        for leg, leg_ref in zip(B.legs, B_ref.legs):
            assert np.array_equal(leg.to_qflat(), leg_ref.to_qflat())
        assert np.array_equal(B.to_ndarray(), B_ref.to_ndarray()), f"B {i} differs"
        assert np.array_equal(psi.get_SL(i), ref.get_SL(i)), f"S {i} differs"
    assert psi.norm == ref.norm


def _assert_same_state(psi, ref):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert 1 - abs(psi.overlap(ref)) < SAME_STATE_TOL
    assert np.max(np.abs(psi.expectation_value("Sz") - ref.expectation_value("Sz"))) < SAME_STATE_TOL


def _reference(psi_factory, **kwargs):
    ref = psi_factory(**kwargs)
    ref.canonical_form_infinite2(tol=TOL)
    return ref


class _CountingArnoldi(tenpy_mps.Arnoldi):
    runs = 0

    def run(self):
        _CountingArnoldi.runs += 1
        return super().run()


def test_random_imps_matches_tenpy_bit_for_bit(monkeypatch):
    """ the essential test: converging within the cap, the hooks change nothing, and they record every Arnoldi solve
        of tenpy's loop (else the cap would silently not apply), in both stages """
    ref = _reference(_random_imps)
    monkeypatch.setattr(tenpy_mps, "Arnoldi", _CountingArnoldi)
    _CountingArnoldi.runs = 0
    psi = _random_imps()
    converged, recorder = C._RunAttempt(psi, TOL, None, C.CANONICAL_FORM_MAX_ARNOLDI_CALLS,
                                        C.CANONICAL_FORM_STALL_CALLS)
    assert converged
    n_right, n_left = len(recorder.errs["right"]), len(recorder.errs["left"])
    assert n_right >= 2 and n_left >= 2, "the test state should need several Arnoldi solves in each stage"
    assert n_right + n_left == _CountingArnoldi.runs
    assert "_canonical_form_left_orthogonalize" not in vars(psi), "the stage marking wrapper was not removed"
    _assert_identical(psi, ref)

    psi = _random_imps()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)   # no retry
        assert C.CanonicalFormInfinite2(psi, TOL) == TOL
    _assert_identical(psi, ref)


@pytest.mark.parametrize("virtual_parity", [0, 1])
def test_gutzwiller_imps_matches_tenpy_bit_for_bit(virtual_parity):
    ref = _gutzwiller_imps(virtual_parity)
    ref.canonical_form_infinite2(tol=TOL)
    psi = _gutzwiller_imps(virtual_parity)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert C.CanonicalFormInfinite2(psi, TOL) == TOL
    _assert_identical(psi, ref)


def test_stall_below_the_floor_relaxes_the_tolerance():
    """ tol 1e-17 is below the floating point floor of the error (~5e-16 here): tenpy would loop 10^4 times. The stall
        is retried with a larger Krylov space, then accepted at a relaxed tolerance with a warning """
    ref = _reference(_random_imps)
    psi = _random_imps()
    with pytest.warns(RuntimeWarning, match="canonical only to the relaxed tol"):
        used_tol = C.CanonicalFormInfinite2(psi, 1e-17)
    assert 1e-17 < used_tol < 1e-14
    C.CheckCanonicalInfinite(psi, 1e-14)
    _assert_same_state(psi, ref)


def test_stall_above_max_tol_raises():
    psi = _random_imps()
    with pytest.raises(RuntimeError, match="exceeds max_tol"):
        C.CanonicalFormInfinite2(psi, 1e-17, max_tol=1e-16)


def test_cap_is_retried_with_a_larger_krylov_space():
    """ a 2 vector Krylov space gains one decade per solve and reaches the cap of 8; the retry with N_max 40
        converges to the full tolerance """
    ref = _reference(_random_imps)
    psi = _random_imps()
    with pytest.warns(RuntimeWarning, match="only with Arnoldi N_max"):
        assert C.CanonicalFormInfinite2(psi, TOL, first_N_max=2, max_calls=8) == TOL
    C.CheckCanonicalInfinite(psi, TOL)
    _assert_same_state(psi, ref)


def test_cap_without_convergence_raises():
    """ capped at one solve per stage, every attempt stops, the relaxed tolerances exceed max_tol """
    psi = _random_imps()
    with pytest.raises(RuntimeError):
        C.CanonicalFormInfinite2(psi, TOL, max_calls=1, max_tol=1e-9)


def test_stop_in_the_left_stage_restarts_from_the_same_state(monkeypatch):
    """ a stop in the left stage leaves psi with the right orthonormal tensors of the finished right stage (and stale
        Schmidt values); the next attempt starts from them and ends in the same state """
    ref = _reference(_random_imps)
    psi = _random_imps()
    monkeypatch.setattr(C._SweepRecorder, "stalled", lambda self, errs: self.stage == "left" and len(errs) >= 2)
    converged, recorder = C._RunAttempt(psi, TOL, None, C.CANONICAL_FORM_MAX_ARNOLDI_CALLS,
                                        C.CANONICAL_FORM_STALL_CALLS)
    assert not converged and recorder.stage == "left" and len(recorder.errs["right"]) >= 2
    monkeypatch.undo()
    converged, recorder = C._RunAttempt(psi, TOL, None, C.CANONICAL_FORM_MAX_ARNOLDI_CALLS,
                                        C.CANONICAL_FORM_STALL_CALLS)
    assert converged
    assert len(recorder.errs["right"]) <= 1, "the right stage should start (nearly) converged"
    C.CheckCanonicalInfinite(psi, TOL)
    _assert_same_state(psi, ref)


def test_canonical_check_detects_a_non_canonical_state():
    psi = _random_imps()   # canonical form broken by the rescaled physical leg
    with pytest.raises(RuntimeError, match="not in canonical form"):
        C.CheckCanonicalInfinite(psi, TOL)


def _two_block_imps(a, b, ratio):
    """ the iMPS with the blocks a and b (canonical) on its bonds, b with ratio times the norm of a per unit cell """
    Bs = []
    for i in range(a.L):
        A, B = [psi.get_B(i).transpose(["vL", "p", "vR"]) for psi in (a, b)]
        Bs.append(npc.grid_concat([[A, None], [None, B * (np.sqrt(ratio) if i == 0 else 1.)]], axes=["vL", "vR"]))
    S = [np.ones(B.shape[0]) for B in Bs]
    return MPS(a.sites, Bs, S + S[:1], bc="infinite", form=None, unit_cell_width=a.unit_cell_width)


def _canonical(psi):
    psi.canonical_form_infinite1()
    C.CanonicalFormInfinite2(psi, TOL)
    return psi


def test_same_state_in_any_form_and_normalization():
    psi = _random_imps(chi=16)
    canonical = _canonical(psi.copy())
    for i in range(psi.L):
        psi.set_B(i, psi.get_B(i, form=None) * (1.7 + 0.3 * i), form=None)
    assert abs(1 - C.CheckSameState(canonical, psi)) < SAME_STATE_TOL


def test_another_state_raises():
    a, b = [_canonical(_random_imps(chi=16, seed=seed)) for seed in (0, 1)]
    with pytest.raises(RuntimeError, match="canonical form changed the iMPS"):
        C.CheckSameState(a, b)


def test_wrong_block_raises():
    """ of two blocks with norms 1 and 0.97, only the larger is the state; the overlap of the other is sqrt(0.97) """
    a, b = [_canonical(_random_imps(chi=16, seed=seed)) for seed in (0, 1)]
    psi = _two_block_imps(a, b, 0.97)
    assert abs(1 - C.CheckSameState(a, psi)) < SAME_STATE_TOL
    assert abs(C.OverlapPerUnitCell(b, psi) - np.sqrt(0.97)) < SAME_STATE_TOL
    with pytest.raises(RuntimeError, match="canonical form changed the iMPS"):
        C.CheckSameState(b, psi)


def test_gutzwiller_projection_raises_when_the_canonical_form_changes_the_state(monkeypatch):
    """ canonical_form_infinite1 returning another state: the result is canonical, and only CheckSameState notices """
    import Gutzwiller as G
    spec = G.TriangularGutzwillerSpec("YC", "Dirac")
    slater, _, _ = G.GetFluxSlaterMPS(spec, 2, 4, True, FermionSite(conserve="N"),
                                      {"chi_max": 64, "svd_min": G.svd_min_slater_default, "degeneracy_tol": 1e-12},
                                      "infinite", 0, flux=1.0)
    slater.canonical_form()
    G.RescaleMPSForGutzwiller(slater)
    G.iMPSAbrikosovPH(slater.copy(), 1)   # accepted

    infinite1 = MPS.canonical_form_infinite1

    def changes_the_state(self, *args, **kwargs):
        self.set_B(0, self.get_B(0, form=None).scale_axis(np.array([1.0, 1.1]), axis="p"), form=None)
        return infinite1(self, *args, **kwargs)

    monkeypatch.setattr(MPS, "canonical_form_infinite1", changes_the_state)
    with pytest.raises(RuntimeError, match="canonical form changed the iMPS"):
        G.iMPSAbrikosovPH(slater.copy(), 1)
