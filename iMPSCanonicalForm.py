"""
tenpy's canonical_form_infinite2 with a cap on its fixed point iterations, logging of their errors, a retry with a
larger Krylov space and, as a last resort, a bounded relaxation of the tolerance.

tenpy's loop (MPS._canonical_form_right_orthogonalize, then _left_orthogonalize; Vanderstraeten et al. 2019 Alg. 1,
2) alternates a QR sweep with an Arnoldi solve for the dominant eigenvector of the mixed transfer matrix, for up to a
hard coded 10^4 iterations per stage, and logs nothing after the first one. Before each Arnoldi solve it sets
arnoldi_params['E_tol'] = err / 10, err the change of the gauge matrix over the last sweep, on the arnoldi_params we
pass. _SweepRecorder hooks that assignment: it records err and stops the loop (by raising) at the cap or when err
stalls. The stage is marked by wrapping psi._canonical_form_left_orthogonalize for the duration of the call (it only
notifies the recorder). While no stop happens the hooks only read, so tenpy's loop runs unchanged and gives bit
identical results (test_imps_canonical_form.py).

A stall is retried with a larger Krylov space (Arnoldi N_max, tenpy's default 20): for a gapless state the transfer
matrix gap is small, and 20 Krylov vectors may not resolve the dominant eigenvector to the accuracy the fixed point
needs. Only if that stops too is the tolerance relaxed, to twice the error reached (and at least doubled on each
further stop), up to max_tol. Every exit is checked: the state must be in canonical form (MPS.norm_test) to within
max(10 tol, 1e-10).
"""
import warnings

import numpy as np
from tenpy.tools.params import Config

# Arnoldi solves (fixed point iterations that did not converge) per stage (right, then left orthogonalization) and
# attempt. Calibration: after canonical_form_infinite1, the Dirac pi flux YC5 iMPS at chi 6000 (the cluster run
# PiFluxGutzwiller_12_8, reproduced locally) needs 1 per stage, from errors 5e-5 / 1e-5, and the YC6 one at chi 1000
# none; random iMPS (made non canonical by rescaling the physical leg, without infinite1) need up to 8 per stage
# from errors ~0.7 to 1e-12 (each solve gains about the factor 10 of E_tol = err / 10)
CANONICAL_FORM_MAX_ARNOLDI_CALLS = 30
# stalled: within a stage, none of the last CANONICAL_FORM_STALL_CALLS errors is below half the error before them
CANONICAL_FORM_STALL_CALLS = 3
# Krylov space of the retry after a stop (tenpy's Arnoldi default N_max is 20). The Krylov vectors are chi x chi
# matrices (block sparse), so the memory of the solve grows with it
CANONICAL_FORM_RETRY_N_MAX = 40
# largest tolerance a stalled state is accepted with; the pipeline asserts overlap(psi, psi) = 1 to 1e-7
CANONICAL_FORM_MAX_TOL = 1e-9
# relaxations of the tolerance before giving up
CANONICAL_FORM_MAX_RELAXATIONS = 6
# the canonical form check on exit: max of MPS.norm_test below max(factor * tol used, floor)
CANONICAL_CHECK_TOL_FACTOR = 10.
CANONICAL_CHECK_TOL_FLOOR = 1e-10
TENPY_CANONICAL_FORM_CUTOFF = 1e-15   # canonical_form_infinite2's default cutoff, which must not exceed tol
STAGES = ("right", "left")
# largest |1 - overlap| per unit cell of a canonical iMPS and the iMPS it was made from (CheckSameState). Intact ones
# give ~1e-15 (YC6 to YC9, chi_max up to 1000), damaged ones 3e-2, and the wrong one of two blocks half the relative
# difference of their norms. 1e-8 leaves room for a less accurate eigenvalue at large chi and for the relaxed tolerance
SAME_STATE_TOL = 1e-8


class CanonicalFormStopped(Exception):
    """ raised by _SweepRecorder inside tenpy's loop to stop it """


class _SweepRecorder(Config):
    """ arnoldi_params that records the error of every fixed point iteration that calls Arnoldi, per stage, and stops
        the loop at max_calls of them in a stage or when the errors of a stage stall """
    def __init__(self, options, max_calls, stall_calls):
        super().__init__(options, "arnoldi_params")
        self.max_calls = max_calls
        self.stall_calls = stall_calls
        self.errs = {stage: [] for stage in STAGES}
        self.stage = STAGES[0]
        self.stop_reason = None

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        if key != "E_tol":
            return
        errs = self.errs[self.stage]
        errs.append(10. * float(value))
        if len(errs) > self.max_calls:
            self.stop_reason = f"{self.stage} stage reached {self.max_calls} Arnoldi solves"
        elif self.stalled(errs):
            self.stop_reason = f"{self.stage} stage error stalled over {self.stall_calls} Arnoldi solves"
        if self.stop_reason is not None:
            raise CanonicalFormStopped(self.stop_reason)

    def stalled(self, errs):
        k = self.stall_calls
        return len(errs) > k and min(errs[-k:]) > 0.5 * errs[-k - 1]

    def reached(self):
        """ the error the stopped stage reached: the smallest of its last stall_calls errors """
        return min(self.errs[self.stage][-self.stall_calls:])

    def summary(self):
        n = sum(len(e) for e in self.errs.values())
        return (f"{n} Arnoldi solves, errors " + ", ".join(f"{stage} {_FormatErrs(self.errs[stage])}" for stage in STAGES)
                + ("" if self.stop_reason is None else f", stopped: {self.stop_reason}"))


def _FormatErrs(errs):
    return "[" + ", ".join(f"{e:.1e}" for e in errs) + "]"


def _RunAttempt(psi, tol, N_max, max_calls, stall_calls):
    """ one call of tenpy's canonical_form_infinite2, in place; returns (converged, recorder) """
    options = {} if N_max is None else {"N_max": N_max}
    recorder = _SweepRecorder(options, max_calls, stall_calls)
    name = "_canonical_form_left_orthogonalize"
    assert hasattr(psi, name), f"tenpy MPS has no {name}: the stage marking needs updating"
    left_orthogonalize = getattr(psi, name)

    def marked_left_orthogonalize(*args, **kwargs):
        recorder.stage = STAGES[1]
        return left_orthogonalize(*args, **kwargs)

    setattr(psi, name, marked_left_orthogonalize)   # instance attribute, shadows the method
    try:
        psi.canonical_form_infinite2(tol=tol, arnoldi_params=recorder,
                                     cutoff=min(TENPY_CANONICAL_FORM_CUTOFF, tol))
        converged = True
    except CanonicalFormStopped:
        converged = False
    finally:
        delattr(psi, name)
    return converged, recorder


def CheckCanonicalInfinite(psi, tol):
    """ raises unless psi is in canonical form (MPS.norm_test, normalized Schmidt values) to within
        max(CANONICAL_CHECK_TOL_FACTOR tol, CANONICAL_CHECK_TOL_FLOOR); returns the max norm_test deviation """
    psi.test_sanity()
    check_tol = max(CANONICAL_CHECK_TOL_FACTOR * tol, CANONICAL_CHECK_TOL_FLOOR)
    deviation = float(np.max(psi.norm_test()))
    schmidt = max(abs(np.sum(psi.get_SL(i) ** 2) - 1.) for i in range(psi.L))
    if deviation > check_tol or schmidt > check_tol:
        raise RuntimeError(f"iMPS not in canonical form after canonical_form_infinite2 (tol {tol:.1e}): norm_test "
                           f"deviation {deviation:.2e}, Schmidt value normalization error {schmidt:.2e}, "
                           f"allowed {check_tol:.1e}")
    return deviation


def OverlapPerUnitCell(psi_a, psi_b):
    """ |<a|b>| / sqrt(<a|a> <b|b>) per unit cell of two iMPS in any form and normalization: each <.|.> is the dominant
        eigenvalue of the transfer matrix of the tensors as they are, which the gauge on the bonds doesn't change """
    assert not psi_a.finite and not psi_b.finite
    eigenvalue = lambda a, b: abs(a.overlap(b, charge_sector=0, ignore_form=True, understood_infinite=True))
    return float(eigenvalue(psi_a, psi_b) / np.sqrt(eigenvalue(psi_a, psi_a) * eigenvalue(psi_b, psi_b)))


def CheckSameState(psi, psi_input, tol=SAME_STATE_TOL):
    """
        Raises unless the canonical iMPS psi is the state of psi_input, the iMPS before the canonical form (in any form).
        CheckCanonicalInfinite can't tell: canonical_form_infinite1 may return a wrong state, which is then made
        canonical. It drops the bond states of weight below 4e-16, but its eigensolver gives up to ~1e-14 for weights
        that are zero. When psi_input has two blocks, the one of smaller norm has zero weight, and may be kept in part.
        Its norm per unit cell then changes, and if it exceeds that of the other block, the remnant is what is returned.
        Returns the overlap per unit cell.
    """
    overlap = OverlapPerUnitCell(psi, psi_input)
    print(f"canonical form: 1 - overlap with the state before it {1. - overlap:.1e} per unit cell", flush=True)
    if not abs(1. - overlap) <= tol:   # also for nan
        raise RuntimeError(f"the canonical form changed the iMPS: overlap per unit cell {overlap:.10f} with the state "
                           f"before it, |1 - overlap| {abs(1. - overlap):.1e} exceeds {tol:.1e}")
    return overlap


def CanonicalFormInfinite2(psi, tol, max_tol=CANONICAL_FORM_MAX_TOL, max_calls=CANONICAL_FORM_MAX_ARNOLDI_CALLS,
                           stall_calls=CANONICAL_FORM_STALL_CALLS, retry_N_max=CANONICAL_FORM_RETRY_N_MAX,
                           first_N_max=None, max_relaxations=CANONICAL_FORM_MAX_RELAXATIONS):
    """
        psi.canonical_form_infinite2(tol=tol), in place, with at most max_calls Arnoldi solves per stage and attempt
        (see the module docstring). If tenpy's loop stops (cap or stall), it is rerun with Arnoldi N_max = retry_N_max;
        if that stops too, with the tolerance relaxed to twice the error the stopped stage reached (at least doubling
        the previous relaxed tolerance), at most max_relaxations times and only up to max_tol (else RuntimeError).
        Warns when a retry was needed. The result is checked to be canonical (CheckCanonicalInfinite).
        first_N_max: Arnoldi N_max of the first attempt, None: tenpy's default (as a plain canonical_form_infinite2).
        Returns the tolerance the state converged to.
    """
    assert not psi.finite
    assert max_tol >= tol
    converged, recorder = _RunAttempt(psi, tol, first_N_max, max_calls, stall_calls)
    print(f"canonical form (tol {tol:.1e}): {recorder.summary()}", flush=True)
    used_tol = tol
    if not converged:
        converged, recorder = _RunAttempt(psi, tol, retry_N_max, max_calls, stall_calls)
        print(f"canonical form retry with Arnoldi N_max {retry_N_max}: {recorder.summary()}", flush=True)
        if converged:
            warnings.warn(f"canonical_form_infinite2 converged to tol {tol:.1e} only with Arnoldi N_max "
                          f"{retry_N_max}", RuntimeWarning)
    n_relaxations = 0
    while not converged:
        if n_relaxations == max_relaxations:
            raise RuntimeError(f"canonical_form_infinite2 did not converge after {max_relaxations} relaxations of the "
                               f"tolerance, last {used_tol:.1e}: {recorder.summary()}")
        relaxed_tol = max(2. * recorder.reached(), 2. * used_tol)
        if relaxed_tol > max_tol:
            raise RuntimeError(f"canonical_form_infinite2 did not converge to tol {used_tol:.1e}, the next relaxed "
                               f"tolerance {relaxed_tol:.1e} exceeds max_tol {max_tol:.1e}: {recorder.summary()}")
        used_tol = relaxed_tol
        n_relaxations += 1
        converged, recorder = _RunAttempt(psi, used_tol, retry_N_max, max_calls, stall_calls)
        print(f"canonical form relaxed to tol {used_tol:.1e}: {recorder.summary()}", flush=True)
        if converged:
            warnings.warn(f"canonical_form_infinite2 stalled at tol {tol:.1e}, the state is canonical only to the "
                          f"relaxed tol {used_tol:.1e}", RuntimeWarning)
    deviation = CheckCanonicalInfinite(psi, used_tol)
    print(f"canonical form: tol {used_tol:.1e}, norm_test deviation {deviation:.1e}", flush=True)
    return used_tol
