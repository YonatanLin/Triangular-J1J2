"""Brute-force reference amplitudes, comparison helpers and the old TeMFpy pipeline."""
from __future__ import annotations

import itertools

import numpy as np
from numpy.linalg import det

from temfpy import slater
import temfpy.gutzwiller as gutz

from .core import mps_to_vector


def spin_index(config):
    """TeNPy index of a spin configuration (0 = up, 1 = down), site 0 most significant."""
    idx = 0
    for s in config:
        idx = 2 * idx + s
    return idx


def brute_force_projected(Phi_up, Phi_dn, use_sign=True):
    """Full 2^L amplitude vector of P_G|psi> in the plain Abrikosov basis.

    ``<s|P_G|psi> = (-1)^{#{(x,y): x>y}} det Phi_up[x,:] det Phi_dn[y,:]``, x (y) the ascending
    up (down) sites of s.  Sector determinants of normalized orbitals, so the result has
    norm^2 = <psi|P_G|psi>.  Ground truth for L <~ 16."""
    L, N_up = Phi_up.shape
    assert Phi_dn.shape == (L, L - N_up)
    vec = np.zeros(2 ** L, dtype=np.complex128)
    for x in itertools.combinations(range(L), N_up):
        xs = set(x)
        y = [i for i in range(L) if i not in xs]
        amp = det(Phi_up[list(x), :]) * det(Phi_dn[y, :])
        if use_sign:
            amp *= (-1) ** sum(1 for xi in x for yi in y if xi > yi)
        vec[spin_index([0 if i in xs else 1 for i in range(L)])] = amp
    return vec


def slater_amplitudes(Phi):
    """Amplitudes det Phi[x,:] over all occupation configurations (2^L vector, site 0 most
    significant, index bit 1 = occupied)."""
    L, N = Phi.shape
    vec = np.zeros(2 ** L, dtype=np.complex128)
    for x in itertools.combinations(range(L), N):
        idx = sum(2 ** (L - 1 - i) for i in x)
        vec[idx] = det(Phi[list(x), :])
    return vec


def fidelity(a, b):
    """|<a|b>|^2 / (<a|a><b|b>) for vectors or TeNPy MPS."""
    if not isinstance(a, np.ndarray):
        a = mps_to_vector(a)
    if not isinstance(b, np.ndarray):
        b = mps_to_vector(b)
    return abs(np.vdot(a, b)) ** 2 / (np.vdot(a, a).real * np.vdot(b, b).real)


def _spin_tensors(mps):
    """Dense (vL, p, vR) tensors with the physical index in standard order (0 = up, 1 = down)."""
    out = []
    for i in range(mps.L):
        B = mps.get_B(i, 'B').transpose(['vL', 'p', 'vR']).to_ndarray()
        lab = mps.sites[i].state_labels
        out.append(B[:, [lab['up'], lab['down']], :])
    return out


def mps_overlap(a, b):
    """<a|b> of two spin-1/2 MPS with possibly different charge conventions (dense contraction,
    cost chi^3 per site; includes the ``norm`` attributes)."""
    E = np.ones((1, 1), dtype=np.complex128)
    for A, B in zip(_spin_tensors(a), _spin_tensors(b)):
        E = np.tensordot(E, B, axes=(1, 0))
        E = np.tensordot(A.conj(), E, axes=([0, 1], [0, 1]))
    return np.conj(a.norm) * b.norm * E.item()


def mps_fidelity(a, b):
    return abs(mps_overlap(a, b)) ** 2 / (abs(mps_overlap(a, a)) * abs(mps_overlap(b, b)))


def sz_correlations(vec, L):
    """<S^z_i S^z_j> of a 2^L spin vector (0 = up)."""
    p = np.abs(vec) ** 2
    p = p / p.sum()
    bits = (np.arange(2 ** L)[:, None] >> (L - 1 - np.arange(L))[None, :]) & 1
    sz = 0.5 - bits                                                   # up -> +1/2
    return np.einsum('k,ki,kj->ij', p, sz, sz)


def spin_correlations_mps(mps):
    """<S_i . S_j> matrix of a spin-1/2 MPS, = Sz Sz + (Sp Sm + Sm Sp) / 2 (works with or
    without Sz conservation)."""
    out = mps.correlation_function("Sz", "Sz")
    out = out + 0.5 * (mps.correlation_function("Sp", "Sm") + mps.correlation_function("Sm", "Sp"))
    return np.real_if_close(out, tol=1e6)


# ------------------------------------------------------------------------------------------
# Old pipeline: one TeMFpy MPS on 2L interleaved sites, then abrikosov(_ph)
# ------------------------------------------------------------------------------------------
def interleaved_C(C_up, C_dn, ph=True):
    """2L x 2L correlation matrix on sites (0 up, 0 dn, 1 up, ...).

    With ``ph`` the down sector is particle-hole transformed, h_i = f_{i dn}^dag:
    ``<h_j^dag h_i> = delta_ij - <f_i^dag f_j> = (1 - C_dn^T)_ij``.
    (``temfpy.slater.spinful_correlation_matrix`` uses ``1 - C`` instead, which equals this
    only for real C.)"""
    L = len(C_up)
    C2 = np.zeros((2 * L, 2 * L), dtype=np.complex128)
    C2[::2, ::2] = C_up
    C2[1::2, 1::2] = np.eye(L) - C_dn.T if ph else C_dn
    return C2


def old_pipeline_projected(C_up, C_dn, trunc_par, chi_P=None, ph=True, svd_min_P=1e-12):
    """The pipeline being replaced: C_to_MPS on 2L sites, abrikosov(_ph), canonicalize, compress.

    Returns ``(mps, chi_unprojected)``."""
    psi = slater.C_to_MPS(interleaved_C(C_up, C_dn, ph), dict(trunc_par))
    chi_unproj = max(psi.chi)
    psi.canonical_form()
    if ph:
        gutz.abrikosov_ph(psi, inplace=True)
    else:
        gutz.abrikosov(psi, inplace=True)
    psi.norm = 1.
    if chi_P is not None:
        psi.compress_svd({'chi_max': chi_P, 'svd_min': svd_min_P})
        psi.canonical_form_finite(renormalize=True)
        psi.norm = 1.
    return psi, chi_unproj
