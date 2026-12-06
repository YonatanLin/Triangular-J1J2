"""Steps 2-4: sector orbitals, brute-force reference, sector MPS and bond charges."""
import numpy as np
import pytest

from factorized_gutzwiller.core import sector_orbitals, sector_mps, up_bond_charges, mps_to_vector
from factorized_gutzwiller.reference import slater_amplitudes, brute_force_projected
from .conftest import random_hermitian, flux_chain, EXACT

CASES = [(8, 3, 0), (8, 4, 1), (10, 5, 2), (11, 4, 3), (12, 6, 4), (12, 7, 5)]


def test_sector_orbitals_C():
    t = random_hermitian(8, 0)
    Phi, C, e = sector_orbitals(t, 3)
    assert np.allclose(Phi.conj().T @ Phi, np.eye(3))
    assert np.allclose(C, C.conj().T) and np.isclose(np.trace(C).real, 3)
    # TeMFpy convention
    from temfpy.slater import correlation_matrix
    assert np.allclose(C, correlation_matrix(t, 3)[0])


def test_degenerate_fermi_level_raises():
    L = 8
    t = -(np.eye(L, k=1) + np.eye(L, k=-1)); t[0, -1] = t[-1, 0] = -1   # periodic ring: degenerate
    with pytest.raises(ValueError, match="degenerate"):
        sector_orbitals(t, 2)


@pytest.mark.parametrize("L,N,seed", CASES)
def test_single_sector_mps(L, N, seed):
    t = random_hermitian(L, seed) if seed % 2 == 0 else flux_chain(L, 0.7, seed)
    Phi, C, _ = sector_orbitals(t, N)
    psi = sector_mps(C, EXACT)
    a = mps_to_vector(psi)
    b = slater_amplitudes(Phi)
    fid = abs(np.vdot(a, b)) ** 2 / (np.vdot(a, a).real * np.vdot(b, b).real)
    assert fid > 1 - 1e-10


@pytest.mark.parametrize("L,N,seed", CASES)
def test_bond_charges(L, N, seed):
    t = random_hermitian(L, seed)
    _, C, _ = sector_orbitals(t, N)
    psi = sector_mps(C, EXACT)
    Q = up_bond_charges(psi, N)     # asserts edge values, range and charge rule internally
    assert len(Q) == L + 1
    assert all(q.dtype.kind == 'i' for q in Q)
    assert Q[0].tolist() == [0] and Q[-1].tolist() == [N]
    # Q is the particle number left of the bond: check against left Schmidt states explicitly
    j = L // 2
    A = None
    for i in range(j):
        Ai = psi.get_B(i, 'A').transpose(['vL', 'p', 'vR']).to_ndarray()
        A = Ai[0] if A is None else np.tensordot(A, Ai, axes=(-1, 0))
    A = A.reshape(2 ** j, -1)                     # left states on sites < j
    nums = np.array([bin(k).count("1") for k in range(2 ** j)])
    for a in range(A.shape[1]):
        w = np.abs(A[:, a]) ** 2
        assert np.allclose(nums[w > 1e-12], Q[j][a])


def test_brute_force_norm_matches_sum():
    L, N = 8, 4
    Phi_u, _, _ = sector_orbitals(random_hermitian(L, 0), N)
    Phi_d, _, _ = sector_orbitals(random_hermitian(L, 1), L - N)
    v = brute_force_projected(Phi_u, Phi_d)
    assert 0 < np.vdot(v, v).real < 1
