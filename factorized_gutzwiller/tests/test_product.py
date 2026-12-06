"""Step 5: exact product MPS against brute force; sign sensitivity."""
import numpy as np
import pytest

from factorized_gutzwiller.core import sector_orbitals, sector_mps, projected_product_mps, mps_to_vector
from factorized_gutzwiller.reference import brute_force_projected, fidelity, sz_correlations
from .conftest import random_hermitian, flux_chain, EXACT

# (L, N_up, seed): N_up == N_dn and N_up != N_dn
# random complex t at L <= 10 (chi_up*chi_dn <= 1024); flux chains (odd seed) at L = 12
CASES = [(8, 4, 0), (8, 3, 1), (10, 5, 2), (10, 6, 3), (12, 6, 5), (12, 5, 7)]


def make_sectors(L, N_up, seed):
    if seed % 2:
        t_up, t_dn = flux_chain(L, 0.7, seed), flux_chain(L, 0.7, seed + 100)
    else:
        t_up, t_dn = random_hermitian(L, seed), random_hermitian(L, seed + 100)
    Phi_u, C_u, _ = sector_orbitals(t_up, N_up)
    Phi_d, C_d, _ = sector_orbitals(t_dn, L - N_up)
    return Phi_u, Phi_d, sector_mps(C_u, EXACT), sector_mps(C_d, EXACT)


@pytest.mark.parametrize("L,N_up,seed", CASES)
def test_product_mps_matches_brute_force(L, N_up, seed):
    Phi_u, Phi_d, psi_u, psi_d = make_sectors(L, N_up, seed)
    ref = brute_force_projected(Phi_u, Phi_d)
    mps, log_norm = projected_product_mps(psi_u, psi_d, N_up)
    v = mps_to_vector(mps)
    assert fidelity(v, ref) > 1 - 1e-10
    assert np.isclose(np.exp(2 * log_norm), np.vdot(ref, ref).real, rtol=1e-8)
    assert np.isclose(np.vdot(v, v).real, 1, atol=1e-10)


@pytest.mark.parametrize("L,N_up,seed", CASES[:4])
def test_sign_sensitivity(L, N_up, seed):
    """Dropping D must be detected by fidelity, while <Sz Sz> cannot see it."""
    Phi_u, Phi_d, psi_u, psi_d = make_sectors(L, N_up, seed)
    ref = brute_force_projected(Phi_u, Phi_d)
    wrong, _ = projected_product_mps(psi_u, psi_d, N_up, use_sign=False)
    v = mps_to_vector(wrong)
    assert fidelity(v, ref) < 0.9
    assert np.allclose(sz_correlations(v, L), sz_correlations(ref, L), atol=1e-10)
    # and the brute force without the sign agrees with the sign-less MPS
    assert fidelity(v, brute_force_projected(Phi_u, Phi_d, use_sign=False)) > 1 - 1e-10
