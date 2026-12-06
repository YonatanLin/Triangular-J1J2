"""Steps 6-7: zip-up and variational fit against brute force (L = 12-14)."""
import numpy as np
import pytest

from factorized_gutzwiller.core import (sector_orbitals, sector_mps, SectorData, zipup_project, fit_projected,
                                        overlap_with_target, mps_to_vector)
from factorized_gutzwiller.reference import brute_force_projected, fidelity
from .conftest import random_hermitian, flux_chain, EXACT


def setup(kind, L, N_up, seed):
    if kind == "flux":
        t_up, t_dn = flux_chain(L, 0.7, seed), flux_chain(L, -0.4, seed + 1)
    else:
        t_up, t_dn = random_hermitian(L, seed), random_hermitian(L, seed + 1)
    Pu, Cu, _ = sector_orbitals(t_up, N_up)
    Pd, Cd, _ = sector_orbitals(t_dn, L - N_up)
    pu, pd = sector_mps(Cu, EXACT), sector_mps(Cd, EXACT)
    return pu, pd, SectorData(pu, pd, N_up), brute_force_projected(Pu, Pd)


@pytest.mark.parametrize("kind,L,N_up", [("random", 12, 6), ("random", 12, 5), ("flux", 14, 7), ("flux", 14, 8)])
def test_zipup_and_fit_converge(kind, L, N_up):
    pu, pd, sd, ref = setup(kind, L, N_up, seed=3)
    norm2 = np.vdot(ref, ref).real
    fz_prev = ff_prev = 0
    for chi_P in (4, 8, 16, 32, 64):
        z, log_norm = zipup_project(pu, pd, N_up, 2 * chi_P, chi_P=chi_P, sector_data=sd)
        assert max(z.chi) <= chi_P
        fz = fidelity(mps_to_vector(z), ref)
        ov_z = abs(overlap_with_target(z, sd))
        # overlap is w.r.t. the sector-truncated target (svd_min=1e-7), brute force is untruncated
        assert np.isclose(ov_z ** 2 / norm2, fz, rtol=1e-6)
        f, hist = fit_projected(z, pu, pd, N_up, chi_P, max_sweeps=6, sector_data=sd)
        ff = fidelity(mps_to_vector(f), ref)
        assert max(f.chi) <= chi_P
        # fit never lowers the zip-up overlap; sweeps are monotone
        assert np.isclose(hist[0], ov_z, rtol=1e-10)
        assert np.all(np.diff(hist) >= -1e-12 * hist[-1])
        assert ff >= fz - 1e-12
        assert np.isclose(hist[-1] ** 2 / norm2, ff, rtol=1e-6)
        # fidelity approaches 1 as chi_P grows
        assert ff >= ff_prev - 1e-10
        fz_prev, ff_prev = fz, ff
    assert ff > 1 - 1e-8                      # chi_P = 64 = 2^(L/2) for L=12; flux chains need less
    assert fz > 1 - 1e-2


def test_zipup_exact_lognorm():
    pu, pd, sd, ref = setup("random", 12, 6, seed=5)
    # zip-up needs chi_temp above the exact projected rank 2^(L/2) = 64: the right part is still
    # unprojected, so theta can have up to min(2 chi_temp, chi_up chi_dn) relevant singular values
    z, log_norm = zipup_project(pu, pd, 6, chi_temp=512, svd_min=1e-14, sector_data=sd)
    assert fidelity(mps_to_vector(z), ref) > 1 - 1e-10
    assert np.isclose(2 * log_norm, np.log(np.vdot(ref, ref).real), atol=1e-8)
