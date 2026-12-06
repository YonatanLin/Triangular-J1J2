"""Step 8: the up sector as a TeNPy MPO acting on the down MPS."""
import numpy as np
import pytest

from factorized_gutzwiller.core import zipup_project, mps_to_vector
from factorized_gutzwiller.mpo_route import mpo_project, up_sector_as_mpo
from factorized_gutzwiller.reference import fidelity
from .test_zipup_fit import setup


def test_apply_naively_is_exact():
    pu, pd, sd, ref = setup("random", 10, 4, seed=7)
    mpo, psi = up_sector_as_mpo(None, 4, sector_data=sd)
    assert mpo.chi == [1] + [B.shape[2] for B in sd.Bu[:-1]] + [1]
    mpo.apply_naively(psi)
    v = mps_to_vector(psi)
    assert fidelity(v, ref) > 1 - 1e-10


@pytest.mark.parametrize("method", ["SVD", "zip_up", "variational"])
def test_mpo_apply(method):
    pu, pd, sd, ref = setup("random", 12, 5, seed=3)
    exact, _ = mpo_project(pu, pd, 5, 64, method=method, sector_data=sd)
    assert fidelity(exact, ref) > 1 - 1e-10
    approx, _ = mpo_project(pu, pd, 5, 16, method=method, sector_data=sd)
    assert max(approx.chi) <= 16 and fidelity(approx, ref) > 0.8
    if method == "zip_up":     # TeNPy's zip-up is the same algorithm as ours
        ours, _ = zipup_project(pu, pd, 5, 32, chi_P=16, sector_data=sd)
        assert np.isclose(fidelity(ours, ref), fidelity(approx, ref), atol=1e-8)
