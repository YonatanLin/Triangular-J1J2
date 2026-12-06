"""Sz-conserving output, conserve=None, and the correlation-matrix entry point used by the cluster pipeline
(Gutzwiller.FactorizedGutzwillerProjection)."""
import numpy as np
import pytest

from factorized_gutzwiller.core import projected_spin_mps, projected_spin_mps_from_C, sector_orbitals
from factorized_gutzwiller.lattice import triangular_yc_hoppings
from factorized_gutzwiller.reference import (brute_force_projected, fidelity, mps_fidelity, interleaved_C,
                                             old_pipeline_projected)
from .conftest import EXACT, flux_chain


@pytest.mark.parametrize("N_up", [6, 7])
def test_sz_output_matches_brute_force(N_up):
    L = 12
    H = triangular_yc_hoppings(3, 4, np.pi / 2, twist=0.3)
    ref = brute_force_projected(sector_orbitals(H, N_up)[0], sector_orbitals(H, L - N_up)[0])
    mps, _ = projected_spin_mps(H, H, N_up, L - N_up, EXACT, chi_P=64, max_sweeps=2)
    assert all(site.conserve == "Sz" for site in mps.sites)
    mps.test_sanity()
    assert fidelity(mps, ref) > 1 - 1e-10
    # total Sz is exact: every tensor block carries a definite 2 Sz charge
    Sz = sum(mps.expectation_value("Sz"))
    assert abs(Sz - (N_up - (L - N_up)) / 2) < 1e-12


def test_truncated_sz_output_is_symmetric():
    """With chi_P below the exact rank (degenerate Schmidt values across Sz sectors get cut), the output
    still conserves Sz and agrees with the conserve=None output."""
    L = 12
    H = flux_chain(L, 0.7, seed=3)
    a, da = projected_spin_mps(H, H, 6, 6, EXACT, chi_P=12, max_sweeps=4)
    b, db = projected_spin_mps(H, H, 6, 6, EXACT, chi_P=12, max_sweeps=4, conserve=None)
    a.test_sanity()
    assert b.sites[0].conserve in (None, "None")       # tenpy stores conserve=None as the string 'None'
    assert mps_fidelity(a, b) > 1 - 1e-12
    assert da["overlap_history"] == db["overlap_history"]
    assert all(np.diff(da["overlap_history"]) > -1e-12)


def test_from_C_matches_old_pipeline():
    """The particle-hole split C_dn = 1 - C_hole^T of the pipeline's interleaved C reproduces abrikosov_ph."""
    L = 12
    H = triangular_yc_hoppings(3, 4, np.pi / 2, twist=0.3)
    _, Cu, _ = sector_orbitals(H, 6)
    _, Cd, _ = sector_orbitals(H.conj(), 6)       # different, complex down sector
    C = interleaved_C(Cu, Cd, ph=True)
    C_up, C_dn = C[0::2, 0::2], np.eye(L) - C[1::2, 1::2].T
    new, diag = projected_spin_mps_from_C(C_up, C_dn, EXACT, chi_P=64, max_sweeps=2)
    old, _ = old_pipeline_projected(Cu, Cd, EXACT)
    assert (diag["N_up"], diag["N_dn"]) == (6, 6)
    assert mps_fidelity(new, old) > 1 - 1e-10


def test_from_C_errors():
    L = 8
    _, C, _ = sector_orbitals(flux_chain(L, 0.3), 4)
    with pytest.raises(ValueError, match="N_up \\+ N_dn"):
        projected_spin_mps_from_C(C, C[:, :] * 0, EXACT, 8)
    with pytest.raises(ValueError, match="Slater determinant"):
        projected_spin_mps_from_C(0.5 * np.eye(L), C, EXACT, 8)
