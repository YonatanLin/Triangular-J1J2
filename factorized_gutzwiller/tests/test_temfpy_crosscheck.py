"""TeMFpy cross-check on small triangular cylinders with a staggered-flux ansatz, and the
public entry point."""
import numpy as np
import pytest

from factorized_gutzwiller.core import projected_spin_mps, sector_orbitals
from factorized_gutzwiller.lattice import triangular_yc_hoppings
from factorized_gutzwiller.reference import (brute_force_projected, fidelity, old_pipeline_projected,
                                             spin_correlations_mps, mps_fidelity)
from .conftest import EXACT

# (Lx, Ly, N_up): YC4x3 at N_up = N_dn and in a Zeeman sector (old pipeline exact here)
CASES = [(3, 4, 6), (3, 4, 7)]


@pytest.mark.parametrize("Lx,Ly,N_up", CASES)
def test_crosscheck_abrikosov_ph(Lx, Ly, N_up):
    L = Lx * Ly
    H = triangular_yc_hoppings(Lx, Ly, np.pi / 2, twist=0.3)
    Pu, Cu, _ = sector_orbitals(H, N_up)
    Pd, Cd, _ = sector_orbitals(H, L - N_up)
    ref = brute_force_projected(Pu, Pd)
    old, _ = old_pipeline_projected(Cu, Cd, EXACT)
    new, diag = projected_spin_mps(H, H, N_up, L - N_up, EXACT, chi_P=2 ** (L // 2), method="fit",
                                   max_sweeps=2)
    assert fidelity(new, ref) > 1 - 1e-10
    assert fidelity(old, ref) > 1 - 1e-10
    assert mps_fidelity(new, old) > 1 - 1e-10
    assert np.allclose(spin_correlations_mps(new), spin_correlations_mps(old), atol=1e-6)


def test_entry_point_diagnostics_and_errors():
    H = triangular_yc_hoppings(3, 4, np.pi / 2, twist=0.3)
    mps, d = projected_spin_mps(H, H.conj(), 6, 6, {"chi_max": 16, "svd_min": 1e-7}, chi_P=24,
                                method="fit", max_sweeps=3)
    assert max(mps.chi) <= 24 and abs(mps.norm_test()).max() < 1e-10
    for k in ("chi0_up", "chi0_dn", "overlap_history", "timings", "peak_memory_MB", "log_norm_zipup"):
        assert k in d
    assert d["chi0_up"] <= 16
    assert np.all(np.diff(d["overlap_history"]) >= -1e-12)
    with pytest.raises(NotImplementedError):
        projected_spin_mps(H, H, 6, 6, EXACT, 8, pairing=np.ones((12, 12)))
    with pytest.raises(ValueError):
        projected_spin_mps(H, H, 6, 5, EXACT, 8)
    with pytest.raises(ValueError, match="degenerate"):
        H0 = triangular_yc_hoppings(3, 4, np.pi / 2, twist=0.0)
        projected_spin_mps(H0, H0, 6, 6, EXACT, 8)


def test_accuracy_converges_in_chi0():
    """Fidelity with brute force improves with the sector bond dimension chi0 at fixed chi_P."""
    H = triangular_yc_hoppings(3, 4, np.pi / 2, twist=0.3)
    Pu, _, _ = sector_orbitals(H, 6)
    ref = brute_force_projected(Pu, Pu)
    fids = []
    for chi0 in (4, 8, 16, 64):
        mps, _ = projected_spin_mps(H, H, 6, 6, {"chi_max": chi0, "svd_min": 1e-7}, chi_P=64, max_sweeps=2)
        fids.append(fidelity(mps, ref))
    assert np.all(np.diff(fids) > -1e-6) and fids[-1] > 1 - 1e-10 and fids[0] < 0.999


@pytest.mark.slow
def test_crosscheck_yc4x4():
    """YC4x4 (L = 16). The old pipeline would need chi ~ chi_up * chi_dn ~ 10^4 to be exact; at
    chi = 2048 it is converged to ~1e-5. The new pipeline (chi0 = 240, chi_P = 256) is exact, so
    F(new, old) must equal F(brute force, old)."""
    Lx, Ly, N = 4, 4, 8
    H = triangular_yc_hoppings(Lx, Ly, np.pi / 2, twist=0.3)
    Pu, Cu, _ = sector_orbitals(H, N)
    ref = brute_force_projected(Pu, Pu)
    new, diag = projected_spin_mps(H, H, N, N, EXACT, chi_P=256, max_sweeps=2, track_memory=False)
    assert fidelity(new, ref) > 1 - 1e-10
    old, chi_unproj = old_pipeline_projected(Cu, Cu, {"chi_max": 2048, "svd_min": 1e-7})
    f_old = fidelity(old, ref)
    assert f_old > 1 - 1e-4
    assert np.isclose(mps_fidelity(new, old), f_old, atol=1e-9)
    assert np.allclose(spin_correlations_mps(new), spin_correlations_mps(old), atol=1e-2)
