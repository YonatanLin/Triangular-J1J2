"""
Tests of the spin correlations of an iMPS by its unit cell translation invariance
(WaveFunctionProperties.CalculateInfiniteMPSSpinCorrelationComponents, the default of
CalculateSpinSpinCorrelationComponents for an iMPS) against the brute force calculation of all site pairs, and of the
spin_correlations_Lx_<Lx> post-process (PostProcess.CalculateSpinCorrelationsLx).
"""
import pickle

import numpy as np
import pytest
from tenpy.algorithms.tebd import RandomUnitaryEvolution
from tenpy.networks.mps import MPS
from tenpy.networks.site import SpinHalfSite

from Main import BuildKagomeLattice, BuildTriangularLattice
from WaveFunctionProperties import CalculateInfiniteMPSSpinCorrelationComponents, CalculateSpinSpinCorrelationComponents

COMPONENTS = ("total", "transverse", "xx", "longitudinal")


def _triangular(Lx, Ly, site, geometry="YC"):
    return BuildTriangularLattice(Lx, Ly, site, "infinite", ("periodic", "periodic"), geometry)


def _kagome(Lx, Ly, site):
    return BuildKagomeLattice(Lx, Ly, site, "infinite", ("periodic", "periodic"))


def _random_imps(lat, conserve, seed, chi=8):
    """A random iMPS on the unit cell lat: a Neel-like product state evolved by random two-site unitaries (complex,
    not translation invariant inside the unit cell)."""
    np.random.seed(seed)
    psi = MPS.from_product_state(lat.mps_sites(), ["up", "down"] * (lat.N_sites // 2), "infinite")
    RandomUnitaryEvolution(psi, {"N_steps": 6, "trunc_params": {"chi_max": chi, "svd_min": 1e-12}}).run()
    psi.canonical_form()
    return psi


def _brute_force(psi, lat):
    sites = np.arange(lat.N_sites)
    return CalculateSpinSpinCorrelationComponents(psi, lat, sites1=sites, sites2=sites)


@pytest.mark.parametrize("conserve", [None, "Sz"])
@pytest.mark.parametrize("build, Lx_uc, Ly, Lx", [(_triangular, 2, 3, 6), (_triangular, 1, 4, 5),
                                                  (_kagome, 1, 2, 4)])
def test_unit_cell_correlations_match_brute_force(conserve, build, Lx_uc, Ly, Lx):
    site = SpinHalfSite(conserve=conserve)
    psi = _random_imps(build(Lx_uc, Ly, site), conserve, seed=Lx_uc + Ly + Lx)
    lat = build(Lx, Ly, site)
    new = CalculateInfiniteMPSSpinCorrelationComponents(psi, lat.N_sites)
    ref = _brute_force(psi, lat)
    for name in COMPONENTS:
        assert new[name].shape == (lat.N_sites, lat.N_sites)
        np.testing.assert_allclose(new[name], ref[name], atol=1e-12, err_msg=name)
    # the default of CalculateSpinSpinCorrelationComponents for an iMPS (the DMRG / Gutzwiller runs) is the new method
    default = CalculateSpinSpinCorrelationComponents(psi, lat)
    for name in COMPONENTS:
        np.testing.assert_allclose(default[name], ref[name], atol=1e-12, err_msg=name)


def test_not_whole_unit_cells():
    site = SpinHalfSite(conserve=None)
    psi = _random_imps(_triangular(2, 2, site), None, seed=0)
    with pytest.raises(AssertionError):
        CalculateInfiniteMPSSpinCorrelationComponents(psi, 6)  # 1.5 unit cells
    # the default falls back to the brute force calculation
    lat = _triangular(3, 2, site)
    default = CalculateSpinSpinCorrelationComponents(psi, lat)
    np.testing.assert_allclose(default["total"], _brute_force(psi, lat)["total"], atol=1e-12)


def _write_case(tmp_path, name, psi, lat_pkl, mps_lat=None):
    """A case dir with the MPS psi_gs.pkl, lattice.pkl (the correlations lattice of the run) and, as the Gutzwiller
    runs save it, mps_lattice.pkl."""
    case_dir = tmp_path / name
    case_dir.mkdir()
    for fname, obj in (("psi_gs.pkl", psi), ("lattice.pkl", lat_pkl), ("mps_lattice.pkl", mps_lat)):
        if obj is not None:
            with open(case_dir / fname, "wb") as f:
                pickle.dump(obj, f)
    return case_dir


@pytest.mark.parametrize("lattice, Lx_uc, Ly, Lx, save_mps_lattice", [("triangular", 2, 3, 6, True),
                                                                     ("triangular_XC", 1, 4, 3, False),
                                                                     ("kagome", 1, 2, 3, False)])
def test_spin_correlations_Lx_postprocess(tmp_path, lattice, Lx_uc, Ly, Lx, save_mps_lattice):
    import matplotlib
    matplotlib.use("Agg")
    from PostProcess import IsSupportedPostProcessType, PostProcessResults

    build = {"triangular": _triangular, "triangular_XC": lambda Lx, Ly, s: _triangular(Lx, Ly, s, "XC"),
             "kagome": _kagome}[lattice]
    site = SpinHalfSite(conserve="Sz")
    mps_lat = build(Lx_uc, Ly, site)
    psi = _random_imps(mps_lat, "Sz", seed=Lx)
    case_dir = _write_case(tmp_path, lattice, psi, build(2 * Lx_uc, Ly, site), mps_lat if save_mps_lattice else None)

    post_process_type = f"spin_correlations_Lx_{Lx}"
    assert IsSupportedPostProcessType(post_process_type)
    PostProcessResults(str(case_dir), post_process_type)

    out_dir = case_dir / post_process_type
    ref = _brute_force(psi, build(Lx, Ly, site))
    for fname, name in (("spin_corr_x.csv", "total"), ("spin_corr_xx_x.csv", "xx"),
                        ("spin_corr_zz_x.csv", "longitudinal")):
        np.testing.assert_allclose(np.loadtxt(out_dir / fname), np.real(ref[name]), atol=1e-12, err_msg=fname)
    for fname in ("spin_corr_k.csv", "ks.csv", "ks_xx.csv", "ks_zz.csv", "special_points_structure_factor.csv",
                  "spin_components_structure_factor.csv", "spin_components_vs_distance.csv", "lattice.pkl",
                  "lattice.png", "momentum_space_correlations.png"):
        assert (out_dir / fname).exists(), fname
    with open(out_dir / "lattice.pkl", "rb") as f:
        assert tuple(pickle.load(f).Ls) == (Lx, Ly)

    if Lx_uc > 1:
        with pytest.raises(AssertionError, match="multiple"):
            PostProcessResults(str(case_dir), f"spin_correlations_Lx_{Lx + 1}")


def test_spin_correlations_Lx_type_names():
    from PostProcess import IsSupportedPostProcessType

    assert IsSupportedPostProcessType("spin_correlations_Lx_24")
    assert not IsSupportedPostProcessType("spin_correlations_Lx_")
    assert not IsSupportedPostProcessType("spin_correlations_Lx_24a")
