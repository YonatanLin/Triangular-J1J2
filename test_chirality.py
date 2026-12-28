"""
Tests of the chirality post-process (PostProcess.CalculateChirality): the chirality of the blocks of a real iMPS, which has none
itself, for the two chiralities Psi + Psi* and for two copies of a real state; and of the chirality of a triangle.
"""
import pickle

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from tenpy.networks.mps import MPS
from tenpy.networks.site import FermionSite, SpinHalfSite

import Gutzwiller as G
from Main import BuildTriangularLattice, model_type_CSL
from PostProcess import (CHIRALITY, CHIRALITY_COLUMNS, CHIRALITY_FILE, CHIRALITY_MAP_FILE, CollectPostProcessResults,
                         IsSupportedPostProcessType, PostProcessResults)
from test_cut_blocks import _conj, _real_double
from WaveFunctionProperties import compute_chirality_map, scalar_chirality_term


def _lattice(Ly):
    return BuildTriangularLattice(2, Ly, SpinHalfSite("Sz"), "infinite", ("periodic", "periodic"), "YC")


def _random_state(seed, Ly=3, chi=6, real=False):
    """A random iMPS that conserves Sz on 2 columns of the YC cylinder, with complex or real tensors."""
    lat = _lattice(Ly)
    np.random.seed(seed)
    psi = MPS.from_random_unitary_evolution(lat.mps_sites(), chi, ["up", "down"] * Ly, bc="infinite")
    psi.canonical_form()
    if real:
        Bs = [psi.get_B(i).unary_blockwise(np.real) for i in range(psi.L)]
        psi = MPS(psi.sites, Bs, [psi.get_SL(i % psi.L) for i in range(psi.L + 1)], bc="infinite", form=None)
        psi.canonical_form()
    psi.unit_cell_width = lat.mps_unit_cell_width
    return psi, lat


def _post_process(case_dir, psi, lat):
    """The rows of chirality.txt, as dicts, and the chirality of the triangles, a row per block."""
    case_dir.mkdir()
    for fname, obj in (("psi_gs.pkl", psi), ("mps_lattice.pkl", lat)):
        with open(case_dir / fname, "wb") as f:
            pickle.dump(obj, f)
    PostProcessResults(str(case_dir), CHIRALITY)
    assert (case_dir / "chirality.png").exists()
    rows = [dict(zip(CHIRALITY_COLUMNS, row)) for row in np.loadtxt(case_dir / CHIRALITY_FILE, ndmin=2)]
    return rows, np.loadtxt(case_dir / CHIRALITY_MAP_FILE)[:, -1].reshape(len(rows), -1)


def _chirality(psi, lat):
    return np.array([t["chirality"] for t in compute_chirality_map(psi, lat)])


def test_chirality_of_a_triangle():
    """
    All 6 terms of S_i . (S_j x S_k), its antisymmetry, and an eigenstate of it: (|duu> + w |udu> + w^2 |uud>) / sqrt(3), w =
    exp(+-2 pi i / 3), has the largest possible chirality, +-sqrt(3) / 4.
    """
    psi, lat = _random_state(0)
    six_terms = ((-0.5j, "Sm", "Sp", "Sz"), (0.5j, "Sm", "Sz", "Sp"), (0.5j, "Sp", "Sm", "Sz"),
                 (-0.5j, "Sz", "Sm", "Sp"), (-0.5j, "Sp", "Sz", "Sm"), (0.5j, "Sz", "Sp", "Sm"))
    for i, j, k in ((0, 3, 1), (2, 5, 0), (4, 7, 8)):
        chirality = scalar_chirality_term(psi, i, j, k)
        expected = sum(c * psi.expectation_value_term([(a, i), (b, j), (d, k)]) for c, a, b, d in six_terms)
        assert abs(chirality) > 1e-4 and abs(chirality - expected) < 1e-12
        assert abs(chirality + scalar_chirality_term(psi, i, k, j)) < 1e-12
    site = SpinHalfSite(None)
    up, down = site.state_index("up"), site.state_index("down")
    amplitudes = np.zeros((2, 2, 2), dtype=complex)
    for x in range(3):
        amplitudes[tuple(down if i == x else up for i in range(3))] = np.exp(2j * np.pi * x / 3) / np.sqrt(3)
    values = []
    for state in (amplitudes, amplitudes.conj()):
        theta = MPS.from_full([site] * 3, _npc(state, site), unit_cell_width=3)
        values.append(scalar_chirality_term(theta, 0, 1, 2))
    np.testing.assert_allclose(np.abs(values), np.sqrt(3) / 4, atol=1e-12)
    assert values[0] * values[1] < 0


def _npc(amplitudes, site):
    import tenpy.linalg.np_conserved as npc
    return npc.Array.from_ndarray(amplitudes, [site.leg] * 3, labels=["p0", "p1", "p2"])


@pytest.mark.parametrize("theta", [0.0, 1.47])
def test_two_chiralities_in_a_real_state(tmp_path, theta):
    """Psi + Psi* in real tensors, with the relative phase of the YC6 runs too: the chirality is in the blocks only."""
    psi, lat = _random_state(1)
    expected = _chirality(psi, lat)
    assert np.max(np.abs(expected)) > 0.01
    cat = _real_double(psi, theta)
    assert cat.dtype.kind == "f" and np.all(_chirality(cat, lat) == 0)
    rows, chirality = _post_process(tmp_path / "cat", cat, lat)
    assert len(rows) == 2
    sign = np.sign(chirality[0] @ expected)
    np.testing.assert_allclose(chirality, [sign * expected, -sign * expected], atol=1e-7)
    for row in rows:
        assert row["weight"] == pytest.approx(0.5) and row["chi"] == psi.chi[0]
        assert row["conj_overlap"] == pytest.approx(abs(psi.overlap(_conj(psi), understood_infinite=True)), abs=1e-7)
        assert row["conj_overlap"] < 0.99
    up = [t["orientation"] == "up" for t in compute_chirality_map(psi, lat)]
    assert rows[0]["chirality_up"] == pytest.approx(np.mean(chirality[0][up]))
    assert rows[0]["chirality_down"] == pytest.approx(np.mean(chirality[0][np.logical_not(up)]))


def test_copies_of_a_real_state_have_none(tmp_path):
    """The other possibility for the YC6 runs. The blocks have complex tensors, but the state of each is real."""
    psi, lat = _random_state(2, real=True)
    rows, chirality = _post_process(tmp_path / "copies", _real_double(psi, 1.47), lat)
    assert len(rows) == 2 and np.max(np.abs(chirality)) < 1e-6
    assert all(row["conj_overlap"] == pytest.approx(1, abs=1e-6) for row in rows)


def test_single_complex_state_and_collection(tmp_path):
    """As the runs from a <initial state>_complex start: one block, with its own chirality."""
    psi, lat = _random_state(3)
    rows, chirality = _post_process(tmp_path / "complex", psi, lat)
    assert len(rows) == 1 and rows[0]["weight"] == 1
    np.testing.assert_allclose(chirality[0], _chirality(psi, lat), atol=1e-12)
    assert IsSupportedPostProcessType(CHIRALITY)
    CollectPostProcessResults(tmp_path, CHIRALITY, tmp_path / "all.txt")
    np.testing.assert_allclose(np.loadtxt(tmp_path / "all.txt"), [0, *rows[0].values()])


@pytest.mark.parametrize("csl_theta", [0.25, 0.0])
def test_chiral_spin_liquid_in_a_real_state(tmp_path, csl_theta):
    """The Gutzwiller chiral spin liquid plus its complex conjugate on YC4, and the time reversal symmetric theta = 0."""
    spec = G.TriangularGutzwillerSpec("YC", model_type_CSL, csl_theta=csl_theta)
    psi, _, _ = G.GetFluxSlaterMPS(spec, 2, 4, True, FermionSite("N"), {"chi_max": 100, "svd_min": 1e-6, "degeneracy_tol": 1e-12},
                                   "infinite", 0, flux=1.0, iMPS_Lx_factor=30)
    psi.canonical_form()
    G.RescaleMPSForGutzwiller(psi)
    G.iMPSAbrikosovPH(psi, 0)
    rows, chirality = _post_process(tmp_path / "cat", _real_double(psi, 1.47), _lattice(4))
    assert len(rows) == 2
    if csl_theta == 0:
        assert np.max(np.abs(chirality)) < 1e-3 and rows[0]["conj_overlap"] > 0.999
        return
    assert np.all(np.sign(chirality) == np.sign(chirality[:, :1])) and chirality[0, 0] * chirality[1, 0] < 0
    assert np.min(np.abs(chirality)) > 0.05 and rows[0]["conj_overlap"] < 0.9
