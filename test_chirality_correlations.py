"""
Tests of the correlations of the scalar chirality of an iMPS (ChiralityCorrelations.py and the chirality_correlations_Lx_<Lx>
post-process): against the explicit sum over all terms with tenpy functions, and the long distance limit in a chiral state, in
the real state Psi + Psi* and in a real state.
"""
import pickle

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from tenpy.networks.site import FermionSite

import Gutzwiller as G
from ChiralityCorrelations import (DISTANCE_COLUMNS, LEVI_CIVITA, OPERATORS, PAIRS_COLUMNS, ChiralityCorrelations,
                                   ChiralityCorrelationsVsDistance)
from CreatePostProcessInput import WritePostProcessCondorCases
from Main import model_type_CSL
from PostProcess import IsSupportedPostProcessType, PostProcessResults
from test_chirality import _chirality, _lattice, _random_state
from test_cut_blocks import _real_double


def _naive(psi, sites_1, sites_2):
    """<chi chi'> by the sum of the 6 x 6 terms of chi = -(i / 2) sum_abc eps_abc O^a_i O^b_j O^c_k, O = (Sm, Sp, Sz)"""
    total = 0
    for abc, sign_1 in LEVI_CIVITA.items():
        for def_, sign_2 in LEVI_CIVITA.items():
            term = [(OPERATORS[o], int(s)) for o, s in zip(abc + def_, (*sites_1, *sites_2))]
            total += (-0.5j) ** 2 * sign_1 * sign_2 * psi.expectation_value_term(term)
    return total


def _compare_with_naive(psi, lat, n_cells, pairs):
    triangles, chirality, correlations = ChiralityCorrelations(psi, lat, n_cells, verbose=False)
    np.testing.assert_allclose(chirality, _chirality(psi, lat), atol=1e-14)
    n_overlapping, largest = 0, 0
    for r, t, m in pairs:
        sites = np.array(triangles[r]["sites"]), np.array(triangles[t]["sites"]) + m * psi.L
        expected = _naive(psi, *sites)
        assert abs(correlations[r, t, m] - np.real(expected)) < 1e-14, (r, t, m)
        n_overlapping += max(sites[0].min(), sites[1].min()) <= min(sites[0].max(), sites[1].max())
        largest = max(largest, abs(expected))
    assert 0 < n_overlapping < len(pairs) and largest > 0.01
    return correlations


@pytest.mark.parametrize("part", range(4))
def test_all_pairs_against_the_naive_sum(part):
    """Every pair of triangles of a random complex iMPS on YC3, up to the next unit cell: separate, interleaved, nested, and
    with 1, 2 or 3 common sites. (Of the first unit cell t >= r: the rest is by symmetry.)"""
    psi, lat = _random_state(0, Ly=3)
    pairs = [(r, t, m) for r in range(12) for t in range(12) for m in range(2) if m > 0 or t >= r]
    correlations = _compare_with_naive(psi, lat, 2, pairs[part::4])
    np.testing.assert_array_equal(correlations[:, :, 0], correlations[:, :, 0].T)


@pytest.mark.parametrize("Ly, real", [(4, True), (6, False)])
def test_sampled_pairs_against_the_naive_sum(Ly, real):
    """Real tensors, the cylinder of the YC6 runs, and larger distances"""
    psi, lat = _random_state(Ly, Ly=Ly, real=real)
    rng = np.random.default_rng(0)
    n = 4 * Ly
    pairs = [(r, t, m) for m, count in ((0, 30), (1, 20), (2, 10)) for r, t in rng.integers(n, size=(count, 2))]
    _compare_with_naive(psi, lat, 3, pairs)


def test_square_of_the_chirality():
    """chi^2 = 3 / 32 - (S_1.S_2 + S_2.S_3 + S_3.S_1) / 8 of a triangle of spins 1/2"""
    psi, lat = _random_state(5)
    triangles, _, correlations = ChiralityCorrelations(psi, lat, 1, verbose=False)
    for r, triangle in enumerate(triangles):
        i, j, k = triangle["sites"]
        bonds = sum(np.real(psi.expectation_value_term([("Sz", a), ("Sz", b)]) + psi.expectation_value_term([("Sp", a), ("Sm", b)]))
                    for a, b in ((i, j), (j, k), (k, i)))
        assert abs(correlations[r, r, 0] - (3 / 32 - bonds / 8)) < 1e-14


# ----------------------------------------------------------------------
# Long distances
# ----------------------------------------------------------------------
def _csl(csl_theta):
    """The Gutzwiller chiral spin liquid on YC4 (time reversal symmetric at csl_theta = 0)"""
    spec = G.TriangularGutzwillerSpec("YC", model_type_CSL, csl_theta=csl_theta)
    psi, _, _ = G.GetFluxSlaterMPS(spec, 2, 4, True, FermionSite("N"), {"chi_max": 100, "svd_min": 1e-6, "degeneracy_tol": 1e-12},
                                   "infinite", 0, flux=1.0, iMPS_Lx_factor=30)
    psi.canonical_form()
    G.RescaleMPSForGutzwiller(psi)
    G.iMPSAbrikosovPH(psi, 0)
    return psi, _lattice(4)


@pytest.fixture(scope="module")
def chiral_state():
    psi, lat = _csl(0.25)
    return psi, lat, ChiralityCorrelations(psi, lat, 12, verbose=False)


def test_chiral_state(chiral_state):
    """
    The correlation goes to <chi_r> <chi_t> != 0 at large distances, and its connected part to 0, exponentially: the iMPS is
    injective, so the connected part can't go to a constant.
    """
    _, lat, (triangles, chirality, correlations) = chiral_state
    assert np.min(np.abs(chirality)) > 0.05
    limit = np.outer(chirality, chirality)
    np.testing.assert_allclose(correlations[:, :, -1], limit, atol=1e-6)
    _, by_distance = ChiralityCorrelationsVsDistance(triangles, chirality, correlations, lat)
    distance, correlation, connected, max_connected, total = by_distance.T
    assert correlation[-1] == pytest.approx(np.mean(chirality) ** 2, rel=1e-2) and correlation[-1] > 2.5e-3
    assert max_connected[0] > 1e-2 and np.max(max_connected[distance > 20]) < 1e-6
    assert abs(total[-1] - total[distance < 16][-1]) < 1e-5  # the sum over all distances converges


def test_two_chiralities_in_a_real_state(chiral_state):
    """
    Psi + Psi* in real tensors: <chi> = 0, but the correlations are those of each of the chiralities, and go to <chi>^2 of
    one of them. Nothing is subtracted in the connected part, which goes to the same constant: long range order.
    """
    psi, lat, (triangles, chirality, correlations) = chiral_state
    cat = _real_double(psi, 1.47)
    assert cat.dtype.kind == "f"
    _, cat_chirality, cat_correlations = ChiralityCorrelations(cat, lat, 12, verbose=False)
    np.testing.assert_allclose(cat_chirality, 0, atol=1e-14)
    np.testing.assert_allclose(cat_correlations, correlations, atol=1e-9)
    np.testing.assert_allclose(cat_correlations[:, :, -1], np.outer(chirality, chirality), atol=1e-6)
    _, by_distance = ChiralityCorrelationsVsDistance(triangles, cat_chirality, cat_correlations, lat)
    distance, correlation, connected, _, total = by_distance.T
    np.testing.assert_array_equal(correlation, connected)
    far = connected[distance > 16]
    assert np.min(far) > 2.5e-3 and np.ptp(far) < 0.2 * np.mean(far)
    assert total[-1] - total[distance < 16][-1] > 0.1  # grows with the distance


def test_real_state_and_its_copies():
    """No chirality, so no difference between the correlation and its connected part, which decays. Two copies of the
    state, as in the YC6 runs, have the same correlations: no need to separate them."""
    psi, lat = _csl(0.0)
    triangles, chirality, correlations = ChiralityCorrelations(psi, lat, 12, verbose=False)
    copies_psi, _ = _random_state(2, real=True)
    single, double = (ChiralityCorrelations(state, _lattice(3), 4, verbose=False)[1:]
                      for state in (copies_psi, _real_double(copies_psi, 1.47)))
    np.testing.assert_allclose(single[0], 0, atol=1e-14)
    np.testing.assert_allclose(double[0], 0, atol=1e-14)
    np.testing.assert_allclose(double[1], single[1], atol=1e-12)
    assert np.max(np.abs(chirality)) < 1e-3
    near, far = (np.max(np.abs(correlations[:, :, m])) for m in (0, -1))
    assert near > 1e-2 and far < 1e-4


# ----------------------------------------------------------------------
# Distances and the post-process
# ----------------------------------------------------------------------
def test_distances():
    """The averages over the pairs at each distance, both directions, from an explicit loop over the triangles"""
    psi, lat = _random_state(0, Ly=3)
    n_cells, Lx, Ly = 3, 2, 3
    triangles, chirality, correlations = ChiralityCorrelations(psi, lat, n_cells, verbose=False)
    pairs, by_distance = ChiralityCorrelationsVsDistance(triangles, chirality, correlations, lat)
    assert pairs.shape == (12 * 12 * n_cells, len(PAIRS_COLUMNS)) and by_distance.shape[1] == len(DISTANCE_COLUMNS)
    # triangles are in the order x, y, (up, down), with the centers at the columns x + 1 / 3 and x + 2 / 3
    x = [k // (2 * Ly) + (1 + k % 2) / 3 for k in range(12)]
    values = {}
    for r in range(12):
        for t in range(12):
            for m in range(-n_cells + 1, n_cells):
                C = correlations[r, t, m] if m >= 0 else correlations[t, r, -m]
                values.setdefault(round(3 * abs(x[t] + m * Lx - x[r])), []).append((C, C - chirality[r] * chirality[t]))
    total = 0
    for distance, correlation, connected, largest, cumulative in by_distance:
        C = np.array(values[round(3 * distance)])
        assert len(C) == 12 * Ly * (1 if distance == 0 else 2 if round(3 * distance) % 3 == 0 else 1)
        total += C[:, 1].sum() / 12
        np.testing.assert_allclose([correlation, connected, largest, cumulative],
                                   [*C.mean(axis=0), np.abs(C[:, 1]).max(), total], atol=1e-14)
    assert by_distance[-1, 0] == (n_cells - 1) * Lx
    for row in pairs[::17]:
        row = dict(zip(PAIRS_COLUMNS, row))
        r, t, m = (int(row[name]) for name in PAIRS_COLUMNS[:3])
        assert row["correlation"] == correlations[r, t, m] and row["is_up_target"] == (t % 2 == 0)
        assert row["distance_columns"] == pytest.approx(x[t] + m * Lx - x[r])


def test_post_process(tmp_path):
    psi, lat = _random_state(3)
    case_dir = tmp_path / "case"
    case_dir.mkdir()
    (case_dir / "run.log").touch()
    for fname, obj in (("psi_gs.pkl", psi), ("mps_lattice.pkl", lat)):
        with open(case_dir / fname, "wb") as f:
            pickle.dump(obj, f)
    name = "chirality_correlations_Lx_6"
    assert IsSupportedPostProcessType(name) and not IsSupportedPostProcessType("chirality_correlations_Lx_")
    WritePostProcessCondorCases(tmp_path, name, tmp_path / "cases.txt")
    assert (tmp_path / "cases.txt").read_text().split()[-1] == name
    PostProcessResults(str(case_dir), name)
    pairs, by_distance = ChiralityCorrelationsVsDistance(*ChiralityCorrelations(psi, lat, 3, verbose=False), lat)
    np.testing.assert_allclose(np.loadtxt(case_dir / name / "chirality_correlations.csv"), pairs, atol=1e-14)
    np.testing.assert_allclose(np.loadtxt(case_dir / name / "chirality_correlations_vs_distance.csv"), by_distance, atol=1e-14)
    assert (case_dir / name / "chirality_correlations_vs_distance.png").exists()
    for Lx in (2, 5):  # one unit cell, and not whole unit cells
        with pytest.raises(AssertionError, match="multiple"):
            PostProcessResults(str(case_dir), f"chirality_correlations_Lx_{Lx}")
