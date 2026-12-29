"""
Tests of the correlations of the scalar chirality of an MPS (ChiralityCorrelations.py and the chirality_correlations_Lx_<Lx>
post-process): against the explicit sum over all terms with tenpy functions, and the long distance limit in a chiral state, in
the real state Psi + Psi* and in a real state; and, for a finite MPS, against those of the iMPS that it is cut from.
"""
import pickle

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from tenpy.networks.mps import MPS
from tenpy.networks.site import FermionSite, SpinHalfSite

import Gutzwiller as G
from ChiralityCorrelations import (DISTANCE_COLUMNS, LEVI_CIVITA, OPERATORS, PAIRS_COLUMNS, ChiralityCorrelations,
                                   ChiralityCorrelationsVsDistance)
from CreatePostProcessInput import WritePostProcessCondorCases
from Main import BuildTriangularLattice, model_type_CSL
from PostProcess import IsSupportedPostProcessType, PostProcessResults
from test_chirality import _chirality, _lattice, _random_state
from test_cut_blocks import _real_double
from WaveFunctionProperties import compute_chirality_map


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
    np.testing.assert_allclose(chirality, np.tile(_chirality(psi, lat)[:, None], n_cells), atol=1e-14)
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
    limit = np.outer(chirality[:, 0], chirality[:, -1])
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
    np.testing.assert_allclose(cat_correlations[:, :, -1], np.outer(chirality[:, 0], chirality[:, 0]), atol=1e-6)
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
                values.setdefault(round(3 * abs(x[t] + m * Lx - x[r])), []).append((C, C - chirality[r, 0] * chirality[t, 0]))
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


# ----------------------------------------------------------------------
# Finite MPS
# ----------------------------------------------------------------------
def _finite_lattice(Lx, Ly, remove_sites=None):
    return BuildTriangularLattice(Lx, Ly, SpinHalfSite("Sz"), "finite", ("open", "periodic"), "YC", remove_sites=remove_sites)


def _random_finite_state(lat, seed, chi=6):
    np.random.seed(seed)
    psi = MPS.from_random_unitary_evolution(lat.mps_sites(), chi, (["up", "down"] * lat.N_sites)[:lat.N_sites], bc="finite")
    psi.canonical_form()
    return psi


def _cut(psi, Lx, Ly):
    """The finite MPS of the tensors of Lx columns of the iMPS psi (2 columns per unit cell), with one virtual state on each
    end: the same state in the bulk, up to the decay of the effect of the ends."""
    lat = _finite_lattice(Lx, Ly)
    Bs = [psi.get_B(n, form="B").copy(deep=True) for n in range(lat.N_sites)]
    for B, leg in ((Bs[0], "vL"), (Bs[-1], "vR")):
        # the virtual state of the largest weight
        keep = np.zeros(B.get_leg(leg).ind_len, dtype=bool)
        keep[np.argmax(psi.get_SL(0))] = True
        B.iproject(keep, leg)
    S = [np.ones(B.get_leg("vL").ind_len) for B in Bs] + [np.ones(1)]
    finite = MPS(lat.mps_sites(), Bs, S, bc="finite", form=None, unit_cell_width=lat.mps_unit_cell_width)
    finite.canonical_form()
    return finite, lat


@pytest.mark.parametrize("Lx, first_column, part", [(7, 1, 0), (7, 1, 1), (5, 0, 0), (5, 0, 1)])
def test_finite_pairs_against_the_naive_sum(Lx, first_column, part):
    """Half of the pairs of the 4 central columns of triangles, of 6 and of 4 in total: without translation, so all the triangles
    have a different chirality."""
    Ly = 3
    lat = _finite_lattice(Lx, Ly)
    psi = _random_finite_state(lat, Lx)
    triangles, chirality, correlations = ChiralityCorrelations(psi, lat, 2, verbose=False)
    all_chirality = _chirality(psi, lat)  # in the order x, y, (up, down)
    first = 2 * Ly * first_column
    np.testing.assert_allclose(chirality, all_chirality[first:first + 24].reshape(2, 12).T, atol=1e-14)
    assert np.min(np.abs(np.diff(chirality, axis=1))) > 1e-6
    pairs = [(r, t, m) for r in range(12) for t in range(12) for m in range(2) if m > 0 or t >= r][part::4]
    for r, t, m in pairs:
        expected = _naive(psi, triangles[r]["sites"], np.array(triangles[t]["sites"]) + 2 * Ly * m)
        assert abs(correlations[r, t, m] - np.real(expected)) < 1e-14, (r, t, m)


def test_finite_bulk_is_that_of_the_infinite_state(chiral_state):
    """A finite cylinder with the tensors of the chiral iMPS: the same correlations by the distance, far from the ends, also
    the constant at large distances and the decay of the connected part."""
    psi, lat, (triangles, _, _) = chiral_state
    n_cells = 7
    infinite = ChiralityCorrelations(psi, lat, n_cells, verbose=False)
    finite_psi, finite_lat = _cut(psi, 31, 4)
    finite = ChiralityCorrelations(finite_psi, finite_lat, n_cells, verbose=False)
    assert [t["orientation"] for t in finite[0]] == [t["orientation"] for t in triangles]
    np.testing.assert_allclose(finite[1], infinite[1], atol=1e-4)
    np.testing.assert_allclose(finite[2], infinite[2], atol=1e-4)
    by_distance = [ChiralityCorrelationsVsDistance(*result, lattice)[1]
                   for result, lattice in ((finite, finite_lat), (infinite, lat))]
    np.testing.assert_allclose(by_distance[0][:, 0], by_distance[1][:, 0])
    np.testing.assert_allclose(by_distance[0][:, 1:4], by_distance[1][:, 1:4], atol=1e-4)
    assert by_distance[0][-1, 1] > 2.5e-3 and by_distance[0][-1, 3] < 1e-4 < 1e-2 < by_distance[0][0, 3]


def test_removed_sites():
    """The runs with sites removed at the ends of the cylinder: the window must be between them"""
    lat = _finite_lattice(9, 3, remove_sites="edges")
    assert lat.N_sites == 25  # (0, 0) and (8, 2) are removed
    psi = _random_finite_state(lat, 0)
    triangles, chirality, correlations = ChiralityCorrelations(psi, lat, 3, verbose=False)
    plain = {t["sites"]: t["chirality"] for t in compute_chirality_map(psi, lat)}
    for m in range(3):
        np.testing.assert_allclose(chirality[:, m], [plain[tuple(s + 6 * m for s in t["sites"])] for t in triangles], atol=1e-14)
    for r, t, m in ((0, 5, 0), (3, 3, 1), (11, 0, 1), (7, 8, 2)):
        expected = _naive(psi, triangles[r]["sites"], np.array(triangles[t]["sites"]) + 6 * m)
        assert abs(correlations[r, t, m] - np.real(expected)) < 1e-14
    with pytest.raises(AssertionError, match="removed sites"):
        ChiralityCorrelations(psi, lat, 4, verbose=False)


def test_finite_post_process(tmp_path):
    """lattice.pkl of a finite DMRG run is that of its MPS"""
    lat = _finite_lattice(8, 3)
    psi = _random_finite_state(lat, 1)
    for fname, obj in (("psi_gs.pkl", psi), ("lattice.pkl", lat)):
        with open(tmp_path / fname, "wb") as f:
            pickle.dump(obj, f)
    PostProcessResults(str(tmp_path), "chirality_correlations_Lx_6")
    pairs, by_distance = ChiralityCorrelationsVsDistance(*ChiralityCorrelations(psi, lat, 3, verbose=False), lat)
    assert by_distance[-1, 0] == 4 and len(pairs) == 12 * 12 * 3
    out_dir = tmp_path / "chirality_correlations_Lx_6"
    np.testing.assert_allclose(np.loadtxt(out_dir / "chirality_correlations.csv"), pairs, atol=1e-14)
    np.testing.assert_allclose(np.loadtxt(out_dir / "chirality_correlations_vs_distance.csv"), by_distance, atol=1e-14)
    for Lx, match in ((5, "multiple"), (2, "multiple"), (8, "don't fit")):  # 8 columns of sites have 7 of triangles
        with pytest.raises(AssertionError, match=match):
            PostProcessResults(str(tmp_path), f"chirality_correlations_Lx_{Lx}")
