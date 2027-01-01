"""
    The chiral spin liquid ansatz (model_type CSL) of MonopoleCondensatePiFluxModel: the [theta, pi - theta] state of Yang et
    al., PRL 137, 106502 (2026), Fig. 1b, theta = pi csl_theta:
    - mean field: the gauge fluxes theta (down triangles) and pi - theta (up), the bands of an independent Bloch
      Hamiltonian written from their Eq. 2 and Fig. 1b, +-eps with
      eps^2 = 6 + 2 cos 2(k1 + theta) + 2 cos 2 k2 - 2 cos 2(k2 - k1), k_i = k.a_i, so the gap 4 sqrt(3) sin(|theta| / 3) for
      |theta| <= pi / 2, and the Chern numbers sgn(theta) of the occupied band (their Fig. 2b, 5a);
    - the state: theta = 0 is the Dirac ansatz, theta -> -theta its complex conjugate, spin singlet, isotropic bulk;
    - the scalar chirality S_i.(S_j x S_k): 0 at theta = 0, odd in theta, of the same sign in the up and down triangles,
      before the projection (Wick) and after it, against the exact projection of the Slater determinant;
    - the chiral edge modes that cross zero energy (ChiralSpinLiquidCorrelationMatrix): the bulk of the iMPS chains is that of the
      infinite cylinder;
    - the iMPS: the flux 0 and the flux pi cylinders have the same two topological sectors.
"""
import itertools
import warnings

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest
from tenpy.networks.site import FermionSite

warnings.simplefilter("ignore")
import Gutzwiller as G
from Main import GutzwillerCaseDirName, model_type_CSL, model_type_dirac
from WaveFunctionProperties import compute_chirality_map

TRUNC = {"chi_max": 64, "svd_min": 1e-7, "degeneracy_tol": 1e-12}


def _spec(theta, model_type=model_type_CSL):
    return G.TriangularGutzwillerSpec("YC", model_type, **({} if model_type == model_type_dirac else
                                                           {"csl_theta": theta}))


def _H(theta, Lx, Ly, flux=0.0, bc=("periodic", "periodic"), model_type=model_type_CSL):
    """ the up spinon and the down hole blocks of the H of the pipeline, sites ordered as x Ly + y """
    spec = _spec(theta, model_type)
    lat = spec.fermion_lattice(FermionSite("N"), Lx, Ly, True, "finite", bc=bc)
    model = spec.mean_field_model(dict(spec.mean_field_params(flux, 0, True), lattice=lat))
    H = G.CreateHamiltonianMatrixFromCouplingsList(model, lat.N_sites, dtype=np.complex128)
    assert np.max(np.abs(H[0::2, 1::2])) == 0
    order = [int(lat.lat2mps_idx((x, y, 0))) // 2 for x in range(Lx) for y in range(Ly)]
    return H[0::2, 0::2][np.ix_(order, order)], H[1::2, 1::2][np.ix_(order, order)]


# ---------------------------------------------------------------------------------------------------- mean field

@pytest.mark.parametrize("theta", [0.0, 0.1, -0.1, 1 / 6, 0.5, -0.8])
def test_gauge_fluxes(theta):
    """ H = -t e^{i phi_ij} f^dag_i f_j: the anticlockwise phi of every triangle is theta (down), pi - theta (up), for the
        down spinons too (hole block -conj), and every loop around the cylinder has the flux of the Dirac ansatz """
    Lx, Ly, flux = 6, 6, 0.3
    H_up, H_hole = _H(theta, Lx, Ly, flux=flux)
    H_dirac, _ = _H(0.0, Lx, Ly, flux=flux, model_type=model_type_dirac)
    assert np.allclose(np.abs(H_up)[np.abs(H_up) > 0], 1) and np.all(np.sum(np.abs(H_up) > 0, axis=0) == 6)
    idx = lambda x, y: (x % Lx) * Ly + y % Ly
    # the particle flows j -> i in H[i, j]
    loop = lambda H, sites: np.prod([H[b, a] for a, b in zip(sites, sites[1:] + sites[:1])])
    for x, y in itertools.product(range(Lx), range(Ly)):
        up = [idx(x, y), idx(x + 1, y), idx(x, y + 1)]
        down = [idx(x + 1, y), idx(x + 1, y + 1), idx(x, y + 1)]
        for H in (H_up, -H_hole.conj()):
            assert np.isclose(loop(H, up), (-1) ** 3 * np.exp(1j * np.pi * (1 - theta)), rtol=0, atol=1e-12)
            assert np.isclose(loop(H, down), (-1) ** 3 * np.exp(1j * np.pi * theta), rtol=0, atol=1e-12)
    for x in range(Lx):
        ring = [idx(x, y) for y in range(Ly)]
        assert np.isclose(loop(H_up, ring), loop(H_dirac, ring), rtol=0, atol=1e-12)


def _bloch(k1, k2, theta):
    """ Eq. 2 and Fig. 1b of Yang et al. (t = 1) in their cell of the sites 1 (x even) and 2 (x odd), k_i = k.a_i:
        a hop along +a1 gets phi = -theta, those on the red lines, a2 and a2 - a1 from the site 2, pi.
        h[to, from] e^{-i k.dr} """
    h = np.zeros(np.broadcast(k1, k2).shape + (2, 2), dtype=complex)
    for x in (0, 1):
        for (d1, d2), phi in (((1, 0), -np.pi * theta), ((0, 1), np.pi * (x == 1)), ((-1, 1), np.pi * (x == 1))):
            hop = -np.exp(1j * (phi - k1 * d1 - k2 * d2))
            h[..., (x + d1) % 2, x] += hop
            h[..., x, (x + d1) % 2] += np.conj(hop)
    return h


def _k_grid(n1, n2, flux=0.0):
    """ the momenta of the 2 column cell of n1 cells (periodic along x) and the ring of n2 sites. c^dag_r c_(r + e2) gets
        e^{-i pi flux} across the y boundary, so psi(y + n2) = e^{-i pi flux} psi(y): the flux lowers the ring momenta """
    return np.meshgrid(np.pi * np.arange(n1) / n1, (2 * np.pi * np.arange(n2) - np.pi * flux) / n2, indexing="ij")


@pytest.mark.parametrize("theta", [0.0, 0.1, -0.1, 1 / 6, 0.5])
@pytest.mark.parametrize("flux", [0.0, 1.0, 0.3, -0.45])
def test_spectrum_matches_the_article(theta, flux):
    """ both spin blocks have the bands of the article's Bloch Hamiltonian. Only a flux other than 0 and 1, with theta != 0,
        sees the sign of the flux in the ring momenta """
    Lx, Ly = 8, 6
    k1, k2 = _k_grid(Lx // 2, Ly, flux)
    bands = np.linalg.eigvalsh(_bloch(k1, k2, theta))
    eps2 = 6 + 2 * np.cos(2 * (k1 + np.pi * theta)) + 2 * np.cos(2 * k2) - 2 * np.cos(2 * (k2 - k1))
    assert np.allclose(bands, np.sqrt(eps2)[..., None] * [-1, 1], rtol=0, atol=1e-7)
    for H in _H(theta, Lx, Ly, flux):
        assert np.allclose(np.linalg.eigvalsh(H), np.sort(bands.ravel()), rtol=0, atol=1e-12)
    if theta not in (0.0, 0.5) and flux not in (0.0, 1.0):
        opposite = np.linalg.eigvalsh(_bloch(*_k_grid(Lx // 2, Ly, -flux), theta))
        assert np.max(np.abs(np.sort(bands.ravel()) - np.sort(opposite.ravel()))) > 1e-2


@pytest.mark.parametrize("theta", [0.0, 0.1, -0.3])
@pytest.mark.parametrize("flux", [0.3, 1.2])
def test_ring_momenta(theta, flux):
    """ the plane waves around the ring that the pipeline H does not mix: k.e2 = (2 pi n - pi flux) / Ly for the up
        spinons, + pi flux for the down holes, and not the opposite """
    Lx, Ly = 6, 6
    y = np.tile(np.arange(Ly), Lx)

    def leakage(H, sign):
        """ the largest part of H |wave> outside the ring momentum of the wave """
        res = 0
        for k2 in (2 * np.pi * np.arange(Ly) + sign * np.pi * flux) / Ly:
            waves = np.exp(1j * k2 * y)[:, None] * np.repeat(np.eye(Lx), Ly, axis=0) / np.sqrt(Ly)
            H_waves = H @ waves
            res = max(res, np.max(np.abs(H_waves - waves @ (waves.conj().T @ H_waves))))
        return res
    for H, sign in zip(_H(theta, Lx, Ly, flux, bc=("open", "periodic")), (-1, 1)):
        assert leakage(H, sign) < 1e-12 and leakage(H, -sign) > 0.1


def test_conjugation():
    """ theta -> -theta with flux -> -flux is complex conjugation, theta -> -theta alone is not """
    for H, H_conj, H_theta in zip(_H(0.1, 6, 6, 0.3), _H(-0.1, 6, 6, -0.3), _H(-0.1, 6, 6, 0.3)):
        assert np.allclose(H_conj, H.conj(), rtol=0, atol=1e-12)
        assert np.max(np.abs(H_theta - H.conj())) > 0.1


def _gap(theta, n=240):
    return 2 * np.min(np.linalg.eigvalsh(_bloch(*_k_grid(n, 2 * n), theta))[..., 1])


def test_gap():
    """ 4 sqrt(3) sin(|theta| / 3) up to |theta| = pi / 2: gapless at theta = 0, 3.46 t at pi / 2; the same for theta -> -theta
        and theta -> pi - theta (inversion with charge conjugation) """
    for theta in (0.0, 0.05, 0.1, 1 / 6, 0.3, 0.5):
        gap = 4 * np.sqrt(3) * np.sin(np.pi * theta / 3)
        for t in (theta, -theta, 1 - theta):
            assert np.isclose(_gap(t), gap, rtol=0, atol=2e-3), t


@pytest.mark.parametrize("Ly, node_flux", [(6, 1.0), (8, 0.0)])
@pytest.mark.parametrize("theta", [0.0, 0.05, 0.1, -0.1, 0.25])
def test_dirac_points_move_with_theta(Ly, node_flux, theta):
    """ the gap of the cylinder is the smallest, that of the 2D bands, at flux = node_flux + theta Ly / 3: the minima of the
        2D bands are at k2 = +-pi / 2 - theta / 3 (PSG/csl_dirac_flux.tex) """
    def gap(flux):
        k1, k2 = _k_grid(6000, Ly, flux)
        return 2 * np.min(np.linalg.eigvalsh(_bloch(k1, k2, theta))[..., 1])
    flux = node_flux + theta * Ly / 3
    gap_2D = 4 * np.sqrt(3) * np.sin(np.pi * abs(theta) / 3)
    assert np.isclose(gap(flux), gap_2D, rtol=0, atol=2e-3)
    assert min(gap(flux + d) for d in (-0.1, 0.1)) > gap_2D + 5e-3


@pytest.mark.parametrize("Ly, node_flux", [(6, 1.0), (8, 0.0)])
@pytest.mark.parametrize("theta", [0.05, 0.1, -0.1])
def test_pipeline_flux_on_the_dirac_points(Ly, node_flux, theta):
    """ the same for the H of the pipeline, without ring momenta written here: flux = node_flux + theta Ly / 3 has the gap
        of the 2D bands, the opposite shift does not. On 60 columns the minima, k1 = pi / 2 - 2 theta / 3, are allowed
        momenta """
    gap_2D = 4 * np.sqrt(3) * np.sin(np.pi * abs(theta) / 3)
    shift = theta * Ly / 3
    gaps = {sign: [2 * np.min(np.abs(np.linalg.eigvalsh(H))) for H in _H(theta, 60, Ly, node_flux + sign * shift)]
            for sign in (1, -1)}
    assert np.allclose(gaps[1], gap_2D, rtol=0, atol=1e-9)
    assert min(gaps[-1]) > 1.5 * gap_2D


def _chern(theta, n=24):
    """ Chern number of the lower band, C = (1 / 2 pi) int d^2k (d_x A_y - d_y A_x), A = i <u|d_k u> (link variables), on
        the torus k1 in [0, pi), k2 in [0, 2 pi). (k1, k2) -> (kx, ky) keeps the orientation """
    k1, k2 = _k_grid(n, 2 * n)
    u = np.linalg.eigh(_bloch(k1, k2, theta))[1][..., 0]
    # h(k1 + pi) = sigma_z h(k1) sigma_z: the intra cell positions are in the phases
    u1 = np.concatenate([u[1:], u[:1] * np.array([1, -1])], axis=0)
    u12 = np.roll(u1, -1, axis=1)
    u2 = np.roll(u, -1, axis=1)
    link = lambda a, b: np.sum(a.conj() * b, axis=-1)
    plaquette = link(u, u1) * link(u1, u12) * link(u12, u2) * link(u2, u)
    return -np.sum(np.angle(plaquette)) / (2 * np.pi)


@pytest.mark.parametrize("theta", [0.05, 1 / 6, 0.5, 0.9])
def test_chern_number(theta):
    """ |C| = 1 per spin, opposite for theta and -theta (Fig. 2b, 5a: kappa_xy = +-2 for the two spins) """
    c = _chern(theta)
    assert np.isclose(abs(c), 1, atol=1e-6) and np.isclose(_chern(-theta), -c, atol=1e-6)
    assert np.isclose(c, _chern(0.5), atol=1e-6)   # no transition between 0 and pi


# ---------------------------------------------------------------------------------------------------- the Slater state

def _C(theta, Lx, Ly, flux, model_type=model_type_CSL, bc_MPS="finite", **kwargs):
    _, C, lat = G.GetFluxSlaterMPS(_spec(theta, model_type), Lx, Ly, True, FermionSite("N"), TRUNC, bc_MPS, 0, flux=flux,
                                   build_mps=False, **kwargs)
    return C, lat


@pytest.mark.parametrize("Ly, flux", [(4, 0.0), (4, 1.0), (5, 0.0), (6, 0.0), (6, 1.0)])
def test_theta_zero_is_the_dirac_state(Ly, flux):
    """ the same correlation matrix, for the finite MPS and for the chains of the iMPS """
    assert np.array_equal(_H(0.0, 6, Ly, flux)[0], _H(0.0, 6, Ly, flux, model_type=model_type_dirac)[0])
    C, C_dirac = _C(0.0, 6, Ly, flux)[0], _C(0.0, 6, Ly, flux, model_type_dirac)[0]
    assert np.allclose(C, C_dirac, rtol=0, atol=1e-12)
    data, data_dirac = (_C(0.0, 2, Ly, flux, model_type, "infinite", iMPS_Lx_factor=20)[0]
                        for model_type in (model_type_CSL, model_type_dirac))
    for key in ("C_short", "C_long"):
        assert np.allclose(data[key], data_dirac[key], rtol=0, atol=1e-10)
    # and continuous in theta
    assert np.max(np.abs(_C(1e-4, 6, Ly, flux)[0] - C)) < 1e-2


@pytest.mark.parametrize("theta", [0.1, 0.5, -0.3])
def test_slater_state(theta):
    """ a half filled projector, equal for the two spins (a singlet), complex, conjugated by theta -> -theta """
    C, lat = _C(theta, 6, 6, 0.0)
    assert np.max(np.abs(C @ C - C)) < 1e-12 and np.isclose(np.trace(C).real, lat.N_sites // 2)
    C_up, C_down = G.SectorCorrelationMatricesFromParticleHole(C)
    assert np.max(np.abs(C_up - C_down)) < 1e-12
    assert np.allclose(np.diag(C_up), 0.5, rtol=0, atol=0.3) and np.max(np.abs(C.imag)) > 0.05
    assert np.allclose(_C(-theta, 6, 6, 0.0)[0], C.conj(), rtol=0, atol=1e-12)


def _bulk_C(theta, Ly, flux, n_dx, n1=400):
    """ C_up[(x, y), (x', y')] of the infinite cylinder, x, x' < n_dx, from the Bloch states, in the gauge of the pipeline
        (hoppings along e1 of the opposite sign, and the flux on the bonds across the y boundary) """
    k1, k2 = _k_grid(n1, Ly, flux)
    u = np.linalg.eigh(_bloch(k1, k2, theta))[1][..., 0]
    P = np.einsum("kqa,kqb->kqab", u, u.conj()) / (n1 * Ly)
    x, y = (a.ravel() for a in np.meshgrid(np.arange(n_dx), np.arange(Ly), indexing="ij"))
    phase1 = np.exp(1j * np.multiply.outer(k1[:, 0], x[:, None] - x[None, :]))
    phase2 = np.exp(1j * np.multiply.outer(k2[0], y[:, None] - y[None, :]))
    C = np.einsum("kij,qij,kqij->ij", phase1, phase2, P[:, :, x % 2][:, :, :, x % 2], optimize=True)
    return C * (-1.0) ** (x[:, None] - x[None, :])


@pytest.mark.parametrize("theta, Ly, flux, crossing", [(0.25, 6, 1.0, True), (-0.25, 6, 1.0, True), (0.25, 6, 0.0, False),
                                                       (0.5, 8, 0.0, True), (0.25, 5, 0.0, False),
                                                       # a general flux, and on the Dirac points: the sign of the flux
                                                       (0.25, 6, 0.3, False), (0.25, 6, 1.5, False),
                                                       (-0.25, 6, 0.5, False), (0.25, 8, 2 / 3, False)])
def test_bulk_of_the_imps_chains(theta, Ly, flux, crossing, capsys):
    """ the correlation matrix in the middle of the iMPS chains is that of the infinite cylinder, for both spins, also
        when the edge modes cross zero energy (the hybridized modes would add correlations between the two ends) """
    factor = 30
    data = _C(theta, 2, Ly, flux, bc_MPS="infinite", iMPS_Lx_factor=factor)[0]
    assert ("end empty" in capsys.readouterr().out) == crossing
    for C in (data["C_short"], data["C_long"]):
        C_up, C_down = G.FactorizedSectorCorrelationMatrices(C)   # raises when the spins differ
        n_dx, start = 4, data["cut"] // 2 - 2 * Ly
        bulk = C_up[start:start + n_dx * Ly, start:start + n_dx * Ly]
        assert np.max(np.abs(bulk - _bulk_C(theta, Ly, flux, n_dx))) < 1e-6
        # no correlations between the two ends
        assert np.max(np.abs(C_up[:2 * Ly, -2 * Ly:])) < 1e-3


@pytest.mark.parametrize("theta, Ly, flux, factor, separated", [
    (0.02, 6, 1.0, 50, False), (-0.02, 6, 1.0, 50, False), (0.001, 6, 1.0, 20, False), (0.1, 8, 0.0, 8, False),
    (0.02, 6, 0.99, 50, False),   # close to the crossing
    # on the Dirac points, flux(theta = 0) + theta Ly / 3: the edge modes need about 2.5 / theta cells
    (0.1, 6, 1.2, 20, False), (0.1, 6, 1.2, 25, True), (0.1, 8, 0.8 / 3, 20, False), (0.1, 8, 0.8 / 3, 25, True),
    (0.1, 6, 1.0, 20, True), (0.0, 6, 1.0, 20, True),   # the Dirac ansatz: bulk levels, no edge modes
    # no crossing: bulk levels, or edge modes at different ring momenta that are degenerate
    (0.02, 6, 0.0, 10, True), (0.5, 6, 0.0, 10, True), (0.25, 6, 0.0, 10, True), (0.02, 5, 0.0, 10, True),
    (0.1, 7, 0.0, 10, True), (0.1, 7, 1.0, 10, True), (0.1, 6, 0.8, 20, True)])
def test_unseparated_edge_modes_are_refused(theta, Ly, flux, factor, separated):
    """ an iMPS from cylinders of factor * 2 columns: an error if they are too short to separate the edge modes """
    run = lambda: _C(theta, 2, Ly, flux, bc_MPS="infinite", iMPS_Lx_factor=factor)
    if separated:
        run()
    else:
        with pytest.raises(G.EdgeModesNotSeparatedError, match="larger iMPS_Lx_factor"):
            run()


def test_a_longer_cylinder_separates_the_edge_modes(capsys):
    """ what the error advises, and only the final cylinders need it: the guess of the factorized route has 12 columns """
    with pytest.raises(G.EdgeModesNotSeparatedError):
        _C(0.1, 2, 4, 0.0, bc_MPS="infinite", iMPS_Lx_factor=6)
    data = _C(0.1, 2, 4, 0.0, bc_MPS="infinite", iMPS_Lx_factor=25)[0]
    assert data["n_guess"] * 2 == 12 and "end empty" in capsys.readouterr().out
    assert G.SlateriMPSKeptChi(_spec(0.02), 2, 4, 200, 1e-3) > 1   # the memory request, from 40 columns


def test_chain_length_independence():
    """ the Schmidt spectrum at the cut does not depend on the chain length with the crossing edge modes """
    spectra = []
    for factor in (24, 36):
        data = _C(0.25, 2, 6, 1.0, bc_MPS="infinite", iMPS_Lx_factor=factor)[0]
        spectra.append(np.linalg.eigvalsh(data["C_short"][:data["cut"], :data["cut"]]))
        # one mode per spin at 1/2, protected at the crossing; the hybridized edge modes would add another
        assert np.sum(np.abs(spectra[-1] - 0.5) < 1e-3) == 2
    entropies = [-np.sum(nu * np.log(nu) + (1 - nu) * np.log(1 - nu))
                 for nu in (np.clip(s, 1e-15, 1 - 1e-15) for s in spectra)]
    assert np.isclose(*entropies, rtol=0, atol=1e-5)


# ------------------------------------------------------------------------------------------------- correlations

def _wick_chirality(C_s, i, j, k):
    """ <S_i.(S_j x S_k)> of the Slater state of two spins with C_s[a, b] = <f^dag_b f_a> each: with S = f^dag sigma f / 2 and
        i sigma.(sigma x sigma) summed, only the two 3-cycles of contractions survive: (3 / 4)(-i)(...) """
    g = C_s.T    # g[a, b] = <f^dag_a f_b>
    # <prod_n f^dag_{n s_n} f_{n s'_n}> as a determinant, summed over the spins numerically
    paulis = G.paulis
    eps = np.zeros((3, 3, 3))
    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        eps[a, b, c], eps[a, c, b] = 1, -1
    sites = (i, j, k)
    total = 0
    for a, b, c in itertools.permutations(range(3)):
        for s in itertools.product((0, 1), repeat=3):
            for t in itertools.product((0, 1), repeat=3):
                w = paulis[a][s[0], t[0]] * paulis[b][s[1], t[1]] * paulis[c][s[2], t[2]]
                if w == 0:
                    continue
                M = np.zeros((3, 3), dtype=complex)
                for p in range(3):
                    for q in range(3):
                        if s[p] == t[q]:
                            # <f^dag_p f_q> for p <= q in the operator order, -<f_q f^dag_p> otherwise
                            M[p, q] = g[sites[p], sites[q]] - (p > q) * (sites[p] == sites[q])
                total += eps[a, b, c] * w * np.linalg.det(M) / 8
    return total


def _triangles(Lx, Ly):
    idx = lambda x, y: x * Ly + y % Ly
    up = [(idx(x, y), idx(x + 1, y), idx(x, y + 1)) for x in range(Lx - 1) for y in range(Ly)]
    down = [(idx(x + 1, y), idx(x + 1, y + 1), idx(x, y + 1)) for x in range(Lx - 1) for y in range(Ly)]
    return up, down


@pytest.mark.parametrize("theta", [0.05, 0.25, 0.5])
def test_mean_field_chirality(theta):
    """ in the bulk of the 2D limit: 0 at theta = 0, odd in theta, positive (anticlockwise triangles) for theta > 0, equal on
        the up and the down triangles """
    Ly = 26   # no ring momentum on the Dirac nodes
    C = {t: _bulk_C(t, Ly, 0.0, 2, n1=60) for t in (theta, -theta, 0.0)}
    up, down = _triangles(2, Ly)
    triangles = up[3:6] + down[3:6]
    chi = {t: np.array([_wick_chirality(C[t], *tri) for tri in triangles]) for t in C}
    assert all(np.max(np.abs(c.imag)) < 1e-12 for c in chi.values())
    assert np.max(np.abs(chi[0.0])) < 1e-12
    assert np.allclose(chi[theta], -chi[-theta], rtol=0, atol=1e-12)
    assert np.allclose(chi[theta], chi[theta][0], rtol=0, atol=1e-4) and chi[theta][0].real > 1e-3


@pytest.mark.parametrize("theta", [0.0, 0.2, 0.5])
def test_bulk_bonds_are_isotropic(theta):
    """ |<f^dag_i f_j>| is the same on the three NN bond directions in the 2D limit, and on all bonds: the lattice symmetry """
    Ly = 48
    C = np.abs(_bulk_C(theta, Ly, 0.5, 3, n1=120))
    idx = lambda x, y: x * Ly + y
    bonds = [C[idx(x, y), idx(x + dx, y + dy)] for (dx, dy) in ((1, 0), (0, 1), (-1, 1)) for x in (1,) for y in (3, 4)] + \
            [C[idx(0, 3), idx(1, 3)], C[idx(0, 3), idx(0, 4)], C[idx(2, 3), idx(1, 4)]]
    assert np.ptp(bonds) < 1e-3 and np.mean(bonds) > 0.1


# -------------------------------------------------------------------------------------------- the projected state

def _exact_projection(C_up):
    """ P|psi> of the Slater determinant of two equal spin sectors by exact enumeration, amplitudes on the spin
        configurations (s_0, s_1, ..), s = 1 up, normalized. |up at A> |down at B>, moved to the site order """
    L = C_up.shape[0]
    N = L // 2
    w, v = np.linalg.eigh(C_up)
    phi = v[:, w > 0.5]
    assert phi.shape[1] == N
    psi = np.zeros((2,) * L, dtype=complex)
    for A in itertools.combinations(range(L), N):
        B = [j for j in range(L) if j not in A]
        # f^dag_{A,up} .. f^dag_{B,down} .. to the site order: the sign of the permutation (A, B)
        sign = (-1) ** sum(a > b for a in A for b in B)
        s = np.zeros(L, dtype=int)
        s[list(A)] = 1
        psi[tuple(s)] = sign * np.linalg.det(phi[list(A)]) * np.linalg.det(phi[B])
    return psi / np.linalg.norm(psi)


SPIN = {"p": np.array([[0, 0], [1, 0]]), "m": np.array([[0, 1], [0, 0]]), "z": np.diag([-0.5, 0.5])}  # basis (down, up)
SPIN["x"], SPIN["y"] = (SPIN["p"] + SPIN["m"]) / 2, (SPIN["p"] - SPIN["m"]) / 2j


def _apply(psi, ops):
    for op, i in ops:
        psi = np.moveaxis(np.tensordot(SPIN[op], psi, axes=(1, i)), 0, i)
    return psi


def _exact_chirality(psi, i, j, k):
    return sum(sgn * np.vdot(psi, _apply(psi, ((a, i), (b, j), (c, k))))
               for a, b, c, sgn in (("x", "y", "z", 1), ("y", "z", "x", 1), ("z", "x", "y", 1), ("x", "z", "y", -1),
                                    ("z", "y", "x", -1), ("y", "x", "z", -1)))


def _finite_run(tmp_path, monkeypatch, theta, Lx, Ly, flux, model_type=model_type_CSL, name="run", **kwargs):
    """ the pipeline, SpinonTriangularLatticeMeanFieldGutzwillerProjection, and the state it saves """
    from ResultsIO import LoadPsi
    run_dir = tmp_path / name
    run_dir.mkdir()
    monkeypatch.setattr(G, "local", False)
    monkeypatch.chdir(run_dir)
    if model_type == model_type_CSL:
        kwargs["csl_theta"] = theta
    G.SpinonTriangularLatticeMeanFieldGutzwillerProjection(Ly, "YC", "finite", 0, model_type, Lx=Lx, flux=flux, **kwargs)
    return LoadPsi(str(run_dir) + "/")


@pytest.mark.parametrize("flux", [0.0, 1.0])
def test_projected_state_against_exact(tmp_path, monkeypatch, flux):
    """ 4 x 3 cylinder, both routes, against the exact projection: the state, that it is a singlet, chirality """
    Lx, Ly, theta = 4, 3, 0.2
    L = Lx * Ly
    exact = {t: _exact_projection(G.SectorCorrelationMatricesFromParticleHole(_C(t, Lx, Ly, flux)[0])[0])
             for t in (theta, -theta, 0.0)}
    for t, psi in exact.items():
        # a singlet: S^+ psi = 0 at S^z = 0
        assert np.linalg.norm(sum(_apply(psi, (("p", i),)) for i in range(L))) < 1e-10
    assert np.isclose(abs(np.vdot(exact[theta], exact[-theta].conj())), 1, rtol=0, atol=1e-10)
    assert abs(np.vdot(exact[theta], exact[-theta])) < 0.99
    overlap_0 = [abs(np.vdot(exact[t], exact[0.0])) for t in (theta, -theta)]
    assert np.isclose(*overlap_0, rtol=0, atol=1e-10) and overlap_0[0] < 0.999

    up, down = _triangles(Lx, Ly)
    chi = {t: np.array([_exact_chirality(psi, *tri) for tri in up + down]) for t, psi in exact.items()}
    assert np.max(np.abs(chi[0.0])) < 1e-12 and np.allclose(chi[theta], -chi[-theta], rtol=0, atol=1e-12)
    assert np.all(chi[theta].real > 0.005)
    for route in ("temfpy", "factorized"):
        mps = _finite_run(tmp_path, monkeypatch, theta, Lx, Ly, flux, name=route, svd_min=1e-7, gutz_method=route,
                          **({"sector_chi_max": 2 ** 6, "chi_max": 2 ** 6} if route == "factorized" else {"chi_max": 1000}))
        amplitudes = mps.get_theta(0, L).to_ndarray().reshape((2,) * L)
        assert np.isclose(abs(np.vdot(exact[theta], amplitudes)), 1, rtol=0, atol=1e-6), route
        lat = _spec(theta).spin_lattice(mps.sites[0], Lx, Ly, "finite", ("open", "periodic"))
        chi_mps = {frozenset(p["sites"]): p["chirality"] for p in compute_chirality_map(mps, lat)}
        assert np.allclose([chi_mps[frozenset(tri)] for tri in up + down], chi[theta].real, rtol=0, atol=1e-4), route


def test_theta_zero_projects_to_the_dirac_state(tmp_path, monkeypatch):
    psi, psi_dirac, psi_theta = (_finite_run(tmp_path, monkeypatch, theta, 4, 4, 1.0, model_type, name, chi_max=400)
                                 for theta, model_type, name in ((0.0, model_type_CSL, "a"), (0.0, model_type_dirac, "b"),
                                                                 (0.2, model_type_CSL, "c")))
    assert np.isclose(abs(psi.overlap(psi_dirac)), 1, rtol=0, atol=1e-8)
    assert abs(psi_theta.overlap(psi_dirac)) < 0.99


def test_finite_zero_modes():
    """ exact zero modes at the ends of a finite cylinder (YC4 with flux 0, theta = pi / 2): filled by gs_manifold_index as
        the Dirac ones, the four with the same bulk; an index without zero modes is refused """
    states = {}
    for gs in range(4):
        _, C, lat = G.GetFluxSlaterMPS(_spec(0.5), 12, 4, True, FermionSite("N"), TRUNC, "finite", gs, build_mps=False)
        assert np.max(np.abs(C @ C - C)) < 1e-10 and np.isclose(np.trace(C).real, lat.N_sites // 2)
        states[gs] = C_up, C_down = G.SectorCorrelationMatricesFromParticleHole(C)
        # the up (down) spinon at the left end: index 1, 3 (0, 1)
        n_left = [np.trace(C_s[:24, :24]).real - 12 for C_s in (C_up, C_down)]
        assert np.allclose(n_left, [0.5 if gs in (1, 3) else -0.5, 0.5 if gs in (0, 1) else -0.5], rtol=0, atol=1e-3)
    bulk = slice(20, 28)
    assert all(np.allclose(states[gs][s][bulk, bulk], states[0][0][bulk, bulk], rtol=0, atol=1e-3)
               for gs in range(4) for s in (0, 1))
    with pytest.raises(AssertionError, match="has none"):
        G.GetFluxSlaterMPS(_spec(0.5), 12, 4, True, FermionSite("N"), TRUNC, "finite", 1, flux=1.0, build_mps=False)


# -------------------------------------------------------------------------------------------------------- the iMPS

@pytest.fixture(scope="module")
def imps_sectors():
    """ the projected iMPS of the pipeline functions, YC4 with theta = +-pi / 4, by (theta, flux, virtual parity) """
    psis = {}
    for theta, flux in ((0.25, 0.0), (0.25, 1.0), (-0.25, 0.0)):
        psi, _, _ = G.GetFluxSlaterMPS(_spec(theta), 2, 4, True, FermionSite("N"),
                                       {"chi_max": 200, "svd_min": 1e-6, "degeneracy_tol": 1e-12}, "infinite", 0, flux=flux,
                                       iMPS_Lx_factor=30)
        psi.canonical_form()
        G.RescaleMPSForGutzwiller(psi)
        for parity in (0, 1):
            psis[theta, flux, parity] = psi.copy()
            G.iMPSAbrikosovPH(psis[theta, flux, parity], parity)
    return psis


def test_imps_chirality(imps_sectors):
    from tenpy.networks.site import SpinHalfSite
    lat = _spec(0.25).spin_lattice(SpinHalfSite("Sz"), 2, 4, "infinite", ("periodic", "periodic"))
    chi = {}
    for key, psi in imps_sectors.items():
        chi[key] = np.array([p["chirality"] for p in compute_chirality_map(psi, lat)])
        assert len(chi[key]) == 16
        assert np.all(np.sign(key[0]) * chi[key] > 0.05) and np.ptp(chi[key]) < 0.02, (key, chi[key])
    for parity in (0, 1):
        assert np.isclose(np.mean(chi[0.25, 0.0, parity]), -np.mean(chi[-0.25, 0.0, parity]), rtol=0, atol=1e-3)


def test_imps_topological_sectors(imps_sectors):
    """ virtual parity 0: S^z integer on each half, 1: half integer with the degenerate Schmidt values of a spinon at each
        end (the semion sector), for both fluxes, and the state of one sector is that of the other flux in the same sector, up to
        finite Ly """
    for (theta, flux, parity), psi in imps_sectors.items():
        S = psi.get_SL(0)
        two_Sz = psi.get_B(0).get_leg("vL").to_qflat()[np.argsort(-S)[:6], 0]
        S = np.sort(S)[::-1]
        assert np.all(two_Sz % 2 == parity)
        assert np.isclose(S[0], S[1], rtol=0, atol=1e-3) == (parity == 1)
    ov = lambda a, b: abs(imps_sectors[a].overlap(imps_sectors[b], charge_sector=None))
    for parity in (0, 1):
        assert ov((0.25, 0.0, parity), (0.25, 1.0, parity)) > 0.8
        assert ov((0.25, 0.0, parity), (0.25, 1.0, 1 - parity)) < 0.5
        assert ov((0.25, 0.0, parity), (-0.25, 0.0, parity)) < 0.8   # time reversal is broken


@pytest.mark.parametrize("flux, parity", [(0.0, 1), (1.0, 0)])
def test_factorized_imps_is_the_temfpy_one(imps_sectors, tmp_path, monkeypatch, flux, parity):
    """ the pipeline with the factorized route, for the two topological sectors """
    from ResultsIO import LoadPsi
    monkeypatch.setattr(G, "local", False)
    monkeypatch.chdir(tmp_path)
    G.SpinonTriangularLatticeMeanFieldGutzwillerProjection(4, "YC", "infinite", 0, model_type_CSL, Lx=2, flux=flux,
                                                           chi_max=64, sector_chi_max=32, virtual_parity=parity,
                                                           gutz_method="factorized", csl_theta=0.25, iMPS_Lx_factor=30)
    psi = LoadPsi(str(tmp_path) + "/")
    assert abs(psi.overlap(imps_sectors[0.25, flux, parity], charge_sector=None)) > 0.98


# ------------------------------------------------------------------------------------------------- refused inputs

def test_input_checks():
    with pytest.raises(AssertionError, match="for the chiral spin liquid ansatz"):
        G.TriangularGutzwillerSpec("YC", model_type_dirac, csl_theta=0.1)
    for kwargs in ({"geometry": "XC"}, {"helical": True}):
        with pytest.raises(AssertionError, match="non helical\\) YC"):
            G.TriangularGutzwillerSpec(kwargs.pop("geometry", "YC"), model_type_CSL, csl_theta=0.1, **kwargs)
    for kwargs in ({"circ_hopping": 0.9}, {"nnn_hopping": 0.1}, {"nnn_pairing": 0.1}, {"onsite_pairing": 0.1}):
        with pytest.raises(AssertionError):
            G.TriangularGutzwillerSpec("YC", model_type_CSL, csl_theta=0.1, **kwargs)
    with pytest.raises(AssertionError, match="monopole flux"):
        _spec(0.1).mean_field_params(0.0, 1, True)
    with pytest.raises(AssertionError, match="without a magnetization"):
        G.GetFluxSlaterMPS(_spec(0.1), 4, 4, True, FermionSite("N"), TRUNC, "finite", 0, norm_magz=0.25, build_mps=False)


def test_dir_name():
    from PostProcess import TRIANGULAR_GUTZWILLER_CASE_NAME
    args = ("r/", 2, 6, 100, 1.0, "YC", "infinite", 0)
    name = GutzwillerCaseDirName(*args, model_type_CSL, 0, 0, csl_theta=-0.1, virtual_parity=0)
    assert name == "r/CSL_infinite_Lx_2_Ly_6_chi_100_flux_1.0_YC_vpar_0_theta_-0.1/"
    assert TRIANGULAR_GUTZWILLER_CASE_NAME.match(name[2:-1]).group(1, 2, 3) == ("infinite", "6", "YC")
    assert GutzwillerCaseDirName(*args, model_type_CSL, 0, 0).endswith("_theta_0.0/")
    with pytest.raises(AssertionError, match="for the chiral spin liquid ansatz"):
        GutzwillerCaseDirName(*args, model_type_dirac, 0, 0, csl_theta=0.1)
    for kwargs in ({"helical": True}, {"circ_hopping": 0.9}, {"nnn_hopping": 0.1}, {"nn_pairing": 0.1}):
        with pytest.raises(AssertionError):
            GutzwillerCaseDirName(*args, model_type_CSL, 0, 0, csl_theta=0.1, **kwargs)
    for magz, monopole_Q in ((0.25, 0), (0, 1)):
        with pytest.raises(AssertionError, match="without a monopole flux and a magnetization"):
            GutzwillerCaseDirName(*args, model_type_CSL, magz, monopole_Q, csl_theta=0.1)
