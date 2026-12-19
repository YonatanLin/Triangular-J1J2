"""
    The NNN singlet pairing nnn_pairing (Delta^NNN) of MonopoleCondensatePiFluxModel, which turns the Dirac pi flux
    ansatz into the gapless Z2{pi}B ansatz (Iqbal et al. PRB 93, 144411, Fig. 6d; No. 18 of Lu, PRB 93, 165113):
    - its sign pattern PI_FLUX_NNN_PAIRING_SIGNS is the only real NNN pairing that keeps T1, T2, sigma and C6
      projectively, with the gauge signs of the NN hoppings of the model;
    - the Dirac nodes stay at +-M/2 (k.a1, k.a2) = (pi/2, +-pi/2), M = (b1 + b2) / 2, and the pairing splits the two
      cones of each node (up spinons and down holes) into velocities v0 (1 +- sqrt(3) Delta): one vanishes at
      Delta = 1 / sqrt(3), beyond which zero energy lines (Bogoliubov Fermi surfaces) open around the nodes;
    - the reason: the pairing commutes with the NN hoppings on the torus, it only shifts the levels, so below
      Delta = 1 / sqrt(3) the filled sea, hence the mean field and the Gutzwiller projected state, is the Dirac one.
      On the open cylinder the commutator is nonzero on the end columns only, but the filled sea changes everywhere
      (the gapless standing waves mix);
    - it is state No. 18 of Lu: built independently from his PSG, it maps onto the model by an explicit SU(2) gauge
      transformation, with the same NNN amplitude Delta for NN hoppings of magnitude 1;
    - the Gutzwiller pipeline (model_type Z2piB): dir name, input checks, the C matrix it projects.
    Checked on the 2D Bloch Hamiltonian, built from the real space model on a periodic L x L torus.
"""
import itertools

import numpy as np
import pytest
from tenpy.networks.site import FermionSite

from Gutzwiller import TriangularGutzwillerSpec, MonopoleCondensatePiFluxModel, CreateHamiltonianMatrixFromCouplingsList
from Main import model_type_dirac

L = 8
NN = [(1, 0), (0, 1), (-1, 1)]
NNN = [(1, 1), (-1, 2), (-2, 1)]
# lattice symmetries in the YC basis a1 = (1, 0), a2 = (1/2, sqrt(3)/2)
SYMMETRIES = {"T1": lambda x, y: (x + 1, y), "T2": lambda x, y: (x, y + 1),
              "sigma": lambda x, y: (y, x),  # a1 <-> a2
              "C6": lambda x, y: (-y, x + y)}  # a1 -> a2, a2 -> a2 - a1
DIRAC_NODES = np.pi * np.array([[0.5, 0.5], [0.5, -0.5]])  # (k.a1, k.a2) of +-M/2, up to the magnetic zone


def _torus_H(nnn_pairing, particle_hole=True, flux=0):
    spec = TriangularGutzwillerSpec("YC", model_type_dirac)
    lat = spec.fermion_lattice(FermionSite("N"), L, L, particle_hole, "finite", bc=("periodic", "periodic"))
    params = dict(spec.mean_field_params(flux, 0, particle_hole), lattice=lat)
    if nnn_pairing != 0:
        params["nnn_pairing"] = nnn_pairing
    H = CreateHamiltonianMatrixFromCouplingsList(MonopoleCondensatePiFluxModel(params), lat.N_sites,
                                                 dtype=np.complex128)
    assert np.allclose(H, H.conj().T, rtol=0, atol=1e-14)
    return H, lat


def _blocks(H, lat):
    """ hopping block t (up spinons), the hole block, and the pairing block D (up spinons x down holes), in the site
        order of SITES """
    up = np.array([lat.lat2mps_idx((x, y, 0)) for x, y in SITES])
    ho = np.array([lat.lat2mps_idx((x, y, 1)) for x, y in SITES])
    return H[np.ix_(up, up)], H[np.ix_(ho, ho)], H[np.ix_(up, ho)]


SITES = [(x, y) for x in range(L) for y in range(L)]
SITE = {s: n for n, s in enumerate(SITES)}


def _permutation(g):
    return np.array([SITE[tuple(np.mod(SYMMETRIES[g](*s), L))] for s in SITES])


def _gauge_signs(t, p):
    """ (s, eps) with t_{p i, p j} = eps s_i s_j t_ij on the NN bonds """
    tp = t[np.ix_(p, p)]
    bonds = np.abs(t) > 0.5
    for eps in (1, -1):
        s = np.zeros(len(t))
        s[0] = 1
        stack, ok = [0], True
        while stack and ok:
            i = stack.pop()
            for j in np.nonzero(bonds[i])[0]:
                r = eps * tp[i, j] / t[i, j]
                if s[j] == 0:
                    s[j] = r * s[i]
                    stack.append(j)
                elif abs(s[j] - r * s[i]) > 1e-12:
                    ok = False
        if ok:
            return s, eps
    raise AssertionError("the hoppings are not symmetric")


def test_nnn_pairing_pattern_is_the_unique_symmetric_one():
    t, _, _ = _blocks(*_torus_H(0.0))
    assert np.allclose(t.imag, 0)
    t = t.real
    gauges = {g: _gauge_signs(t, _permutation(g)) for g in SYMMETRIES}
    assert [gauges[g][1] for g in SYMMETRIES] == [1, 1, 1, -1]  # C6 swaps the 0 and pi flux triangles

    # all real symmetric NNN pairings with Delta_{g i, g j} = lam_g s_i s_j Delta_ij
    bonds = [(SITE[s], SITE[((s[0] + d[0]) % L, (s[1] + d[1]) % L)]) for s in SITES for d in NNN]
    index = {b: n for n, b in enumerate(bonds)}
    index.update({(j, i): n for (i, j), n in list(index.items())})
    Ms = []
    for g in SYMMETRIES:
        s, p = gauges[g][0], _permutation(g)
        M = np.zeros((len(bonds), len(bonds)))
        for n, (i, j) in enumerate(bonds):
            M[index[(p[i], p[j])], n] = s[i] * s[j]
        Ms.append(M)
    solutions = {}
    for lams in itertools.product((1, -1), repeat=len(SYMMETRIES)):
        A = np.vstack([M - lam * np.eye(len(bonds)) for M, lam in zip(Ms, lams)])
        _, sv, vt = np.linalg.svd(A)
        null = vt[sv < 1e-10]
        if null.shape[0]:
            solutions[lams] = null
    assert list(solutions) == [(1, 1, -1, -1)] and solutions[(1, 1, -1, -1)].shape[0] == 1

    # the model's pairing is that solution
    _, hole, D = _blocks(*_torus_H(0.7))
    assert np.allclose(hole, -t) and np.allclose(D.imag, 0) and np.allclose(D, D.T)
    delta = np.array([D.real[i, j] for i, j in bonds])
    assert np.allclose(np.abs(delta), 0.7)
    sol = solutions[(1, 1, -1, -1)][0]
    assert np.allclose(np.abs(sol @ delta), np.linalg.norm(delta))


def _bloch_terms(H, lat):
    """ (a, b, dx, dy, amp): H(k)[a, b] += amp exp(i (k1 dx + k2 dy)), orbital a = 2 (x % 2) + u of the 2 column pi
        flux cell, k1 = k.a1, k2 = k.a2 """
    terms = []
    for x0, u in itertools.product((0, 1), (0, 1)):
        i = lat.lat2mps_idx((x0, 0, u))
        for j in np.nonzero(np.abs(H[i]) > 1e-14)[0]:
            xj, yj, uj = lat.mps2lat_idx(j)
            dx, dy = (xj - x0 + L // 2) % L - L // 2, (yj + L // 2) % L - L // 2
            terms.append((2 * x0 + u, 2 * (xj % 2) + uj, dx, dy, H[i, j]))
    return terms


def _min_abs_E(terms, k):
    Hk = np.zeros((4, 4), dtype=np.complex128)
    for a, b, dx, dy, amp in terms:
        Hk[a, b] += amp * np.exp(1j * (k[0] * dx + k[1] * dy))
    return np.min(np.abs(np.linalg.eigvalsh(Hk)))


@pytest.mark.parametrize("delta", [0.1, 0.3, 0.5, 0.7, 1.0])
def test_dirac_nodes_stay_at_half_M(delta):
    """ zero energy at +-M/2 for any Delta, and the slower cone has the velocity v0 |1 - sqrt(3) Delta| in every
        direction (v0 of the Dirac ansatz, |E| = |dk| v0(theta) in the k1, k2 coordinates) """
    terms0 = _bloch_terms(*_torus_H(0.0))
    terms = _bloch_terms(*_torus_H(delta))
    q = 1e-6
    for K in DIRAC_NODES:
        assert _min_abs_E(terms, K) < 1e-12
        for theta in np.linspace(0, np.pi, 7)[:-1]:
            dk = q * np.array([np.cos(theta), np.sin(theta)])
            v0 = _min_abs_E(terms0, K + dk) / q
            assert np.isclose(_min_abs_E(terms, K + dk) / q, v0 * abs(1 - np.sqrt(3) * delta), rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("delta", [0.1, 0.3, 0.5])
def test_gapless_only_at_the_dirac_nodes_below_critical_pairing(delta):
    """ for Delta < 1 / sqrt(3) the only zeros of the spectrum are the Dirac nodes: away from them |E| grows at
        least linearly with the distance to the nearest node """
    terms = _bloch_terms(*_torus_H(delta))
    v_min = 2.0 * (1 - np.sqrt(3) * delta)  # the slowest direction of the slower cone (test_dirac_nodes_stay_at_half_M)
    ks = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    nodes = np.array([K + np.pi * np.array(n) for K in DIRAC_NODES for n in itertools.product((-1, 0, 1, 2), (0, 2))])
    for k in itertools.product(ks, ks):
        dist = np.min(np.linalg.norm(nodes - np.array(k), axis=1))
        if dist > 1e-9:
            assert _min_abs_E(terms, k) > 0.25 * v_min * min(dist, 0.5)


def test_fermi_lines_beyond_critical_pairing():
    """ at Delta = 1 the spectrum crosses zero linearly away from the nodes: the cut k2 = 0.3 has zeros """
    terms = _bloch_terms(*_torus_H(1.0))
    k1s = np.linspace(0, 2 * np.pi, 2001)
    E = np.array([_min_abs_E(terms, (k1, 0.3)) for k1 in k1s])
    assert np.min(E) < 5e-3 and np.min(E) / (k1s[1] - k1s[0]) < 2.0


def test_nnn_pairing_on_open_cylinder_with_flux():
    """ the finite YC6 cylinder builds for flux 0 and pi, and flux pi only flips the bonds crossing the y boundary """
    spec = TriangularGutzwillerSpec("YC", model_type_dirac)
    Hs = []
    for flux in (0, 1):
        lat = spec.fermion_lattice(FermionSite("N"), 6, 6, True, "finite")
        params = dict(spec.mean_field_params(flux, 0, True), lattice=lat, nnn_pairing=0.4)
        Hs.append(CreateHamiltonianMatrixFromCouplingsList(MonopoleCondensatePiFluxModel(params), lat.N_sites,
                                                           dtype=np.complex128))
    ys = np.array([lat.mps2lat_idx(i)[1] for i in range(lat.N_sites)])
    us = np.array([lat.mps2lat_idx(i)[2] for i in range(lat.N_sites)])
    dy = np.abs(ys[:, None] - ys[None, :])
    crossing = dy > 2  # the bonds that wrap around the cylinder (|dy| <= 2 for NN and NNN)
    assert np.allclose(Hs[1][crossing], -Hs[0][crossing]) and np.allclose(Hs[1][~crossing], Hs[0][~crossing])
    pairing = us[:, None] != us[None, :]
    assert np.allclose(np.abs(Hs[0][pairing & (np.abs(Hs[0]) > 1e-12)]), 0.4)
    with pytest.raises(AssertionError, match="fluxes 0 and pi"):
        params = dict(spec.mean_field_params(0.5, 0, True), lattice=lat, nnn_pairing=0.4)
        MonopoleCondensatePiFluxModel(params)


def test_z2_pi_b_dir_name_and_input_checks():
    from Main import GutzwillerCaseDirName, model_type_Z2_pi_B
    args = ("r/", 4, 6, 100, 1.0, "YC", "finite", 0)
    name = GutzwillerCaseDirName(*args, model_type_Z2_pi_B, 0, 0, nnn_pairing=0.3)
    assert name == "r/Z2piB_finite_Lx_4_Ly_6_chi_100_flux_1.0_YC_dnnn_0.3/"
    # every Z2piB run carries its pairing, also the Dirac state of the Z2piB route
    assert GutzwillerCaseDirName(*args, model_type_Z2_pi_B, 0, 0).endswith("_dnnn_0.0/")
    with pytest.raises(AssertionError, match="for the Z2{pi}B ansatz"):
        GutzwillerCaseDirName(*args, model_type_dirac, 0, 0, nnn_pairing=0.3)
    with pytest.raises(AssertionError, match="fluxes 0 and pi"):
        GutzwillerCaseDirName("r/", 4, 6, 100, 0.5, "YC", "finite", 0, model_type_Z2_pi_B, 0, 0, nnn_pairing=0.3)
    with pytest.raises(AssertionError, match="YC cylinder"):
        GutzwillerCaseDirName(*args, model_type_Z2_pi_B, 0, 0, nnn_pairing=0.3, helical=True)
    with pytest.raises(AssertionError, match="for the Z2{pi}B ansatz"):
        TriangularGutzwillerSpec("YC", model_type_dirac, nnn_pairing=0.3)


def test_pairing_commutes_with_hoppings_on_torus():
    """ [H_NN, P] = 0 on the torus, so for Delta < 1 / sqrt(3) the ground state projector is the Dirac one """
    H0, _ = _torus_H(0.0, flux=1)  # antiperiodic around the torus, no zero modes
    P = _torus_H(1.0, flux=1)[0] - H0
    assert np.linalg.norm(H0 @ P - P @ H0) < 1e-12 * np.linalg.norm(P)

    def filled(H):
        e, v = np.linalg.eigh(H)
        assert np.min(np.abs(e)) > 1e-6
        return v[:, e < 0] @ v[:, e < 0].conj().T

    assert np.max(np.abs(filled(H0 + 0.5 * P) - filled(H0))) < 1e-12
    assert np.max(np.abs(filled(H0 + 0.7 * P) - filled(H0))) > 1e-2  # beyond 1 / sqrt(3): Fermi lines


def test_z2_pi_b_mean_field_state_half_filled_and_paired():
    """ the C matrix of the pipeline (GetFluxSlaterMPS): a projector at half filling of the particle-hole
        representation (S^z = 0); on the open cylinder with up spinon - down hole correlations, i.e. pairing (small,
        from the ends: test_pairing_commutes_with_hoppings_on_torus), the Dirac one without """
    from Gutzwiller import GetFluxSlaterMPS
    from Main import model_type_Z2_pi_B
    trunc = {"chi_max": 64, "svd_min": 1e-7, "degeneracy_tol": 1e-12}
    off_diag = {}
    for delta in (0.0, 0.3):
        spec = TriangularGutzwillerSpec("YC", model_type_Z2_pi_B, nnn_pairing=delta)
        _, C, lat = GetFluxSlaterMPS(spec, 4, 6, True, FermionSite("N"), trunc, "finite", 0, flux=1.0,
                                     build_mps=False)
        assert np.max(np.abs(C @ C - C)) < 1e-10 and np.isclose(np.trace(C).real, lat.N_sites // 2)
        off_diag[delta] = np.max(np.abs(C[0::2, 1::2]))
    assert off_diag[0.0] < 1e-12 and off_diag[0.3] > 1e-3


def test_z2_pi_b_factorized_projection_refused(tmp_path, monkeypatch):
    import Gutzwiller
    monkeypatch.setattr(Gutzwiller, "local", False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(NotImplementedError, match="pairing"):
        Gutzwiller.SpinonTriangularLatticeMeanFieldGutzwillerProjection(4, "YC", "finite", 0, "Z2piB", Lx=4,
                                                                        chi_max=32, nnn_pairing=0.3,
                                                                        gutz_method="factorized")


# State No. 18 of Lu, PRB 93, 165113, from his PSG: r = x a1 + y a2 with a1 = (1, 0), a2 = (-1/2, sqrt(3)/2);
# T1: (x + 1, y), T2: (x, y + 1), sigma: (y, x), C6: (x - y, x); G_T1 = 1, G_T2 = eta^x, G_sigma = eta^(xy) g_sigma,
# G_C6 = eta^(xy + y(y-1)/2) g_C6 (Eq. 5) with eta = -1, g_sigma = i tau3, g_C6 = i tau2, and the amplitudes
# [1,1] ~ tau1, [2,1] ~ tau3 (Table I), spread by <g r1|g r2> = G_g(g r1) <r1|r2> G_g(g r2)^dag (Eq. 8). The Nambu spinor
# (f_up, f^dag_down) is the (up spinon, down hole) pair of the particle-hole representation.
TAU = {1: np.array([[0, 1], [1, 0]], dtype=complex), 2: np.array([[0, -1j], [1j, 0]]),
       3: np.diag([1.0 + 0j, -1.0])}
LU_MOVES = {"T1": lambda x, y: (x + 1, y), "T2": lambda x, y: (x, y + 1), "sigma": lambda x, y: (y, x),
            "C6": lambda x, y: (x - y, x)}


def _lu_gauge(g, x, y):
    if g == "T1":
        return np.eye(2, dtype=complex)
    if g == "T2":
        return (-1) ** x * np.eye(2)
    if g == "sigma":
        return (-1) ** (x * y) * 1j * TAU[3]
    return (-1) ** (x * y + y * (y - 1) // 2) * 1j * TAU[2]


def _lu_orbit(r_ref, u_ref):
    """ the amplitudes <r|l> of the symmetry orbit of the bond (0, 0) -> r_ref on the L x L torus (L = 0 mod 4, where
        the gauge is periodic); asserts that the PSG assigns every bond one amplitude """
    wrap = lambda p: (p[0] % L, p[1] % L)
    U = {((0, 0), wrap(r_ref)): u_ref, (wrap(r_ref), (0, 0)): u_ref.conj().T}
    stack = list(U)
    while stack:
        r, l = stack.pop()
        for g, move in LU_MOVES.items():
            gr, gl = wrap(move(*r)), wrap(move(*l))
            u = _lu_gauge(g, *gr) @ U[(r, l)] @ _lu_gauge(g, *gl).conj().T
            for key, val in (((gr, gl), u), ((gl, gr), u.conj().T)):
                if key in U:
                    assert np.allclose(U[key], val), f"the PSG gives two amplitudes on {key}"
                else:
                    U[key] = val
                    stack.append(key)
    return U


def test_nnn_pairing_is_lu_state_18():
    """ Lu's No. 18, NN [1,1] = tau1 and NNN [2,1] = Delta tau3, is the model with nnn_pairing = Delta up to an SU(2)
        gauge transformation W_r: W_r u^Lu_rl W_l^dag = u_rl on every NN and NNN bond. W is propagated from
        W_(0,0) = exp(3 i pi / 4 tau2) along the NN bonds, Lu's site (x, y) is the YC site (x - y, y). """
    assert L % 4 == 0
    delta = 0.37
    U_nn, U_nnn = _lu_orbit((1, 1), TAU[1]), _lu_orbit((2, 1), delta * TAU[3])
    assert len(U_nn) == len(U_nnn) == 2 * 3 * L * L
    H, lat = _torus_H(delta)

    def u_model(r, l):
        i, j = ([lat.lat2mps_idx(((p[0] - p[1]) % L, p[1] % L, n)) for n in (0, 1)] for p in (r, l))
        return H[np.ix_(i, j)]

    W = {(0, 0): np.cos(3 * np.pi / 4) * np.eye(2) + 1j * np.sin(3 * np.pi / 4) * TAU[2]}
    stack = [(0, 0)]
    while stack:
        r = stack.pop()
        for (a, l), u in U_nn.items():
            if a == r and l not in W:
                W[l] = u_model(r, l).conj().T @ W[r] @ np.linalg.inv(u).conj().T
                stack.append(l)
    assert len(W) == L * L
    for U in (U_nn, U_nnn):
        for (r, l), u in U.items():
            assert np.allclose(W[r] @ u @ W[l].conj().T, u_model(r, l), rtol=0, atol=1e-12), (r, l)
