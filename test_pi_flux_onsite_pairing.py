"""
    The on-site singlet pairing onsite_pairing (zeta) of MonopoleCondensatePiFluxModel, which turns the Dirac pi flux
    ansatz into the gapped Z2{pi}A ansatz (Iqbal et al. PRB 93, 144411; No. 20 of Lu, PRB 93, 165113):
    - it is state No. 20 of Lu: from his PSG the NN amplitudes are tau1 only, the on-site ones tau3 only, the NNN ones
      vanish, and an explicit SU(2) gauge transformation takes his NN amplitudes to the NN hoppings of the model and his
      on-site tau3 to a uniform on-site pairing;
    - in the particle-hole representation H = tau3 x t + zeta tau1 x 1 with t real (flux 0 or pi), so the pairing
      anticommutes with the hoppings and E = +-sqrt(eps^2 + zeta^2), with
      eps^2 = 6 + 2 cos 2k1 + 2 cos 2k2 - 2 cos 2(k2 - k1), k_i = k.a_i (t^2 connects only sites 2 a_i apart): the
      Dirac nodes at +-M/2 get the mass |zeta|, the single spinon gap;
    - the Gutzwiller pipeline (model_type Z2piA): dir name, input checks, the C matrix it projects;
    - the nematic descendant (with circ_hopping and nnn_hopping): the PSG of No. 20 allows no pairing up to NNN but the
      uniform on-site one, the model keeps the nematic group with the gauge transformations of the hoppings and not C6,
      E = +-sqrt(eps^2 + zeta^2) with eps the spectrum of the nematic U(1) state, which it is at zeta = 0.
"""
import numpy as np
import pytest
from tenpy.networks.site import FermionSite

from Gutzwiller import TriangularGutzwillerSpec, MonopoleCondensatePiFluxModel, CreateHamiltonianMatrixFromCouplingsList
from Main import model_type_dirac, model_type_Z2_pi_A
from PSG import nematic_psg as psg

L = 8
TAU = {1: np.array([[0, 1], [1, 0]], dtype=complex), 2: np.array([[0, -1j], [1j, 0]]),
       3: np.diag([1.0 + 0j, -1.0])}


def _torus_H(onsite_pairing, flux=0, Lx=L, Ly=L):
    spec = TriangularGutzwillerSpec("YC", model_type_dirac)
    lat = spec.fermion_lattice(FermionSite("N"), Lx, Ly, True, "finite", bc=("periodic", "periodic"))
    params = dict(spec.mean_field_params(flux, 0, True), lattice=lat)
    if onsite_pairing != 0:
        params["onsite_pairing"] = onsite_pairing
    H = CreateHamiltonianMatrixFromCouplingsList(MonopoleCondensatePiFluxModel(params), lat.N_sites,
                                                 dtype=np.complex128)
    assert np.allclose(H, H.conj().T, rtol=0, atol=1e-14)
    return H, lat


# State No. 20 of Lu, PRB 93, 165113: r = x a1 + y a2 with a1 = (1, 0), a2 = (-1/2, sqrt(3)/2), the PSG of Eq. 5 with
# eta = -1, g_sigma = g_C6 = i tau3 (Table I), spread by <g r1|g r2> = G_g(g r1) <r1|r2> G_g(g r2)^dag (Eq. 8). The
# Nambu spinor (f_up, f^dag_down) is the (up spinon, down hole) pair of the particle-hole representation.
LU_MOVES = {"T1": lambda x, y: (x + 1, y), "T2": lambda x, y: (x, y + 1), "sigma": lambda x, y: (y, x),
            "C6": lambda x, y: (x - y, x)}


def _lu_gauge(g, x, y):
    if g == "T1":
        return np.eye(2, dtype=complex)
    if g == "T2":
        return (-1) ** x * np.eye(2)
    if g == "sigma":
        return (-1) ** (x * y) * 1j * TAU[3]
    return (-1) ** (x * y + y * (y - 1) // 2) * 1j * TAU[3]


def _lu_orbit(r_ref, u_ref):
    """ the amplitudes <r|l> of the symmetry orbit of the bond (0, 0) -> r_ref on the L x L torus, None if the PSG
        assigns some bond two amplitudes (the amplitude is forbidden) """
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
                    if not np.allclose(U[key], val):
                        return None
                else:
                    U[key] = val
                    stack.append(key)
    return U


def test_lu_state_20_allowed_amplitudes():
    """ No. 20 up to NNN: NN tau1, on-site tau3, nothing else. Time reversal, <r|l> -> -g_T <r|l> g_T^dag with
        g_T = i tau2 (Eq. 7), leaves real hoppings and pairings only (no tau2); the space group does the rest """
    g_T = 1j * TAU[2]
    allowed = {(name, k) for name, r in (("onsite", (0, 0)), ("NN", (1, 1)), ("NNN", (2, 1))) for k in (1, 2, 3)
               if np.allclose(-g_T @ TAU[k] @ g_T.conj().T, TAU[k]) and _lu_orbit(r, TAU[k]) is not None}
    assert allowed == {("onsite", 3), ("NN", 1)}


def test_onsite_pairing_is_lu_state_20():
    """ W_r u^Lu_rl W_l^dag = u_rl on every NN bond, with W propagated from W_(0,0) = exp(i pi/4 tau2) i tau3 along the
        NN bonds (Lu's site (x, y) is the YC site (x - y, y)), and then W_r tau3 W_r^dag = -tau1 on every site: Lu's
        on-site amplitude zeta tau3 is the uniform on-site pairing -zeta of the model """
    U_nn, U_on = _lu_orbit((1, 1), TAU[1]), _lu_orbit((0, 0), TAU[3])
    assert len(U_nn) == 2 * 3 * L * L and len(U_on) == L * L
    H, lat = _torus_H(0.0)

    def u_model(r, l):
        i, j = ([lat.lat2mps_idx(((p[0] - p[1]) % L, p[1] % L, n)) for n in (0, 1)] for p in (r, l))
        return H[np.ix_(i, j)]

    W = {(0, 0): (np.eye(2) + 1j * TAU[2]) / np.sqrt(2) @ (1j * TAU[3])}
    stack = [(0, 0)]
    while stack:
        r = stack.pop()
        for (a, l), u in U_nn.items():
            if a == r and l not in W:
                W[l] = u_model(r, l).conj().T @ W[r] @ np.linalg.inv(u).conj().T
                stack.append(l)
    assert len(W) == L * L
    for (r, l), u in U_nn.items():
        assert np.allclose(W[r] @ u @ W[l].conj().T, u_model(r, l), rtol=0, atol=1e-12), (r, l)
    for (r, _), u in U_on.items():
        assert np.allclose(W[r] @ u @ W[r].conj().T, -TAU[1], rtol=0, atol=1e-12), r


def _eps2(L1, L2):
    k1, k2 = np.meshgrid(2 * np.pi * np.arange(L1) / L1, 2 * np.pi * np.arange(L2) / L2, indexing="ij")
    return (6 + 2 * np.cos(2 * k1) + 2 * np.cos(2 * k2) - 2 * np.cos(2 * (k2 - k1))).ravel()


@pytest.mark.parametrize("zeta", [0.1, 0.5, 2.0])
def test_spectrum_is_dirac_with_singlet_mass(zeta):
    """ {H0, P} = 0 and E = +-sqrt(eps^2 + zeta^2) on the periodic torus, whose k grid hits the Dirac nodes: gap |zeta| """
    H0, _ = _torus_H(0.0)
    P = (_torus_H(zeta)[0] - H0) / zeta
    assert np.linalg.norm(H0 @ P + P @ H0) < 1e-12 * np.linalg.norm(H0)
    assert np.allclose(P @ P, np.eye(len(P)), rtol=0, atol=1e-14)
    e = np.linalg.eigvalsh(H0 + zeta * P)
    pred = np.sqrt(_eps2(L, L) + zeta ** 2)
    assert np.allclose(np.sort(e), np.sort(np.concatenate([pred, -pred])), rtol=0, atol=1e-12)
    assert np.isclose(np.min(np.abs(e)), abs(zeta), rtol=0, atol=1e-12)
    assert np.isclose(np.max(_eps2(12, 12)), 9)  # bandwidth: eps max 3 at k1 = -k2 = pi/6 (off the L = 8 grid)


def test_z2_pi_a_dir_name_and_input_checks():
    from Main import GutzwillerCaseDirName
    args = ("r/", 4, 6, 100, 1.0, "YC", "finite", 0)
    name = GutzwillerCaseDirName(*args, model_type_Z2_pi_A, 0, 0, onsite_pairing=0.3)
    assert name == "r/Z2piA_finite_Lx_4_Ly_6_chi_100_flux_1.0_YC_zeta_0.3/"
    assert GutzwillerCaseDirName(*args, model_type_Z2_pi_A, 0, 0).endswith("_zeta_0.0/")
    with pytest.raises(AssertionError, match="for the Z2{pi}A ansatz"):
        GutzwillerCaseDirName(*args, model_type_dirac, 0, 0, onsite_pairing=0.3)
    with pytest.raises(AssertionError, match="fluxes 0 and pi"):
        GutzwillerCaseDirName("r/", 4, 6, 100, 0.5, "YC", "finite", 0, model_type_Z2_pi_A, 0, 0, onsite_pairing=0.3)
    with pytest.raises(AssertionError, match="YC cylinder"):
        GutzwillerCaseDirName("r/", 4, 6, 100, 1.0, "XC", "finite", 0, model_type_Z2_pi_A, 0, 0, onsite_pairing=0.3)
    with pytest.raises(AssertionError, match="for the Z2{pi}A ansatz"):
        TriangularGutzwillerSpec("YC", model_type_dirac, onsite_pairing=0.3)
    spec = TriangularGutzwillerSpec("YC", model_type_dirac)
    lat = spec.fermion_lattice(FermionSite("N"), 4, 4, True, "finite", bc=("open", "periodic"))
    with pytest.raises(AssertionError, match="different PSGs"):
        MonopoleCondensatePiFluxModel(dict(spec.mean_field_params(0, 0, True), lattice=lat, onsite_pairing=0.3,
                                           nnn_pairing=0.3))


def test_z2_pi_a_mean_field_state_half_filled_and_paired():
    """ the C matrix of the pipeline (GetFluxSlaterMPS) on the open YC6 cylinder: a projector at half filling of
        the particle-hole representation (S^z = 0), with on-site up spinon - down hole correlations """
    from Gutzwiller import GetFluxSlaterMPS
    trunc = {"chi_max": 64, "svd_min": 1e-7, "degeneracy_tol": 1e-12}
    spec = TriangularGutzwillerSpec("YC", model_type_Z2_pi_A, onsite_pairing=0.3)
    _, C, lat = GetFluxSlaterMPS(spec, 4, 6, True, FermionSite("N"), trunc, "finite", 0, flux=0.0, build_mps=False)
    assert np.max(np.abs(C @ C - C)) < 1e-10 and np.isclose(np.trace(C).real, lat.N_sites // 2)
    assert np.max(np.abs(np.diag(C[0::2, 1::2]))) > 1e-2


NEMATIC = {"circ_hopping": 0.85, "nnn_hopping": -0.2}


def _nematic_H(zeta, flux=0, model_type=model_type_Z2_pi_A, Lx=L, Ly=L, **hoppings):
    """ H of the spec (as the pipeline builds it) on the periodic torus, in the order (up spinons, down holes), each in
        the site order x + Lx y """
    kwargs = {"onsite_pairing": zeta} if model_type == model_type_Z2_pi_A else {}
    spec = TriangularGutzwillerSpec("YC", model_type, **kwargs, **hoppings)
    lat = spec.fermion_lattice(FermionSite("N"), Lx, Ly, True, "finite", bc=("periodic", "periodic"))
    params = dict(spec.mean_field_params(flux, 0, True), lattice=lat)
    H = CreateHamiltonianMatrixFromCouplingsList(spec.mean_field_model(params), lat.N_sites, dtype=np.complex128)
    order = [lat.lat2mps_idx((x, y, n)) for n in (0, 1) for y in range(Ly) for x in range(Lx)]
    return H[np.ix_(order, order)]


@pytest.mark.parametrize("flux", [0, 1])
def test_nematic_spectrum_is_the_u1_one_with_singlet_mass(flux):
    """ the hoppings of nematic No. 12 (up spinons t, down holes -t) and the uniform pairing, which anticommute """
    zeta, N = 0.3, L * L
    H0, H = _nematic_H(0.0, flux, model_type_dirac, **NEMATIC), _nematic_H(zeta, flux, **NEMATIC)
    t = H0[:N, :N]
    assert np.allclose(t.imag, 0) and np.max(np.abs(t - _nematic_H(0.0, flux, model_type_dirac)[:N, :N])) > 0.1
    assert np.allclose(H, np.block([[t, zeta * np.eye(N)], [zeta * np.eye(N), -t]]), rtol=0, atol=1e-14)
    eps = np.linalg.eigvalsh(t)
    pred = np.sqrt(eps ** 2 + zeta ** 2)
    assert np.allclose(np.linalg.eigvalsh(H), np.sort(np.concatenate([pred, -pred])), rtol=0, atol=1e-12)


def test_nematic_at_zero_zeta_is_the_u1_state():
    assert np.allclose(_nematic_H(0.0, **NEMATIC), _nematic_H(0.0, model_type=model_type_dirac, **NEMATIC), rtol=0,
                       atol=1e-14)


def _gauge_signs(t, perm):
    """ the signs s with t[g i, g j] = eps s_i s_j t[i, j] on all bonds, and eps = +-1; None if there are none """
    tg = t[np.ix_(perm, perm)]
    if not np.allclose(np.abs(tg), np.abs(t)):
        return None
    for eps in (1, -1):
        s, stack = np.zeros(len(t)), [0]
        s[0] = 1
        while stack:
            i = stack.pop()
            for j in np.flatnonzero(np.abs(t[i]) > 1e-12):
                if s[j] == 0:
                    s[j] = np.sign(eps * s[i] * t[i, j] * tg[i, j])
                    stack.append(j)
        if np.all(s != 0) and np.allclose(tg, eps * np.outer(s, s) * t):
            return s, eps
    return None


# (x, y) of x e1 + y e2, e1 = (1, 0), e2 = (1/2, sqrt(3)/2): the mirror whose axis is e2, inversion, the 60 degree rotation
POINT_GROUP = {"T1": lambda x, y: (x + 1, y), "T2": lambda x, y: (x, y + 1), "mirror": lambda x, y: (-x, x + y),
               "I": lambda x, y: (-x, -y), "C6": lambda x, y: (-y, x + y)}


@pytest.mark.parametrize("hoppings, c6", [(NEMATIC, False), ({}, True)])
def test_nematic_model_keeps_the_nematic_group_not_c6(hoppings, c6):
    """ the hoppings fix the gauge transformation of each symmetry g: the signs s_i, with the exchange of the up spinon and
        the down hole (t -> -t) when eps = -1. It leaves the whole H invariant, the pairing included """
    N = L * L
    H = _nematic_H(0.3, **hoppings)
    t = H[:N, :N].real
    for name, g in POINT_GROUP.items():
        perm = np.array([(g(x, y)[0] % L) + L * (g(x, y)[1] % L) for y in range(L) for x in range(L)])
        found = _gauge_signs(t, perm)
        if name == "C6" and not c6:
            assert found is None
            continue
        assert found is not None, name
        s, eps = found
        W = np.kron(np.eye(2) if eps == 1 else np.array([[0, 1], [1, 0]]), np.diag(s))
        perm2 = np.concatenate([perm, perm + N])
        assert np.allclose(W @ H[np.ix_(perm2, perm2)] @ W.T, H, rtol=0, atol=1e-12), name


def test_nematic_psg_allows_only_the_onsite_pairing():
    """ (lambda_sigma, lambda_I) = (+1, +1) of PSG/nematic_psg.py is No. 20 """
    gauges = psg.part_a()[1]
    assert psg.PAIRING_CLASSES[(1, 1)] == 20
    onsite, nn, nnn = (psg.symmetric_pairings(gauges, 1, 1, dirs)[1] for dirs in ([(0, 0)], psg.NN, psg.NNN))
    assert (len(onsite), len(nn), len(nnn)) == (1, 0, 0)
    assert np.allclose(onsite[0], onsite[0][0]) and abs(onsite[0][0]) > 0.01


def test_nematic_dir_name_and_input_checks():
    from Main import GutzwillerCaseDirName
    args = ("r/", 4, 6, 100, 1.0, "YC", "finite", 0)
    assert GutzwillerCaseDirName(*args, model_type_Z2_pi_A, 0, 0, onsite_pairing=0.3, circ_hopping=0.85,
                                 nnn_hopping=-0.1) == \
        "r/Z2piA_finite_Lx_4_Ly_6_chi_100_flux_1.0_YC_zeta_0.3_tnnn_-0.1_tcirc_0.85/"
    for hopping in ({"nnn_hopping": -0.1}, {"circ_hopping": 0.85}):
        with pytest.raises(AssertionError, match="non helical\\) YC"):
            TriangularGutzwillerSpec("YC", model_type_Z2_pi_A, helical=True, onsite_pairing=0.3, **hopping)


def test_nematic_mean_field_state():
    """ the C matrix of the pipeline on the open YC6 cylinder with flux pi (as the YC6 runs): half filled, and changed by
        each of the three amplitudes """
    from Gutzwiller import GetFluxSlaterMPS
    trunc = {"chi_max": 64, "svd_min": 1e-7, "degeneracy_tol": 1e-12}
    Cs = []
    for kwargs in (dict(onsite_pairing=0.3, **NEMATIC), dict(onsite_pairing=0.1, **NEMATIC),
                   dict(onsite_pairing=0.3, circ_hopping=0.85), dict(onsite_pairing=0.3, nnn_hopping=-0.2)):
        spec = TriangularGutzwillerSpec("YC", model_type_Z2_pi_A, **kwargs)
        _, C, lat = GetFluxSlaterMPS(spec, 4, 6, True, FermionSite("N"), trunc, "finite", 0, flux=1.0, build_mps=False)
        assert np.max(np.abs(C @ C - C)) < 1e-10 and np.isclose(np.trace(C).real, lat.N_sites // 2)
        Cs.append(C)
    assert all(np.max(np.abs(C - Cs[0])) > 1e-2 for C in Cs[1:])
