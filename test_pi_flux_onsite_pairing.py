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
    - the Gutzwiller pipeline (model_type Z2piA): dir name, input checks, the C matrix it projects.
"""
import numpy as np
import pytest
from tenpy.networks.site import FermionSite

from Gutzwiller import TriangularGutzwillerSpec, MonopoleCondensatePiFluxModel, CreateHamiltonianMatrixFromCouplingsList
from Main import model_type_dirac, model_type_Z2_pi_A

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
