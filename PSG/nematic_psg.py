"""
    Nematic NNN hopping of the Dirac pi flux ansatz on the YC cylinder, from the projective symmetry group (PSG).

    The YC cylinder keeps T1, T2, the mirror sigma_c whose axis is along the circumference e2 (it swaps e1 and
    e2 - e1), and the inversion I, but not C6: this is the symmetry group of Lu's nematic descendants (Lu, PRB 93,
    165113, Sec. II C: sigma, R = sigma C6^3 and I = C6^3). Three independent derivations:

    A. In the gauge of the NN hoppings of MonopoleCondensatePiFluxModel: the gauge signs s^g (and the global sign eps_g)
       of every symmetry g are read off the NN hoppings, and all real hoppings on the NN / NNN bonds of an L x L torus
       with t_{g i, g j} = eps_g s^g_i s^g_j t_ij are found as a null space.
    B. From Lu's PSG (Eqs. 5, 7, 8, 15) in his gauge: all amplitudes u = i a0 + a.tau on every on-site / NN / NNN bond
       of the torus, as a null space; done for the 20 states of his Table I, symmetric and nematic, and compared with
       the table.
    C. The two agree: the spectrum of Lu's nematic No. 12 with amplitudes (a, b, c) on (NN [1,0], NN [1,1], NNN [2,1])
       equals that of A with (e1 / e2 - e1 hopping a, e2 hopping b, NNN hopping c) on the torus.

    D. Properties of the result: commutator with the NN hoppings, Dirac nodes, Fermi pockets, and the check that the
       implemented nnn_hopping of MonopoleCondensatePiFluxModel (AddNNNHopping) is this pattern. (It replaced a path NNN
       hopping, c t_ik t_kj through a fixed intermediate site, which equals the pattern on e1 + e2 and 2 e2 - e1 but also
       put c (-1)^x on e2 - 2 e1, breaking sigma_c.)

    Run from Code/: python PSG/nematic_psg.py. Writes PSG/results.json, read by PSG/nematic_nnn_hopping.tex.
"""
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tenpy.networks.site import FermionSite  # noqa: E402

from Gutzwiller import (TriangularGutzwillerSpec, MonopoleCondensatePiFluxModel,  # noqa: E402
                        CreateHamiltonianMatrixFromCouplingsList)
from Main import model_type_dirac  # noqa: E402

L = 8
HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = {}

# ---------------------------------------------------------------------------------------------------------------------
# A. our gauge: YC coordinates r = x a1 + y a2, a1 = (1, 0), a2 = (1/2, sqrt(3)/2), e2 = a2 around the cylinder
# ---------------------------------------------------------------------------------------------------------------------
NN = [(1, 0), (0, 1), (-1, 1)]        # e1, e2 (around), e2 - e1
NNN = [(1, 1), (-1, 2), (-2, 1)]      # e1 + e2, 2 e2 - e1, e2 - 2 e1 (perpendicular to e2)
YC_MOVES = {"T1": lambda x, y: (x + 1, y),
            "T2": lambda x, y: (x, y + 1),
            "sigma_c": lambda x, y: (-x, x + y),   # e1 -> e2 - e1, e2 -> e2: mirror with axis along e2
            "I": lambda x, y: (-x, -y),
            "C6": lambda x, y: (-y, x + y)}        # e1 -> e2, e2 -> e2 - e1
NEMATIC = ["T1", "T2", "sigma_c", "I"]
SITES = [(x, y) for x in range(L) for y in range(L)]
SITE = {s: n for n, s in enumerate(SITES)}
wrap = lambda p: (p[0] % L, p[1] % L)


def model_hoppings(circ_hopping=1.0, nnn_hopping=0.0):
    """ up spinon hopping matrix t of MonopoleCondensatePiFluxModel on the periodic L x L torus, site order SITES """
    spec = TriangularGutzwillerSpec("YC", model_type_dirac)
    lat = spec.fermion_lattice(FermionSite("N"), L, L, True, "finite", bc=("periodic", "periodic"))
    params = dict(spec.mean_field_params(0, 0, True), lattice=lat, circ_hopping=circ_hopping, nnn_hopping=nnn_hopping)
    H = CreateHamiltonianMatrixFromCouplingsList(MonopoleCondensatePiFluxModel(params), lat.N_sites,
                                                 dtype=np.complex128)
    up = np.array([lat.lat2mps_idx((x, y, 0)) for x, y in SITES])
    return H, lat, H[np.ix_(up, up)]


def nn_sign(x):
    """ sign of the e2 hoppings from column x, -1 on even columns; the e2 - e1 hopping from column x has nn_sign(x - 1),
        the e1 hoppings are +1 """
    return 1 - 2 * ((x + 1) % 2)


def explicit_hoppings(a, b, c, nnn_pattern):
    """ t_ij on the torus: e1 hopping a, e2 - e1 hopping a nn_sign(x - 1), e2 hopping b nn_sign(x), NNN c nnn_pattern[dr](x) """
    t = np.zeros((L * L, L * L))
    for (x, y) in SITES:
        i = SITE[(x, y)]
        amps = {(1, 0): a, (0, 1): b * nn_sign(x), (-1, 1): a * nn_sign(x - 1)}
        amps.update({dr: c * nnn_pattern[dr](x) for dr in NNN})
        for dr, amp in amps.items():
            j = SITE[wrap((x + dr[0], y + dr[1]))]
            t[i, j] += amp
            t[j, i] += amp
    return t


def permutation(g):
    return np.array([SITE[wrap(YC_MOVES[g](*s))] for s in SITES])


def gauge_signs(t, p):
    """ (s, eps) with t_{p i, p j} = eps s_i s_j t_ij on the NN bonds of the real hopping matrix t """
    tp = t[np.ix_(p, p)]
    bonds = np.abs(t) > 1e-12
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
    return None


def symmetric_real_hoppings(gauges, group, dirs):
    """ null space of the real hoppings v on the bonds (site, site + dr), dr in dirs, with
        t_{g i, g j} = eps_g s^g_i s^g_j t_ij for g in group; returns (bonds, null space rows) """
    bonds = [(SITE[s], SITE[wrap((s[0] + d[0], s[1] + d[1]))]) for s in SITES for d in dirs]
    index = {b: n for n, b in enumerate(bonds)}
    index.update({(j, i): n for (i, j), n in list(index.items())})
    rows = []
    for g in group:
        s, eps = gauges[g]
        p = permutation(g)
        M = np.zeros((len(bonds), len(bonds)))
        for n, (i, j) in enumerate(bonds):
            M[index[(p[i], p[j])], n] = eps * s[i] * s[j]
        rows.append(M - np.eye(len(bonds)))
    _, sv, vt = np.linalg.svd(np.vstack(rows))
    return bonds, vt[np.sum(sv > 1e-10):]


def part_a():
    H, lat, t = model_hoppings()
    assert np.allclose(t.imag, 0)
    t = t.real
    zero_pattern = {dr: (lambda x: 0 * x) for dr in NNN}
    assert np.allclose(t, explicit_hoppings(1.0, 1.0, 0.0, zero_pattern)), "NN signs of the model"
    gauges = {g: gauge_signs(t, permutation(g)) for g in YC_MOVES}
    assert all(gauges[g] is not None for g in YC_MOVES)
    out = {"eps": {g: gauges[g][1] for g in YC_MOVES}}

    dims = {}
    for label, group in (("symmetric", NEMATIC + ["C6"]), ("nematic", NEMATIC)):
        for name, dirs in (("NN", NN), ("NNN", NNN)):
            bonds, null = symmetric_real_hoppings(gauges, group, dirs)
            dims[f"{label} {name}"] = int(null.shape[0])
    out["dims"] = dims
    assert dims == {"symmetric NN": 1, "symmetric NNN": 0, "nematic NN": 2, "nematic NNN": 1}, dims

    # the nematic NNN solution, normalized to +1 on the (1, 1) bond from column 0, as a function of the column parity
    bonds, null = symmetric_real_hoppings(gauges, NEMATIC, NNN)
    v = null[0]
    amp = {}
    for n, (i, j) in enumerate(bonds):
        (x, y), (xj, yj) = SITES[i], SITES[j]
        dr = next(d for d in NNN if wrap((x + d[0], y + d[1])) == (xj, yj))
        amp.setdefault((dr, x % 2), set()).add(round(v[n] / v[bonds.index((SITE[(0, 0)], SITE[(1, 1)]))], 12))
    assert all(len(vals) == 1 for vals in amp.values()), "the solution depends on more than the column parity"
    pattern_table = {f"{dr}": [amp[(dr, 0)].pop(), amp[(dr, 1)].pop()] for dr in NNN}
    out["nnn_pattern_even_odd_columns"] = pattern_table
    print("A. eps_g:", out["eps"], "\n   null space dims:", dims, "\n   NNN pattern (even, odd column):",
          pattern_table)
    return out, gauges, t, H, lat


def nnn_pattern_from(table):
    return {dr: (lambda x, e=table[f"{dr}"][0], o=table[f"{dr}"][1]: np.where(np.asarray(x) % 2 == 0, e, o))
            for dr in NNN}


# ---------------------------------------------------------------------------------------------------------------------
# B. Lu's PSG in his gauge: r = x a1 + y a2, a1 = (1, 0), a2 = (-1/2, sqrt(3)/2)
# ---------------------------------------------------------------------------------------------------------------------
TAU = [np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex),
       np.array([[0, -1j], [1j, 0]]), np.diag([1.0 + 0j, -1.0])]
BASIS = [1j * TAU[0], TAU[1], TAU[2], TAU[3]]   # u = i a0 tau0 + a1 tau1 + a2 tau2 + a3 tau3, a real
LU_MOVES = {"T1": lambda x, y: (x + 1, y), "T2": lambda x, y: (x, y + 1), "sigma": lambda x, y: (y, x),
            "C6": lambda x, y: (x - y, x), "I": lambda x, y: (-x, -y), "R": lambda x, y: (-y, -x)}
G_NAMES = {"t0": TAU[0], "it1": 1j * TAU[1], "it2": 1j * TAU[2], "it3": 1j * TAU[3]}
# Table I: label: (eta12, g_sigma, g_C6, symmetric [onsite, NN [1,1], NNN [2,1]],
#                  nematic [NN [1,0], NN [1,1], NNN [2,1], NNN [1,-1]]), "13" = tau^{1,3}, "0" = none
LU_TABLE = {
    1: (1, "t0", "t0", ["13", "13", "13"], ["13", "13", "13", "13"]),
    2: (-1, "t0", "t0", ["13", "0", "0"], ["0", "0", "0", "0"]),
    3: (1, "t0", "it2", ["0", "0", "0"], ["0", "0", "0", "0"]),
    4: (-1, "t0", "it2", ["0", "0", "13"], ["13", "0", "13", "13"]),
    5: (1, "t0", "it3", ["3", "3", "3"], ["3", "3", "3", "3"]),
    6: (-1, "t0", "it3", ["3", "0", "1"], ["1", "0", "1", "1"]),
    7: (1, "it2", "t0", ["0", "0", "0"], ["13", "0", "13", "0"]),
    8: (-1, "it2", "t0", ["0", "0", "0"], ["0", "0", "0", "0"]),
    9: (1, "it2", "it2", ["0", "0", "0"], ["0", "0", "0", "0"]),
    10: (-1, "it2", "it2", ["0", "13", "0"], ["13", "13", "13", "0"]),
    11: (1, "it2", "it3", ["0", "0", "0"], ["3", "0", "3", "0"]),
    12: (-1, "it2", "it3", ["0", "1", "0"], ["1", "1", "1", "0"]),
    13: (1, "it3", "t0", ["3", "3", "3"], ["13", "3", "13", "3"]),
    14: (-1, "it3", "t0", ["3", "0", "0"], ["0", "0", "0", "0"]),
    15: (1, "it3", "it1", ["0", "0", "0"], ["1", "0", "1", "0"]),
    16: (-1, "it3", "it1", ["0", "0", "3"], ["3", "0", "3", "3"]),
    17: (1, "it3", "it2", ["0", "0", "0"], ["0", "0", "0", "0"]),
    18: (-1, "it3", "it2", ["0", "1", "3"], ["13", "1", "13", "3"]),
    19: (1, "it3", "it3", ["3", "3", "3"], ["3", "3", "3", "3"]),
    20: (-1, "it3", "it3", ["3", "1", "0"], ["1", "1", "1", "0"]),
}


def lu_gauge(eta, g_sigma, g_C6, nematic):
    gs, gc = G_NAMES[g_sigma], G_NAMES[g_C6]
    gc3 = gc @ gc @ gc
    G = {"T1": lambda x, y: TAU[0], "T2": lambda x, y: eta ** (x % 2) * TAU[0],
         "sigma": lambda x, y: eta ** ((x * y) % 2) * gs}
    if nematic:   # Sec. II C
        G["I"] = lambda x, y: eta ** ((x + y) % 2) * gc3
        G["R"] = lambda x, y: eta ** ((x * y + x + y) % 2) * (gs @ gc3)
    else:         # Eq. 5
        G["C6"] = lambda x, y: eta ** ((x * y + y * (y - 1) // 2) % 2) * gc
    return G


def lu_allowed(eta, g_sigma, g_C6, nematic, ref_bonds):
    """ the amplitudes allowed by the PSG on every bond (0, 0) -> d of ref_bonds (all bonds of the orbits solved
        together on the torus): {d: list of the tau components (0..3) present in the null space on that bond} and the
        null space (bond list, rows) """
    G = lu_gauge(eta, g_sigma, g_C6, nematic)
    dirs = {"onsite": [(0, 0)], "NN": [(1, 0), (0, 1), (1, 1)], "NNN": [(2, 1), (1, 2), (1, -1)]}
    out = {}
    for cls, ds in dirs.items():
        bonds = [(s, wrap((s[0] + d[0], s[1] + d[1]))) for s in SITES for d in ds]
        index = {b: n for n, b in enumerate(bonds)}
        nvar = 4 * len(bonds)

        def amplitude_map(b):
            """ (n, conj): the amplitude <b[0]|b[1]> is U_n (conj False) or U_n^dag (conj True) """
            if b in index:
                return index[b], False
            return index[(b[1], b[0])], True

        def mat_of(n, conj):
            """ the 2x2 matrices (per real variable) of <r|l> for bond n, as a (nvar, 2, 2) sparse list """
            return [(4 * n + k, (BASIS[k].conj().T if conj else BASIS[k])) for k in range(4)]

        rows = []

        def add_equation(lhs, rhs):
            """ sum over (var, matrix) of lhs = sum of rhs, as 8 real equations """
            for (a, b) in itertools.product(range(2), range(2)):
                re, im = np.zeros(nvar), np.zeros(nvar)
                for var, m in lhs:
                    re[var] += m[a, b].real
                    im[var] += m[a, b].imag
                for var, m in rhs:
                    re[var] -= m[a, b].real
                    im[var] -= m[a, b].imag
                rows.extend([re, im])

        for n, (r, l) in enumerate(bonds):
            here = mat_of(n, False)
            # time reversal (Eq. 7): <r|l> = -G_T <r|l> G_T^dag, G_T = i tau2
            gT = 1j * TAU[2]
            add_equation(here, [(var, -gT @ m @ gT.conj().T) for var, m in here])
            if cls == "onsite":   # hermiticity of the on-site amplitude
                add_equation(here, [(var, m.conj().T) for var, m in here])
            for g, Gg in G.items():
                gr, gl = wrap(LU_MOVES[g](*r)), wrap(LU_MOVES[g](*l))
                m_img, conj = amplitude_map((gr, gl))
                # Eq. 8: <g r|g l> = G_g(g r) <r|l> G_g(g l)^dag
                add_equation(mat_of(m_img, conj), [(var, Gg(*gr) @ m @ Gg(*gl).conj().T) for var, m in here])
        A = np.array(rows)
        _, sv, vt = np.linalg.svd(A, full_matrices=False)
        null = vt[np.sum(sv > 1e-9):]
        for d in ds:
            n = index[((0, 0), wrap(d))]
            block = null[:, 4 * n:4 * n + 4]
            out[d] = [k for k in range(4) if np.linalg.norm(block[:, k]) > 1e-9]
        out[cls + "_null"] = (bonds, null)
    return out


def channels(ks):
    if not ks:
        return "0"
    assert 0 not in ks and 2 not in ks, ks   # T leaves tau1, tau3 only
    return "".join(str(k) for k in ks)


def part_b():
    mismatches = []
    for label, (eta, gs, gc, sym, nem) in LU_TABLE.items():
        s = lu_allowed(eta, gs, gc, False, None)
        n = lu_allowed(eta, gs, gc, True, None)
        got_sym = [channels(s[(0, 0)]), channels(s[(1, 1)]), channels(s[(2, 1)])]
        got_nem = [channels(n[(1, 0)]), channels(n[(1, 1)]), channels(n[(2, 1)]), channels(n[(1, -1)])]
        if got_sym != sym or got_nem != nem:
            mismatches.append((label, got_sym, sym, got_nem, nem))
        if label == 12:
            nem12 = n
            onsite12 = channels(n[(0, 0)])
    print("B. Lu's Table I reproduced for all 20 states, symmetric and nematic:", not mismatches)
    for m in mismatches:
        print("   mismatch", m)
    return {"table_I_reproduced": not mismatches, "mismatches": [str(m) for m in mismatches],
            "nematic_12_onsite": onsite12}, nem12


# ---------------------------------------------------------------------------------------------------------------------
# C. cross-check: spectrum of Lu's nematic No. 12 = spectrum of A
# ---------------------------------------------------------------------------------------------------------------------
def lu12_nematic_H(a, b, c):
    """ Lu's nematic No. 12 with NN [1,0] = a tau1, NN [1,1] = b tau1, NNN [2,1] = c tau1 on the torus, spread by the
        nematic PSG (orbits of the reference bonds) """
    G = lu_gauge(-1, "it2", "it3", True)
    H = np.zeros((2 * L * L, 2 * L * L), dtype=complex)
    for r_ref, u_ref in (((1, 0), a * TAU[1]), ((1, 1), b * TAU[1]), ((2, 1), c * TAU[1])):
        U = {((0, 0), wrap(r_ref)): u_ref, (wrap(r_ref), (0, 0)): u_ref.conj().T}
        stack = list(U)
        while stack:
            r, l = stack.pop()
            for g, Gg in G.items():
                gr, gl = wrap(LU_MOVES[g](*r)), wrap(LU_MOVES[g](*l))
                u = Gg(*gr) @ U[(r, l)] @ Gg(*gl).conj().T
                for key, val in (((gr, gl), u), ((gl, gr), u.conj().T)):
                    if key in U:
                        assert np.allclose(U[key], val), f"the PSG gives two amplitudes on {key}"
                    else:
                        U[key] = val
                        stack.append(key)
        for (r, l), u in U.items():
            i, j = SITE[r], SITE[l]
            H[2 * i:2 * i + 2, 2 * j:2 * j + 2] += u
    assert np.allclose(H, H.conj().T)
    return H


def part_c(pattern):
    rng = np.random.default_rng(1)
    worst = 0.0
    signs = []
    for _ in range(4):
        a, b, c = rng.uniform(0.3, 1.5), rng.uniform(0.3, 1.5), rng.uniform(-1, 1)
        e_lu = np.linalg.eigvalsh(lu12_nematic_H(a, b, c))
        # Lu's Nambu Hamiltonian has the up spinon and the down hole spectra: E and -E of t
        best = []
        for sc in (1, -1):
            e_t = np.linalg.eigvalsh(explicit_hoppings(a, b, sc * c, pattern))
            best.append(np.max(np.abs(np.sort(np.concatenate([e_t, -e_t])) - e_lu)))
        worst = max(worst, min(best))
        signs.append(int(np.argmin(best)))
    print(f"C. spectra of Lu's nematic No. 12 and of A agree to {worst:.1e} (NNN sign map: {set(signs)})")
    assert worst < 1e-10
    return {"max_spectrum_difference": worst}


# ---------------------------------------------------------------------------------------------------------------------
# D. properties
# ---------------------------------------------------------------------------------------------------------------------
def bloch(k1, k2, a, b, c, pattern):
    """ 2 x 2 Bloch Hamiltonian of the 2 column cell (orbital = column parity), k1 = k.a1, k2 = k.a2 """
    Hk = np.zeros((2, 2), dtype=complex)
    for x0 in (0, 1):
        amps = {(1, 0): a, (0, 1): b * nn_sign(x0), (-1, 1): a * nn_sign(x0 - 1)}
        amps.update({dr: c * pattern[dr](x0) for dr in NNN})
        for dr, amp in amps.items():
            x1 = (x0 + dr[0]) % 2
            ph = np.exp(1j * (k1 * dr[0] + k2 * dr[1]))
            Hk[x0, x1] += amp * ph
            Hk[x1, x0] += amp * np.conj(ph)
    return Hk


def part_d(pattern, H_model, lat):
    out = {}
    t_nn = explicit_hoppings(1.0, 1.0, 0.0, pattern)
    t_nnn = explicit_hoppings(0.0, 0.0, 1.0, pattern)
    comm = np.linalg.norm(t_nn @ t_nnn - t_nnn @ t_nn) / np.linalg.norm(t_nnn)
    anti = np.linalg.norm(t_nn @ t_nnn + t_nnn @ t_nn) / np.linalg.norm(t_nnn)
    out["commutator_norm_ratio"] = comm
    out["anticommutator_norm_ratio"] = anti
    print(f"D. ||[t_NN, t_NNN]|| / ||t_NNN|| = {comm:.3f}, ||{{t_NN, t_NNN}}|| / ||t_NNN|| = {anti:.3f}")

    # NN anisotropy alone (circ_hopping) is the other nematic direction: check against the model
    _, _, t_circ = model_hoppings(circ_hopping=1.3)
    assert np.allclose(t_circ.real, explicit_hoppings(1.0, 1.3, 0.0, pattern))

    # analytic Bloch form H(k) = d.sigma (orbital = column parity), checked against bloch()
    def d_vec(k1, k2, a, b, c):
        return np.array([2 * a * np.cos(k1) - 2 * c * np.cos(2 * k2 - k1),
                         -2 * a * np.sin(k2 - k1) - 2 * c * np.sin(k1 + k2),
                         -2 * b * np.cos(k2)])

    pauli = [TAU[1], TAU[2], TAU[3]]
    rng = np.random.default_rng(2)
    for _ in range(50):
        k1, k2 = rng.uniform(0, 2 * np.pi, 2)
        a, b, c = rng.uniform(0.3, 1.5), rng.uniform(0.3, 1.5), rng.uniform(-1, 1)
        Hk = sum(dk * p for dk, p in zip(d_vec(k1, k2, a, b, c), pauli))
        assert np.allclose(Hk, bloch(k1, k2, a, b, c, pattern)), "analytic d(k)"
    out["analytic_bloch_checked"] = True
    # its linearization at the nodes K = (pi/2, +-pi/2): d = V_K q, q = (q.a1, q.a2)
    for K, sgn in (((np.pi / 2, np.pi / 2), 1), ((np.pi / 2, -np.pi / 2), -1)):
        a, b, c = 0.9, 1.2, 0.3
        V = np.array([[-2 * (a + c), 4 * c], [sgn * 2 * (a + c), -sgn * 2 * (a - c)], [0, sgn * 2 * b]])
        q = 1e-6 * np.array([0.6, -0.8])
        assert np.allclose(d_vec(K[0] + q[0], K[1] + q[1], a, b, c), V @ q, rtol=1e-4, atol=1e-11), "cone"
    out["cone_linearization_checked"] = True
    # zeros of d: only the nodes for c != -a, the lines k2 = +-pi/2 at c = -a
    ks = np.linspace(0, 2 * np.pi, 400)
    assert np.allclose([np.linalg.norm(d_vec(k1, np.pi / 2, 1.0, 1.0, -1.0)) for k1 in ks], 0)

    # the filled band changes at first order in c (unlike the NNN pairing of No. 18): angle between d(c) and d(0)
    ks = np.linspace(0, 2 * np.pi, 121)
    for c in (0.05, 0.1, 0.2):
        angles = []
        for k1, k2 in itertools.product(ks, ks):
            d0, dc = d_vec(k1, k2, 1, 1, 0), d_vec(k1, k2, 1, 1, c)
            if np.linalg.norm(d0) > 0.3:
                angles.append(np.arccos(np.clip(d0 @ dc / np.linalg.norm(d0) / np.linalg.norm(dc), -1, 1)))
        out[f"max_angle_d_c_{c}"] = float(np.max(angles))
        print(f"   c = {c}: max angle between d(c) and d(0) away from the nodes {np.max(angles):.3f} rad")
    # also on the torus: the filled projector of t_NN + c t_NNN (antiperiodic in y: no zero modes)
    tw = np.ones(L * L)

    def antiperiodic(tm):
        tm = tm.copy()
        for (x, y) in SITES:
            for (xj, yj) in SITES:
                if abs(yj - y) > 2 and tm[SITE[(x, y)], SITE[(xj, yj)]] != 0:
                    tm[SITE[(x, y)], SITE[(xj, yj)]] *= -1
        return tm

    def filled(tm):
        e, v = np.linalg.eigh(tm)
        assert np.min(np.abs(e)) > 1e-6
        return v[:, e < 0] @ v[:, e < 0].T

    P0 = filled(antiperiodic(t_nn))
    out["torus_projector_change_c_0.1"] = float(np.max(np.abs(filled(antiperiodic(t_nn + 0.1 * t_nnn)) - P0)))
    print(f"   torus (antiperiodic in y): max |P(c = 0.1) - P(0)| = {out['torus_projector_change_c_0.1']:.3f}")

    # band structure: nodes, gap, pockets, on a fine grid of the full zone (k1 in [0, 2 pi) double counts the
    # magnetic zone, harmless)
    ks = np.linspace(0, 2 * np.pi, 241)
    scan = {}
    for c in (0.0, 0.05, 0.1, 0.2, 0.3):
        E = np.array([[np.linalg.eigvalsh(bloch(k1, k2, 1.0, 1.0, c, pattern)) for k2 in ks] for k1 in ks])
        lower_max, upper_min = E[..., 0].max(), E[..., 1].min()
        i_min = np.unravel_index(np.argmin(E[..., 1] - E[..., 0]), E.shape[:2])
        scan[c] = {"lower band max": float(lower_max), "upper band min": float(upper_min),
                   "min direct gap": float((E[..., 1] - E[..., 0]).min()),
                   "node (k1, k2)/pi": [float(ks[i_min[0]] / np.pi), float(ks[i_min[1]] / np.pi)],
                   "E at node": float(E[i_min][0])}
    out["band_scan"] = {str(c): v for c, v in scan.items()}
    for c, v in scan.items():
        print(f"   c = {c}: lower max {v['lower band max']:+.4f}, upper min {v['upper band min']:+.4f}, "
              f"min direct gap {v['min direct gap']:.2e} at {v['node (k1, k2)/pi']}, E there {v['E at node']:+.4f}")

    # nodes: exact zeros of the direct gap with c, refined by minimization
    from scipy.optimize import minimize
    nodes = {}
    for c in (0.0, 0.1, 0.3):
        found = []
        for k0 in ([0.5, 0.5], [0.5, -0.5], [1.5, 0.5], [1.5, -0.5]):
            f = lambda k: float(np.diff(np.linalg.eigvalsh(bloch(np.pi * k[0], np.pi * k[1], 1, 1, c, pattern)))[0])
            res = minimize(f, k0, method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-13, "maxiter": 4000})
            Ek = np.linalg.eigvalsh(bloch(np.pi * res.x[0], np.pi * res.x[1], 1, 1, c, pattern))
            found.append({"k/pi": [float(res.x[0]), float(res.x[1])], "gap": float(res.fun), "E": float(Ek[0])})
        nodes[str(c)] = found
    out["nodes"] = nodes
    for c, fs in nodes.items():
        print(f"   nodes at c = {c}:", [(np.round(f["k/pi"], 4).tolist(), f"{f['gap']:.1e}", round(f["E"], 4))
                                        for f in fs])

    # the implemented nnn_hopping of the model is this pattern (also with circ_hopping)
    _, _, t_model = model_hoppings(circ_hopping=0.8, nnn_hopping=0.3)
    assert np.allclose(t_model.real, explicit_hoppings(1.0, 0.8, 0.3, pattern)) and np.allclose(t_model.imag, 0)
    out["model_nnn_hopping_is_the_pattern"] = True
    print("   MonopoleCondensatePiFluxModel with nnn_hopping = 0.3, circ_hopping = 0.8 is Eq. (1)")
    return out


if __name__ == "__main__":
    a_out, gauges, t, H_model, lat = part_a()
    RESULTS["A"] = a_out
    pattern = nnn_pattern_from(a_out["nnn_pattern_even_odd_columns"])
    b_out, nem12 = part_b()
    RESULTS["B"] = b_out
    RESULTS["C"] = part_c(pattern)
    RESULTS["D"] = part_d(pattern, H_model, lat)
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(RESULTS, f, indent=1)
