"""
    Nematic NNN hopping, and the pairings of the nematic Z2 descendants, of the Dirac pi flux ansatz on the YC cylinder,
    from the projective symmetry group (PSG).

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

    E. The real singlet pairings of the nematic Z2 descendants No. 10, 18 and 20 in the gauge of A, with the spectra of
       Lu's states; the NN pairing of No. 18 (nn_pairing of the model, AddNNPairing), its spectrum and its nodes.
    F. No. 10 with NN amplitudes: the pairing on e1 and e2 - e1 is a gauge choice, so the state has two parameters, the
       size b and the angle theta of the e2 link; its fluxes, its spectrum, its nodes and the U(1) point theta = 90.

    Run from Code/: python PSG/nematic_psg.py (~12 minutes, most of it B), or python PSG/nematic_psg.py pairings for A, E
    and F only (~20 s), which updates only their part of PSG/results.json. Writes PSG/results.json, read by PSG/nematic_nnn_hopping.tex.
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


# ---------------------------------------------------------------------------------------------------------------------
# E. the pairings of the nematic Z2 descendants (No. 10, 18, 20), in the gauge of A
# ---------------------------------------------------------------------------------------------------------------------
# signs (lam_sigma_c, lam_I) of Delta_{g i, g j} = lam_g s^g_i s^g_j Delta_ij, with s^g of the hoppings (lam_T = 1);
# the nematic state of Lu each one is
PAIRING_CLASSES = {(-1, -1): 10, (1, -1): 18, (1, 1): 20, (-1, 1): None}


def symmetric_pairings(gauges, lam_sigma, lam_I, dirs):
    lam = {"T1": 1, "T2": 1, "sigma_c": lam_sigma, "I": lam_I}
    return symmetric_real_hoppings({g: (gauges[g][0], lam[g]) for g in NEMATIC}, NEMATIC, dirs)


def column_parity_pattern(bonds, vec, dirs):
    """ {dr: (value on the bonds from even, odd columns)} of the bond vector vec """
    amp = {}
    for n, (i, j) in enumerate(bonds):
        (x, y), sj = SITES[i], SITES[j]
        dr = next(d for d in dirs if wrap((x + d[0], y + d[1])) == sj)
        amp.setdefault((dr, x % 2), set()).add(round(float(vec[n]), 10) + 0.0)
    assert all(len(v) == 1 for v in amp.values()), "the pattern depends on more than the column parity"
    return {dr: (next(iter(amp[(dr, 0)])), next(iter(amp[(dr, 1)]))) for dr in dirs}


def torus_matrix(pattern):
    """ real symmetric matrix with the amplitude pattern[dr] = (even column, odd column) on the bonds i -> i + dr """
    m = np.zeros((L * L, L * L))
    for (x, y) in SITES:
        for dr, amps in pattern.items():
            i, j = SITE[(x, y)], SITE[wrap((x + dr[0], y + dr[1]))]
            m[i, j] += amps[x % 2]
            m[j, i] += amps[x % 2]
    return m


# the pairings of No. 18: the NN one (opposite ratios to the hoppings 1 and nn_sign(x - 1) on e1 and e2 - e1) and the
# two NNN ones (the pair e1 + e2, 2 e2 - e1, and e2 - 2 e1)
PAIRING_18 = {"NN": {(1, 0): (1, 1), (-1, 1): (-nn_sign(-1), -nn_sign(0))},
              "NNN pair": {(1, 1): (1, -1), (-1, 2): (1, 1)},
              "NNN special": {(-2, 1): (1, -1)}}


def lu_nematic_H(label, refs):
    """ Lu's nematic state number label with the amplitudes refs = {bond: 2x2 matrix}, spread by the nematic PSG """
    eta, gs, gc = LU_TABLE[label][:3]
    G = lu_gauge(eta, gs, gc, True)
    H = np.zeros((2 * L * L, 2 * L * L), dtype=complex)
    for r_ref, u_ref in refs.items():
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
            H[2 * SITE[r]:2 * SITE[r] + 2, 2 * SITE[l]:2 * SITE[l] + 2] += u
    assert np.allclose(H, H.conj().T)
    return H


def nambu(t, D):
    """ H of (f_up, f_down^dag): the hopping t and the singlet pairing D, both real symmetric """
    return np.block([[t, D], [D, -t]])


def e18_squared(k1, k2, b, r):
    """ the two E^2 of No. 18 with NN amplitudes only: a = 1, e2 hopping b, NN pairing r """
    dx, dy, dz = 2 * np.cos(k1), -2 * np.sin(k2 - k1), -2 * b * np.cos(k2)
    rho2 = dx ** 2 + dy ** 2
    root = 2 * r * np.sqrt(dz ** 2 * rho2 + 4 * dx ** 2 * dy ** 2)
    return np.stack([dz ** 2 + (1 + r ** 2) * rho2 - root, dz ** 2 + (1 + r ** 2) * rho2 + root], axis=-1)


def model_nambu(**params):
    """ H of MonopoleCondensatePiFluxModel on the torus in the basis (up spinons, down holes), site order SITES """
    spec = TriangularGutzwillerSpec("YC", model_type_dirac)
    lat = spec.fermion_lattice(FermionSite("N"), L, L, True, "finite", bc=("periodic", "periodic"))
    model = MonopoleCondensatePiFluxModel(dict(spec.mean_field_params(0, 0, True), lattice=lat, **params))
    H = CreateHamiltonianMatrixFromCouplingsList(model, lat.N_sites, dtype=np.complex128)
    order = np.array([lat.lat2mps_idx((x, y, u)) for u in (0, 1) for x, y in SITES])
    return H[np.ix_(order, order)]


def part_e(gauges, pattern):
    out = {}
    dims = {}
    for (ls, li), label in PAIRING_CLASSES.items():
        dims[(ls, li)] = [int(symmetric_pairings(gauges, ls, li, d)[1].shape[0]) for d in ([(0, 0)], NN, NNN)]
        print(f"E. (lam_sigma, lam_I) = ({ls:+d}, {li:+d}), No. {label}: free real pairings on-site, NN, NNN "
              f"{dims[(ls, li)]}")
    out["pairing_dims_onsite_NN_NNN"] = {f"{k}": v for k, v in dims.items()}

    # No. 18: the explicit patterns span its solutions
    bonds, null = symmetric_pairings(gauges, 1, -1, NN)
    assert null.shape[0] == 1
    nn = column_parity_pattern(bonds, null[0] / null[0][bonds.index((SITE[(0, 0)], SITE[(1, 0)]))], NN)
    print("   No. 18 NN pairing (even, odd column):", nn)
    assert nn == {(0, 1): (0, 0), **PAIRING_18["NN"]}
    out["nn_pairing_18_even_odd_columns"] = {f"{d}": v for d, v in nn.items()}
    bonds, null = symmetric_pairings(gauges, 1, -1, NNN)
    assert null.shape[0] == 2
    index = {b: n for n, b in enumerate(bonds)}
    for name in ("NNN pair", "NNN special"):
        w = np.zeros(len(bonds))
        for (x, y) in SITES:
            for dr, amps in PAIRING_18[name].items():
                w[index[(SITE[(x, y)], SITE[wrap((x + dr[0], y + dr[1]))])]] = amps[x % 2]
        assert np.allclose(null.T @ (null @ w), w), name
    # the NNN pairing nnn_pairing of the code (symmetric No. 18) is the sum of the two
    from Gutzwiller import PI_FLUX_NNN_PAIRING_SIGNS
    both = {**PAIRING_18["NNN pair"], **PAIRING_18["NNN special"]}
    assert {d: tuple(int(PI_FLUX_NNN_PAIRING_SIGNS[d](np.array(x))) for x in (0, 1)) for d in NNN} == both
    for lam6 in (1, -1):
        g6 = {g: (gauges[g][0], {"sigma_c": 1, "I": -1, "C6": lam6}.get(g, 1)) for g in gauges}
        n6 = [int(symmetric_real_hoppings(g6, NEMATIC + ["C6"], d)[1].shape[0]) for d in (NN, NNN)]
        print(f"   No. 18 with C6, lam_C6 = {lam6:+d}: free NN, NNN pairings {n6}")
        out[f"with_C6_{lam6:+d}"] = n6

    # spectra of Lu's nematic states: hoppings tau1, pairings tau3
    t1, t3 = TAU[1], TAU[3]
    rng = np.random.default_rng(3)
    worst, signs = 0.0, []
    for _ in range(4):
        a, b = rng.uniform(0.5, 1.5, 2)
        r, c, p, q = rng.uniform(-0.8, 0.8, 4)
        e_lu = np.linalg.eigvalsh(lu_nematic_H(18, {(1, 0): a * t1 + r * t3, (1, 1): b * t1, (2, 1): c * t1 + p * t3,
                                                    (1, -1): q * t3}))
        res = {}
        for sg in itertools.product((1, -1), repeat=3):   # relative signs of the amplitudes in the two gauges
            D = sum(x * torus_matrix(PAIRING_18[n]) for x, n in
                    ((r, "NN"), (sg[1] * p, "NNN pair"), (sg[2] * q, "NNN special")))
            H = nambu(explicit_hoppings(a, b, sg[0] * c, pattern), D)
            res[sg] = np.max(np.abs(np.linalg.eigvalsh(H) - e_lu))
        signs.append({k for k, x in res.items() if x < 1e-10})
        worst = max(worst, min(res.values()))
    common = set.intersection(*signs)
    print(f"   spectra of Lu's nematic No. 18 (all 6 amplitudes) and of ours agree to {worst:.1e}, relative signs of "
          f"(c, NNN pair, NNN special): {common}")
    assert worst < 1e-10 and common
    out["max_spectrum_difference_18"] = float(worst)
    # No. 10 (NN pairing with the signs of the hoppings) and No. 20 (uniform on-site)
    a, b, r = 0.9, 1.1, 0.6
    t = explicit_hoppings(a, b, 0.0, pattern)
    d10 = np.max(np.abs(np.linalg.eigvalsh(nambu(t, explicit_hoppings(r, 0.0, 0.0, pattern)))
                        - np.linalg.eigvalsh(lu_nematic_H(10, {(1, 0): a * t1 + r * t3, (1, 1): b * t1}))))
    H20 = lu_nematic_H(20, {(1, 0): a * t1, (1, 1): b * t1}) + r * np.kron(np.eye(L * L), t3)
    d20 = np.max(np.abs(np.linalg.eigvalsh(nambu(t, r * np.eye(L * L))) - np.linalg.eigvalsh(H20)))
    print(f"   the same for No. 10 (NN) and No. 20 (on-site): {d10:.1e}, {d20:.1e}")
    assert max(d10, d20) < 1e-10

    # flux of the rhombus e1, e2 - e1: tr W / 2 of its link matrices
    for r in (0.0, 0.5, 1.0, 1.5):
        t, D = explicit_hoppings(1.0, 1.0, 0.0, pattern), r * torus_matrix(PAIRING_18["NN"])
        for x0 in (2, 3):
            path = [SITE[q] for q in ((x0, 1), (x0 + 1, 1), (x0, 2), (x0 - 1, 2), (x0, 1))]
            W = np.eye(2)
            for i, j in zip(path, path[1:]):
                W = W @ (t[i, j] * TAU[3] + D[i, j] * TAU[1]) / np.hypot(t[i, j], D[i, j])
            assert np.isclose(np.trace(W).real / 2, -np.cos(4 * np.arctan(r)))
    print("   rhombus: tr W / 2 = -cos(4 arctan r)")

    # the closed form E(k) against the torus spectrum, and its zeros
    n = 2 * np.pi * np.arange(L) / L
    k1, k2 = np.meshgrid(n[:L // 2], n)
    for b, r in ((1.0, 0.4), (0.8, 1.3), (1.0, 1.0)):
        E = np.sqrt(np.clip(e18_squared(k1, k2, b, r).ravel(), 0, None))
        H = nambu(explicit_hoppings(1.0, b, 0.0, pattern), r * torus_matrix(PAIRING_18["NN"]))
        assert np.allclose(np.sort(np.concatenate([E, -E])), np.linalg.eigvalsh(H), atol=1e-7), "closed form"
    k = np.linspace(0, 2 * np.pi, 101)
    assert np.max(np.abs(e18_squared(k, np.pi / 2 + 0 * k, 0.8, 1.0)[..., 0])) < 1e-12       # r = 1: zero lines
    zeros = {}
    K1, K2 = np.meshgrid(np.linspace(0, 2 * np.pi, 721), np.linspace(0, 2 * np.pi, 721))
    for b, r in ((1.0, 0.9), (1.0, 1.2), (1.0, 1.5), (1.0, 1.8), (0.77, 1.2)):
        ratio = (r ** 2 - 1) / (2 * b ** 2)
        extra = 0 < ratio < 1
        nodes = [(np.pi / 2 + np.pi * i, np.pi / 2 + np.pi * j) for i in range(-1, 3) for j in range(-1, 3)]
        kk = None
        if extra:   # on 2 k1 - k2 = +-pi/2, sin^2 k1 = (r^2 - 1) / (2 b^2)
            kk = float(np.arcsin(np.sqrt(ratio)))
            for sg in (1, -1):
                assert abs(e18_squared(kk, 2 * kk + sg * np.pi / 2, b, r)[0]) < 1e-12
            nodes += [(s1 * kk + np.pi * m, 2 * s1 * kk + np.pi / 2 + np.pi * j) for s1 in (1, -1)
                      for m in range(-1, 4) for j in range(-3, 6)]
        # no other zeros: away from the nodes |E| is bounded by the distance
        E = np.sqrt(np.clip(e18_squared(K1, K2, b, r)[..., 0], 0, None))
        dist = np.min([np.hypot(K1 - x, K2 - y) for x, y in nodes], axis=0)
        slope = float(np.min(E[dist > 0.02] / np.minimum(dist, 0.3)[dist > 0.02]))
        zeros[f"b={b}, r={r}"] = {"extra nodes": bool(extra), "k1/pi": kk / np.pi if extra else None,
                                  "min E/distance": slope}
        print(f"   b = {b}, r = {r}: extra nodes {extra}, min |E| / distance to the nodes {slope:.3f}")
        assert slope > 0.02
    out["nodes_18"] = zeros

    # the model's nn_pairing
    H_model = model_nambu(circ_hopping=0.8, nn_pairing=0.6, nnn_pairing=0.2)
    D = 0.6 * torus_matrix(PAIRING_18["NN"]) + 0.2 * torus_matrix(both)
    assert np.allclose(H_model, nambu(explicit_hoppings(1.0, 0.8, 0.0, pattern), D))
    print("   MonopoleCondensatePiFluxModel with nn_pairing = 0.6 (circ_hopping 0.8, nnn_pairing 0.2) is this pattern")
    out["model_nn_pairing_is_the_pattern"] = True
    return out


def e10_squared(k1, k2, b, theta):
    """ the two E^2 of No. 10 with NN amplitudes only: a = 1, e2 hopping b cos(theta) and e2 pairing b sin(theta) """
    rho, dz = np.hypot(2 * np.cos(k1), 2 * np.sin(k2 - k1)), np.abs(2 * b * np.cos(k2))
    return np.stack([rho ** 2 + dz ** 2 + s * 2 * np.sin(theta) * rho * dz for s in (-1, 1)], axis=-1)


def part_f(gauges, pattern):
    out = {}
    # the NN pairings are the two hopping patterns of A
    bonds, null = symmetric_pairings(gauges, -1, -1, NN)
    assert null.shape[0] == 2
    for a, b in ((1, 0), (0, 1)):
        t = explicit_hoppings(a, b, 0.0, pattern)
        w = np.array([t[i, j] for i, j in bonds])
        assert np.allclose(null.T @ (null @ w), w)
    # with C6 there is one ratio for all bonds (removed by a rotation) or none
    for lam6 in (1, -1):
        g6 = {g: (gauges[g][0], {"sigma_c": -1, "I": -1, "C6": lam6}.get(g, 1)) for g in gauges}
        n6 = int(symmetric_real_hoppings(g6, NEMATIC + ["C6"], NN)[1].shape[0])
        print(f"F. No. 10 with C6, lam_C6 = {lam6:+d}: free NN pairings {n6}")
        assert n6 == (1 if lam6 == -1 else 0)
        out[f"with_C6_{lam6:+d}"] = n6

    def H10(b, theta, phi=0.0):   # e1, e2 - e1 links at the angle phi, e2 link at phi + theta
        return nambu(explicit_hoppings(np.cos(phi), b * np.cos(phi + theta), 0.0, pattern),
                     explicit_hoppings(np.sin(phi), b * np.sin(phi + theta), 0.0, pattern))

    # a global rotation about tau2, theta -> -theta and theta -> pi - theta do not change the spectrum; neither does
    # writing it as a pairing r on e1, e2 - e1 and an e2 hopping b0: b = b0 / sqrt(1 + r^2), tan(theta) = r
    n = 2 * np.pi * np.arange(L) / L
    k1, k2 = np.meshgrid(n[:L // 2], n)
    worst = 0.0
    for b, th in ((1.0, 0.5), (0.7, 1.2), (1.6, np.pi / 2)):
        e = np.linalg.eigvalsh(H10(b, th))
        E = np.sqrt(np.clip(e10_squared(k1, k2, b, th).ravel(), 0, None))
        for other in (np.sort(np.concatenate([E, -E])), *(np.linalg.eigvalsh(H) for H in
                                                          (H10(b, th, 0.8), H10(b, -th), H10(b, np.pi - th)))):
            worst = max(worst, float(np.max(np.abs(e - other))))
    b0, r = 0.9, 0.6
    H = nambu(explicit_hoppings(1.0, b0, 0.0, pattern), explicit_hoppings(r, 0.0, 0.0, pattern)) / np.hypot(1, r)
    worst = max(worst, float(np.max(np.abs(np.linalg.eigvalsh(H)
                                           - np.linalg.eigvalsh(H10(b0 / np.hypot(1, r), np.arctan(r)))))))
    print(f"   closed form, global rotations, signs of the amplitudes, pairing moved to e1 and e2 - e1: {worst:.1e}")
    assert worst < 1e-7
    out["max_spectrum_difference"] = worst

    # fluxes: tr W / 2 of the three rhombi, and the commutators of the three orders of a triangle's bonds
    def loop(H, sites):
        path = [SITE[q] for q in sites]
        W = np.eye(2)
        for i, j in zip(path, path[1:]):
            u = H[np.ix_((i, i + L * L), (j, j + L * L))]
            W = W @ u / np.sqrt(abs(np.linalg.det(u)))
        return W

    for th in np.radians((0, 30, 60, 90)):
        H = H10(1.0, th)
        for x in (2, 3):
            for u, v, expected in (((1, 0), (-1, 1), -1.0), ((1, 0), (0, 1), -np.cos(2 * th)),
                                   ((0, 1), (-1, 1), -np.cos(2 * th))):
                W = loop(H, [(x, 2), (x + u[0], 2 + u[1]), (x + u[0] + v[0], 2 + u[1] + v[1]), (x + v[0], 2 + v[1]),
                             (x, 2)])
                assert np.isclose(np.trace(W) / 2, expected)
            tri = [loop(H, q) for q in (((x, 2), (x + 1, 2), (x, 3), (x, 2)), ((x, 2), (x, 3), (x - 1, 3), (x, 2)),
                                        ((x, 2), (x - 1, 3), (x - 1, 2), (x, 2)))]
            comm = max(np.max(np.abs(X @ Y - Y @ X)) for X, Y in itertools.combinations(tri, 2))
            assert all(abs(np.trace(X)) < 1e-12 for X in tri)
            assert (comm < 1e-12) == (np.isclose(np.sin(2 * th), 0, atol=1e-12))
    print("   tr W / 2 of the rhombi: -1 for e1, e2 - e1 and -cos(2 theta) for the two with e2; triangles: tr W = 0, "
          "they commute only at theta = 0 and 90")

    # theta = 90: gauge equivalent to the hoppings 1 on e1, b on e2 and (-1)^x on e2 - e1
    b = 1.3
    t = torus_matrix({(1, 0): (1, 1), (0, 1): (b, b), (-1, 1): (1, -1)})
    e = np.linalg.eigvalsh(t)
    d = float(np.max(np.abs(np.linalg.eigvalsh(H10(b, np.pi / 2)) - np.sort(np.concatenate([e, -e])))))
    print(f"   theta = 90 against the hopping state (U(1)): {d:.1e}")
    assert d < 1e-10
    out["theta_90_is_a_hopping_state"] = d

    # zeros: the Dirac nodes only for theta < 90; at 90 also the lines rho = |dz|, from b = 1 / sqrt(2)
    K1, K2 = np.meshgrid(np.linspace(0, 2 * np.pi, 721), np.linspace(0, 2 * np.pi, 721))
    dist = np.min([np.hypot(K1 - np.pi / 2 - np.pi * i, K2 - np.pi / 2 - np.pi * j)
                   for i in range(-1, 3) for j in range(-1, 3)], axis=0)
    mask = dist > 0.02
    out["nodes_10"] = {}
    for b, deg in ((1.0, 60), (1.3, 80), (0.69, 90), (0.72, 90), (1.0, 90)):
        E = np.sqrt(np.clip(e10_squared(K1, K2, b, np.radians(deg))[..., 0], 0, None))
        slope = float(np.min(E[mask] / np.minimum(dist, 0.3)[mask]))
        rho, dz = np.hypot(2 * np.cos(K1), 2 * np.sin(K2 - K1)), np.abs(2 * b * np.cos(K2))
        lines = bool(np.any((rho < dz)[mask]))
        print(f"   b = {b}, theta = {deg}: min |E| / distance to the Dirac nodes {slope:.3f}, rho < |dz| somewhere: "
              f"{lines}")
        assert slope > 0.01 or (deg == 90 and lines)
        assert lines == (b > 1 / np.sqrt(2))
        out["nodes_10"][f"b={b}, theta={deg}"] = {"min E/distance": slope, "rho < |dz| somewhere": lines}
    return out


if __name__ == "__main__":
    results_file = os.path.join(HERE, "results.json")
    pairings_only = sys.argv[1:] == ["pairings"]
    if pairings_only:
        with open(results_file) as f:
            RESULTS = json.load(f)
    a_out, gauges, t, H_model, lat = part_a()
    RESULTS["A"] = a_out
    pattern = nnn_pattern_from(a_out["nnn_pattern_even_odd_columns"])
    if not pairings_only:
        b_out, nem12 = part_b()
        RESULTS["B"] = b_out
        RESULTS["C"] = part_c(pattern)
        RESULTS["D"] = part_d(pattern, H_model, lat)
    RESULTS["E"] = part_e(gauges, pattern)
    RESULTS["F"] = part_f(gauges, pattern)
    with open(results_file, "w") as f:
        json.dump(RESULTS, f, indent=1)
