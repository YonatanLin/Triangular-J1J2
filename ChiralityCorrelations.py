"""
Correlations <chi_r chi_t> of the scalar chirality chi = S_i . (S_j x S_k) of the elementary triangles of an iMPS.

chi = -(i / 2) X with X = sum_abc eps_abc O^a_i O^b_j O^c_k, O = (Sm, Sp, Sz), so <chi chi'> = -<X X'> / 4 and the calculation of
<X X'> is real for a real iMPS. An environment is everything on one side of a bond, contracted. Environments can be added
once all that is still to be contracted is the same for them: a triangle has at most 3 of them, for the operator it has
placed after its first site, and for the operator that is missing after its second site, and a single one after the third.
    Triangles one after the other in the MPS order: the environment of the first (left) is taken to the right site by site,
        and closed with the environment of the second one from its right (the same in all unit cells).
    Triangles with overlapping ranges of sites: both are placed in the same sweep, with at most 3 x 3 environments. On a
        common site the product of the two operators acts.
"""
import time

import numpy as np
import tenpy.linalg.np_conserved as npc

from WaveFunctionProperties import triangular_plaquettes


OPERATORS = ("Sm", "Sp", "Sz")
LEVI_CIVITA = {(0, 1, 2): 1, (1, 2, 0): 1, (2, 0, 1): 1, (0, 2, 1): -1, (2, 1, 0): -1, (1, 0, 2): -1}
# (first operator, second operator) of X in the MPS order: (the missing third one, sign)
MISSING = {(a, b): (c, sign) for (a, b, c), sign in LEVI_CIVITA.items()}
START, DONE = "start", "done"  # states of a triangle without operators, and with all three of them


class _Triangle:
    """A triangle by its MPS sites in increasing order, the first one in the first unit cell. sign: of the permutation, X of
    the anticlockwise triangle is sign times that of the sorted sites."""

    def __init__(self, sites, L):
        order = np.argsort(sites)
        self.sites = tuple(int(sites[i]) for i in order)
        assert len(set(self.sites)) == 3, f"the corners {sites} of a triangle are not three different sites"
        self.cell_shift = self.sites[0] // L  # of the plaquette, e.g. on helical cylinders
        self.sites = tuple(s - self.cell_shift * L for s in self.sites)
        self.sign = LEVI_CIVITA[tuple(int(i) for i in order)]


def _add(envs, key, env):
    envs[key] = env if key not in envs else envs[key] + env


def _apply(op, theta):
    return theta if op is None else npc.tensordot(op, theta, axes=["p*", "p"])


class _Environments:
    """The contractions of the right canonical iMPS psi. n_steps counts those of the bond dimension cubed, in units of a
    site of the transfer matrix (two of them)."""

    def __init__(self, psi):
        self.psi = psi
        self.n_steps = 0.0
        self.ops = [[site.get_op(name) for name in OPERATORS] for site in psi.sites]
        self.products = [[[npc.tensordot(op_1, op_2, axes=["p*", "p"]) for op_2 in ops] for op_1 in ops] for ops in self.ops]

    def op(self, n, a, b=None):
        """The operator O^a O^b of site n, None if it is the identity"""
        n %= self.psi.L
        if a is None or b is None:
            return None if a is b else self.ops[n][b if a is None else a]
        return self.products[n][a][b]

    def B(self, n):
        return self.psi.get_B(n, form="B")

    def left_boundary(self, n):
        """Everything left of site n: the squared Schmidt values, legs vR*, vR"""
        return npc.diag(np.asarray(self.psi.get_SL(n)) ** 2, self.B(n).get_leg("vL"), labels=["vR*", "vR"])

    def ket(self, env, n):
        self.n_steps += 0.5
        return npc.tensordot(env, self.B(n), axes=["vR", "vL"])  # vR*, p, vR

    def bra(self, theta, n):
        self.n_steps += 0.5
        return npc.tensordot(self.B(n).conj(), theta, axes=[["vL*", "p*"], ["vR*", "p"]])  # vR*, vR

    def close(self, theta, n):
        """The expectation value, if site n is the last one with an operator: the rest is the identity."""
        return npc.inner(self.B(n).conj(), theta, axes=[["vL*", "p*", "vR*"], ["vR*", "p", "vR"]])

    def right(self, triangle):
        """X of the triangle and everything right of it, on the bond left of its first site: legs vL, vL*"""
        first, second, third = triangle.sites
        envs = {START: None}
        for n in range(third, first - 1, -1):
            B, ops, thetas = self.B(n), self.ops[n % self.psi.L], {}
            for state, env in envs.items():
                if env is None:
                    theta = B.replace_label("vR", "vL*")
                else:
                    theta = npc.tensordot(B, env, axes=["vR", "vL"])  # vL, p, vL*
                    self.n_steps += 0.5
                if n == third:
                    for c in range(3):
                        _add(thetas, ("last", c), _apply(ops[c], theta))
                elif n == second:
                    for (a, b, c), sign in LEVI_CIVITA.items():
                        if c == state[1]:
                            _add(thetas, ("missing", a), sign * _apply(ops[b], theta))
                elif n == first:
                    _add(thetas, DONE, _apply(ops[state[1]], theta))
                else:
                    thetas[state] = theta
            envs = {}
            for state, theta in thetas.items():
                envs[state] = npc.tensordot(theta, B.conj(), axes=[["p", "vL*"], ["p*", "vR*"]])
                self.n_steps += 0.5
        return envs[DONE]


def _ReferenceSteps(state, sites, n):
    """What the reference triangle does on site n: [(operator index or None, sign, new state)]"""
    if n == sites[0]:
        return [(a, 1, ("first", a)) for a in range(3)]
    if n == sites[1]:
        return [(b, sign, ("missing", c)) for (a, b), (c, sign) in MISSING.items() if a == state[1]]
    if n == sites[2]:
        return [(state[1], 1, DONE)]
    return [(None, 1, state)]


def _TargetSteps(state, targets, n):
    """
    The same for targets, triples of sites, with the same first site. They share environments as long as their operators
    are the same: state is START, (first site, operator), (first site, second site, missing operator) or
    the sites of a finished target.
    """
    steps = []
    if state == START:  # n is their first site
        steps += [(a, 1, (n, ("first", a))) for a in range(3)]
    elif len(state) == 2:
        first, (_, a) = state
        if any(t[0] == first and t[1] == n for t in targets):
            steps += [(b, sign, (first, n, ("missing", c))) for (a_, b), (c, sign) in MISSING.items() if a_ == a]
        if any(t[0] == first and t[1] > n for t in targets):
            steps.append((None, 1, state))
    elif not isinstance(state[2], int):
        first, second, (_, c) = state
        if (first, second, n) in targets:
            steps.append((c, 1, (first, second, n)))
        if any(t[:2] == (first, second) and t[2] > n for t in targets):
            steps.append((None, 1, state))
    else:
        steps.append((None, 1, state))
    return steps


def _is_finished(target_state):
    return len(target_state) == 3 and isinstance(target_state[2], int) and target_state != START


def ChiralityCorrelations(psi, lattice, n_cells, verbose=True):
    """
    The correlations of the chirality of the elementary triangles of the first unit cell of the right canonical iMPS psi
    with those of the unit cells 0 ... n_cells - 1, using only the translation by the unit cell. Returns
        triangles: list of dicts as of triangular_plaquettes(lattice), 'sites' anticlockwise
        chirality[r]: <chi_r>
        correlations[r, t, m]: Re <chi_r chi_t'>, t' the triangle t moved by m unit cells. Disconnected: without subtracting
            <chi_r> <chi_t>. (The imaginary part, half of the commutator, is nonzero only if they have common sites.)
    correlations[r, t, -m] is correlations[t, r, m].
    The cost of the 24 triangles of YC6 is that of 14000 transfer matrix steps for 2 unit cells, mostly for the triangles that
    overlap in the MPS order, and of 300 for each further one. The spin correlations take 300 per unit cell.
    """
    assert psi.bc == "infinite", "for an infinite MPS only"
    assert lattice.N_sites == psi.L, f"the lattice has {lattice.N_sites} sites, the MPS {psi.L}"
    L = psi.L
    plaquettes = triangular_plaquettes(lattice)
    triangles = [_Triangle(p["sites"], L) for p in plaquettes]
    assert all(t.cell_shift == 0 for t in triangles), "a triangle that starts out of its unit cell"
    n_triangles = len(triangles)
    envs = _Environments(psi)
    start_time = time.time()

    def progress(text):
        if verbose:  # flush: to follow the run in the output file of the job
            print(f"[{time.time() - start_time:.0f} s, {envs.n_steps:.0f} transfer matrix steps] {text}", flush=True)

    progress(f"chirality correlations of {n_triangles} triangles with {n_cells} unit cells, chi {max(psi.chi)}")
    rights = []
    for i, t in enumerate(triangles):
        rights.append(envs.right(t))
        progress(f"right environment {i + 1} / {n_triangles}")
    starting_at = [[i for i, t in enumerate(triangles) if t.sites[0] == n] for n in range(L)]
    XX = np.full((n_triangles, n_triangles, n_cells), np.nan)
    X = np.array([npc.inner(envs.left_boundary(t.sites[0]), R, axes=[["vR", "vR*"], ["vL", "vL*"]])
                  for t, R in zip(triangles, rights)])

    for r, reference in enumerate(triangles):
        first, _, last = reference.sites
        # the reference alone, on the bonds left of its sites, and then to the right to the separate triangles
        states, on_bond = {START: envs.left_boundary(first)}, {}
        for n in range(first, n_cells * L):
            if n <= last:
                on_bond[n] = states
            else:
                for t in starting_at[n % L]:
                    XX[r, t, n // L] = np.real(npc.inner(states[DONE], rights[t], axes=[["vR", "vR*"], ["vL", "vL*"]]))
                if n % L == L - 1:
                    progress(f"triangle {r + 1} / {n_triangles}: separate triangles up to unit cell {n // L + 1} / {n_cells}")
                if n == n_cells * L - 1:
                    break
            thetas = {}
            for state, env in states.items():
                theta = envs.ket(env, n)
                for a, sign, new_state in _ReferenceSteps(state, reference.sites, n):
                    _add(thetas, new_state, sign * _apply(envs.op(n, a), theta))
            states = {state: envs.bra(theta, n) for state, theta in thetas.items()}
        # with the triangles that overlap with it, together for those of the same first site: they share environments
        for start in range(first, min(last + 1, n_cells * L)):
            targets = {}  # sites: [(triangle, unit cell)]
            for t in starting_at[start % L]:
                if start > first or t >= r:
                    m = start // L
                    targets.setdefault(tuple(s + m * L for s in triangles[t].sites), []).append((t, m))
            states = {(state, START): env for state, env in on_bond[start].items()} if targets else {}
            n = start
            while states:
                thetas = {}
                for reference_state, target_state in list(states):
                    theta = envs.ket(states.pop((reference_state, target_state)), n)
                    for a, sign_a, new_reference in _ReferenceSteps(reference_state, reference.sites, n):
                        for b, sign_b, new_target in _TargetSteps(target_state, targets, n):
                            _add(thetas, (new_reference, new_target), sign_a * sign_b * _apply(envs.op(n, a, b), theta))
                for reference_state, target_state in list(thetas):
                    theta = thetas.pop((reference_state, target_state))
                    if reference_state == DONE and _is_finished(target_state):
                        for t, m in targets[target_state]:
                            XX[r, t, m] = np.real(envs.close(theta, n))
                    else:
                        states[(reference_state, target_state)] = envs.bra(theta, n)
                n += 1
            progress(f"triangle {r + 1} / {n_triangles}: overlapping triangles from site {start - first + 1} / {last - first + 1}")

    signs = np.array([t.sign for t in triangles])
    missing = np.isnan(XX[:, :, 0])  # calculated with the other triangle as the reference
    XX[:, :, 0] = np.where(missing, XX[:, :, 0].T, XX[:, :, 0])
    assert not np.any(np.isnan(XX)), "a pair of triangles was not calculated"
    return plaquettes, 0.5 * signs * np.imag(X), -0.25 * signs[:, None, None] * signs[None, :, None] * XX


def ChiralityCorrelationsVsDistance(plaquettes, chirality, correlations, lattice):
    """
    The correlations of ChiralityCorrelations by the distance along the cylinder. Returns two arrays:
        pairs, a row per pair (PAIRS_COLUMNS): reference r, target t, its unit cell m, whether they are up triangles, distance
            of the centers along the cylinder in columns and around it in sites (not wrapped), correlation, and its
            connected part, minus <chi_r> <chi_t>;
        by_distance, a row per distance in columns (DISTANCE_COLUMNS), an integer for triangles of the same orientation and
            +-1/3 off it for opposite ones: averages over all pairs of this distance of the correlation and of its connected
            part, the largest |connected part|, and the sum of the connected part over all triangles up to this distance
            in both directions, averaged over the reference. Only distances for which all the pairs were calculated.
    """
    n_triangles, _, n_cells = correlations.shape
    basis = np.asarray(lattice.basis, dtype=float)
    centers = np.array([p["center"] for p in plaquettes])
    is_up = np.array([p["orientation"] == "up" for p in plaquettes])
    cells = np.arange(-(n_cells - 1), n_cells)
    all_correlations = np.concatenate([correlations[:, :, :0:-1].transpose(1, 0, 2), correlations], axis=2)
    connected = all_correlations - (chirality[:, None] * chirality[None, :])[:, :, None]
    displacement = (centers[None, :, None, :] - centers[:, None, None, :]
                    + cells[None, None, :, None] * lattice.Ls[0] * basis[0])
    columns, ring = np.moveaxis(displacement @ np.linalg.inv(basis), -1, 0)

    r, t, m = np.meshgrid(np.arange(n_triangles), np.arange(n_triangles), cells, indexing="ij")
    pairs = np.column_stack([a[m >= 0] for a in (r, t, m, is_up[r], is_up[t], columns, ring, all_correlations, connected)])

    thirds = np.rint(3 * np.abs(columns)).astype(int)
    by_distance, total = [], 0.0
    for d in range(3 * (n_cells - 1) * lattice.Ls[0] + 1):
        at_d = thirds == d
        if not np.any(at_d):
            continue
        total += np.sum(connected[at_d]) / n_triangles
        by_distance.append([d / 3, np.mean(all_correlations[at_d]), np.mean(connected[at_d]),
                            np.max(np.abs(connected[at_d])), total])
    return pairs, np.array(by_distance).reshape(-1, len(DISTANCE_COLUMNS))


PAIRS_COLUMNS = ("reference", "target", "cell", "is_up_reference", "is_up_target", "distance_columns", "distance_ring",
                 "correlation", "connected")
DISTANCE_COLUMNS = ("distance_columns", "correlation", "connected", "max_abs_connected", "cumulative_connected")
