"""Factorized Gutzwiller projection of a U(1) (hopping-only) parton state.

Conventions (see NOTES.md for the derivation and the empirical checks)
---------------------------------------------------------------------
* Sites are labelled 0..L-1 in MPS order (e.g. the snake ordering of a cylinder).
* Sector correlation matrix: ``C_ij = <c_j^dag c_i> = (Phi Phi^dag)_ij``, with ``Phi`` the
  L x N matrix of the N lowest eigenvectors of the hopping matrix ``t`` (TeMFpy's convention).
* Sector amplitudes ``psi_sigma(x) = det Phi_sigma[x, :]`` for ascending occupied sites x,
  i.e. the state ``prod_{x ascending} c^dag_x |0>``.  This is what a TeMFpy MPS on
  ``FermionSite``s represents (up to a global phase).
* Spin reference basis (plain Abrikosov, no particle-hole transform):
  ``|s> = prod_{i ascending} f^dag_{i, s_i} |0>``.  With ``SpinHalfSite`` index 0 = up,
  1 = down.  Spin operators ``S^+_i = f^dag_{i up} f_{i dn}`` act on this basis without
  extra signs, so the output is an ordinary spin-1/2 MPS.
* Projected amplitude: ``<s|P_G|psi> = (-1)^{#{(x,y): x>y}} psi_up(x) psi_dn(y)``
  (x = up sites, y = down sites).  The sign is local:
  ``prod_j (-1)^{n^dn_j (N_up - Q^up_j)}`` where ``Q^up_j`` is the U(1) charge of the up MPS
  on the bond right of site j.
* Dense sector tensors are stored as numpy arrays with legs ``(vL, p, vR)``, p = occupation
  n in {0, 1}, complex128, in right-canonical ('B') form.  Their product B_0 ... B_{L-1}
  is the (normalized, truncated) sector state.
"""
from __future__ import annotations

import time
import tracemalloc

import numpy as np
from numpy.linalg import eigh

import tenpy.linalg.np_conserved as npc
from tenpy.networks.mps import MPS
from tenpy.networks.site import SpinHalfSite
from temfpy import slater

DTYPE = np.complex128
UP, DN = 0, 1  # SpinHalfSite basis indices


# ----------------------------------------------------------------------------------------
# Step 2: sector orbitals
# ----------------------------------------------------------------------------------------
def sector_orbitals(t, N, degeneracy_tol=1e-8):
    """Fill the N lowest orbitals of the hopping matrix ``t``.

    Parameters
    ----------
    t : (L, L) Hermitian array, single-particle Hamiltonian in MPS site order.
    N : number of particles.
    degeneracy_tol : raise if the N-th and (N+1)-th energies are closer than this.

    Returns
    -------
    Phi : (L, N) complex array, occupied orbitals as columns.
    C : (L, L) array, ``C_ij = <c_j^dag c_i> = (Phi Phi^dag)_ij``.
    energies : (L,) array of single-particle energies.
    """
    t = np.asarray(t)
    L = t.shape[0]
    if t.shape != (L, L):
        raise ValueError(f"hopping matrix must be square, got {t.shape}")
    if not np.allclose(t, t.conj().T, atol=1e-12):
        raise ValueError("hopping matrix must be Hermitian")
    if not 0 <= N <= L:
        raise ValueError(f"N={N} out of range for L={L}")
    e, v = eigh(t)
    if 0 < N < L and e[N] - e[N - 1] < degeneracy_tol:
        raise ValueError(
            f"degenerate Fermi level: e[N-1]={e[N - 1]:.3e}, e[N]={e[N]:.3e} (gap {e[N] - e[N - 1]:.2e} "
            f"< {degeneracy_tol}); the Slater determinant is not unique. Add a small flux or change "
            f"the boundary condition.")
    Phi = v[:, :N].astype(DTYPE)
    C = Phi @ Phi.conj().T
    return Phi, C, e


# ----------------------------------------------------------------------------------------
# Step 4: sector MPS and bond charges
# ----------------------------------------------------------------------------------------
def sector_mps(C, trunc_par):
    """TeMFpy MPS (on charge-conserving ``FermionSite``s) of the Slater determinant with
    correlation matrix ``C``; ``trunc_par`` is a TeMFpy ``StoppingCondition`` dict
    (``chi_max``, ``svd_min``, ``degeneracy_tol``)."""
    return slater.C_to_MPS(np.asarray(C), dict(trunc_par))


def up_bond_charges(psi, N=None, check=True):
    """U(1) charge ``Q_j`` = number of particles on sites < j for every bond j = 0..L of a
    fixed-N fermion MPS, read off TeNPy's leg charges of the right-canonical tensors.

    Bond j sits between sites j-1 and j; bond 0 is the left edge, bond L the right edge.
    Returns a list of L+1 integer arrays, entry ``Q[j][a]`` for bond index a, in the index
    order of ``psi.get_B(j, 'B').to_ndarray()`` (vL leg).

    The offset and sign are fixed empirically: Q is shifted so that the left edge is 0 and
    its sign chosen so that the right edge is N >= 0.  With ``check`` the function asserts
    that every nonzero tensor element obeys ``Q_R = Q_L + n`` (charge grows by the local
    occupation along every Schmidt path), so Q is the particle number left of the bond.
    """
    L = psi.L
    Bs = [psi.get_B(i, 'B').transpose(['vL', 'p', 'vR']) for i in range(L)]
    raw = [B.get_leg('vL').to_qflat()[:, 0] * B.get_leg('vL').qconj for B in Bs]
    raw.append(-Bs[-1].get_leg('vR').to_qflat()[:, 0] * Bs[-1].get_leg('vR').qconj)
    raw = [np.asarray(q, dtype=np.int64) for q in raw]
    q0 = raw[0][0]
    Q = [q - q0 for q in raw]
    if Q[-1][0] < 0:
        Q = [-q for q in Q]
    if check:
        if N is None:
            N = int(Q[-1][0])
        assert len(Q[0]) == 1 and Q[0][0] == 0, Q[0]
        assert len(Q[-1]) == 1 and Q[-1][0] == N, (Q[-1], N)
        for j, B in enumerate(Bs):
            assert np.all((Q[j] >= 0) & (Q[j] <= N)), f"bond {j} charges out of [0, N]"
            Bd = np.abs(B.to_ndarray())
            for n in (0, 1):
                a, b = np.nonzero(Bd[:, n, :] > 0)
                assert np.all(Q[j + 1][b] - Q[j][a] == n), f"charge rule violated at site {j}"
    return Q


def dense_tensors(psi):
    """Right-canonical tensors of ``psi`` as complex numpy arrays with legs (vL, p, vR)."""
    return [psi.get_B(i, 'B').transpose(['vL', 'p', 'vR']).to_ndarray().astype(DTYPE)
            for i in range(psi.L)]


def sign_diagonals(Q_up, N_up):
    """``D_j = (-1)^(N_up - Q_up)`` on the up bond right of site j, j = 0..L-1."""
    return [(1 - 2 * ((N_up - q) % 2)).astype(np.float64) for q in Q_up[1:]]


class SectorData:
    """Dense right-canonical tensors of both sectors plus the up-sector sign diagonals.

    Built from the charged TeMFpy MPS *before* any charges are dropped."""

    def __init__(self, psi_up, psi_dn, N_up, use_sign=True):
        self.L = psi_up.L
        assert psi_dn.L == self.L
        self.N_up = N_up
        self.Q_up = up_bond_charges(psi_up, N_up)
        self.Q_dn = up_bond_charges(psi_dn, self.L - N_up)
        self.Bu = dense_tensors(psi_up)
        self.Bd = dense_tensors(psi_dn)
        if use_sign:
            self.D = sign_diagonals(self.Q_up, N_up)
        else:  # deliberately wrong, only for the sign-sensitivity test
            self.D = [np.ones(len(q)) for q in self.Q_up[1:]]
        # pre-sliced tensors: W[j][s] = (up-matrix, down-matrix) for spin s
        self.W = []
        for j in range(self.L):
            Bu, Bd, D = self.Bu[j], self.Bd[j], self.D[j]
            self.W.append(((Bu[:, 1, :], Bd[:, 0, :]),
                           (Bu[:, 0, :] * D[None, :], Bd[:, 1, :])))

    @property
    def chi_up(self):
        return max(B.shape[2] for B in self.Bu)

    @property
    def chi_dn(self):
        return max(B.shape[2] for B in self.Bd)

    def bond_sz2(self, k):
        """2 Sz of the left part for each pair (b, b') of up/down indices of bond k, flattened as
        b * chi_dn + b' (combinations with Q_up + Q_dn != k carry no weight after projection)."""
        return (self.Q_up[k][:, None] - self.Q_dn[k][None, :]).reshape(-1)

    def apply_left(self, E, j):
        """Grow a left object ``E[t, a, a']`` (t = any extra leading index) through site j.

        Returns ``T[t, s, b, b']``.  Cost ~ t * chi^3.  Never forms M_j."""
        out = []
        for Wu, Wd in self.W[j]:
            X = np.tensordot(E, Wu, axes=(1, 0))           # t, a', b
            X = np.tensordot(X, Wd, axes=(1, 0))           # t, b, b'
            out.append(X)
        return np.stack(out, axis=1)                        # t, s, b, b'


# ----------------------------------------------------------------------------------------
# Step 5: exact product MPS (test oracle)
# ----------------------------------------------------------------------------------------
def projected_site_tensor(sd: SectorData, j):
    """Explicit M_j with legs ((a a'), s, (b b')).  Bond dimension chi_up * chi_dn."""
    out = []
    for Wu, Wd in sd.W[j]:
        out.append(np.einsum('ab,cd->acbd', Wu, Wd).reshape(Wu.shape[0] * Wd.shape[0],
                                                            Wu.shape[1] * Wd.shape[1]))
    return np.stack(out, axis=1)


def _spin_mps(tensors, form=None, SVs=None):
    """Spin MPS from dense (vL, p, vR) tensors (from_Bflat wants (p, vL, vR))."""
    sites = [SpinHalfSite(conserve=None)] * len(tensors)
    Bflat = [np.transpose(T, (1, 0, 2)) for T in tensors]
    return MPS.from_Bflat(sites, Bflat, SVs=SVs, form=form, dtype=DTYPE)


SZ2 = np.array([1, -1])  # 2 Sz of the physical index (0 = up, 1 = down)


def _sz_mps(tensors, bond_q, form=None, SVs=None):
    """Sz-conserving spin MPS (``SpinHalfSite('Sz')``, charge 2 Sz) from dense (vL, p, vR) tensors with
    p in (up, down) order and the 2 Sz charge ``bond_q[k]`` (left part) of every bond k = 0..L.

    The tensors must obey ``q_R = q_L + 2 Sz(p)`` exactly (zeros elsewhere).  Each bond is
    permuted to sorted charge order (a gauge transformation) so the legs can be bunched."""
    L = len(tensors)
    site = SpinHalfSite(conserve='Sz')
    chinfo = site.leg.chinfo
    lab = site.state_labels
    to_site = np.empty(2, dtype=int)
    to_site[lab['up']], to_site[lab['down']] = 0, 1   # site index -> our index
    tensors = [np.asarray(T) for T in tensors]
    SVs = [np.ones(len(q)) for q in bond_q] if SVs is None else [np.asarray(S) for S in SVs]
    bond_q = [np.asarray(q, dtype=np.int64) for q in bond_q]
    for k in range(1, L):
        perm = np.argsort(bond_q[k], kind='stable')
        bond_q[k] = bond_q[k][perm]
        tensors[k - 1] = tensors[k - 1][:, :, perm]
        tensors[k] = tensors[k][perm]
        if len(SVs[k]) == len(perm):
            SVs[k] = SVs[k][perm]
    legs = []
    for q in bond_q:
        leg = npc.LegCharge.from_qflat(chinfo, q[:, None], qconj=+1)
        legs.append(leg.bunch()[1] if leg.is_sorted() else leg)
    Bs = []
    for k, T in enumerate(tensors):
        arr = npc.Array.from_ndarray(T[:, to_site, :], [legs[k], site.leg, legs[k + 1].conj()], dtype=DTYPE,
                                     qtotal=[0], cutoff=1e-300, labels=['vL', 'p', 'vR'])
        Bs.append(arr)
    forms = form if isinstance(form, list) else [form] * L
    return MPS([site] * L, Bs, SVs, bc='finite', form=forms, norm=1.)


def _sz_dense(mps, form='B'):
    """Inverse of ``_sz_mps``: dense (vL, p, vR) tensors (p in (up, down) order) and the 2 Sz
    charges of every bond (left edge shifted to 0) of a ``SpinHalfSite('Sz')`` MPS."""
    tensors, bond_q = [], []
    for i in range(mps.L):
        B = mps.get_B(i, form).transpose(['vL', 'p', 'vR'])
        lab = mps.sites[i].state_labels
        tensors.append(B.to_ndarray()[:, [lab['up'], lab['down']], :].astype(DTYPE))
        leg = B.get_leg('vL')
        bond_q.append(np.asarray(leg.to_qflat()[:, 0] * leg.qconj, dtype=np.int64))
    q0 = bond_q[0][0]
    bond_q = [q - q0 for q in bond_q]
    T = tensors[-1]
    a, s, b = np.unravel_index(np.argmax(np.abs(T)), T.shape)
    bond_q.append(np.array([bond_q[-1][a] + SZ2[s]], dtype=np.int64))
    return tensors, bond_q


def projected_product_mps(psi_up, psi_dn, N_up, use_sign=True, canonicalize=True):
    """Exact (up to sector truncations) P_G|psi> as an MPS of bond dimension chi_up*chi_dn.

    Only for small chi: test oracle.  Returns ``(mps, log_norm)`` where ``mps`` is normalized
    and ``log_norm = log ||P_G psi||`` with both sector MPS normalized."""
    sd = SectorData(psi_up, psi_dn, N_up, use_sign=use_sign)
    Ms = [projected_site_tensor(sd, j) for j in range(sd.L)]
    # norm by transfer matrices
    E = np.ones((1, 1), dtype=DTYPE)
    for M in Ms:
        X = np.tensordot(E, M, axes=(1, 0))                       # a, s, d
        E = np.tensordot(M.conj(), X, axes=([0, 1], [0, 1]))       # c, d
    norm2 = E.real.item()
    mps = _spin_mps(Ms, form=None)
    mps.norm = 1.
    if canonicalize:
        mps.canonical_form_finite(renormalize=True, cutoff=1e-14)
    mps.norm = 1.
    return mps, 0.5 * np.log(norm2)


def mps_to_vector(mps):
    """Full 2^L amplitude vector, site 0 most significant.

    For spin sites the physical index is mapped to the standard order (0 = up, 1 = down) via
    ``site.state_labels`` (a charge-conserving SpinHalfSite sorts its basis down-first)."""
    th = mps.get_theta(0, mps.L)
    th.itranspose(["vL"] + [f"p{i}" for i in range(mps.L)] + ["vR"])
    th = th.to_ndarray()[0, ..., 0]
    for i, site in enumerate(mps.sites):
        labels = getattr(site, "state_labels", {})
        if "up" in labels and "down" in labels:
            th = np.take(th, [labels["up"], labels["down"]], axis=i)
    return mps.norm * th.reshape(-1)


# ----------------------------------------------------------------------------------------
# Step 6: zip-up
# ----------------------------------------------------------------------------------------
def _truncate(S, chi_max, svd_min):
    """Number of singular values to keep (S sorted descending, svd_min relative)."""
    if S[0] == 0:
        return 1
    keep = int(np.sum(S / S[0] > svd_min)) if svd_min else len(S)
    return max(1, min(keep, chi_max))


def _svd(theta):
    try:
        return np.linalg.svd(theta, full_matrices=False)
    except np.linalg.LinAlgError:
        import scipy.linalg
        return scipy.linalg.svd(theta, full_matrices=False, lapack_driver='gesvd')


GRAM_ASPECT = 4          # use the Gram-matrix split when theta has > GRAM_ASPECT x more columns than rows
GRAM_SVD_MIN = 1e-7      # singular values below this (relative) are not resolved by the Gram route


def _block_split(theta, row_q, col_q, chi_max, svd_min, allow_gram=True):
    """Charge-conserving truncated split ``theta ~ U @ diag(S) @ Vh``.

    ``row_q[i]`` is the charge of row i; ``col_q[c]`` the charge the new bond must carry for column
    c to be reachable.  theta is block diagonal in these, so each charge block is split on its own
    (wide blocks via their Gram matrix sub sub^dag, ~7x faster than LAPACK's SVD, resolving singular values down to ~GRAM_SVD_MIN relative), the singular values are truncated globally, and
    every kept column of U has a definite charge.  The new bond is ordered by (charge, -S).

    Returns ``(U, S, Vh, q_new, discarded_weight_fraction)``.  Exact zeros of theta outside the
    blocks stay exact zeros of U and Vh."""
    m, n = theta.shape
    pieces, gram_used = [], False
    for c in np.unique(row_q):
        rows = np.nonzero(row_q == c)[0]
        cols = np.nonzero(col_q == c)[0]
        if len(cols) == 0:
            continue
        sub = theta[np.ix_(rows, cols)]
        if allow_gram and len(cols) > GRAM_ASPECT * len(rows):
            gram_used = True
            lam, U = eigh(sub @ sub.conj().T)
            lam, U = np.clip(lam[::-1], 0, None), U[:, ::-1]
            S = np.sqrt(lam)
            X = U.conj().T @ sub
        else:
            U, S, Vh = _svd(sub)
            X = S[:, None] * Vh
        pieces.append((c, rows, cols, U, S, X))
    if not pieces:
        raise ValueError("theta has no allowed charge block")
    S_all = np.concatenate([p[4] for p in pieces])
    owner = np.concatenate([np.full(len(p[4]), i) for i, p in enumerate(pieces)])
    local = np.concatenate([np.arange(len(p[4])) for p in pieces])
    order = np.argsort(-S_all, kind='stable')
    floor = max(svd_min or 0., GRAM_SVD_MIN) if gram_used else svd_min
    k = _truncate(S_all[order], chi_max, floor)
    kept = order[:k]
    kept = kept[np.lexsort((-S_all[kept], np.array([pieces[o][0] for o in owner[kept]])))]
    U_full = np.zeros((m, k), dtype=theta.dtype)
    Vh_full = np.zeros((k, n), dtype=theta.dtype)
    S_kept = S_all[kept]
    q_new = np.empty(k, dtype=np.int64)
    for new, idx in enumerate(kept):
        c, rows, cols, U, S, X = pieces[owner[idx]]
        i = local[idx]
        U_full[rows, new] = U[:, i]
        Vh_full[new, cols] = X[i] / S[i] if S[i] > 0 else 0.
        q_new[new] = c
    tot = np.sum(S_all ** 2)
    disc = (tot - np.sum(S_kept ** 2)) / tot if tot > 0 else 0.
    return U_full, S_kept, Vh_full, q_new, disc


def zipup_project(psi_up, psi_dn, N_up, chi_temp, svd_min=1e-12, chi_P=None, svd_min_P=1e-12,
                  sector_data=None, return_info=False):
    """Zip-up construction of P_G|psi> without forming the chi_up*chi_dn MPS.

    Sweeps left to right carrying ``R[t, a, a']`` (t: output bond, a/a': up/down sector bonds).
    At each site ``theta[(t, s), (b, b')]`` is SVD'd and truncated to ``chi_temp`` / ``svd_min``;
    U becomes a left-canonical output tensor, S V^dag is carried on.  Wide theta are split via
    their Gram matrix (see ``_block_split``), which resolves singular values only down to
    ``GRAM_SVD_MIN`` relative.  The output is then
    canonicalized and SVD-compressed to ``chi_P`` (if given).

    Returns ``(mps, log_norm)`` (and an info dict with ``return_info``): ``mps`` normalized,
    ``log_norm`` the zip-up estimate of ``log ||P_G psi||``.
    """
    sd = sector_data if sector_data is not None else SectorData(psi_up, psi_dn, N_up)
    L = sd.L
    R = np.ones((1, 1, 1), dtype=DTYPE)
    q = np.zeros(1, dtype=np.int64)                              # 2 Sz of the output bond
    As, bond_q, log_norm, discarded, chis = [], [q], 0., 0., []
    for j in range(L):
        T = sd.apply_left(R, j)                                 # t, s, b, b'
        t, _, b, bp = T.shape
        row_q = (q[:, None] + SZ2[None, :]).reshape(-1)
        U, S, Vh, q, disc = _block_split(T.reshape(2 * t, b * bp), row_q, sd.bond_sz2(j + 1), chi_temp, svd_min)
        X = S[:, None] * Vh
        k = U.shape[1]
        discarded += disc
        nrm = np.linalg.norm(X)
        log_norm += np.log(nrm)
        As.append(U.reshape(t, 2, k))
        R = (X / nrm).reshape(k, b, bp)
        bond_q.append(q)
        chis.append(k)
    # R is now (1,1,1): a unit-modulus phase
    As[-1] = As[-1] * R.reshape(1)[0]
    mps = _sz_mps(As, bond_q, form='A')
    mps.norm = 1.
    mps.canonical_form_finite(renormalize=True, cutoff=1e-15)
    trunc_err = 0.
    if chi_P is not None:
        err = mps.compress_svd({'chi_max': chi_P, 'svd_min': svd_min_P})
        trunc_err = err.eps
        mps.canonical_form_finite(renormalize=True)   # compress_svd leaves it only nearly canonical
        mps.norm = 1.
    if return_info:
        return mps, log_norm, dict(zipup_chi=chis, zipup_discarded=discarded, compress_trunc_err=trunc_err)
    return mps, log_norm


# ----------------------------------------------------------------------------------------
# Step 7: variational fitting
# ----------------------------------------------------------------------------------------
def _phi_tensors(phi):
    """Right-canonical dense tensors of a spin MPS, physical index in (up, down) order."""
    out = []
    for i in range(phi.L):
        B = phi.get_B(i, 'B').transpose(['vL', 'p', 'vR']).to_ndarray().astype(DTYPE)
        lab = phi.sites[i].state_labels
        out.append(B[:, [lab['up'], lab['down']], :])
    return out


def _left_env_step(sd, LP, A, j):
    """LP[p, a, a'] -> LP[q, b, b'] through site j with phi tensor A[p, s, q] (conj)."""
    T = sd.apply_left(LP, j)                                    # p, s, b, b'
    return np.tensordot(A.conj(), T, axes=([0, 1], [0, 1]))      # q, b, b'


def _right_env_step(sd, RP, B, j):
    """RP[q, b, b'] -> RP[p, a, a'] through site j with phi tensor B[p, s, q] (conj)."""
    out = 0
    for s, (Wu, Wd) in enumerate(sd.W[j]):
        X = np.tensordot(B[:, s, :].conj(), RP, axes=(1, 0))    # p, b, b'
        X = np.tensordot(X, Wd, axes=(2, 1))                     # p, b, a'
        X = np.tensordot(X, Wu, axes=(1, 1))                     # p, a', a
        out = out + X.transpose(0, 2, 1)
    return out


def overlap_with_target(phi, sd):
    """<phi|P_G psi> with both sector MPS normalized (phi.norm included)."""
    E = np.ones((1, 1, 1), dtype=DTYPE)
    for j, B in enumerate(_phi_tensors(phi)):
        E = _left_env_step(sd, E, B, j)
    return np.conj(phi.norm) * E.reshape(-1)[0]


def fit_projected(phi0, psi_up, psi_dn, N_up, chi_P, max_sweeps=10, tol=1e-10, svd_min=1e-14,
                  sector_data=None):
    """Two-site variational fit of a normalized chi_P MPS to P_G|psi>.

    Maximizes |<phi|P_G psi>| by sweeping two-site updates with three-layer environments
    of shape (chi_P, chi_up, chi_dn).  Each update replaces the two-site wave function by the
    (truncated, normalized) projection of the target, so the overlap never decreases.

    Returns ``(phi, history)``: ``history[0]`` is |<phi0|P_G psi>|, then one entry per full
    (left-right-left) sweep, the overlap after its last update.  Overlaps are with respect to the
    truncated, normalized sector MPS.  Memory: all environments are kept, L x chi_P x chi_up x
    chi_dn complex numbers in total.
    """
    sd = sector_data if sector_data is not None else SectorData(psi_up, psi_dn, N_up)
    L = sd.L
    phi = phi0.copy()
    if phi.sites[0].conserve != 'Sz':
        raise ValueError("fit_projected needs an Sz-conserving initial MPS (e.g. the output of zipup_project)")
    phi.canonical_form_finite(renormalize=True)
    phi.norm = 1.
    Bs, qP = _sz_dense(phi)
    history = [abs(overlap_with_target(phi, sd))]
    if L < 2:
        return phi, history

    # right environments RP[j] for bond right of site j (built from B form)
    RP = [None] * L
    RP[L - 1] = np.ones((1, 1, 1), dtype=DTYPE)
    for j in range(L - 1, 1, -1):
        RP[j - 1] = _right_env_step(sd, RP[j], Bs[j], j)
    LP = [None] * L
    LP[0] = np.ones((1, 1, 1), dtype=DTYPE)
    tensors = list(Bs)

    def theta_two_site(j):
        T = sd.apply_left(LP[j], j)                              # p, s1, b, b'
        p, _, b, bp = T.shape
        T = sd.apply_left(T.reshape(p * 2, b, bp), j + 1)          # (p s1), s2, c, c'
        return np.tensordot(T, RP[j + 1], axes=([2, 3], [1, 2])).reshape(p, 2, 2, -1)

    def update(j, move_right):
        th = theta_two_site(j)
        p, _, _, q = th.shape
        row_q = (qP[j][:, None] + SZ2[None, :]).reshape(-1)          # (p, s1)
        col_q = (qP[j + 2][None, :] - SZ2[:, None]).reshape(-1)      # (s2, q)
        U, S, Vh, qP[j + 1], _ = _block_split(th.reshape(2 * p, 2 * q), row_q, col_q, chi_P, svd_min,
                                              allow_gram=False)
        k = len(S)
        ov = np.linalg.norm(S)
        S = S / ov
        if move_right:
            tensors[j] = U.reshape(p, 2, k)
            tensors[j + 1] = (S[:, None] * Vh).reshape(k, 2, q)
        else:
            tensors[j] = (U * S[None, :]).reshape(p, 2, k)
            tensors[j + 1] = Vh.reshape(k, 2, q)
        return ov

    prev = history[0]
    for sweep in range(max_sweeps):
        for j in range(L - 1):                                   # left -> right
            ov = update(j, move_right=True)
            if j < L - 2:
                LP[j + 1] = _left_env_step(sd, LP[j], tensors[j], j)
        for j in range(L - 2, -1, -1):                           # right -> left
            ov = update(j, move_right=False)
            if j > 0:
                RP[j] = _right_env_step(sd, RP[j + 1], tensors[j + 1], j + 1)
        history.append(ov)
        if abs(ov - prev) < tol * max(ov, 1e-300):
            break
        prev = ov
    # tensors: tensors[0] holds the center (A S), the rest are right canonical
    phi = _sz_mps(tensors, qP, form=None)
    phi.norm = 1.
    phi.canonical_form_finite(renormalize=True, cutoff=1e-15)
    phi.norm = 1.
    return phi, history


# ----------------------------------------------------------------------------------------
# Step 9: public entry point
# ----------------------------------------------------------------------------------------
def projected_spin_mps(t_up, t_dn, N_up, N_dn, sector_trunc, chi_P, method="fit", chi_temp=None,
                       max_sweeps=10, tol=1e-10, pairing=None, degeneracy_tol=1e-8, track_memory=True,
                       conserve="Sz"):
    """Gutzwiller-projected spin-1/2 MPS of a hopping-only U(1) parton state.

    Parameters
    ----------
    t_up, t_dn : (L, L) Hermitian hopping matrices in MPS site order (complex allowed).
    N_up, N_dn : particle numbers, ``N_up + N_dn == L``.
    sector_trunc : dict of TeMFpy truncation parameters (``chi_max``, ``svd_min``,
        ``degeneracy_tol``) used for both sectors, or a pair ``(trunc_up, trunc_dn)``.
    chi_P : target bond dimension of the projected MPS.
    method : ``"zipup"`` (zip-up + SVD compression) or ``"fit"`` (zip-up then two-site fit).
    chi_temp : zip-up bond dimension (default ``2 * chi_P``).
    pairing : must be ``None`` (or all zero); pairing ansatzes raise ``NotImplementedError``.

    The output basis is the plain Abrikosov basis of the module docstring.  It coincides,
    configuration by configuration, with the basis of ``temfpy.gutzwiller.abrikosov_ph``
    applied to the interleaved state with down block ``1 - C_dn^T`` (checked in the tests;
    no gauge sign), so no convention option is needed.

    conserve : ``"Sz"`` (default; the zip-up and fit split every tensor by its 2 Sz charge block, so
        the output is exactly Sz symmetric) or ``None`` (the same state on ``SpinHalfSite(None)``).

    Returns
    -------
    mps : normalized TeNPy MPS on L ``SpinHalfSite(conserve)``, right-canonical.
    diag : dict with chi0 per sector, sector truncation errors, zip-up info, log-norm
        estimate, overlap history, timings and peak traced memory.
    """
    if pairing is not None and np.any(np.asarray(pairing) != 0):
        raise NotImplementedError("pairing (BCS) ansatzes are not supported: up and down sectors must decouple")
    t_up, t_dn = np.asarray(t_up), np.asarray(t_dn)
    L = t_up.shape[0]
    if t_up.shape != (L, L) or t_dn.shape != (L, L):
        raise ValueError("t_up and t_dn must be L x L (a 2L x 2L Nambu matrix indicates pairing: not supported)")
    if N_up + N_dn != L:
        raise ValueError(f"N_up + N_dn = {N_up + N_dn} must equal L = {L}")
    if method not in ("fit", "zipup"):
        raise ValueError(f"unknown method {method!r}")
    if track_memory:
        tracemalloc.start()
        tracemalloc.reset_peak()
    t0 = time.perf_counter()
    _, C_up, _ = sector_orbitals(t_up, N_up, degeneracy_tol)
    _, C_dn, _ = sector_orbitals(t_dn, N_dn, degeneracy_tol)
    return _project_sectors(C_up, C_dn, N_up, sector_trunc, chi_P, method, chi_temp, max_sweeps, tol,
                            track_memory, conserve, t0)


def projected_spin_mps_from_C(C_up, C_dn, sector_trunc, chi_P, method="fit", chi_temp=None, max_sweeps=10,
                              tol=1e-10, track_memory=True, conserve="Sz", projector_tol=1e-8, checkpoint_dir=None):
    """``projected_spin_mps`` from the two sector correlation matrices ``C_sigma[i, j] = <c^dag_{j sigma}
    c_{i sigma}>`` (L x L, MPS site order) of Slater determinants, e.g. those of an existing mean-field
    code that already handles the filling, zero modes and magnetization.  N_sigma = tr C_sigma, and
    both must be projectors (checked to ``projector_tol``) with N_up + N_dn = L.  Passing the same array for
    both builds one sector MPS and uses a copy of it for the down sector (identical sectors, spin symmetric).
    ``checkpoint_dir``: pickle the sector MPS and the zip-up MPS (the fit's starting state) there, and take them from
    there when a previous run with the same inputs saved them (``checkpoint.StageCheckpoint``); None: off."""
    if method not in ("fit", "zipup"):
        raise ValueError(f"unknown method {method!r}")
    same_sectors = C_dn is C_up
    C_up = np.asarray(C_up, dtype=DTYPE)
    C_dn = C_up if same_sectors else np.asarray(C_dn, dtype=DTYPE)
    L = C_up.shape[0]
    Ns = []
    for name, C in (("up", C_up), ("down", C_dn)):
        if C.shape != (L, L):
            raise ValueError(f"C_{name} must be {L} x {L}, got {C.shape}")
        if not np.allclose(C, C.conj().T, atol=projector_tol):
            raise ValueError(f"C_{name} is not Hermitian")
        N = np.trace(C).real
        if abs(N - round(N)) > projector_tol or np.max(np.abs(C @ C - C)) > projector_tol:
            raise ValueError(f"C_{name} is not the correlation matrix of a Slater determinant (tr = {N}, "
                             f"max|C^2 - C| = {np.max(np.abs(C @ C - C)):.2e})")
        Ns.append(int(round(N)))
    N_up, N_dn = Ns
    if N_up + N_dn != L:
        raise ValueError(f"N_up + N_dn = {N_up + N_dn} must equal L = {L} (one parton per site)")
    if track_memory:
        tracemalloc.start()
        tracemalloc.reset_peak()
    return _project_sectors(C_up, C_dn, N_up, sector_trunc, chi_P, method, chi_temp, max_sweeps, tol,
                            track_memory, conserve, time.perf_counter(), checkpoint_dir=checkpoint_dir)


def _project_sectors(C_up, C_dn, N_up, sector_trunc, chi_P, method, chi_temp, max_sweeps, tol, track_memory,
                     conserve, t0, checkpoint_dir=None):
    from .checkpoint import StageCheckpoint, matrix_fingerprint
    if isinstance(sector_trunc, dict):
        trunc_up = trunc_dn = sector_trunc
    else:
        trunc_up, trunc_dn = sector_trunc
    chi_temp = chi_temp or 2 * chi_P
    diag = {"timings": {}, "N_up": int(N_up), "N_dn": int(C_up.shape[0] - N_up)}
    same_sectors = (C_dn is C_up and trunc_dn is trunc_up)
    checkpoint = StageCheckpoint(checkpoint_dir)
    sector_key = {"C_up": matrix_fingerprint(C_up), "C_dn": None if same_sectors else matrix_fingerprint(C_dn),
                  "trunc_up": dict(trunc_up), "trunc_dn": dict(trunc_dn), "N_up": int(N_up)}

    def build_sectors():
        up = sector_mps(C_up, trunc_up)
        return up, (None if same_sectors else sector_mps(C_dn, trunc_dn))
    psi_up, psi_dn = checkpoint.get_or_build("sector_mps", sector_key, build_sectors)
    # the same correlation matrix and truncation for both sectors: one sector MPS
    if same_sectors:
        psi_dn = psi_up.copy()
    sd = SectorData(psi_up, psi_dn, N_up)
    diag["timings"]["sectors"] = time.perf_counter() - t0
    diag["chi0_up"], diag["chi0_dn"] = sd.chi_up, sd.chi_dn
    diag["sector_min_schmidt2_up"] = _sector_discarded(psi_up)
    diag["sector_min_schmidt2_dn"] = _sector_discarded(psi_dn)

    t1 = time.perf_counter()
    # the zip-up (the fit's starting state) depends on the sectors and on chi_temp, chi_P
    zipup_key = dict(sector_key, chi_temp=int(chi_temp), chi_P=int(chi_P))
    mps, log_norm, info = checkpoint.get_or_build(
        "zipup", zipup_key,
        lambda: zipup_project(psi_up, psi_dn, N_up, chi_temp, chi_P=chi_P, sector_data=sd, return_info=True))
    diag["timings"]["zipup"] = time.perf_counter() - t1
    diag["resumed_from_checkpoint"] = list(checkpoint.loaded)
    diag.update(info)
    diag["log_norm_zipup"] = log_norm
    if method == "fit":
        t2 = time.perf_counter()
        mps, hist = fit_projected(mps, psi_up, psi_dn, N_up, chi_P, max_sweeps=max_sweeps, tol=tol,
                                  sector_data=sd)
        diag["timings"]["fit"] = time.perf_counter() - t2
        diag["overlap_history"] = hist
    else:
        diag["overlap_history"] = [abs(overlap_with_target(mps, sd))]
    diag["timings"]["total"] = time.perf_counter() - t0
    if track_memory:
        diag["peak_memory_MB"] = tracemalloc.get_traced_memory()[1] / 2 ** 20
        tracemalloc.stop()
    diag["chi_P"] = max(mps.chi)
    if conserve is None:
        mps = _spin_mps(_phi_tensors(mps), form='B', SVs=[mps.get_SL(0)] + [mps.get_SR(i) for i in range(mps.L)])
        mps.norm = 1.
    elif conserve != "Sz":
        raise ValueError(f"conserve must be 'Sz' or None, got {conserve!r}")
    return mps, diag


def _sector_discarded(psi):
    """Schmidt weight kept on each bond is normalized by TeMFpy; report the smallest kept
    Schmidt value squared as a proxy for the sector truncation."""
    return float(min(np.min(S) ** 2 for S in psi._S[1:-1])) if psi.L > 1 else 0.
