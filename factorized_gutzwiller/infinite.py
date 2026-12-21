"""PROTOTYPE: factorized Gutzwiller projection of a U(1) parton iMPS.

Pipeline
--------
1. One TeMFpy iMPS per spin sector (``C_to_iMPS`` on the short/long correlation matrices of each
   sector), bond dimension chi0.
2. The projector P_G with the up sector folded in becomes an infinite MPO (``sector_impo``), applied to
   the down sector viewed as a spin iMPS on ``SpinHalfSite(None)`` (index = occupation n), exactly as in
   the finite ``mpo_route``.
3. ``fit_infinite``: TeNPy's ``VariationalApplyMPO`` on the infinite chain (environments contracted over
   ``start_env_sites`` sites, then updated cyclically while sweeping), started from an initial iMPS
   (bra) that is independent of the ket (the down iMPS).
4. Initial iMPS (``initial_imps_from_finite``): the factorized projection of two finite cylinders that
   differ by one unit cell, with the bulk cell cut out by ``temfpy.iMPS.MPS_to_iMPS``.  The finite edges
   fix the boundary sector (plain cylinder / one site removed at each edge).

Fermionic sign on the infinite chain
------------------------------------
The finite code counts up spinons to the right of a down spinon, which needs N_up.  Here the sign counts
the up spinons to its left, D_j = (-1)^{q_up} with q_up the cell-relative charge label of the up bond right
of site j (exact on finite chains up to the global sign (-1)^{N_up N_dn}).  If the up charge per cell
N_up,cell is odd, the cell-to-cell alternation of (-1)^{Q_up} telescopes into a fixed (-1)^{q_dn} on the
down bond at every cell boundary (``SectorCellData``), so the unit cell is not doubled.  Both rules were
checked exactly against the finite projection (scratch sign_rule_test: YC3 with 2 and 4 cells).
"""
from __future__ import annotations

import numpy as np

import tenpy.linalg.np_conserved as npc
from tenpy.networks.mps import MPS
from tenpy.networks.mpo import MPO
from tenpy.networks.site import SpinHalfSite
from tenpy.networks.mpo import MPOEnvironment
from tenpy.algorithms.mps_common import VariationalApplyMPO
from temfpy import slater
from temfpy import iMPS as temfpy_iMPS

DTYPE = np.complex128


def split_particle_hole(C):
    """(C_up, C_down) of a particle-hole correlation matrix on (up spinon, down hole) site pairs."""
    C = np.asarray(C)
    off = np.max(np.abs(C[0::2, 1::2]))
    if off > 1e-10:
        raise NotImplementedError(f"C couples up spinons and down holes (max {off:.1e})")
    return C[0::2, 0::2], np.eye(C.shape[0] // 2) - C[1::2, 1::2].T


def sector_imps(C_short, C_long, chi0, sites_per_cell, cut, svd_min=5e-7):
    """TeMFpy iMPS of one spin sector and its extraction error."""
    return slater.C_to_iMPS(np.asarray(C_short), np.asarray(C_long),
                            {"chi_max": chi0, "svd_min": svd_min, "degeneracy_tol": 1e-12},
                            sites_per_cell=sites_per_cell, cut=cut)


def imps_cell(psi):
    """Dense right-canonical cell tensors (vL, n, vR), the Schmidt values SL, the cell-relative bond charge
    labels Q[0..L] (Q[L] = Q[0] + N_cell) and N_cell (= qtotal of the last tensor) of a U(1) fermion iMPS.
    Asserts the charge rule Q[k+1] = Q[k] + n for every nonzero element."""
    L = psi.L
    Bs = [psi.get_B(i, 'B').transpose(['vL', 'p', 'vR']) for i in range(L)]
    N_cell = int(Bs[-1].qtotal[0]) - sum(int(B.qtotal[0]) for B in Bs[:-1])
    Q = [np.asarray(B.get_leg('vL').to_qflat()[:, 0] * B.get_leg('vL').qconj, dtype=np.int64) for B in Bs]
    Q.append(Q[0] + N_cell)
    dense = [B.to_ndarray().astype(DTYPE) for B in Bs]
    for k, T in enumerate(dense):
        for n in (0, 1):
            a, b = np.nonzero(np.abs(T[:, n, :]) > 0)
            assert np.all(Q[k + 1][b] - Q[k][a] == n), f"charge rule violated at site {k}"
    return dense, [psi.get_SL(i) for i in range(L)], Q, N_cell


class SectorCellData:
    """Cell tensors of both sectors with the infinite-chain sign: D_j = (-1)^{Q_up[j+1]} on the n_up = 0
    block of the up tensor (left counting), and, if N_up,cell is odd, (-1)^{Q_dn[0]} on the left leg of
    the first down tensor of the cell (the cell-boundary insertion)."""

    def __init__(self, psi_up, psi_dn):
        self.Bu, self.Su, self.Qu, self.Nu = imps_cell(psi_up)
        self.Bd, self.Sd, self.Qd, self.Nd = imps_cell(psi_dn)
        self.L = len(self.Bu)
        assert len(self.Bd) == self.L
        assert self.Nu + self.Nd == self.L, f"N_up + N_dn per cell = {self.Nu + self.Nd} != {self.L} sites"
        self.D = [(1 - 2 * (self.Qu[j + 1] % 2)).astype(float) for j in range(self.L)]
        self.boundary_sign = None
        if self.Nu % 2:
            self.boundary_sign = (1 - 2 * (self.Qd[0] % 2)).astype(float)
            self.Bd = list(self.Bd)
            self.Bd[0] = self.Bd[0] * self.boundary_sign[:, None, None]

    def impo(self):
        """P_G with the up sector folded in: W[wL, wR, p = spin s, p* = down occupation n]."""
        site = SpinHalfSite(conserve=None)
        Ws = []
        for j in range(self.L):
            Bu = self.Bu[j]
            W = np.zeros((Bu.shape[0], Bu.shape[2], 2, 2), dtype=DTYPE)
            W[:, :, 0, 0] = Bu[:, 1, :]                       # s = up: n_up = 1, n_dn = 0
            W[:, :, 1, 1] = Bu[:, 0, :] * self.D[j][None, :]  # s = down: n_up = 0 (with the sign), n_dn = 1
            legs = [npc.LegCharge.from_trivial(W.shape[0], site.leg.chinfo, +1),
                    npc.LegCharge.from_trivial(W.shape[1], site.leg.chinfo, -1), site.leg, site.leg.conj()]
            Ws.append(npc.Array.from_ndarray(W, legs, labels=['wL', 'wR', 'p', 'p*']))
        return MPO([site] * self.L, Ws, bc='infinite', IdL=None, IdR=None)

    def down_spin_imps(self):
        """The down sector as a spin iMPS on SpinHalfSite(None), physical index = occupation n."""
        # built directly, not with MPS.from_Bflat: that calls canonical_form(), which (without charges) rotates
        # the bond basis and so breaks the bond charge labels Qd used for the c-parity mask.  The tensors are
        # right-canonical with Schmidt values Sd already (the boundary signs commute with the diagonal Sd).
        site = SpinHalfSite(conserve=None)
        ci = site.leg.chinfo
        Bs = [npc.Array.from_ndarray(B, [npc.LegCharge.from_trivial(B.shape[0], ci, +1), site.leg,
                                         npc.LegCharge.from_trivial(B.shape[2], ci, -1)], labels=['vL', 'p', 'vR'])
              for B in self.Bd]
        return MPS([site] * self.L, Bs, list(self.Sd) + [self.Sd[0]], bc='infinite', form='B')

    def charged_mpo_and_ket(self, site):
        """Sz-conserving MPO and ket on ``site`` (a ``SpinHalfSite('Sz')``, index 0 = down).

        TeNPy needs the MPO's p and p* legs to be the site leg, so the ket's physical index n (down occupation)
        lives on the site leg (n = 0 -> index 0, charge -1; n = 1 -> index 1, charge +1), and the MPO maps
        n = 0 -> s = up and n = 1 -> s = down.  Charge conservation then fixes the bond charges (2 Sz units):
        MPO bond k: 4 q_up - 2 k; ket bond k: 2 q_dn - k.  For the c = q_up + q_dn - k sector the bra bond
        charge is (true 2 Sz_left) + 3 c, a relabelling that keeps the c sectors in separate blocks.  Over a
        cell both bond charges change by 2 (N_up - N_dn) = 0, so no qtotal is needed (half filling per cell).
        Each bond is sorted by charge (npc needs blocked legs); returns (mpo, ket, perm_up_0, perm_dn_0), the
        permutations of bond 0 (= bond L) for the c-parity mask."""
        assert self.Nu == self.Nd, "the charged fit needs N_up = N_dn per unit cell"
        L, chinfo = self.L, site.leg.chinfo
        i_up, i_dn = site.state_labels['up'], site.state_labels['down']
        assert site.leg.to_qflat()[i_up, 0] == 1 and site.leg.to_qflat()[i_dn, 0] == -1 and i_dn == 0

        def legs_and_perms(Q, a, b):
            """Bond k charges a Q[k] - b k, sorted; the leg (qconj +1, bunched) and the sorting permutation."""
            perms, legs = [], []
            for k in range(L):
                ch = a * Q[k] - b * k
                perm = np.argsort(ch, kind='stable')
                perms.append(perm)
                legs.append(npc.LegCharge.from_qflat(chinfo, ch[perm][:, None], qconj=+1).bunch()[1])
            return perms, legs
        pu, lu = legs_and_perms(self.Qu, 4, 2)
        pd, ld = legs_and_perms(self.Qd, 2, 1)
        Ws, Bs = [], []
        for j in range(L):
            jn = (j + 1) % L
            Bu = self.Bu[j][pu[j]][:, :, pu[jn]]
            D = self.D[j][pu[jn]]
            W = np.zeros((Bu.shape[0], Bu.shape[2], 2, 2), dtype=DTYPE)
            W[:, :, i_up, 0] = Bu[:, 1, :]
            W[:, :, i_dn, 1] = Bu[:, 0, :] * D[None, :]
            Ws.append(npc.Array.from_ndarray(W, [lu[j], lu[jn].conj(), site.leg, site.leg.conj()],
                                             labels=['wL', 'wR', 'p', 'p*']))
            Bd = self.Bd[j][pd[j]][:, :, pd[jn]]
            Bs.append(npc.Array.from_ndarray(Bd, [ld[j], site.leg, ld[jn].conj()], labels=['vL', 'p', 'vR']))
        mpo = MPO([site] * L, Ws, bc='infinite', IdL=None, IdR=None)
        SVs = [self.Sd[k][pd[k]] for k in range(L)]
        ket = _KetMPS([site] * L, Bs, SVs + [SVs[0]], bc='infinite', form='B')
        return mpo, ket, pu[0], pd[0]


class _KetMPS(MPS):
    """The ket of the fit.  TeNPy's MPSEnvironment re-gauges the bra's total charge to match the ket's outer
    legs (``_gauge_compatible_vL_vR``), assuming bra and ket live in the same space; here an MPO sits between
    them, so their bond charges differ by construction, and the re-gauge would also replace the bra (which
    the engine updates in place) by a copy.  Skip it."""

    def _gauge_compatible_vL_vR(self, other):
        return other


class _BraKetVariationalApplyMPO(VariationalApplyMPO):
    """VariationalApplyMPO with a separate ket: maximizes |<bra|U|ket>| starting from bra = psi."""

    def __init__(self, psi, ket, U_MPO, options, c_mask=None):
        self._ket, self._c_mask = ket, c_mask
        self.sweep_history = []   # per sweep: max theta diff, max truncation error, wall time
        super().__init__(psi, U_MPO, options)

    def run_iteration(self):
        """One sweep, recording its convergence: the largest 1 - |<theta_old|theta_new>| of its two-site updates
        (what tol_theta_diff tests), the largest discarded weight of their truncations to chi_P and, unless the
        option 'track_fidelity' is False, the infidelity per unit cell between the iMPS before and after the sweep
        (1 - F, F = imps_fidelity_per_cell(..., normalize=True)): a direct measure of how far the sweep moved the
        state, where theta_diff is the square of the local change of one two-site update."""
        import time
        track = self.options.get('track_fidelity', True, bool)
        if track and getattr(self, '_fidelity_previous', None) is None:
            # dense unit cell before the sweep and the dominant eigenvalue of its own transfer matrix; later sweeps
            # reuse those of the end of the previous sweep (same tensors), two eigenvalue problems per sweep
            A = _dense_spin(self.psi)
            self._fidelity_previous = (A, _transfer_dominant_eigenvalue(A, A))
        t0 = time.perf_counter()
        result = super().run_iteration()
        entry = {"sweep": int(self.sweeps),   # sweep() has counted it already
                 "max_theta_diff": float(max(self._theta_diff)) if self._theta_diff else None,
                 "max_trunc_err": float(result.eps), "wall_time": time.perf_counter() - t0}
        if track:
            t1 = time.perf_counter()
            A, eta_AA = self._fidelity_previous
            self._fidelity_previous = None
            B = _dense_spin(self.psi)
            eta_BB = _transfer_dominant_eigenvalue(B, B)
            F = _transfer_dominant_eigenvalue(A, B) / np.sqrt(eta_AA * eta_BB)
            entry["infidelity_per_cell"] = 1.0 - float(F)
            self._fidelity_previous = (B, eta_BB)
            entry["fidelity_time"] = time.perf_counter() - t1
        self.sweep_history.append(entry)
        infid = f", 1 - F per cell vs the previous sweep {entry['infidelity_per_cell']:.3e}" if track else ""
        print(f"factorized iMPS fit sweep {entry['sweep']}: max theta diff {entry['max_theta_diff']}, "
              f"max truncation error {entry['max_trunc_err']:.3e}{infid}, {entry['wall_time']:.1f}s", flush=True)
        return result

    def init_env(self, U_MPO, resume_data=None, orthogonal_to=None):
        """Random boundary environments, iterated over ``start_env_sites`` sites (normalized after every cell),
        so the first sweep starts near the dominant fixed point of the mixed (bra, P_G, ket) transfer matrix.
        The projector MPO has no identity index, so TeNPy's IdL/IdR start does not apply."""
        bra, ket, L = self.psi, self._ket, self.psi.L
        n_cells = max(1, self.options.get('start_env_sites', 10 * L, int) // L)
        rng = np.random.default_rng(self.options.get('env_seed', 0, int))

        def rand(legs, labels):
            # random entries in the charge-allowed blocks only (all entries without charges)
            A = npc.Array.from_func(lambda shape: rng.standard_normal(shape) + 1j * rng.standard_normal(shape),
                                    legs, dtype=DTYPE, labels=labels)
            if self._c_mask is not None:   # (up bond, down bond) at the cell boundary: one parity of c
                A = npc.Array.from_ndarray(A.to_ndarray() * self._c_mask[None, :, :], legs, labels=labels)
            return A
        LP = rand([bra.get_B(0, 'A').get_leg('vL'), U_MPO.get_W(0).get_leg('wL').conj(),
                   ket.get_B(0, 'A').get_leg('vL').conj()], ['vR*', 'wR', 'vR'])
        RP = rand([bra.get_B(L - 1, 'B').get_leg('vR'), U_MPO.get_W(L - 1).get_leg('wR').conj(),
                   ket.get_B(L - 1, 'B').get_leg('vR').conj()], ['vL*', 'wL', 'vL'])
        self.env = MPOEnvironment(bra, U_MPO, ket, init_LP=LP, init_RP=RP, age_LP=0, age_RP=0,
                                  start_env_sites=0)
        def normalized(env, side):
            norm = npc.norm(env)
            if norm == 0:
                # e.g. a starting state of too small a bond dimension to hold the requested c parity sector
                raise ValueError(f"the {side} environment of the starting iMPS vanishes in the c parity sector of "
                                 f"c_mask: the starting state has no weight there (raise its bond dimensions)")
            return env / norm

        for _ in range(n_cells):
            for j in range(L):
                LP = self.env._contract_LP(j, LP)
            LP = normalized(LP, "left")
            for j in reversed(range(L)):
                RP = self.env._contract_RP(j, RP)
            RP = normalized(RP, "right")
        self.env.clear()
        self.env.set_LP(0, LP, age=n_cells * L)
        self.env.set_RP(L - 1, RP, age=n_cells * L)
        self.reset_stats()


def to_spin_none(psi):
    """A spin iMPS on SpinHalfSite(None), physical index (up, down), from any SpinHalfSite iMPS."""
    site = SpinHalfSite(conserve=None)
    Bflat = []
    for i in range(psi.L):
        B = psi.get_B(i, 'B').transpose(['vL', 'p', 'vR']).to_ndarray()
        lab = psi.sites[i].state_labels
        Bflat.append(np.transpose(B[:, [lab['up'], lab['down']], :], (1, 0, 2)))
    SVs = [psi.get_SL(i) for i in range(psi.L)]
    return MPS.from_Bflat([site] * psi.L, Bflat, SVs=SVs + [SVs[0]], bc=psi.bc, form='B', dtype=DTYPE)


def fit_infinite(guess, sd: SectorCellData, chi_P, max_sweeps=20, min_sweeps=2, svd_min=1e-10,
                 start_env_sites=None, tol_theta_diff=1e-10, c_parity=None, conserve="Sz", track_fidelity=True):
    """Variational infinite fit of a normalized chi_P iMPS to P_G |psi_up psi_dn>, from the iMPS ``guess``
    (a SpinHalfSite iMPS with L = cell sites; Sz-conserving for ``conserve="Sz"``).  ``c_parity`` in
    {None, 0, 1}: restrict the starting environments to (q_up + q_dn) % 2 == c_parity on the cell-boundary
    bonds (c is conserved by P_G, so the restriction persists).  ``conserve="Sz"`` uses block-sparse charged
    tensors (``SectorCellData.charged_mpo_and_ket``), ``None`` dense ones.  ``track_fidelity``: record the
    infidelity per cell between successive sweeps (``engine.sweep_history``).  Returns the fitted iMPS and the
    TeNPy engine."""
    options = {'trunc_params': {'chi_max': chi_P, 'svd_min': svd_min}, 'max_sweeps': max_sweeps,
               'min_sweeps': min_sweeps, 'max_trunc_err': None, 'tol_theta_diff': tol_theta_diff,
               'start_env_sites': start_env_sites if start_env_sites is not None else 10 * sd.L,
               'track_fidelity': track_fidelity}
    if conserve == "Sz":
        if guess.sites[0].conserve != 'Sz':
            raise ValueError("conserve='Sz' needs an Sz-conserving initial iMPS")
        phi = guess.copy()
        phi.unit_cell_width = phi.L   # match the MPO / ket (TeNPy checks it; only used for dipolar charges)
        mpo, ket, pu0, pd0 = sd.charged_mpo_and_ket(phi.sites[0])
        Qu0, Qd0 = sd.Qu[0][pu0], sd.Qd[0][pd0]
    elif conserve in (None, "None"):
        phi = to_spin_none(guess)
        mpo, ket = sd.impo(), sd.down_spin_imps()
        Qu0, Qd0 = sd.Qu[0], sd.Qd[0]
    else:
        raise ValueError(f"conserve must be 'Sz' or None, got {conserve!r}")
    phi.canonical_form()
    mask = None
    if c_parity is not None:
        mask = ((Qu0[:, None] + Qd0[None, :]) % 2 == c_parity)
    engine = _BraKetVariationalApplyMPO(phi, ket, mpo, options, c_mask=mask)
    engine.run()
    engine._fidelity_previous = None   # the dense unit cell of the fidelity tracking
    phi.canonical_form()
    return phi, engine


def imps_fidelity_per_cell(a, b, normalize=False):
    """|dominant eigenvalue| of the mixed transfer matrix of two normalized iMPS (dense, any charges):
    the fidelity per unit cell |<a|b>|^(1/N_cells).  normalize: divide by sqrt(|eta_aa| |eta_bb|), the dominant
    eigenvalues of the transfer matrices of a and b, for iMPS whose B tensors are not exactly right canonical (e.g.
    in the middle of a variational fit)."""
    A, B = _dense_spin(a), _dense_spin(b)
    eta = _transfer_dominant_eigenvalue(A, B)
    if normalize:
        eta /= np.sqrt(_transfer_dominant_eigenvalue(A, A) * _transfer_dominant_eigenvalue(B, B))
    return float(eta)


def _transfer_dominant_eigenvalue(A, B):
    """|dominant eigenvalue| of the mixed transfer matrix of the dense (vL, p, vR) unit cells A (conjugated), B."""
    from scipy.sparse.linalg import LinearOperator, eigs
    A = [np.transpose(x, (1, 0, 2)) for x in A]     # p, vL, vR
    B = [np.transpose(x, (1, 0, 2)) for x in B]
    da, db = A[0].shape[1], B[0].shape[1]

    def mv(v):
        E = v.reshape(da, db)
        for Ai, Bi in zip(A, B):
            E = np.einsum('ab,pac,pbd->cd', E, Ai.conj(), Bi, optimize=True)
        return E.reshape(-1)
    op = LinearOperator((da * db, da * db), matvec=mv, dtype=DTYPE)
    ev = eigs(op, k=1, which='LM', return_eigenvectors=False, tol=1e-10)
    return float(np.abs(ev[0]))


def _dense_spin(psi):
    out = []
    for i in range(psi.L):
        B = psi.get_B(i, 'B').transpose(['vL', 'p', 'vR']).to_ndarray()
        lab = psi.sites[i].state_labels
        out.append(B[:, [lab['up'], lab['down']], :])
    return out


def nn_sz_and_ss(psi, bonds):
    """Mean <Sz Sz> and <S.S> over the given (i, j) bonds (j may exceed the cell) of a spin iMPS."""
    zz, ss = [], []
    for i, j in bonds:
        szsz = psi.correlation_function("Sz", "Sz", [i], [j])[0, 0].real
        pm = psi.correlation_function("Sp", "Sm", [i], [j])[0, 0].real
        mp = psi.correlation_function("Sm", "Sp", [i], [j])[0, 0].real
        zz.append(szsz)
        ss.append(szsz + 0.5 * (pm + mp))
    return float(np.mean(zz)), float(np.mean(ss))


def initial_imps_from_finite(C_short_finite, C_long_finite, sites_per_cell, cut_long, chi0, chi_P, Ly,
                             split=split_particle_hole):
    """Bulk unit cell of the factorized finite projections of two cylinders that differ by one cell
    (C_*_finite: particle-hole correlation matrices of the finite chains), cut out by temfpy's MPS_to_iMPS
    with the cell starting at site ``cut_long`` of the long chain.  ``split``: C -> (C_up, C_dn) of the sectors.
    Returns (iMPS, iMPSError, finite diags)."""
    from .core import projected_spin_mps_from_C
    mps, diags = [], []
    for C in (C_short_finite, C_long_finite):
        C_up, C_dn = split(C)
        m, d = projected_spin_mps_from_C(C_up, C_dn, {"chi_max": chi0, "svd_min": 1e-7, "degeneracy_tol": 1e-12},
                                         chi_P=chi_P, method="fit", max_sweeps=4, tol=1e-8, track_memory=False)
        mps.append(m)
        diags.append(d)
    # cut out as a chain (unit_cell_width = sites_per_cell): MPS_to_iMPS then extracts segments with one site per
    # horizontal spacing, which tenpy 1.1.0's extract_segment accepts (its divmod(last - first, ...) rejects every
    # segment of a whole number of Ly site columns; fixed in 1.1.1). The tensors do not depend on it; the cylinder
    # width is set afterwards.
    imps, err = temfpy_iMPS.MPS_to_iMPS(mps[0], mps[1], int(sites_per_cell), int(cut_long),
                                        unit_cell_width=int(sites_per_cell))
    imps.unit_cell_width = int(sites_per_cell) // int(Ly)
    return imps, err, diags
