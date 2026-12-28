"""
iMPS whose virtual space splits into blocks: several copies of a state, or a superposition of different states, instead of
one (injective) state. InjectiveMPS keeps one block, for the transfer matrix spectrum (PostProcess), and CutBlocks one copy
of the state, for the initial state of a DMRG run (cut_blocks of Main.J1J2DMRG).
"""
import numpy as np
import scipy.linalg
import tenpy.linalg.np_conserved as npc
from tenpy.networks.mps import MPS, TransferMatrix

BLOCKS_N_EIGS = 12  # computed eigenvalues of the transfer matrix, without the trivial one
# eigenvalues of modulus 1 up to this are those of an iMPS made of several states, not of a long correlation length, if the
# next inverse correlation length is larger by more than the ratio (it is a few times larger in a critical state)
# Also -ln of the overlap per unit cell up to which two blocks are the same state: 3e-4 for the copies in the YC6 iDMRG of
# J2 = 0.125, init stripe0 at chi = 4000, 2e-5 at chi = 8000 (from the truncation)
BLOCKS_TOL = 1e-3
BLOCKS_RATIO = 100
# of the eigenvectors that separate the states: mixing near degenerate ones is harmless, resolving them takes very long
BLOCKS_EIG_TOL = 1e-5
BLOCKS_MIN_SIZE = 1e-2  # of the part of an eigenvector other than the identity, relative to it: not noise


def NumberOfUnitEigenvalues(eps):
    """The number of the inverse correlation lengths eps (without that of the trivial eigenvalue) that are 0 up to the
    accuracy of the state, separated by a gap from the others: 0 for an injective iMPS, see InjectiveMPS. All of them if
    there are no others: a group that doesn't end within the computed eigenvalues (from 4 copies of a state)."""
    eps = np.sort(eps)
    if len(eps) > 0 and eps[-1] < BLOCKS_TOL:
        return len(eps)
    small = [i for i in range(1, len(eps)) if eps[i - 1] < BLOCKS_TOL
             and eps[i] > BLOCKS_RATIO * max(eps[i - 1], 0)]
    return small[-1] if small else 0


def _TransferMatrixWithoutIdentity(psi, S2):
    """
    The transfer matrix T of the right canonical iMPS psi without its trivial eigenvalue 1: T(X) - tr(S^2 X) 1, S2 = S^2 of
    the bond between unit cells, which only replaces that eigenvalue by 0. A second eigenvalue 1 is then the largest one.
    In T itself ARPACK can miss it: of exactly equal eigenvalues it finds one, and the others only from rounding errors,
    if the tolerance is small enough. E.g. Psi and Psi* in a real iMPS, two eigenvalues 1.
    """
    T = TransferMatrix(psi, psi, charge_sector=0, form="B")
    identity, weights = [T.initial_guess(diag).combine_legs(T.label_split, pipes=T.pipe) for diag in (1.0, S2)]
    T.flat_linop.npc_matvec = lambda X: T.matvec(X) - npc.inner(weights, X, axes="range", do_conj=True) * identity
    return T


def _CutBonds(psi, H):
    """
    The right canonical iMPS psi projected to the blocks in which H (legs vL, vL*), on the bond between unit cells, is
    positive, and to those in which it is negative: [(weight, iMPS), (weight, iMPS)]. The tensors take H to the other bonds,
    with the same value in each block. The iMPS are right canonical, but their S are only the weights of the virtual states
    if there are still copies in them.
    """
    Bs = [psi.get_B(i, form="B") for i in range(psi.L)]
    Hs = [None] * psi.L + [H]
    for i in reversed(range(1, psi.L)):
        H = npc.tensordot(Bs[i], Hs[i + 1], axes=["vR", "vL"])
        Hs[i] = npc.tensordot(H, Bs[i].conj(), axes=[["p", "vL*"], ["p*", "vR*"]])
    bonds = []  # the eigenvalues and eigenvectors of H and the weights of the eigenvectors, on the left of each site
    for i, H in enumerate(Hs[-1:] + Hs[1:-1]):
        h, V = npc.eigh(H)
        V.iset_leg_labels(["vL", "vR"])
        S2, weights = psi.get_SL(i) ** 2, np.zeros(len(h))
        for block, charges in zip(V._data, V._qdata):
            rows, cols = (leg.get_slice(q) for leg, q in zip(V.legs, charges))
            weights[cols] += S2[rows] @ np.abs(block) ** 2
        bonds.append((h, V, weights))
    parts = []
    for sign in (1, -1):
        Vs, Ss = [], []
        for h, V, weights in bonds:
            keep = sign * h > 0
            Vs.append(V.copy(deep=True))
            Vs[-1].iproject(keep, "vR")
            Ss.append(np.sqrt(weights[keep] / weights[keep].sum()))
        part = [npc.tensordot(npc.tensordot(V.conj(), B, axes=["vL*", "vL"]).ireplace_label("vR*", "vL"), V_next,
                              axes=["vR", "vL"]) for V, B, V_next in zip(Vs, Bs, Vs[1:] + Vs[:1])]
        h, _, weights = bonds[0]
        parts.append((weights[sign * h > 0].sum(),
                      MPS(psi.sites, part, Ss + Ss[:1], bc="infinite", form="B", unit_cell_width=psi.unit_cell_width)))
    return parts


class InseparableBlocks(ValueError):
    """ Eigenvalues of modulus 1 of the transfer matrix that are not of a direct sum: states that the translation by a unit
        cell permutes """


def SeparateBlocks(psi, n_eigs=BLOCKS_N_EIGS):
    """
    [(weight, state)] of the blocks of the iMPS psi, the largest weight first, if its virtual space splits into blocks B = B_1 +
    B_2 + ... (direct sum), as can happen in iDMRG that did not converge: several copies of the same state, or a superposition
    of different states. [(1, psi)] if psi is one state.
    The transfer matrix of a direct sum has an eigenvalue 1 per block, and per pair of equal blocks a pair of eigenvalues
    exp(+-i theta), all slightly below 1 numerically: huge "correlation lengths" that don't appear in the correlations of
    local operators of copies, and only add a constant to those of different states (long range order). ln(2) of the
    entanglement entropy of two equal blocks and half of their bond dimension are also of the copies only.
    A right eigenvector of eigenvalue 1 other than the identity is a combination of the projectors to the blocks: its
    Hermitian part, minus the identity part, is positive in some blocks and negative in the others. Both parts are split
    again until they are single states.
    n copies have n^2 eigenvalues of modulus 1, possibly more than n_eigs, and those computed can be only of pairs: such
    an eigenvector v maps one copy to another, and v v^dagger is the projector to a copy.
    """
    S2 = psi.get_SL(0) ** 2
    T = _TransferMatrixWithoutIdentity(psi, S2)
    eigs, vecs = T.eigenvectors(min(n_eigs, T.flat_linop.shape[0]), which="LM", tol=BLOCKS_EIG_TOL)
    order = np.argsort(-np.abs(eigs), kind="stable")
    eigs = np.asarray(eigs, dtype=complex)[order]
    n_unit = NumberOfUnitEigenvalues(-np.log(np.maximum(np.abs(eigs), 1e-300)))
    if n_unit == 0:
        return [(1.0, psi)]
    next_text = f"the next one has modulus {abs(eigs[n_unit])}" if n_unit < len(eigs) else "all the computed ones"
    print(f"    transfer matrix eigenvalues of modulus 1 besides the trivial one: {eigs[:n_unit]}, {next_text}")

    def without_identity(H):  # and its size
        H = H - npc.trace(H.scale_axis(S2, "vL")) * npc.eye_like(H, labels=["vL", "vL*"])
        return npc.norm(H.scale_axis(np.sqrt(S2), "vL")) * np.sqrt(len(S2)), H

    candidates, pair_candidates = [], []
    for eig, i in zip(eigs[:n_unit], order):
        v = vecs[i].split_legs().transpose(["vL", "vL*"])
        v = v / npc.norm(v)
        if abs(eig - 1) < np.sqrt(BLOCKS_TOL):
            for factor in (1, 1j):  # the Hermitian and the anti-Hermitian parts of v
                H = v * factor
                candidates.append(without_identity(H + H.conj().transpose(["vL", "vL*"])))
        else:
            v_conj = v.conj().ireplace_labels(["vL*", "vL"], ["b*", "a*"])  # of v[vL, vL*]: legs b*, a*
            H = npc.tensordot(v, v_conj, axes=["vL*", "a*"]).ireplace_label("b*", "vL*")
            pair_candidates.append(without_identity(H * len(S2)))  # v v^dagger, of the order of v
    size, H = max(candidates, key=lambda c: c[0], default=(0, None))
    if size < BLOCKS_MIN_SIZE and n_unit == len(eigs):
        size, H = max(pair_candidates, key=lambda c: c[0], default=(0, None))
    if size < BLOCKS_MIN_SIZE:
        raise InseparableBlocks("could not separate the blocks (states that the translation by a unit cell permutes)")
    blocks = []
    for weight, part in _CutBonds(psi, H):
        for part_weight, block in SeparateBlocks(part, n_eigs):
            if block is part:
                block.canonical_form()  # only now: for an iMPS of several copies it can give another state
            blocks.append((weight * part_weight, block))
    return sorted(blocks, key=lambda b: -b[0])


def _CompareBlocks(psi, blocks):
    """
    Whether the blocks of psi are copies of one state: the overlap per unit cell of each of them with the first one is 1 up to
    BLOCKS_TOL. The number of eigenvalues of modulus 1 alone doesn't tell: there are 4 for two copies and for four states.
    """
    first = blocks[0][1]
    overlaps = np.array([abs(first.overlap(block, understood_infinite=True)) for _, block in blocks[1:]])
    are_copies = bool(np.all(-np.log(overlaps) < BLOCKS_TOL))
    S_psi, S = (state.entanglement_entropy(bonds=[0])[0] for state in (psi, first))
    print(f"WARNING: the iMPS is a direct sum of {len(blocks)} {'copies of one state' if are_copies else 'DIFFERENT states'}, "
          f"not a single state with a long correlation length. Weights {[float(weight) for weight, _ in blocks]}, overlaps "
          f"per unit cell of the first with the others {overlaps}")
    print(f"    chi {psi.chi[0]} -> {first.chi[0]}, S {S_psi} -> {S}")
    return are_copies


def InjectiveMPS(psi):
    """
    psi if it is a single state, else the block of it with the largest weight (SeparateBlocks), with a warning that says
    whether the others are copies of it. psi if the blocks can't be separated. The energy is that of psi, not of the block.
    """
    try:
        blocks = SeparateBlocks(psi)
    except InseparableBlocks as error:
        print(f"WARNING: {error}")
        return psi
    if len(blocks) > 1 and not _CompareBlocks(psi, blocks):
        print("WARNING: what follows is only of the first of these states")
    return blocks[0][1]


def _SymmetricUnitarySqrt(W):
    """U = U^T with U U^T = W, for a matrix W that is symmetric and unitary up to small errors. The branch cut of the square
    root is in the largest gap between the eigenvalues, so that near degenerate ones always get near equal roots."""
    X, _, Y = np.linalg.svd((W + W.T) / 2)
    T, Z = scipy.linalg.schur(X @ Y, output="complex")  # T is diagonal, of a unitary matrix
    phases = np.angle(np.diag(T))
    ordered = np.sort(phases)
    gaps = np.append(ordered[1:], ordered[0] + 2 * np.pi) - ordered
    cut = ordered[np.argmax(gaps)] + np.max(gaps) / 2
    return (Z * np.exp(0.5j * ((phases - cut) % (2 * np.pi) + cut))) @ Z.conj().T


def RealMPS(psi):
    """
    The complex iMPS psi with real tensors if its state is real up to a phase per unit cell, else psi itself (the state breaks
    time reversal). A real state can come with complex tensors: a real iMPS of two copies of it with the phases
    exp(+-i theta / 2) has only complex projectors to one of them.
    If the complex conjugate tensors are those of the same state, B_i* = W_i^dagger B_i W_(i+1) with W_i unitary, the
    dominant eigenvector of the mixed transfer matrix. Then W^T = W or W^T = -W. With W_i = W_i^T = U_i U_i^T, the tensors
    U_i^dagger B_i U_(i+1) are real: only the basis of the bonds changes, not the state. If W^T = -W no basis gives real
    tensors, a real iMPS of the state needs twice the bond dimension: psi itself.
    """
    Bs = [psi.get_B(i, form="B") for i in range(psi.L)]
    psi_conj = psi.copy()
    for i, B in enumerate(Bs):
        psi_conj.set_B(i, B.unary_blockwise(np.conj), form="B")
    eta, W = TransferMatrix(psi_conj, psi, charge_sector=0, form="B").eigenvectors(1, which="LM")
    eta, W = eta[0], W[0].split_legs().transpose(["vL", "vL*"])
    print(f"    overlap per unit cell of the state with its complex conjugate: {abs(eta)}")
    if -np.log(abs(eta)) > BLOCKS_TOL:
        print("    the state breaks time reversal: complex tensors")
        return psi
    W = W / npc.norm(W.scale_axis(psi.get_SL(0), "vL"))  # W W^dagger = 1
    W_W_conj = npc.tensordot(W, W.unary_blockwise(np.conj), axes=["vL*", "vL"])  # 1 if W^T = W, -1 if W^T = -W
    symmetry = npc.trace(W_W_conj.scale_axis(psi.get_SL(0) ** 2, "vL")).real
    if symmetry < 0.5:
        print(f"    the state is real, but it has no real tensors at this bond dimension (W W* = {symmetry}): complex tensors")
        return psi

    Ws = [None] * psi.L + [W]
    for i in reversed(range(psi.L)):
        W = npc.tensordot(Bs[i], Ws[i + 1], axes=["vR", "vL"])
        Ws[i] = npc.tensordot(W, psi_conj.get_B(i, form="B").conj(), axes=[["p", "vL*"], ["p*", "vR*"]])
    assert all(leg.is_blocked() for W in Ws for leg in W.legs), "psi is not in the canonical form"
    Us = [W.unary_blockwise(_SymmetricUnitarySqrt) for W in Ws[:-1]]
    Us.append(Us[0] * np.exp(-0.5j * np.angle(eta)))  # Ws[0] = eta Ws[-1]
    real_Bs = [npc.tensordot(npc.tensordot(U.conj(), B, axes=["vL*", "vL"]), U_next, axes=["vR", "vL"])
               .ireplace_label("vL*", "vR").unary_blockwise(np.real) for U, B, U_next in zip(Us, Bs, Us[1:])]
    real_psi = MPS(psi.sites, real_Bs, [psi.get_SL(i) for i in range(psi.L)] + [psi.get_SL(0)], bc="infinite", form=None,
                   unit_cell_width=psi.unit_cell_width)
    real_psi.canonical_form()
    overlap = abs(real_psi.overlap(psi, understood_infinite=True))
    if -np.log(overlap) > BLOCKS_TOL:
        print(f"    the real tensors are of another state (overlap {overlap}): complex tensors")
        return psi
    print(f"    the state is real: real tensors, overlap per unit cell with the complex ones {overlap}")
    return real_psi


def CutBlocks(psi):
    """
    The iMPS psi as an initial state of DMRG: one copy of the state if psi is several copies of it, psi itself if it is a single
    state. A ValueError if it is a superposition of different states (e.g. of the two chiralities), or of states that can't be
    separated: which of them to keep is not for the code to choose.
    The copy of a real psi stays real if possible (RealMPS): complex tensors take twice the memory and more time.
    """
    if psi.bc != "infinite":
        raise ValueError(f"only an infinite MPS can be cut into blocks, not a {psi.bc} one")
    blocks = SeparateBlocks(psi)
    if len(blocks) == 1:
        print("the iMPS is a single state, nothing to cut")
        return psi
    if not _CompareBlocks(psi, blocks):
        raise ValueError("the iMPS is a superposition of different states, not copies of one state: not cut. For one of two "
                         "chiralities, start the DMRG from a complex state (<initial state>_complex)")
    block = blocks[0][1]
    if block.dtype.kind == "c" and psi.dtype.kind != "c":
        block = RealMPS(block)
    return block
