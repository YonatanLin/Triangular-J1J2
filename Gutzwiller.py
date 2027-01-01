import pickle

import numpy as np
from numpy import sqrt, pi
from numpy.linalg import eigh
import matplotlib.pyplot as plt

import tenpy
import tenpy.linalg.np_conserved as npc
from tenpy import networks
from tenpy.linalg.truncation import TruncationError
from tenpy.models.model import CouplingMPOModel
from tenpy.networks.mpo import MPO
from tenpy.tools.params import asConfig
from tenpy.networks.site import FermionSite, SpinHalfSite

import temfpy
from temfpy import slater
import temfpy.gutzwiller as gutz
from temfpy.utils import HT

from TryingTemfpy import local
from Noninteracting import PiFluxBandStructure
from WaveFunctionProperties import (plot_structure_factor, ComputeMomentumSpaceStructureFactor,
                                    CalculateSpinSpinCorrelations, plot_scalar_spin_chirality, SpinComponentsOutput,
                                    WrapAroundCylinder)
from ResultsIO import MPS_LATTICE_FILE
from iMPSCanonicalForm import CanonicalFormInfinite2, CheckSameState
from Main import (AbsMagzFromNormMagz, BuildTriangularLattice, TriangularXC, LxInfiniteMPSCorrelations,
                  CreateGutzwillerCaseDir, CreateKagomeGutzwillerCaseDir, PlotLattice, PrintCouplings, ImshowMatrix, SaveSimulationOutput,
                  calculateStructureFactorAtSpecialPoints, getTriangularLatticeSpecielBzPoints, KagomeSpecialBzPoints,
                  BuildKagomeLattice, PlotKagomeBrillouinZone, glob_results_dir, code_dir, meetings_dir,
                  model_type_dirac, model_type_Z2, pauli_x, pauli_y, pauli_z, ResolveJastrowTrotterRes,
                  ResolveVirtualParity, VirtualParitiesToRun, RemovedSitesDisabled, GUTZ_METHOD_TEMFPY, GUTZ_METHOD_FACTORIZED,
                  ResolveSectorChiMax, IMPS_LX_FACTOR_DEFAULT, Z2_NEMATIC_BONDS, Z2_NEMATIC_BOND_DEFAULT,
                  model_type_Z2_pi_A, model_type_Z2_pi_B, model_type_CSL, FACT_GUESS_LX_DEFAULT,
                  FACT_GUESS_SECTOR_CHI_DEFAULT, FACT_GUESS_CHI_DEFAULT, FactGuessCells, FactGuessChiCaps, FactGuessDirTag)

svd_min_slater_default = 5e-7
jastrow_default_total_trunc = 1.e-5

Lx_short_factor_temfpy_iMPS = IMPS_LX_FACTOR_DEFAULT   # the iMPS_Lx_factor input default

# initial guess of the factorized iMPS fit (FactorizedGutzwillerProjectionInfinite): the bulk unit cell of the factorized
# projections of finite cylinders with at least this many columns (and one unit cell more), with the sector and
# projected bond dimensions capped by these; the defaults of the fact_guess_Lx, fact_guess_sector_chi and
# fact_guess_chi inputs (Main.FactGuessCells, Main.FactGuessChiCaps)
factorized_guess_min_Lx = FACT_GUESS_LX_DEFAULT
# (YC6 flux 1, fit at 128 / 256: guess caps 64 / 256 instead of 32 / 128 halve the MPS_to_iMPS error, cost 6x the
# time and do not change the sweeps of the fit)
factorized_guess_sector_chi_max = FACT_GUESS_SECTOR_CHI_DEFAULT
factorized_guess_chi_max = FACT_GUESS_CHI_DEFAULT

# default Jastrow bond dimension cap, relative to the maximal chi of the projected state before the Jastrow
jastrow_chi_max_default_factor = 1.1

# convergence tolerance of tenpy's canonical_form_infinite2 fixed point iteration (default 1e-15). The iteration
# error has a floating point floor that grows with chi (~1e-15 at chi ~1000), so the default can be unreachable and
# the loop then runs its 10^4 iterations; it otherwise converges within a few iterations, far below this tolerance
iMPS_canonical_form_tol = 1e-12

paulis = np.asarray([pauli_x, pauli_y, pauli_z])

def parity_mask(leg, parity=0):
    mask = (leg.to_qflat() % 2 == parity % 2).ravel()
    return mask

def SetZeroTensorChargesInGutzwillerWavefunction(psi, abs_magz):
    charges = np.array([psi.get_B(i).qtotal[0] for i in range(psi.L)])
    print("charges: ", charges)
    print("last tensor charges: ", psi.get_B(psi.L-1).qtotal)
    assert (np.all(charges[:-1] == 0) and charges[-1] == psi.L + 2 * abs_magz) #factor of two over magnetization becasue a site with up spin has occupation of 2
    spin_site = networks.SpinHalfSite("Sz")
    spin_leg = spin_site.leg
    chinfo_s = spin_leg.chinfo
    for idx, B in enumerate(psi._B):
        leg_vL, leg_p, leg_vR = [B.get_leg(label) for label in ["vL", "p", "vR"]]
        leg_p.chinfo = chinfo_s
        leg_p.charges = spin_leg.charges
        new_qtot = 0
        leg_vL.chinfo = chinfo_s
        if idx == 0:
            leg_vL.charges -= idx
        if idx == len(psi._B) - 1:
            new_qtot = 2 * abs_magz
        leg_vR.chinfo = chinfo_s
        if idx != len(psi._B) - 1:
            leg_vR.charges -= idx + 1

        B_modified_charge = tenpy.Array.from_ndarray(B.to_ndarray(), [leg_vL, leg_p, leg_vR], qtotal=[new_qtot],
                                                     labels=["vL", "p", "vR"])
        psi._B[idx] = B_modified_charge



def iMPSAbrikosov(mps, norm_magz):
    conserved_fermion = mps.sites[0].conserve
    assert(conserved_fermion == "N")
    conserved_spin = "Sz"

    spin_site = networks.SpinHalfSite(conserved_spin)

    # need to change charges to keep original virtual legs charges, otherwise for infinite mps the charges on the leftmost
    # and rightmost legs don't agree, breaking unitcell periodicity
    #chinfo = npc.ChargeInfo([1])
    #modified_spin_leg = npc.LegCharge.from_qflat(chinfo, [[0], [2]])
    #spin_site.change_charge(modified_spin_leg)

    spin_leg = spin_site.leg
    chinfo_s = spin_leg.chinfo
    mps.group_sites(2)
    abs_magz = AbsMagzFromNormMagz(norm_magz, mps.L)

    # can take _B[0] because the physical charge is the same on every tensor
    mask_p = parity_mask(mps._B[0].get_leg("p"))

    for idx, B in enumerate(mps._B):
        B.legs[B.get_leg_index("p")] = B.get_leg("p").to_LegCharge()

        # mask_vL = parity_mask(B.get_leg("vL"))
        # passing B.total to parity max for iMPS
        # mask_vR = parity_mask(B.get_leg("vR"), B.qtotal)

        # B.iproject([mask_vL, mask_p, mask_vR], ["vL", "p", "vR"])
        B.iproject([mask_p], ["p"])

        if conserved_spin == "Sz":
            B.chinfo = chinfo_s

            leg_vL, leg_p, leg_vR = [B.get_leg(label) for label in ["vL", "p", "vR"]]

            leg_p.chinfo = chinfo_s
            leg_p.charges = spin_leg.charges

            leg_vL.chinfo = chinfo_s
            #leg_vL.charges -= idx

            leg_vR.chinfo = chinfo_s
            # leg_vR.charges -= idx + 1

        else:  # None
            B = B.drop_charge(charge="parity_N", chinfo=chinfo_s)

    SetZeroTensorChargesInGutzwillerWavefunction(mps, abs_magz)

    mps.chinfo = chinfo_s
    mps.grouped = 1
    mps.sites = [spin_site] * mps.L

    mps.form = [None] * mps.L

    # need to define mps._S for canonical form, taking a vector of ones since canonical form shouldn't use the values anyway,
    # just the shapes (?)
    # mps._S = [None] * (mps.L + 1)
    S = []
    for i in range(mps.L):
        B = mps._B[i]
        S += [np.ones(B.to_ndarray().shape[0])]
    mps._S = S

    debug = False
    if debug:
        for i in range(len(mps._B)):
            B0_array = mps._B[i].to_ndarray()
            mps_vL_qflat = mps._B[i].get_leg("vL").to_qflat()
            mps_p_qflat = mps._B[i].get_leg("p").to_qflat()
            mps_vR_qflat = mps._B[i].get_leg("vR").to_qflat()
            B0_charge = mps._B[i].qtotal[i]
            for i, ch_i in enumerate(mps_vL_qflat):
                for j, ch_j in enumerate(mps_p_qflat):
                    for k, ch_k in enumerate(mps_vR_qflat):
                        if abs(B0_array[i, j, k]) > 1e-15:
                            assert (B0_charge == (ch_i[0] + ch_j[0] - ch_k[0]))

    # Transform into right canoncial form
    mps.canonical_form()


def iMPSAbrikosovPH(psi, virtual_parity):
    """
        In place Gutzwiller projection of the particle-hole rotated Abrikosov fermion iMPS psi, keeping the virtual
        bond charges of fermion number parity virtual_parity. The projection conserves the bond parity, so the projected
        iMPS splits into an even and an odd sector. The bond charge is N_left - round(<N_left>) (temfpy C_to_iMPS 'auto'
        offset), so at zero magnetization virtual_parity = 1 is the sector with half-integer spin on each half-infinite
        cylinder, i.e. a spinon at each end at infinity (doubly degenerate Schmidt values).
        Raises RuntimeError if the canonical form is not the projected state (CheckSameState).
    """
    # temfpy 0.3.2 abrikosov_ph leaves the last tensor's vR charges unshifted for infinite MPS, fixed in 0.3.3
    assert tuple(int(v) for v in temfpy.__version__.split(".")[:3]) >= (0, 3, 3), \
        f"infinite abrikosov_ph needs temfpy >= 0.3.3, found {temfpy.__version__}"
    gutz.abrikosov_ph(psi, inplace=True, parity=virtual_parity, return_canonical=False)
    psi_input = psi.copy()
    psi.canonical_form_infinite1()
    # tenpy's canonical_form_infinite2 with a capped, logged fixed point loop (identical when it converges within the
    # cap), retried with a larger Krylov space and at most a bounded relaxed tolerance when it stalls
    CanonicalFormInfinite2(psi, iMPS_canonical_form_tol)
    CheckSameState(psi, psi_input)


def isEdgeMode(abs_state, side, eps=0.01):
    n_sites = abs_state.shape[0]
    assert(abs(np.sum(abs_state ** 2) - 1) < 2e-14)

    if side == "L":
        abs_state_right = abs_state[(n_sites // 2):] ** 2
        return (sum(abs_state_right) < eps)
    else:
        abs_state_left = abs_state[0:(n_sites // 2)] ** 2
        return (sum(abs_state_left) < eps)



def SeparateZeroModesBySide(zero_modes, side_tol=0.01):
    """
        The zero modes (orthonormal columns, one spin block) rotated to modes at one end of the cylinder each, and their
        sides, "L" or "R" (by the MPS index halves). They are degenerate, so eigh returns arbitrary combinations of
        the modes at the two ends (e.g. XC with Ly = 3 and flux 1, two modes per end and spin): the rotation diagonalizes
        the weight on the left half. The span of the modes of each side, so the state that fills them, does not depend
        on the combinations of eigh. Raises if a mode has a weight above side_tol on the other half.
    """
    left = np.arange(zero_modes.shape[0]) < zero_modes.shape[0] // 2
    w_left, U = eigh(HT(zero_modes[left]) @ zero_modes[left])
    assert np.all(np.minimum(np.abs(w_left), np.abs(1 - w_left)) < side_tol), \
        (f"the zero modes are not separated to the two ends of the cylinder (weights on the left half "
         f"{np.round(w_left, 4)}), it is too short")
    return zero_modes @ U, ["L" if w > 0.5 else "R" for w in w_left]


def GetCircumferenceMomentum(psi, lat, spin_parity=None, tol=1e-8):
    """
    Momentum k_y (in (-pi, pi], per lattice step a2 around the cylinder) of a single particle eigenstate psi,
    defined by psi(x, y + 1, u) = exp(i k_y) psi(x, y, u). Only translations around the cylinder are used: x is open,
    and the Landau gauge of MonopoleCondensatePiFluxModel depends on x only, so T_y is a symmetry.
    The ratio is taken over the interior bonds y -> y + 1 for y < Ly - 1 only, so an external flux on the seam bonds
    is accounted for automatically: k_y then sits on the shifted grid (2 pi n - flux) / Ly (the up spinons; + flux for
    the particle-hole transformed down spins).
    psi is either a vector over all lattice sites (MPS ordering), or over one spin block (H[p::2, p::2]), in which
    case spin_parity = p must be given. For particle-hole transformed down spins the momentum is that of the hole,
    i.e. minus the momentum of the corresponding down spinon.
    Degenerate eigenvectors from eigh can be arbitrary mixtures of different k_y; then psi is not a T_y eigenstate
    and a ValueError is raised.
    Returns (k_y, residual), residual = ||psi(y+1) - exp(i k_y) psi(y)|| over the interior bonds.
    """
    N_sites = lat.N_sites
    if psi.shape[0] == N_sites:
        mps_indices = np.arange(N_sites)
    else:
        assert spin_parity is not None and psi.shape[0] == N_sites // 2, "specify spin_parity for a spin block vector"
        mps_indices = np.arange(spin_parity, N_sites, 2)
    Lx, Ly = lat.Ls
    n_u = len(lat.unit_cell_positions)
    psi_lat = np.zeros((Lx, Ly, n_u), dtype=np.complex128)
    for i, j in enumerate(mps_indices):
        x, y, u = lat.mps2lat_idx(j)
        psi_lat[x, y, u] = psi[i]
    psi_y, psi_y_plus_1 = psi_lat[:, :-1, :], psi_lat[:, 1:, :]
    norm = np.sum(np.abs(psi_y) ** 2)
    assert norm > 1e-12, "psi has no weight on the interior bonds"
    phase = np.vdot(psi_y, psi_y_plus_1) / norm
    k_y = np.angle(phase)
    residual = np.linalg.norm(psi_y_plus_1 - np.exp(1j * k_y) * psi_y) / np.sqrt(norm)
    if residual > tol:
        raise ValueError(f"psi is not a T_y eigenstate (residual {residual:.2e}), "
                         f"probably a mixture within a degenerate subspace")
    return k_y, residual


def GetEigenvectorsForCorrelationMatrixArbitraryOccupation(H, N, psi_support_per_spin, zero_energy_tol, num_zero_modes,
                                                           indices_to_remove = None):
    H_up = H[0::2, 0::2]
    H_down = H[1::2, 1::2]
    e_up, v_up = eigh(H_up)
    e_down, v_down = eigh(H_down)
    v_up, e_up = v_up[:, 0:N // 2], e_up[0:N // 2]
    v_down, e_down = v_down[:, 0:N // 2], e_down[0:N // 2]
    eigendata_per_spin = {"up": (v_up, e_up), "down": (v_down, e_down)}
    if indices_to_remove is None:
        indices_to_remove = {}
        # assert (np.all(np.abs(e_up[-2:]) < zero_energy_tol) and np.all(np.abs(e_down[-2:]) < zero_energy_tol))
        for spin in ["up", "down"]:
            v_spin, e_spin = eigendata_per_spin[spin]
            zero_modes_indices = np.arange(e_spin.shape[0] - num_zero_modes // 2, e_spin.shape[0])
            assert np.all(np.abs(e_spin[zero_modes_indices]) < zero_energy_tol)
            v_spin[:, zero_modes_indices], sides = SeparateZeroModesBySide(v_spin[:, zero_modes_indices])
            indices_to_remove[spin] = [i for i, side in zip(zero_modes_indices, sides)
                                       if side == psi_support_per_spin[spin]]
    else:
        assert psi_support_per_spin is None, "over specification of orbitals to remove"

    for spin in ["up", "down"]:
        v_spin, e_spin = eigendata_per_spin[spin]
        v_spin = np.delete(v_spin, indices_to_remove[spin], axis=1)
        e_spin = np.delete(e_spin, indices_to_remove[spin])
        eigendata_per_spin[spin] = (v_spin, e_spin)

    v = np.zeros((H.shape[0], eigendata_per_spin[spin][1].shape[0] + eigendata_per_spin[spin][1].shape[0]),
                 dtype=v_up.dtype)
    e = np.zeros(v.shape[1])
    for parity, spin in [(0, "up"), (1, "down")]:
        v[parity::2, parity::2] = eigendata_per_spin[spin][0]
        e[parity::2] = eigendata_per_spin[spin][1]
    return v, e


def TestGetEigenvectorsForCorrelationMatrixArbitraryOccupation(load=False):
    if not load:
        random_mat = np.random.rand(10, 10)
        H_up = random_mat + np.transpose(random_mat)
        H_down = (-1) * H_up
        H = np.zeros((20, 20))
        H[0::2, 0::2] = H_up
        H[1::2, 1::2] = H_down
    else:
        H = np.loadtxt("test_mat.csv", dtype=np.float64)

    filling = 12
    v_block_diag, e_block_diag = (
        GetEigenvectorsForCorrelationMatrixArbitraryOccupation(H, filling, None, 0,
                                                 0, indices_to_remove={"up":-1, "down":-2}))
    assert(v_block_diag.shape[1] == filling - 2)
    e_full_diag, v_full_diag = eigh(H)
    for i, ei in enumerate(e_block_diag):
        vi = v_block_diag[:,i]
        Hvi = H @ vi
        eigenvalue_condition = np.min(np.abs(e_full_diag - e_block_diag[i])) < 5e-14 # ei is an eigenvalue
        eigenvector_condition = np.max(np.abs(Hvi - ei * vi)) < 5e-14 # vi is an eigenvector with eigenvalue ei
        if not eigenvalue_condition or not eigenvector_condition: # failed
            np.savetxt('test_mat.csv', H)
        assert(eigenvector_condition), "bad eigenvectors from block diagonalization"
        assert(eigenvalue_condition), "bad eigenstates from block diagonalization"
    print("success")
    return


def CorrelationMatrixArbitraryOccupation(H, N, psi_support_per_spin, zero_energy_tol, num_zero_modes,
                                         indices_to_remove=None):
    assert(N % 2 == 0)
    v, e = GetEigenvectorsForCorrelationMatrixArbitraryOccupation(H, N, psi_support_per_spin, zero_energy_tol,
                                                                  num_zero_modes, indices_to_remove=indices_to_remove)
    if indices_to_remove is None:
        assert(v.shape[1] == N - num_zero_modes // 2 and e.shape[0] == N - num_zero_modes // 2), "wrong occupation"
        assert(np.sum(np.abs(e) < zero_energy_tol) == num_zero_modes // 2)
    C = v @ HT(v)

    if np.iscomplexobj(C) and np.allclose(C.imag, 0.0, rtol=0, atol=1e-14):
        C = C.real  # eliminate zero imaginary parts
    return C, N


def CreateHamiltonianMatrixFromCouplingsList(model, N_sites, dtype=np.float64):
    couplings_list = model.all_coupling_terms().to_TermList()
    onsite_list = model.all_onsite_terms().to_TermList()
    H = np.zeros((N_sites, N_sites), dtype=dtype)
    for coupling in couplings_list:
        strength = coupling[1]
        site1 = coupling[0][0][1]
        site2 = coupling[0][1][1]
        # accumulate: on narrow cylinders different bonds can connect the same pair of sites
        if "Cd" in coupling[0][0][0]:
            H[site1, site2] += strength
        else:
            H[site2, site1] += strength
    for onsite_term in onsite_list:
        site = onsite_term[0][0][1]
        op = onsite_term[0][0][0]
        assert(op == 'N')
        strength = onsite_term[1]
        H[site, site] += strength
    assert (np.abs(H - np.conj(np.transpose(H))) < 1e-15).all()
    return H


def FreeFermionSpinCorrelations(C, particle_hole):
    """
    input: two-fermions spatial correlation matrix C, corresponding to a quadratic Hamiltonian
    :return: spin-spin correlations, where the spin operator is expressed as a fermion bilinear contracted with Pauli
    matrices
    """
    C_up = C[0::2, 0::2]
    if particle_hole:
        C_down = np.eye(C_up.shape[0]) - np.transpose(C[1::2, 1::2])
    else:
        C_down = C[1::2, 1::2]

    assert(np.max(np.abs(C_up - HT(C_up))) < 1e-14), "C_up should be hermitian"
    assert (np.max(np.abs(C_down - HT(C_down))) < 1e-14), "C_down should be hermitian"
    assert(C_up.shape == C_down.shape)

    G = np.zeros((C_up.shape[0], C_up.shape[1], 2), dtype=np.complex128)
    G[:, :, 0] = C_up
    G[:, :, 1] = C_down

    n = G.shape[0]

    if G.shape != (n, n, 2):
        raise ValueError(f"G must have shape (n, n, 2), got {G.shape}")

    # --- Mean (disconnected) part: <S^a_i> <S^b_j> ---
    # <S^a_i> = (1/2) sum_sigma sigma^a_{sigma,sigma} G^sigma_{ii}
    diag_pauli = np.einsum('aii->ai', paulis)  # (3, 2):  sigma^a_{s,s}
    G_ii = np.einsum('iis->si', G)  # (2, n):  G^s_{ii}
    S_mean = 0.5 * np.einsum('as,si->ai', diag_pauli, G_ii)  # (3, n)

    disconnected = np.einsum('ai,bj->abij', S_mean, S_mean)  # (3,3,n,n)

    # --- Connected (exchange) part ---
    # term2[i,j,s'] = delta_ij - G^{s'}_{ji}
    delta_ij = np.eye(n)[:, :, None]  # (n, n, 1)
    G_ji = np.transpose(G, (1, 0, 2))  # G_ji[i,j,s'] = G[j,i,s']
    term2 = delta_ij - G_ji  # (n, n, 2)

    # connected[a,b,i,j] = 1/4 * sum_{s,s'} P[a,s,s'] P[b,s',s] G[i,j,s] term2[i,j,s']
    connected = 0.25 * np.einsum(
        'ast,bts,ijs,ijt->abij', paulis, paulis, G, term2
    )

    total_spin_spin_tensor = disconnected + connected
    spin_spin_correlations = np.einsum('iiab->ab', total_spin_spin_tensor) #sum_{s,s} C[s,s,i,j]
    return spin_spin_correlations


def PlotModelHoppingsByPhase(model, ax, linewidth_min=0.4, linewidth_max=3.0, plot_sites=True,
                             plot_order=False, add_colorbar=True, max_bond_length=None):
    couplings_list = model.all_coupling_terms().to_TermList()
    lat = model.lat
    basis_vectors = np.asarray(lat.basis, dtype=float)
    unit_cell_positions = np.asarray(lat.unit_cell_positions, dtype=float)

    def site_position(site_mps_index):
        lat_idx = lat.mps2lat_idx(site_mps_index)
        return np.dot(np.asarray(lat_idx[:2], dtype=float), basis_vectors) + unit_cell_positions[lat_idx[-1], :]

    # Build unique undirected hoppings using Hamiltonian matrix elements H_ij.
    hoppings = {}
    for coupling in couplings_list:
        op1 = coupling[0][0][0]
        i = coupling[0][0][1]
        j = coupling[0][1][1]
        t = coupling[1]
        if "Cd" not in op1:
            i, j = j, i
        key = (min(i, j), max(i, j))
        if key in hoppings:
            continue
        hoppings[key] = (i, j, t)

    if len(hoppings) == 0:
        return

    abs_vals = np.asarray([np.abs(hoppings[key][2]) for key in hoppings], dtype=float)
    abs_min = float(np.min(abs_vals))
    abs_max = float(np.max(abs_vals))

    #color1 = "#000033"  # Very Deep Navy
    #color2 = "#FFFF00"  # Bright Yellow
    cyclic_colors = ["#440154", "#22a884", "#fde725", "#440154"]
    line_cmap = plt.cm.colors.LinearSegmentedColormap.from_list("color_map", cyclic_colors)

    for key in hoppings:
        i, j, t = hoppings[key]
        p1 = site_position(i)
        p2 = site_position(j)
        if max_bond_length is not None and np.linalg.norm(p2 - p1) > max_bond_length:
            continue # bonds across a periodic boundary

        theta = np.mod(np.angle(t), 2.0 * np.pi)
        if(abs(theta - 2*pi) < 1e-12):
            theta = 0
        phase01 = theta / (2.0 * np.pi)
        color = line_cmap(phase01)  # 0 -> blue, 2pi -> red

        if abs(abs_max - abs_min) > 1e-15:
            width = linewidth_min + (np.abs(t) - abs_min) * (linewidth_max - linewidth_min) / (abs_max - abs_min)
        else:
            width = 0.5 * (linewidth_min + linewidth_max)

        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=color, linewidth=width, solid_capstyle='round')

    if plot_sites:
        lat.plot_sites(ax)
    if plot_order:
        lat.plot_order(ax)
    lat.plot_basis(ax, origin=-0.5 * (lat.basis[0] + lat.basis[1]))
    ax.set_aspect('equal')

    if add_colorbar:
        norm = plt.Normalize(vmin=0.0, vmax=2.0 * np.pi)
        sm = plt.cm.ScalarMappable(cmap=line_cmap, norm=norm)
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax, pad=0.02)
        cbar.set_label(r"phase $\theta$")
        cbar.set_ticks([0.0, np.pi, 2.0 * np.pi])
        cbar.set_ticklabels(["0", r"$\pi$", r"$2\pi$"])


def DeterminePiFluxCoupling(x, y, dx, dy, basis_vectors):
    assert((basis_vectors[0][:] == [1.0, 0.0]).all())
    assert ((np.abs(basis_vectors[1][:] - [0.5, sqrt(3) / 2.]) < 1e-15).all())
    if dx == 1 and dy == 0:
        return 1.0
    elif dx == 0 and dy == 1:
        if x % 2 == 0:
            return -1.0
        return 1.0
    else:
        assert(dx == -1 and dy == 1)
        if x % 2 == 0:
            return 1.0
        return -1.0


def getPhysicalVectorFromLatticeVector(lat, u1, u2, dr):
    basis_vectors = np.asarray(lat.basis, dtype=float)
    dy = (lat.unit_cell_positions[u2][1] - lat.unit_cell_positions[u1][1]) + (np.dot(dr, basis_vectors))[1]
    dx = (lat.unit_cell_positions[u2][0] - lat.unit_cell_positions[u1][0]) + (np.dot(dr, basis_vectors))[0]
    return dx, dy


def getParticleHoleHoppingSign(ind):
    return 1 - 2*(ind % 2)


def PeriodicLandauGaugePhases(lat, Lx_cell, monopole_Q, particle_hole):
    """
    Phases g_j = exp(-i theta_j) of the U(1) gauge transformation c_j -> g_j c_j that maps the open-cylinder
    Landau gauge of MonopoleCondensatePiFluxModel (y-bond phase exp(-i dphi x), not Lx_cell-periodic) to a gauge
    that is periodic under x -> x + Lx_cell (the magnetic unit cell). theta_j = s_j * dphi * Lx_cell * y * floor(x / Lx_cell),
    with s_j = +1 for up spinons and -1 for particle-hole transformed down spinons. This is needed for the iMPS
    construction: without it, the right environments of the short and long chains differ by a large gauge transformation
    (a k_y boost by 2 pi Q / Ly), making their Schmidt vectors orthogonal. After Gutzwiller projection it is a pure
    on-site phase (both f_up and f_down pick up exp(i theta)), so the physical spin state is unchanged.
    Use as C -> g[:, None] * C * g.conj()[None, :].
    """
    Ly = lat.Ls[1]
    dphi = monopole_Q * 2 * pi / (Lx_cell * Ly)
    theta = np.zeros(lat.N_sites)
    for j in range(lat.N_sites):
        x, y, u = lat.mps2lat_idx(j)
        s = getParticleHoleHoppingSign(u) if particle_hole else 1
        theta[j] = s * dphi * Lx_cell * y * (x // Lx_cell)
    return np.exp(-1j * theta)


class MeanFieldSpinonModel(CouplingMPOModel):
    def init_H_from_terms(self):
        if(self.init_MPO):
            super().init_H_from_terms()


class MonopoleCondensatePiFluxModel(MeanFieldSpinonModel):
    """
        Dirac pi flux ansatz (NN real hoppings, pi flux in half of the triangles) on the triangular cylinder, with an
        optional monopole flux monopole_Q, flux (in units of pi) through the cylinder, and the optional
        nnn_pairing (Delta^NNN of Iqbal et al.): the NNN singlet pairing that turns it into the gapless Z2{pi}B
        ansatz (AddNNNPairing; YC, particle-hole representation, flux 0 or 1), or the optional onsite_pairing (zeta of
        Iqbal et al.): the on-site singlet pairing of the gapped Z2{pi}A ansatz (AddOnsitePairing; YC, particle-hole
        representation, flux 0 or 1). The two belong to different PSGs (No. 18 and No. 20 of Lu), together they break
        lattice symmetries, so at most one of them is nonzero. The optional nn_pairing is the NN singlet pairing of the
        nematic descendant of No. 18 (AddNNPairing; non helical YC, particle-hole representation, flux 0 or 1), with
        or without nnn_pairing and circ_hopping. The optional nnn_hopping is the nematic NNN hopping of
        the U(1) ansatz (AddNNNHopping; non helical YC, no monopole flux), so only without the NN and NNN pairings;
        circ_hopping is the other nematic amplitude allowed up to NNN, the hopping on the e2 bonds around the YC
        cylinder. With onsite_pairing the two are the nematic descendant of No. 20, which has the hoppings of the U(1)
        ansatz and no other pairing up to NNN (PSG/nematic_psg.py, part E).
        The optional csl_theta (theta, in units of pi) is the staggered flux of the chiral spin liquid of Yang et al.,
        PRL 137, 106502 (2026), their [theta, pi - theta] state H = -t sum_<ij> e^{i phi_ij} f^dag_i f_j + h.c., with the
        anticlockwise sum of phi equal to theta in the down triangles and pi - theta in the up ones. In the gauge of their
        Fig. 1b, that of the hoppings here (with their overall -t in the signs), a spinon hopping along +e1 gets
        e^{-i theta} and the other bonds don't change. So the rhombi keep their flux pi, and flux is that of the straight
        ring of e2 bonds. The other rings have another one, by the triangles in between, and the Dirac points move to
        k.e2 = +-pi / 2 - theta / 3. The ring momenta are k.e2 = (2 pi n - pi flux) / Ly, so the Dirac points see the flux
        flux - csl_theta Ly / 3, and flux = 0 and 1 are not symmetric points any more. To change theta alone, take
        flux = flux(theta = 0) + csl_theta Ly / 3 (proof: PSG/csl_dirac_flux.tex; the gauge with theta / 3 on each bond of
        the triangles does it by itself). theta breaks time reversal, gaps the Dirac nodes
        (gap 4 sqrt(3) sin(|theta| / 3) up to |theta| = pi / 2) and gives the occupied band of each spin a Chern number
        +-1, opposite for theta and -theta. The scalar chirality of the anticlockwise triangles has the sign of theta.
        theta -> -theta with flux -> -flux is complex conjugation (test_chiral_spin_liquid.py). Non helical YC, without a
        monopole flux and without the other optional terms.
    """
    def init_terms(self, model_params):
        plus_hc = True
        init_MPO = model_params["init_H_MPO"]
        monopole_Q = model_params["monopole_Q"]
        flux = model_params["flux"] * pi
        particle_hole = model_params["particle_hole"]
        self.init_MPO = init_MPO
        # nematic NNN hopping of the U(1) Dirac ansatz (AddNNNHopping)
        self.nnn_hopping = float(model_params.get("nnn_hopping", 0.0))
        # magnitude of the hopping on the YC bonds around the cylinder (e2), relative to the e1, e2 - e1 bonds
        circ_hopping = float(model_params.get("circ_hopping", 1.0))
        # staggered flux theta of the chiral spin liquid, in units of pi
        self.csl_theta = float(model_params.get("csl_theta", 0.0))
        self.ring_flux = float(model_params["flux"])   # in units of pi
        lat = self.lat
        bc = lat.boundary_conditions
        # the flux per unit cell of the Lx x Ly cylinder (not N_sites / unit cell size, which is smaller with removed
        # sites, see Main.ParseRemovedSites, while the flux per plaquette of the remaining ones stays the same)
        dphi = monopole_Q * 2 * pi / np.prod(lat.Ls)
        geometry = "XC" if isinstance(lat, TriangularXC) else "YC"
        YC = (geometry == "YC")
        if particle_hole:
           if YC:
               assert(len(lat.unit_cell_positions) == 2), "wrong unit cell size for spinfull model"
           else:
               assert (len(lat.unit_cell_positions) == 4), "wrong unit cell size for spinfull model"


        assert(monopole_Q == round(monopole_Q))
        # helical YC cylinder: bc[1] is the shift helical_bc_shift. The x-dependent pi flux gauge keeps the fluxes of
        # the plaquettes on the helical seam, the Landau gauge of the monopoles doesn't
        assert(bc[1] == "periodic" or (YC and bc[1] == helical_bc_shift))
        helical = (bc[1] != "periodic")
        if helical:
            assert monopole_Q == 0, "monopole flux is not implemented for the helical cylinder"
        if not YC:
            assert (abs(dphi) < 1e-15)
        assert circ_hopping == 1.0 or (YC and not helical), \
            "the hopping anisotropy is implemented for the (non helical) YC cylinder, whose e2 bonds go around it"

        Lx, Ly = lat.Ls[0], lat.Ls[1]
        bc_x, bc_y = bc[0], bc[1]

        nys, nxs = np.arange(0, Ly), np.arange(0, Lx)
        y_coors, x_coors = np.meshgrid(nys, nxs) # first coordinate of the matrix (row) is the x coordinate
        strength_x = np.ones((Lx, Ly), dtype=np.complex128)
        if self.csl_theta != 0.0:
            assert YC and not helical, "the chiral spin liquid ansatz is implemented for the (non helical) YC cylinder"
            assert monopole_Q == 0, "the chiral spin liquid ansatz is not implemented with a monopole flux"
            others = {"circ_hopping": 1.0, "nnn_hopping": 0.0, "nnn_pairing": 0.0, "nn_pairing": 0.0,
                      "onsite_pairing": 0.0}
            assert all(float(model_params.get(name, value)) == value for name, value in others.items()), \
                f"the chiral spin liquid ansatz is not implemented with any of {list(others)}"
            # the coupling is c^dag_r c_(r + e1), a hop along -e1, against the blue arrows of Fig. 1b of Yang et al.
            strength_x *= np.exp(1j * pi * self.csl_theta)
        if YC:
            strength_y = np.exp(-1j * dphi * x_coors) * (1 - 2 * ((x_coors + 1) % 2))
            strength_diag = strength_y * np.exp(-1j * (dphi / 2))
        else:
            strength_y = 1 - 2 * ((x_coors + y_coors) % 2)
            strength_diag = (-1) * strength_y

        if bc_x == "periodic":
            if YC:
                strength_x[-1, :] *= np.exp(1j * dphi * y_coors[-1, :] * Lx) # x bonds on last column
                strength_diag[-1, :] *= np.exp(-1j * dphi * y_coors[-1, :] * Lx) # diag bonds on last column
            else:
                assert(abs(dphi) < 1e-15)

        for u1, u2, dr in lat.pairs["nearest_neighbors"]:
            hole_transformed = False
            if particle_hole:
                assert (u1 % 2 == u2 % 2)
                hole_transformed = getParticleHoleHoppingSign(u1) < 0

            dx, dy = getPhysicalVectorFromLatticeVector(lat, u1, u2, dr)
            if abs(dy) < 1e-15:
                strength = strength_x
            elif np.sign(dx) == np.sign(dy):
                strength = circ_hopping * strength_y  # the e2 bonds (around the YC cylinder)
            else:
                XC_sgn = -1 if (geometry == "XC" and dr[0] >= 1) else 1
                strength = XC_sgn * strength_diag

            couplings_shape = self.lat.coupling_shape(dr)[0]
            strength = strength[0:couplings_shape[0], 0:couplings_shape[1]]
            if helical:
                strength = strength * HelicalSeamGaugeSigns(lat, dr)
                dy = int(dr[1])
                if dy > 0:
                    seam_strength = strength[:, -dy:]
                    assert np.allclose(seam_strength, seam_strength[0:1, :]), \
                        "strengths of bonds crossing the helical seam must not depend on x"
            strength_with_flux = self.coupling_strength_add_ext_flux(strength, dr, [0, flux])
            if hole_transformed:
                # f_down -> h_down^\dagger maps t_ij f_i^\dagger f_j to
                # -conj(t_ij) h_i^\dagger h_j, up to the dropped constant.
                strength_with_flux = -np.conj(strength_with_flux)
            self.add_coupling(strength_with_flux, u1, "Cd", u2, "C", dr, plus_hc=plus_hc)

        self.nnn_pairing = float(model_params.get("nnn_pairing", 0.0))
        self.onsite_pairing = float(model_params.get("onsite_pairing", 0.0))
        # NN singlet pairing of the nematic Z2{pi}B (Lu No. 18) ansatz
        self.nn_pairing = float(model_params.get("nn_pairing", 0.0))
        assert (self.nnn_pairing == 0.0 and self.nn_pairing == 0.0) or self.onsite_pairing == 0.0, \
            ("the NN, NNN (Z2{pi}B) and on-site (Z2{pi}A) pairings belong to different PSGs, together they break "
             "symmetries")
        if self.nnn_pairing != 0.0:
            self.AddNNNPairing(flux, monopole_Q)
        if self.nn_pairing != 0.0:
            self.AddNNPairing(flux, monopole_Q)
        if self.onsite_pairing != 0.0:
            self.AddOnsitePairing(flux, monopole_Q)
        if self.nnn_hopping != 0.0:
            assert self.nnn_pairing == 0.0 and self.nn_pairing == 0.0, \
                "the NNN hopping is for the ansatze without pairing (U(1) Dirac) or with the on-site one only (Z2{pi}A)"
            self.AddNNNHopping(flux, monopole_Q, particle_hole)

    def AddNNNHopping(self, flux, monopole_Q, particle_hole):
        """
            Nematic NNN hopping nnn_hopping * s_ij (c^dag_i c_j + h.c.) of the U(1) Dirac ansatz on the YC cylinder, with
            the signs s_ij of PI_FLUX_NNN_HOPPING_SIGNS: on the NNN bonds e1 + e2 and 2 e2 - e1, none on e2 - 2 e1
            (perpendicular to the circumference e2). The only NNN hopping that keeps the symmetries of the YC cylinder
            (T1, T2, the mirror with axis along e2, inversion) projectively, with the gauge of the NN hoppings here; Lu's
            nematic No. 12 (PSG/nematic_nnn_hopping.pdf, test_pi_flux_nnn_hopping.py). It breaks C6, and with C6 no NNN
            hopping is allowed. The Dirac nodes stay at +-M/2, the cones turn anisotropic.
            In the particle-hole representation the down holes get -conj, as the NN hoppings. flux: the bonds crossing
            the y boundary get the phase of the flux through the cylinder, as the NN ones.
        """
        lat = self.lat
        assert not isinstance(lat, TriangularXC), "the NNN hopping is implemented for YC only"
        assert lat.boundary_conditions[1] == "periodic", "the NNN hopping is not implemented for the helical cylinder"
        assert monopole_Q == 0, "the NNN hopping is not implemented with a monopole flux"
        assert lat.Ls[0] % 2 == 0 or lat.boundary_conditions[0] != "periodic", "the pi flux cell is 2 columns wide"
        for u1, u2, dr in lat.pairs["next_nearest_neighbors"]:
            assert u1 == u2
            dr_tuple = (int(dr[0]), int(dr[1]))
            if dr_tuple not in PI_FLUX_NNN_HOPPING_SIGNS:
                continue  # e2 - 2 e1: no hopping
            shape, shift = lat.coupling_shape(dr)
            x1 = np.arange(shape[0])[:, None] - shift[0] + np.zeros((1, shape[1]), dtype=int)  # column of site i
            strength = self.nnn_hopping * PI_FLUX_NNN_HOPPING_SIGNS[dr_tuple](x1).astype(np.complex128)
            strength = self.coupling_strength_add_ext_flux(strength, dr, [0, flux])
            if particle_hole and getParticleHoleHoppingSign(u1) < 0:
                strength = -np.conj(strength)
            self.add_coupling(strength, u1, "Cd", u2, "C", dr, plus_hc=True)

    def AddOnsitePairing(self, flux, monopole_Q):
        """
            Uniform on-site singlet pairing onsite_pairing * (c^dag_i,up c^dag_i,down + h.c.) of the gapped Z2{pi}A
            ansatz (Iqbal et al. PRB 93, 144411; No. 20 of Lu, PRB 93, 165113, whose on-site tau3 is this uniform
            pairing in the gauge of the NN hoppings here, test_pi_flux_onsite_pairing.py). In the particle-hole
            representation (h_i = c^dag_i,down) it is onsite_pairing * (c^dag_i,up h_i + h.c.). With the real hoppings t
            of flux 0 or pi (no monopole) the hole block is -t, so the pairing anticommutes with the hoppings:
            E = +-sqrt(eps^2 + zeta^2), eps the spectrum of t, a gap |zeta| at the Dirac points (the singlet mass).
            This holds also with circ_hopping and nnn_hopping, the nematic descendant (test_pi_flux_onsite_pairing.py).
        """
        lat = self.lat
        assert len(lat.unit_cell_positions) == 2 and not isinstance(lat, TriangularXC), \
            "the on-site pairing is implemented for YC in the particle-hole representation"
        assert monopole_Q == 0, "a pairing allows no monopole flux"
        assert abs(flux) < 1e-15 or abs(flux - pi) < 1e-15, "a Z2 ansatz only allows the fluxes 0 and pi"
        # unit cell 0: up spinon, 1: down hole of the same site
        self.add_coupling(self.onsite_pairing, 0, "Cd", 1, "C", [0, 0], plus_hc=True)

    def AddNNPairing(self, flux, monopole_Q):
        """
            NN singlet pairing nn_pairing * s_ij (c^dag_i,up c^dag_j,down + c^dag_j,up c^dag_i,down + h.c.) of the nematic
            descendant of the Z2{pi}B ansatz (nematic No. 18 of Lu, PRB 93, 165113), with the signs s_ij of
            PI_FLUX_NN_PAIRING_SIGNS: on the bonds e1 and e2 - e1, which the mirror of the YC cylinder exchanges, with
            opposite ratios +nn_pairing and -nn_pairing to the hoppings (of magnitude 1), and none on e2 (around the
            cylinder). The only NN pairing of that PSG, forbidden by C6 (PSG/nematic_nnn_hopping.pdf,
            test_pi_flux_nn_pairing.py). nn_pairing -> -nn_pairing is a gauge transformation (at nnn_pairing = 0).
            The flux phi of the rhombus of the e1 and e2 - e1 bonds changes, cos(phi) = -cos(4 arctan(nn_pairing)): pi at
            0, 0 at 1. The Dirac nodes stay at +-M/2; at nn_pairing = 1 the whole lines k.a2 = +-pi/2 are at zero energy,
            and beyond it more nodes leave them, up to nn_pairing = sqrt(1 + 2 circ_hopping^2).
            In the particle-hole representation (h_j = c^dag_j,down) it is
            nn_pairing * s_ij (c^dag_i,up h_j + c^dag_j,up h_i) + h.c.
            flux (0 or pi): the bonds crossing the y boundary change sign for pi, as the hoppings.
        """
        lat = self.lat
        assert not isinstance(lat, TriangularXC), "the NN pairing is implemented for YC only"
        assert lat.boundary_conditions[1] == "periodic", "the NN pairing is not implemented for the helical cylinder"
        assert len(lat.unit_cell_positions) == 2, "the NN pairing needs the particle-hole representation"
        self._AddSignedPairing(self.nn_pairing, "nearest_neighbors", PI_FLUX_NN_PAIRING_SIGNS, flux, monopole_Q)

    def AddNNNPairing(self, flux, monopole_Q):
        """
            NNN singlet pairing nnn_pairing * s_ij (c^dag_i,up c^dag_j,down + c^dag_j,up c^dag_i,down + h.c.) of the
            gapless Z2{pi}B ansatz (Iqbal et al. PRB 93, 144411, Fig. 6d; No. 18 of Lu, PRB 93, 165113), with the signs
            s_ij of PI_FLUX_NNN_PAIRING_SIGNS. In the particle-hole representation (h_j = c^dag_j,down) this is
            nnn_pairing * s_ij (c^dag_i,up h_j + c^dag_j,up h_i) + h.c.
            flux (0 or pi): the bonds crossing the y boundary change sign for pi, as the hoppings.
        """
        lat = self.lat
        assert not isinstance(lat, TriangularXC), "the NNN pairing is implemented for YC only"
        assert lat.boundary_conditions[1] == "periodic", "the NNN pairing is not implemented for the helical cylinder"
        assert len(lat.unit_cell_positions) == 2, "the NNN pairing needs the particle-hole representation"
        self._AddSignedPairing(self.nnn_pairing, "next_nearest_neighbors", PI_FLUX_NNN_PAIRING_SIGNS, flux, monopole_Q)

    def _AddSignedPairing(self, amplitude, pairs, signs_dict, flux, monopole_Q):
        """ amplitude * signs_dict[dr](x) (c^dag_i,up h_j + c^dag_j,up h_i) + h.c. on the bonds dr of lat.pairs[pairs]
            that are in signs_dict (x the column of i, j = i + dr), see AddNNPairing, AddNNNPairing """
        lat = self.lat
        assert monopole_Q == 0, "a pairing allows no monopole flux"
        assert abs(flux) < 1e-15 or abs(flux - pi) < 1e-15, "a Z2 ansatz only allows the fluxes 0 and pi"
        assert lat.Ls[0] % 2 == 0 or lat.boundary_conditions[0] != "periodic", "the pi flux cell is 2 columns wide"
        assert set(signs_dict) <= {(int(dr[0]), int(dr[1])) for _, _, dr in lat.pairs[pairs]}
        for u1, u2, dr in lat.pairs[pairs]:
            assert u1 == u2
            dr_tuple = (int(dr[0]), int(dr[1]))
            if dr_tuple not in signs_dict:
                continue  # no pairing on this bond
            shape, shift = lat.coupling_shape(dr)
            x1 = np.arange(shape[0])[:, None] - shift[0] + np.zeros((1, shape[1]), dtype=int)  # column of site i
            signs = signs_dict[dr_tuple](x1).astype(np.complex128)
            seam_signs = self.coupling_strength_add_ext_flux(signs, dr, [0, flux])
            assert np.max(np.abs(seam_signs.imag)) < 1e-12
            # u1 = 0: c^dag_i,up h_j; u1 = 1: h^dag_i c_j,up, the h.c. of c^dag_j,up h_i
            self.add_coupling(amplitude * seam_signs.real, u1, "Cd", 1 - u1, "C", dr, plus_hc=True)


# Signs s_ij(x) of the NNN singlet pairing of the Z2{pi}B ansatz (MonopoleCondensatePiFluxModel.AddNNNPairing) on the
# YC NNN bond from the site i in column x to j = i + dr, in the gauge of the NN pi flux hoppings of
# MonopoleCondensatePiFluxModel. The unique real NNN pairing pattern (up to its sign) that keeps all the lattice
# symmetries projectively: Delta_{g i, g j} = lam_g s^g_i s^g_j Delta_ij for T1, T2, sigma (a1 <-> a2) and C6 (a1 -> a2,
# a2 -> a2 - a1), with s^g the gauge signs of the hoppings, t_{g i, g j} = eps_g s^g_i s^g_j t_ij (eps = -1 for C6, which
# swaps the 0 and pi flux triangles), and lam = (1, 1, -1, -1); test_pi_flux_nnn_pairing.py.
PI_FLUX_NNN_PAIRING_SIGNS = {(1, 1): lambda x: 1 - 2 * (x % 2),
                             (-1, 2): lambda x: np.ones_like(x),
                             (-2, 1): lambda x: 1 - 2 * (x % 2)}

# Signs s_ij(x) of the NN singlet pairing of the nematic Z2{pi}B ansatz (MonopoleCondensatePiFluxModel.AddNNPairing) on
# the YC NN bond from the site i in column x to j = i + dr, in the gauge of the NN pi flux hoppings of
# MonopoleCondensatePiFluxModel; e2 has none. The only real NN pairing pattern with
# Delta_{g i, g j} = lam_g s^g_i s^g_j Delta_ij for T1, T2, the mirror (x, y) -> (-x, x + y) and the inversion, with s^g
# those of the NN hoppings and the signs lam = (1, 1, 1, -1) of PI_FLUX_NNN_PAIRING_SIGNS (PSG/nematic_psg.py,
# test_pi_flux_nn_pairing.py). It is +1 times the hopping sign on e1, -1 times it on e2 - e1
PI_FLUX_NN_PAIRING_SIGNS = {(1, 0): lambda x: np.ones_like(x),
                            (-1, 1): lambda x: 2 * (x % 2) - 1}

# Signs s_ij(x) of the nematic NNN hopping of the U(1) Dirac ansatz (MonopoleCondensatePiFluxModel.AddNNNHopping) on the
# YC NNN bond from the site i in column x to j = i + dr, in the gauge of the NN pi flux hoppings of
# MonopoleCondensatePiFluxModel; e2 - 2 e1 has none. The only real NNN hopping pattern (up to its amplitude) with
# t_{g i, g j} = eps_g s^g_i s^g_j t_ij for T1, T2, the mirror (x, y) -> (-x, x + y) and the inversion, with s^g, eps_g
# those of the NN hoppings (PSG/nematic_psg.py, test_pi_flux_nnn_hopping.py)
PI_FLUX_NNN_HOPPING_SIGNS = {(1, 1): lambda x: 1 - 2 * (x % 2),
                             (-1, 2): lambda x: -np.ones_like(x)}


def HelicalSeamGaugeSigns(lat, dr):
    """
        Signs phi_i phi_j of the gauge transformation phi(x, y) = (-1)^x on the last row y = Ly - 1 (1 elsewhere) of the
        bonds dr of the helical cylinder (see helical_bc_shift). It makes the x-dependent pi flux signs of the bonds
        crossing the helical seam x-independent, as needed by tenpy: it indexes the strength of a bond by its first site,
        and the h.c. of a seam bond (x, Ly - 1) -> (x + 1, 0), as well as the aliased seam bond (0, Ly - 1) -> (0, 0) of
        a finite cylinder, start at a different x. phi is periodic for an even Lx.
        Returns an array of shape coupling_shape(dr), entry (k, y) for the bond starting at (k - min(0, dr_x), y).
    """
    shape, shift = lat.coupling_shape(dr)
    Ly = lat.Ls[1]
    assert dr[1] >= 0
    k, y = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing='ij')
    x1, y1 = k - shift[0], y
    x2, y2 = WrapAroundCylinder(lat, x1 + dr[0], y1 + dr[1])
    phi = lambda x, y: np.where(y == Ly - 1, 1 - 2 * (x % 2), 1)
    return phi(x1, y1) * phi(x2, y2)


def KagomePiFluxBondSigns(sub1, sub2, dr, y_coors):
    """
        Gauge signs s_ij of the Dirac pi flux ansatz on the Kagome lattice, Fig. 1b of He et al., PRX 7, 031020 (2017).
        Kagome sublattices as in tenpy: 0 (bottom left), 1 (bottom right), 2 (top) of the up triangle of the unit cell,
        a_x = (2, 0) (a_2 of the paper) and a_y = (1, sqrt(3)) (a_1 of the paper).
        The down triangle bonds (dr != 0) are all black, s = 1. Each up triangle has two red bonds, s = -1:
            y even: 0-2 (left) and 1-2 (right)
            y odd:  0-2 (left) and 0-1 (base)
        so triangles have zero flux and hexagons pi flux. The magnetic unit cell is doubled along a_y, so Ly must be even.
        Returns an array of the same shape as y_coors.
    """
    signs = np.ones(y_coors.shape)
    if tuple(dr) != (0, 0):
        return signs
    bond = {sub1, sub2}
    y_parity = y_coors % 2
    if bond == {0, 2}:
        signs *= -1
    elif bond == {1, 2}:
        signs[y_parity == 0] = -1
    else:
        assert bond == {0, 1}
        signs[y_parity == 1] = -1
    return signs


# Dirac point energy of H = -sum_<ij> s_ij f^dag_i f_j, the Fermi level at half filling
kagome_pi_flux_dirac_energy = sqrt(3) - 1


class KagomeMonopoleCondensatePiFluxModel(MeanFieldSpinonModel):
    """
        Dirac pi flux (U(1) Dirac spin liquid) mean field ansatz on the Kagome lattice,
        H = -sum_<ij> s_ij f^dag_i f_j - kagome_pi_flux_dirac_energy * N,
        with the gauge signs s_ij of KagomePiFluxBondSigns (Fig. 1b of He et al.). Lattice from GetPiFluxKagomeLattice,
        with unit cell index u = n_flavors * sublattice + spin.
        The chemical potential puts the Dirac points at zero energy, so that in the particle-hole representation the up
        spinons and the down holes share the Fermi level 0, as for the triangular pi flux ansatz.
        flux (in units of pi) is threaded through the cylinder. Monopole insertion (monopole_Q != 0) is not implemented yet.
    """
    def init_terms(self, model_params):
        plus_hc = True
        init_MPO = model_params["init_H_MPO"]
        monopole_Q = model_params["monopole_Q"]
        flux = model_params["flux"] * pi
        particle_hole = model_params["particle_hole"]
        self.init_MPO = init_MPO
        lat = self.lat
        bc = lat.boundary_conditions
        if monopole_Q != 0:
            raise NotImplementedError("monopole insertion is not implemented for the Kagome pi flux ansatz")

        n_flavors = len(lat.unit_cell_positions) // 3
        assert(len(lat.unit_cell_positions) == 3 * n_flavors and n_flavors in (1, 2))
        if particle_hole:
            assert(n_flavors == 2), "wrong unit cell size for spinfull model"

        Lx, Ly = lat.Ls[0], lat.Ls[1]
        assert(bc[1] == "periodic")
        assert(Ly % 2 == 0), "the pi flux magnetic unit cell is doubled along a_y, Ly must be even"

        nys, nxs = np.arange(0, Ly), np.arange(0, Lx)
        y_coors, x_coors = np.meshgrid(nys, nxs) # first coordinate of the matrix (row) is the x coordinate

        for u in range(len(lat.unit_cell_positions)):
            # -mu n_down -> +mu n_hole for the particle-hole transformed down spins, up to the dropped constant
            ph_sgn = getParticleHoleHoppingSign(u) if particle_hole else 1
            self.add_onsite((-1) * ph_sgn * kagome_pi_flux_dirac_energy, u, "N")

        for u1, u2, dr in lat.pairs["nearest_neighbors"]:
            assert(u1 % n_flavors == u2 % n_flavors)
            hole_transformed = particle_hole and getParticleHoleHoppingSign(u1) < 0
            strength = (-1) * KagomePiFluxBondSigns(u1 // n_flavors, u2 // n_flavors, dr, y_coors)

            couplings_shape = self.lat.coupling_shape(dr)[0]
            strength = strength[0:couplings_shape[0], 0:couplings_shape[1]].astype(np.complex128)
            strength_with_flux = self.coupling_strength_add_ext_flux(strength, dr, [0, flux])
            if hole_transformed:
                # f_down -> h_down^\dagger maps t_ij f_i^\dagger f_j to
                # -conj(t_ij) h_i^\dagger h_j, up to the dropped constant.
                strength_with_flux = -np.conj(strength_with_flux)
            self.add_coupling(strength_with_flux, u1, "Cd", u2, "C", dr, plus_hc=plus_hc)


class Z2MeanFieldModel(MeanFieldSpinonModel):
    """
        Translation invariant (1x1 unit cell, zero flux) Z2 mean field ansatz, Eq. (6) of Iqbal et al. PRB 93, 144411:
            sum_ij chi_ij c^dag_i c_j + Delta_ij (c^dag_i,up c^dag_j,down + h.c.) + sum_i mu n_i + zeta (c^dag c^dag + h.c.)
        with real amplitudes per bond direction, in the particle-hole representation f_down -> h_down^dag.
        bond_sign multiplies all bond amplitudes (hoppings and pairings) relative to mu and zeta: +1 is Eq. (6) as written,
        -1 the opposite convention; the two are not gauge equivalent.
        flux (in units of pi, 0 or 1) is threaded through the cylinder: flux=1 makes the spinons antiperiodic around
        the circumference (hoppings and pairings crossing the y boundary change sign), i.e. a vison through the
        cylinder, the other topological sector. A Z2 ansatz only allows the Z2 fluxes 0 and pi.
        nematic_bond (optional, default Z2_NEMATIC_BOND_DEFAULT): the nematic axis the hoppings and pairings were built
        with (GetZ2CouplingDictFromStrengths), kept as self.nematic_bond: for e1 and e2 - e1 the open ends of the
        cylinder cut the special bonds, which leaves zero energy edge modes (Z2EdgeModesCorrelationMatrix).
    """
    def init_terms(self, model_params):
        self.nematic_bond = str(model_params.get("nematic_bond", Z2_NEMATIC_BOND_DEFAULT))
        assert self.nematic_bond in Z2_NEMATIC_BONDS, \
            f"nematic_bond {self.nematic_bond} is not one of {list(Z2_NEMATIC_BONDS)}"
        mu = model_params["mu"] # chemical potential
        zeta = model_params["zeta"] # onsite pairing
        hoppings = model_params["hoppings"] # dict with hopping per direction
        pairings = model_params["pairings"] # dict with pairing per direction
        bond_sign = model_params["bond_sign"]
        flux = model_params["flux"]
        init_MPO = model_params["init_H_MPO"]
        self.init_MPO = init_MPO
        lat = self.lat
        geometry = "XC" if isinstance(lat, TriangularXC) else "YC"
        assert(geometry == "YC")
        assert(bond_sign in (1, -1))
        assert flux in (0, 1), "Z2 ansatz only allows flux 0 or pi (flux = 0 or 1)"

        unitcell_length = len(lat.unit_cell_positions)
        # on site terms - chemical potential and pairing
        for i in range(unitcell_length // 2):
            ind1 = 2 * i
            ind2 = 2 * i + 1
            ph_sgn_1 = getParticleHoleHoppingSign(ind1)
            ph_sgn_2 = getParticleHoleHoppingSign(ind2)
            self.add_onsite(ph_sgn_1 * mu, ind1, "N")
            self.add_onsite(ph_sgn_2 * mu, ind2, "N")
            self.add_coupling(zeta, 2*i, "Cd", 2*i + 1, "C", [0, 0], plus_hc=True)

        neighbor_ranges = ["nearest_neighbors", "next_nearest_neighbors"]
        for neighbor_range in neighbor_ranges:
            for u1, u2, dr in (lat.pairs[neighbor_range]):
                assert(u1 % 2 == u2 % 2)
                ph_sgn = getParticleHoleHoppingSign(u1)
                dr_tuple = (int(dr[0]), int(dr[1]))
                assert (dr_tuple in hoppings) and (dr_tuple in pairings), f"missing amplitude for bond {dr_tuple}"

                # -1 on the bonds crossing the y boundary for flux pi, the same for hopping and pairing (e^{i pi} is
                # real, so the particle-hole transformed holes get the same sign)
                seam_signs = self.coupling_strength_add_ext_flux(1.0, dr, [0, pi * flux])
                assert np.max(np.abs(seam_signs.imag)) < 1e-12
                seam_signs = np.round(seam_signs.real)

                hopping = bond_sign * seam_signs * hoppings[dr_tuple]
                self.add_coupling(ph_sgn * hopping, u1, "Cd", u2, "C", dr, plus_hc=True)
                # singlet pairing Delta (c^dag_i,up h_j + c^dag_j,up h_i): the u1 = 1 term is the h.c. of the second
                pairing = bond_sign * seam_signs * pairings[dr_tuple]
                self.add_coupling(pairing, u1, "Cd", (u2 + 1) % 2, "C", dr, plus_hc=True)


def AddTermToFermionCouplingsDict(couplings_dict, i, j, strength):
    assert(i < j)
    couplings_dict[(i, j, 'Cd JW', 'C')] = strength
    couplings_dict[(i, j, 'JW C', 'Cd')] = strength


def AddCouplingsToModelDict(test_sites, coupled_sites):
    couplings = {}
    assert (len(test_sites) == 2 and test_sites[0] % 2 != test_sites[1] % 2)
    ph_signs = [getParticleHoleHoppingSign(site % 2) for site in test_sites]
    for ind, center_site in enumerate(test_sites):
        ph_sign = ph_signs[ind]
        for site, strength in coupled_sites:
            coupling_sign_1 = ph_sign if (site % 2 == center_site % 2) else 1
            coupling_sign_2 = ph_sign if (site % 2 != center_site % 2) else 1
            if site < center_site:
                AddTermToFermionCouplingsDict(couplings, site, center_site,
                                              coupling_sign_1 * strength)
                AddTermToFermionCouplingsDict(couplings, site - 1, center_site,
                                              coupling_sign_2 * strength)
            else:
                AddTermToFermionCouplingsDict(couplings, center_site, site,
                                              coupling_sign_1 * strength)
                AddTermToFermionCouplingsDict(couplings, center_site, site - 1,
                                              coupling_sign_2 * strength)
    return couplings


def AddCouplingsToZ2ModelDict(test_sites, coupled_sites, zeta):
    couplings = AddCouplingsToModelDict(test_sites, coupled_sites)
    AddTermToFermionCouplingsDict(couplings, test_sites[0], test_sites[1], zeta)
    return couplings


def TestDictsAreCompatible(couplings_dict, expected_couplings_dict):
    assert (len(couplings_dict.keys()) == len(expected_couplings_dict.keys()))
    for key in couplings_dict.keys():
        if (couplings_dict[key] != expected_couplings_dict[key]):
            print(
                f"test failed - unexpected coupling for {key}: expected {expected_couplings_dict[key]}, got {couplings_dict[key]}")
            exit(1)


def GetZ2CouplingDictFromStrengths(nn_10, nn_11, nnn_21, nnn_1m1, nematic_bond=Z2_NEMATIC_BOND_DEFAULT):
    """
        Nematic bond classes of Iqbal et al. (labels in their basis a1 = (1, 0), a2 = (-1/2, sqrt(3)/2), Fig. 3a)
        mapped to the YC lattice basis a1 = (1, 0), a2 = (1/2, sqrt(3)/2), for the default nematic_bond e2:
            NN  (1,0) [0 deg], (0,1) [120 deg]  -> (1,0), (-1,1)
            NN  (1,1) [60 deg]                  -> (0,1)
            NNN (2,1) [30 deg], (1,2) [90 deg]  -> (1,1), (-1,2)
            NNN (1,-1) [-30 deg]                -> (-2,1)
        the classes are related by the reflection about the 60 degree axis, which the nematic ansatz keeps.
        nematic_bond (Main.Z2_NEMATIC_BONDS): the NN direction e1, e2 or e2-e1 with the amplitude nn_11; the NNN
        direction perpendicular to it gets nnn_1m1, the other two NN (NNN) directions nn_10 (nnn_21). The three choices
        are the ansatz rotated by multiples of 60 degrees (the amplitudes are real and symmetric under i <-> j, and the
        on site terms uniform, so the rotation needs no gauge transformation).
    """
    assert nematic_bond in Z2_NEMATIC_BONDS, f"nematic_bond {nematic_bond} is not one of {list(Z2_NEMATIC_BONDS)}"
    special_nn, special_nnn = Z2_NEMATIC_BONDS[nematic_bond]
    nn = {dr: (nn_11 if dr == special_nn else nn_10) for dr in ((1, 0), (0, 1), (-1, 1))}
    nnn = {dr: (nnn_1m1 if dr == special_nnn else nnn_21) for dr in ((1, 1), (-1, 2), (-2, 1))}
    return {**nn, **nnn}


def Z2MeanFieldModelOptimalQSL(bond_sign=1, flux=0, nematic_bond=Z2_NEMATIC_BOND_DEFAULT):
    """ Z2{0}A nematic spin liquid, final SR parameters of Fig. 6a of Iqbal et al. (J2 = J1 / 8, chi_(1,0) = 1).
        nematic_bond: the NN direction (e1, e2 or e2-e1) with the special amplitudes chi_(1,1), Delta_(1,1), see
        GetZ2CouplingDictFromStrengths. """
    zeta = -0.8
    mu = 0.8

    nn_10_hopping = 1.0
    nn_11_hopping = -2.6
    nnn_21_hopping = 0.25
    nnn_1m1_hopping = -0.1

    nn_10_pairing = 1.25
    nn_11_pairing = 1.5
    nnn_21_pairing = 0.0
    nnn_1m1_pairing = 0.05

    model_params = {"mu": mu, "zeta": zeta, "init_H_MPO": False, "bond_sign": bond_sign, "flux": flux,
                    "nematic_bond": nematic_bond}
    model_params["hoppings"] = GetZ2CouplingDictFromStrengths(nn_10_hopping, nn_11_hopping, nnn_21_hopping,
                                                              nnn_1m1_hopping, nematic_bond)
    model_params["pairings"] = GetZ2CouplingDictFromStrengths(nn_10_pairing, nn_11_pairing, nnn_21_pairing,
                                                              nnn_1m1_pairing, nematic_bond)
    return model_params


def getPiFluxLatticeOrdering(Lx, Ly, unit_cell_size):
    ordering = []
    if unit_cell_size == 4:
        for i in range(Lx):
            for j in range(Ly):
                ordering.append((i, j, 0))
                ordering.append((i, j, 1))
            for j in range(Ly):
                ordering.append((i, j, 2))
                ordering.append((i, j, 3))
    else:
        for i in range(Lx):
            for j in range(Ly):
                ordering.append((i, j, 0))
            for j in range(Ly):
                ordering.append((i, j, 1))

    ordering = np.array(ordering)
    return ordering


# tenpy bc shift of the helical YC cylinder (YCLy-1 in the notation of He et al., PRX 7, 031020 (2017)): (x, y + Ly) is
# identified with (x + 1, y), so that with the MPS ordering n = x Ly + y the cylinder is a chain with bonds n -> n + 1,
# n + Ly, n + Ly - 1, and a shift by one MPS site is a lattice symmetry.
# The virtual parity of the projected iMPS (see iMPSAbrikosovPH) is that of 2 Sz of the left half, which each site
# changes by +-1, so the shift by one site maps virtual_parity p to 1 - p (Lieb-Schultz-Mattis: no injective iMPS of
# spin 1/2 per site is invariant under a one site shift), and for the pi flux ansatz also the spinon flux theta to
# theta + pi. The iMPS of a fixed virtual_parity is only invariant under a shift by two sites (Tests.py,
# TestHelicalProjectionTranslation)
helical_bc_shift = -1


def TriangularCylinderBC(bc_MPS, geometry, helical=False):
    """ open (periodic for an infinite MPS) along the cylinder, periodic (helical, YC only) around it """
    assert not helical or geometry == "YC", "the helical cylinder is implemented for YC only"
    bc = ['open', helical_bc_shift if helical else 'periodic']
    if bc_MPS == "infinite":
        bc[0] = 'periodic'
    return bc


def GetPiFluxTriangularLattice(site, Lx, Ly, spinfull, bc_MPS, geometry, helical=False, remove_sites=None):
    """ remove_sites: see Main.ParseRemovedSites (for spinfull fermions both flavors of a spin site are removed) """

    bc = TriangularCylinderBC(bc_MPS, geometry, helical)

    nearest_neighbors = []
    if spinfull:
        if geometry == "YC":
            dxs = ([1, 0], [0, 1], [-1, 1])
            for i in range(2):
                for dx in dxs:
                    nearest_neighbors += [[i, i, dx]]

    return BuildTriangularLattice(Lx, Ly, site, bc_MPS, bc=bc, geometry=geometry,
                                  spinfull_fermions=spinfull, remove_sites=remove_sites)


def GetPiFluxKagomeLattice(site, Lx, Ly, spinfull, bc_MPS, bc=None):
    """
        Kagome lattice (tenpy conventions, a_x = (2, 0), a_y = (1, sqrt(3))) for the pi flux ansatz. For spinfull
        fermions every Kagome site holds two flavors, unit cell index u = 2 * sublattice + spin.
    """
    if bc is None:
        bc = ['open', 'periodic']
        if bc_MPS == "infinite":
            bc[0] = 'periodic'

    kagome_pos = np.array([[0, 0], [1, 0], [0.5, 0.5 * sqrt(3)]])
    kagome_NN = [(0, 1, [0, 0]), (0, 2, [0, 0]), (1, 2, [0, 0]),
                 (1, 0, [1, 0]), (2, 0, [0, 1]), (2, 1, [-1, 1])]
    num_flavors = 2 if spinfull else 1
    flavor_shifts = [[-0.08, 0.0], [0.08, 0.0]] if spinfull else [[0.0, 0.0]]

    unit_cell = []
    for pos in kagome_pos:
        for shift in flavor_shifts:
            unit_cell.append(pos + np.array(shift))
    nearest_neighbors = []
    for sub1, sub2, dr in kagome_NN:
        for i in range(num_flavors):
            nearest_neighbors += [[num_flavors * sub1 + i, num_flavors * sub2 + i, np.array(dr)]]

    return tenpy.models.lattice.Lattice([Lx, Ly], [site] * len(unit_cell), basis=[2 * kagome_pos[1], 2 * kagome_pos[2]],
                                        positions=unit_cell, bc=bc, pairs={'nearest_neighbors': nearest_neighbors},
                                        bc_MPS=bc_MPS)


def getZeroModesDict(gs_manifold_index):
    """ the end of the cylinder where the zero modes of each spin block (up spinons, down holes) are left empty, all of
        them if there are several per end; those of the other end are filled """
    if gs_manifold_index == 0:
        psi_support_per_spin = {"up": "L", "down": "L"}
    elif gs_manifold_index == 1:
        psi_support_per_spin = {"up": "R", "down": "L"}
    elif gs_manifold_index == 2:
        psi_support_per_spin = {"up": "L", "down": "R"}
    else:
        psi_support_per_spin = {"up": "R", "down": "R"}

    return psi_support_per_spin


def CalculateExactCMatrixForPiFlux(gs_manifold_index, model_params, model_type,
                                   zero_energy_tol=1e-9, plot_lattice=False, abs_magz=0,
                                   results_dir=None, debug=False):
    """ CalculateExactCMatrixForMeanFieldModel for the triangular lattice ansatz of model_type """
    if model_type in (model_type_dirac, model_type_CSL, model_type_Z2_pi_A, model_type_Z2_pi_B):
        model = MonopoleCondensatePiFluxModel(model_params)
    elif model_type == model_type_Z2:
        model = Z2MeanFieldModel(model_params)
    else:
        raise ValueError("unrecognized model type")
    return CalculateExactCMatrixForMeanFieldModel(model, model_type, gs_manifold_index, model_params["particle_hole"],
                                                  zero_energy_tol=zero_energy_tol, plot_lattice=plot_lattice,
                                                  abs_magz=abs_magz, results_dir=results_dir, debug=debug)


def YCSiteIndex(lat, x, y, u):
    """ MPS index of the site (x, y, u) of the (non helical) YC lattice lat, wrapped around the cylinder (and along it
        if periodic), None if off an open lattice """
    Lx, Ly = lat.Ls
    if lat.boundary_conditions[0] != "periodic" and not (0 <= x < Lx):
        return None
    return lat.lat2mps_idx((x % Lx, y % Ly, u))


def SymmetricSpinBlockSpectrum(H, tol):
    """ whether the up spin block H[0::2, 0::2] of the spin block diagonal H has a spectrum symmetric about 0 """
    assert (np.max(np.abs(H[0::2, 1::2])) < 1e-14), "H should be spin block diagonal"
    e_up = np.linalg.eigvalsh(H[0::2, 0::2])
    return np.allclose(e_up, -e_up[::-1], rtol=0, atol=tol)


def HalfFilledSpinBlocksCorrelationMatrix(H, gap_tol):
    """
        Correlation matrix C_ij = <c_j^dag c_i> (as slater.correlation_matrix) of the spin block diagonal H, with the
        lowest half of the orbitals of each spin block H[p::2, p::2] filled. In the particle-hole representation this is
        half filling of both the up spinons and the down holes, i.e. one fermion per site and S^z = 0.
    """
    assert (np.max(np.abs(H[0::2, 1::2])) < 1e-14), "H should be spin block diagonal"
    n_sites = H.shape[0] // 2
    assert (n_sites % 2 == 0), "half filling of each spin block needs an even number of sites"
    v = np.zeros((H.shape[0], n_sites), dtype=np.complex128)
    for parity in [0, 1]:
        e_p, v_p = eigh(H[parity::2, parity::2])
        assert (e_p[n_sites // 2] - e_p[n_sites // 2 - 1] > gap_tol), \
            "degenerate Fermi level at half filling of a spin block"
        v[parity::2, parity::2] = v_p[:, 0:n_sites // 2]
    C = v @ HT(v)
    if np.allclose(C.imag, 0.0, rtol=0, atol=1e-14):
        C = C.real  # eliminate zero imaginary parts
    return C


class EdgeModesNotSeparatedError(ValueError):
    """ the cylinder is too short to separate the chiral edge modes of its two ends (ChiralSpinLiquidCorrelationMatrix) """


def ChiralSpinLiquidCorrelationMatrix(H, gs_manifold_index, zero_energy_tol, iMPS_chain, csl_theta, edge_crossing,
                                      require_separated=True, side_tol=0.01):
    """
        Correlation matrix C_ij = <c_j^dag c_i> (as slater.correlation_matrix) of the chiral spin liquid ansatz on an open
        cylinder, H in the particle-hole representation: the lower half of the levels +-E of the up spinons and of the
        down holes, one fermion per site and S^z = 0.
        The filled Chern band has a chiral edge mode at each end. For the ring momentum of the Dirac nodes (YC6 with flux
        1, YC8 with flux 0) the two cross zero energy together, and the finite cylinder hybridizes them to the levels
        +-eps, eps ~ exp(-Lx / xi), of modes that are half at each end.
        iMPS_chain False (a finite MPS): this is the mean field ground state, unless |eps| < zero_energy_tol, where the
        modes at the two ends are filled by gs_manifold_index as the Dirac zero modes (getZeroModesDict).
        iMPS_chain True (the bulk of the cylinder is cut out for an iMPS): the correlations between the ends would be in
        the iMPS as a spurious entanglement (2 ln 2) and a degenerate transfer matrix, so when the modes separate to the two
        ends (up to a weight side_tol on the other half) the left one is filled and the right one empty for both spins. It
        is the limit of the ground state as the flux goes to the crossing from below (theta < 0: from above), spin
        symmetric, with the same bulk as the other occupations.
        On a too short cylinder (small theta) they do not separate: EdgeModesNotSeparatedError, or with
        require_separated False (cylinders that do not make the final iMPS) the ground state. This is checked for
        csl_theta != 0 when the flux is at the crossing (edge_crossing), and close to it, when the levels +-eps of one ring
        momentum are inside the gap of the 2D bands, so edge modes, and not each at one end.
    """
    assert np.max(np.abs(H[0::2, 1::2])) < 1e-14, "H should be spin block diagonal"
    assert SymmetricSpinBlockSpectrum(H, zero_energy_tol), "the spectrum should be symmetric about zero"
    n = H.shape[0] // 2
    assert n % 2 == 0, "half filling of each spin block needs an even number of sites"
    assert not iMPS_chain or gs_manifold_index == 0, "the bulk of an iMPS does not depend on the edge modes occupation"
    left = np.arange(n) < n // 2
    v = np.zeros((2 * n, n), dtype=np.complex128)
    for parity, spin in enumerate(("up", "down")):
        e_p, v_p = eigh(H[parity::2, parity::2])
        occupied, pair = v_p[:, :n // 2], v_p[:, n // 2 - 1:n // 2 + 1]  # pair: the levels -eps, eps
        eps = e_p[n // 2]
        zero_modes = eps < zero_energy_tol
        w_left, U = eigh(HT(pair[left]) @ pair[left])
        separated = w_left[0] < side_tol and w_left[1] > 1 - side_tol
        w_occupied = np.sum(np.abs(pair[left, 0]) ** 2)
        hybridized = side_tol < w_occupied < 1 - side_tol
        if zero_modes:
            assert separated and e_p[n // 2 + 1] > zero_energy_tol, "the zero modes should be one edge mode at each end"
        else:
            assert gs_manifold_index == 0, \
                f"gs_manifold_index={gs_manifold_index} picks the zero modes occupation, but the spectrum has none"
        if zero_modes or (iMPS_chain and hybridized and separated):
            if iMPS_chain:
                empty_side = {"up": "R", "down": "L"}[spin]  # down: of the hole, the down spinon is at the left end
            else:
                empty_side = getZeroModesDict(gs_manifold_index)[spin]
            filled = pair @ U[:, 0 if empty_side == "L" else 1]
            occupied = np.concatenate([occupied[:, :-1], filled[:, None]], axis=1)
            print(f"chiral spin liquid, {spin} block: edge modes at +-{eps:.1e}, the one at the {empty_side} end empty")
        elif iMPS_chain and require_separated and csl_theta != 0.0 and not separated:
            # the matrix element of the left half vanishes between different ring momenta: then a mixed level is only
            # a combination of degenerate modes, filled together
            same_momentum = abs(np.vdot(pair[left, 0], pair[left, 1])) > side_tol
            theta = pi * abs(csl_theta)
            half_gap_2D = 2 * sqrt(3) * np.sin(min(theta, pi - theta) / 3)
            if edge_crossing or (eps < half_gap_2D and hybridized and same_momentum):
                raise EdgeModesNotSeparatedError(
                    f"the chiral edge modes (levels +-{eps:.1e}, {spin} block) of the cylinder for the iMPS are not separated "
                    f"to its two ends: weight {w_left[0]:.2g} on the other half, more than {side_tol}. csl_theta = "
                    f"{csl_theta} needs a longer cylinder, a larger iMPS_Lx_factor")
        v[parity::2, parity::2] = occupied
    C = v @ HT(v)
    if np.allclose(C.imag, 0.0, rtol=0, atol=1e-14):
        C = C.real  # eliminate zero imaginary parts
    return C


def Z2EdgeModesCorrelationMatrix(e, v, psi_support_per_spin, zero_energy_tol, side_tol=0.01, tau_y_tol=1e-6):
    """
        Correlation matrix C_ij = <c_j^dag c_i> (as slater.correlation_matrix) at half filling of the particle-hole
        representation H (eigenpairs e, v) of a Z2 ansatz on an open cylinder whose 4 zero modes are edge modes, two at
        each end: the negative energy orbitals and two of the zero modes are filled, as the Dirac zero modes by
        psi_support_per_spin (getZeroModesDict, GetEigenvectorsForCorrelationMatrixArbitraryOccupation): the "up" and
        the "down" zero mode on the side psi_support_per_spin[spin] is left empty, the one on the other side filled.
        The pairing mixes the up spinons and the down holes, so the zero modes have no spin block. Each end's two zero
        modes are eigenstates of the Nambu pseudospin tau_y = sigma_y on the (up spinon, down hole) pair of each site,
        with tau_y = +1 ("up") and -1 ("down"), in the Dirac case tau_z (the spin block) instead. The sides are by the
        MPS index halves, as isEdgeMode.
        gs_manifold_index 0 (3) fills both zero modes of the right (left) end, a real C; 1 and 2 one at each end.
    """
    n = e.shape[0]
    assert (n % 2 == 0)
    zero = np.abs(e) < zero_energy_tol
    assert np.sum(zero) == 4, f"expected 4 edge zero modes, got {np.sum(zero)}"
    assert np.sum(e < -zero_energy_tol) == n // 2 - 2, "the spectrum should be symmetric about zero"
    V0 = v[:, zero]

    # split the zero modes by the side of the cylinder: the weight on the left half of the MPS, 1 or 0
    left = (np.arange(n) < n // 2).astype(float)
    w_left, U = eigh(HT(V0) @ (left[:, None] * V0))
    assert np.all(np.abs(w_left - np.array([0, 0, 1, 1])) < side_tol), \
        f"the zero modes should be edge modes, two at each end: left half weights {w_left}"
    zero_modes_per_side = {"R": V0 @ U[:, 0:2], "L": V0 @ U[:, 2:4]}

    def apply_tau_y(V):
        """ sigma_y on the (up spinon, down hole) pair (2 i, 2 i + 1) of each site """
        tau_y_V = np.empty_like(V, dtype=np.complex128)
        tau_y_V[0::2] = -1j * V[1::2]
        tau_y_V[1::2] = 1j * V[0::2]
        return tau_y_V

    other_side = {"L": "R", "R": "L"}
    filled = []
    for side, V_side in zero_modes_per_side.items():
        t, U_side = eigh(HT(V_side) @ apply_tau_y(V_side))
        assert np.all(np.abs(t - np.array([-1, 1])) < tau_y_tol), \
            f"the {side} edge zero modes should have tau_y = -1, +1, got {t}"
        modes = {"down": V_side @ U_side[:, 0], "up": V_side @ U_side[:, 1]}
        for spin in ["up", "down"]:
            if side == other_side[psi_support_per_spin[spin]]:
                filled.append(modes[spin])

    assert len(filled) == 2
    v_occ = np.concatenate([v[:, e < -zero_energy_tol], np.array(filled).T], axis=1)
    C = v_occ @ HT(v_occ)
    if np.allclose(C.imag, 0.0, rtol=0, atol=1e-14):
        C = C.real  # eliminate zero imaginary parts
    return C


def CalculateExactCMatrixForMeanFieldModel(model, model_type, gs_manifold_index, particle_hole, zero_energy_tol=1e-9,
                                           plot_lattice=False, abs_magz=0, results_dir=None, debug=False,
                                           iMPS_chain=False, require_separated=True):
    """
        Ground state correlation matrix C of the quadratic mean field model (on model.lat), with the filling and the
        zero modes occupation determined as for the pi flux / Z2 ansatz of model_type. Returns (C, model.lat).
        iMPS_chain: model.lat is a long cylinder from whose bulk an iMPS is cut (iMPSChainCMatrix), and
                    require_separated: raise if it is too short to separate its edge modes; both only used by the
                    chiral spin liquid ansatz (ChiralSpinLiquidCorrelationMatrix)
    """
    lat = model.lat

    if plot_lattice:
        fig, ax = plt.subplots(figsize=(6, 5))
        PlotLattice(lat, ax, additional_couplings_to_plot=model.pos_hoppings_list)
        PlotLattice(lat, ax, additional_couplings_to_plot=model.neg_hoppings_list,
                    nnn_line_style="--", )
        if local:
            plt.show()

    H = CreateHamiltonianMatrixFromCouplingsList(model, lat.N_sites, dtype=np.complex128)
    e, v = eigh(H)

    Lx, Ly = lat.Ls

    if debug:
        np.savetxt(f"debug_magnetized_iMPS/e_Lx_{Lx}.txt", e)
        np.savetxt(f"debug_magnetized_iMPS/v_Lx_{Lx}.txt", v)

    finite_magz = abs(abs_magz) > 0
    if model_type == model_type_CSL:
        assert particle_hole and not finite_magz, \
            "the chiral spin liquid ansatz is implemented in the particle-hole representation, without a magnetization"
        # the edge modes cross zero energy at the ring momentum k.e2 = pi / 2 or -pi / 2, for any theta
        ring_momenta = (2 * np.arange(Ly) - model.ring_flux) / Ly   # in units of pi
        edge_crossing = np.min(np.abs(ring_momenta % 1 - 0.5)) < 1e-9
        return ChiralSpinLiquidCorrelationMatrix(H, gs_manifold_index, zero_energy_tol, iMPS_chain, model.csl_theta,
                                                 edge_crossing, require_separated), lat
    if (model_type == model_type_dirac and particle_hole and not finite_magz
            and not SymmetricSpinBlockSpectrum(H, zero_energy_tol)):
        # no common Fermi level 0 of the up spinons and the down holes (e.g. the Kagome pi flux ansatz on an open
        # cylinder, whose spectrum has in gap edge states), so fill each spin block separately
        assert (gs_manifold_index == 0), "gs_manifold_index is only supported for a symmetric spectrum"
        return HalfFilledSpinBlocksCorrelationMatrix(H, zero_energy_tol), lat

    zero_modes_indices = np.where(np.abs(e) < zero_energy_tol)
    num_zero_modes = zero_modes_indices[0].shape[0]
    assert (num_zero_modes % 4 == 0), "number of zero modes should be a multiple of 4"
    print(f"number of zero modes in pi flux model: {num_zero_modes}")
    zero_modes = num_zero_modes > 0
    if model_type in (model_type_Z2_pi_A, model_type_Z2_pi_B):
        # Z2{pi}B: the Dirac nodes of the 2D spectrum stay at +-M/2 (test_pi_flux_nnn_pairing.py): on the even Lx
        # cylinders whose cuts cross them the lowest levels are the bulk standing waves ~ v / Lx, not zero modes (also
        # for the Dirac ansatz). With nn_pairing > 1 at flux 0 edge modes, split by a tunneling that is exponentially small
        # in Lx, so too long cylinders are refused here. Z2{pi}A: gapped, |E| >= |zeta| (test_pi_flux_onsite_pairing.py); at zeta = 0 the
        # Dirac zero modes. So there is no occupation to choose
        assert not zero_modes, (f"zero modes of the {model_type} ansatz: their occupation (gs_manifold_index) is not "
                                "implemented")
    elif model_type == model_type_Z2:
        if getattr(model, "nematic_bond", Z2_NEMATIC_BOND_DEFAULT) == Z2_NEMATIC_BOND_DEFAULT:
            assert not zero_modes, "shouldn't have zero modes in the Z2 gapped ansatz"
        else:
            # the special bonds of e1 / e2 - e1 run along the cylinder, its open ends leave zero energy edge modes
            # (in the ky channels between the projections of the Dirac nodes of the 2D spectrum, while e.g. the YC6
            # bulk is gapped), filled as the Dirac zero modes by gs_manifold_index (Z2EdgeModesCorrelationMatrix).
            # Only the 4 modes of one family: on long chains (Lx ~ 320 for YC6) a second family drops below the
            # tolerance too, which is refused
            assert num_zero_modes in [0, 4], \
                f"expected the 4 edge zero modes of the nematic {model.nematic_bond} Z2 ansatz, got {num_zero_modes}"
    if not (zero_modes and not finite_magz):
        # gs_manifold_index only picks the zero modes occupation (getZeroModesDict, used below), so without it a
        # nonzero index would silently give the gs_manifold_index = 0 state under another case dir name
        assert (gs_manifold_index == 0), \
            (f"gs_manifold_index={gs_manifold_index} picks the zero modes occupation, but "
             f"{'the state is magnetized' if finite_magz else 'the mean field spectrum has no zero modes'}")

    if finite_magz:
        assert (particle_hole), "expect particle hole for magnetized state"
        assert (abs_magz <= lat.N_sites // 4), "absolute magnetization cannot exceed the number of sites"
        N_up = (lat.N_sites // 4 + abs_magz)
        N_filling = 2 * N_up

        n_edge_modes_L_up = 0
        n_edge_modes_L_down = 0
        n_edge_modes_R_up = 0
        n_edge_modes_R_down = 0
        for i in range(N_filling):
            abs_vi = np.abs(v[:, i])
            if (isEdgeMode(abs_vi, "L", 1e-9)):
                if (np.max(np.abs(abs_vi[0::2])) > 1e-6):
                    n_edge_modes_L_up += 1
                else:
                    n_edge_modes_L_down += 1
            if isEdgeMode(abs_vi, "R", 1e-9):
                if (np.max(np.abs(abs_vi[0::2])) > 1e-6):
                    n_edge_modes_R_up += 1
                else:
                    n_edge_modes_R_down += 1

        print(f"number of left edge modes for up spins: {n_edge_modes_L_up}")
        print(f"number of left edge modes for down spins: {n_edge_modes_L_down}")
        print(f"number of right edge modes for up spins: {n_edge_modes_R_up}")
        print(f"number of right edge modes for down spins: {n_edge_modes_R_down}")

        if results_dir is not None:
            fig, ax = plt.subplots(figsize=(6,5))
            ax.plot(e[0::2], "bo")
            ax.plot([N_up, N_up], [np.min(e), np.max(e)], "r--")
            ax.set_xlabel("state index")
            ax.set_ylabel("e")
            fig.savefig(results_dir + "up_spin_filling.png", bbox_inches='tight')

    elif model_type == model_type_dirac:
        if particle_hole and not zero_modes:
            #TODO: is it okay that we don't enter here if there are zero modes?
            N_filling_no_ph = lat.N_sites // 2
            N_up, N_down_holes = DetermineSpinsOccupation(N_filling_no_ph, H, e)
            print(f"N_up={N_up}, N_down_holes={N_down_holes}")
            N_filling = 2*N_up
        else:
            N_filling = (np.max(zero_modes_indices) + 1) if zero_modes else (lat.N_sites // 2)
    else:
        N_filling = lat.N_sites // 2

    print("pi-flux energy from exact diagonalization: ", np.sum(e[0:N_filling])/N_filling)

    if (zero_modes and not finite_magz): #need to carefully determine zero modes occupation
        psi_support_per_spin = getZeroModesDict(gs_manifold_index)
        if model_type == model_type_Z2:
            C = Z2EdgeModesCorrelationMatrix(e, v, psi_support_per_spin, zero_energy_tol)
        else:
            C, _ = CorrelationMatrixArbitraryOccupation(H, N_filling, psi_support_per_spin, zero_energy_tol,
                                                        num_zero_modes)
    else:
        if N_filling < e.shape[0]:
            assert(abs(e[N_filling] - e[N_filling - 1]) > zero_energy_tol), \
                "Fermi level should sit inside a gap for magnetized state"
        C, _ = slater.correlation_matrix(H, N_filling)

    return C, lat


class GutzwillerLatticeSpec:
    """
        The lattice dependent parts of the mean field Gutzwiller pipeline (GetFluxSlaterMPS,
        SpinonMeanFieldGutzwillerProjection). The fermion lattice has the unit cell index
        u = n_flavors * (spin lattice unit cell index) + spin, so that grouping the (up, down) site pairs of the projected
        MPS gives the MPS ordering of the spin lattice.
    """
    model_type = None
    remove_sites = None  # sites removed from the finite cylinder (Main.ParseRemovedSites), finite MPS only
    results_dir_name = None # directory of the local results
    # n_repeat of plot_structure_factor: number of S(k) periods drawn on each side of the central one
    structure_factor_n_repeat = 0

    def fermion_lattice(self, site, Lx, Ly, spinfull, bc_MPS, bc=None):
        """ bc=None: open (periodic for an infinite MPS) along the cylinder, periodic around it """
        raise NotImplementedError

    def infinite_bc(self):
        """ bc of the iMPS lattice """
        return ("periodic", "periodic")

    def spin_lattice(self, spin_site, Lx, Ly, bc_MPS, bc):
        raise NotImplementedError

    def mean_field_params(self, flux, monopole_Q, particle_hole):
        """ model_params of mean_field_model, without the lattice """
        raise NotImplementedError

    def mean_field_model(self, model_params):
        raise NotImplementedError

    def check_dimensions(self, Lx, Ly):
        """ Lx: the length of the finite cylinder or of the iMPS unit cell """
        raise NotImplementedError

    def Lx_correlations(self, Lx, Ly):
        """ length of the finite lattice the correlations of an iMPS are calculated on """
        raise NotImplementedError

    def special_bz_points(self):
        raise NotImplementedError

    def plot_brillouin_zone(self, ax, spin_site, bc_MPS):
        raise NotImplementedError

    def periodic_gauge_phases(self, lat, Lx_cell, monopole_Q, particle_hole):
        """ see PeriodicLandauGaugePhases """
        raise NotImplementedError

    def case_dir(self, main_results_dir, Lx, Ly, chi_max, flux, bc_MPS, gs_manifold_index, norm_magz, monopole_Q,
                 **suffix_kwargs):
        """ creates the results directory, suffix_kwargs as in GutzwillerCaseNameSuffix """
        raise NotImplementedError


class TriangularGutzwillerSpec(GutzwillerLatticeSpec):
    results_dir_name = "MonopoleCondensateGutzwiller/"

    def __init__(self, geometry, model_type, z2_bond_sign=1, helical=False, remove_sites=None, nnn_hopping=0.0,
                 circ_hopping=1.0, z2_nematic_bond=Z2_NEMATIC_BOND_DEFAULT, nnn_pairing=0.0, onsite_pairing=0.0,
                 nn_pairing=0.0, csl_theta=0.0):
        """ csl_theta: staggered flux theta, in units of pi, of the chiral spin liquid ansatz (model_type_CSL, the
                       Dirac pi flux hoppings with the phases of MonopoleCondensatePiFluxModel; non helical YC only), 0
                       for the other ansatze
            nn_pairing: NN singlet pairing of the nematic Z2{pi}B ansatz (model_type_Z2_pi_B, Lu's nematic No. 18:
                        MonopoleCondensatePiFluxModel.AddNNPairing; non helical YC only), 0 for the other ansatze
            onsite_pairing: on-site singlet pairing zeta of the gapped Z2{pi}A ansatz (model_type_Z2_pi_A, the Dirac pi
                            flux hoppings plus MonopoleCondensatePiFluxModel.AddOnsitePairing; YC only), 0 for the
                            other ansatze. With circ_hopping and nnn_hopping: its nematic descendant
            nnn_pairing: NNN singlet pairing Delta^NNN of the Z2{pi}B ansatz (model_type_Z2_pi_B, the Dirac pi flux
                         hoppings plus MonopoleCondensatePiFluxModel.AddNNNPairing; non helical YC only), 0 for the
                         other ansatze
            z2_nematic_bond: nematic axis of the Z2 ansatz, the NN direction (e1, e2 or e2-e1) with the special
                             amplitudes (Main.Z2_NEMATIC_BONDS, GetZ2CouplingDictFromStrengths); e2 goes around the YC
                             cylinder
            helical: the helical YC cylinder YCLy-1, see helical_bc_shift
            remove_sites: the spin sites removed from the finite cylinder (Main.ParseRemovedSites), the fermion lattice
                          without both flavors of each
            nnn_hopping: nematic NNN hopping of the U(1) Dirac pi flux and Z2{pi}A ansatze
                         (MonopoleCondensatePiFluxModel.AddNNNHopping; non helical YC, no monopole flux), with
                         circ_hopping Lu's nematic No. 12 (model_type_dirac) and No. 20 (model_type_Z2_pi_A)
            circ_hopping: magnitude of the hopping on the bonds around the YC cylinder (e2) of the Dirac pi flux,
                          Z2{pi}A and Z2{pi}B ansatze, relative to the e1 and e2 - e1 bonds (1: isotropic) """
        assert (geometry == "XC" or geometry == "YC")
        assert not helical or geometry == "YC", "the helical cylinder is implemented for YC only"
        nnn_hopping = float(nnn_hopping)
        if nnn_hopping != 0.0:
            assert model_type in (model_type_dirac, model_type_Z2_pi_A), \
                "the NNN hopping is for the U(1) Dirac pi flux and Z2{pi}A ansatze"
            assert geometry == "YC" and not helical, "the NNN hopping is implemented for the (non helical) YC cylinder"
        circ_hopping = float(circ_hopping)
        if circ_hopping != 1.0:
            assert model_type in (model_type_dirac, model_type_Z2_pi_A, model_type_Z2_pi_B), \
                "the hopping anisotropy is implemented for the Dirac pi flux, Z2{pi}A and Z2{pi}B ansatze"
            assert geometry == "YC" and not helical, \
                "the hopping anisotropy is implemented for the (non helical) YC cylinder, whose e2 bonds go around it"
        self.geometry = geometry
        self.model_type = model_type
        z2_nematic_bond = str(z2_nematic_bond)
        assert z2_nematic_bond in Z2_NEMATIC_BONDS, \
            f"z2_nematic_bond {z2_nematic_bond} is not one of {list(Z2_NEMATIC_BONDS)}"
        assert z2_nematic_bond == Z2_NEMATIC_BOND_DEFAULT or model_type == model_type_Z2, \
            "z2_nematic_bond is for the Z2 ansatz"
        self.z2_bond_sign = z2_bond_sign
        self.z2_nematic_bond = z2_nematic_bond
        self.helical = helical
        self.remove_sites = None if RemovedSitesDisabled(remove_sites) else remove_sites
        self.nnn_hopping = nnn_hopping
        self.circ_hopping = circ_hopping
        self.nnn_pairing = float(nnn_pairing)
        self.nn_pairing = float(nn_pairing)
        if model_type == model_type_Z2_pi_B:
            assert geometry == "YC" and not helical, \
                "the NN and NNN pairings are implemented for the (non helical) YC cylinder"
        else:
            assert self.nnn_pairing == 0.0, "nnn_pairing is for the Z2{pi}B ansatz"
            assert self.nn_pairing == 0.0, "nn_pairing is for the (nematic) Z2{pi}B ansatz"
        self.onsite_pairing = float(onsite_pairing)
        if model_type == model_type_Z2_pi_A:
            assert geometry == "YC", "the on-site pairing is implemented for the YC cylinder"
        else:
            assert self.onsite_pairing == 0.0, "onsite_pairing is for the Z2{pi}A ansatz"
        self.csl_theta = float(csl_theta)
        if model_type == model_type_CSL:
            assert geometry == "YC" and not helical, \
                "the chiral spin liquid ansatz is implemented for the (non helical) YC cylinder"
        else:
            assert self.csl_theta == 0.0, "csl_theta is for the chiral spin liquid ansatz"

    def fermion_lattice(self, site, Lx, Ly, spinfull, bc_MPS, bc=None):
        if bc is None:
            return GetPiFluxTriangularLattice(site, Lx, Ly, spinfull, bc_MPS, self.geometry, self.helical,
                                              self.remove_sites)
        return BuildTriangularLattice(Lx, Ly, site, bc_MPS, bc, self.geometry, spinfull, self.remove_sites)

    def infinite_bc(self):
        return tuple(TriangularCylinderBC("infinite", self.geometry, self.helical))

    def spin_lattice(self, spin_site, Lx, Ly, bc_MPS, bc):
        return BuildTriangularLattice(Lx, Ly, spin_site, bc_MPS, bc=bc, geometry=self.geometry,
                                      remove_sites=self.remove_sites)

    def mean_field_params(self, flux, monopole_Q, particle_hole):
        assert not self.helical or monopole_Q == 0, "monopole flux is not implemented for the helical cylinder"
        if self.model_type == model_type_dirac:
            return {"init_H_MPO": False, "monopole_Q": monopole_Q, "flux": flux, "particle_hole": particle_hole,
                    "nnn_hopping": self.nnn_hopping, "circ_hopping": self.circ_hopping}
        elif self.model_type == model_type_CSL:
            assert monopole_Q == 0, "the chiral spin liquid ansatz is not implemented with a monopole flux"
            return {"init_H_MPO": False, "monopole_Q": 0, "flux": flux, "particle_hole": particle_hole,
                    "csl_theta": self.csl_theta}
        elif self.model_type == model_type_Z2:
            assert particle_hole, "Z2 ansatz with pairing needs the particle-hole representation"
            model_params = Z2MeanFieldModelOptimalQSL(self.z2_bond_sign, flux=flux, nematic_bond=self.z2_nematic_bond)
            model_params["particle_hole"] = particle_hole
            return model_params
        elif self.model_type == model_type_Z2_pi_B:
            assert particle_hole, "the Z2{pi}B ansatz with pairing needs the particle-hole representation"
            assert monopole_Q == 0, "the Z2{pi}B ansatz allows no monopole flux"
            return {"init_H_MPO": False, "monopole_Q": 0, "flux": flux, "particle_hole": particle_hole,
                    "nnn_pairing": self.nnn_pairing, "nn_pairing": self.nn_pairing,
                    "circ_hopping": self.circ_hopping}
        elif self.model_type == model_type_Z2_pi_A:
            assert particle_hole, "the Z2{pi}A ansatz with pairing needs the particle-hole representation"
            assert monopole_Q == 0, "the Z2{pi}A ansatz allows no monopole flux"
            return {"init_H_MPO": False, "monopole_Q": 0, "flux": flux, "particle_hole": particle_hole,
                    "onsite_pairing": self.onsite_pairing, "nnn_hopping": self.nnn_hopping,
                    "circ_hopping": self.circ_hopping}
        raise ValueError("inrecognized model type")

    def mean_field_model(self, model_params):
        if self.model_type in (model_type_dirac, model_type_CSL, model_type_Z2_pi_A, model_type_Z2_pi_B):
            return MonopoleCondensatePiFluxModel(model_params)
        elif self.model_type == model_type_Z2:
            return Z2MeanFieldModel(model_params)
        raise ValueError("unrecognized model type")

    def check_dimensions(self, Lx, Ly):
        assert(Lx % 2 == 0), "pi-flux model requires even-sized unitcell"

    def Lx_correlations(self, Lx, Ly):
        return LxInfiniteMPSCorrelations(Lx, Ly, self.geometry)

    def special_bz_points(self):
        return getTriangularLatticeSpecielBzPoints()

    def plot_brillouin_zone(self, ax, spin_site, bc_MPS):
        BuildTriangularLattice(1, 1, spin_site, bc_MPS, geometry="YC").plot_brillouin_zone(ax)

    def periodic_gauge_phases(self, lat, Lx_cell, monopole_Q, particle_hole):
        assert self.geometry == "YC", "monopole flux only implemented for YC"
        assert not self.helical, "monopole flux is not implemented for the helical cylinder"
        return PeriodicLandauGaugePhases(lat, Lx_cell, monopole_Q, particle_hole)

    def case_dir(self, main_results_dir, Lx, Ly, chi_max, flux, bc_MPS, gs_manifold_index, norm_magz, monopole_Q,
                 **suffix_kwargs):
        z2_bond_sign = self.z2_bond_sign if self.model_type == model_type_Z2 else None
        z2_nematic_bond = self.z2_nematic_bond if self.model_type == model_type_Z2 else None
        return CreateGutzwillerCaseDir(main_results_dir, Lx, Ly, chi_max, flux, self.geometry, bc_MPS,
                                       gs_manifold_index, self.model_type, norm_magz, monopole_Q,
                                       z2_bond_sign=z2_bond_sign, z2_nematic_bond=z2_nematic_bond, helical=self.helical,
                                       remove_sites=self.remove_sites, nnn_hopping=self.nnn_hopping,
                                       circ_hopping=self.circ_hopping, nnn_pairing=self.nnn_pairing,
                                       onsite_pairing=self.onsite_pairing, nn_pairing=self.nn_pairing,
                                       csl_theta=self.csl_theta, **suffix_kwargs)


class KagomeGutzwillerSpec(GutzwillerLatticeSpec):
    results_dir_name = "KagomeGutzwiller/"
    model_type = model_type_dirac
    # the period of S(k) is the extended Brillouin zone, drawn with its neighbours to show the periodicity
    structure_factor_n_repeat = 1

    def fermion_lattice(self, site, Lx, Ly, spinfull, bc_MPS, bc=None):
        return GetPiFluxKagomeLattice(site, Lx, Ly, spinfull, bc_MPS, bc=bc)

    def spin_lattice(self, spin_site, Lx, Ly, bc_MPS, bc):
        return BuildKagomeLattice(Lx, Ly, spin_site, bc_MPS, bc=bc)

    def mean_field_params(self, flux, monopole_Q, particle_hole):
        return {"init_H_MPO": False, "monopole_Q": monopole_Q, "flux": flux, "particle_hole": particle_hole}

    def mean_field_model(self, model_params):
        return KagomeMonopoleCondensatePiFluxModel(model_params)

    def check_dimensions(self, Lx, Ly):
        assert(Ly % 2 == 0), "the Kagome pi flux magnetic unit cell is doubled along a_y, Ly must be even"

    def Lx_correlations(self, Lx, Ly):
        return LxInfiniteMPSCorrelations(Lx, Ly, "YC")

    def special_bz_points(self):
        return KagomeSpecialBzPoints()

    def plot_brillouin_zone(self, ax, spin_site, bc_MPS):
        PlotKagomeBrillouinZone(ax)

    def periodic_gauge_phases(self, lat, Lx_cell, monopole_Q, particle_hole):
        raise NotImplementedError("monopole insertion is not implemented for the Kagome pi flux ansatz")

    def case_dir(self, main_results_dir, Lx, Ly, chi_max, flux, bc_MPS, gs_manifold_index, norm_magz, monopole_Q,
                 **suffix_kwargs):
        return CreateKagomeGutzwillerCaseDir(main_results_dir, Lx, Ly, chi_max, flux, bc_MPS, gs_manifold_index,
                                             norm_magz, monopole_Q, **suffix_kwargs)


def GetTriangularFluxSlaterMPS(Lx, Ly, spinfull, site, geometry, slater_trunc_par, unitcell_width,
                               bc_MPS, gs_manifold_index, model_type, flux=0.0, particle_hole=True,
                               norm_magz=0., monopole_Q=0, iMPS_Lx_factor=Lx_short_factor_temfpy_iMPS, results_dir=None,
                               z2_bond_sign=1):
    spec = TriangularGutzwillerSpec(geometry, model_type, z2_bond_sign)
    psi_from_slater, C, lat = GetFluxSlaterMPS(spec, Lx, Ly, spinfull, site, slater_trunc_par, bc_MPS,
                                               gs_manifold_index, flux=flux, particle_hole=particle_hole,
                                               norm_magz=norm_magz, monopole_Q=monopole_Q,
                                               iMPS_Lx_factor=iMPS_Lx_factor, results_dir=results_dir)
    # GetFluxSlaterMPS reads the fermion sites per lattice unit cell off the lattice
    assert (lat.N_sites == unitcell_width * Lx * Ly)
    return psi_from_slater, C, lat


def iMPSChainCMatrix(spec, site, Lx, Ly, spinfull, model_params, n_cells, gs_manifold_index, particle_hole,
                     zero_energy_tol, norm_magz, require_separated=True):
    """ correlation matrix of the mean field ground state on the finite cylinder of n_cells iMPS unit cells (Lx columns
        each), from which an iMPS unit cell is cut: monopole_Q (per unit cell) scaled to the cylinder, and C in the
        periodic gauge (spec.periodic_gauge_phases), so the bulk repeats with the unit cell. Returns C, its lattice and
        the absolute magnetization of the cylinder. require_separated: see ChiralSpinLiquidCorrelationMatrix, False for
        the cylinders that do not make the final iMPS """
    lat = spec.fermion_lattice(site, n_cells * Lx, Ly, spinfull, "finite")
    params = dict(model_params, lattice=lat)
    Q_unitcell = model_params.get("monopole_Q", 0)
    if "monopole_Q" in model_params:
        params["monopole_Q"] = Q_unitcell * n_cells
    abs_magz = AbsMagzFromNormMagz(norm_magz, lat.N_sites // 2)
    C, lat = CalculateExactCMatrixForMeanFieldModel(spec.mean_field_model(params), spec.model_type, gs_manifold_index,
                                                    particle_hole, zero_energy_tol=zero_energy_tol, abs_magz=abs_magz,
                                                    iMPS_chain=True, require_separated=require_separated)
    if Q_unitcell != 0:
        g = spec.periodic_gauge_phases(lat, Lx, Q_unitcell, particle_hole)
        C = g[:, None] * C * np.conj(g)[None, :]
    return C, lat, abs_magz


def GetFluxSlaterMPS(spec, Lx, Ly, spinfull, site, slater_trunc_par, bc_MPS, gs_manifold_index, flux=0.0,
                     particle_hole=True, norm_magz=0., monopole_Q=0, iMPS_Lx_factor=Lx_short_factor_temfpy_iMPS,
                     results_dir=None, build_mps=True, fact_guess_Lx=None):
    """ Slater determinant (i)MPS of the mean field ansatz of the GutzwillerLatticeSpec spec
        build_mps: False skips the (i)MPS (returns None for it), for callers that only need the correlation matrices:
                   finite: C; infinite: in place of C a dict with the long chains' C_short, C_long, cut, sites_per_cell
                   (as passed to temfpy C_to_iMPS) and C_guess_short, C_guess_long, cut_guess, n_guess of the shorter
                   cylinders of the factorized projection's initial guess (FactorizedGutzwillerProjectionInfinite)
        fact_guess_Lx: least number of columns of the shorter of those cylinders (Main.FactGuessCells), None: the
                       default factorized_guess_min_Lx """
    zero_energy_tol = 1e3 * slater_trunc_par["degeneracy_tol"]
    spec.check_dimensions(Lx, Ly)

    C = None
    finite = (bc_MPS == "finite")
    finite_bc_MPS = "finite"
    # the iMPS is built from finite chains (lat_short, lat_long below), which must not have the edge sites removed
    assert finite or spec.remove_sites is None, "removing sites is only supported for a finite MPS"

    model_params = spec.mean_field_params(flux, monopole_Q, particle_hole)

    lat_finite = spec.fermion_lattice(site, Lx, Ly, spinfull, finite_bc_MPS)
    imps_unitcell = lat_finite.N_sites
    if finite:
        abs_magz = AbsMagzFromNormMagz(norm_magz, lat_finite.N_sites // 2)
        model_params["lattice"] = lat_finite

        C, lattice = CalculateExactCMatrixForMeanFieldModel(spec.mean_field_model(model_params), spec.model_type,
                                                            gs_manifold_index, particle_hole,
                                                            zero_energy_tol=zero_energy_tol, abs_magz=abs_magz,
                                                            results_dir=results_dir)

        if not build_mps:
            return None, C, lattice
        psi_from_slater = slater.C_to_MPS(C, trunc_par=slater_trunc_par)
    else:
        abs_magz_unitcell = AbsMagzFromNormMagz(norm_magz, lat_finite.N_sites // 2)

        def chain_C(n_cells, require_separated=True):
            return iMPSChainCMatrix(spec, site, Lx, Ly, spinfull, model_params, n_cells, gs_manifold_index,
                                    particle_hole, zero_energy_tol, norm_magz, require_separated)

        C_short, lat_short, abs_magz_short = chain_C(iMPS_Lx_factor)
        C_long, lat_long, abs_magz_long = chain_C(iMPS_Lx_factor + 1)
        assert (abs_magz_short + abs_magz_unitcell == abs_magz_long), \
                "magnetization should fit in unitcell for iMPS temfpy calculation"
        if spec.model_type == model_type_CSL:
            half = C_short.shape[0] // 2
            N_left_short, N_left_long = (np.trace(C[0:half:2, 0:half:2]).real for C in (C_short, C_long))
            assert abs(N_left_short - N_left_long) < 0.25, \
                "the edge modes are separated on only one of the two cylinders: change iMPS_Lx_factor"
        # the cut on a unit cell boundary also for an odd iMPS_Lx_factor (factor * Lx // 2 for an even one)
        middle_site_mps_ind_short = lat_short.lat2mps_idx([(iMPS_Lx_factor // 2) * Lx, 0, 0])

        if not build_mps:
            lattice = spec.fermion_lattice(site, Lx, Ly, spinfull, bc_MPS, bc=spec.infinite_bc())
            # the finite cylinders of the initial guess of the factorized iMPS fit: an even number of unit cells
            # (cut in the middle, on a unit cell boundary as the long chains), at least fact_guess_Lx columns
            n_guess = FactGuessCells(fact_guess_Lx, Lx)
            C_guess_short, lat_guess_short, _ = chain_C(n_guess, require_separated=False)
            C_guess_long, _, _ = chain_C(n_guess + 1, require_separated=False)
            C_data = {"C_short": C_short, "C_long": C_long, "cut": int(middle_site_mps_ind_short),
                      "sites_per_cell": imps_unitcell, "C_guess_short": C_guess_short, "C_guess_long": C_guess_long,
                      "cut_guess": int(lat_guess_short.lat2mps_idx([n_guess * Lx // 2, 0, 0])), "n_guess": n_guess}
            return None, C_data, lattice

        offset = "auto"
        if(C_short.dtype == np.complex128):
            # bug in temfpy, complex correlations are unhandled when they determine offset...
            offset = 0

        psi_from_slater, error = slater.C_to_iMPS(C_short, C_long, slater_trunc_par, sites_per_cell=imps_unitcell,
                                                  cut=middle_site_mps_ind_short)
        print("#####################")
        print(f"error from C_to_iMPS: {error}")
        print("#####################")

        lattice = spec.fermion_lattice(site, Lx, Ly, spinfull, bc_MPS, bc=spec.infinite_bc())

    psi_from_slater.unit_cell_width = lattice.mps_unit_cell_width

    return psi_from_slater, C, lattice


def NumKeptSchmidtStates(C_block, chi_max, svd_min):
    """ number of Schmidt states temfpy keeps at a cut of a Slater determinant: the Schmidt values above svd_min times
        the largest one, at most chi_max (when chi_max limits, temfpy keeps slightly fewer: it does not split a
        degenerate multiplet). C_block: the correlation matrix of the sites on one side of the cut """
    nu = np.linalg.eigvalsh(C_block)
    nu = np.minimum(nu, 1 - nu).clip(0)
    weights = np.ones(1)  # squared Schmidt values relative to the largest one: products of nu / (1 - nu) over modes
    for ratio in np.sort(nu / (1 - nu))[::-1]:
        excited = weights * ratio
        excited = excited[excited >= svd_min ** 2]
        if len(excited) == 0:
            break
        weights = np.concatenate([weights, excited])
        if len(weights) >= chi_max:
            return chi_max
    return len(weights)


def SlateriMPSKeptChi(spec, Lx, Ly, chi_max, svd_min, flux=0.0, gs_manifold_index=0, norm_magz=0., monopole_Q=0,
                      min_columns=40):
    """ root mean square over the cuts of the unit cell of the number of states kept in the Slater iMPS of
        GetFluxSlaterMPS, without building it (chi_max when svd_min does not limit it). From the middle unit cell of
        one finite cylinder of at least min_columns columns, in seconds """
    site = FermionSite(conserve='N')
    n_cells = 2 * int(np.ceil(min_columns / (2 * Lx)))
    C, lat, _ = iMPSChainCMatrix(spec, site, Lx, Ly, True, spec.mean_field_params(flux, monopole_Q, True), n_cells,
                                 gs_manifold_index, True, 1e-9, norm_magz, require_separated=False)
    start = int(lat.lat2mps_idx([n_cells // 2 * Lx, 0, 0]))
    kept = [NumKeptSchmidtStates(C[:cut, :cut], chi_max, svd_min)
            for cut in range(start, start + lat.N_sites // n_cells)]
    return float(np.sqrt(np.mean(np.square(kept, dtype=float))))


def TriangularPiFluxAnsatz(Lx=2, Ly=3, spinfull=True, bc_MPS="finite",
                           chi_max_temfpy = 1000, flux=0.0, geometry="YC", particle_hole=True,
                           gs_manifold_index=0, norm_magz=0, monopole_Q=0):
    assert(Lx > 1)
    assert(norm_magz == 0)
    if not spinfull:
        particle_hole = False
    main_results_dir = "PiFluxAnsatzResults/"
    finite = (bc_MPS == "finite")
    model_type = model_type_dirac

    site = FermionSite(conserve='N')
    triangular_lat = GetPiFluxTriangularLattice(site, Lx, Ly, spinfull, bc_MPS, geometry)

    results_dir = CreateGutzwillerCaseDir(main_results_dir, Lx, Ly, chi_max_temfpy, flux, geometry, bc_MPS,
                                          gs_manifold_index, model_type, norm_magz, monopole_Q=monopole_Q)

    pi_flux_model_params = {"lattice": triangular_lat, "flux":flux, "init_H_MPO": True, "monopole_Q":monopole_Q,
                            "particle_hole":particle_hole}
    pi_flux_model = MonopoleCondensatePiFluxModel(pi_flux_model_params)

    plot_lattice = False
    if plot_lattice:
        fig_lat, ax_lat = plt.subplots(figsize=(6, 5))
        PlotModelHoppingsByPhase(pi_flux_model, ax_lat)
        fig_lat.savefig(results_dir + "lattice.png", bbox_inches='tight')
        if local:
            plt.show()

    slater_trunc_par = {"chi_max": chi_max_temfpy, "svd_min": svd_min_slater_default, "degeneracy_tol": 1e-12}
    Lx_exact_C_infinite = 10
    assert(geometry == "XC" or geometry == "YC")
    flavors = 2 if spinfull else 1
    unitcell_width = flavors if geometry == "YC" else 2 * flavors
    psi_from_slater, C, lat = GetTriangularFluxSlaterMPS(Lx, Ly, spinfull, site, geometry,
                                                         slater_trunc_par, unitcell_width, bc_MPS,
                                                         gs_manifold_index, model_type,
                                                         flux=flux, particle_hole=particle_hole)
    print("psi slater normalization before canonization: ", psi_from_slater.overlap(psi_from_slater))
    psi_from_slater.canonical_form()
    if not finite:
        finite_bc_MPS = "finite"
        triangular_lattice_for_corr = GetPiFluxTriangularLattice(site, 2 * Lx_exact_C_infinite, Ly, spinfull,
                                                                 finite_bc_MPS, geometry)
        model_params = {"init_H_MPO": False, "monopole_Q": 0, "flux": flux,
                        "particle_hole": particle_hole, "lattice":triangular_lattice_for_corr}
        abs_magz = AbsMagzFromNormMagz(norm_magz, triangular_lattice_for_corr.N_sites // 2)
        C, _ = CalculateExactCMatrixForPiFlux(gs_manifold_index, model_params, model_type, abs_magz=abs_magz)

    sites1 = None
    sites2 = None
    if bc_MPS == "infinite":
        sites1 = np.arange(0, C.shape[0])
        sites2 = np.arange(0, C.shape[0])
    print("psi slater normalization: ", psi_from_slater.overlap(psi_from_slater))
    E_slater_mps = pi_flux_model.H_MPO.expectation_value(psi_from_slater)
    E_slater_mps_per_site = E_slater_mps
    avg_occupation = 0.5
    if bc_MPS == "finite":
        E_slater_mps_per_site /= (triangular_lat.N_sites * avg_occupation)
    else:
        E_slater_mps_per_site /= avg_occupation
    print("Energy per mode for mps-slater:", E_slater_mps_per_site)
    print("Energy per mode exact: ", PiFluxBandStructure((unitcell_width // flavors) * Ly, geometry=geometry,
                                                         tet=pi*flux))
    mps_slater_corr = psi_from_slater.correlation_function("Cd", "C", sites1=sites1, sites2=sites2)

    np.savetxt(results_dir + "correlations.csv", mps_slater_corr)

    assert(C.shape[0] == C.shape[1])
    X,Y = np.meshgrid(np.arange(0,C.shape[0]),np.arange(0,C.shape[0]))
    fig_slater_corr, ax_slater_corr = plt.subplots(figsize=(6, 5))
    fig_mps_slater_corr, ax_mps_slater_corr = plt.subplots(figsize=(6, 5))

    ImshowMatrix(ax_slater_corr, fig_slater_corr, X, Y, C, "i", "j")
    ImshowMatrix(ax_mps_slater_corr, fig_mps_slater_corr, X, Y, mps_slater_corr, "i", "j")

    with open(results_dir + 'psi_slater' + ".pkl", 'wb') as f:
        pickle.dump(psi_from_slater, f)

    fig_slater_corr.savefig(results_dir + "slater_exact_correlations.png", bbox_inches='tight')
    fig_mps_slater_corr.savefig(results_dir + "slater_mps_correlations.png", bbox_inches='tight')

    print("correlations max distance between slater-mps and exact slater: ", np.max(np.abs(mps_slater_corr - C)))
    print("slater norm: ", psi_from_slater.norm)


def RescaleMPSForGutzwiller(psi):
    # Since the norm may be below rounding error for large system, canonization can run into problems,
    # as the singular values get very close to zero in the QR decomposition. We rescale the matrices here,
    # to avoid this problem.
    for i in range(len(psi._B)):
        Bi = psi._B[i]
        physical_axis_shape = Bi.to_ndarray().shape[1]
        psi._B[i] = Bi.scale_axis(1.5 * np.ones(physical_axis_shape), axis=1)


def NearestNeighborMPSBonds(lat):
    """
        Nearest-neighbor bonds of `lat` as sorted MPS index pairs (i, j) with i < j.
        For an infinite MPS each translation class of the MPS unit cell appears once, with 0 <= i < L and
        j = i + range NOT reduced mod L (j >= L means the bond crosses into the next unit cell).
    """
    L = lat.N_sites
    finite = (lat.bc_MPS == "finite")
    bonds = set()
    for u1, u2, dx in lat.pairs["nearest_neighbors"]:
        mps_i, mps_j, _, _ = lat.possible_couplings(u1, u2, dx)
        for i, j in zip(mps_i, mps_j):
            i, j = sorted((int(i), int(j)))
            shift = 0 if finite else (i // L) * L
            bonds.add((i - shift, j - shift))
    return sorted(bonds)


def GroupBondsIntoMPOLayers(bonds, L, finite, site_disjoint=False):
    """
        Greedily groups two-site gates into layers whose identity strings cross disjoint sets of MPS cuts
        (cut c sits between sites c and c+1, mod L for infinite MPS), so every layer is an MPO whose bond dimension
        is the operator rank of a single gate.
        site_disjoint: also forbid two gates of a layer (including unit cell translates) from sharing a site, so the
        gates of a layer commute even if gates on overlapping bonds don't.
    """
    layers = []  # [(bonds, occupied cuts, occupied sites)]
    for i, j in sorted(bonds):
        if not finite and j - i > L:
            raise ValueError(f"bond {(i, j)} is longer than the MPS unit cell L={L}, its translates overlap")
        if site_disjoint and not finite and (j - i) % L == 0:
            raise ValueError(f"bond {(i, j)} connects a site to its own translate, it can't be site disjoint")
        cuts = {c % L for c in range(i, j)}
        sites = {i % L, j % L} if site_disjoint else set()
        for layer_bonds, occupied_cuts, occupied_sites in layers:
            if not (cuts & occupied_cuts) and not (sites & occupied_sites):
                layer_bonds.append((i, j))
                occupied_cuts |= cuts
                occupied_sites |= sites
                break
        else:
            layers.append(([(i, j)], cuts, sites))
    return [layer_bonds for layer_bonds, _, _ in layers]


def TwoSiteGateLayerMPO(sites, layer_bonds, bc, gate_start, gate_end):
    """
        Exact MPO of the product of the gate sum_a gate_start[a]_i gate_end[a]_j over (i,j) in layer_bonds (for
        bc='infinite', also over all unit cell translates). gate_start and gate_end are lists of onsite npc operators;
        channel a carries the charge of gate_start[a] across the cuts of the gate's identity string, so the MPO has
        bond dimension len(gate_start) on the cuts crossed by a gate's string and 1 elsewhere.
        A site that ends one gate and starts another gets gate_end[a] @ gate_start[b], i.e. the gate on its left acts
        after the gate on its right; this ordering only matters for non-commuting gates.
    """
    L = len(sites)
    site = sites[0]
    chinfo = site.leg.chinfo
    rank = len(gate_start)
    Id = site.get_op("Id").to_ndarray()
    start_ops = [op.to_ndarray() for op in gate_start]
    end_ops = [op.to_ndarray() for op in gate_end]
    string_leg = npc.LegCharge.from_qflat(chinfo, [op.qtotal for op in gate_start], qconj=+1)
    trivial_leg = npc.LegCharge.from_trivial(1, chinfo, qconj=+1)

    starts = {i % L for i, _ in layer_bonds}
    ends = {j % L for _, j in layer_bonds}
    occupied_cuts = {c % L for i, j in layer_bonds for c in range(i, j)}
    dtype = np.result_type(*start_ops, *end_ops)

    Ws = []
    for k in range(L):
        # for finite MPS cut L-1 is never occupied, so dL = 1 at k = 0
        leg_L = string_leg if (k - 1) % L in occupied_cuts else trivial_leg
        leg_R = string_leg if k in occupied_cuts else trivial_leg
        dL, dR = leg_L.ind_len, leg_R.ind_len
        W = np.zeros((dL, dR) + Id.shape, dtype=dtype)
        if k in starts and k in ends:
            for a in range(rank):
                for b in range(rank):
                    W[a, b] = end_ops[a] @ start_ops[b]
        elif k in starts:
            W[0, :] = start_ops
        elif k in ends:
            W[:, 0] = end_ops
        else:  # inside a gate's string (dL = dR = rank) or untouched (dL = dR = 1)
            for a in range(dL):
                W[a, a] = Id
        legs = [leg_L, leg_R.conj(), site.leg, site.leg.conj()]
        Ws.append(npc.Array.from_ndarray(W, legs, labels=["wL", "wR", "p", "p*"]))

    return MPO(sites, Ws, bc, IdL=0, IdR=0)


def SzSzJastrowLayerMPO(sites, layer_bonds, bc, v):
    """
        Exact MPO of prod_{(i,j) in layer_bonds} exp(-v Sz_i Sz_j) (for bc='infinite', the product over all unit cell
        translates). Each gate is rank 2, exp(-v Sz_i Sz_j) = cosh(v/4) - sinh(v/4) (2Sz_i)(2Sz_j), so the MPO has
        bond dimension 2 on the cuts crossed by a gate's string and 1 elsewhere.
    """
    site = sites[0]
    Id = site.get_op("Id")
    twoSz = 2 * site.get_op("Sz")
    gate_start = [float(np.cosh(v / 4)) * Id, float(-np.sinh(v / 4)) * twoSz]
    gate_end = [Id, twoSz]
    return TwoSiteGateLayerMPO(sites, layer_bonds, bc, gate_start, gate_end)


def XYJastrowLayerMPO(sites, layer_bonds, bc, v):
    """
        Exact MPO of prod_{(i,j) in layer_bonds} exp(-v (Sx_i Sx_j + Sy_i Sy_j)) (for bc='infinite', the product over
        all unit cell translates). With Sx Sx + Sy Sy = (S+ S- + S- S+)/2, each gate is the rank 4, Sz conserving
            cosh^2(v/4) - sinh^2(v/4) (2Sz_i)(2Sz_j) - sinh(v/2) (S+_i S-_j + S-_i S+_j),
        so the MPO has bond dimension 4 on the cuts crossed by a gate's string and 1 elsewhere. The gates of
        different bonds sharing a site don't commute, so layer_bonds should be site disjoint.
    """
    site = sites[0]
    Id = site.get_op("Id")
    twoSz = 2 * site.get_op("Sz")
    Sp = site.get_op("Sp")
    Sm = site.get_op("Sm")
    # python floats: a numpy scalar on the left of an npc.Array would make numpy broadcast over it
    a, b, c = float(np.cosh(v / 4) ** 2), float(-np.sinh(v / 4) ** 2), float(-np.sinh(v / 2))
    gate_start = [a * Id, b * twoSz, c * Sp, c * Sm]
    gate_end = [Id, twoSz, Sm, Sp]
    return TwoSiteGateLayerMPO(sites, layer_bonds, bc, gate_start, gate_end)


def StrangLayerSequence(n_layers, n_steps):
    """
        [(layer, weight)] of the second order Trotter (Strang) product of exp(-sum_l H_l) in n_steps steps of size
        delta = 1/n_steps, in order of application to the state:
            [L_0(delta/2) ... L_{n-2}(delta/2) L_{n-1}(delta) L_{n-2}(delta/2) ... L_0(delta/2)]^n_steps,
        where weight is the coefficient of H_l in the exponent of L_l. Adjacent applications of the same layer are
        merged (their exponents commute), so the weights of each layer sum to 1.
    """
    assert n_layers >= 1 and n_steps >= 1
    delta = 1. / n_steps
    step = ([(l, delta / 2) for l in range(n_layers - 1)] + [(n_layers - 1, delta)]
            + [(l, delta / 2) for l in reversed(range(n_layers - 1))])
    sequence = []
    for layer, weight in step * n_steps:
        if sequence and sequence[-1][0] == layer:
            sequence[-1] = (layer, sequence[-1][1] + weight)
        else:
            sequence.append((layer, weight))
    return sequence


def ApplyMPOsWithTruncation(psi, mpos, trunc_par):
    """
        Applies the (non-unitary) MPOs to psi in order, in place, truncating with trunc_par after each one and keeping
        psi normalized. For infinite MPS, the canonical form is recomputed (transfer matrix) before truncating, since
        a non-unitary MPO breaks it everywhere. Returns the accumulated TruncationError.
    """
    trunc_err = TruncationError()
    trunc_par = asConfig(trunc_par, "truncation")  # parse once, not in every compress_svd
    for mpo in mpos:
        mpo.apply_naively(psi)
        if not psi.finite:
            # the naive application leaves linearly dependent bond states; canonical_form_infinite2 alone stalls on
            # the resulting rank-deficient fixed point, infinite1 projects them out (at ~1e-7 precision in S) and
            # infinite2 then restores machine precision
            psi.canonical_form_infinite1()
            psi.canonical_form_infinite2(tol=iMPS_canonical_form_tol)
        trunc_err += psi.compress_svd(trunc_par)
        psi.norm = 1.
    if psi.finite:
        psi.canonical_form()
    else:
        psi.canonical_form_infinite2(tol=iMPS_canonical_form_tol)
    return trunc_err


def ApplyNNSzSzJastrow(psi, spin_lat, v, trunc_par):
    """
        psi -> exp(-v sum_<ij> Sz_i Sz_j) psi / norm, in place, with <ij> the nearest neighbors of `spin_lat`, whose
        MPS ordering must match psi. v > 0 suppresses aligned neighbors.
        The S^z terms commute, so the exponential is an exact product of two-site gates, applied in layers of
        bond dimension 2 MPOs; the only approximation is truncating with trunc_par after each layer.
        Returns the accumulated TruncationError.
    """
    if v == 0:
        return TruncationError()
    assert spin_lat.N_sites == psi.L and spin_lat.bc_MPS == psi.bc, "lattice doesn't match the MPS"

    layers = GroupBondsIntoMPOLayers(NearestNeighborMPSBonds(spin_lat), psi.L, psi.finite)
    trunc_par["svd_min"] /= len(layers)
    mpos = (SzSzJastrowLayerMPO(psi.sites, layer_bonds, psi.bc, v) for layer_bonds in layers)
    return ApplyMPOsWithTruncation(psi, mpos, trunc_par)


def ApplyNNXYJastrow(psi, spin_lat, v, n_trotter, trunc_par):
    """
        psi -> exp(-v sum_<ij> (Sx_i Sx_j + Sy_i Sy_j)) psi / norm, in place, with <ij> the nearest neighbors of
        `spin_lat`, whose MPS ordering must match psi. v > 0 suppresses in-plane aligned neighbors.
        The bond terms on bonds sharing a site don't commute, so the bonds are grouped into site disjoint layers
        (each an exact bond dimension 4 MPO) and the exponential is approximated by the second order Trotter
        (Strang) product over the layers with n_trotter steps, with an error O(v^3 / n_trotter^2). Each gate
        conserves Sz, and the Trotterized Jastrow factor stays real, symmetric and positive.
        Returns the accumulated TruncationError.
    """
    if v == 0:
        return TruncationError()
    assert spin_lat.N_sites == psi.L and spin_lat.bc_MPS == psi.bc, "lattice doesn't match the MPS"

    layers = GroupBondsIntoMPOLayers(NearestNeighborMPSBonds(spin_lat), psi.L, psi.finite, site_disjoint=True)
    trunc_par["svd_min"] /= len(layers)
    sequence = StrangLayerSequence(len(layers), n_trotter)
    print(f"XY Jastrow: {len(layers)} layers, {len(sequence)} layer applications")
    layer_mpos = {}
    for key in set(sequence):
        layer, weight = key
        layer_mpos[key] = XYJastrowLayerMPO(psi.sites, layers[layer], psi.bc, weight * v)
    return ApplyMPOsWithTruncation(psi, (layer_mpos[key] for key in sequence), trunc_par)


def XYJastrowTrotterSteps(v, trotter_res):
    """
        number of Trotter steps for the xy Jastrow factor of strength v, such that each step has strength at most
        trotter_res: ceil(|v| / trotter_res), with a tolerance so that e.g. v=0.1, trotter_res=0.02 gives 5, not 6.
    """
    assert trotter_res > 0, "jastrow_trotter_res must be positive"
    return max(1, int(np.ceil(abs(v) / trotter_res - 1e-9)))


def SpinonTriangularLatticeMeanFieldGutzwillerProjection(Ly, geometry, bc_MPS, gs_manifold_index, model_type,
                                                         z2_bond_sign=1, helical=False, remove_sites=None,
                                                         nnn_hopping=0.0, circ_hopping=1.0,
                                                         z2_nematic_bond=Z2_NEMATIC_BOND_DEFAULT, nnn_pairing=0.0,
                                                         onsite_pairing=0.0, nn_pairing=0.0, csl_theta=0.0,
                                                         **kwargs):
    """
        SpinonMeanFieldGutzwillerProjection of the triangular lattice ansatz of model_type.
        z2_bond_sign: sign of the bond amplitudes relative to mu, zeta in the Z2 ansatz (see Z2MeanFieldModel).
        z2_nematic_bond: the NN direction (e1, e2 or e2-e1) with the special amplitudes of the nematic Z2 ansatz
                         (Main.Z2_NEMATIC_BONDS); e2 goes around the YC cylinder.
        helical: the helical YC cylinder YCLy-1 (see helical_bc_shift), YC only, without monopole flux.
        remove_sites: spin sites removed from the finite cylinder (Main.ParseRemovedSites; "edges": the odd sector),
                      the mean field ansatz on the fermion lattice without both flavors of each.
        nnn_hopping: nematic NNN hopping of the U(1) Dirac pi flux and Z2{pi}A ansatze, see TriangularGutzwillerSpec.
        circ_hopping: hopping around the YC cylinder (e2 bonds) of the Dirac pi flux, Z2{pi}A and Z2{pi}B ansatze,
                      relative to the other NN bonds.
        nn_pairing: NN singlet pairing of the nematic Z2{pi}B ansatz (model_type_Z2_pi_B), see
                    TriangularGutzwillerSpec.
        nnn_pairing: NNN singlet pairing Delta^NNN of the Z2{pi}B ansatz (model_type_Z2_pi_B), see
                     TriangularGutzwillerSpec.
        onsite_pairing: on-site singlet pairing zeta of the Z2{pi}A ansatz (model_type_Z2_pi_A), see
                        TriangularGutzwillerSpec.
        csl_theta: staggered flux theta, in units of pi, of the chiral spin liquid ansatz (model_type_CSL), see
                   TriangularGutzwillerSpec.
    """
    spec = TriangularGutzwillerSpec(geometry, model_type, z2_bond_sign, helical, remove_sites, nnn_hopping,
                                    circ_hopping, z2_nematic_bond, nnn_pairing, onsite_pairing, nn_pairing,
                                    csl_theta)
    SpinonMeanFieldGutzwillerProjection(spec, Ly, bc_MPS, gs_manifold_index, **kwargs)


def SpinonKagomeMeanFieldGutzwillerProjection(Ly, bc_MPS, gs_manifold_index, **kwargs):
    """ SpinonMeanFieldGutzwillerProjection of the Kagome Dirac pi flux ansatz """
    SpinonMeanFieldGutzwillerProjection(KagomeGutzwillerSpec(), Ly, bc_MPS, gs_manifold_index, **kwargs)


FACTORIZED_DIAGNOSTICS_FILE = "factorized_diagnostics.json"


def FactMaxSweepsKwargs(fact_max_sweeps):
    """ max_sweeps of the factorized projection functions from the fact_max_sweeps input (None: their default) """
    if fact_max_sweeps is None or str(fact_max_sweeps) == "None":
        return {}
    return {"max_sweeps": int(fact_max_sweeps)}


def SectorCorrelationMatricesFromParticleHole(C, tol=1e-10):
    """
        The up and down spinon correlation matrices (C_sigma[i, j] = <f^dag_{j sigma} f_{i sigma}>, spin site order) of
        the particle-hole correlation matrix C of the fermion lattice, whose sites are the (up spinon, down hole) pairs of
        each spin site (h_i = f^dag_{i down}). The hole block is <h^dag_j h_i> = delta_ij - C_down[j, i], so
        C_down = 1 - C_hole^T. Raises NotImplementedError if C couples the two blocks (pairing, or zero modes occupied
        in spin-mixing combinations), which the factorized projection cannot handle.
    """
    C = np.asarray(C)
    off_diagonal = np.max(np.abs(C[0::2, 1::2])) if C.shape[0] > 1 else 0.0
    if off_diagonal > tol:
        raise NotImplementedError(f"C couples the up spinons and the down holes (max |C_up,hole| = {off_diagonal:.2e}): "
                                  "pairing or spin-mixing zero modes, not supported by the factorized projection")
    C_up = C[0::2, 0::2]
    C_down = np.eye(C.shape[0] // 2) - C[1::2, 1::2].T
    return C_up, C_down


# max |C_up - C_down| of a spin symmetric mean field state (FactorizedSectorCorrelationMatrices)
spin_symmetry_tol = 1e-8


def FactorizedSectorCorrelationMatrices(C, tol=spin_symmetry_tol):
    """
        The spinon correlation matrix of both spin sectors of the particle-hole correlation matrix C for the
        factorized projection (SectorCorrelationMatricesFromParticleHole), returned twice as the same array, so the two
        sector (i)MPS are identical. Only spin symmetric mean field states are supported, which is checked: equal
        fillings and C_down = C_up to tol. Raises NotImplementedError for unequal fillings (norm_magz != 0, a magnetic
        field) and for C_down != C_up (a spin symmetry breaking Hamiltonian, or a spin asymmetric choice of degenerate
        zero mode occupations).
        Why one array: C_up and C_down of a spin symmetric state differ by ~1e-15 rounding, which decides which members
        of (exactly) degenerate Schmidt multiplets each sector keeps at the bond dimension cut, so separately built
        sectors can differ (YC5, sector chi 64: 63 and 61 Schmidt values kept).
    """
    C_up, C_down = SectorCorrelationMatricesFromParticleHole(C)
    N_up, N_down = (int(round(np.real(np.trace(Cs)))) for Cs in (C_up, C_down))
    if N_up != N_down:
        raise NotImplementedError(f"unequal sector fillings N_up = {N_up}, N_down = {N_down} (norm_magz != 0 or a "
                                  "magnetic field): the factorized projection needs identical up and down sectors")
    deviation = np.max(np.abs(C_up - C_down)) if C_up.size else 0.0
    if deviation > tol:
        raise NotImplementedError(f"spin symmetry breaking mean field state (max |C_up - C_down| = {deviation:.2e} at "
                                  f"N_up = N_down = {N_up}): the factorized projection needs identical up and down "
                                  "sectors")
    return C_up, C_up


def FactorizedGutzwillerProjection(C, chi_max, sector_chi_max, svd_min, results_dir, max_sweeps=10, tol=1e-10,
                                   checkpoint_dir=None):
    """
        Gutzwiller projection of the U(1) mean field state of the particle-hole correlation matrix C (finite chain) by
        the factorized route (factorized_gutzwiller): one Slater MPS per spin sector with bond dimension sector_chi_max
        (ResolveSectorChiMax), zip-up projection and a variational fit to a spin MPS of bond dimension chi_max. Never
        forms the interleaved 2L-site MPS. Spin symmetric mean field states at zero magnetization only, one sector MPS
        for both spins (FactorizedSectorCorrelationMatrices, raises otherwise). Returns the normalized, Sz conserving MPS (the basis of
        temfpy.gutzwiller.abrikosov_ph) and saves the diagnostics to results_dir/FACTORIZED_DIAGNOSTICS_FILE.
        checkpoint_dir: restart checkpoints (factorized_gutzwiller.checkpoint) of the sector MPS and of the zip-up
                        starting state of the fit, None: off.
    """
    import json
    from factorized_gutzwiller import projected_spin_mps_from_C

    sector_chi_max = ResolveSectorChiMax(sector_chi_max, chi_max)
    C_up, C_down = FactorizedSectorCorrelationMatrices(C)
    sector_trunc = {"chi_max": sector_chi_max, "svd_min": svd_min, "degeneracy_tol": 1e-12}
    psi, diag = projected_spin_mps_from_C(C_up, C_down, sector_trunc, chi_P=chi_max, method="fit",
                                          max_sweeps=max_sweeps, tol=tol, checkpoint_dir=checkpoint_dir)
    diag["sector_chi_max"] = sector_chi_max
    print(f"factorized Gutzwiller projection: N_up={diag['N_up']}, N_down={diag['N_dn']}, sector chi "
          f"{diag['chi0_up']}/{diag['chi0_dn']} (max {sector_chi_max}), projected chi {diag['chi_P']} (max {chi_max}), "
          f"overlap history {diag['overlap_history']}, timings {diag['timings']}")
    with open(results_dir + FACTORIZED_DIAGNOSTICS_FILE, "w") as f:
        json.dump(diag, f, indent=2, default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x))
    return psi


def FactorizedGutzwillerProjectionInfinite(C_data, Ly, chi_max, sector_chi_max, svd_min, virtual_parity, results_dir,
                                           max_sweeps=20, tol=1e-8, guess_sector_chi_max=None, guess_chi_max=None,
                                           checkpoint_dir=None):
    """
        Gutzwiller projection of the U(1) mean field iMPS by the factorized route (factorized_gutzwiller.infinite):
        one Slater iMPS per spin sector with bond dimension sector_chi_max (ResolveSectorChiMax), cut from the long
        chains of C_data (GetFluxSlaterMPS with build_mps=False) as the TeMFpy route does, and a variational fit of a spin
        iMPS of bond dimension chi_max to their projection, starting from the bulk unit cell of the factorized projections
        of the shorter finite cylinders of C_data (their length set by GetFluxSlaterMPS's fact_guess_Lx). The guess's
        sector and projected bond dimensions are guess_sector_chi_max and guess_chi_max (the fact_guess_sector_chi and
        fact_guess_chi inputs; None: factorized_guess_sector_chi_max and factorized_guess_chi_max), each at most
        sector_chi_max and chi_max. virtual_parity selects the sector of c = q_up + q_down - k (the projected bond
        charge), whose parity is the fermion parity kept by iMPSAbrikosovPH on the virtual legs. Zero magnetization
        and a spin symmetric mean field state only (FactorizedSectorCorrelationMatrices, raises otherwise): one sector
        iMPS serves both spins. Returns the canonical, Sz conserving iMPS and saves the diagnostics to results_dir/FACTORIZED_DIAGNOSTICS_FILE.
        checkpoint_dir: restart checkpoints (factorized_gutzwiller.checkpoint) of the sector iMPS and of the fit's
                        initial guess: pickled there once built, and loaded instead of rebuilt by a rerun with the same
                        inputs, which then gives the same iMPS. None: off.
    """
    import json
    import time
    from factorized_gutzwiller import infinite as fg_inf
    from factorized_gutzwiller.checkpoint import StageCheckpoint, matrix_fingerprint

    sector_chi_max = ResolveSectorChiMax(sector_chi_max, chi_max, "infinite")
    cell = C_data["sites_per_cell"] // 2   # spin sites per unit cell
    diag = {"sector_chi_max": sector_chi_max, "chi_max": chi_max, "virtual_parity": virtual_parity, "timings": {}}

    t0 = time.perf_counter()
    # spin symmetric (checked) at zero magnetization: one sector iMPS for both spins
    (C_sector_short, _), (C_sector_long, _) = (FactorizedSectorCorrelationMatrices(C_data[k])
                                               for k in ("C_short", "C_long"))
    checkpoint = StageCheckpoint(checkpoint_dir)
    sector_key = {"C_short": matrix_fingerprint(C_data["C_short"]), "C_long": matrix_fingerprint(C_data["C_long"]),
                  "sector_chi_max": int(sector_chi_max), "svd_min": float(svd_min), "cell": int(cell),
                  "cut": int(C_data["cut"])}

    def BuildSectorIMPS():
        psi, err = fg_inf.sector_imps(C_sector_short, C_sector_long, sector_chi_max, cell, C_data["cut"] // 2,
                                      svd_min=svd_min)
        return psi, str(err)
    psi_sector, error = checkpoint.get_or_build("sector_imps", sector_key, BuildSectorIMPS)
    diag.update({"chi0": max(psi_sector.chi), "C_to_iMPS_error": str(error)})
    sector_data = fg_inf.SectorCellData(psi_sector, psi_sector.copy())
    if sector_data.Nu != sector_data.Nd:
        raise NotImplementedError(f"factorized iMPS projection needs N_up = N_down per unit cell, got "
                                  f"{sector_data.Nu}, {sector_data.Nd}")
    diag["N_per_cell"] = sector_data.Nu
    diag["timings"]["sector_imps"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    guess_sector_cap, guess_cap = FactGuessChiCaps(guess_sector_chi_max, guess_chi_max)
    guess_sector_chi = min(sector_chi_max, guess_sector_cap)
    guess_chi = min(chi_max, guess_cap)
    guess_key = {"C_guess_short": matrix_fingerprint(C_data["C_guess_short"]),
                 "C_guess_long": matrix_fingerprint(C_data["C_guess_long"]), "cell": int(cell),
                 "cut_guess": int(C_data["cut_guess"]), "guess_sector_chi": int(guess_sector_chi),
                 "guess_chi": int(guess_chi), "Ly": int(Ly)}

    def BuildInitialGuess():
        imps, err, _ = fg_inf.initial_imps_from_finite(C_data["C_guess_short"], C_data["C_guess_long"], cell,
                                                       C_data["cut_guess"] // 2, guess_sector_chi, guess_chi, Ly,
                                                       split=FactorizedSectorCorrelationMatrices)
        return imps, str(err)
    guess, guess_error = checkpoint.get_or_build("initial_guess", guess_key, BuildInitialGuess)
    diag["resumed_from_checkpoint"] = list(checkpoint.loaded)
    diag.update({"guess_columns": [C_data["n_guess"] * cell // Ly, (C_data["n_guess"] + 1) * cell // Ly],
                 "guess_sector_chi_max": guess_sector_chi, "guess_chi_max": guess_chi,
                 "guess_MPS_to_iMPS_error": str(guess_error)})
    diag["timings"]["initial_guess"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    psi, engine = fg_inf.fit_infinite(guess, sector_data, chi_max, max_sweeps=max_sweeps, tol_theta_diff=tol,
                                      c_parity=virtual_parity)
    diag["timings"]["fit"] = time.perf_counter() - t0
    diag.update({"chi_P": max(psi.chi), "sweeps": engine.sweeps,
                 "last_sweep_theta_diff": max(engine._theta_diff) if engine._theta_diff else None,
                 "converged": bool(engine._theta_diff) and max(engine._theta_diff) < tol,
                 "sweep_history": engine.sweep_history})
    print(f"factorized Gutzwiller iMPS projection: N per cell {sector_data.Nu}, sector chi {diag['chi0']} "
          f"(max {sector_chi_max}, C_to_iMPS {error}), guess from {diag['guess_columns']} columns "
          f"(MPS_to_iMPS {guess_error}), projected chi {diag['chi_P']} (max {chi_max}), {engine.sweeps} sweeps, last "
          f"theta diff {diag['last_sweep_theta_diff']}, timings {diag['timings']}")
    if not diag["converged"]:
        print(f"WARNING: factorized iMPS fit not converged to {tol} in {max_sweeps} sweeps")
    with open(results_dir + FACTORIZED_DIAGNOSTICS_FILE, "w") as f:
        json.dump(diag, f, indent=2, default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x))
    return psi


def SpinonMeanFieldGutzwillerProjection(spec, Ly, bc_MPS, gs_manifold_index, Lx=6, chi_max=3000, flux=0.0,
                                        norm_magz=0.0, monopole_Q=0, iMPS_Lx_factor=Lx_short_factor_temfpy_iMPS,
                                        svd_min=None, jastrow_nn_zz=0.0, jastrow_chi_max=None, jastrow_nn_xy=0.0,
                                        jastrow_trotter_res=None, virtual_parity=None, gutz_method=GUTZ_METHOD_TEMFPY,
                                        sector_chi_max=None, fact_max_sweeps=None, fact_guess_Lx=None,
                                        fact_guess_sector_chi=None, fact_guess_chi=None):
    """
        Gutzwiller projected mean field ansatz of the GutzwillerLatticeSpec spec, with an optional Jastrow factor, and
        its spin correlations.
        gutz_method: GUTZ_METHOD_TEMFPY: the Slater MPS of the interleaved (up spinon, down hole) chain with bond
                     dimension chi_max, then temfpy's abrikosov_ph. GUTZ_METHOD_FACTORIZED: FactorizedGutzwillerProjection
                     (finite MPS) or FactorizedGutzwillerProjectionInfinite (iMPS), for spin symmetric U(1) ansatze
                     without pairing at zero magnetization, whose projected (i)MPS has bond dimension chi_max.
        sector_chi_max: bond dimension of each spin sector Slater (i)MPS of the factorized projection
                        (ResolveSectorChiMax, the default depends on bc_MPS).
        fact_max_sweeps: maximal number of variational fit sweeps of the factorized projection, None: the default of
                         FactorizedGutzwillerProjection (finite) / FactorizedGutzwillerProjectionInfinite.
        fact_guess_Lx, fact_guess_sector_chi, fact_guess_chi: the initial guess of the factorized iMPS fit: the least
                         number of columns of the shorter finite cylinder (Main.FactGuessCells), and the sector and
                         projected bond dimensions of its factorized projection; None: the defaults
                         (factorized_guess_min_Lx, factorized_guess_sector_chi_max, factorized_guess_chi_max). Only for
                         the factorized projection of an iMPS (Main.FactGuessDirTag).
        virtual_parity: fermion number parity of the virtual legs kept in the projected iMPS (see iMPSAbrikosovPH),
                        None means Main.VIRTUAL_PARITY_DEFAULT (0 for finite MPS, which only have the even sector).
                        "both" (infinite MPS, TeMFpy route): the one Slater iMPS is projected to both parities, each saved,
                        with its correlations, in the case directory of the explicit virtual_parity 0 / 1 (next to the
                        job directory on the cluster); this saves building the Slater iMPS twice.
        jastrow_nn_zz: v of the Jastrow factor exp(-v sum_<ij> Sz_i Sz_j) applied after the projection (0 = none).
        jastrow_nn_xy: v of the Jastrow factor exp(-v sum_<ij> (Sx_i Sx_j + Sy_i Sy_j)) applied after the projection
                       (0 = none), Trotterized with ceil(|jastrow_nn_xy| / jastrow_trotter_res) second order steps.
                       Only one of jastrow_nn_zz, jastrow_nn_xy may be nonzero.
        jastrow_trotter_res: None means default_jastrow_trotter_res.
        jastrow_chi_max: bond dimension cap while applying the Jastrow factor, None means
                         jastrow_chi_max_default_factor times the maximal chi of the projected state (before the Jastrow).
    """
    assert jastrow_nn_zz == 0.0 or jastrow_nn_xy == 0.0, "only one of the zz and xy Jastrow factors is supported"
    jastrow_trotter_res = ResolveJastrowTrotterRes(jastrow_trotter_res)
    assert gutz_method in (GUTZ_METHOD_TEMFPY, GUTZ_METHOD_FACTORIZED), f"unknown gutz_method {gutz_method}"
    factorized = (gutz_method == GUTZ_METHOD_FACTORIZED)
    if factorized and norm_magz != 0:
        raise NotImplementedError("the factorized projection needs identical up and down sectors: zero magnetization "
                                  "only (FactorizedSectorCorrelationMatrices)")

    parities = VirtualParitiesToRun(virtual_parity, bc_MPS, gutz_method)  # raises for an unsupported 'both'
    both = len(parities) > 1
    # the initial guess settings, passed on (and to the case dir name) only when set; raises for non-default ones
    # outside the factorized iMPS route
    fact_guess = {name: value for name, value in (("fact_guess_Lx", fact_guess_Lx),
                                                  ("fact_guess_sector_chi", fact_guess_sector_chi),
                                                  ("fact_guess_chi", fact_guess_chi))
                  if value is not None and str(value) != "None"}
    FactGuessDirTag(gutz_method, bc_MPS, Lx, **fact_guess)

    print(f"norm_magz: {norm_magz}")
    site = FermionSite(conserve='N')
    spin_site = SpinHalfSite(conserve='Sz')
    gutzwiller_results_dir = spec.results_dir_name
    if local:
        gutzwiller_results_dir = glob_results_dir + gutzwiller_results_dir

    spinfull = True
    particle_hole = spinfull
    debug = False
    assert((bc_MPS == "finite") or (bc_MPS == "infinite"))
    finite = (bc_MPS == "finite")
    assert all(parity in (0, 1) for parity in parities), f"virtual_parity must be 0, 1 or 'both', got {parities}"
    assert not finite or parities == [0], "finite MPS only have the even virtual parity sector"

    def ParityResultsDir(case_virtual_parity):
        """ the results directory of a parity: for 'both' the one of the explicit virtual_parity, next to the case
            directory of the job (./) on the cluster """
        if not local and not both:
            return "./"
        return spec.case_dir(gutzwiller_results_dir if local else "../", Lx, Ly, chi_max, flux, bc_MPS,
                             gs_manifold_index, norm_magz, monopole_Q, svd_min=svd_min, jastrow_nn_zz=jastrow_nn_zz,
                             jastrow_chi_max=jastrow_chi_max, jastrow_nn_xy=jastrow_nn_xy,
                             jastrow_trotter_res=jastrow_trotter_res, virtual_parity=case_virtual_parity,
                             gutz_method=gutz_method, sector_chi_max=sector_chi_max,
                             **({} if iMPS_Lx_factor == Lx_short_factor_temfpy_iMPS
                                else {"iMPS_Lx_factor": iMPS_Lx_factor}),
                             **({} if fact_max_sweeps is None else {"fact_max_sweeps": fact_max_sweeps}),
                             **fact_guess)

    # before Lx is replaced by that of the lattice, and svd_min by its default
    results_dirs = [ParityResultsDir(parity if both else virtual_parity) for parity in parities]
    results_dir = None if both else results_dirs[0]   # the Slater step has no results for an iMPS

    if svd_min is None:
        svd_min = svd_min_slater_default
    slater_trunc_par = {"chi_max": chi_max, "svd_min": svd_min, "degeneracy_tol": 1e-12}

    psi_pi_flux, C, fermion_lat = GetFluxSlaterMPS(spec, Lx, Ly, spinfull, site, slater_trunc_par, bc_MPS,
                                                   gs_manifold_index, flux=flux, particle_hole=particle_hole,
                                                   norm_magz=norm_magz, monopole_Q=monopole_Q,
                                                   iMPS_Lx_factor=iMPS_Lx_factor, results_dir=results_dir,
                                                   build_mps=not factorized, fact_guess_Lx=fact_guess_Lx)
    # np.savetxt(results_dir + "C_slater.csv", C)

    if not factorized:
        if debug and finite:
            mean_field_params = spec.mean_field_params(flux, monopole_Q, particle_hole)
            mean_field_params.update({"lattice": spec.fermion_lattice(site, Lx, Ly, spinfull, bc_MPS),
                                      "init_H_MPO": True})
            mean_field_model = spec.mean_field_model(mean_field_params)

            fig, ax_lat = plt.subplots(figsize=(6,5))
            PlotModelHoppingsByPhase(mean_field_model, ax_lat, plot_order=False)
            if local:
                plt.show()

            print(f"energy per mode of the mean field gs = "
                  f"{mean_field_model.H_MPO.expectation_value(psi_pi_flux) / (0.5 * mean_field_model.lat.N_sites)}")

        psi_pi_flux.canonical_form()

        RescaleMPSForGutzwiller(psi_pi_flux)

    # the Slater state is built once, each parity is a projection of it
    for ind_parity, (parity, parity_results_dir) in enumerate(zip(parities, results_dirs)):
        if factorized:
            if finite:
                psi_projected = FactorizedGutzwillerProjection(C, chi_max, sector_chi_max, svd_min,
                                                               parity_results_dir, checkpoint_dir=parity_results_dir,
                                                               **FactMaxSweepsKwargs(fact_max_sweeps))
            else:
                psi_projected = FactorizedGutzwillerProjectionInfinite(C, Ly, chi_max, sector_chi_max, svd_min,
                                                                       parity, parity_results_dir,
                                                                       guess_sector_chi_max=fact_guess_sector_chi,
                                                                       guess_chi_max=fact_guess_chi,
                                                                       checkpoint_dir=parity_results_dir,
                                                                       **FactMaxSweepsKwargs(fact_max_sweeps))
        else:
            # the projection is in place: all but the last parity project a copy, the last one the Slater state
            if ind_parity < len(parities) - 1:
                psi_projected = psi_pi_flux.copy()
            else:
                psi_projected, psi_pi_flux = psi_pi_flux, None

            if particle_hole:
                if finite:
                    gutz.abrikosov_ph(psi_projected, inplace=True)
                else:
                    iMPSAbrikosovPH(psi_projected, parity)
            else:
                assert(finite)
                gutz.abrikosov(psi_projected, inplace=True)

        if both:
            print(f"virtual parity {parity} projected, results in {parity_results_dir}")
        SaveProjectedGutzwillerState(psi_projected, spec, fermion_lat, spin_site, bc_MPS, parity_results_dir,
                                     particle_hole, factorized and not finite, jastrow_nn_zz, jastrow_chi_max,
                                     jastrow_nn_xy, jastrow_trotter_res)
        if factorized:
            # the results are saved: the restart checkpoints of the projection are no longer needed
            from factorized_gutzwiller.checkpoint import remove_checkpoints
            remove_checkpoints(parity_results_dir)
        del psi_projected


def SaveProjectedGutzwillerState(psi_pi_flux, spec, fermion_lat, spin_site, bc_MPS, results_dir, particle_hole,
                                 fit_infinite_mps, jastrow_nn_zz, jastrow_chi_max, jastrow_nn_xy,
                                 jastrow_trotter_res):
    """
        The part of SpinonMeanFieldGutzwillerProjection after the projection to the spin (i)MPS psi_pi_flux: the
        optional Jastrow factor, saving psi, its lattice and its spin correlations (and their structure factors) to
        results_dir. fit_infinite_mps: psi_pi_flux is the iMPS of the factorized fit, whose unit cell width is set here.
    """
    finite = (bc_MPS == "finite")
    # the spin lattice of the projected MPS: same geometry and bc as the fermion lattice, grouping its (up, down)
    # site pairs gives this ordering
    Lx, Ly = fermion_lat.Ls
    bc = fermion_lat.boundary_conditions
    spin_lat = spec.spin_lattice(spin_site, Lx, Ly, bc_MPS, bc)
    if fit_infinite_mps:
        psi_pi_flux.unit_cell_width = spin_lat.mps_unit_cell_width   # the fit uses the MPS length

    if jastrow_nn_zz != 0.0 or jastrow_nn_xy != 0.0:
        assert particle_hole, "Jastrow factor needs the spin MPS of the particle-hole projection"
        if jastrow_chi_max is None:
            jastrow_chi_max = int(np.ceil(jastrow_chi_max_default_factor * max(psi_pi_flux.chi)))
        print(f"Jastrow chi_max: {jastrow_chi_max} (projected state chi {max(psi_pi_flux.chi)})")
        jastrow_trunc_par = {"chi_max": jastrow_chi_max}
        if jastrow_nn_zz != 0.0:
            jastrow_trunc_par["svd_min"] = jastrow_default_total_trunc
            jastrow_trunc_err = ApplyNNSzSzJastrow(psi_pi_flux, spin_lat, jastrow_nn_zz, jastrow_trunc_par)
            print(f"zz Jastrow v={jastrow_nn_zz}: truncation error {jastrow_trunc_err.eps}, chi {max(psi_pi_flux.chi)}")
        else:
            jastrow_trotter_steps = XYJastrowTrotterSteps(jastrow_nn_xy, jastrow_trotter_res)
            jastrow_trunc_par["svd_min"] = jastrow_default_total_trunc / jastrow_trotter_steps
            jastrow_trunc_err = ApplyNNXYJastrow(psi_pi_flux, spin_lat, jastrow_nn_xy, jastrow_trotter_steps,
                                                 jastrow_trunc_par)
            print(f"xy Jastrow v={jastrow_nn_xy}, {jastrow_trotter_steps} Trotter steps (resolution "
                  f"{jastrow_trotter_res}): truncation error "
                  f"{jastrow_trunc_err.eps}, chi {max(psi_pi_flux.chi)}")

    with open(results_dir + 'psi_gutzwiller' + ".pkl", 'wb') as f:
        pickle.dump(psi_pi_flux, f)
    # the lattice the MPS lives on (one site per MPS site, its geometry, bc and order), for evaluating Hamiltonians on
    # psi later; not lattice.pkl, which is the (longer, for an iMPS) lattice of the correlations
    assert spin_lat.N_sites == psi_pi_flux.L, f"spin lattice has {spin_lat.N_sites} sites, the MPS {psi_pi_flux.L}"
    with open(results_dir + MPS_LATTICE_FILE, 'wb') as f:
        pickle.dump(spin_lat, f)

    assert(abs(psi_pi_flux.overlap(psi_pi_flux) - 1.0) < 1e-7)

    if not particle_hole:
        return

    # correlations and their saving as in TriangularJ1J2DMRG (Main.py)
    lat_for_corr = spin_lat
    if not finite:
        Lx_large = spec.Lx_correlations(Lx, Ly)
        lat_for_corr = spec.spin_lattice(spin_site, Lx_large, Ly, bc_MPS, bc)
    fig_lat, ax_lat = plt.subplots(figsize=(6, 5))
    PlotLattice(lat_for_corr, ax_lat)

    # the total, transverse (xx) and longitudinal (zz) correlations and structure factors; all structure factors
    # are on the same, doubled-resolution k grid
    n1, n2 = 2 * lat_for_corr.Ls[0], 2 * lat_for_corr.Ls[1]
    special_bz_points = spec.special_bz_points()
    spin_components_output = SpinComponentsOutput(psi_pi_flux, lat_for_corr, special_bz_points, n1=n1, n2=n2)
    spin_corr_x = spin_components_output["corr"]["total"]
    ks, spin_corr_k = ComputeMomentumSpaceStructureFactor(spin_corr_x, lat_for_corr, assert_realness=False,
                                                          n1=n1, n2=n2)

    fig_corr_k, ax_corr_k = plt.subplots(figsize=(6, 5))
    plot_structure_factor(ks, spin_corr_k, lat_for_corr, ax_corr_k, mode='voronoi',
                          n_repeat=spec.structure_factor_n_repeat)
    spec.plot_brillouin_zone(ax_corr_k, spin_site, bc_MPS)
    ax_corr_k.set_title("Spin Correlations")

    special_points_structure_factor = calculateStructureFactorAtSpecialPoints(lat_for_corr, spin_corr_x,
                                                                             special_bz_points)

    SaveSimulationOutput(results_dir, spin_corr_x, ks, spin_corr_k, fig_corr_k, fig_lat,
                         special_points_structure_factor=special_points_structure_factor, lattice=lat_for_corr,
                         spin_components_output=spin_components_output)
    plt.close(fig_lat)
    plt.close(fig_corr_k)


def TryMonopoleModelHofstadter(output_dir, Lx, Ly, plot=True,
                               bc=('open', 'periodic'), bc_MPS="finite", flux=0.0):
    """
        spectrum of the monopole condensate model vs. monopole charge
    """
    fermion_site = FermionSite(conserve='N')
    particle_hole = False
    lat = BuildTriangularLattice(Lx, Ly, fermion_site, bc_MPS, bc=bc)

    if plot:
        fig, ax = plt.subplots(figsize=(6, 5))
    debug = False
    if debug:
        monopole_model = MonopoleCondensatePiFluxModel({"init_H_MPO": False, "lattice": lat, "flux":flux,
                                                        "monopole_Q": 1, "particle_hole": particle_hole})
        PrintCouplings(monopole_model)
        fig, ax = plt.subplots()
        #PlotLattice(lat, ax)
        PlotModelHoppingsByPhase(monopole_model, ax, plot_order=True)
        if local:
            plt.show()
        exit(1)

    monopole_Qs = np.arange(0, Lx*Ly)
    energies = np.zeros((Lx * Ly, monopole_Qs.shape[0]))
    for monopole_Q in monopole_Qs:
    # for monopole_Q in range(2):
        pi_flux_model_params = {"init_H_MPO": False, "lattice": lat,
                                "monopole_Q": monopole_Q, "flux":flux, "particle_hole": particle_hole}
        monopole_model = MonopoleCondensatePiFluxModel(pi_flux_model_params)
        H = CreateHamiltonianMatrixFromCouplingsList(monopole_model, lat.N_sites, dtype=np.complex128)
        if(len(lat.unit_cell_positions) == 2): # spinfull
            H_up = H[0::2, 0::2]
            H_down = H[1::2, 1::2]
            e_up, _ = eigh(H_up)
            e_down, _ = eigh(H_down)
            energies[:, monopole_Q] = e_up
            e = np.concatenate([e_up, e_down])
        else:
            e, _ = eigh(H)
            energies[:, monopole_Q] = e
        if plot:
            ax.plot(monopole_Q / (Lx*Ly) * np.ones(e.shape), e, "bo", markersize=1)

    if plot:
        ax.set_xlabel(r"$\phi / 2\pi$")
        ax.set_ylabel(r"$\epsilon$")
        fig.savefig(f"{output_dir}Hofstadter_Lx_{Lx}_Ly_{Ly}_x_{bc[0]}.png", bbox_inches='tight')
        if local:
            plt.show()

    return energies


def CheckMegnatizedPiFluxEnergyVsMonopoleDensity(Lx, Ly, norm_magz, bc, ax, fig, color="b", plot=True, save_dir=None):
    """
        Calculate the single particle spectrum of the spinless pi-flux model with finite monopole density,
        then determine occupation of energy levels from magnetization (the spinfull spectrum is just the spinless
        spectrum twice) and calculate the total energy per monopole charge in the given magnetization.
    """
    single_particle_energies = TryMonopoleModelHofstadter(None, Lx, Ly, plot=False, bc=bc)
    energies = np.zeros(single_particle_energies.shape[0])
    N_filling = Lx * Ly
    abs_magz = AbsMagzFromNormMagz(norm_magz, N_filling)
    N_up = int(np.ceil(N_filling // 2 + abs_magz))
    assert(N_up <= N_filling)
    N_down = N_filling - N_up
    assert((N_up + N_down) == N_filling)

    for monopole_Q in range(single_particle_energies.shape[1]):
        e_Q = single_particle_energies[:, monopole_Q]
        energy_up = np.sum(e_Q[0:N_up])
        energy_down = np.sum(e_Q[0:N_down])
        energies[monopole_Q] = (energy_up + energy_down) / N_filling

    if plot:
        ax.axvline(norm_magz / 2, linestyle="--", color='black', linewidth=0.6, alpha=0.75)
        ax.axvline(norm_magz, linestyle="--", color='black', linewidth=0.6, alpha=0.75)
        ax.plot(np.arange(0, energies.shape[0]) / energies.shape[0], energies, color+"o",
                label=f"x {bc[0]}")
        ax.set_xlabel(r"$\phi / 2\pi$")
        ax.set_ylabel(r"$e$")
        ax.set_title(f"Noninteracting Total Energy vs. Monopole Flux for Lx,Ly={Lx,Ly}")
        ax.legend()
        if save_dir is not None:
            fig.savefig(save_dir + f"/noninteracting_mon_energies_magz_{norm_magz:.4f}.png", bbox_inches='tight')
    return np.min(energies)


def CheckOptimalMonopoleStateEnergyVsMagnetization(Lx, Ly, bc=("open", "periodic")):
    norm_magzs = np.array([0., 2., 4., 6., Lx*Ly/6, Lx*Ly/3., Lx*Ly/2]) / (Lx * Ly)
    es = []
    for norm_magz in norm_magzs:
        e = CheckMegnatizedPiFluxEnergyVsMonopoleDensity(Lx, Ly, norm_magz, bc, None, None, plot=False)
        es.append(e)

    fig, ax = plt.subplots(figsize=(5,6))
    ax.plot(norm_magzs, es, "o")
    ax.set_xlabel(r"$m$")
    ax.set_ylabel(r"$min_{Q}\{E\}$")
    if local:
        plt.show()


def DetermineSpinsOccupation(N_spins, H, e):
    eps_round = 1e-14
    Ef = e[N_spins - 1] + eps_round

    H_up = H[0::2, 0::2]
    H_down = H[1::2, 1::2]
    e_up, _ = eigh(H_up)
    e_down, _ = eigh(H_down)
    for i in range(e_up.shape[0]):
        assert (np.min(np.abs(e_up[i] - e)) < 3e-14)
        assert (np.min(np.abs(e_down[i] - e)) < 3e-14), f"e_down doesn't match full Hamiltonian e, err={np.min(np.abs(e_down[i] - e))} for i = {i}, e_down={e_down[i]}"

    N_up = int(np.argmax(e_up > Ef))
    N_down = int(np.argmax(e_down > Ef))
    assert((N_up + N_down) == N_spins)
    return N_up, N_down


def checkPiFluxFreeSpinCorrelations():
    Lx, Ly = 30, 6
    site = FermionSite('N')
    bc_exact = ("periodic", "periodic")
    geometry = "XC"
    flux = 1.0
    abs_magz = 0
    Q = 0
    spinfull_fermions = True
    gs_manifold_index = 0
    triangular_lat = BuildTriangularLattice(Lx, Ly, site, "finite",
                                            bc_exact, geometry, spinfull_fermions)
    pi_flux_parameters = {"init_H_MPO": False, "monopole_Q": Q, "flux": flux,
                          "particle_hole": spinfull_fermions, "lattice": triangular_lat}
    C_x_exact, _ = CalculateExactCMatrixForPiFlux(gs_manifold_index, pi_flux_parameters,
                                                  model_type_dirac, abs_magz=abs_magz)
    fig_exact, ax_exact = plt.subplots(figsize=(5, 6))
    spin_spin_corr = FreeFermionSpinCorrelations(C_x_exact, pi_flux_parameters["particle_hole"])
    spin_triangular_lat = BuildTriangularLattice(Lx, Ly, site, "finite", bc_exact, geometry)

    special_bz_points = getTriangularLatticeSpecielBzPoints()
    M1, M2, M3 = special_bz_points["M1"], special_bz_points["M2"], special_bz_points["M3"]
    Ms = (M1, M2, M3)
    for i_M, M in enumerate(Ms):
        S_M = ComputeMomentumSpaceStructureFactor(spin_spin_corr, spin_triangular_lat, Kx=M[0], Ky=M[1])[-1]
        print(f"spin structure factor at M{i_M+1}: {S_M}")


    ks, C_k = ComputeMomentumSpaceStructureFactor(spin_spin_corr, spin_triangular_lat)
    plot_structure_factor(ks, C_k, lat=spin_triangular_lat, ax=ax_exact, show_kpoints=False)
    # Ky0_ind = np.argmin(np.abs(Ky[:, 0] - M1[1]))
    # C_ky0_slice = C_k[Ky0_ind, :]
    # fig_slice, ax_slice = plt.subplots(figsize=(5, 6))
    # ax_slice.plot(Kx[0, :], np.abs(C_ky0_slice), "o")
    # ImshowMatrix(ax_exact, fig_exact, Kx, Ky, np.abs(C_k))

    ax_exact.set_xlabel(r"$k_x$")
    ax_exact.set_ylabel(r"$k_y$")
    lat_for_bz = BuildTriangularLattice(1, 1, site, "finite", bc_exact, "YC")
    lat_for_bz.plot_brillouin_zone(ax_exact)
    ax_exact.set_aspect('equal')
    fig_exact.savefig(meetings_dir + f"Free Fermions Static Correlations/{geometry}_Lx_{Lx}_Ly_{Ly}_flux_{flux}.png",
                      bbox_inches='tight')
    plt.show()


def checkXC8SlaterCorrelations():
    geometry = "XC"
    flux = 0.0
    gs_manifold_index = 0
    Ly = 4
    temfpy_dir = (glob_results_dir + f"LocalGutzwillerResults/Dirac_infinite_Lx_2_Ly_{Ly}_" +
                  "chi_25000_flux_{flux}_{geometry}_gsindex_{gs_manifold_index}/")
    spinfull_fermions = True

    Lx = 10
    site = FermionSite('N')
    bc_exact = ("open", "periodic")
    abs_magz = 0
    Q = 0

    triangular_lat = BuildTriangularLattice(Lx, Ly, site, "finite",
                                            bc_exact, geometry, spinfull_fermions)
    pi_flux_parameters = {"init_H_MPO": False, "monopole_Q": Q, "flux": flux,
                          "particle_hole": spinfull_fermions, "lattice":triangular_lat}
    C_x_exact, _ = CalculateExactCMatrixForPiFlux(gs_manifold_index, pi_flux_parameters,
                                                  model_type_dirac, abs_magz=abs_magz)

    fig_exact, ax_exact = plt.subplots(figsize=(5, 6))
    plot_spatial = False
    if plot_spatial:
        x, y = np.arange(0, C_x_exact.shape[0]), np.arange(0, C_x_exact.shape[1])
        X, Y = np.meshgrid(x, y)
        ImshowMatrix(ax_exact, fig_exact, X, Y, C_x_exact)
        C_x_temfpy = np.loadtxt(temfpy_dir + "slater_correlations.csv")
        fig_temfpy, ax_temfpy = plt.subplots(figsize=(5, 6))
        ImshowMatrix(ax_temfpy, fig_temfpy, X, Y, C_x_temfpy)
        #rel_diff = (C_x_exact - C_x_temfpy) / (np.abs(C_x_exact) + np.abs(C_x_temfpy))
        #rel_diff[np.abs(C_x_exact) < 1e-12] = 0.0
        #rel_diff[np.abs(C_x_temfpy) < 1e-12] = 0.0
        #ImshowMatrix(ax_diff, fig_diff, X, Y, rel_diff)
    else:
        spin_spin_corr = FreeFermionSpinCorrelations(C_x_exact, pi_flux_parameters["particle_hole"])
        spin_triangular_lat = BuildTriangularLattice(Lx, Ly, site, "finite", bc_exact, geometry)
        ks, C_k = ComputeMomentumSpaceStructureFactor(spin_spin_corr, spin_triangular_lat)
        plot_structure_factor(ks, C_k, triangular_lat, ax_exact)
        lat_for_bz = BuildTriangularLattice(1, 1, site, "finite", bc_exact, "YC")
        lat_for_bz.plot_brillouin_zone(ax_exact)

    plt.show()


def DebugMagnetizedIMPS():
    Lx_unitcell = 4
    Ly = 4
    # Lx_short, Lx_long = 400, 404
    Lx_short, Lx_long = 80, 84
    spin_degeneracy = 2
    # norm_magz = 2. / 16.
    norm_magz = 2. / (Lx_unitcell * Ly)
    N_short, N_long = spin_degeneracy * Lx_short * Ly, spin_degeneracy * Lx_long * Ly
    abs_magz_short, abs_magz_long = (AbsMagzFromNormMagz(norm_magz, N_short // 2),
                                     AbsMagzFromNormMagz(norm_magz, N_long // 2))
    N_up_short, N_up_long = N_short // 4 + abs_magz_short, N_long // 4 + abs_magz_long
    N_filling_short, N_filling_long = 2*N_up_short, 2*N_up_long
    # N_filling_short, N_filling_long = 1796, 1814

    parent_dir = code_dir + "debug_magnetized_iMPS/"
    e_short = np.loadtxt(parent_dir + f"e_Lx_{Lx_short}.txt")
    e_long = np.loadtxt(parent_dir + f"e_Lx_{Lx_long}.txt")
    v_short = np.loadtxt(parent_dir + f"v_Lx_{Lx_short}.txt", dtype=np.complex128)
    v_long = np.loadtxt(parent_dir + f"v_Lx_{Lx_long}.txt", dtype=np.complex128)

    v_short_filled = v_short[:, :N_filling_short]
    C_short =  v_short_filled @ HT(v_short_filled)

    v_long_filled = v_long[:, :N_filling_long]
    C_long = v_long_filled @ HT(v_long_filled)

    triangular_lat_short = BuildTriangularLattice(Lx_short, Ly, FermionSite('N'), "finite", spinfull_fermions=True)
    middle_site_mps_ind_short = triangular_lat_short.lat2mps_idx([Lx_short // 2, 0, 0])
    imps_unitcell = 4 * Ly * spin_degeneracy

    slater_trunc_par = {"chi_max": 1500, "svd_min": svd_min_slater_default, "degeneracy_tol": 1e-12}

    n_short = C_short.shape[0]
    n_long = C_long.shape[0]
    xy_arr = np.array([0.0,1.0])
    fig, ax = plt.subplots()
    ImshowMatrix(ax, fig, xy_arr, xy_arr, np.abs(C_short), xlabel="x", ylabel="y", title="Short System Correlations")
    fig, ax = plt.subplots()
    ImshowMatrix(ax, fig, xy_arr, xy_arr, np.abs(C_short), xlabel="x", ylabel="y", title="Long System Correlations")
    fig, ax = plt.subplots()
    subblock = "Right"
    if subblock == "Right":
        C_long = C_long[::-1, ::-1]
        C_short = C_short[::-1, ::-1]

    #ImshowMatrix(ax, fig, xy_arr, xy_arr,
    #             np.abs(C_long[0:n_short, 0:n_short] - C_short[0:n_short, 0:n_short]),
    #             xlabel="x", ylabel="y", title=f"Correlations Difference {subblock} Subblock")
    ImshowMatrix(ax, fig, xy_arr, xy_arr,
                 np.abs(C_long[0:n_short // 2, 0:n_short // 2]) - np.abs(C_short[0:n_short // 2, 0:n_short // 2]),
                 xlabel="x", ylabel="y", title=f"Correlations Difference {subblock} Subblock")

    # else:
    #     ImshowMatrix(ax, fig, xy_arr, xy_arr,
    #                  np.abs(C_short[(n_short - n_short//2):n_short, (n_short - n_short//2):n_short] -
    #                  C_long[(n_long - n_short//2):n_long, (n_long - n_short // 2):n_long]),
    #                  xlabel="x", ylabel="y", title=f"Correlations Difference {subblock} Subblock")
    plt.show()

    exit(0)
    psi_from_slater, error = slater.C_to_iMPS(C_short, C_long, slater_trunc_par,
                                              sites_per_cell=imps_unitcell,
                                              cut=middle_site_mps_ind_short)

    print("Here")

    #plt.plot(np.ones(400), e_short[e_short.shape[0]//2-190:e_short.shape[0]//2+210], "o", markersize=1)
    #plt.plot(2*np.ones(450), e_long[e_long.shape[0]//2-200:e_long.shape[0]//2+250], "o", markersize=1)

    # plt.show()
    exit(0)

def plotXC6PiFlux():
    XC6_lat = BuildTriangularLattice(4, 3, FermionSite(conserve='N'), "finite", bc=("open", "periodic"), geometry="XC")
    XC6_pi_flux_model = MonopoleCondensatePiFluxModel({"init_H_MPO": False, "lattice": XC6_lat, "flux": 0.0,
                                                       "monopole_Q": 0, "particle_hole": False})
    fig, (ax_lat, ax_hop) = plt.subplots(1, 2, figsize=(12, 5))
    XC6_lat.plot_order(ax_lat)
    XC6_lat.plot_coupling(ax_lat)
    XC6_lat.plot_sites(ax_lat)
    ax_lat.set_aspect('equal')
    ax_lat.set_title("XC6 lattice")
    PlotModelHoppingsByPhase(XC6_pi_flux_model, ax_hop, max_bond_length=1.01)
    ax_hop.set_title(r"$\pi$ flux hoppings (phase 0: $t=+1$, phase $\pi$: $t=-1$)")
    fig.savefig(code_dir + "XC6_pi_flux_couplings.png", bbox_inches='tight')
    if local:
        plt.show()

if __name__ == "__main__":
    # XC6 lattice (the XC unit cell has two rows, so Ly=3 is a circumference of 6 sites) and its pi flux hoppings

    SpinonTriangularLatticeMeanFieldGutzwillerProjection(3, "YC", "finite", 0,
                                                         model_type_dirac, Lx=4, chi_max=500, flux=1.0,
                                                         jastrow_nn_xy=0.0, monopole_Q=0, helical=False)
    #SpinonKagomeMeanFieldGutzwillerProjection(2, "finite", 0, chi_max=1000,
    #                                          Lx=6, flux=1)
    exit(0)

    # TestFreeFermionsSpinCorrelations()
    # checkXC8SlaterCorrelations()
    # checkPiFluxFreeSpinCorrelations()
    # exit(0)

    # DebugMagnetizedIMPS()

    # checkXC8SlaterCorrelations()

    # TryMonopoleModelHofstadter("./", 18, 18, bc=("open", "periodic"))

    #Lx = 6
    #Ly = 6
    #magz = 1./3.
    #magz = 0.0
    #monopole_Q = round(magz * (Lx * Ly / 2))
    #TryMonopoleModelHofstadter(output_dir, 18, 18, bc=("periodic", "periodic"))
    #TryMonopoleModelHofstadter(output_dir, 18, 18, bc=("open", "periodic"))

    # TriangularPiFluxAnsatz(2, 4, True, "infinite", 2000, 0.0, "XC")
    # TriangularPiFluxAnsatz(4, 3, False, "infinite", 100, 2.0, "XC")

    # TriangularPiFluxAnsatz(2, 2, True, "infinite", 4000, 1.0, "XC")

    #fig, ax = plt.subplots(figsize=(6, 5))
    #Lx = 24
    #Ly = 6
    #k = Lx * Ly / 12
    #norm_magz = 2. * k / (Lx * Ly)
    #CheckMegnatizedPiFluxEnergyVsMonopoleDensity(Lx, Ly, norm_magz, ("periodic", "periodic"), ax, fig, color="b")
    #CheckMegnatizedPiFluxEnergyVsMonopoleDensity(Lx, Ly, norm_magz, ("open", "periodic"), ax, fig, color="r",
    #                                             save_dir = project_dir + "Meetings/20_6_2026/")

    # fig.savefig(f"{output_dir}ener_vs_mon_dens_magz_{magz}.png", bbox_inches='tight')
    # plt.show()

    #CheckOptimalMonopoleStateEnergyVsMagnetization(24, 6)

    norm_magz_fac = 24.0
    Lx, Ly = 6, 6
    norm_magz = norm_magz_fac / (Lx * Ly)
    iMPS_Lx_factor = 50
    chi_max = 300
    abs_magz = AbsMagzFromNormMagz(norm_magz, Lx * Ly)

    monopole_Q_opt = int(norm_magz_fac // 2)
    monopole_Q = monopole_Q_opt

    flux = 0.0
    bc_MPS = "infinite"
    SpinonTriangularLatticeMeanFieldGutzwillerProjection(Ly, "YC", bc_MPS, 0, model_type_dirac,
                                                         Lx=Lx, chi_max=chi_max, flux=flux, norm_magz=norm_magz,
                                                         monopole_Q=monopole_Q, iMPS_Lx_factor=iMPS_Lx_factor)
    #####################
    # i = 1
    #for i in range(4):
    #    SpinonTriangularLatticeMeanFieldGutzwillerProjection(2, "XC", "finite", i, model_type_dirac,
    #                                                         Lx=40, chi_max=1000, flux=0.0)
    # TriangularPiFluxGutzwiller(3, "XC", "infinite", 0, Lx=2, chi_max=1000, flux=1.0)

    # TestZ2MeanFieldModel()
    #TriangularPiFluxGutzwiller(8, "YC", "infinite", 0, Lx=2, chi_max=2500, flux=0.0)

    # TriangularPiFluxGutzwiller(3, "XC", "finite", 0, Lx=200, chi_max=1000, flux=1.0)
    # TriangularPiFluxGutzwiller(3, "XC", "infinite", 0, Lx=2, chi_max=1000, flux=1.0)
