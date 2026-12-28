import os.path
import copy
import re

from TryingTemfpy import local
from scipy.optimize import curve_fit

import matplotlib.pyplot as plt
from TryingTemfpy import rc_params
plt.rcParams.update(rc_params)

import tenpy
import numpy as np
from numpy import sin, cos, sqrt, pi
from tenpy.models.model import CouplingModel, CouplingMPOModel
from tenpy.networks.mps import MPS
from tenpy.models.lattice import IrregularLattice
import tenpy.linalg.np_conserved as npc
import tenpy.models
from tenpy.algorithms import dmrg
from tenpy.algorithms.tebd import RandomUnitaryEvolution
from numpy.linalg import eigh, det, inv
from tenpy.tools.misc import setup_logging
import pickle
from tenpy.networks.site import FermionSite, SpinHalfSite
from tenpy.models.spins import SpinModel
from pathlib import Path
import json
from tenpy import networks
from tenpy import MPSEnvironment
import threading
import time
from iMPSBlocks import CutBlocks
from ClusterInputConfigurations import optional_bool, parse_bool
from ResultsIO import LoadLattice, LoadPsi, MPS_LATTICE_FILE
from WaveFunctionProperties import (plot_scalar_spin_chirality, compute_structure_factor_grid,
                                    plot_structure_factor, structure_factor, ComputeMomentumSpaceStructureFactor,
                                    CalculateSpinSpinCorrelations, SpinComponentsOutput, SaveSpinComponentsOutput,
                                    CalculateSpinSpinCorrelationComponents, SpinComponentsOutputFromCorrelations,
                                    HasRemovedSites, LatticeSiteExists, minimum_image_displacements, k_grid)

setup_logging(to_stdout="INFO")
if not local:
    print(f"num threads: {tenpy.tools.process.mkl_get_nthreads()}")


default_chi_max = 3000
chi_1 = 500
chi_2 = 1000
default_dmrg_params = {'mixer': True, 'max_E_err': 1.0e-10, 'trunc_params': {'chi_max': default_chi_max, 'svd_min': 1.0e-7},
                       'combine': True, 'chi_list': {0: chi_1, 3: chi_2, 7: default_chi_max}, 'min_sweeps': 7, 'max_sweeps': 8,
                       'N_sweeps_check': 1}

# resolution (maximal strength per Trotter step) of the Trotterized xy Jastrow factor
default_jastrow_trotter_res = 0.0125

project_dir = "C:/Users/yonli/Desktop/Thesis/Triangular J1J2/"
code_dir = project_dir + "Code/"
glob_results_dir = project_dir + "Results/"

meetings_dir = "C:/Users/yonli/Desktop/Thesis/Triangular J1J2/Meetings/"


model_type_dirac = "Dirac"
model_type_Z2 = "Z2"
# the gapless Z2{pi}B ansatz of Iqbal et al., PRB 93, 144411 (Fig. 6d; No. 18 of Lu, PRB 93, 165113): the Dirac pi flux
# hoppings with the NNN singlet pairing nnn_pairing (Delta^NNN, Gutzwiller.MonopoleCondensatePiFluxModel.AddNNNPairing),
# and its nematic descendant with the NN pairing nn_pairing (AddNNPairing)
model_type_Z2_pi_B = "Z2piB"
# the gapped Z2{pi}A ansatz of Iqbal et al. (No. 20 of Lu): the Dirac pi flux hoppings with the uniform on-site singlet
# pairing onsite_pairing (zeta, Gutzwiller.MonopoleCondensatePiFluxModel.AddOnsitePairing), the singlet Dirac mass,
# and its nematic descendant with circ_hopping and nnn_hopping
model_type_Z2_pi_A = "Z2piA"
# the U(1) chiral spin liquid with the staggered flux [theta, pi - theta] of Yang et al., PRL 137, 106502 (2026), Fig. 1b:
# the Dirac pi flux hoppings with the phase csl_theta (theta, in units of pi) on the e1 bonds
# (Gutzwiller.MonopoleCondensatePiFluxModel); csl_theta = 0 is the Dirac ansatz
model_type_CSL = "CSL"

# the nematic axis of the Z2{0}A ansatz (Gutzwiller.GetZ2CouplingDictFromStrengths): the NN bond direction with the
# special amplitudes (the (1,1) class of Iqbal et al., PRB 93, 144411), in the YC lattice basis a1 = (1, 0),
# a2 = (1/2, sqrt(3)/2), and the NNN direction perpendicular to it, which carries the special NNN amplitudes (their
# (1,-1) class). On the YC cylinder the e2 bonds go around it, e1 and e2 - e1 along it. e2 is the orientation of the
# ansatz of Iqbal et al. with their a1, a2 mapped to e1, e2 - e1. The three are related by 60 degree rotations: the
# same state on the 2D lattice, different states on the cylinder.
Z2_NEMATIC_BONDS = {"e1": ((1, 0), (-1, 2)), "e2": ((0, 1), (-2, 1)), "e2-e1": ((-1, 1), (1, 1))}
Z2_NEMATIC_BOND_DEFAULT = "e2"

pauli_x = np.array([[0., 1.], [1., 0.]])
pauli_y = np.array([[0., -1j], [1j, 0.]])
pauli_z = np.array([[1., 0.0], [0.0, -1.0]])

def AbsMagzFromNormMagz(norm_magz, N_sites):
    print(f"norm_magz: {norm_magz}, N_sites: {N_sites}")
    magz_tot_doubled = int(round(norm_magz * N_sites))
    assert(magz_tot_doubled % 2 == 0)
    return magz_tot_doubled // 2


def ResolveJastrowTrotterRes(jastrow_trotter_res):
    # None (or "None" from an input file) means the default resolution
    if jastrow_trotter_res is None or str(jastrow_trotter_res) == "None":
        return default_jastrow_trotter_res
    return float(jastrow_trotter_res)


# fermion number parity of the virtual legs kept by the infinite Gutzwiller projection (see Gutzwiller.iMPSAbrikosovPH);
# finite MPS only have the even sector
VIRTUAL_PARITY_DEFAULT = 1
# virtual_parity "both": project the same Slater iMPS to both parities, saving each in its own case directory (the
# one of the explicit virtual_parity 0 / 1); TeMFpy route and infinite MPS only
VIRTUAL_PARITY_BOTH = "both"


def IsBothVirtualParities(virtual_parity):
    return isinstance(virtual_parity, str) and virtual_parity.strip().lower() == VIRTUAL_PARITY_BOTH


def ResolveVirtualParity(virtual_parity, bc_MPS):
    """ virtual_parity (0, 1 or VIRTUAL_PARITY_BOTH), or its default if None (0 for a finite MPS) """
    if virtual_parity is None or str(virtual_parity) == "None":
        return 0 if bc_MPS == "finite" else VIRTUAL_PARITY_DEFAULT
    if IsBothVirtualParities(virtual_parity):
        return VIRTUAL_PARITY_BOTH
    return int(virtual_parity)


def VirtualParitiesToRun(virtual_parity, bc_MPS, gutz_method=None):
    """
        The virtual parities of the sectors a Gutzwiller run projects to: [p], or [0, 1] for VIRTUAL_PARITY_BOTH, which
        needs an infinite MPS (a finite MPS only has the even sector) and the TeMFpy route (the factorized route
        fits each parity separately, so sharing the Slater iMPS saves little: submit one job per parity).
    """
    resolved = ResolveVirtualParity(virtual_parity, bc_MPS)
    if resolved != VIRTUAL_PARITY_BOTH:
        return [resolved]
    if bc_MPS == "finite":
        raise ValueError(f"virtual_parity={VIRTUAL_PARITY_BOTH!r} is for an infinite MPS, a finite MPS only has the "
                         f"even virtual parity sector")
    if gutz_method is not None and str(gutz_method) not in ("None", GUTZ_METHOD_TEMFPY):
        raise NotImplementedError(f"virtual_parity={VIRTUAL_PARITY_BOTH!r} is for the {GUTZ_METHOD_TEMFPY!r} "
                                  f"gutz_method, the {gutz_method!r} route fits each parity separately: send one job "
                                  f"per virtual_parity")
    return [0, 1]


def VirtualParityDirTag(virtual_parity):
    """ the number after _vpar_ in a case directory name """
    return VIRTUAL_PARITY_BOTH if IsBothVirtualParities(virtual_parity) else int(virtual_parity)


def JastrowTrotterResDirTag(jastrow_trotter_res, prefix, suffix):
    # the default resolution is left out of directory names
    jastrow_trotter_res = ResolveJastrowTrotterRes(jastrow_trotter_res)
    if abs(jastrow_trotter_res - default_jastrow_trotter_res) < 1e-12:
        return ""
    return f"{prefix}{jastrow_trotter_res}{suffix}"


def ChangeChiInDMRGParams(dmrg_params, chi_max, ramp=True):
    """ chi_max of the DMRG, reached by the default chi ramp, or from the first sweep if not ramp """
    dmrg_params["trunc_params"]["chi_max"] = chi_max
    if ramp:
        assert(chi_1 < chi_2)
        assert(chi_2 < chi_max)
    dmrg_params["chi_list"] = {0: chi_1, 3: chi_2, 7: chi_max} if ramp else {0: chi_max}


def _IsDefaultIntParam(value):
    """ whether value (possibly a string of an input file) is None or 0, the default left out of the case dir name """
    return value is None or str(value) == "None" or int(value) == 0


GUTZ_METHOD_TEMFPY = "temfpy"
GUTZ_METHOD_FACTORIZED = "factorized"
# columns of the short finite cylinder an iMPS unit cell is cut from, in unit cells (the long one has one more);
# Gutzwiller.Lx_short_factor_temfpy_iMPS, the iMPS_Lx_factor input
IMPS_LX_FACTOR_DEFAULT = 50
# the initial guess of the factorized iMPS fit (Gutzwiller.FactorizedGutzwillerProjectionInfinite): the bulk unit cell
# of the factorized projections of two finite cylinders, the shorter of at least FACT_GUESS_LX_DEFAULT columns (an even
# number of unit cells, FactGuessCells) and one with a unit cell more, with the sector and projected bond dimensions
# capped by the other two; the fact_guess_Lx, fact_guess_sector_chi and fact_guess_chi inputs (FactGuessDirTag)
FACT_GUESS_LX_DEFAULT = 12
FACT_GUESS_SECTOR_CHI_DEFAULT = 32
FACT_GUESS_CHI_DEFAULT = 128


def _ResolveOptionalInt(value, default):
    """ value as an int (possibly a string of an input file), default for None """
    return default if value is None or str(value) == "None" else int(value)


def FactGuessCells(fact_guess_Lx, Lx):
    """ unit cells (of Lx columns) of the shorter finite cylinder of the factorized iMPS fit's initial guess: an even
        number (the cut in the middle on a unit cell boundary), at least fact_guess_Lx columns (None: the default) """
    min_Lx = _ResolveOptionalInt(fact_guess_Lx, FACT_GUESS_LX_DEFAULT)
    assert min_Lx > 0, f"fact_guess_Lx must be positive, got {min_Lx}"
    return 2 * int(np.ceil(min_Lx / (2 * int(Lx))))


def FactGuessChiCaps(fact_guess_sector_chi=None, fact_guess_chi=None):
    """ the sector and projected bond dimension caps of the factorized iMPS fit's initial guess (None: the defaults) """
    caps = (_ResolveOptionalInt(fact_guess_sector_chi, FACT_GUESS_SECTOR_CHI_DEFAULT),
            _ResolveOptionalInt(fact_guess_chi, FACT_GUESS_CHI_DEFAULT))
    assert min(caps) > 0, f"the initial guess bond dimensions must be positive, got {caps}"
    return caps


def FactGuessDirTag(gutz_method, bc_MPS, Lx, fact_guess_Lx=None, fact_guess_sector_chi=None, fact_guess_chi=None):
    """
        _guessLx_<columns>, _guesschi0_<sector chi>, _guesschi_<chi>: each when its initial guess setting of the
        factorized iMPS fit is not the default (an explicit default leaves the name as it was). The length is that of
        the shorter cylinder in columns (fact_guess_Lx rounded up to an even number of unit cells, FactGuessCells), so
        two inputs that give the same cylinders give the same dir. Non-default settings need the factorized route and
        an iMPS, the only ones with this guess.
    """
    columns = FactGuessCells(fact_guess_Lx, Lx) * int(Lx)
    sector_chi, chi = FactGuessChiCaps(fact_guess_sector_chi, fact_guess_chi)
    tag = ""
    for label, value, default in (("guessLx", columns, FactGuessCells(None, Lx) * int(Lx)),
                                  ("guesschi0", sector_chi, FACT_GUESS_SECTOR_CHI_DEFAULT),
                                  ("guesschi", chi, FACT_GUESS_CHI_DEFAULT)):
        if value != default:
            assert str(gutz_method) == GUTZ_METHOD_FACTORIZED and str(bc_MPS) == "infinite", \
                f"the initial guess settings ({label} {value}) are for the factorized projection of an iMPS"
            tag += f"_{label}_{value}"
    return tag


def ResolveSectorChiMax(sector_chi_max, chi_max, bc_MPS="finite"):
    """ bond dimension of each spin sector Slater MPS of the factorized Gutzwiller projection (values may be strings of
        an input file). None: for a finite MPS ceil(sqrt(chi_max)), the sector bond dimension whose product
        chi_up * chi_down matches the interleaved MPS of the TeMFpy route; for an iMPS ceil(chi_max / 2), since there
        the sector bond dimension sets the accuracy and chi_max = 2 * sector_chi_max already saturates the fit (YC5,
        factorized_gutzwiller notes) """
    if sector_chi_max is None or str(sector_chi_max) == "None":
        if str(bc_MPS) == "infinite":
            return int(np.ceil(int(chi_max) / 2))
        return int(np.ceil(np.sqrt(int(chi_max))))
    return int(sector_chi_max)


def GutzMethodDirTag(gutz_method, sector_chi_max, chi_max, bc_MPS="finite"):
    """ _fact_chi0_<sector chi> for the factorized Gutzwiller projection, nothing for the default TeMFpy route """
    if gutz_method is None or str(gutz_method) in ("None", GUTZ_METHOD_TEMFPY):
        return ""
    assert str(gutz_method) == GUTZ_METHOD_FACTORIZED, f"unknown gutz_method {gutz_method}"
    return f"_fact_chi0_{ResolveSectorChiMax(sector_chi_max, chi_max, bc_MPS)}"


def GsIndexDirTag(gs_manifold_index):
    """ the _gsindex_<i> tag of a Gutzwiller case dir name, left out for the default gs_manifold_index 0 """
    return "" if _IsDefaultIntParam(gs_manifold_index) else f"_gsindex_{gs_manifold_index}"


def GutzwillerCaseNameSuffix(norm_magz, monopole_Q, svd_min=None, jastrow_nn_zz=0.0, jastrow_chi_max=None,
                             jastrow_nn_xy=0.0, jastrow_trotter_res=None, virtual_parity=None):
    """ the lattice independent part of the Gutzwiller case directory name """
    case_name = ""
    if float(norm_magz) > 1e-15:
        norm_magz_float = float(norm_magz)
        case_name += f"_magz_{norm_magz_float:.4f}"
    if not _IsDefaultIntParam(monopole_Q):
        case_name += f"_monQ_{monopole_Q}"
    if svd_min is not None and str(svd_min) != "None":
        case_name += f"_svdmin_{svd_min}"
    if float(jastrow_nn_zz) != 0.0:
        case_name += f"_jasNNzz_{float(jastrow_nn_zz)}"
    if float(jastrow_nn_xy) != 0.0:
        case_name += f"_jasNNxy_{float(jastrow_nn_xy)}"
        case_name += JastrowTrotterResDirTag(jastrow_trotter_res, "_jasRes_", "")
    if float(jastrow_nn_zz) != 0.0 or float(jastrow_nn_xy) != 0.0:
        if jastrow_chi_max is not None and str(jastrow_chi_max) != "None":
            case_name += f"_jaschi_{jastrow_chi_max}"
    if virtual_parity is not None and str(virtual_parity) != "None":
        case_name += f"_vpar_{VirtualParityDirTag(virtual_parity)}"
    return case_name


def _VirtualParityForDirName(virtual_parity, bc_MPS):
    """
        The virtual_parity tag of a case directory name: as given, or, if None, 1 when that is its default (infinite
        MPS) and untagged otherwise, so that the untagged names stay those of virtual parity 0 (the earlier default).
    """
    if virtual_parity is None or str(virtual_parity) == "None":
        return 1 if ResolveVirtualParity(None, bc_MPS) == 1 else None
    return virtual_parity


def GutzwillerCaseDirName(main_results_dir, Lx, Ly, chi_max, flux, geometry, bc_MPS,
                          gs_manifold_index, model_type, norm_magz, monopole_Q, svd_min=None,
                          jastrow_nn_zz=0.0, jastrow_chi_max=None, jastrow_nn_xy=0.0, jastrow_trotter_res=None,
                          z2_bond_sign=None, virtual_parity=None, helical=False, remove_sites=None, nnn_hopping=0.0,
                          circ_hopping=1.0, gutz_method=None, sector_chi_max=None, iMPS_Lx_factor=None,
                          fact_max_sweeps=None, z2_nematic_bond=None, nnn_pairing=0.0, onsite_pairing=0.0,
                          fact_guess_Lx=None, fact_guess_sector_chi=None, fact_guess_chi=None, nn_pairing=0.0,
                          csl_theta=0.0):
    # helical: the helical YC cylinder, YCLy-1 in the notation of He et al., PRX 7, 031020 (2017)
    # z2_nematic_bond: nematic axis of the Z2 ansatz (Z2_NEMATIC_BONDS), _nem_<bond> after _bondsign when not the
    #                  default; None: not a Z2 run (or the default)
    # nnn_pairing: NNN pairing (Delta^NNN) of the Z2{pi}B ansatz, _dnnn_<nnn_pairing> after _nem_ for every Z2{pi}B run
    #              (also 0, the Dirac state in the Z2{pi}B route); must be 0 for the other ansatze
    # nn_pairing: NN pairing of the nematic Z2{pi}B ansatz, _dnn_<nn_pairing> after _dnnn_ when nonzero; must be 0 for the
    #             other ansatze
    # onsite_pairing: on-site pairing (zeta) of the Z2{pi}A ansatz, _zeta_<onsite_pairing> after _nem_ for every Z2{pi}A
    #                 run (also 0, the Dirac state in the Z2{pi}A route); must be 0 for the other ansatze
    # csl_theta: staggered flux theta (in units of pi) of the chiral spin liquid ansatz, _theta_<csl_theta> after
    #            _nem_ for every CSL run (also 0, the Dirac state in the CSL route); must be 0 for the other ansatze
    # nnn_hopping: NNN hopping of the Dirac pi flux and Z2{pi}A ansatze, _tnnn_<nnn_hopping> at the end when nonzero
    # circ_hopping: hopping around the YC cylinder relative to the other NN bonds, _tcirc_<circ_hopping> at the end
    #               when not 1
    # gutz_method, sector_chi_max: _fact_chi0_<sector chi> at the very end for the factorized projection
    #                              (GutzMethodDirTag)
    # iMPS_Lx_factor: _Lxfac_<iMPS_Lx_factor> at the very end for an iMPS when not IMPS_LX_FACTOR_DEFAULT
    # fact_max_sweeps: _fsweeps_<fact_max_sweeps> at the very end when set (the factorized projection only)
    # fact_guess_Lx, fact_guess_sector_chi, fact_guess_chi: _guessLx_ / _guesschi0_ / _guesschi_ after _fsweeps_ when
    #                                                       not the defaults (the factorized iMPS only, FactGuessDirTag)
    # remove_sites: _rm_<remove_sites> after the gsindex (validated by ParseRemovedSites, before any job is sent)
    # the default gs_manifold_index and monopole_Q (0) are left out (GsIndexDirTag, GutzwillerCaseNameSuffix); the dirs
    # of the runs from before keep them, see PostProcess.DropDefaultTagsFromDirNames
    removes_sites = ParseRemovedSites(remove_sites, Lx, Ly, geometry) is not None
    VirtualParitiesToRun(virtual_parity, bc_MPS, gutz_method)  # validated before any job is sent
    if parse_bool(helical):
        assert geometry == "YC", "the helical cylinder is implemented for YC only"
        geometry = f"YC{Ly}-1"
    case_name = (f"{bc_MPS}_Lx_{Lx}_Ly_{Ly}_chi_{chi_max}_flux_{flux}_{geometry}"
                 f"{GsIndexDirTag(gs_manifold_index)}")
    if removes_sites:
        case_name += f"_rm_{remove_sites}"

    if model_type is not None:
        case_name = f"{model_type}_" + case_name
    case_name += GutzwillerCaseNameSuffix(norm_magz, monopole_Q, svd_min=svd_min, jastrow_nn_zz=jastrow_nn_zz,
                                          jastrow_chi_max=jastrow_chi_max, jastrow_nn_xy=jastrow_nn_xy,
                                          jastrow_trotter_res=jastrow_trotter_res,
                                          virtual_parity=_VirtualParityForDirName(virtual_parity, bc_MPS))
    if z2_bond_sign is not None and int(z2_bond_sign) != 1:
        case_name += f"_bondsign_{int(z2_bond_sign)}"
    if z2_nematic_bond is not None and str(z2_nematic_bond) != Z2_NEMATIC_BOND_DEFAULT:
        assert str(z2_nematic_bond) in Z2_NEMATIC_BONDS, \
            f"z2_nematic_bond {z2_nematic_bond} is not one of {list(Z2_NEMATIC_BONDS)}"
        assert model_type == model_type_Z2, "z2_nematic_bond is for the Z2 ansatz"
        case_name += f"_nem_{z2_nematic_bond}"
    nnn_pairing = 0.0 if nnn_pairing is None else float(nnn_pairing)
    nn_pairing = 0.0 if nn_pairing is None else float(nn_pairing)
    if model_type == model_type_Z2_pi_B:
        # validated before any job is sent (the model checks the same): Gutzwiller.MonopoleCondensatePiFluxModel
        assert geometry == "YC", "the Z2{pi}B ansatz is implemented for the (non helical) YC cylinder"
        assert float(flux) in (0.0, 1.0), "a Z2 ansatz only allows the fluxes 0 and pi (flux = 0 or 1)"
        assert int(monopole_Q) == 0, "the Z2{pi}B ansatz allows no monopole flux"
        case_name += f"_dnnn_{nnn_pairing}"
        if nn_pairing != 0.0:
            case_name += f"_dnn_{nn_pairing}"
    else:
        assert nnn_pairing == 0.0, "nnn_pairing is for the Z2{pi}B ansatz"
        assert nn_pairing == 0.0, "nn_pairing is for the (nematic) Z2{pi}B ansatz"
    onsite_pairing = 0.0 if onsite_pairing is None else float(onsite_pairing)
    if model_type == model_type_Z2_pi_A:
        # validated before any job is sent (the model checks the same): Gutzwiller.MonopoleCondensatePiFluxModel
        assert geometry.startswith("YC"), "the Z2{pi}A ansatz is implemented for the YC cylinder"
        assert float(flux) in (0.0, 1.0), "a Z2 ansatz only allows the fluxes 0 and pi (flux = 0 or 1)"
        assert int(monopole_Q) == 0, "the Z2{pi}A ansatz allows no monopole flux"
        case_name += f"_zeta_{onsite_pairing}"
    else:
        assert onsite_pairing == 0.0, "onsite_pairing is for the Z2{pi}A ansatz"
    csl_theta = 0.0 if csl_theta is None else float(csl_theta)
    if model_type == model_type_CSL:
        # validated before any job is sent (the spec and the model check the same): Gutzwiller.TriangularGutzwillerSpec
        assert geometry == "YC", "the chiral spin liquid ansatz is implemented for the (non helical) YC cylinder"
        assert int(monopole_Q) == 0 and float(norm_magz) == 0.0, \
            "the chiral spin liquid ansatz is implemented without a monopole flux and a magnetization"
        assert circ_hopping is None or float(circ_hopping) == 1.0, "circ_hopping is not for the chiral spin liquid ansatz"
        assert bc_MPS != "infinite" or int(gs_manifold_index) == 0, \
            "the bulk of the chiral spin liquid iMPS does not depend on gs_manifold_index"
        case_name += f"_theta_{csl_theta}"
    else:
        assert csl_theta == 0.0, "csl_theta is for the chiral spin liquid ansatz (model_type CSL)"
    if nnn_hopping is not None and float(nnn_hopping) != 0.0:
        # validated before any job is sent (the spec and the model check the same): Gutzwiller.TriangularGutzwillerSpec
        assert model_type in (model_type_dirac, model_type_Z2_pi_A), \
            "the NNN hopping is for the U(1) Dirac pi flux and Z2{pi}A ansatze"
        assert geometry == "YC", "the NNN hopping is implemented for the (non helical) YC cylinder"
        assert int(monopole_Q) == 0, "the NNN hopping is not implemented with a monopole flux"
        case_name += f"_tnnn_{float(nnn_hopping)}"
    if circ_hopping is not None and float(circ_hopping) != 1.0:
        case_name += f"_tcirc_{float(circ_hopping)}"
    case_name += GutzMethodDirTag(gutz_method, sector_chi_max, chi_max, bc_MPS)
    if bc_MPS == "infinite" and iMPS_Lx_factor is not None and int(iMPS_Lx_factor) != IMPS_LX_FACTOR_DEFAULT:
        case_name += f"_Lxfac_{int(iMPS_Lx_factor)}"
    if fact_max_sweeps is not None and str(fact_max_sweeps) != "None":
        assert str(gutz_method) == GUTZ_METHOD_FACTORIZED, "fact_max_sweeps is for the factorized projection"
        case_name += f"_fsweeps_{int(fact_max_sweeps)}"
    case_name += FactGuessDirTag(gutz_method, bc_MPS, Lx, fact_guess_Lx=fact_guess_Lx,
                                 fact_guess_sector_chi=fact_guess_sector_chi, fact_guess_chi=fact_guess_chi)

    case_name += "/"
    return main_results_dir + case_name


def KagomeGutzwillerCaseDirName(main_results_dir, Lx, Ly, chi_max, flux, bc_MPS, gs_manifold_index, norm_magz,
                                monopole_Q, **suffix_kwargs):
    case_name = f"Kagome_{bc_MPS}_Lx_{Lx}_Ly_{Ly}_chi_{chi_max}_flux_{flux}{GsIndexDirTag(gs_manifold_index)}"
    suffix_kwargs["virtual_parity"] = _VirtualParityForDirName(suffix_kwargs.get("virtual_parity"), bc_MPS)
    case_name += GutzwillerCaseNameSuffix(norm_magz, monopole_Q, **suffix_kwargs)
    case_name += "/"
    return main_results_dir + case_name


def CreateGutzwillerCaseDir(main_results_dir, *args, **kwargs):
    gutz_dir = GutzwillerCaseDirName(main_results_dir, *args, **kwargs)
    Path(gutz_dir).mkdir(parents=True, exist_ok=True)
    return gutz_dir


def CreateKagomeGutzwillerCaseDir(main_results_dir, *args, **kwargs):
    gutz_dir = KagomeGutzwillerCaseDirName(main_results_dir, *args, **kwargs)
    Path(gutz_dir).mkdir(parents=True, exist_ok=True)
    return gutz_dir


def CreateOverlapsCaseDir(main_results_dir, **kwargs):
    Lx = kwargs.get("Lx")
    Ly = kwargs.get("Ly")
    gutz_chi_max = kwargs.get("gutz_chi_max")
    gutz_flux = kwargs.get("gutz_flux")
    gutz_mon_Q = kwargs.get("gutz_mon_Q")
    dmrg_initial_state = kwargs.get("dmrg_initial_state")
    geometry = kwargs.get("geometry")
    bc_MPS = kwargs.get("bc_MPS")
    dmrg_chi_max = kwargs.get("dmrg_chi_max")
    dmrg_max_sweeps = kwargs.get("dmrg_max_sweeps")
    dmrg_mixer = kwargs.get("dmrg_mixer")
    norm_magz = kwargs.get("norm_magz")
    J2 = kwargs.get("J2")
    Delz = kwargs.get("Delz")
    parameter_file = kwargs.get("parameter_file")
    jastrow_nn_zz = kwargs.get("jastrow_nn_zz")
    jastrow_chi_max = kwargs.get("jastrow_chi_max")
    jastrow_nn_xy = kwargs.get("jastrow_nn_xy")
    jastrow_trotter_res = kwargs.get("jastrow_trotter_res")
    virtual_parity = kwargs.get("virtual_parity")

    Path(main_results_dir).mkdir(parents=True, exist_ok=True)
    geometry_case_dir = f"{bc_MPS}_Lx_{Lx}_Ly_{Ly}_{geometry}/"
    overlaps_dir = main_results_dir + geometry_case_dir
    Path(overlaps_dir).mkdir(parents=True, exist_ok=True)
    scanned_parameter_name = None
    if parameter_file is not None:
        scanned_parameter_name = Path(parameter_file).stem
        if scanned_parameter_name.endswith("s") and scanned_parameter_name[:-1] in {"J2", "Delz"}:
            scanned_parameter_name = scanned_parameter_name[:-1]
    scan_dir = f"scan_{scanned_parameter_name}_" if scanned_parameter_name is not None else ""
    fixed_params_dir = ""
    if scanned_parameter_name != "J2" and J2 is not None:
        fixed_params_dir += f"J2_{J2}_"
    if scanned_parameter_name != "Delz" and not IsDefaultDelz(Delz):  # see DelzFromDirName
        fixed_params_dir += f"Delz_{Delz}_"
    if scanned_parameter_name != "jastrow_nn_zz" and jastrow_nn_zz is not None and float(jastrow_nn_zz) != 0.0:
        fixed_params_dir += f"jasNNzz_{float(jastrow_nn_zz)}_"
    xy_jastrow = (scanned_parameter_name == "jastrow_nn_xy"
                  or (jastrow_nn_xy is not None and float(jastrow_nn_xy) != 0.0))
    if scanned_parameter_name != "jastrow_nn_xy" and xy_jastrow:
        fixed_params_dir += f"jasNNxy_{float(jastrow_nn_xy)}_"
    if xy_jastrow:
        fixed_params_dir += JastrowTrotterResDirTag(jastrow_trotter_res, "jasRes_", "_")
    if jastrow_chi_max is not None and str(jastrow_chi_max) != "None":
        fixed_params_dir += f"jaschi_{jastrow_chi_max}_"
    assert not IsBothVirtualParities(virtual_parity), "an overlap needs a single virtual parity, not 'both'"
    # the default virtual parity is left out, so that None and the explicit default share a directory
    if ResolveVirtualParity(virtual_parity, bc_MPS) != ResolveVirtualParity(None, bc_MPS):
        fixed_params_dir += f"vpar_{int(virtual_parity)}_"
    hamiltonian_case_dir = (f"chiGutz_{gutz_chi_max}_flux_{gutz_flux}_monQ_{gutz_mon_Q}_"
                              f"{scan_dir}{fixed_params_dir}"
                              f"initDMRG_{dmrg_initial_state}_chiDMRG_{dmrg_chi_max}_sweeps_{dmrg_max_sweeps}_"
                              f"{'mix_0_' if MixerDisabled(dmrg_mixer) else ''}magz_{norm_magz}/")
    overlaps_dir = overlaps_dir + hamiltonian_case_dir
    Path(overlaps_dir).mkdir(parents=True, exist_ok=True)
    return overlaps_dir


def AddAndTrackCoupling(model, strength, u1, op1, u2, op2, dx, couplings_list, plus_hc=False,
                        flux=0.0):
    if abs(flux) > 1e-15:
        assert(plus_hc)
        assert(model.lat.boundary_conditions[1] == "periodic") #should be a cylinder which is periodic in the y direction
        strength_with_flux = model.coupling_strength_add_ext_flux(strength, dx, [0, flux])
        model.add_coupling(strength_with_flux, u1, op1, u2, op2, dx, plus_hc=plus_hc)
    else:
        model.add_coupling(strength, u1, op1, u2, op2, dx, plus_hc=plus_hc)

    couplings_list.append((u1, u2, dx))


def PrintCouplings(model, include_sites=None):
    couplings_list = model.all_coupling_terms().to_TermList()
    couplings_dict = {}
    for coupling in couplings_list:
        site_i = coupling[0][0][1]
        site_j = coupling[0][1][1]
        coupling_strength = coupling[1]
        operators = (coupling[0][0][0], coupling[0][1][0])

        if include_sites is None:
            print(f"i={site_i}, j={site_j}: tet={np.angle(coupling_strength) / pi}, {operators[0]}, {operators[1]}")
        else:
            if(site_i in include_sites or site_j in include_sites):
                dict_key = (site_i, site_j, operators[0], operators[1])
                assert (dict_key not in couplings_dict.keys())
                couplings_dict[dict_key] = coupling_strength
                # print(f"i={site_i}, j={site_j}: {coupling_strength}, {operators[0]}, {operators[1]}")
    return couplings_dict


def getTriangularLatticeSpecielBzPoints():
    M1 = np.array([0., 2 * pi / sqrt(3)])
    M2 = np.array([pi, (-1) * pi / sqrt(3)])
    M3 = np.array([pi, pi / sqrt(3)])
    K = 2 * pi * np.array([1./3., 1./sqrt(3.)])
    K_prime = 2 * pi * np.array([-1./3., 1./sqrt(3.)])
    return {"M1": M1, "M2": M2, "M3": M3, "K": K, "K_prime": K_prime}


def KagomeSpecialBzPoints():
    """
        The Bravais lattice of the Kagome lattice is triangular with lattice constant 2, so the M, K points of its
        Brillouin zone are those of getTriangularLatticeSpecielBzPoints divided by 2. The points of the extended
        Brillouin zone (of the triangular lattice with lattice constant 1, the Kagome sites and the hexagon centers),
        with the suffix "_ext", are getTriangularLatticeSpecielBzPoints themselves.
    """
    triangular_points = getTriangularLatticeSpecielBzPoints()
    points = {key: k / 2 for key, k in triangular_points.items()}
    points.update({key + "_ext": k for key, k in triangular_points.items()})
    return points


def getKPointName(k_2D):
    special_k_points = getTriangularLatticeSpecielBzPoints()
    for key in special_k_points.keys():
        if(np.linalg.norm(k_2D - special_k_points[key]) < 1e-14):
            return key
    return None



def PlotLattice(lat, ax, additional_couplings_to_plot=None, plot_nn_couplings=True, nnn_color="green",
                nnn_line_style="-", plot_order=True):
    #if add_nn_explicitly:
    #    lat.plot_coupling(ax, coupling=nn_couplings_list, linewidth=1.0)
    if plot_nn_couplings:
        lat.plot_coupling(ax, linewidth=1.0)

    if additional_couplings_to_plot is not None:
        lat.plot_coupling(ax, coupling=additional_couplings_to_plot, linewidth=0.5,
                      color="green", linestyle=nnn_line_style, wrap=True)
    if plot_order:
        lat.plot_order(ax)
    lat.plot_sites(ax)
    lat.plot_basis(ax, origin=-0.5 * (lat.basis[0] + lat.basis[1]))
    ax.set_aspect('equal')
    ax.set_xlim(-1)
    ax.set_ylim(-1)


def ImshowMatrix(ax, fig, X, Y, spin_corr_k, xlabel = r"$k_x$",
                ylabel=r"$k_y$", title=None, label=""):
    # if xlabel == r"$k_x / \pi$":
    #    norm = 1. / pi
    image = ax.imshow(
        np.real(spin_corr_k),
        origin='lower',
        extent=[X.min(), X.max(), Y.min(), Y.max()],
        cmap='RdBu',
        aspect='auto', label=label
    )
    cbar = fig.colorbar(image, ax=ax, pad=0.02)
    cbar.set_label(r"$S(\mathbf{k})$")
    if title is not None:
        ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.axhline(0.0, color='white', linewidth=0.6, alpha=0.5)
    ax.axvline(0.0, color='white', linewidth=0.6, alpha=0.5)


def PlotSquareLatticeStructureFactor(Lx=6, Ly=6):
    site = SpinHalfSite(conserve=None)
    square_lat = tenpy.models.lattice.Square(Lx=Lx, Ly=Ly, site=site, bc=['open', 'open'])

    fig_lat, ax_lat = plt.subplots(figsize=(6, 5))
    square_lat.plot_order(ax_lat)
    square_lat.plot_coupling(ax_lat)
    square_lat.plot_sites(ax_lat)
    square_lat.plot_basis(ax_lat)

    product_state = []
    for i in range(square_lat.N_sites):
            lat_ind = square_lat.mps2lat_idx(i)
            x = lat_ind[0]
            y = lat_ind[1]
            product_state.append("up" if (x + y) % 2 == 0 else "down")

    psi = MPS.from_product_state(
        square_lat.mps_sites(),
        product_state,
        bc=square_lat.bc_MPS,
        unit_cell_width=square_lat.mps_unit_cell_width,
    )
    psi.canonical_form()

    spin_corr_x = CalculateSpinSpinCorrelations(psi)
    ks, spin_corr_k = ComputeMomentumSpaceStructureFactor(spin_corr_x, square_lat)

    fig, ax = plt.subplots(figsize=(6, 5))
    title = f"Spin structure factor on a {Lx}x{Ly} square lattice"
    ax.set_title(title)
    plot_structure_factor(ks, spin_corr_k, square_lat, ax)
    square_lat.plot_brillouin_zone(ax)

    fig.tight_layout()
    if local:
            plt.show()


def Generate120DegOrderedState(lat=None, plot=False):
    if lat == None:
        site = SpinHalfSite(conserve=None)
        Lx = 9
        Ly = 9
        triangular_lat = tenpy.models.lattice.Triangular(Lx=Lx, Ly=Ly, site=site, bc=['periodic', 'open'])
        lat = triangular_lat
    else:
        Lx, Ly = lat.Ls[0], lat.Ls[1]
        site = lat.mps_sites()[0]
    basis = lat.basis
    unitcell_pos = lat.unit_cell_positions

    aligned_with_x = (basis[0][1] == 0.0 or basis[1][1] == 0.0)
    aligned_with_y = (basis[0][0] == 0.0 or basis[1][0] == 0.0)
    assert(aligned_with_x or aligned_with_y)

    psi = MPS.from_product_state(
        lat.mps_sites(),
        ["up"] * lat.N_sites,
        bc=lat.bc_MPS,
        unit_cell_width=lat.mps_unit_cell_width,
    )

    rot_120_angle = 2 * pi / 3
    debug = abs(rot_120_angle - pi) < 1e-15
    pauli_x = np.array([[0.0, 1.0], [1.0, 0.0]])
    I2 = np.eye(2)
    rotation_op_120 = cos(rot_120_angle / 2.) * I2 - 1j * sin(rot_120_angle / 2.) * pauli_x
    rotation_op_240 = cos(rot_120_angle) * I2 - 1j * sin(rot_120_angle) * pauli_x
    site.add_op("rot_once", rotation_op_120)
    site.add_op("rot_twice", rotation_op_240)

    for i in range(lat.N_sites):
        lat_ind = lat.mps2lat_idx(i)
        if aligned_with_x:
            column_cor = lat_ind[0] * basis[0][0] + lat_ind[1] * basis[1][0] + unitcell_pos[lat_ind[2], :][0]
        else:
            column_cor = lat_ind[0] * basis[0][1] + lat_ind[1] * basis[1][1] + unitcell_pos[lat_ind[2], :][1]
        sublattice_ind = int((2 * column_cor) % 3)
        if sublattice_ind == 1:
            psi.apply_local_op(i, "rot_once")
        elif sublattice_ind == 2:
            psi.apply_local_op(i, "rot_twice")

    psi.canonical_form()

    if debug and Lx == 4 and Ly == 4:
        magz = psi.expectation_value("Sz")
        magz_expected = 0.5 * np.array([1, 1, -1, 1, -1, 1, 1, -1, 1, -1, 1, 1, 1, 1, -1, 1])
        assert ((magz - magz_expected) == 0.0).all()
    if plot:
        fig_lat, ax_lat = plt.subplots(figsize=(6, 5))
        lat.plot_order(ax_lat)
        lat.plot_coupling(ax_lat)
        lat.plot_sites(ax_lat)
        spin_corr_x = CalculateSpinSpinCorrelations(psi)
        ks, spin_corr_k = ComputeMomentumSpaceStructureFactor(spin_corr_x, lat)
        fig_corr, ax_corr = plt.subplots(figsize=(6, 5))
        plot_structure_factor(ks, spin_corr_k, lat, ax_corr)
        YC_lat = BuildTriangularLattice(1, 1, SpinHalfSite(None), "finite",
                                        ("open", "open"), "YC")
        YC_lat.plot_brillouin_zone(ax_corr)
        if local:
            plt.show()

    return psi


def _StripeLineIndices(lat, angle):
    """
    Index of the bond line through each MPS site, for lines along the nearest neighbor bond direction at angle (degrees)
    to the x axis; neighboring lines are sqrt(3)/2 apart.
    """
    theta = np.deg2rad(angle)
    normal = np.array([-np.sin(theta), np.cos(theta)])
    positions = np.array([lat.position(lat.mps2lat_idx(i)) for i in range(lat.N_sites)])
    line_cor = (positions - positions[0]) @ normal / (sqrt(3) / 2.)
    line_ind = np.rint(line_cor).astype(int)
    assert(np.max(np.abs(line_cor - line_ind)) < 1e-8), f"angle {angle} is not a bond direction of the lattice"

    # the stripes only close on themselves across a periodic direction if it crosses an even number of lines
    for d in range(lat.dim):
        if not lat.bc[d]:  # periodic (bc_MPS infinite makes the x direction periodic too)
            n_lines_crossed = lat.Ls[d] * np.asarray(lat.basis[d]) @ normal / (sqrt(3) / 2.)
            if int(np.rint(n_lines_crossed)) % 2 == 1:
                print(f"WARNING: {angle} degree stripes are frustrated across the periodic direction {d} "
                      f"(L={lat.Ls[d]} crosses {int(np.rint(n_lines_crossed))} lines)")
    return line_ind


def GenerateStripeOrderedState(lat, angle, plot=False):
    """
    Stripe (collinear) product state: ferromagnetic lines along the nearest neighbor bond direction at angle (degrees,
    0, 60 or 120) to the x axis, alternating between up and down.
    """
    line_ind = _StripeLineIndices(lat, angle)
    product_state = ["up" if line_ind[i] % 2 == 1 else "down" for i in range(lat.N_sites)]

    psi = MPS.from_product_state(
        lat.mps_sites(),
        product_state,
        bc=lat.bc_MPS,
        unit_cell_width=lat.mps_unit_cell_width,
    )
    psi.canonical_form()

    if plot:
        fig_lat, ax_lat = plt.subplots(figsize=(6, 5))
        lat.plot_order(ax_lat)
        lat.plot_coupling(ax_lat)
        lat.plot_sites(ax_lat)
        if local:
            plt.show()

    return psi


def PlotStripesStructureFactors(output_dir=None, geometry_sizes=None, plot_mode="voronoi"):
    """
    Structure factor of the stripe0, stripe60 and stripe120 initial states (finite cylinders), one row per geometry.
    geometry_sizes: {geometry: (Lx, Ly)}; the default sizes fit all three stripes around the circumference
    (YC: even Ly; XC: even Ly, i.e. a circumference that is a multiple of 4).
    Each stripe should peak at a single M point (the one normal to its lines).
    Saves stripes_structure_factors.png in output_dir if given.
    """
    if geometry_sizes is None:
        geometry_sizes = {"YC": (6, 6), "XC": (6, 4)}
    stripe_names = ["stripe0", "stripe60", "stripe120"]
    special_bz_points = getTriangularLatticeSpecielBzPoints()

    fig, axes = plt.subplots(len(geometry_sizes), len(stripe_names), figsize=(5 * len(stripe_names),
                                                                              4.5 * len(geometry_sizes)),
                             squeeze=False)
    for row, (geometry, (Lx, Ly)) in enumerate(geometry_sizes.items()):
        spec = TriangularDMRGSpec(geometry)
        lat = spec.lattice(SpinHalfSite(conserve=None), Lx, Ly, "finite", ("open", "periodic"))
        ordered_states = spec.ordered_initial_states()
        for col, stripe_name in enumerate(stripe_names):
            psi = ordered_states[stripe_name](lat)
            spin_corr_x = CalculateSpinSpinCorrelations(psi)
            n1, n2 = 2 * lat.Ls[0], 2 * lat.Ls[1]
            ks, spin_corr_k = ComputeMomentumSpaceStructureFactor(spin_corr_x, lat, assert_realness=False,
                                                                  n1=n1, n2=n2)
            ax = axes[row, col]
            plot_structure_factor(ks, spin_corr_k, lat, ax, mode=plot_mode)
            spec.plot_brillouin_zone(ax)
            ax.set_title(f"{geometry} Lx={Lx} Ly={Ly}, {stripe_name}")

            special_points_sf = calculateStructureFactorAtSpecialPoints(lat, spin_corr_x, special_bz_points)
            print(f"{geometry} {stripe_name}: " + ", ".join(
                f"{name}={sf:.3f}" for name, sf in zip(special_bz_points, special_points_sf[:, 2])))
    fig.tight_layout()
    if output_dir is not None:
        fig.savefig(output_dir + "stripes_structure_factors.png", bbox_inches='tight')
    if local:
        plt.show()
    return fig


SWEEP_STATS_FILE = "sweep_statistics.txt"
SWEEP_STATS_COLUMNS = ("sweep", "E", "max_trunc_err", "max_E_trunc", "S", "max_S", "max_chi", "norm_err", "time")


class SweepStatsDMRGEngine(dmrg.TwoSiteDMRGEngine):
    """
        TwoSiteDMRGEngine that appends the statistics of each sweep (SWEEP_STATS_COLUMNS of tenpy's sweep_stats) to
        stats_path as soon as the sweep is done, so that they are kept if the job is killed. The file is never
        overwritten: a restarted job adds a new block, which starts with a "# run started" line and again from the
        first sweep (np.loadtxt reads all the blocks, skipping these lines).
        max_trunc_err: the largest discarded weight (sum of the discarded Schmidt values squared) of a bond update in
        the sweep; time: seconds since the start of the run.
    """
    def __init__(self, psi, model, options, stats_path, **kwargs):
        super().__init__(psi, model, options, **kwargs)
        self.stats_path = stats_path
        self._append_stats(f"# run started {time.strftime('%Y-%m-%d %H:%M:%S')}; columns: "
                           + " ".join(SWEEP_STATS_COLUMNS))

    def _append_stats(self, line):
        try:
            with open(self.stats_path, "a") as f:
                f.write(line + "\n")
        except OSError as e:  # a full or disconnected disk shouldn't stop the DMRG
            print(f"couldn't write to {self.stats_path}: {e}")

    def status_update(self, *args, **kwargs):  # called by tenpy after each sweep (each N_sweeps_check sweeps)
        super().status_update(*args, **kwargs)
        self._append_stats(" ".join(f"{self.sweep_stats[key][-1]:.16g}" for key in SWEEP_STATS_COLUMNS))


def RunDMRG(model, psi_init, dmrg_params=default_dmrg_params,
            plot_convergence=True, print_final_results=True,
            expected_energy=None, results_dir="", energies_fig_title=None):
    E_initial = model.H_MPO.expectation_value(psi_init)
    print("initial energy before dmrg: ", E_initial)
    assert dmrg_params.get("active_sites", 2) == 2, "only the two site DMRG is supported"
    engine = SweepStatsDMRGEngine(psi_init, model, dmrg_params, results_dir + SWEEP_STATS_FILE)
    E_final, _ = engine.run()
    stats = engine.sweep_stats
    info = {"E": E_final, "shelve": engine.shelve, "bond_statistics": engine.update_stats,
            "sweep_statistics": stats}  # as dmrg.run
    energies = stats['E']
    sweeps = stats['sweep']
    if print_final_results:
        print(f'E = {E_final:.13f}')
        print('final bond dimensions: ', psi_init.chi)
        np.savetxt(results_dir + "Energies.txt", np.array([E_initial] + energies))

    if plot_convergence:
        fig,ax = plt.subplots(figsize=(6, 5))
        ax.plot([-1] + sweeps, [E_initial] + energies, "o")
        ax.set_title("DMRG Sweeps Energies")
        ax.set_xlabel("sweep")
        ax.set_ylabel("E")
        if expected_energy is not None:
            ax.axhline(expected_energy, color="red", linewidth=0.6, alpha=0.5, linestyle="dashed")
        if energies_fig_title is not None:
            fig.savefig(results_dir + energies_fig_title, bbox_inches='tight')

        if local:
            plt.show()
    return E_initial, E_final, sweeps, energies, info


class TriangularXC(tenpy.models.lattice.Lattice):
    dim = 2
    Lu = 2

    def __init__(self, Lx, Ly, sites, spinfull_fermions, **kwargs):

        expected_number = 4 if spinfull_fermions else 2

        try:
            iter(sites)
        except TypeError:
            sites = [sites] * expected_number
        if len(sites) != expected_number:
            raise ValueError(
                "need to specify a single site or exactly {0:d}, got {1:d}".format(expected_number, len(sites)))

        basis = np.array(([1.0, 0.], [0., np.sqrt(3)]))
        delta = np.array([0.5, np.sqrt(3)/2.])

        if spinfull_fermions:
            pos = (-delta / 2 - 0.1 * delta, -delta / 2 + 0.1 * delta, delta / 2 - 0.1 * delta, delta / 2 + 0.1 * delta)
        else:
            pos = (-delta / 2., delta / 2)

        kwargs.setdefault('basis', basis)
        kwargs.setdefault('positions', pos)
        NN = []
        nNN = []
        for i in range(len(pos)//2):
            site1 = i
            site2 = i + len(pos)//2
            NN += [(site1, site2, np.array([0, 0])), (site2, site1, np.array([0, 1])), (site1, site1, np.array([1, 0])),
                  (site2, site2, np.array([1, 0])), (site2, site1, np.array([1, 0])), (site2, site1, np.array([1, 1]))]
            nNN += [(site1, site1, np.array([0, 1])), (site2, site2, np.array([0, 1])), (site1, site2, np.array([1, -1])),
                   (site2, site1, np.array([2, 0])), (site1, site2, np.array([1, 0])), (site2, site1, np.array([2, 1]))]
        kwargs.setdefault('pairs', {})
        kwargs['pairs'].setdefault('nearest_neighbors', NN)
        kwargs['pairs'].setdefault('next_nearest_neighbors', nNN)
        kwargs.setdefault('bc', ("open", "periodic")) #cylinder
        tenpy.models.lattice.Lattice.__init__(self, [Lx, Ly], sites, **kwargs)


REMOVE_SITES_EDGES = "edges"


def RemovedSitesDisabled(remove_sites):
    """ remove_sites is None or "None" (as an input file string): no sites removed """
    return remove_sites is None or str(remove_sites) == "None"


def ParseRemovedSites(remove_sites, Lx, Ly, geometry):
    """
        The lattice indices (x, y, u) of the sites removed from the finite cylinder (None if none):
          None / "None": no sites removed
          "edges": one site on each open edge, (0, 0, 0) and (Lx - 1, Ly - 1, 0), which the inversion
                   (x, y) -> (Lx - 1 - x, Ly - 1 - y) through the center of the cylinder exchanges. On a YC cylinder of
                   even Ly this gives the odd sector (an odd number of bonds cut by a cut between columns), as in
                   Fig. 2(b) of Hu et al., PRB 92, 140403(R) (2015).
    """
    if RemovedSitesDisabled(remove_sites):
        return None
    if remove_sites != REMOVE_SITES_EDGES:
        raise ValueError(f"unrecognized remove_sites {remove_sites}, expected None or '{REMOVE_SITES_EDGES}'")
    if geometry != "YC":
        raise ValueError(f"remove_sites='{REMOVE_SITES_EDGES}' is implemented only for the YC geometry, not {geometry}")
    if int(Lx) < 2:
        raise ValueError(f"remove_sites='{REMOVE_SITES_EDGES}' needs two edge columns, Lx = {Lx}")
    return [[0, 0, 0], [int(Lx) - 1, int(Ly) - 1, 0]]


def BuildTriangularLattice(Lx, Ly, site, bc_MPS, bc = ('periodic', 'periodic'), geometry="YC",
                           spinfull_fermions=False, remove_sites=None):
    """ the triangular lattice of geometry (YC / XC); remove_sites (see ParseRemovedSites) removes sites of a finite
        cylinder, making it a tenpy IrregularLattice. For spinfull fermions a removed spin site (x, y, u) is the two
        fermion sites (x, y, 2 u) (up) and (x, y, 2 u + 1) (down), so that the (up, down) pairs of the remaining
        sites are still consecutive in the MPS, in the MPS order of the spin lattice with the same sites removed """
    removed = ParseRemovedSites(remove_sites, Lx, Ly, geometry)
    lat = _BuildRegularTriangularLattice(Lx, Ly, site, bc_MPS, bc, geometry, spinfull_fermions)
    if removed is None:
        return lat
    if spinfull_fermions:
        removed = [[x, y, 2 * u + spin] for x, y, u in removed for spin in (0, 1)]
    if bc_MPS != "finite" or bc[0] != "open":
        raise ValueError(f"removing sites needs a finite MPS on a lattice open along x, got bc_MPS={bc_MPS}, bc={bc}")
    return IrregularLattice(lat, remove=removed)


def _BuildRegularTriangularLattice(Lx, Ly, site, bc_MPS, bc, geometry, spinfull_fermions):
    if geometry == "YC":
        basis = [[1.0, 0.0], [0.5, sqrt(3) / 2.]]

        unit_cell = [[0.0, 0.0]]
        if spinfull_fermions:
            unit_cell = [[-0.1, 0.0], [0.1, 0.0]]

        nearest_neighbors = []
        next_nearest_neighbors = []
        num_flavors = 2 if spinfull_fermions else 1
        for i in range(num_flavors):
            nearest_neighbors += [[i, i, [1, 0]], [i, i, [0, 1]],
                                 [i, i, [-1, 1]]]
            next_nearest_neighbors += [[i, i, [1, 1]], [i, i, [-1, 2]],
                                       [i, i, [-2, 1]]]

        triangular_lat = tenpy.models.lattice.Lattice([Lx, Ly], [site]*len(unit_cell), basis=basis,
                                        positions=unit_cell, bc=bc, pairs={'nearest_neighbors': nearest_neighbors,
                                                                           'next_nearest_neighbors': next_nearest_neighbors},
                                        bc_MPS=bc_MPS)

        return triangular_lat
    elif geometry == "XC":
        triangular_lat = TriangularXC(Lx, Ly, site, spinfull_fermions, bc_MPS=bc_MPS, bc=bc)
        return triangular_lat
    else:
        raise ValueError("unrecognized geometry")


def BuildKagomeLattice(Lx, Ly, site, bc_MPS, bc=('open', 'periodic')):
    """ tenpy's Kagome lattice, a_x = (2, 0), a_y = (1, sqrt(3)), next nearest neighbors at distance sqrt(3) """
    return tenpy.models.lattice.Kagome(Lx, Ly, site, bc=bc, bc_MPS=bc_MPS)


def PlotKagomeBrillouinZone(ax):
    # the Brillouin zone of the Kagome Bravais lattice, and the extended Brillouin zone (of the triangular lattice
    # of the Kagome sites and the hexagon centers), the period of S(k)
    site = SpinHalfSite(None)
    BuildKagomeLattice(1, 1, site, "finite", bc="periodic").plot_brillouin_zone(ax)
    # not tenpy's Triangular, whose basis is rotated by 30 degrees relative to the Kagome Bravais basis
    BuildTriangularLattice(1, 1, site, "finite", ("periodic", "periodic"), "YC").plot_brillouin_zone(
        ax, draw_points=False, ls=':')


def LxInfiniteMPSCorrelations(Lx, Ly, geometry):
    assert(geometry == "YC" or geometry == "XC")
    geometry_factor = 1 if (geometry == "YC") else 2
    return geometry_factor * Lx * max(1, Ly//Lx) # integer multiple of the unitcell, taking Lx_large, Ly to be close

def BuildSpinTriangularLatticeWrap(Lx, Ly, bc_MPS, conserve, bc, geometry):
    Lx_correlations = Lx
    if bc_MPS == "infinite":
        Lx_correlations = LxInfiniteMPSCorrelations(Lx, Ly, geometry)
    site = SpinHalfSite(conserve=conserve)
    return BuildTriangularLattice(Lx_correlations, Ly, site, bc_MPS, bc=bc, geometry=geometry)


def initialStateFromFile(initial_state):
    return "from_file" in initial_state


# <initial state>_complex: the initial state made complex by a random circuit (ComplexRandomizedMPS)
COMPLEX_INITIAL_STATE_SUFFIX = "_complex"
COMPLEX_CIRCUIT_STEPS = 2


def SplitComplexInitialState(initial_state):
    """ (the initial state without COMPLEX_INITIAL_STATE_SUFFIX, whether it had it). The names of the states from file
        are kept: these are continued as they are, a complex state stays complex. """
    if not initialStateFromFile(initial_state) and initial_state.endswith(COMPLEX_INITIAL_STATE_SUFFIX):
        return initial_state[:-len(COMPLEX_INITIAL_STATE_SUFFIX)], True
    return initial_state, False


def ComplexRandomizedMPS(psi, n_steps=COMPLEX_CIRCUIT_STEPS):
    """
        psi evolved by n_steps of a random circuit of complex two-site unitaries on the bonds of the MPS chain. The
        initial state of a DMRG that can break time reversal spontaneously: the DMRG of a real H from a real state stays
        real, also in a complex dtype, and a real state has no scalar chirality.
        The unitaries conserve the charges of the sites, so with S^z conservation the total S^z and, for an infinite
        MPS, the virtual spin sector (integer or half-integer at a given bond) are those of psi.
    """
    psi = psi.copy()
    RandomUnitaryEvolution(psi, {"N_steps": n_steps, "trunc_params": {"chi_max": 100, "svd_min": 1.0e-10}}).run()
    psi.canonical_form()
    return psi


def GetLatticeInitialState(initial_state, lat, initial_psi_dir, abs_magz, ordered_states=None):
    """
        initial MPS of the DMRG on lat: "Random" (a random product state of total Sz abs_magz), "from_file" (the
        ground state of an earlier run in initial_psi_dir) or one of ordered_states, a dict of name: f(lat) -> MPS.
        "Random_complex" or <ordered state>_complex: that state made complex by a random circuit (ComplexRandomizedMPS),
        for a DMRG that can break time reversal spontaneously
    """
    full_name = initial_state
    initial_state, make_complex = SplitComplexInitialState(initial_state)
    if ordered_states is None:
        ordered_states = {}
    N_sites = lat.N_sites
    assert(abs_magz <= N_sites // 2), "normalized magnetization cannot exceed 1"
    if abs_magz > 0:
        assert(initial_state == "Random" or initialStateFromFile(initial_state))
    if initial_state == "Random":
        N_up = N_sites // 2 + abs_magz
        N_down = N_sites - N_up
        down_indices = np.random.choice(np.arange(0, N_sites), N_down, replace=False)
        print(down_indices)
        down_indices = np.array(down_indices)
        product_state = ["up"] * N_sites
        for down_ind in down_indices:
            product_state[down_ind] = "down"
        psi = MPS.from_product_state(
            lat.mps_sites(),
            product_state,
            bc=lat.bc_MPS,
            unit_cell_width=lat.mps_unit_cell_width,
        )

    elif initial_state in ordered_states:
        psi = ordered_states[initial_state](lat)

    elif initialStateFromFile(initial_state):
        psi = LoadPsi(initial_psi_dir, 'psi_gs.pkl')
        # e.g. a continuation of a run with removed sites (Main.ParseRemovedSites) on the full lattice
        assert psi.L == N_sites, f"MPS of {initial_psi_dir} has {psi.L} sites, the lattice {N_sites}"
        #psi.canonical_form()

    else:
        raise ValueError("unrecognized initial state")

    if make_complex:
        psi = ComplexRandomizedMPS(psi)
    print(f"initial state {full_name}: {psi.dtype}, bond dimension {max(psi.chi)}")
    CheckInitialStateMagnetization(psi, full_name, abs_magz, lat.mps_sites()[0])
    return psi


def CheckU1SymmetricMPS(psi, site, name="MPS"):
    """ Raises a ValueError unless psi conserves the charges of site (its ChargeInfo and the physical leg charges) """
    if psi.chinfo != site.leg.chinfo:
        raise ValueError(f"{name} has charges {psi.chinfo}, expected the U(1) {site.leg.chinfo} of {site}")
    for i in range(psi.L):
        p_charges = psi.get_B(i).get_leg("p").to_qflat()
        if not np.array_equal(np.sort(p_charges, axis=0), np.sort(site.leg.to_qflat(), axis=0)):
            raise ValueError(f"{name} site {i} has physical charges {p_charges.ravel()}, "
                             f"expected {site.leg.to_qflat().ravel()}")


def MPSTwoSz(psi):
    """ 2 S^z of the U(1) (S^z conserving) psi from its charges, per unit cell for an infinite MPS """
    return int(psi.get_total_charge(only_physical_legs=psi.finite)[0])


def CheckInitialStateMagnetization(psi, initial_state, abs_magz, site):
    """
        For an S^z conserving site (DMRG then keeps the initial S^z): raises a ValueError unless psi is U(1) symmetric
        with 2 S^z = 2 abs_magz (per unit cell for an infinite MPS), or 2 abs_magz +- 1 for an odd number of sites.
        E.g. stripe0 on YC with odd Ly has one more down than up spin per column.
        Without S^z conservation the DMRG does not keep S^z, and nothing is checked.
    """
    if site.conserve != "Sz":
        return
    CheckU1SymmetricMPS(psi, site, name=f"initial state {initial_state}")
    N_sites = psi.L
    two_sz = MPSTwoSz(psi)
    if abs(two_sz - 2 * abs_magz) > N_sites % 2:
        per_cell = "" if psi.finite else " per unit cell"
        raise ValueError(f"initial state {initial_state} has 2Sz = {two_sz}{per_cell} on {N_sites} sites, expected "
                         f"2 abs_magz = {2 * abs_magz}{' +- 1' if N_sites % 2 else ''}")


def BcDirString(bc):
    bc_string = ""
    for bc_ax in bc:
        if bc_ax == "periodic":
            bc_string += "p"
        else:
            assert(bc_ax == "open")
            bc_string += "o"
    return bc_string


def MixerDisabled(mixer):
    """ mixer is a bool, None (the default, True) or one of them as an input file string """
    return optional_bool(str(mixer)) is False


def RampDisabled(ramp):
    """ ramp is a bool, None (the default, True: the chi ramp of ChangeChiInDMRGParams) or one of them as an input
        file string """
    return optional_bool(str(ramp)) is False


CUT_BLOCKS_DIR_TAG = "_cut"  # at the end of the case directory name of a run with cut_blocks


def ResolveCutBlocks(cut_blocks, initial_state, bc_MPS):
    """ whether a J1J2 DMRG run cuts its initial state to one copy (iMPSBlocks.CutBlocks): cut_blocks is a bool, None
        (the default, False) or one of them as an input file string. A ValueError unless it is an iMPS from file """
    if not optional_bool(str(cut_blocks)):
        return False
    if not initialStateFromFile(initial_state) or bc_MPS != "infinite":
        raise ValueError(f"cut_blocks is for an infinite MPS that starts from file, not for a {bc_MPS} one from "
                         f"{initial_state}")
    return True


# the isotropic (Heisenberg) Delz, which the case directory names leave out (J1J2ParamsDirName, CreateOverlapsCaseDir)
DEFAULT_DELZ = 1.0
# _Delz_<Delz> of a case directory name; a number, so that the scan_Delz_ of an overlaps scan of Delz doesn't match
_DELZ_IN_DIR_NAME = re.compile(r"_Delz_([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)(?:_|$)")


def IsDefaultDelz(Delz):
    """ whether a case directory name leaves Delz out: None or DEFAULT_DELZ """
    return Delz is None or abs(float(Delz) - DEFAULT_DELZ) <= 1e-15


def DelzFromDirName(name):
    """
        The Delz of a case directory name (a path's last component is used), the inverse of the naming of
        J1J2ParamsDirName and CreateOverlapsCaseDir: the value of _Delz_<Delz>, DEFAULT_DELZ if it is left out. None
        for an overlaps scan of Delz (scan_Delz_ without a value), which has no single Delz.
    """
    name = Path(name).name
    match = _DELZ_IN_DIR_NAME.search(name)
    if match is not None:
        return float(match.group(1))
    return None if "scan_Delz_" in name else DEFAULT_DELZ


# the NN coupling around the YC cylinder without nematicity, left out of the case directory names (J1J2ParamsDirName)
DEFAULT_J1_E2 = 1.0
_J1_E2_IN_DIR_NAME = re.compile(r"_J1e2_([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)(?:_|$)")


def ResolveJ1e2(J1_e2, geometry):
    """ J1_e2 (a number, None or one of them as an input file string) of a DMRG run on the triangular lattice of
        geometry, as the J1_e2 of GenerateJ1J2SpinModel: None for the isotropic model (None or DEFAULT_J1_E2), else a
        float, which only the YC geometry accepts (the helical YC cylinder is refused by the model) """
    if J1_e2 is None or str(J1_e2) == "None" or abs(float(J1_e2) - DEFAULT_J1_E2) <= 1e-15:
        return None
    if geometry != "YC":
        raise ValueError(f"J1_e2 = {J1_e2} is implemented only for the YC geometry, not {geometry}")
    if float(J1_e2) == 0.0:
        raise ValueError("J1_e2 = 0 is not supported (GenerateJ1J2SpinModel)")
    return float(J1_e2)


def J1e2FromDirName(name):
    """ the J1_e2 of a J1J2 DMRG case directory name (a path's last component is used), the inverse of the naming of
        J1J2ParamsDirName: DEFAULT_J1_E2 if it is left out """
    match = _J1_E2_IN_DIR_NAME.search(Path(name).name)
    return DEFAULT_J1_E2 if match is None else float(match.group(1))


def J1J2ParamsDirName(bc_MPS, initial_state, conserve, J2, chi, max_sweeps, norm_magz, Delz=1.0, mixer=None,
                      ramp=None, J1_e2=None, cut_blocks=None):
    """ the lattice independent part of the J1J2 DMRG case directory name (mixer=None and ramp=None are the
        defaults, True; Delz is left out if IsDefaultDelz, see DelzFromDirName; J1_e2 is None for the isotropic model,
        see ResolveJ1e2 and J1e2FromDirName; cut_blocks: see ResolveCutBlocks) """
    params_dir = f"{bc_MPS}_init_{initial_state}_conserve_{conserve}_J2_{J2}"
    if not IsDefaultDelz(Delz):
        params_dir += f"_Delz_{Delz}"
    if J1_e2 is not None:
        params_dir += f"_J1e2_{J1_e2}"
    if chi is not None:
        params_dir += f"_chi_{chi}"
    if max_sweeps is not None:
        params_dir += f"_maxsweeps_{max_sweeps}"
    if MixerDisabled(mixer):
        params_dir += "_mix_0"
    if RampDisabled(ramp):
        params_dir += "_ramp_0"
    if float(norm_magz) > 1e-15:
        norm_magz_float = float(norm_magz)
        params_dir += f"_magz_{norm_magz_float:.4f}"
    if ResolveCutBlocks(cut_blocks, initial_state, bc_MPS):
        params_dir += CUT_BLOCKS_DIR_TAG
    return params_dir + "/"


def TriangularGeometryDirName(Lx, Ly, bc, geometry, remove_sites=None):
    """ Lx_<Lx>_Ly_<Ly>_bc_<bc>_<geometry>/, with _rm_<remove_sites> before the / if sites are removed (see
        ParseRemovedSites, which validates remove_sites here, before any job is sent) """
    name = f"Lx_{Lx}_Ly_{Ly}_bc_{BcDirString(bc)}_{geometry}"
    if ParseRemovedSites(remove_sites, Lx, Ly, geometry) is not None:
        name += f"_rm_{remove_sites}"
    return name + "/"


def TriangularJ1J2CaseDirName(Lx, Ly, bc, bc_MPS, initial_state, conserve, J2, geometry, chi, max_sweeps, norm_magz,
                              Delz=1.0, mixer=None, ramp=None, remove_sites=None, J1_e2=None, cut_blocks=None):
    """ (geometry dir, params dir); ResolveJ1e2 validates J1_e2 here, before any job is sent """
    geometry_dir = TriangularGeometryDirName(Lx, Ly, bc, geometry, remove_sites)
    return geometry_dir, J1J2ParamsDirName(bc_MPS, initial_state, conserve, J2, chi, max_sweeps, norm_magz, Delz,
                                           mixer, ramp, ResolveJ1e2(J1_e2, geometry), cut_blocks)


def KagomeJ1J2CaseDirName(Lx, Ly, bc, bc_MPS, initial_state, conserve, J2, chi, max_sweeps, norm_magz, Delz=1.0,
                          mixer=None, ramp=None, cut_blocks=None):
    geometry_dir = f"Kagome_Lx_{Lx}_Ly_{Ly}_bc_{BcDirString(bc)}/"
    return geometry_dir, J1J2ParamsDirName(bc_MPS, initial_state, conserve, J2, chi, max_sweeps, norm_magz, Delz,
                                           mixer, ramp, cut_blocks=cut_blocks)


def CreateDMRGCaseDir(main_results_dir, geometry_dir, params_dir):
    results_dir = main_results_dir + geometry_dir + params_dir
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    return results_dir


def CreateTriangularCaseDir(main_results_dir, Lx, Ly, bc, bc_MPS, initial_state, conserve, J2, geometry,
                            chi_max=None, max_sweeps=None, norm_magz=0.0, Delz=1.0, mixer=None, ramp=None,
                            remove_sites=None, J1_e2=None, cut_blocks=None):
    return CreateDMRGCaseDir(main_results_dir,
                             *TriangularJ1J2CaseDirName(Lx, Ly, bc, bc_MPS, initial_state, conserve, J2, geometry,
                                                        chi_max, max_sweeps, norm_magz, Delz, mixer, ramp,
                                                        remove_sites, J1_e2, cut_blocks))


def CreateKagomeCaseDir(main_results_dir, Lx, Ly, bc, bc_MPS, initial_state, conserve, J2,
                        chi_max=None, max_sweeps=None, norm_magz=0.0, Delz=1.0, mixer=None, ramp=None,
                        cut_blocks=None):
    return CreateDMRGCaseDir(main_results_dir,
                             *KagomeJ1J2CaseDirName(Lx, Ly, bc, bc_MPS, initial_state, conserve, J2, chi_max,
                                                    max_sweeps, norm_magz, Delz, mixer, ramp, cut_blocks))


def AddFluxXYCoupling(model, J_xy, u1, u2, dx, theta, couplings_list):
    """ J_xy (Sx Sx + Sy Sy) = J_xy / 2 (S+_1 S-_2 + h.c.) on the bond u1 -> u2 (dx), twisted by the flux theta through
        the cylinder (lattice axis 1) with tenpy's coupling_strength_add_ext_flux: the whole phase on the bonds across
        the boundary of axis 1 (seam gauge), e^{-i theta} on those with dx[1] > 0, as the Gutzwiller fluxes. An up spin
        moving once around the cylinder picks up e^{i theta}. The strength is complex even at theta = 0, so that the
        MPO of the flux model has the same legs (and dtype) at all theta. """
    if model.lat.bc[1]:
        raise ValueError("the flux through the cylinder needs a lattice periodic along axis 1")
    strength = model.coupling_strength_add_ext_flux(0.5 * J_xy, dx, [0, theta])
    AddAndTrackCoupling(model, strength, u1, "Sp", u2, "Sm", dx, couplings_list, plus_hc=True)


def GenerateJ1J2SpinModel(J2, Delz, lat, theta=None, J1_e2=None):
    """ the XXZ J1J2 model on the nearest and next nearest neighbors of lat, J1 = 1.
        theta: None for the model without flux (real); a float (also 0.0) for the model with the flux theta through
        the cylinder (axis 1 of lat), the xy terms across the boundary twisted (AddFluxXYCoupling), complex at every
        theta. The flux insertion (FluxInsertion.py) uses theta = 0.0 for its zero flux, so that the MPO is the same
        at every flux.
        J1_e2: None for the isotropic model; a float (also 1.0) for the NN coupling J1_e2 on the bonds around the YC
        cylinder (e2) and J1 = 1 on the others (e1, e2 - e1), the NN terms added bond direction by bond direction
        (_GenerateJ1J2BondSpinModel), so that the MPO is the same at every nonzero J1_e2 (the J1_e2 ramp of
        FluxInsertion.py starts at 1.0). """
    J1 = 1.0
    assert(len(lat.pairs["nearest_neighbors"]) > 0 and
           len(lat.pairs["next_nearest_neighbors"]) > 0)
    if J1_e2 is not None:
        return _GenerateJ1J2BondSpinModel(J2, Delz, lat, theta, float(J1_e2))
    if theta is not None:
        return _GenerateJ1J2FluxSpinModel(J1, J2, Delz, lat, theta)

    J1_xy = J1
    J1_z = J1 * Delz
    J2_xy = J2
    J2_z = J2 * Delz

    J1J2_model = SpinModel({"lattice": lat, "Jx": J1_xy, "Jy": J1_xy, "Jz": J1_z})
    J1J2_model.manually_call_init_H = True

    nnn_couplings_list = []
    if abs(J2) > 0.0:
        for u1, u2, dx in lat.pairs['next_nearest_neighbors']:
            AddAndTrackCoupling(J1J2_model, 0.5 * J2_xy, u1, "Sp", u2, "Sm", dx,
                                nnn_couplings_list)
            AddAndTrackCoupling(J1J2_model, 0.5 * J2_xy, u1, "Sm", u2, "Sp", dx,
                                nnn_couplings_list)
            AddAndTrackCoupling(J1J2_model, J2_z, u1, "Sz", u2, "Sz", dx,
                                nnn_couplings_list)
    J1J2_model.init_H_from_terms()
    return J1J2_model, nnn_couplings_list


# the NN bonds of the YC spin lattice (BuildTriangularLattice), e2 = (0, 1) around the cylinder
YC_NN_DXS = ((1, 0), (0, 1), (-1, 1))
YC_CIRCUMFERENCE_DX = (0, 1)


class _J1J2BondSpinModel(CouplingMPOModel):
    """ the J1J2 model of _GenerateJ1J2BondSpinModel, its terms added in init_terms (tenpy builds H right after) from
        the model parameters lattice, J2, Delz, theta (None: real) and J1_e2 """

    def init_terms(self, model_params):
        J2, Delz = model_params.get("J2", 0.0), model_params.get("Delz", 1.0)
        theta, J1_e2 = model_params.get("theta", None), model_params.get("J1_e2", 1.0)
        for u1, u2, dx in self.lat.pairs["nearest_neighbors"]:
            J = J1_e2 if tuple(int(d) for d in dx) == YC_CIRCUMFERENCE_DX else 1.0
            if theta is None:
                AddAndTrackCoupling(self, 0.5 * J, u1, "Sp", u2, "Sm", dx, [], plus_hc=True)
            else:
                AddFluxXYCoupling(self, J, u1, u2, dx, theta, [])
            AddAndTrackCoupling(self, J * Delz, u1, "Sz", u2, "Sz", dx, [])
        self.nnn_couplings_list = []
        if abs(J2) > 0.0:
            for u1, u2, dx in self.lat.pairs["next_nearest_neighbors"]:
                if theta is None:
                    AddAndTrackCoupling(self, 0.5 * J2, u1, "Sp", u2, "Sm", dx, self.nnn_couplings_list,
                                        plus_hc=True)
                else:
                    AddFluxXYCoupling(self, J2, u1, u2, dx, theta, self.nnn_couplings_list)
                AddAndTrackCoupling(self, J2 * Delz, u1, "Sz", u2, "Sz", dx, [])


def _GenerateJ1J2BondSpinModel(J2, Delz, lat, theta, J1_e2):
    """ GenerateJ1J2SpinModel with J1_e2 on the NN bonds around the YC cylinder (YC_CIRCUMFERENCE_DX) and 1 on the
        other NN bonds; theta None (real) or the flux, as there """
    nn = sorted((int(u1), int(u2), tuple(int(d) for d in dx)) for u1, u2, dx in lat.pairs["nearest_neighbors"])
    if nn != sorted((0, 0, dx) for dx in YC_NN_DXS):
        raise ValueError("J1_e2 is implemented for the YC spin lattice, whose e2 bonds go around the cylinder")
    if lat.bc_shift is not None and np.any(np.asarray(lat.bc_shift) != 0):
        raise ValueError("J1_e2 is not implemented for the helical YC cylinder, whose e2 bonds don't close around it")
    if J1_e2 == 0.0:
        raise ValueError("J1_e2 = 0 drops the e2 terms, the MPO would not be the one of the other J1_e2")
    if theta is not None and lat.bc[1]:
        raise ValueError("the flux through the cylinder needs a lattice periodic along axis 1")
    model = _J1J2BondSpinModel({"lattice": lat, "J2": J2, "Delz": Delz, "theta": theta, "J1_e2": J1_e2})
    return model, model.nnn_couplings_list


def _GenerateJ1J2FluxSpinModel(J1, J2, Delz, lat, theta):
    """ GenerateJ1J2SpinModel with the flux theta: the zz terms of SpinModel (Jz only), the xy terms twisted """
    model = SpinModel({"lattice": lat, "Jx": 0.0, "Jy": 0.0, "Jz": J1 * Delz})
    model.manually_call_init_H = True
    nn_couplings_list = []
    for u1, u2, dx in lat.pairs["nearest_neighbors"]:
        AddFluxXYCoupling(model, J1, u1, u2, dx, theta, nn_couplings_list)
    nnn_couplings_list = []
    if abs(J2) > 0.0:
        for u1, u2, dx in lat.pairs["next_nearest_neighbors"]:
            AddFluxXYCoupling(model, J2, u1, u2, dx, theta, nnn_couplings_list)
            AddAndTrackCoupling(model, J2 * Delz, u1, "Sz", u2, "Sz", dx, [])
    model.init_H_from_terms()
    return model, nnn_couplings_list


def calculateGutzwillerEnergyTriangularJ1J2(psi, Lx, Ly, bc_MPS, J2, Delz, bc, geometry):
    print(f"calculating energy of gutzwiller MPS with triangular J1J2 model for J2={J2}, Delz={Delz}")
    # the model is built with Sz-conserving sites, so its MPO legs only match an Sz-conserving MPS
    assert all(psi_site.conserve == "Sz" for psi_site in psi.sites), "gutzwiller MPS must conserve Sz"
    site = SpinHalfSite(conserve="Sz")
    triangular_lat = BuildTriangularLattice(Lx, Ly, site, bc_MPS, bc, geometry=geometry)
    assert psi.L == triangular_lat.N_sites, f"MPS length {psi.L} != number of lattice sites {triangular_lat.N_sites}"
    J1J2_model, _ = GenerateJ1J2SpinModel(J2, Delz, triangular_lat)

    E = J1J2_model.H_MPO.expectation_value(psi)
    if bc_MPS == "finite":
        E /= triangular_lat.N_sites
    print("Energy: ", E)
    return E


def KagomeCylinderBC(bc_MPS):
    """ the bc of the Kagome Gutzwiller runs (Gutzwiller.GetPiFluxKagomeLattice) and the Kagome DMRG overlaps """
    return ("open", "periodic") if bc_MPS == "finite" else ("periodic", "periodic")


def LatticeOfMPSByRings(psi, build_lattice, Ly):
    """
        For runs that did not save their MPS_LATTICE_FILE: the lattice build_lattice(Lx) of the MPS psi, with Lx read
        off the MPS length as psi.L / (sites per ring), the sites per ring (sites per unit cell x Ly) taken from
        build_lattice(1). Valid when psi covers whole rings of the lattice build_lattice makes, in its MPS order, so
        only for runs known to be of the geometry of build_lattice.
    """
    sites_per_ring = build_lattice(1).N_sites_per_ring
    assert sites_per_ring % Ly == 0, f"{sites_per_ring} sites per ring is not a multiple of Ly = {Ly}"
    assert psi.L % sites_per_ring == 0, f"MPS length {psi.L} is not a multiple of {sites_per_ring} sites per ring"
    lat = build_lattice(psi.L // sites_per_ring)
    assert psi.L == lat.N_sites, f"MPS length {psi.L} != number of lattice sites {lat.N_sites}"
    return lat


def calculateGutzwillerEnergiesJ1J2(psi, lat, J2s, Delz=1.0):
    """
        Energies per site of the Gutzwiller MPS psi w.r.t. the XXZ J1J2 model (GenerateJ1J2SpinModel) on lat, the
        lattice of psi (MPS_LATTICE_FILE of the run), for each J2 in J2s. The energy is linear in J2,
        E(J2) = E_J1 + J2 E_J2, so only the J1 and J2 parts are evaluated (two MPO expectation values for any number
        of J2s).
    """
    assert psi.L == lat.N_sites, f"MPS length {psi.L} != number of lattice sites {lat.N_sites}"
    assert lat.bc_MPS == psi.bc, f"lattice bc_MPS {lat.bc_MPS} != MPS bc {psi.bc}"
    assert all(psi_site.conserve == "Sz" for psi_site in psi.sites), "gutzwiller MPS must conserve Sz"
    finite = (psi.bc == "finite")

    def energy(J2):
        model, _ = GenerateJ1J2SpinModel(J2, Delz, lat)
        E = model.H_MPO.expectation_value(psi)
        return E / lat.N_sites if finite else E

    print(f"calculating energies of gutzwiller MPS with J1J2 model on {type(lat).__name__}, Ls={lat.Ls}, "
          f"bc={lat.boundary_conditions}, {psi.bc}, Delz={Delz}")
    E_J1 = energy(0.0)
    E_J2 = energy(1.0) - E_J1
    energies = np.array([E_J1 + J2 * E_J2 for J2 in np.atleast_1d(J2s)])
    for J2, E in zip(np.atleast_1d(J2s), energies):
        print(f"J2={J2}: E={E}")
    return energies


def calculateSiteEnergiesJ1J2(psi, lat, Delz=1.0):
    """
        The energy of each site of psi (WaveFunctionProperties.SiteEnergies, half of each bond on it) w.r.t. the XXZ
        J1J2 model (GenerateJ1J2SpinModel) on lat, the lattice of psi, split as E_i(J2) = E_J1[i] + J2 E_J2[i].
        Returns E_J1, E_J2 (arrays over the MPS sites). Each bond expectation value is evaluated once.
    """
    from WaveFunctionProperties import SiteEnergies

    assert psi.L == lat.N_sites, f"MPS length {psi.L} != number of lattice sites {lat.N_sites}"
    assert lat.bc_MPS == psi.bc, f"lattice bc_MPS {lat.bc_MPS} != MPS bc {psi.bc}"
    cache = {}
    E_J1 = SiteEnergies(psi, GenerateJ1J2SpinModel(0.0, Delz, lat)[0], cache)
    E_J2 = SiteEnergies(psi, GenerateJ1J2SpinModel(1.0, Delz, lat)[0], cache) - E_J1
    return E_J1, E_J2


def SaveSimulationOutput(results_dir, spin_corr_x, ks, spin_corr_k, fig_corr_k, fig_lat,
                         special_points_structure_factor=None, lattice=None, spin_components_output=None):
    if spin_components_output is not None:
        SaveSpinComponentsOutput(results_dir, spin_components_output)
    np.savetxt(results_dir + "spin_corr_x.csv", spin_corr_x)
    np.savetxt(results_dir + "spin_corr_k.csv", spin_corr_k)
    np.savetxt(results_dir + "ks.csv", ks)
    fig_corr_k.savefig(results_dir + "momentum_space_correlations.png", bbox_inches='tight')
    fig_lat.savefig(results_dir + "lattice.png", bbox_inches='tight')
    if special_points_structure_factor is not None:
        np.savetxt(results_dir + "special_points_structure_factor.csv", special_points_structure_factor)

    if lattice is not None:
        with open(results_dir + 'lattice.pkl', 'wb') as f_lat:
            pickle.dump(lattice, f_lat)


def calculateStructureFactorAtSpecialPoints(lat, spin_corr_x, special_bz_points=None):
    if special_bz_points is None:
        special_bz_points = getTriangularLatticeSpecielBzPoints()
    special_points_structure_factor = np.zeros((len(special_bz_points.keys()), 3))
    for ind, key in enumerate(special_bz_points.keys()):
        k = special_bz_points[key]
        sf_at_special_point = structure_factor(spin_corr_x, lat, k)
        special_points_structure_factor[ind, 0:2] = k
        special_points_structure_factor[ind, 2] = sf_at_special_point
    return special_points_structure_factor


def BulkSiteIndices(lat, n_edge_columns=3, N=None):
    """
    MPS indices of the bulk sites of lat: the sites whose x unit cell coordinate is at least n_edge_columns away from
    both ends of the cylinder, i.e. n_edge_columns <= x < Lx - n_edge_columns. N is the number of sites the
    correlations are given on (default lat.N_sites).
    """
    N = lat.N_sites if N is None else N
    xs = np.array([lat.mps2lat_idx(i)[0] for i in range(N)])
    Lx = lat.Ls[0]
    bulk = np.flatnonzero((xs >= n_edge_columns) & (xs < Lx - n_edge_columns))
    if len(bulk) == 0:
        raise ValueError(f"removing {n_edge_columns} columns from each edge of an Lx = {Lx} lattice leaves no sites")
    return bulk


def ComputeBulkStructureFactor(spin_corr_x, lat, n_edge_columns=3, n1=None, n2=None, ks=None):
    """
    S(k) from the bulk correlations only, discarding n_edge_columns columns at each open end of the cylinder:

        S_bulk(k) = (1/N_bulk) sum_{i,j in bulk} e^{i k.(r_i - r_j)} <S_i . S_j>

    with the same minimum-image displacements (wrapped around the periodic direction) as
    ComputeMomentumSpaceStructureFactor. With n_edge_columns = 0 it reduces to the full lattice S(k).

    spin_corr_x: the <S_i . S_j> matrix on all the sites of lat (MPS order), as saved in spin_corr_x.csv.
    n1, n2: k grid resolution along the reciprocal basis vectors; default the native resolution of the bulk region,
            Lx - 2 n_edge_columns and Ly. ks: explicit (M, 2) array of momenta, overrides n1, n2.

    Returns ks (M, 2) and S_bulk(k) (M,), in the format of ComputeMomentumSpaceStructureFactor (so they can be passed
    to plot_structure_factor).
    """
    spin_corr_x = np.asarray(spin_corr_x)
    N = spin_corr_x.shape[0]
    bulk = BulkSiteIndices(lat, n_edge_columns, N)
    if ks is None:
        b1, b2 = lat.reciprocal_basis
        n1 = lat.Ls[0] - 2 * n_edge_columns if n1 is None else n1
        n2 = lat.Ls[1] if n2 is None else n2
        ks = k_grid(lat, n1, n2, b1, b2)
    ks = np.atleast_2d(np.asarray(ks, dtype=float))

    rdisp = minimum_image_displacements(lat, N)[np.ix_(bulk, bulk)]  # (N_bulk, N_bulk, 2)
    corr_bulk = spin_corr_x[np.ix_(bulk, bulk)]
    # the phase matrix and the correlations are Hermitian, so the sum is real up to numerical noise
    Sk = np.array([np.real(np.einsum('ij,ij->', np.exp(1j * (rdisp @ k)), corr_bulk)) for k in ks]) / len(bulk)
    return ks, Sk


class DMRGLatticeSpec:
    """
        The lattice dependent parts of the J1J2 DMRG (J1J2DMRG): the spin lattice, its initial states, Brillouin zone
        and results directory.
    """
    local_results_dir_name = None
    # mode of plot_structure_factor
    structure_factor_plot_mode = "interpolate"
    # n_repeat of plot_structure_factor: number of S(k) periods drawn on each side of the central one
    structure_factor_n_repeat = 0
    # show_kpoints of plot_structure_factor: mark the k points of the grid
    structure_factor_show_kpoints = True
    # J1_e2 of GenerateJ1J2SpinModel, None: the isotropic model
    J1_e2 = None

    def lattice(self, site, Lx, Ly, bc_MPS, bc):
        raise NotImplementedError

    def Lx_correlations(self, Lx, Ly):
        """ length of the finite lattice the correlations of an iMPS are calculated on """
        raise NotImplementedError

    def special_bz_points(self):
        raise NotImplementedError

    def plot_brillouin_zone(self, ax):
        raise NotImplementedError

    def ordered_initial_states(self):
        """ the ordered initial states of GetLatticeInitialState """
        return {}

    def case_dir(self, main_results_dir, Lx, Ly, bc, bc_MPS, initial_state, conserve, J2, chi_max, max_sweeps,
                 norm_magz, Delz, mixer=None, ramp=None, cut_blocks=None):
        """ creates the results directory """
        raise NotImplementedError


class TriangularDMRGSpec(DMRGLatticeSpec):
    local_results_dir_name = "LocalJ1J2TriangularDMRGResults/"

    def __init__(self, geometry, remove_sites=None, J1_e2=None):
        """ remove_sites: see ParseRemovedSites; J1_e2: see ResolveJ1e2 """
        assert (geometry == "XC" or geometry == "YC")
        self.geometry = geometry
        self.remove_sites = None if RemovedSitesDisabled(remove_sites) else remove_sites
        self.J1_e2 = ResolveJ1e2(J1_e2, geometry)

    def lattice(self, site, Lx, Ly, bc_MPS, bc):
        return BuildTriangularLattice(Lx, Ly, site, bc_MPS, bc=bc, geometry=self.geometry,
                                      remove_sites=self.remove_sites)

    def Lx_correlations(self, Lx, Ly):
        return LxInfiniteMPSCorrelations(Lx, Ly, self.geometry)

    def special_bz_points(self):
        return getTriangularLatticeSpecielBzPoints()

    def plot_brillouin_zone(self, ax):
        BuildTriangularLattice(1, 1, SpinHalfSite(None), "finite", ("open", "open"), "YC").plot_brillouin_zone(ax)

    def ordered_initial_states(self):
        return {"120": lambda lat: Generate120DegOrderedState(lat=lat),
                "stripe0": lambda lat: GenerateStripeOrderedState(lat, angle=0),
                "stripe60": lambda lat: GenerateStripeOrderedState(lat, angle=60),
                "stripe120": lambda lat: GenerateStripeOrderedState(lat, angle=120)}

    def case_dir(self, main_results_dir, Lx, Ly, bc, bc_MPS, initial_state, conserve, J2, chi_max, max_sweeps,
                 norm_magz, Delz, mixer=None, ramp=None, cut_blocks=None):
        return CreateTriangularCaseDir(main_results_dir, Lx, Ly, bc, bc_MPS, initial_state, conserve, J2,
                                       self.geometry, chi_max, max_sweeps, norm_magz, Delz, mixer, ramp,
                                       self.remove_sites, self.J1_e2, cut_blocks)


class KagomeDMRGSpec(DMRGLatticeSpec):
    local_results_dir_name = "LocalJ1J2KagomeDMRGResults/"
    # S(k) isn't periodic in the Kagome reciprocal lattice (only in the extended one), so it is not interpolated
    structure_factor_plot_mode = "voronoi"
    # the period of S(k) is the extended Brillouin zone, drawn with its neighbours to show the periodicity
    structure_factor_n_repeat = 1

    def lattice(self, site, Lx, Ly, bc_MPS, bc):
        return BuildKagomeLattice(Lx, Ly, site, bc_MPS, bc=bc)

    def Lx_correlations(self, Lx, Ly):
        return LxInfiniteMPSCorrelations(Lx, Ly, "YC")

    def special_bz_points(self):
        return KagomeSpecialBzPoints()

    def plot_brillouin_zone(self, ax):
        PlotKagomeBrillouinZone(ax)

    def case_dir(self, main_results_dir, Lx, Ly, bc, bc_MPS, initial_state, conserve, J2, chi_max, max_sweeps,
                 norm_magz, Delz, mixer=None, ramp=None, cut_blocks=None):
        return CreateKagomeCaseDir(main_results_dir, Lx, Ly, bc, bc_MPS, initial_state, conserve, J2, chi_max,
                                   max_sweeps, norm_magz, Delz, mixer, ramp, cut_blocks)


def TriangularJ1J2DMRG(Lx, Ly, bc, bc_MPS, geometry="YC", remove_sites=None, J1_e2=DEFAULT_J1_E2, **kwargs):
    """ J1J2DMRG on the triangular lattice of geometry (YC / XC), with the sites of remove_sites removed (see
        ParseRemovedSites; finite MPS only).
        J1_e2: the nematicity, the NN coupling on the bonds around the YC cylinder (e2) with J1 = 1 on the other NN
        bonds; the default 1 is the isotropic model, other values only for the YC geometry (not helical, not XC) """
    J1J2DMRG(TriangularDMRGSpec(geometry, remove_sites, J1_e2), Lx, Ly, bc, bc_MPS, **kwargs)


def KagomeJ1J2DMRG(Lx, Ly, bc, bc_MPS, **kwargs):
    """ J1J2DMRG on the Kagome lattice (BuildKagomeLattice) """
    J1J2DMRG(KagomeDMRGSpec(), Lx, Ly, bc, bc_MPS, **kwargs)


def J1J2DMRG(spec, Lx, Ly, bc, bc_MPS, conserve=True, initial_state="Random", J2=0.0,
             chi_max=None, initial_psi_dir=None, max_sweeps=None, norm_magz=0.0, Delz=1.0, mixer=None, ramp=None,
             cut_blocks=None):
    """ DMRG of the XXZ J1J2 Heisenberg model (GenerateJ1J2SpinModel) on the lattice of spec, a DMRGLatticeSpec.
        mixer: the DMRG 'mixer' parameter, None for the default of default_dmrg_params (True)
        ramp: None / True for the default chi ramp (chi_list of ChangeChiInDMRGParams), False to start at chi_max from
              the first sweep (an initial state from file always starts at chi_max)
        cut_blocks: True to start from one copy of the state if the iMPS from file is several copies of it
              (iMPSBlocks.CutBlocks), each with a part of the bond dimension; an error if these are different states.
              The copy is saved as psi_initial.pkl. None / False: from the state as it is """
    cut_blocks = ResolveCutBlocks(cut_blocks, initial_state, bc_MPS)
    if isinstance(bc, str):
        bc_parsed = bc.split("-")
        bc = (bc_parsed[0], bc_parsed[1])

    if local:
        main_results_dir = glob_results_dir + spec.local_results_dir_name
        results_dir = spec.case_dir(main_results_dir, Lx, Ly, bc, bc_MPS, initial_state, conserve, J2, chi_max,
                                    max_sweeps, norm_magz, Delz, mixer, ramp, cut_blocks)
    else:
        results_dir = "./"

    if conserve:
        site = SpinHalfSite(conserve='Sz')
    else:
        site = SpinHalfSite(conserve=None)

    lat = spec.lattice(site, Lx, Ly, bc_MPS, bc)

    abs_magz = AbsMagzFromNormMagz(norm_magz, lat.N_sites)
    if LatticeSiteExists(lat, [Lx // 2, Ly // 2, 0]):
        print("center site mps index: ", lat.lat2mps_idx([Lx // 2, Ly // 2, 0]))
    if HasRemovedSites(lat):
        print(f"removed sites (x, y, u): {lat.remove.tolist()}, {lat.N_sites} sites left")

    J1J2_model, nnn_couplings_list = GenerateJ1J2SpinModel(J2, Delz, lat, J1_e2=spec.J1_e2)

    fig_lat, ax_lat = plt.subplots(figsize=(6, 5))
    PlotLattice(lat, ax_lat, additional_couplings_to_plot=nnn_couplings_list)

    print_couplings = False
    if print_couplings:
        PrintCouplings(J1J2_model)
        if local:
            plt.show()
        exit(1)

    if local:
            plt.show()

    psi = GetLatticeInitialState(initial_state, lat, initial_psi_dir, abs_magz, spec.ordered_initial_states())
    is_cut = False
    if cut_blocks:
        psi_from_file, psi = psi, CutBlocks(psi)
        is_cut = psi is not psi_from_file
        if is_cut:
            print(f"cut the initial state: {psi_from_file.dtype} -> {psi.dtype}, bond dimension "
                  f"{max(psi_from_file.chi)} -> {max(psi.chi)}, energy "
                  f"{J1J2_model.H_MPO.expectation_value(psi_from_file)} -> {J1J2_model.H_MPO.expectation_value(psi)}")
            CheckInitialStateMagnetization(psi, f"{initial_state} after the cut", abs_magz, site)
        del psi_from_file
   
    dmrg_params = copy.deepcopy(default_dmrg_params)

    if chi_max is not None or RampDisabled(ramp):
        ChangeChiInDMRGParams(dmrg_params, dmrg_params['trunc_params']['chi_max'] if chi_max is None else chi_max,
                              ramp=not RampDisabled(ramp))
    chi_max = dmrg_params['trunc_params']['chi_max']

    if max_sweeps is not None:
        dmrg_params['max_sweeps'] = max_sweeps

    if mixer is not None:
        dmrg_params['mixer'] = mixer

    if initialStateFromFile(initial_state):
        chi_max_psi = np.max(psi.chi)
        chi_max = int(max(chi_max_psi, chi_max))

        ChangeChiInDMRGParams(dmrg_params, chi_max)
        dmrg_params['chi_list'] = {0:chi_max}
        dmrg_params['min_sweeps'] = 3

    with open(results_dir + "dmrg_params.json", "w") as f:
        json.dump(dmrg_params, f, indent=4)

    if initialStateFromFile(initial_state):
        with open("psi_initial_dir.txt", 'w') as f:
            f.write(initial_psi_dir)
    if is_cut or not initialStateFromFile(initial_state):
        with open(results_dir + 'psi_initial' + ".pkl", 'wb') as f:
            pickle.dump(psi, f)

    RunDMRG(J1J2_model, psi, dmrg_params=dmrg_params, print_final_results=True, results_dir=results_dir,
            energies_fig_title="energies.png")

    psi.canonical_form()
    E_final = J1J2_model.H_MPO.expectation_value(psi)
    print(f"Energy calculated from full MPO: {E_final}")
    with open(results_dir + 'psi_gs' + ".pkl", 'wb') as f:
        pickle.dump(psi, f)

    lat_for_corr = CorrelationsLattice(spec, site, Lx, Ly, bc_MPS, bc, lat)
    J1J2CorrelationsOutput(spec, lat, lat_for_corr, CalculateSpinSpinCorrelationComponents(psi, lat_for_corr), fig_lat,
                           results_dir)


def CorrelationsLattice(spec, site, Lx, Ly, bc_MPS, bc, lat=None):
    """ the lattice the correlations of the J1J2 DMRG are computed on: the lattice itself (lat, if given) for a finite
        MPS, a finite window of spec.Lx_correlations(Lx, Ly) columns of the iMPS for an infinite one (the first
        N_sites of its MPS sites) """
    if bc_MPS == "infinite":
        return spec.lattice(site, spec.Lx_correlations(Lx, Ly), Ly, bc_MPS, bc)
    return spec.lattice(site, Lx, Ly, bc_MPS, bc) if lat is None else lat


def J1J2CorrelationsOutput(spec, lat, lat_for_corr, corrs, fig_lat, results_dir):
    """
        The correlation output of the J1J2 DMRG (J1J2DMRG, and the SU(2) DMRG of SU2DMRG/correlations_output.py):
        the spin correlations corrs (CalculateSpinSpinCorrelationComponents) on lat_for_corr (CorrelationsLattice),
        their structure factors and figures, saved in results_dir with the lattice figure fig_lat (SaveSimulationOutput).
        lat: the lattice of the MPS (its unit cell for an infinite MPS).
    """
    # the total, transverse (xx) and longitudinal (zz) correlations and structure factors; all structure factors
    # are on the same, doubled-resolution k grid
    n1, n2 = 2 * lat_for_corr.Ls[0], 2 * lat_for_corr.Ls[1]
    special_bz_points = spec.special_bz_points()
    spin_components_output = SpinComponentsOutputFromCorrelations(corrs, lat_for_corr, special_bz_points, n1=n1, n2=n2)
    spin_corr_x = spin_components_output["corr"]["total"]
    ks, spin_corr_k = ComputeMomentumSpaceStructureFactor(spin_corr_x, lat_for_corr, assert_realness=False,
                                                          n1=n1, n2=n2)

    fig_corr, ax_corr = plt.subplots(figsize=(6, 5))
    plot_structure_factor(ks, spin_corr_k, lat, ax_corr, mode=spec.structure_factor_plot_mode,
                          n_repeat=spec.structure_factor_n_repeat, show_kpoints=spec.structure_factor_show_kpoints)
    spec.plot_brillouin_zone(ax_corr)

    special_points_structure_factor = calculateStructureFactorAtSpecialPoints(lat_for_corr, spin_corr_x,
                                                                             special_bz_points)

    SaveSimulationOutput(results_dir, spin_corr_x, ks, spin_corr_k, fig_corr, fig_lat,
                         special_points_structure_factor=special_points_structure_factor, lattice=lat_for_corr,
                         spin_components_output=spin_components_output)


def ExplicitMPSNorm(mps):
    tensors = mps._B if (mps.bc == "finite") else [mps.get_B(i) for i in range(mps.L)]
    first_tensor = tensors[0].to_ndarray()
    norm_transfer = np.eye(first_tensor.shape[0], dtype=np.result_type(first_tensor.dtype, np.complex128))
    for B in tensors:
        B_arr = B.to_ndarray()
        ket_contracted = np.tensordot(norm_transfer, B_arr, axes=([1], [0]))
        norm_transfer = np.tensordot(B_arr.conj(), ket_contracted, axes=([0, 1], [0, 1]))

    if mps.bc == "finite":
        assert norm_transfer.shape == (1, 1)
        return norm_transfer[0, 0]
    return norm_transfer


def calculateOverlapBetweenGutzwillerAndDMRG(psi_dmrg, psi_gutz):

    #compressed_chi = 2000
    #max_trunc_err_dmrg = psi_dmrg.compress({"compression_method":'SVD', "trunc_params":{"chi_min":compressed_chi, "chi_max":compressed_chi}})
    #max_trunc_err_gutz = psi_gutz.compress({"compression_method":'SVD', "trunc_params":{"chi_min":compressed_chi, "chi_max":compressed_chi}})
    #print(f"compressed dmrg psi with max truncation error {max_trunc_err_dmrg} and gutzwiller psi with max truncation error {max_trunc_err_gutz}")

    #overlap = abs(psi_dmrg.overlap(psi_gutz, num_ev=4))
    overlap = psi_dmrg.overlap(psi_gutz)
    print(f"overlap is {overlap}, |overlap| is {abs(overlap)}")
    return overlap


def ComputeCorrelationsFromMPSFile(psi_dir, Lx, Ly, bc, geometry="YC", psi_fname="psi_gs.pkl",
                                   transverse_correlations=False, plot_mode="interpolate"):
    psi = LoadPsi(psi_dir, psi_fname)

    bc_MPS = "finite" if psi.finite else "infinite"
    conserve = psi.sites[0].conserve
    triangular_lattice = BuildSpinTriangularLatticeWrap(Lx, Ly, bc_MPS, conserve, bc, geometry)

    spin_corr_x = CalculateSpinSpinCorrelations(psi, sites1=np.arange(0, triangular_lattice.N_sites),
                                                sites2=np.arange(0, triangular_lattice.N_sites),
                                                transverse_correlations=transverse_correlations)
    ks, spin_corr_k = ComputeMomentumSpaceStructureFactor(spin_corr_x, triangular_lattice,
                                                          assert_realness=True)

    # spin_corr_k_from_file = np.loadtxt(psi_dir + "spin_corr_k.csv", dtype=complex)
    # print("largest diff: ", np.max(np.abs(spin_corr_k - spin_corr_k_from_file)))
    fig, ax = plt.subplots(figsize=(6, 5))
    title = f"Spin Structure Factor"
    ax.set_title(title)
    plot_structure_factor(ks, spin_corr_k, triangular_lattice, ax, mode=plot_mode)
    triangular_lattice.plot_brillouin_zone(ax)
    fig.savefig(psi_dir + "momentum_space_correlations_local", bbox_inches='tight')
    if local:
            plt.show()


def PlotMPSStructureFactor(psi_dir, psi_fname="psi_initial.pkl", fig_fname="correlations_initial.png"):
    """S(k) of the MPS psi_fname in psi_dir (all-pairs <S_i.S_j> on the lattice.pkl of psi_dir), saved as
    fig_fname in psi_dir."""
    psi_dir = os.path.join(psi_dir, "")
    psi = LoadPsi(psi_dir, psi_fname)
    lat = LoadLattice(psi_dir)
    sites = np.arange(lat.N_sites)
    spin_corr_x = CalculateSpinSpinCorrelations(psi, sites1=sites, sites2=sites)
    ks, spin_corr_k = ComputeMomentumSpaceStructureFactor(spin_corr_x, lat, assert_realness=True)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.set_title(f"Spin Structure Factor ({Path(psi_fname).stem})")
    plot_structure_factor(ks, spin_corr_k, lat, ax)
    lat.plot_brillouin_zone(ax)
    fig.savefig(psi_dir + fig_fname, bbox_inches='tight')
    return fig


def PlotCorrelationsFromFiles(results_dir,
                              energy_ax=None, initial_state="", show_energies=True, output_dir=None,
                              fig_title="", k_space=True, plot_mode="interpolate"):
    if show_energies:
        if energy_ax is None:
            fig, energy_ax = plt.subplots()
        energies = np.loadtxt(results_dir + "Energies.txt")
        energy_ax.plot(energies, "o", label=initial_state)

    fig, ax = plt.subplots(figsize=(6, 5))
    if k_space:
        new_format = os.path.isfile(results_dir + "ks.csv")
        if new_format:
            ks = np.loadtxt(results_dir + "ks.csv")
            corr_k = np.loadtxt(results_dir + "spin_corr_k.csv")
            lattice = LoadLattice(results_dir)
            plot_structure_factor(ks, corr_k, lattice, ax, mode=plot_mode)
        else:
            corr_k = np.loadtxt(results_dir + "spin_corr_k.csv", dtype=np.complex128)
            Kx = np.loadtxt(results_dir + "Kx.csv")
            Ky = np.loadtxt(results_dir + "Ky.csv")
            triangular_lat = BuildTriangularLattice(2, 2, SpinHalfSite(conserve='Sz'), "finite")
            triangular_lat.plot_brillouin_zone(ax)
            assert (np.max(np.abs(np.imag(corr_k))) < 1e-14)
            ImshowMatrix(ax, fig, Kx, Ky, np.real(corr_k), title="Spin Correlations")
        YC_lat = BuildTriangularLattice(1, 1, SpinHalfSite(None), "finite", ("open", "open"), "YC")
        YC_lat.plot_brillouin_zone(ax)
    else:
        corr_x = np.loadtxt(results_dir + "spin_corr_x.csv", dtype=np.complex128)
        ImshowMatrix(ax, fig, np.array([0,1]), np.array([0,1]), corr_x, xlabel="x/L",
                     ylabel="y/L")

    if output_dir is None:
        fig_fname = "momentum_space_correlations_local.png" if k_space else "momentum_space_correlations_local.png"
        fig.savefig(results_dir + fig_fname, bbox_inches='tight')
    else:
        fig_fname = output_dir + f"correlations_{fig_title}.png"
        fig.savefig(fig_fname, bbox_inches='tight')



def PlotRealSpaceCorrelations(results_dir):
    corr_x = np.loadtxt(results_dir + "spin_corr_x.csv", dtype=np.complex128)
    print(corr_x.shape)
    X = np.array([0.0, 1.0])
    Y = np.array([0.0, 1.0])
    fig, ax = plt.subplots(figsize=(6, 5))
    ImshowMatrix(ax, fig, X, Y, np.real(corr_x), label="real part")
    ax.legend()


def _parameter_plot_label(parameter_name):
    parameter_labels = {
        "J2": r"$J_2$",
        "Delz": r"$\Delta_z$",
        "jastrow_nn_zz": r"$v$",
        "jastrow_nn_xy": r"$v_{xy}$",
    }
    return parameter_labels.get(parameter_name, parameter_name)


# parameters which change the DMRG ground state vs. parameters which change the Gutzwiller wavefunction
HAMILTONIAN_SCAN_PARAMS = {"J2", "Delz"}
GUTZWILLER_SCAN_PARAMS = {"jastrow_nn_zz", "jastrow_nn_xy"}


def GutzwillerDMRGOverlaps(scanned_parameter_name, scanned_parameter_values, gutz_parent_dir, Lx, Ly, gutz_chi_max,
                           gutz_flux, gutz_mon_Q, output_dir, dmrg_initial_state, dmrg_parent_dir, geometry, bc_MPS,
                           gutz_gs_manifold_index, dmrg_chi_max, dmrg_max_sweeps, dmrg_conserve, model_type, norm_magz,
                           jastrow_nn_zz=0.0, jastrow_chi_max=None, jastrow_nn_xy=0.0, jastrow_trotter_res=None,
                           dmrg_mixer=None, virtual_parity=None, **kwargs):
    if model_type == model_type_Z2:
        raise NotImplementedError("the Gutzwiller - DMRG overlaps do not take z2_bond_sign and z2_nematic_bond: the "
                                  "Gutzwiller dir name would be the one of bond sign 1 and nematic bond "
                                  f"{Z2_NEMATIC_BOND_DEFAULT} whatever the Z2 run was")
    if model_type in (model_type_Z2_pi_A, model_type_Z2_pi_B):
        raise NotImplementedError("the Gutzwiller - DMRG overlaps do not take onsite_pairing and nnn_pairing, which are "
                                  "in the dir names of the Z2{pi}A and Z2{pi}B runs")
    if model_type == model_type_CSL:
        raise NotImplementedError("the Gutzwiller - DMRG overlaps do not take csl_theta, which is in the dir names of "
                                  "the chiral spin liquid runs")
    if scanned_parameter_name not in HAMILTONIAN_SCAN_PARAMS | GUTZWILLER_SCAN_PARAMS:
        raise ValueError(f"Scanning {scanned_parameter_name} is not supported")
    assert not IsBothVirtualParities(virtual_parity), "an overlap needs a single virtual parity, not 'both'"
    gutzwiller_scan = scanned_parameter_name in GUTZWILLER_SCAN_PARAMS

    overlaps = []
    dmrg_energies = []
    gutz_energies = []
    finite = (bc_MPS == "finite")
    bc = ("open", "periodic") if finite else ("periodic", "periodic")

    with open(output_dir + "parent_directories.txt", 'w') as f:
        f.write(f"dmrg parent dir: {dmrg_parent_dir}\n")
        f.write(f"gutzwiller parent dir: {gutz_parent_dir}\n")

    psi_dmrg = None
    previous_dmrg_dir = None
    for parameter_value in scanned_parameter_values:
        hamiltonian_params = dict(kwargs)
        gutz_params = {"jastrow_nn_zz": jastrow_nn_zz, "jastrow_chi_max": jastrow_chi_max,
                       "jastrow_nn_xy": jastrow_nn_xy, "jastrow_trotter_res": jastrow_trotter_res,
                       "virtual_parity": virtual_parity}
        if gutzwiller_scan:
            gutz_params[scanned_parameter_name] = parameter_value
        else:
            hamiltonian_params[scanned_parameter_name] = parameter_value
        J2 = hamiltonian_params.get("J2")
        Delz = hamiltonian_params.get("Delz", 1.0)
        if J2 is None:
            raise ValueError("J2 must be supplied directly or scanned through the parameter file")
        if Delz is None:
            raise ValueError("Delz must be supplied directly or scanned through the parameter file")

        gutz_case_dir = GutzwillerCaseDirName(gutz_parent_dir, Lx, Ly, gutz_chi_max, gutz_flux, geometry,
                                              bc_MPS, gutz_gs_manifold_index, model_type=model_type,
                                              norm_magz=norm_magz, monopole_Q=gutz_mon_Q, **gutz_params)

        dmrg_geom_dir, dmrg_params_dir = (
            TriangularJ1J2CaseDirName(Lx, Ly, bc, bc_MPS, dmrg_initial_state, dmrg_conserve, J2, geometry,
                                      dmrg_chi_max, dmrg_max_sweeps, norm_magz, Delz, dmrg_mixer))
        dmrg_dir = dmrg_parent_dir + dmrg_geom_dir + dmrg_params_dir

        # in a gutzwiller parameter scan the dmrg state is fixed, so it is loaded and plotted only once
        if dmrg_dir != previous_dmrg_dir:
            psi_dmrg = LoadPsi(dmrg_dir, 'psi_gs.pkl')
            sweep_energies = np.loadtxt(dmrg_dir + "Energies.txt", dtype=np.float64)
            dmrg_energy = sweep_energies[-1]
            if finite:
                dmrg_energy /= psi_dmrg.L
            fig_title = "dmrg" if gutzwiller_scan else f"dmrg_{scanned_parameter_name}_{parameter_value}"
            PlotCorrelationsFromFiles(dmrg_dir, show_energies=False, output_dir=output_dir, fig_title=fig_title)
            previous_dmrg_dir = dmrg_dir
        dmrg_energies.append(dmrg_energy)

        print(f"dmrg dir: {dmrg_dir}\ngutzwiller dir: {gutz_case_dir}")
        psi_gutz = LoadPsi(gutz_case_dir, 'psi_gutzwiller.pkl')
        gutz_energy = calculateGutzwillerEnergyTriangularJ1J2(psi_gutz, Lx, Ly, bc_MPS, J2, Delz, bc, geometry)
        gutz_energies.append(gutz_energy)

        overlap = calculateOverlapBetweenGutzwillerAndDMRG(psi_dmrg, psi_gutz)
        overlaps.append(overlap)

    scanned_parameter_values = np.array(scanned_parameter_values)
    overlaps = np.array(overlaps)
    dmrg_energies = np.array(dmrg_energies)
    gutz_energies = np.array(gutz_energies)
    # real columns only, so that np.loadtxt can read the file back; columns 0, 2, 3 are read by
    # getEnergyDifferenceBetweenSectors
    data = np.column_stack((scanned_parameter_values, np.abs(overlaps), np.real(dmrg_energies),
                            np.real(gutz_energies), np.real(overlaps), np.imag(overlaps)))
    np.savetxt(output_dir + "data.txt", data,
               header=f'{scanned_parameter_name} |overlap| E_DMRG E_Gutzwiller Re(overlap) Im(overlap)')

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(scanned_parameter_values, np.abs(overlaps), "o")
    ax.set_xlabel(_parameter_plot_label(scanned_parameter_name))
    ax.set_ylabel("|overlap|")
    fig.savefig(output_dir + f"overlaps.png", bbox_inches='tight')

    fig, ax = plt.subplots(figsize=(6, 5))
    if gutzwiller_scan:
        ax.axhline(dmrg_energies[0], color="r", label="dmrg")
    else:
        ax.plot(scanned_parameter_values, dmrg_energies, "ro", label="dmrg")
    ax.plot(scanned_parameter_values, gutz_energies, "bo", label="Gutzwiller")
    ax.set_xlabel(_parameter_plot_label(scanned_parameter_name))
    ax.set_ylabel(r"$E$")
    ax.legend()
    fig.savefig(output_dir + f"energies.png", bbox_inches='tight')


def linear_model(x, m, b):
    return m * x + b


def FitLinearModel(x, y):
    popt, pcov = curve_fit(linear_model, x, y)
    m = popt[0]
    b = popt[1]
    x0 = (-1) * b / m
    dm = np.sqrt(pcov[0, 0])
    db = np.sqrt(pcov[1, 1])
    dx0 = np.sqrt((db / m) ** 2 + (dm * b / (m ** 2)) ** 2)

    return {"m": m, "b": b, "db": db, "dm": dm}


def GutzwillerBondDimensionScaling(gutz_results_dir, Lx, Ly, chis, flux,
                                   output_dir):
    Es = []
    inv_chis = np.array(1. / np.array(chis))
    bc_MPS = "finite"
    J2 = 0.125
    bc = ("open", "periodic")
    geometry = "YC"
    gs_manifold_index = 0
    Delz = 1.0
    for chi in chis:
        gutz_case_dir = GutzwillerCaseDirName(gutz_results_dir, Lx, Ly, chi, flux, geometry, bc_MPS,
                                              gs_manifold_index, model_type=None, norm_magz=0.0, monopole_Q=None)
        E = calculateGutzwillerEnergyTriangularJ1J2(LoadPsi(gutz_case_dir, 'psi_gutzwiller.pkl'), Lx, Ly, bc_MPS, J2, Delz,
                                                    bc, geometry)
        Es.append(E)

    fit_params = FitLinearModel(inv_chis, Es)
    m, b, db, dm = fit_params["m"], fit_params["b"], fit_params["db"], fit_params["dm"]

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(inv_chis, Es, "bo")

    inv_chis_plot_fit = np.linspace(0.0, np.max(inv_chis), 2)
    ax.plot(inv_chis_plot_fit, m*inv_chis_plot_fit + b, "b--")
    ax.errorbar([0.0], [b], yerr=[db], fmt="ro")

    ax.set_xlabel(r"$1 / \chi$")
    ax.set_ylabel(r"$E$")
    print(f"Energy for chi=inf: {b} +- {db}")
    fig.savefig(output_dir + "Gutzwiller_E_chi_scaling.png", bbox_inches="tight")
    if local:
            plt.show()


def DMRGCorrelations():
    main_results_dir = "NewTenpyTriangularLatticeResults/"
    case_dir = f"Lx_6_Ly_6_bc_op/finite_init_Random_conserve_1_J2_{0.0}/"
    PlotCorrelationsFromFiles(glob_results_dir + main_results_dir + case_dir)
    if local:
            plt.show()

    for J2 in [0.1, 0.11, 0.12, 0.125, 0.13, 0.14, 0.15]:
        fig, energy_ax = plt.subplots(figsize=(6, 5))
        for initial_state in ["stripe", "Random"]:
            case_dir = f"Lx_6_Ly_6_bc_op/finite_0.0_init_{initial_state}_conserve_1_J2_{J2}/"
            PlotCorrelationsFromFiles(glob_results_dir + main_results_dir + case_dir, energy_ax=energy_ax,
                                      initial_state=initial_state)
        energy_ax.legend()
        if local:
            plt.show()



def TryCylinderFlux():
    lat = BuildTriangularLattice(2, 3, FermionSite(), "finite")
    fermion_model = CouplingModel(lat)
    for u1, u2, dx in lat.pairs['nearest_neighbors']:
        strength_with_flux = fermion_model.coupling_strength_add_ext_flux(1.0, dx, [0, pi / 4])
        fermion_model.add_coupling(strength_with_flux, u1, 'Cd', u2, 'C', dx)
        fermion_model.add_coupling(np.conj(strength_with_flux), u2, 'Cd', u1, 'C', -np.array(dx))
    fig, ax = plt.subplots(figsize=(6, 5))
    PlotLattice(lat, ax)
    if local:
            plt.show()


def CompareGutzwillerGroundStateSectorsXC():
    gutz_dir = glob_results_dir + "LocalGutzwillerResults/Dirac_finite_Lx_40_Ly_2_chi_1000_flux_0.0_XC_gsindex_"
    for i in range(4):
        i_dir = gutz_dir + f"{i}/"
        PlotCorrelationsFromFiles(i_dir, show_energies=False, output_dir=i_dir)
        for j in range(i + 1, 4):
            psi1, psi2 = LoadPsi(i_dir), LoadPsi(gutz_dir + f"{j}/")
            print(f"overlap {i},{j}: ", psi1.overlap(psi2))

            C_i = np.loadtxt(gutz_dir + f"{i}/C_slater.csv")
            C_j = np.loadtxt(gutz_dir + f"{j}/C_slater.csv")
            fig, ax = plt.subplots(figsize=(6, 5))
            ImshowMatrix(ax, fig, np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.abs(C_i - C_j),
                         xlabel="x/L", ylabel="y/L")
            fig.savefig(f"C_diff_{i}{j}.png", bbox_inches='tight')
            plt.show()



def calculateZ2EntanglementEntropy():
    parent_dir = glob_results_dir + "Z2_Topological_EE/"
    cases = []
    central_bonds = []
    chis = [2000, 3000, 4000, 6000]
    Lx = 2
    Lys = [4, 5, 6, 7]
    for i_Ly, Ly in enumerate(Lys):
        cases.append(parent_dir + f"Z2_infinite_Lx_{Lx}_Ly_{Ly}_chi_{chis[i_Ly]}_flux_0.0_YC_gsindex_0/")
        central_bonds.append(Lx * Ly // 2)

    EEs = []
    for i_case, case in enumerate(cases):
        psi = LoadPsi(case)
        EE_central_bond = psi.entanglement_entropy(bonds=[central_bonds[i_case]])[0]
        EEs.append(EE_central_bond)

    Lys = np.array(Lys)
    EEs = np.array(EEs)
    plt.plot(Lys, EEs, "o")

    fit_params = FitLinearModel(Lys, EEs)
    m, b, db, dm = fit_params["m"], fit_params["b"], fit_params["db"], fit_params["dm"]
    print(f"Constant EE contribution: {b} +- {db}")
    Ly_linplot = np.array([0, np.max(Lys)])
    plt.plot(Ly_linplot, m*Ly_linplot + b, "-")

    plt.show()


def getEnergyDifferenceBetweenSectors(dir1, dir2, title, dmrg, fig_name):
    data1 = np.loadtxt(dir1 + "data.txt")
    data2 = np.loadtxt(dir2 + "data.txt")
    J2 = data1[:, 0]
    assert(np.max(np.abs(J2 - data2[:,0])) <= 0.0)
    E_dmrg_1 = data1[:,2]
    E_dmrg_2 = data2[:,2]
    E_gutz_1 = data1[:, 3]
    E_gutz_2 = data2[:, 3]
    fig, ax = plt.subplots(figsize=(6, 5))
    if dmrg:
        ax.plot(J2, E_dmrg_1 - E_dmrg_2, "ro", label="DMRG")
    else:
        ax.plot(J2, E_gutz_1 - E_gutz_2, "bo", label="Gutzwiller")
    ax.set_xlabel(r"$J_2$")
    ax.set_ylabel(r"$\Delta$E")
    ax.set_title(title)
    fig.savefig(fig_name, bbox_inches='tight')
    plt.show()


def calculateMonopoleEnergies(parent_dir, norm_magz, mon_Qs):
    assert(mon_Qs[0] == 0)
    Es = []
    fig, ax = plt.subplots(figsize=(6,5))
    Lx, Ly = 6, 6
    flux = 0.0
    chi = 2000
    J2 = 0.125
    Delz = 1.0
    for monopole_Q in mon_Qs:
        gutz_case_dir = GutzwillerCaseDirName(parent_dir, Lx, Ly, chi, flux, "YC", "finite", 0,
                                              model_type=model_type_dirac, norm_magz=norm_magz,
                                              monopole_Q=monopole_Q)
        E = calculateGutzwillerEnergyTriangularJ1J2(LoadPsi(gutz_case_dir, 'psi_gutzwiller.pkl'), Lx, Ly, "finite", J2, Delz,
                                                    ("open", "periodic"), "YC")
        Es.append(E)

    Es = np.array(Es)
    mon_Qs = np.array(mon_Qs)
    E_fermi_pocket = Es[0]
    e_diff = (Es[1:] - E_fermi_pocket) / abs(E_fermi_pocket)
    ax.plot(mon_Qs[1:], e_diff, "o")
    ax.set_xlabel(r"$Q[2\pi/N]$")
    ax.set_ylabel(r"$\delta E[J_1] / E_{fp}$")
    ax.set_title("Energy vs. Monopole Flux for J2/J1=1/8")
    return e_diff, ax, fig


def calculateOverlapsFastLocal(Lx, Ly, Q, magz):
    dir_gutz = monopole_dir + f"Dirac_finite_Lx_{Lx}_Ly_{Ly}_chi_2000_flux_0.0_YC_gsindex_0_magz_{magz}_monQ_{Q}/"
    dir_dmrg = glob_results_dir + (f"TriangularJ1J2DMRG_6_15_e476229/Lx_{Lx}_Ly_{Ly}_bc_op_YC/"
                       f"finite_init_Random_conserve_1_J2_0.1_chi_3500_maxsweeps_50_magz_{magz}/")

    psi_gutz, psi_dmrg = LoadPsi(dir_gutz), LoadPsi(dir_dmrg)

    # psi_gutz.unit_cell_width = psi_dmrg.unit_cell_width

    print(f"overlap with magz={magz}, Q={Q}: {np.abs(psi_dmrg.overlap(psi_gutz))}")


def plotMonopoleOrderParameter():
    Lx, Ly = 6,6

    lattice = BuildTriangularLattice(Lx, Ly, SpinHalfSite("Sz"), "finite", bc=("open", "periodic"))

    magz1 = 0.056
    Q1 = 0
    magz2 = 0.111
    Q2 = 0

    dir1 = monopole_dir + f"Dirac_finite_Lx_{Lx}_Ly_{Ly}_chi_2000_flux_0.0_YC_gsindex_0_magz_{magz1}_monQ_{Q1}/"
    dir2 = monopole_dir + f"Dirac_finite_Lx_{Lx}_Ly_{Ly}_chi_2000_flux_0.0_YC_gsindex_0_magz_{magz2}_monQ_{Q2}/"

    psi1, psi2 = LoadPsi(dir1), LoadPsi(dir2)

    psi1.unit_cell_width = lattice.mps_unit_cell_width
    psi2.unit_cell_width = lattice.mps_unit_cell_width
    env = MPSEnvironment(bra=psi2, ket=psi1)
    local_vals = env.expectation_value("Sp")

    Kx, Ky, monopole_op_k = ComputeMomentumSpaceStructureFactor(local_vals, lattice, assert_realness=False,
                                                                transform_expectation_value=True,
                                                                new_implementation=False)

    fig, ax = plt.subplots(figsize=(6, 5))
    ImshowMatrix(ax, fig, Kx, Ky, np.abs(monopole_op_k), title=r"Fourier Transform of $<n+1|S^+|n>$")
    lattice.plot_brillouin_zone(ax)
    fig.savefig(meetings_dir + f"20_6_2026/monopole_OP/LX_{Lx}_Ly_{Ly}_magzlow_{magz1}_Q1_{Q1}_Q2_{Q2}.png", bbox_inches='tight')
    plt.show()


def getStructureFactorPeaksFromPostProcessDir(results_file, n_sites_cases, dict):
    sf_data = np.loadtxt(results_file, dtype=np.float64)
    for j in range(sf_data.shape[0]):
        case_index = int(sf_data[j, 0])
        n_sites = n_sites_cases[case_index]
        k_2D = np.array([sf_data[j, 2], sf_data[j, 3]])
        k_name = getKPointName(k_2D)
        sf = sf_data[j, 4]
        dict[k_name][case_index, :] = [n_sites, sf]


def getStructureFactorPeaksFromRunDir(results_file, n_sites_cases, dict, Ly, monQs=None):
    assert(Ly > 0)
    Lx_cases = n_sites_cases / Ly
    for ind, n_sites in enumerate(n_sites_cases):
        _results_file = results_file.replace("Lx_#", f"Lx_{int(Lx_cases[ind])}")
        if monQs is not None:
            _results_file = _results_file.replace("monQ_#", f"monQ_{monQs[ind]}")

        sf_data = np.loadtxt(_results_file, dtype=np.float64)
        for j in range(sf_data.shape[0]):
            k_2D = np.array([sf_data[j, 0], sf_data[j, 1]])
            k_name = getKPointName(k_2D)
            sf = sf_data[j, 2]
            dict[k_name][ind, :] = [n_sites, sf]


def AnalyzeMagnetizedJ1J2Correlations(results_dir, n_sites_cases, postprocess_dir=True, Ly=0, monQs=None):
    # magz1_dir = glob_results_dir + "PostProcess/StructureFactor_Lx12_Ly6_infinite_special_points_structure_factor/"
    #magz1_dir = glob_results_dir + \
    #            "PostProcess/StructureFactorScaling_Gutzwiller_MonQ3_Magz2_special_points_structure_factor/"
    #magz2_dir = glob_results_dir + \
    #            "PostProcess/StructureFactor_Lx12_Ly6_infinite_magz2_special_points_structure_factor/"
    #dirs = [magz1_dir, magz2_dir]

    special_k_points = getTriangularLatticeSpecielBzPoints()
    fig, ax = plt.subplots(figsize=(6, 5))

    sf_dict = {k_name:np.zeros((n_sites_cases.shape[0], 2)) for k_name in special_k_points.keys()}
    if postprocess_dir:
        sf_filename = "special_points_structure_factor.txt"
        getStructureFactorPeaksFromPostProcessDir(results_dir + sf_filename, n_sites_cases, sf_dict)
    else:
        sf_filename = "special_points_structure_factor.csv"
        getStructureFactorPeaksFromRunDir(results_dir + sf_filename, n_sites_cases, sf_dict, Ly, monQs)


    colors = ["red", "blue", "green", "cyan", "magenta"]
    min_sf = np.inf
    max_sf = -np.inf
    for i_key,key in enumerate(sf_dict.keys()):
        if key == "K_prime":
            continue
        Ns = sf_dict[key][:, 0]
        scaled_sf = sf_dict[key][:,1] / Ns
        min_sf = min(np.min(scaled_sf), min_sf)
        max_sf = max(np.max(scaled_sf), max_sf)
        N_inv_sqrt = 1. / Ns**0.5
        ax.plot(N_inv_sqrt, scaled_sf, "o", color=colors[i_key], label=key)
        lin_fit = FitLinearModel(N_inv_sqrt, scaled_sf)
        N_inv_sqrt_fit_plot = np.array([0.0, np.max(N_inv_sqrt)])
        ax.plot(N_inv_sqrt_fit_plot, linear_model(N_inv_sqrt_fit_plot, lin_fit["m"], lin_fit["b"]), "--",
                color=colors[i_key])


    ax.set_xlabel(r"$1/N^{0.5}$")
    ax.set_ylabel(r"$S_{tran}(Q)$")
    ax.set_xlim((0., 0.2))
    ax.set_ylim((0.0, 1.1*max_sf))

    fig.tight_layout()
    plt.legend()

def checkFiniteDMRGParity():
    #path = project_dir + ("/ResultsFromCluster/TriangularJ1J2DMRG_Nov/17_11/Lx_12_Ly_6_bc_op_YC/"
    #                      "finite_init_stripe60_conserve_1_J2_0.125_chi_3000_maxsweeps_20_mix_0_ramp_0/")
    path = project_dir + ("/ResultsFromCluster/TriangularJ1J2DMRG_Nov/14_11/Lx_24_Ly_6_bc_op_YC/"
                          "finite_init_stripe60_conserve_1_J2_0.125_chi_2000_maxsweeps_20/")
    psi = LoadPsi(path)
    spectra = psi.entanglement_spectrum(by_charge=True)
    Sz = psi.expectation_value("Sz")
    print("Here")


if __name__ == "__main__":
    #magz1_dir = glob_results_dir + \
    #           "PostProcess/StructureFactorScaling_Gutzwiller_MonQ3_Magz2_special_points_structure_factor/"
    #magz2_dir = glob_results_dir + \
    #           "PostProcess/StructureFactor_Lx12_Ly6_infinite_magz2_special_points_structure_factor/"
    #Ly = 6
    #ns = Ly * np.array([12, 14, 16, 18])
    #AnalyzeMagnetizedJ1J2Correlations(magz1_dir, ns)
    #AnalyzeMagnetizedJ1J2Correlations(magz2_dir, ns)
    #plt.show()
    #KagomeJ1J2DMRG(4, 4, ("open", "periodic"), "finite")
    checkFiniteDMRGParity()
    # PlotStripesStructureFactors(output_dir="./")
    PlotMPSStructureFactor(project_dir + "ResultsFromCluster/"
                                         "TriangularJ1J2DMRG_Nov/Lx_12_Ly_6_bc_op_YC/"
                                         "finite_init_stripe60_conserve_1_J2_0.125_chi_2000_maxsweeps_20_mix_0/")
    exit(0)
    TriangularJ1J2DMRG(8, 4, ("open", "periodic"), "finite", J2=0.1, chi_max=400, max_sweeps=15,
                       Delz=1.5)
    # norm_magz_third_dir = glob_results_dir + \
    #                       "PiFluxGutzwiller_8_28/Dirac_finite_Lx_#_Ly_6_chi_8000_flux_0.0_YC_gsindex_0_magz_0.3330_monQ_#_svdmin_0.002/"
    # AnalyzeMagnetizedJ1J2Correlations(norm_magz_third_dir, ns, postprocess_dir=False, Ly=Ly,
    #                                   monQs=(ns / Ly).astype(int))
    # norm_magz_third_dir = glob_results_dir + \
    #                       "PiFluxGutzwiller_8_28/Dirac_finite_Lx_#_Ly_6_chi_10000_flux_0.0_YC_gsindex_0_magz_0.3330_monQ_#_svdmin_0.0005/"
    # AnalyzeMagnetizedJ1J2Correlations(norm_magz_third_dir, ns, postprocess_dir=False, Ly=Ly,
    #                                   monQs=(ns / Ly).astype(int))
    #
    # plt.show()
    # exit(0)

    #output_dir = "C:/Users/yonli/Desktop/Thesis/Triangular J1J2/Meetings/4_5_2026/"
    #monopole_dir = glob_results_dir + "MonopoleCondensateGutzwiller/"

    #gutzwiller_dir = "C:/Users/yonli/Desktop/Thesis/Triangular J1J2/Code/MonopoleCondensateGutzwiller/" + \
    #                  "Dirac_finite_Lx_6_Ly_6_chi_2000_flux_0.0_YC_gsindex_0_magz_0.333_monQ_6/"

    #ComputeCorrelationsFromMPSFile(gutzwiller_dir, 6, 6, ("open", "periodic"),
    #                               psi_fname="psi_gutzwiller.pkl", plot_mode="voronoi",
    #                               transverse_correlations=True)

    # results_dir = "C:/Users/yonli/Desktop/Thesis/Triangular J1J2/Code/LocalJ1J2TriangularDMRGResults/Lx_3_Ly_3_bc_pp_YC/infinite_init_Random_conserve_True_J2_0.0/"
    #mat = np.loadtxt(results_dir + special_points_structure_factor.csv)
    #print(mat)
    #exit(1)

    #PlotCorrelationsFromFiles(results_dir, show_energies=False, plot_mode="voronoi")
    #plt.show()
    #exit(1)

    #getEnergyDifferenceBetweenSectors(project_dir + "Meetings/1_6_2026/XC8/Flux0_Random/",
    #                                  project_dir + "Meetings/1_6_2026/XC8/Flux1_Random/", r"Flux 0 vs. Flux $\pi$",
    #                                  False, "ener_diff_XC8_gutz.png")

    #case_dir = "Meetings/1_6_2026/XC8/Flux0_Random/"
    #PlotCorrelationsFromFiles(project_dir + case_dir, show_energies=False,
    #                          output_dir=project_dir + case_dir, fig_title="gutz")
    #case_dir = "Meetings/1_6_2026/XC8/Flux1_Random/"
    #PlotCorrelationsFromFiles(project_dir + case_dir, show_energies=False,
    #                          output_dir=results_dir + case_dir, fig_title="gutz")
    # calculateZ2EntanglementEntropy()
    # TestDimerDimerCorrelations()
    # PlotSquareLatticeStructureFactor(Lx=3, Ly=3)

    #dir = results_dir + "/LocalGutzwillerResults/Z2_infinite_Lx_2_Ly_4_chi_500_flux_0.0_YC_gsindex_0_magz_1/"
    #with open(dir + "psi_gutzwiller.pkl", 'rb') as f:
    #   psi = pickle.load(f)
    #print(np.sum(psi.expectation_value("Sz")))

    #gutz_dir = results_dir + "LocalGutzwillerResults/"
    #Lx, Ly = 2, 6
    #chi_gutz = 2000
    #flux_gutz = 0.0
    #geometry = "YC"
    #J2 = 0.125
    #calculateGutzwillerEnergyTriangularJ1J2(gutz_dir, Lx, Ly, chi_gutz, flux_gutz, geometry=geometry,
    #                                        J2=J2, Delz=1.0, bc_MPS="infinite", bc=("periodic", "periodic"))
    #

    #arr = np.array([[1+1j, 1-1j], [1-1j, 1-1j]])
    #print(det(arr))
    #exit(0)

    # C_magnetized = np.loadtxt("debug_magnetized_iMPS/C_Lx_80_m_0.0833.txt", dtype=np.complex128)
    # C_unmagnetized = np.loadtxt("debug_magnetized_iMPS/C_Lx_80_m_0.0.txt", dtype=np.complex128)
    # fig, ax = plt.subplots(figsize=(5,6))
    # # ImshowMatrix(ax, fig, np.array([0.0,1.0]), np.array([0.0,1.0]), np.abs(C), xlabel="X", ylabel="Y")
    # middle_site = C_magnetized.shape[0]//2
    # ax.plot(C_magnetized[middle_site, (middle_site)::2], "bo", markersize=2, label="with magz")
    # ax.plot(C_unmagnetized[middle_site, (middle_site)::2], "ro", markersize=2, label="without magz")
    # ax.legend()
    # plt.show()


    # calculateOverlapsFastLocal(6, 6, 2, 0.056)

    #ComputeCorrelationsFromMPSFile(results_dir, 6, 6, ("open", "periodic"), "finite", geometry="YC",
    #                               psi_dir="LocalGutzwillerResults/Dirac_finite_Lx_6_Ly_6_chi_1000_flux_0.0_YC_gsindex_0_magz_6_monQ_8/",
    #                               psi_fname="psi_gutzwiller.pkl", transverse_correlations=True)
    #plt.show()

    #plotMonopoleOrderParameter()
    #plt.show()

    #Lx, Ly = 6, 6
    # magz = 0.111
    # for Q in [0,2]:
    #     dir = monopole_dir + f"/Dirac_finite_Lx_{Lx}_Ly_{Ly}_chi_2000_flux_0.0_YC_gsindex_0_magz_{magz}_monQ_{Q}/"
    #bc = ("open", "periodic")
    #site = SpinHalfSite('Sz')
    #lat =  BuildTriangularLattice(Lx, Ly, site, "finite", bc=bc)
    #     with open(dir + "psi_gutzwiller.pkl", 'rb') as f:
    #         psi = pickle.load(f)
    #_, fig, ax = plot_scalar_spin_chirality(psi3, lat)
    #fig.savefig(meetings_dir + f"20_6_2026/chirality_magz_{0.056}_J2_0.1_dmrg.png", bbox_inches='tight')
    #plt.show()

    #dir = results_dir + "LocalGutzwillerResults/Dirac_finite_Lx_6_Ly_6_chi_1000_flux_0. 0_YC_gsindex_0_magz_6_monQ_6/"
    #with open(dir + "psi_gutzwiller.pkl", 'rb') as f:
    #  psi = pickle.load(f)

    #calculateGutzwillerEnergyTriangularJ1J2("LocalGutzwillerResults/", 2, 8, 2500, 0.0,
    #                                        "infinite", 0.125, 1.0, ("periodic", "periodic"), "YC",
    #                                        0)

    # spin_corr_x1 = np.loadtxt(psi1_dir + "spin_corr_x.csv")
    # spin_corr_x2 = np.loadtxt(psi2_dir + "spin_corr_x.csv")
    # plt.imshow(spin_corr_x1 - spin_corr_x2)
    # plt.show()
    #
    # psi_fname = "psi_gutzwiller.pkl"
    # with open(psi1_dir + psi_fname, 'rb') as f:
    #     psi1 = pickle.load(f)
    # with open(psi2_dir + psi_fname, 'rb') as f:
    #     psi2 = pickle.load(f)
    # print(psi1.overlap(psi2))
