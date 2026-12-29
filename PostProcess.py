import os
import re
from pathlib import Path

import numpy as np

from iMPSBlocks import InjectiveMPS, InseparableBlocks, NumberOfUnitEigenvalues, SeparateBlocks
from ResultsIO import FindPkl, FindPsi, LoadLattice, LoadPath, LoadPsi, LATTICE_FILE, MPS_LATTICE_FILE


ENTANGLEMENT_ENTROPY = "entanglement_entropy"
SPECIAL_POINTS_STRUCTURE_FACTOR = "special_points_structure_factor"
MAGZ = "magz"
SPIN_COMPONENTS_STRUCTURE_FACTOR = "spin_components_structure_factor"
DIMER_CORRELATIONS = "dimer_correlations"
JIANG_ANALYSIS = "jiang_analysis"
JIANG_ANALYSIS_SHORT = "jiang_analysis_short"  # jiang_analysis without the costly correlation row (and sign structure factor)
KAGOME_GUTZWILLER_ENERGY = "kagome_gutzwiller_energy"
TRIANGULAR_GUTZWILLER_ENERGY = "triangular_gutzwiller_energy"
TRANSFER_MATRIX_SPECTRUM = "transfer_matrix_spectrum"  # of an iMPS, the input of CorrelationLengthExtrapolation
CHIRALITY = "chirality"  # of an iMPS: <S_i . (S_j x S_k)> of the triangles, in each of its blocks (copies / states)
SITE_ENERGIES = "site_energies"  # of the DMRG ground states (the Gutzwiller states: the *_gutzwiller_energy types)
VIRTUAL_PARITY_DIR_NAMES = "virtual_parity_dir_names"  # results_dir is the parent dir of the cases
DEFAULT_TAGS_DIR_NAMES = "default_tags_dir_names"  # results_dir is the parent dir of the cases
SUPPORTED_POST_PROCESS_TYPES = {ENTANGLEMENT_ENTROPY, SPECIAL_POINTS_STRUCTURE_FACTOR, MAGZ,
                                SPIN_COMPONENTS_STRUCTURE_FACTOR, DIMER_CORRELATIONS, JIANG_ANALYSIS,
                                JIANG_ANALYSIS_SHORT, KAGOME_GUTZWILLER_ENERGY, TRIANGULAR_GUTZWILLER_ENERGY, SITE_ENERGIES,
                                TRANSFER_MATRIX_SPECTRUM, CHIRALITY, VIRTUAL_PARITY_DIR_NAMES, DEFAULT_TAGS_DIR_NAMES}
# spin_correlations_Lx_<Lx>: the correlation output of the DMRG / Gutzwiller run (Main.J1J2CorrelationsOutput) of an
# iMPS on a window of Lx columns, in the subdir spin_correlations_Lx_<Lx> of the case dir (CalculateSpinCorrelationsLx)
SPIN_CORRELATIONS_LX = "spin_correlations_Lx"
SPIN_CORRELATIONS_LX_TYPE = re.compile(rf"{SPIN_CORRELATIONS_LX}_(\d+)")
# chirality_correlations_Lx_<Lx>: likewise the correlations of the scalar chirality, also of the Lx central columns of a
# finite MPS (CalculateChiralityCorrelations)
CHIRALITY_CORRELATIONS_LX = "chirality_correlations_Lx"
CHIRALITY_CORRELATIONS_LX_TYPE = re.compile(rf"{CHIRALITY_CORRELATIONS_LX}_(\d+)")
# run once on the parent dir of the cases (one condor job), not per case
PARENT_DIR_POST_PROCESS_TYPES = {VIRTUAL_PARITY_DIR_NAMES, DEFAULT_TAGS_DIR_NAMES}

# per-case output files, which CollectPostProcessResults gathers
EE_FILE = "EE_central_bond.txt"
SPECIAL_POINTS_FILE = "special_points_structure_factor_postprocess.csv"  # not ...structure_factor.csv: the DMRG run writes that
SPIN_COMPONENTS_FILE = "spin_components_structure_factor.csv"
DIMER_CORR_FILE = "dimer_corr_x.csv"
JIANG_ENERGIES_FILE = "energies_vs_J2.txt"  # JiangAnalysis.ENERGIES_FILE (not imported: JiangAnalysis imports Main)
KAGOME_ENERGIES_FILE = "kagome_energies_vs_J2.txt"
# not KAGOME_ENERGIES_FILE: in the parent dir, it would be collected as a case
KAGOME_ENERGIES_COLLECTED_FILE = "kagome_energies_vs_J2_collected.txt"
TRIANGULAR_ENERGIES_FILE = "triangular_energies_vs_J2.txt"
# not TRIANGULAR_ENERGIES_FILE: in the parent dir, it would be collected as a case
TRIANGULAR_ENERGIES_COLLECTED_FILE = "triangular_energies_vs_J2_collected.txt"
# the per-site energies of the Kagome / triangular Gutzwiller energy post-processes, see _site_energies_file
KAGOME_SITE_ENERGIES_FILE = "kagome_site_energies.txt"
TRIANGULAR_SITE_ENERGIES_FILE = "triangular_site_energies.txt"
# the site_energies post-process of a DMRG ground state
DMRG_SITE_ENERGIES_FILE = "site_energies.txt"
DMRG_BULK_ENERGY_FILE = "bulk_energy.txt"
# not DMRG_BULK_ENERGY_FILE: in the parent dir, it would be collected as a case
DMRG_BULK_ENERGY_COLLECTED_FILE = "bulk_energy_collected.txt"
# the transfer_matrix_spectrum post-process of an iMPS: a row per eigenvalue (TransferMatrixSpectrum)
TRANSFER_MATRIX_FILE = "transfer_matrix_spectrum.csv"
TRANSFER_MATRIX_COLLECTED_FILE = "transfer_matrix_spectrum_collected.csv"
TRANSFER_MATRIX_COLUMNS = ("chi", "S", "E", "two_Sz", "j", "abs_lambda", "phase", "inverse_xi", "ring_K", "ring_K_quality")
_TM_CHI, _TM_S, _TM_E, _TM_TWO_SZ, _, _, _TM_PHASE, _TM_EPS, _TM_K, _ = range(len(TRANSFER_MATRIX_COLUMNS))
TRANSFER_MATRIX_TWO_SZ = (0, 2)  # 2 Sz = 0: all multiplets (singlets, triplets...), 2 Sz = 2: without the singlets
TRANSFER_MATRIX_N_EIGS = 12  # per sector
TRANSFER_MATRIX_MIN_RING_OVERLAP = 0.9  # of |<psi|T_y|psi>| per unit cell, for the ring momenta
# eps_1 ... eps_(n-1) are near degenerate if eps_n - eps_1 is less than this fraction of eps_(n+1) - eps_1
TRANSFER_MATRIX_DEGENERACY_RATIO = 0.15
# relative difference of the inverse correlation lengths of the 2 Sz = 0 and 2 members of a multiplet: below 2e-4 in the YC6
# runs of chi 4000 to 8000, where the closest singlet and triplet differ by 4e-3
TRANSFER_MATRIX_MULTIPLET_TOL = 1e-3
# CorrelationLengthExtrapolation: a row per sector, momentum and n; eps_inf_*_95 is the half width of the 95% confidence
# interval, b the exponent of the power law fit; S = 0 if only the singlets of 2 Sz = 0 are used, otherwise nan
CORRELATION_LENGTH_COLUMNS = ("two_Sz", "S", "phase", "ring_K", "n", "n_points", "xi_largest_chi", "eps_inf_linear",
                              "eps_inf_linear_95", "eps_inf_power", "eps_inf_power_95", "b")
# the chirality post-process of an iMPS: a row per block (CalculateChirality), and a row per block and triangle
CHIRALITY_FILE = "chirality.txt"
CHIRALITY_COLLECTED_FILE = "chirality_collected.txt"
CHIRALITY_MAP_FILE = "chirality_map.csv"
CHIRALITY_COLUMNS = ("block", "weight", "chi", "S", "conj_overlap", "chirality_up", "chirality_down", "chirality_spread")
CHIRALITY_MAP_COLUMNS = ("block", "is_up", "center_x", "center_y", "i", "j", "k", "chirality")
# the J2 values of the Kagome / triangular Gutzwiller energies, as the parameter file of the overlaps runs
J2_FILE = "J2.txt"
# the triangular Gutzwiller case dir names (Main.GutzwillerCaseDirName): bc_MPS, Ly, geometry, helical Ly (YC<Ly>-1).
# The gsindex tag is optional: the default 0 is left out since it was dropped from the names (Main.GsIndexDirTag)
TRIANGULAR_GUTZWILLER_CASE_NAME = re.compile(r"(?:(?:Dirac|Z2|Z2piA|Z2piB|CSL)_)?(finite|infinite)_Lx_\d+_Ly_(\d+)_chi_\d+_"
                                             r"flux_[-+0-9.e]+_(YC|XC|YC(\d+)-1)(?:_gsindex_\d+)?(?:_|$)")
KAGOME_GUTZWILLER_CASE_NAME = re.compile(r"Kagome_(finite|infinite)_Lx_\d+_Ly_(\d+)_chi_\d+_flux_[-+0-9.e]+"
                                         r"(?:_gsindex_\d+)?(?:_|$)")


def IsSupportedPostProcessType(post_process_type):
    """post_process_type is one of SUPPORTED_POST_PROCESS_TYPES, spin_correlations_Lx_<Lx> or chirality_correlations_Lx_<Lx>."""
    return (post_process_type in SUPPORTED_POST_PROCESS_TYPES
            or SPIN_CORRELATIONS_LX_TYPE.fullmatch(post_process_type) is not None
            or CHIRALITY_CORRELATIONS_LX_TYPE.fullmatch(post_process_type) is not None)


def _normalize_results_dir(results_dir):
    return Path(results_dir).expanduser()


def _with_trailing_slash(results_dir):
    return str(results_dir).replace("\\", "/").rstrip("/") + "/"


def _result_file_path(results_dir, filename, assert_exist=True):
    """filename in results_dir (the pickles are loaded with ResultsIO, which also looks in pklFiles_<case>)."""
    path = _normalize_results_dir(results_dir) / filename
    if assert_exist:
        assert path.exists(), f"file path {str(path)} does not exist"
    return path


def _load_last_energy(results_dir):
    energies_file_path = _result_file_path(results_dir, "Energies.txt", assert_exist=False)
    if not energies_file_path.exists():
        return np.nan
    return np.atleast_1d(np.loadtxt(energies_file_path, dtype=np.float64))[-1]


def CalculateCentralBondEntanglementEntropy(results_dir, psi_filename="psi_gs.pkl"):
    """Saves results_dir/EE_central_bond.txt: bond, bond_dimension, entanglement_entropy, energy."""
    print(results_dir)
    psi = LoadPsi(results_dir, psi_filename)

    E_gs = _load_last_energy(results_dir)
    # tenpy bond b (entanglement_entropy(bonds=[b]), chi[b]) is between sites b - 1 and b. For a finite MPS with its
    # lattice the central bond is the cut between the columns Lx // 2 - 1 and Lx // 2 (also with removed sites, see
    # Main.ParseRemovedSites); before, it was psi.L // 2 - 1, one site inside the column left of that cut
    central_bond = psi.L // 2 - 1
    if psi.finite and FindPkl(results_dir, LATTICE_FILE):
        from WaveFunctionProperties import HasRemovedSites, CentralColumnCutBond
        lattice = LoadLattice(results_dir)
        if lattice.N_sites == psi.L:
            central_bond = CentralColumnCutBond(lattice)
        else:
            assert not HasRemovedSites(lattice), f"lattice.pkl has {lattice.N_sites} sites, the MPS {psi.L}"
    entanglement_entropy = psi.entanglement_entropy(bonds=[central_bond])[0]
    bond_dimension = psi.chi[central_bond]
    print(f"central bond: {central_bond}")
    print(f"entanglement entropy: {entanglement_entropy}")
    np.savetxt(_result_file_path(results_dir, EE_FILE, assert_exist=False),
               np.array([[central_bond, bond_dimension, entanglement_entropy, E_gs]]),
               header="bond bond_dimension entanglement_entropy energy")

    if psi.finite:
        PlotEntanglementProfileAndFitCentralCharge(psi, results_dir)


def PlotEntanglementProfileAndFitCentralCharge(psi, results_dir):
    """
    Quick and dirty: plots S(bond) of a finite MPS and fits the open BC CFT form
    S = (c/6) ln[(2L/pi) sin(pi x/L)] + const on the bonds between columns (x in columns, L = number of columns),
    in the central half of the columns, with separate constants for even and odd x (open BC alternation, which
    decays into the bulk; the central half suppresses its residual bias). Saves EE_profile.png and EE_profile.txt.
    """
    import matplotlib.pyplot as plt
    assert(psi.finite)
    S = np.asarray(psi.entanglement_entropy())  # bond i is between sites i and i + 1
    bonds = np.arange(len(S))
    lattice = LoadLattice(results_dir) if FindPkl(results_dir, LATTICE_FILE) else None
    from WaveFunctionProperties import HasRemovedSites, ColumnCutBonds
    if lattice is not None and HasRemovedSites(lattice):  # columns of different lengths
        assert lattice.N_sites == psi.L, f"lattice.pkl has {lattice.N_sites} sites, the MPS {psi.L}"
        column_bonds = ColumnCutBonds(lattice)  # bond after the last site of each column
        n_columns = len(column_bonds) + 1
        sites_per_column = None  # columns of different lengths (in the header of EE_profile.txt)
    else:
        sites_per_column = lattice.N_sites_per_ring if lattice is not None else 1
        n_columns = psi.L // sites_per_column
        column_bonds = np.arange(1, n_columns) * sites_per_column - 1  # bond after the last site of each column
    x = np.arange(1, n_columns)  # the number of columns left of each column bond
    chord = np.log((2 * n_columns / np.pi) * np.sin(np.pi * x / n_columns))
    fit = (x >= n_columns / 4) & (x <= 3 * n_columns / 4)
    if np.count_nonzero(fit) % 2:  # equally many even and odd x, an unbalanced window biases c by a few percent
        fit[np.flatnonzero(fit)[-1]] = False
    # open BC give an even/odd (in x) alternation of S: shared slope, separate constants for the two parities
    odd = (x % 2).astype(float)
    design = np.column_stack([chord, 1 - odd, odd])
    (slope, intercept_even, intercept_odd), *_ = np.linalg.lstsq(design[fit], S[column_bonds][fit], rcond=None)
    intercept = intercept_even + (intercept_odd - intercept_even) * odd  # per column bond
    c = 6 * slope
    print(f"CFT fit on {np.count_nonzero(fit)} column bonds: c = {c:.3f}, const (even, odd x) = "
          f"({intercept_even:.3f}, {intercept_odd:.3f})")

    fig, (ax_bond, ax_chord) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax_bond.plot(bonds, S, ".-", color="gray", lw=0.8, label="all bonds")
    ax_bond.plot(column_bonds, S[column_bonds], "o", color="C0", label="column bonds")
    S_fit = slope * chord + intercept
    for parity in (0, 1):
        branch = fit & (x % 2 == parity)
        label = f"fit, c = {c:.2f}" if parity == 0 else None
        ax_bond.plot(column_bonds[branch], S_fit[branch], "-", color="C3", label=label)
        ax_chord.plot(chord[branch], S_fit[branch], "-", color="C3", label=label)
    ax_bond.set_xlabel("bond index")
    ax_bond.set_ylabel("S")
    ax_bond.legend()
    ax_chord.plot(chord, S[column_bonds], "o", color="C0")
    ax_chord.set_xlabel(r"$\ln[(2L/\pi)\sin(\pi x/L)]$")
    ax_chord.set_ylabel("S")
    ax_chord.legend()
    fig.tight_layout()
    fig.savefig(_result_file_path(results_dir, "EE_profile.png", assert_exist=False), bbox_inches="tight")
    plt.close(fig)
    np.savetxt(_result_file_path(results_dir, "EE_profile.txt", assert_exist=False), np.column_stack([bonds, S]),
               header=f"bond entanglement_entropy; column bond CFT fit: c={c} const_even={intercept_even} "
                      f"const_odd={intercept_odd} sites_per_column={sites_per_column}")
    return c


def CalculatMagz(results_dir, psi_filename="psi_gs.pkl"):
    print(results_dir)
    psi = LoadPsi(results_dir, psi_filename)
    sz_exp = psi.expectation_value('Sz')
    np.savetxt(str(results_dir) + "sz_exp.txt", sz_exp)


def CalculateSpecialPointsStructureFactor(results_dir):
    """Saves results_dir/special_points_structure_factor_postprocess.csv (the DMRG run owns ...structure_factor.csv): kx ky structure_factor per special BZ point."""
    from Main import getTriangularLatticeSpecielBzPoints
    from WaveFunctionProperties import structure_factor

    special_bz_points = getTriangularLatticeSpecielBzPoints()
    point_names = list(special_bz_points.keys())

    print(results_dir)
    spin_corr_x = np.loadtxt(_result_file_path(results_dir, "spin_corr_x.csv"), dtype=np.complex128)
    lattice = LoadLattice(results_dir)

    special_points_structure_factor = np.zeros((len(point_names), 3))
    for ind_point, point_name in enumerate(point_names):
        k = special_bz_points[point_name]
        sf_at_special_point = structure_factor(spin_corr_x, lattice, k)
        special_points_structure_factor[ind_point, 0:2] = k
        special_points_structure_factor[ind_point, 2] = sf_at_special_point
        print(f"{point_name}: {sf_at_special_point}")

    np.savetxt(
        _result_file_path(results_dir, SPECIAL_POINTS_FILE, assert_exist=False),
        special_points_structure_factor,
        header=f"kx ky structure_factor; point_names={','.join(point_names)}",
    )


def CalculateSpinComponentsStructureFactor(results_dir, psi_filename="psi_gs.pkl", i0=None,
                                           save_full_grid=True, n1=None, n2=None):
    """
    Calculate the transverse (<SxSx>) and longitudinal (<SzSz>) spin correlations of results_dir and their structure
    factors (see WaveFunctionProperties.SpinComponentsOutput) and save them in results_dir.
    """
    from Main import getTriangularLatticeSpecielBzPoints
    from WaveFunctionProperties import SpinComponentsOutput, SaveSpinComponentsOutput

    print(results_dir)
    psi = LoadPsi(results_dir, psi_filename)
    lattice = LoadLattice(results_dir)

    # default k-grid resolution: the same as the DMRG run (Main.TriangularJ1J2DMRG)
    n1 = 2 * lattice.Ls[0] if n1 is None else n1
    n2 = 2 * lattice.Ls[1] if n2 is None else n2
    output = SpinComponentsOutput(psi, lattice, getTriangularLatticeSpecielBzPoints(), i0=i0, save_full_grid=save_full_grid,
                                  n1=n1, n2=n2)
    for point_name, row in zip(output["point_names"], output["special_points"]):
        print(f"{point_name}: total={row[2]}, xx={row[3]}, zz={row[4]}")
    SaveSpinComponentsOutput(results_dir, output)


def CalculateDimerCorrelations(results_dir, psi_filename="psi_gs.pkl"):
    """Saves results_dir/dimer_corr_x.csv: the <D_i D_j> matrix (see WaveFunctionProperties.CalculateDimerDimerCorrelations)."""
    from WaveFunctionProperties import CalculateDimerDimerCorrelations

    print(results_dir)
    psi = LoadPsi(results_dir, psi_filename)
    lattice = LoadLattice(results_dir)

    dimer_corr = CalculateDimerDimerCorrelations(psi, lattice)
    np.savetxt(_result_file_path(results_dir, DIMER_CORR_FILE, assert_exist=False), dimer_corr)


def CalculateJiangAnalysis(results_dir, psi_filename=None, n_columns=None, correlation_row=True):
    """
    The per-case analysis of Jiang et al., PRL 137, 056703 (2026) of results_dir (JiangAnalysis.AnalyzeCaseAsJiang):
    the nearest neighbor correlations (if the spin_components_structure_factor post-process ran), the J1-J2 energies
    vs J2 (energies_vs_J2.txt), the Schmidt spectrum and, last, the correlations with a reference site on n_columns
    columns (default 4 Ly) and their sign Fourier transform. With correlation_row=False (the jiang_analysis_short
    post-process) the last, costly part is skipped. psi_filename defaults to the DMRG or Gutzwiller MPS
    (ResultsIO.FindPsi).
    """
    from JiangAnalysis import AnalyzeCaseAsJiang

    print(results_dir)
    psi = LoadPsi(results_dir, psi_filename)
    AnalyzeCaseAsJiang(psi, results_dir, n_columns=n_columns, correlation_row=correlation_row)


def _find_J2_file(results_dir, J2_file=J2_FILE):
    """J2_file as given if it exists, else J2_file's name in results_dir, its parent dir (the dir of the cases) or
    the working directory, the first that exists."""
    J2_file = Path(J2_file)
    candidates = [J2_file] if J2_file.is_absolute() or J2_file.parent != Path(".") else []
    results_dir = _normalize_results_dir(results_dir)
    candidates += [results_dir / J2_file.name, results_dir.parent / J2_file.name, Path.cwd() / J2_file.name]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"{J2_file} not found, looked in {[str(c) for c in candidates]}")


def _legacy_kagome_mps_lattice(psi, results_dir):
    """
    The lattice of the MPS psi of a Kagome Gutzwiller run from before the runs saved ResultsIO.MPS_LATTICE_FILE. All such
    runs are of tenpy's Kagome lattice (BuildKagomeLattice, Gutzwiller.KagomeGutzwillerSpec) with the bc of
    Main.KagomeCylinderBC; Ly is read from the case dir name, Lx off the MPS length (Main.LatticeOfMPSByRings). The
    name must have exactly the prefix of Main.KagomeGutzwillerCaseDirName of these runs, so that a run of another
    geometry (whose name would carry it) fails here rather than being evaluated on the wrong lattice.
    """
    from tenpy.networks.site import SpinHalfSite
    from Main import BuildKagomeLattice, KagomeCylinderBC, LatticeOfMPSByRings

    name = _normalize_results_dir(results_dir).name
    match = KAGOME_GUTZWILLER_CASE_NAME.match(name)
    assert match is not None, (f"{name} is not a Kagome Gutzwiller case dir name of the runs without a saved MPS "
                               f"lattice (Main.KagomeGutzwillerCaseDirName)")
    bc_MPS, Ly = match.group(1), int(match.group(2))
    assert psi.bc == bc_MPS, f"MPS bc {psi.bc} != bc_MPS {bc_MPS} of the case dir name"
    site = SpinHalfSite(conserve="Sz")
    return LatticeOfMPSByRings(psi, lambda Lx: BuildKagomeLattice(Lx, Ly, site, bc_MPS, bc=KagomeCylinderBC(bc_MPS)),
                               Ly)


def _legacy_triangular_mps_lattice(psi, results_dir):
    """
    The lattice of the MPS psi of a triangular Gutzwiller run from before the runs saved ResultsIO.MPS_LATTICE_FILE:
    Main.BuildTriangularLattice (as Gutzwiller.TriangularGutzwillerSpec.spin_lattice) with the bc of
    Gutzwiller.TriangularCylinderBC. bc_MPS, Ly and the geometry (YC, XC or the helical YC<Ly>-1) are read from the case
    dir name (Main.GutzwillerCaseDirName), Lx off the MPS length (Main.LatticeOfMPSByRings). A dir name of another
    format (e.g. a Kagome run) fails here rather than being evaluated on the wrong lattice.
    """
    from tenpy.networks.site import SpinHalfSite
    from Main import BuildTriangularLattice, LatticeOfMPSByRings
    from Gutzwiller import TriangularCylinderBC

    name = _normalize_results_dir(results_dir).name
    match = TRIANGULAR_GUTZWILLER_CASE_NAME.match(name)
    assert match is not None, (f"{name} is not a triangular Gutzwiller case dir name of the runs without a saved MPS "
                               f"lattice (Main.GutzwillerCaseDirName)")
    bc_MPS, Ly, geometry, helical_Ly = match.group(1), int(match.group(2)), match.group(3), match.group(4)
    helical = helical_Ly is not None
    if helical:
        assert int(helical_Ly) == Ly, f"helical geometry {geometry} of a Ly = {Ly} case dir name"
        geometry = "YC"
    assert psi.bc == bc_MPS, f"MPS bc {psi.bc} != bc_MPS {bc_MPS} of the case dir name"
    site = SpinHalfSite(conserve="Sz")
    bc = TriangularCylinderBC(bc_MPS, geometry, helical)
    return LatticeOfMPSByRings(psi, lambda Lx: BuildTriangularLattice(Lx, Ly, site, bc_MPS, bc=bc, geometry=geometry),
                               Ly)


def _site_energies_file(energies_file):
    """The per-site energies file saved next to the energies (vs J2) file energies_file."""
    return {KAGOME_ENERGIES_FILE: KAGOME_SITE_ENERGIES_FILE,
            TRIANGULAR_ENERGIES_FILE: TRIANGULAR_SITE_ENERGIES_FILE}[energies_file]


def _CalculateGutzwillerEnergy(results_dir, legacy_mps_lattice, energies_file, J2_file, Delz, psi_filename):
    """
    Energies per site of the Gutzwiller state of results_dir w.r.t. the J1J2 model on its lattice
    (Main.calculateGutzwillerEnergiesJ1J2), for the J2 values of J2_file (see _find_J2_file). The lattice is the one
    the run saved (ResultsIO.MPS_LATTICE_FILE), or for older runs legacy_mps_lattice(psi, results_dir). Saves
    results_dir/energies_file: J2, energy per site, bulk energy per site; and results_dir/<site energies file>
    (_site_energies_file): the energy of each site (Main.calculateSiteEnergiesJ1J2, half of each bond on it) as
    E_J1 + J2 E_J2. The bulk energy per site is their mean over WaveFunctionProperties.BulkSites (the central columns
    of a finite MPS, all sites of an infinite one).
    """
    from Main import calculateGutzwillerEnergiesJ1J2, calculateSiteEnergiesJ1J2
    from WaveFunctionProperties import BulkSites

    print(results_dir)
    J2_path = _find_J2_file(results_dir, J2_file)
    J2s = np.atleast_1d(np.loadtxt(J2_path, dtype=np.float64))
    print(f"J2 values from {J2_path}: {J2s}")
    psi = LoadPsi(results_dir, psi_filename)
    if FindPkl(results_dir, MPS_LATTICE_FILE) is not None:
        lat = LoadLattice(results_dir, MPS_LATTICE_FILE)
    else:
        print(f"no {MPS_LATTICE_FILE}, rebuilding the lattice of the MPS from the case dir name")
        lat = legacy_mps_lattice(psi, results_dir)

    energies = np.real(calculateGutzwillerEnergiesJ1J2(psi, lat, J2s, Delz))

    E_J1, E_J2 = calculateSiteEnergiesJ1J2(psi, lat, Delz)
    site_energies = E_J1[np.newaxis, :] + J2s[:, np.newaxis] * E_J2[np.newaxis, :]  # [J2, site]
    sum_rule = site_energies.sum(axis=1) / lat.N_sites if psi.finite else site_energies.mean(axis=1)
    if not np.allclose(sum_rule, energies, rtol=1e-8, atol=1e-8):
        print(f"WARNING: the site energies give energies per site {sum_rule}, the MPO {energies}")
    bulk = BulkSites(lat)
    bulk_energies = site_energies[:, bulk].mean(axis=1)
    for J2, E_bulk in zip(J2s, bulk_energies):
        print(f"J2={J2}: bulk E={E_bulk} (mean over {len(bulk)} sites)")

    np.savetxt(_result_file_path(results_dir, energies_file, assert_exist=False),
               np.column_stack([J2s, energies, bulk_energies]),
               header=f"J2 energy_per_site bulk_energy_per_site; Delz={Delz}; bulk sites: {bulk.tolist()}")
    _save_site_energies(_result_file_path(results_dir, _site_energies_file(energies_file), assert_exist=False), lat,
                        [E_J1, E_J2], "E_J1 E_J2", f"E_i(J2) = E_J1 + J2 E_J2, J1 = 1; Delz={Delz}")
    return J2s, energies, bulk_energies


def _save_site_energies(path, lat, columns, column_names, comment):
    """Saves per-site columns (arrays over the MPS sites of lat) after mps_index and the lattice index (x, y, u)."""
    lat_idx = np.array([lat.mps2lat_idx(i) for i in range(lat.N_sites)])
    np.savetxt(path, np.column_stack([np.arange(lat.N_sites), lat_idx, *columns]),
               header=f"mps_index lattice_index ({lat_idx.shape[1]} columns) {column_names}; {comment}")


def _dmrg_case_parameters(results_dir):
    """J2 and Delz of a J1J2 DMRG case dir, from its name (Main.J1J2ParamsDirName: ..._J2_<J2>[_Delz_<Delz>]...;
    Delz by Main.DelzFromDirName)."""
    from Main import DelzFromDirName

    name = _normalize_results_dir(results_dir).name
    J2 = re.search(r"_J2_([^_]+)", name)
    assert J2 is not None, f"no J2 in the DMRG case dir name {name} (Main.J1J2ParamsDirName)"
    Delz = DelzFromDirName(name)
    assert Delz is not None, f"no single Delz in the case dir name {name}"
    return float(J2.group(1)), Delz


def _dmrg_mps_lattice(psi, results_dir):
    """
    The lattice of the MPS psi of a J1J2 DMRG case dir. lattice.pkl is the lattice of the saved correlations: that of
    the MPS for a finite run, a longer one (Main.LxInfiniteMPSCorrelations) for an infinite run, whose MPS lattice is
    rebuilt as its first columns (Main.LatticeOfMPSByRings): the triangular one by JiangAnalysis._ColumnsLattice
    (geometry, helical shift, bc), the Kagome one by Main.BuildKagomeLattice; the site positions are checked.
    """
    from tenpy.models.lattice import Kagome
    from tenpy.networks.site import SpinHalfSite
    from Main import BuildKagomeLattice, LatticeOfMPSByRings

    lat_pkl = LoadLattice(results_dir)
    assert lat_pkl.bc_MPS == psi.bc, f"lattice.pkl bc_MPS {lat_pkl.bc_MPS} != MPS bc {psi.bc}"
    if lat_pkl.N_sites == psi.L:
        return lat_pkl
    assert psi.bc == "infinite", f"lattice.pkl has {lat_pkl.N_sites} sites, the finite MPS {psi.L}"
    site = SpinHalfSite(conserve=psi.sites[0].conserve)
    Ly = lat_pkl.Ls[1]
    if isinstance(lat_pkl, Kagome):
        bc = tuple("open" if is_open else "periodic" for is_open in lat_pkl.bc)
        lat = LatticeOfMPSByRings(psi, lambda Lx: BuildKagomeLattice(Lx, Ly, site, "infinite", bc=bc), Ly)
        assert np.allclose([lat.position(lat.mps2lat_idx(i)) for i in range(lat.N_sites)],
                           [lat_pkl.position(lat_pkl.mps2lat_idx(i)) for i in range(lat.N_sites)]), \
            "the rebuilt Kagome lattice doesn't match lattice.pkl"
        return lat
    from JiangAnalysis import _ColumnsLattice  # checks the positions
    return LatticeOfMPSByRings(psi, lambda Lx: _ColumnsLattice(lat_pkl, Lx, site), Ly)


def _mps_lattice(psi, results_dir):
    """The lattice of the MPS psi of a DMRG or Gutzwiller case dir: its MPS_LATTICE_FILE (saved by the Gutzwiller runs)
    if there is one, else rebuilt from lattice.pkl (_dmrg_mps_lattice)."""
    if FindPkl(results_dir, MPS_LATTICE_FILE) is not None:
        lat = LoadLattice(results_dir, MPS_LATTICE_FILE)
        assert lat.N_sites == psi.L, f"{MPS_LATTICE_FILE} has {lat.N_sites} sites, the MPS {psi.L}"
        return lat
    return _dmrg_mps_lattice(psi, results_dir)


def CalculateSpinCorrelationsLx(results_dir, Lx, psi_filename=None):
    """
    The spin correlation output of the DMRG / Gutzwiller runs (Main.J1J2CorrelationsOutput: spin_corr_x.csv and its
    components, the structure factors, special points, vs distance, lattice.pkl and the figures, the structure factor
    drawn as Voronoi cells) of the iMPS of results_dir on a window of Lx columns, Lx a multiple of the columns of the
    iMPS unit cell, saved in results_dir/spin_correlations_Lx_<Lx>/. The correlations use the translation invariance
    of the iMPS by its unit cell (WaveFunctionProperties.CalculateInfiniteMPSSpinCorrelationComponents). psi_filename
    defaults to the DMRG or Gutzwiller MPS (ResultsIO.FindPsi).
    """
    import matplotlib.pyplot as plt
    from tenpy.models.lattice import Kagome
    from tenpy.networks.site import SpinHalfSite
    from Main import BuildKagomeLattice, J1J2CorrelationsOutput, KagomeDMRGSpec, PlotLattice, TriangularDMRGSpec
    from JiangAnalysis import _ColumnsLattice, _LatticeGeometry
    from WaveFunctionProperties import CalculateInfiniteMPSSpinCorrelationComponents

    print(results_dir)
    psi = LoadPsi(results_dir, psi_filename)
    assert psi.bc == "infinite", f"spin correlations on Lx columns are for an iMPS, {results_dir} has a finite MPS"
    mps_lat = _mps_lattice(psi, results_dir)
    Lx_unitcell, Ly = mps_lat.Ls
    assert Lx % Lx_unitcell == 0, f"Lx = {Lx} is not a multiple of the {Lx_unitcell} columns of the iMPS unit cell"

    lat_pkl = LoadLattice(results_dir)
    site = SpinHalfSite(conserve=psi.sites[0].conserve)
    if isinstance(lat_pkl, Kagome):
        bc = tuple("open" if is_open else "periodic" for is_open in lat_pkl.bc)
        lat_corr = BuildKagomeLattice(Lx, Ly, site, "infinite", bc=bc)
        spec = KagomeDMRGSpec()
    else:
        lat_corr = _ColumnsLattice(lat_pkl, Lx, site)  # checks the positions against lattice.pkl
        spec = TriangularDMRGSpec(_LatticeGeometry(lat_pkl))
    assert np.allclose([lat_corr.position(lat_corr.mps2lat_idx(i)) for i in range(psi.L)],
                       [mps_lat.position(mps_lat.mps2lat_idx(i)) for i in range(psi.L)]), \
        "the first sites of the Lx columns lattice are not those of the MPS"
    spec.structure_factor_plot_mode = "voronoi"
    spec.structure_factor_show_kpoints = False

    out_dir = _normalize_results_dir(results_dir) / f"{SPIN_CORRELATIONS_LX}_{Lx}"
    out_dir.mkdir(exist_ok=True)
    print(f"spin correlations of the iMPS (unit cell {psi.L} sites, {Lx_unitcell} columns) on {Lx} columns "
          f"({lat_corr.N_sites} sites), saved in {out_dir}")
    corrs = CalculateInfiniteMPSSpinCorrelationComponents(psi, lat_corr.N_sites)

    fig_lat, ax_lat = plt.subplots(figsize=(6, 5))
    PlotLattice(lat_corr, ax_lat)
    J1J2CorrelationsOutput(spec, mps_lat, lat_corr, corrs, fig_lat, _with_trailing_slash(out_dir))
    plt.close("all")


# ----------------------------------------------------------------------
# Correlation length of an iMPS: transfer matrix spectrum of each run, extrapolation over the bond dimensions
# ----------------------------------------------------------------------
def _RingTranslationMatrix(psi, sites_per_ring):
    """
    The translation by one site around the ring in the virtual space of the bond between rings, for a right canonical iMPS
    whose rings are sites_per_ring consecutive sites: the dominant right eigenvector W (legs vL, vL*) of the mixed transfer
    matrix of T_y|psi> and |psi>, W W^dagger = 1 for a translation invariant state. T_y moves the content of site y to
    y + 1. Returns W and |mu|, the overlap |<psi|T_y|psi>| per unit cell: 1 for a translation invariant state.
    """
    from tenpy.linalg.sparse import FlatLinearOperator
    from TyEffective import _Cell, _random_env, right_cell

    Bs = [psi.get_B(i, form="B") for i in range(psi.L)]
    cell = _Cell(psi.L, sites_per_ring)
    labels = ["vL*", "vL"]
    operator, guess = FlatLinearOperator.from_guess_with_pipe(
        lambda E: right_cell(E, Bs, Bs, cell).itranspose(labels), _random_env(Bs[0].get_leg("vL"), labels), labels)
    mu, W = operator.eigenvectors(num_ev=1, v0=guess, which="LM")
    W = W[0].split_legs().transpose(["vL", "vL*"])
    return W / W.scale_axis(psi.get_SL(0), "vL").norm(), abs(mu[0])  # W W^dagger = 1 in the Schmidt weighted mean


def _RingMomenta(eigs, vecs, W, S, cluster_tol):
    """
    The ring momentum K of the eigenvectors vecs (legs vL, vL*) of the transfer matrix, whose correlations go as
    exp(i K y) with the distance y around the ring, and its quality: 1 for an eigenvector of the ring translation
    v -> W v W^dagger. Eigenvectors with eigenvalues closer than cluster_tol (e.g. momenta K and -K) can come out mixed:
    the translation is diagonalized in their span, and the momenta are assigned in the order of the |eigenvalue|.
    The overlaps are weighted by the Schmidt values S of the bond on both legs: a truncated state breaks the translation
    mostly in its smallest Schmidt states, which would dominate the unweighted overlaps.
    """
    import tenpy.linalg.np_conserved as npc

    K, quality = np.zeros(len(eigs)), np.zeros(len(eigs))
    W_conj = W.conj()  # legs vL*, vL
    start = 0
    while start < len(eigs):
        stop = start + 1
        while stop < len(eigs) and np.min(np.abs(eigs[start:stop] - eigs[stop])) < cluster_tol:
            stop += 1
        cluster = vecs[start:stop]
        translated = [npc.tensordot(npc.tensordot(W, v, axes=["vL*", "vL"]), W_conj, axes=["vL*", "vL"])
                      for v in cluster]
        cluster, translated = [[v.scale_axis(S, "vL").iscale_axis(S, "vL*") for v in vs] for vs in (cluster, translated)]
        gram = np.array([[npc.inner(u, v, axes="range", do_conj=True) for v in cluster] for u in cluster])
        overlaps = np.array([[npc.inner(u, v, axes="range", do_conj=True) for v in translated] for u in cluster])
        phases, C = np.linalg.eig(np.linalg.lstsq(gram, overlaps, rcond=None)[0])
        eigs_rotated = np.diag(np.linalg.lstsq(C, eigs[start:stop, None] * C, rcond=None)[0])
        order = np.argsort(-np.abs(eigs_rotated), kind="stable")
        K[start:stop] = -np.angle(phases[order])
        quality[start:stop] = np.abs(phases[order])
        start = stop
    return K, quality


def TransferMatrixSpectrum(psi, n_columns, sites_per_ring=None, two_Sz=TRANSFER_MATRIX_TWO_SZ,
                           n_eigs=TRANSFER_MATRIX_N_EIGS):
    """
    The largest eigenvalues lambda_j of the transfer matrix of the iMPS psi, whose unit cell has n_columns columns (sites
    of a chain), in the sectors two_Sz (2 Sz of the operator) without the trivial 1 of sector 0: the correlations of
    the operators of the sector are sums of lambda_j^(R / n_columns), R in columns. An array of rows
        two_Sz, j, |lambda_j|, phase, inverse correlation length, ring momentum, its quality
    phase = arg(lambda_j), the momentum along the cylinder times n_columns (mod 2 pi); inverse correlation length
    eps_j = -ln|lambda_j| / n_columns; the ring momentum and its quality of _RingMomenta, nan without sites_per_ring or if
    psi is not translation invariant around the ring. two_Sz is ignored (nan) if psi doesn't conserve Sz.
    """
    from tenpy.networks.mps import TransferMatrix

    assert psi.bc == "infinite", "the transfer matrix spectrum is that of an iMPS"
    if list(psi.chinfo.names) != ["2*Sz"]:
        assert psi.chinfo.qnumber == 0, f"the transfer matrix sectors are for 2*Sz, not {psi.chinfo.names}"
        two_Sz = (np.nan,)
    W = None
    if sites_per_ring is not None and sites_per_ring > 1:
        W, overlap = _RingTranslationMatrix(psi, sites_per_ring)
        print(f"|<psi|T_y|psi>| per unit cell: {overlap}")
        if overlap < TRANSFER_MATRIX_MIN_RING_OVERLAP:
            print("WARNING: the state is not translation invariant around the ring, no ring momenta")
            W = None

    rows = []
    for sector in two_Sz:
        T = TransferMatrix(psi, psi, charge_sector=0 if np.isnan(sector) else [int(sector)], form="B")
        has_trivial = bool(np.isnan(sector) or sector == 0)
        eigs, vecs = T.eigenvectors(min(n_eigs + has_trivial, T.flat_linop.shape[0]), which="LM")
        order = np.argsort(-np.abs(eigs), kind="stable")
        eigs, vecs = np.asarray(eigs, dtype=complex)[order], [vecs[i] for i in order]
        if has_trivial:
            if abs(eigs[0] - 1) > 1e-6:
                print(f"WARNING: the largest transfer matrix eigenvalue is {eigs[0]}, not 1: psi is not normalized")
            eigs, vecs = eigs[1:], vecs[1:]
            n_unit = NumberOfUnitEigenvalues(-np.log(np.maximum(np.abs(eigs), 1e-300)))
            if n_unit > 0:
                print(f"WARNING: psi is a direct sum of several states, {n_unit} eigenvalues {eigs[:n_unit]} are not of a "
                      f"correlation length (InjectiveMPS)")
        keep = np.abs(eigs) > 1e-12  # zero up to rounding: no correlations
        eigs, vecs = eigs[keep], [v for v, k in zip(vecs, keep) if k]
        K = quality = np.full(len(eigs), np.nan)
        if W is not None:
            K, quality = _RingMomenta(eigs, [v.split_legs() for v in vecs], W, psi.get_SL(0),
                                      cluster_tol=max(1e-8, np.sqrt(max(0.0, 1 - overlap ** 2))))
        for j, eig in enumerate(eigs):
            rows.append([sector, j + 1, abs(eig), np.angle(eig), -np.log(abs(eig)) / n_columns, K[j], quality[j]])
    return np.array(rows).reshape(-1, 7)


def CalculateTransferMatrixSpectrum(results_dir, psi_filename=None, n_eigs=TRANSFER_MATRIX_N_EIGS):
    """
    TransferMatrixSpectrum of the iMPS of the DMRG or Gutzwiller case dir results_dir, saved in
    results_dir/transfer_matrix_spectrum.csv with the bond dimension and the entanglement entropy of the cut between
    columns, and the energy, in the first columns (TRANSFER_MATRIX_COLUMNS): the input of CorrelationLengthExtrapolation.
    The ring momenta are for the YC cylinder, not helical. If the iMPS is a direct sum of several states, the spectrum, the
    bond dimension and the entropy are of one of them (InjectiveMPS), with a warning.
    """
    print(results_dir)
    psi = LoadPsi(results_dir, psi_filename)
    assert psi.bc == "infinite", f"the transfer matrix spectrum is that of an iMPS, {results_dir} has a finite MPS"
    psi = InjectiveMPS(psi)
    lat = _mps_lattice(psi, results_dir)
    sites_per_ring = lat.N_sites_per_ring
    # T_y of _RingTranslationMatrix: site y -> y + 1 of a periodic ring, in the MPS order
    is_ring = (lat.dim == 2 and len(lat.unit_cell) == 1 and not lat.bc[1] and (lat.bc_shift is None or not np.any(lat.bc_shift))
               and all(tuple(lat.mps2lat_idx(i)[:2]) == divmod(i, sites_per_ring) for i in range(lat.N_sites)))
    spectrum = TransferMatrixSpectrum(psi, lat.N_sites // sites_per_ring, sites_per_ring if is_ring else None,
                                      n_eigs=n_eigs)
    state = [psi.chi[0], psi.entanglement_entropy(bonds=[0])[0], _load_last_energy(results_dir)]
    table = np.column_stack([np.tile(state, (len(spectrum), 1)), spectrum])
    np.savetxt(_result_file_path(results_dir, TRANSFER_MATRIX_FILE, assert_exist=False), table,
               header=" ".join(TRANSFER_MATRIX_COLUMNS))
    for sector in np.unique(spectrum[:, 0]):
        rows = spectrum[np.isnan(spectrum[:, 0]) if np.isnan(sector) else spectrum[:, 0] == sector]
        print(f"chi {state[0]}, 2 Sz = {sector}: correlation length {1 / rows[0, 4]} columns, "
              f"inverse correlation lengths {rows[:, 4]}")
    return table


def CalculateChirality(results_dir, psi_filename=None):
    """
    The scalar chirality <S_i . (S_j x S_k)>, i, j, k anticlockwise, of the elementary triangles of the iMPS of the DMRG or
    Gutzwiller case dir results_dir (YC cylinder), in each block of the iMPS (iMPSBlocks.SeparateBlocks): a real iMPS has no
    chirality, but it can be the sum Psi + Psi* of two states of opposite chirality, one in each block. A state that breaks
    time reversal has a nonzero chirality in a block, opposite in its complex conjugate, and an overlap per unit cell
    with its complex conjugate below 1. Two copies of a real state have 0 and 1, up to the truncation: compare bond dimensions.
    The largest possible |chirality| of a triangle is sqrt(3) / 4 = 0.433.
    Saves in results_dir:
        chirality.txt: a row per block (CHIRALITY_COLUMNS), the largest weight first: weight, bond dimension, entanglement
            entropy, overlap per unit cell with the complex conjugate, mean chirality of the up and of the down triangles,
            and the largest difference between triangles of the same orientation;
        chirality_map.csv: a row per block and triangle of the unit cell (CHIRALITY_MAP_COLUMNS);
        chirality.png: the triangles of the first block.
    """
    import matplotlib.pyplot as plt
    from WaveFunctionProperties import compute_chirality_map, plot_chirality_map

    print(results_dir)
    psi = LoadPsi(results_dir, psi_filename)
    assert psi.bc == "infinite", f"the chirality of the blocks is that of an iMPS, {results_dir} has a finite MPS"
    lat = _mps_lattice(psi, results_dir)
    assert lat.dim == 2 and len(lat.unit_cell) == 1, "the triangles are those of the YC triangular lattice"
    try:
        blocks = SeparateBlocks(psi)
    except InseparableBlocks as error:
        print(f"WARNING: {error}: the chirality is that of the whole state, 0 if it is real")
        blocks = [(1.0, psi)]
    print(f"{len(blocks)} block(s), of a {'complex' if psi.dtype.kind == 'c' else 'real'} iMPS")
    if len(blocks) == 1 and psi.dtype.kind != "c":
        print("WARNING: real tensors that were not separated into blocks, the chirality is 0 by construction. If the "
              f"{TRANSFER_MATRIX_SPECTRUM} post-process found several blocks this says nothing about the state: run again")

    rows, map_rows = [], []
    for ind_block, (weight, block) in enumerate(blocks):
        block_conj = block.copy()
        for i in range(block.L):
            block_conj.set_B(i, block.get_B(i, form="B").unary_blockwise(np.conj), form="B")
        conj_overlap = abs(block.overlap(block_conj, understood_infinite=True))
        triangles = compute_chirality_map(block, lat)
        is_up = np.array([t["orientation"] == "up" for t in triangles])
        chirality = np.array([t["chirality"] for t in triangles])
        spread = max(np.ptp(chirality[is_up]), np.ptp(chirality[~is_up]))
        rows.append([ind_block, weight, block.chi[0], block.entanglement_entropy(bonds=[0])[0], conj_overlap,
                     np.mean(chirality[is_up]), np.mean(chirality[~is_up]), spread])
        map_rows += [[ind_block, up, *t["center"], *t["sites"], t["chirality"]] for up, t in zip(is_up, triangles)]
        print(f"block {ind_block}: weight {weight}, chi {block.chi[0]}, overlap per unit cell with the complex conjugate "
              f"{conj_overlap}, chirality {rows[-1][-3]} (up triangles), {rows[-1][-2]} (down), spread {spread}", flush=True)
        if ind_block == 0:
            fig, _ = plot_chirality_map(triangles, lattice=lat)
            fig.savefig(_result_file_path(results_dir, "chirality.png", assert_exist=False), dpi=200, bbox_inches="tight")
            plt.close(fig)
    np.savetxt(_result_file_path(results_dir, CHIRALITY_FILE, assert_exist=False), np.array(rows),
               header=" ".join(CHIRALITY_COLUMNS))
    np.savetxt(_result_file_path(results_dir, CHIRALITY_MAP_FILE, assert_exist=False), np.array(map_rows),
               header=" ".join(CHIRALITY_MAP_COLUMNS))
    return np.array(rows), np.array(map_rows)


def CalculateChiralityCorrelations(results_dir, Lx, psi_filename=None):
    """
    The correlations of the scalar chirality of the elementary triangles (ChiralityCorrelations.ChiralityCorrelations) of the
    MPS of the DMRG or Gutzwiller case dir results_dir (YC cylinder). iMPS: of the triangles of its unit cell with those of
    Lx columns, a multiple of its columns. Finite MPS: of the first two of the Lx central columns of triangles, Lx even, with
    those of all of them. A cylinder of N columns of sites has N - 1 columns of triangles: Lx < N, and better well below it,
    to stay away from the open ends. In both cases the distances are up to Lx minus the two (unit cell) columns.
    An iMPS is not separated into blocks: the correlations are the average of those of the blocks, the same for copies of a
    state. The connected part of a single state decays with the distance. If it goes
    to a constant the iMPS is a sum of states of different chirality, e.g. Psi + Psi*, a real iMPS with <chi> = 0; for a
    state of a definite chirality only the correlation itself goes to a constant, <chi>^2.
    Saves in results_dir/chirality_correlations_Lx_<Lx>/:
        chirality_correlations.csv: a row per pair of triangles (ChiralityCorrelations.PAIRS_COLUMNS);
        chirality_correlations_vs_distance.csv, .png: averages over the pairs at each distance along the cylinder, and the sum
            of the connected part up to it (ChiralityCorrelations.DISTANCE_COLUMNS).
    """
    import matplotlib.pyplot as plt
    from ChiralityCorrelations import (ChiralityCorrelations, ChiralityCorrelationsVsDistance, DISTANCE_COLUMNS,
                                       FINITE_CELL_COLUMNS, PAIRS_COLUMNS)

    print(results_dir)
    psi = LoadPsi(results_dir, psi_filename)
    lat = _mps_lattice(psi, results_dir)
    assert lat.dim == 2 and len(lat.unit_cell) == 1, "the triangles are those of the YC triangular lattice"
    if psi.bc == "infinite":
        Lx_cell, cell = lat.Ls[0], "columns of the iMPS unit cell"
    else:
        Lx_cell, cell = FINITE_CELL_COLUMNS, "columns of the reference triangles"
    assert Lx % Lx_cell == 0 and Lx > Lx_cell, f"Lx = {Lx} is not a multiple (at least twice) of the {Lx_cell} {cell}"
    triangles, chirality, correlations = ChiralityCorrelations(psi, lat, Lx // Lx_cell)
    pairs, by_distance = ChiralityCorrelationsVsDistance(triangles, chirality, correlations, lat)

    out_dir = _normalize_results_dir(results_dir) / f"{CHIRALITY_CORRELATIONS_LX}_{Lx}"
    out_dir.mkdir(exist_ok=True)
    np.savetxt(out_dir / "chirality_correlations.csv", pairs, header=" ".join(PAIRS_COLUMNS))
    np.savetxt(out_dir / "chirality_correlations_vs_distance.csv", by_distance, header=" ".join(DISTANCE_COLUMNS))
    print(f"chirality between {np.min(chirality)} and {np.max(chirality)}, sum of the connected correlations up to "
          f"{by_distance[-1, 0]} columns: {by_distance[-1, -1]}, saved in {out_dir}")

    fig, ax = plt.subplots(figsize=(6, 4.5))
    same = np.rint(3 * by_distance[:, 0]).astype(int) % 3 == 0
    for shown, color, marker, label in ((same, "#257de0", "o", "same orientation"), (~same, "#f47230", "s", "opposite")):
        rows = by_distance[shown]
        for positive in (True, False):  # filled for positive correlations, empty for negative ones
            points = rows[(rows[:, 2] > 0) == positive]
            ax.plot(points[:, 0], np.abs(points[:, 2]), marker, color=color, mfc=color if positive else "white", ls="none",
                    label=label + (", > 0" if positive else ", < 0") if len(points) else None)
    ax.set_yscale("log")
    ax.set_xlabel("distance along the cylinder (columns)")
    ax.set_ylabel(r"$|\langle\chi_r\chi_{r'}\rangle_c|$, average over the ring")
    ax.legend(frameon=False)
    fig.savefig(out_dir / "chirality_correlations_vs_distance.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return pairs, by_distance


def FitInverseCorrelationLength(delta, eps):
    """
    Extrapolation of the inverse correlation length eps of iMPS of different bond dimensions to delta = 0, delta the
    distance between transfer matrix eigenvalues, by Eq. (15) of Rams, Czarnik, Cincio, PRX 8, 041033 (2018):
    eps = eps_inf + a delta^b, "linear" with b = 1 and "power" with a free b, started from the b in a grid with the
    smallest residuals of the linear fit in delta^b. Returns {"linear": (eps_inf, its 95% confidence half width, a, b),
    "power": ...}, nan with less than 3 / 4 points or if the fit fails.
    """
    import warnings
    from scipy.optimize import OptimizeWarning, curve_fit
    from scipy.stats import t as student_t

    delta, eps = np.asarray(delta, dtype=float), np.asarray(eps, dtype=float)
    result = {"linear": (np.nan,) * 4, "power": (np.nan,) * 4}
    if len(delta) < 3:
        return result
    scale = np.max(delta)  # x of order 1, for the fit of b
    x = delta / scale

    def fit(model, jacobian, p0):  # exact derivatives: the step of the numerical ones vanishes at eps_inf = 0
        if len(np.unique(x)) <= len(p0):
            return None
        with warnings.catch_warnings():
            warnings.simplefilter("error", OptimizeWarning)
            warnings.simplefilter("ignore", RuntimeWarning)
            try:
                p, cov = curve_fit(model, x, eps, p0=p0, jac=jacobian, maxfev=20000, xtol=1e-12, ftol=1e-12)
            except (RuntimeError, OptimizeWarning):
                return None
        return p, student_t.ppf(0.975, len(x) - len(p0)) * np.sqrt(cov[0, 0])

    def linear_fit(b):
        coeffs = np.linalg.lstsq(np.column_stack([np.ones_like(x), x ** b]), eps, rcond=None)[0]
        return np.sum((coeffs[0] + coeffs[1] * x ** b - eps) ** 2), coeffs

    linear = fit(lambda x, eps_inf, a: eps_inf + a * x, lambda x, eps_inf, a: np.column_stack([np.ones_like(x), x]),
                 linear_fit(1.0)[1])
    if linear is not None:
        (eps_inf, a), half_width = linear
        result["linear"] = (eps_inf, half_width, a / scale, 1.0)
    grid = np.arange(0.3, 2.01, 0.05)
    b0 = grid[np.argmin([linear_fit(b)[0] for b in grid])]
    power = fit(lambda x, eps_inf, a, b: eps_inf + a * x ** b,
                lambda x, eps_inf, a, b: np.column_stack([np.ones_like(x), x ** b, a * x ** b * np.log(x)]),
                [*linear_fit(b0)[1], b0])
    if power is not None and power[0][2] > 0:
        (eps_inf, a, b), half_width = power
        result["power"] = (eps_inf, half_width, a / scale ** b, b)
    return result


def _wrap_angle(angle):
    return (np.asarray(angle) + np.pi) % (2 * np.pi) - np.pi


def _same_momentum(rows, phase, K, tol):
    """The rows of a transfer matrix table with the phase and ring momentum (ignored if nan) phase, K up to tol."""
    same = np.abs(_wrap_angle(rows[:, _TM_PHASE] - phase)) < tol
    if not np.isnan(K):
        same &= np.abs(_wrap_angle(rows[:, _TM_K] - K)) < tol
    return same


def _FirstNonDegenerate(eps):
    """
    The smallest n >= 2 such that eps_n - eps_1 measures the spacing of the sorted inverse correlation lengths eps, not a
    splitting of (near) degenerate ones (Eq. (13) of PRX 8, 041033): e.g. n = 3 for the 2 Sz = 0 sector of an SU(2) or
    nearly SU(2) symmetric chain, whose two largest eigenvalues are near degenerate.
    """
    n = 2
    while n < len(eps) and eps[n - 1] - eps[0] < TRANSFER_MATRIX_DEGENERACY_RATIO * (eps[n] - eps[0]):
        n += 1
    return n


def _Singlets(table, momentum_tol):
    """
    The 2 Sz = 0 rows of a transfer matrix table that are not the Sz = 0 member of a multiplet: those without a 2 Sz = 2
    row of the same momentum and inverse correlation length (up to TRANSFER_MATRIX_MULTIPLET_TOL), matched one to one.
    Rows beyond the last computed 2 Sz = 2 one can't be classified and are left out. None if the state is not SU(2)
    symmetric up to the tolerance (the leading 2 Sz = 2 row has no 2 Sz = 0 partner), or without these sectors.
    """
    rows, partners = (table[table[:, _TM_TWO_SZ] == two_Sz] for two_Sz in (0, 2))
    if len(rows) == 0 or len(partners) == 0:
        return None
    is_singlet = rows[:, _TM_EPS] < np.max(partners[:, _TM_EPS]) * (1 - TRANSFER_MATRIX_MULTIPLET_TOL)
    is_free = np.ones(len(rows), dtype=bool)  # without a partner yet
    for i, partner in enumerate(partners[np.argsort(partners[:, _TM_EPS], kind="stable")]):
        distance = np.abs(rows[:, _TM_EPS] - partner[_TM_EPS])
        distance[~is_free | ~_same_momentum(rows, partner[_TM_PHASE], partner[_TM_K], momentum_tol)] = np.inf
        if np.min(distance) < TRANSFER_MATRIX_MULTIPLET_TOL * partner[_TM_EPS]:
            is_free[np.argmin(distance)] = False
        elif i == 0:
            return None
    return rows[is_singlet & is_free]


def CorrelationLengthExtrapolation(results_dirs, output_path, two_Sz=None, n_deltas=None, momentum_tol=0.3):
    """
    The correlation length in the limit of infinite bond dimension, from the transfer_matrix_spectrum post-process of runs
    of the same state with different bond dimensions, results_dirs (a list, chosen by the user: runs that converged to
    different states can't be fitted together). In every sector two_Sz (default all) and momentum (phase along the
    cylinder, ring momentum), eps_1 is fitted against delta = eps_n - eps_1 (FitInverseCorrelationLength), n in n_deltas,
    by default the first three n that are not of a near degeneracy at the largest bond dimension (_FirstNonDegenerate):
        eps_inf > 0: the correlations of the sector decay with the length 1 / eps_inf. eps_inf = 0: gapless.
    delta -> 0 in both cases, only eps_inf distinguishes them. The linear and power law fits, the n and the sectors should
    agree: their spread is the uncertainty rather than the confidence interval of one fit, and an interval that includes 0
    only says that eps_inf is below its upper end. The momenta are those of the run with the largest bond dimension, up
    to momentum_tol; of a pair of opposite momenta (complex conjugate eigenvalues) one is kept. A run with less than n
    eigenvalues of a momentum is left out of its fit (see n_eigs of CalculateTransferMatrixSpectrum).
    If all the runs are SU(2) symmetric, 2 Sz = 0 is of the singlets only (_Singlets, S = 0 in the results): the triplets are
    in 2 Sz = 2 (with any higher spins), and a delta between a singlet and a triplet is not of one correlation function.
    Different momenta that the unit cell folds onto the same phase are not separated.
    Runs whose iMPS is a direct sum of several states (saved before InjectiveMPS, or that it can't separate) are left out.
    Also fits S = (c/6) ln(xi) + const, xi the largest correlation length of each run: the central charge if gapless,
    meaningless if S and xi saturate.
    Saves output_path.csv (a row per fit, CORRELATION_LENGTH_COLUMNS) and output_path.png. Returns the rows as dicts, and c.
    """
    tables, single_state_dirs = [], []
    for d in results_dirs:
        table = np.loadtxt(_result_file_path(d, TRANSFER_MATRIX_FILE), ndmin=2)
        n_unit = NumberOfUnitEigenvalues(table[table[:, _TM_TWO_SZ] != 2, _TM_EPS])
        if n_unit > 0:
            print(f"WARNING: left out, {n_unit} eigenvalues of modulus 1 besides the trivial one, the iMPS is a direct sum of "
                  f"several states: rerun the {TRANSFER_MATRIX_SPECTRUM} post-process  {d}")
            continue
        tables.append(table)
        single_state_dirs.append(d)
    results_dirs = single_state_dirs
    if not tables:
        raise ValueError("no runs with a single state")
    order = np.argsort([table[0, _TM_CHI] for table in tables], kind="stable")
    tables = [tables[i] for i in order]
    xi_max = np.array([1 / np.min(table[:, _TM_EPS]) for table in tables])
    S = np.array([table[0, _TM_S] for table in tables])
    for i, table, xi in zip(order, tables, xi_max):
        print(f"chi {table[0, _TM_CHI]:.0f}: E {table[0, _TM_E]}, S {table[0, _TM_S]}, xi {xi}  {results_dirs[i]}")

    c = np.nan
    if len(tables) > 1 and np.ptp(np.log(xi_max)) > 0:
        c = 6 * np.polyfit(np.log(xi_max), S, 1)[0]
    print(f"S = (c/6) ln(xi) + const: c = {c}, xi grows by a factor {xi_max[-1] / xi_max[0]}")

    sectors = np.unique(tables[-1][:, _TM_TWO_SZ]) if two_Sz is None else two_Sz
    singlets = [_Singlets(table, momentum_tol) for table in tables]
    is_SU2 = all(rows is not None for rows in singlets)
    results, fits = [], []
    for sector in sectors:
        spin = np.nan
        if is_SU2 and sector == 0:
            in_sector, spin = singlets, 0
        else:
            in_sector = [t[np.isnan(t[:, _TM_TWO_SZ]) if np.isnan(sector) else t[:, _TM_TWO_SZ] == sector] for t in tables]
        rows = in_sector[-1]
        used = np.zeros(len(rows), dtype=bool)
        for i in range(len(rows)):
            if used[i]:
                continue
            phase, K = rows[i, _TM_PHASE], rows[i, _TM_K]
            used |= _same_momentum(rows, phase, K, momentum_tol) | _same_momentum(rows, -phase, -K, momentum_tol)
            eps = [np.sort(t[_same_momentum(t, phase, K, momentum_tol), _TM_EPS]) for t in in_sector]
            n_first = _FirstNonDegenerate(eps[-1])
            for n in range(n_first, n_first + 3) if n_deltas is None else n_deltas:
                points = np.array([[e[n - 1] - e[0], e[0]] for e in eps if len(e) >= n]).reshape(-1, 2)
                if len(points) < 3:
                    continue
                fit = FitInverseCorrelationLength(points[:, 0], points[:, 1])
                results.append(dict(zip(CORRELATION_LENGTH_COLUMNS, [
                    sector, spin, phase, K, n, len(points), 1 / points[-1, 1], *fit["linear"][:2], *fit["power"][:2],
                    fit["power"][3]])))
                fits.append((points, fit))
    if not results:
        raise ValueError("no sector and momentum with enough transfer matrix eigenvalues in at least 3 runs")

    for r in results:
        print(f"2 Sz = {r['two_Sz']}{'' if np.isnan(r['S']) else ' (singlets)'}, phase {r['phase']:.3f}, ring K {r['ring_K']:.3f}, delta = eps_{r['n']} - eps_1 "
              f"({r['n_points']} runs):")
        for name in ("linear", "power"):
            eps_inf, error = r[f"eps_inf_{name}"], r[f"eps_inf_{name}_95"]
            if np.isnan(eps_inf):
                conclusion = "no fit"
            elif eps_inf - error > 0:
                conclusion = f"nonzero, xi = {1 / eps_inf} ({1 / (eps_inf + error)} to {1 / (eps_inf - error)})"
            elif eps_inf + error > 1 / r["xi_largest_chi"]:  # says less than the run with the largest bond dimension
                conclusion = "undetermined, the error is too large"
            elif eps_inf + error > 0:
                conclusion = f"0 within the error, xi > {1 / (eps_inf + error)}"
            else:
                conclusion = "negative: this fit is not valid down to delta = 0"
            print(f"    {name}: 1/xi = {eps_inf} +- {error}: {conclusion}")

    output_path = str(output_path)
    np.savetxt(output_path + ".csv", np.array([[r[name] for name in CORRELATION_LENGTH_COLUMNS] for r in results]),
               header=" ".join(CORRELATION_LENGTH_COLUMNS))
    chis = [table[0, _TM_CHI] for table in tables]
    _PlotCorrelationLengthExtrapolation(results, fits, chis, xi_max, S, c, output_path + ".png")
    return results, c


def _PlotCorrelationLengthExtrapolation(results, fits, chis, xi_max, S, c, path):
    """The fits, a panel per sector and momentum: the leading momentum of each sector, then the other leading ones, at most
    3 panels; and S vs. ln(xi). The bond dimensions chis are written next to the points of the first n if all runs have one."""
    from matplotlib.figure import Figure  # not pyplot: no window backend is needed

    colors, markers, ink = ("#257de0", "#f47230", "#00b894"), "osD", "#191919"

    def key(r):  # str: nan is equal to itself
        return tuple(str(r[name]) for name in ("two_Sz", "phase", "ring_K"))

    by_xi = list({key(r): r for r in sorted(results, key=lambda r: -r["xi_largest_chi"])}.values())
    first_of_sector = list({str(r["two_Sz"]): r for r in reversed(by_xi)}.values())
    others = [r for r in by_xi if not any(r is first for first in first_of_sector)]
    panels = sorted((first_of_sector + others)[:3], key=lambda r: -r["xi_largest_chi"])
    n_panels = len(panels) + 1
    n_cols = 2 if n_panels == 4 else n_panels
    n_rows = -(-n_panels // n_cols)
    fig = Figure(figsize=(4.8 * n_cols, 4 * n_rows))
    axes = fig.subplots(n_rows, n_cols, squeeze=False).ravel()
    for ax, first in zip(axes, panels):
        shown = [(r, *fit) for r, fit in zip(results, fits) if key(r) == key(first)]
        for color, marker, (r, points, fit) in zip(colors, markers, shown):
            x = np.linspace(0, 1.05 * np.max(points[:, 0]), 200)
            label = rf"$n = {r['n']}$"
            if not np.isnan(r["eps_inf_linear"]):
                label += rf": ${r['eps_inf_linear']:.3f} \pm {r['eps_inf_linear_95']:.3f}$"
            ax.plot(points[:, 0], points[:, 1], marker, color=color, ms=7, mec="white", label=label)
            for name, style in (("linear", "--"), ("power", "-")):
                eps_inf, _, a, b = fit[name]
                if not np.isnan(eps_inf):
                    ax.plot(x, eps_inf + a * x ** b, style, color=color, lw=1.5)
        points = shown[0][1]
        if len(points) == len(chis):
            for chi, (delta, eps) in zip(chis, points):
                ax.annotate(rf"$\chi = {chi:.0f}$", (delta, eps), xytext=(-8, 5), textcoords="offset points", ha="right",
                            fontsize=8, color="#666666")
        ax.axhline(0, color="#666666", lw=0.8)
        ax.set_xlim(left=0)
        ax.set_xlabel(r"$\delta = \epsilon_n - \epsilon_1$")
        ax.set_ylabel(r"$\epsilon_1 = 1/\xi$")
        phase, K = (round(first[name] / np.pi, 2) + 0.0 for name in ("phase", "ring_K"))  # + 0.0: no -0.00
        momentum = rf"phase ${phase:.2f}\pi$" + ("" if np.isnan(K) else rf", ring $K = {K:.2f}\pi$")
        sector = "" if np.isnan(first["two_Sz"]) else rf"$2S_z = {first['two_Sz']:.0f}$, "
        if first["S"] == 0:
            sector = "singlets, "
        ax.set_title(sector + momentum, color=ink, fontsize=10)
        ax.plot([], [], "--", color="#666666", lw=1.5, label=r"linear fit: $\epsilon_\infty$ $\pm$ 95%")
        if any(not np.isnan(fit["power"][0]) for _, _, fit in shown):
            ax.plot([], [], "-", color="#666666", lw=1.5, label="power law fit")
        ax.legend(framealpha=1, edgecolor="none", fontsize=8, loc="lower right")
    ax = axes[len(panels)]
    ax.plot(np.log(xi_max), S, "o", color=colors[0], ms=7, mec="white")
    if not np.isnan(c):
        const = np.mean(S - c / 6 * np.log(xi_max))
        x = np.array([np.min(np.log(xi_max)), np.max(np.log(xi_max))])
        ax.plot(x, c / 6 * x + const, "-", color=colors[0], lw=1.5)
    ax.set_xlabel(r"$\ln\xi$")
    ax.set_ylabel(r"$S$")
    ax.set_title(rf"$S = (c/6)\,\ln\xi$ + const: $c = {c:.2f}$", color=ink, fontsize=10)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")


def CalculateSiteEnergies(results_dir, psi_filename="psi_gs.pkl"):
    """
    The energy of each site of the DMRG ground state of the J1J2 DMRG case dir results_dir w.r.t. its J1J2 model
    (J2, Delz, J1_e2 of the dir name; WaveFunctionProperties.SiteEnergies, half of each bond on a site) and the bulk energy
    per site, their mean over WaveFunctionProperties.BulkSites (the central columns of a finite MPS, all sites of an
    infinite one). Saves results_dir/site_energies.txt (mps_index, lattice index, E) and results_dir/bulk_energy.txt:
    J2, Delz, energy per site, bulk energy per site (J1_e2 in the headers when not 1).
    """
    from Main import GenerateJ1J2SpinModel, J1e2FromDirName, ResolveJ1e2
    from WaveFunctionProperties import BulkSites, SiteEnergies

    print(results_dir)
    J2, Delz = _dmrg_case_parameters(results_dir)
    J1_e2 = ResolveJ1e2(J1e2FromDirName(_normalize_results_dir(results_dir).name), "YC")  # None: isotropic
    J1_comment = "" if J1_e2 is None else f"; J1_e2={J1_e2}"
    psi = LoadPsi(results_dir, psi_filename)
    lat = _dmrg_mps_lattice(psi, results_dir)
    model, _ = GenerateJ1J2SpinModel(J2, Delz, lat, J1_e2=J1_e2)

    site_energies = SiteEnergies(psi, model)
    E = np.sum(site_energies) / psi.L if psi.finite else np.mean(site_energies)
    E_mpo = np.real(model.H_MPO.expectation_value(psi))
    E_mpo = E_mpo / psi.L if psi.finite else E_mpo
    if not np.isclose(E, E_mpo, rtol=1e-8, atol=1e-8):
        print(f"WARNING: the site energies give an energy per site {E}, the MPO {E_mpo}")
    bulk = BulkSites(lat)
    E_bulk = np.mean(site_energies[bulk])
    print(f"J2={J2}, Delz={Delz}{J1_comment}: E={E}, bulk E={E_bulk} (mean over {len(bulk)} sites)")

    _save_site_energies(_result_file_path(results_dir, DMRG_SITE_ENERGIES_FILE, assert_exist=False), lat,
                        [site_energies], "E", f"J2={J2}; Delz={Delz}; J1 = 1{J1_comment}")
    np.savetxt(_result_file_path(results_dir, DMRG_BULK_ENERGY_FILE, assert_exist=False),
               np.array([[J2, Delz, E, E_bulk]]),
               header=f"J2 Delz energy_per_site bulk_energy_per_site{J1_comment}; bulk sites: {bulk.tolist()}")
    return site_energies, E, E_bulk


def _CalculateGutzwillerEnergies(parent_dir, is_case_dir, calculate_energy, post_process_type, collected_file,
                                 J2_file, Delz, output_path):
    """calculate_energy(case dir, J2_file, Delz) of every case dir directly under parent_dir with is_case_dir(name)
    (cases without a Gutzwiller state are skipped), then CollectPostProcessResults into output_path (default
    parent_dir/collected_file)."""
    parent_dir = _normalize_results_dir(parent_dir)
    case_dirs = sorted(p for p in parent_dir.iterdir() if p.is_dir() and is_case_dir(p.name))
    if not case_dirs:
        raise FileNotFoundError(f"no {post_process_type} case dirs in {parent_dir}")
    for case_dir in case_dirs:
        try:
            calculate_energy(_with_trailing_slash(case_dir), J2_file, Delz)
        except AssertionError as error:  # no Gutzwiller state (e.g. a failed run)
            print(f"skipping {case_dir}: {error}")
    if output_path is None:
        output_path = parent_dir / collected_file
    CollectPostProcessResults(parent_dir, post_process_type, output_path)


def CalculateKagomeGutzwillerEnergy(results_dir, J2_file=J2_FILE, Delz=1.0, psi_filename="psi_gutzwiller.pkl"):
    """
    Energies per site of the Gutzwiller state of the Kagome Gutzwiller case dir results_dir (CreateKagomeGutzwillerInput)
    w.r.t. the J1J2 model on its lattice (see _CalculateGutzwillerEnergy), for the J2 values of J2_file. Older runs
    without a saved MPS lattice use the one rebuilt by _legacy_kagome_mps_lattice. Saves
    results_dir/kagome_energies_vs_J2.txt: J2, energy per site, bulk energy per site; and kagome_site_energies.txt.
    """
    return _CalculateGutzwillerEnergy(results_dir, _legacy_kagome_mps_lattice, KAGOME_ENERGIES_FILE, J2_file, Delz,
                                      psi_filename)


def CalculateKagomeGutzwillerEnergies(parent_dir, J2_file=J2_FILE, Delz=1.0, output_path=None):
    """
    CalculateKagomeGutzwillerEnergy of every Kagome Gutzwiller case dir (Kagome_*) directly under parent_dir (cases
    without a Gutzwiller state are skipped), then collects them into output_path (default
    parent_dir/kagome_energies_vs_J2_collected.txt, see CollectPostProcessResults). J2_file is looked for in each case dir,
    then in parent_dir and the working directory.
    """
    _CalculateGutzwillerEnergies(parent_dir, lambda name: name.startswith("Kagome_"), CalculateKagomeGutzwillerEnergy,
                                 KAGOME_GUTZWILLER_ENERGY, KAGOME_ENERGIES_COLLECTED_FILE, J2_file, Delz, output_path)


def CalculateTriangularGutzwillerEnergy(results_dir, J2_file=J2_FILE, Delz=1.0, psi_filename="psi_gutzwiller.pkl"):
    """
    Energies per site of the Gutzwiller state of the triangular Gutzwiller case dir results_dir (CreateGutzwillerInput)
    w.r.t. the triangular J1J2 model on its lattice (see _CalculateGutzwillerEnergy), for the J2 values of J2_file.
    Older runs without a saved MPS lattice use the one rebuilt by _legacy_triangular_mps_lattice. Saves
    results_dir/triangular_energies_vs_J2.txt: J2, energy per site, bulk energy per site; and
    triangular_site_energies.txt.
    """
    return _CalculateGutzwillerEnergy(results_dir, _legacy_triangular_mps_lattice, TRIANGULAR_ENERGIES_FILE, J2_file,
                                      Delz, psi_filename)


def CalculateTriangularGutzwillerEnergies(parent_dir, J2_file=J2_FILE, Delz=1.0, output_path=None):
    """
    CalculateTriangularGutzwillerEnergy of every triangular Gutzwiller case dir (named as Main.GutzwillerCaseDirName)
    directly under parent_dir (cases without a Gutzwiller state are skipped), then collects them into output_path
    (default parent_dir/triangular_energies_vs_J2_collected.txt, see CollectPostProcessResults). J2_file is looked for
    in each case dir, then in parent_dir and the working directory.
    """
    _CalculateGutzwillerEnergies(parent_dir, lambda name: TRIANGULAR_GUTZWILLER_CASE_NAME.match(name) is not None,
                                 CalculateTriangularGutzwillerEnergy, TRIANGULAR_GUTZWILLER_ENERGY,
                                 TRIANGULAR_ENERGIES_COLLECTED_FILE, J2_file, Delz, output_path)


def FirstBondParities(psi):
    """The parities of the charges (2*Sz) of the first virtual bond of psi, i.e. its virtual parities."""
    leg = psi.get_B(0).get_leg("vL")
    assert leg.chinfo.qnumber == 1, f"expected a single (2*Sz) charge, got {leg.chinfo.names}"
    return set(int(q) % 2 for q in leg.to_qflat()[:, 0])


def _with_virtual_parity_tag(case_name, parity):
    """case_name with _vpar_<parity> where GutzwillerCaseNameSuffix puts it: before _bondsign_, else at the end."""
    tag = f"_vpar_{parity}"
    return case_name.replace("_bondsign_", tag + "_bondsign_", 1) if "_bondsign_" in case_name else case_name + tag


def _RetargetLinks(dirs, renames):
    """
    Points the symlinks in dirs (recursively) whose target goes through a renamed dir (a path component in renames,
    {old name: new name}) to the renamed one, e.g. a case dir's links to the files of its pklFiles_ sibling.
    """
    for d in dirs:
        if not d.exists():
            continue
        for link in [p for p in d.rglob("*") if p.is_symlink()]:
            target = os.readlink(link)
            parts = re.split(r"([/\\])", target)  # keeps the separators, so the target is rebuilt as written
            new_target = "".join(renames.get(part, part) for part in parts)
            if new_target != target:
                link.unlink()
                os.symlink(new_target, link)
                print(f"  link {link.name}: {target} -> {new_target}")


def AddVirtualParityToDirNames(parent_dir, psi_filename="psi_gutzwiller.pkl"):
    """
    Tags with _vpar_<p> the infinite Gutzwiller case dirs directly under parent_dir that were run before the
    virtual_parity param (no vpar in the name), p being the parity of the first virtual bond's charges. Its
    pklFiles_ sibling is renamed with it. A case is left as is if those parities are mixed, if the renamed dir (or
    its pklFiles_) already exists, or if it has no psi_filename. Finite cases are left untagged, as
    GutzwillerCaseDirName names them (they only have the even sector). Returns {old dir: new dir} of the renamed.
    """
    parent_dir = _normalize_results_dir(parent_dir)
    renamed = {}
    for case_dir in sorted(p for p in parent_dir.iterdir() if p.is_dir() and not p.name.startswith("pklFiles_")):
        if "vpar" in case_dir.name:
            continue
        psi_path = FindPsi(case_dir, psi_filename)
        if psi_path is None:
            print(f"skipping {case_dir.name}: no {psi_filename}")
            continue
        psi = LoadPath(psi_path)
        if psi.bc != "infinite":
            print(f"skipping {case_dir.name}: {psi.bc} MPS (untagged by convention)")
            continue
        parities = FirstBondParities(psi)
        del psi
        if len(parities) != 1:
            print(f"skipping {case_dir.name}: mixed virtual parities {sorted(parities)}")
            continue
        new_dir = case_dir.with_name(_with_virtual_parity_tag(case_dir.name, parities.pop()))
        pkl_dir, new_pkl_dir = (d.with_name(f"pklFiles_{d.name}") for d in (case_dir, new_dir))
        if new_dir.exists() or new_pkl_dir.exists():
            print(f"skipping {case_dir.name}: {new_dir.name} already exists")
            continue
        case_dir.rename(new_dir)
        if pkl_dir.exists():
            pkl_dir.rename(new_pkl_dir)
        _RetargetLinks([new_dir, new_pkl_dir], {case_dir.name: new_dir.name, pkl_dir.name: new_pkl_dir.name})
        print(f"renamed {case_dir.name} -> {new_dir.name}")
        renamed[case_dir] = new_dir
    return renamed


def _without_default_tags(case_name):
    """case_name without the _gsindex_0 and _monQ_0 tags, which Main.GutzwillerCaseDirName now leaves out."""
    return re.sub(r"_(?:gsindex|monQ)_0(?=_|$)", "", case_name)


def DropDefaultTagsFromDirNames(parent_dir):
    """
    Renames the (triangular or Kagome) Gutzwiller case dirs directly under parent_dir that were run before the default
    gs_manifold_index and monopole_Q (0) were left out of the names, to the names Main.GutzwillerCaseDirName /
    KagomeGutzwillerCaseDirName now give them, so that e.g. the DMRG - Gutzwiller overlaps runs find them. The
    pklFiles_ sibling is renamed with it. A case is left as is if the renamed dir (or its pklFiles_) already exists.
    Returns {old dir: new dir} of the renamed.
    """
    parent_dir = _normalize_results_dir(parent_dir)
    renamed = {}
    for case_dir in sorted(p for p in parent_dir.iterdir() if p.is_dir() and not p.name.startswith("pklFiles_")):
        if not (TRIANGULAR_GUTZWILLER_CASE_NAME.match(case_dir.name) or KAGOME_GUTZWILLER_CASE_NAME.match(case_dir.name)):
            continue
        new_dir = case_dir.with_name(_without_default_tags(case_dir.name))
        if new_dir == case_dir:
            continue
        pkl_dir, new_pkl_dir = (d.with_name(f"pklFiles_{d.name}") for d in (case_dir, new_dir))
        if new_dir.exists() or new_pkl_dir.exists():
            print(f"skipping {case_dir.name}: {new_dir.name} already exists")
            continue
        case_dir.rename(new_dir)
        if pkl_dir.exists():
            pkl_dir.rename(new_pkl_dir)
        _RetargetLinks([new_dir, new_pkl_dir], {case_dir.name: new_dir.name, pkl_dir.name: new_pkl_dir.name})
        print(f"renamed {case_dir.name} -> {new_dir.name}")
        renamed[case_dir] = new_dir
    return renamed


# ----------------------------------------------------------------------
# Collecting the per-case outputs of many results dirs (run locally after the cluster jobs finished)
# ----------------------------------------------------------------------
def _find_case_dirs(parent_dir, case_filename):
    """All directories under parent_dir (or parent_dir itself) containing case_filename, sorted."""
    return sorted({path.parent for path in Path(parent_dir).rglob(case_filename)})


def _header_point_names(path):
    with open(path) as f:
        return f.readline().split("point_names=")[-1].strip().split(",")


def CollectPostProcessResults(parent_dir, post_process_type, output_path=None):
    """
    Collect the per-case output files of all case directories under parent_dir into one summary file, in the
    format the serial post-process used to write:
      entanglement_entropy:             EE_central_bond.txt  (bond bond_dimension entanglement_entropy energy)
      special_points_structure_factor:  special_points_structure_factor.txt
      spin_components_structure_factor: special_points_structure_factor_components.txt
      jiang_analysis, jiang_analysis_short:
                                        energies_vs_J2.txt  (dir_index J2 energy_per_site)
      kagome_gutzwiller_energy:         kagome_energies_vs_J2_collected.txt
                                        (dir_index J2 energy_per_site bulk_energy_per_site)
      triangular_gutzwiller_energy:     triangular_energies_vs_J2_collected.txt
                                        (dir_index J2 energy_per_site bulk_energy_per_site)
      site_energies:                    bulk_energy_collected.txt
                                        (dir_index J2 Delz energy_per_site bulk_energy_per_site)
      transfer_matrix_spectrum:         transfer_matrix_spectrum_collected.csv  (dir_index, TRANSFER_MATRIX_COLUMNS)
      chirality:                        chirality_collected.txt  (dir_index, CHIRALITY_COLUMNS)
    (bulk_energy_per_site is nan for the Gutzwiller cases post-processed before it was added)
    The case directories are listed, in dir_index order, in <output_path>.dirs.txt.
    """
    if post_process_type == ENTANGLEMENT_ENTROPY:
        case_filename, default_output = EE_FILE, "EE_central_bond.txt"
    elif post_process_type in (JIANG_ANALYSIS, JIANG_ANALYSIS_SHORT):
        case_filename, default_output = JIANG_ENERGIES_FILE, "energies_vs_J2.txt"
    elif post_process_type == KAGOME_GUTZWILLER_ENERGY:
        case_filename, default_output = KAGOME_ENERGIES_FILE, KAGOME_ENERGIES_COLLECTED_FILE
    elif post_process_type == TRIANGULAR_GUTZWILLER_ENERGY:
        case_filename, default_output = TRIANGULAR_ENERGIES_FILE, TRIANGULAR_ENERGIES_COLLECTED_FILE
    elif post_process_type == SITE_ENERGIES:
        case_filename, default_output = DMRG_BULK_ENERGY_FILE, DMRG_BULK_ENERGY_COLLECTED_FILE
    elif post_process_type == TRANSFER_MATRIX_SPECTRUM:
        case_filename, default_output = TRANSFER_MATRIX_FILE, TRANSFER_MATRIX_COLLECTED_FILE
    elif post_process_type == CHIRALITY:
        case_filename, default_output = CHIRALITY_FILE, CHIRALITY_COLLECTED_FILE
    elif post_process_type == SPECIAL_POINTS_STRUCTURE_FACTOR:
        case_filename, default_output = SPECIAL_POINTS_FILE, "special_points_structure_factor.txt"
    elif post_process_type == SPIN_COMPONENTS_STRUCTURE_FACTOR:
        case_filename, default_output = SPIN_COMPONENTS_FILE, "special_points_structure_factor_components.txt"
    else:
        raise ValueError(f"Nothing to collect for post process type {post_process_type}")
    output_path = default_output if output_path is None else str(output_path)

    case_dirs = _find_case_dirs(parent_dir, case_filename)
    if not case_dirs:
        raise FileNotFoundError(f"no {case_filename} found under {parent_dir}")

    rows = []
    header = None
    for ind_dir, case_dir in enumerate(case_dirs):
        case_path = case_dir / case_filename
        E_gs = _load_last_energy(_with_trailing_slash(case_dir))
        data = np.loadtxt(case_path, ndmin=2)
        if post_process_type == ENTANGLEMENT_ENTROPY:
            rows.append(data[0])
            header = "bond bond_dimension entanglement_entropy energy"
            continue
        if post_process_type in (JIANG_ANALYSIS, JIANG_ANALYSIS_SHORT):
            rows.extend(np.concatenate([[ind_dir], row]) for row in data)
            header = "dir_index J2 energy_per_site"
            continue
        if post_process_type in (KAGOME_GUTZWILLER_ENERGY, TRIANGULAR_GUTZWILLER_ENERGY):
            if data.shape[1] == 2:  # post-processed before the bulk energy column
                data = np.column_stack([data, np.full(len(data), np.nan)])
            rows.extend(np.concatenate([[ind_dir], row]) for row in data)
            header = "dir_index J2 energy_per_site bulk_energy_per_site"
            continue
        if post_process_type == SITE_ENERGIES:
            rows.extend(np.concatenate([[ind_dir], row]) for row in data)
            header = "dir_index J2 Delz energy_per_site bulk_energy_per_site"
            continue
        if post_process_type in (TRANSFER_MATRIX_SPECTRUM, CHIRALITY):
            rows.extend(np.concatenate([[ind_dir], row]) for row in data)
            columns = CHIRALITY_COLUMNS if post_process_type == CHIRALITY else TRANSFER_MATRIX_COLUMNS
            header = " ".join(("dir_index",) + columns)
            continue
        names = _header_point_names(case_path)
        for ind_point in range(data.shape[0]):
            rows.append(np.concatenate([[ind_dir, ind_point], data[ind_point], [E_gs]]))
        if post_process_type == SPECIAL_POINTS_STRUCTURE_FACTOR:
            header = f"dir_index point_index kx ky structure_factor energy; point_names={','.join(names)}"
        else:
            header = f"dir_index point_index kx ky S_total S_xx S_zz energy; point_names={','.join(names)}"

    np.savetxt(output_path, np.array(rows), header=header)
    with open(output_path + ".dirs.txt", "w") as f:
        f.write("\n".join(f"{ind} {case_dir}" for ind, case_dir in enumerate(case_dirs)) + "\n")
    print(f"collected {len(case_dirs)} cases into {output_path}")


def PostProcessResults(results_dir, post_process_type):
    results_dir = _with_trailing_slash(results_dir)
    if post_process_type == SPIN_COMPONENTS_STRUCTURE_FACTOR:
        CalculateSpinComponentsStructureFactor(results_dir)
    elif post_process_type == ENTANGLEMENT_ENTROPY:
        CalculateCentralBondEntanglementEntropy(results_dir)
    elif post_process_type == SPECIAL_POINTS_STRUCTURE_FACTOR:
        CalculateSpecialPointsStructureFactor(results_dir)
    elif post_process_type == MAGZ:
        CalculatMagz(results_dir)
    elif post_process_type == DIMER_CORRELATIONS:
        print("sarting dimer correlations calculation...")
        CalculateDimerCorrelations(results_dir)
    elif post_process_type == JIANG_ANALYSIS:
        CalculateJiangAnalysis(results_dir)
    elif post_process_type == JIANG_ANALYSIS_SHORT:
        CalculateJiangAnalysis(results_dir, correlation_row=False)
    elif post_process_type == KAGOME_GUTZWILLER_ENERGY:
        CalculateKagomeGutzwillerEnergy(results_dir)
    elif post_process_type == TRIANGULAR_GUTZWILLER_ENERGY:
        CalculateTriangularGutzwillerEnergy(results_dir)
    elif post_process_type == SITE_ENERGIES:
        CalculateSiteEnergies(results_dir)
    elif post_process_type == TRANSFER_MATRIX_SPECTRUM:
        CalculateTransferMatrixSpectrum(results_dir)
    elif post_process_type == CHIRALITY:
        CalculateChirality(results_dir)
    elif post_process_type == VIRTUAL_PARITY_DIR_NAMES:
        AddVirtualParityToDirNames(results_dir)
    elif post_process_type == DEFAULT_TAGS_DIR_NAMES:
        DropDefaultTagsFromDirNames(results_dir)
    elif SPIN_CORRELATIONS_LX_TYPE.fullmatch(post_process_type):
        CalculateSpinCorrelationsLx(results_dir, int(SPIN_CORRELATIONS_LX_TYPE.fullmatch(post_process_type).group(1)))
    elif CHIRALITY_CORRELATIONS_LX_TYPE.fullmatch(post_process_type):
        CalculateChiralityCorrelations(results_dir,
                                       int(CHIRALITY_CORRELATIONS_LX_TYPE.fullmatch(post_process_type).group(1)))
    else:
        raise ValueError(
            f"Unsupported post process type: {post_process_type}. "
            f"Supported types: {sorted(SUPPORTED_POST_PROCESS_TYPES)}, {SPIN_CORRELATIONS_LX}_<Lx>, "
            f"{CHIRALITY_CORRELATIONS_LX}_<Lx>"
        )
