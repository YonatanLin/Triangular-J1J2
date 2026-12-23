import os
import re
from pathlib import Path

import numpy as np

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
SITE_ENERGIES = "site_energies"  # of the DMRG ground states (the Gutzwiller states: the *_gutzwiller_energy types)
VIRTUAL_PARITY_DIR_NAMES = "virtual_parity_dir_names"  # results_dir is the parent dir of the cases
DEFAULT_TAGS_DIR_NAMES = "default_tags_dir_names"  # results_dir is the parent dir of the cases
SUPPORTED_POST_PROCESS_TYPES = {ENTANGLEMENT_ENTROPY, SPECIAL_POINTS_STRUCTURE_FACTOR, MAGZ,
                                SPIN_COMPONENTS_STRUCTURE_FACTOR, DIMER_CORRELATIONS, JIANG_ANALYSIS,
                                JIANG_ANALYSIS_SHORT, KAGOME_GUTZWILLER_ENERGY, TRIANGULAR_GUTZWILLER_ENERGY, SITE_ENERGIES,
                                VIRTUAL_PARITY_DIR_NAMES, DEFAULT_TAGS_DIR_NAMES}
# spin_correlations_Lx_<Lx>: the correlation output of the DMRG / Gutzwiller run (Main.J1J2CorrelationsOutput) of an
# iMPS on a window of Lx columns, in the subdir spin_correlations_Lx_<Lx> of the case dir (CalculateSpinCorrelationsLx)
SPIN_CORRELATIONS_LX = "spin_correlations_Lx"
SPIN_CORRELATIONS_LX_TYPE = re.compile(rf"{SPIN_CORRELATIONS_LX}_(\d+)")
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
# the J2 values of the Kagome / triangular Gutzwiller energies, as the parameter file of the overlaps runs
J2_FILE = "J2.txt"
# the triangular Gutzwiller case dir names (Main.GutzwillerCaseDirName): bc_MPS, Ly, geometry, helical Ly (YC<Ly>-1).
# The gsindex tag is optional: the default 0 is left out since it was dropped from the names (Main.GsIndexDirTag)
TRIANGULAR_GUTZWILLER_CASE_NAME = re.compile(r"(?:(?:Dirac|Z2|Z2piA|Z2piB)_)?(finite|infinite)_Lx_\d+_Ly_(\d+)_chi_\d+_"
                                             r"flux_[-+0-9.e]+_(YC|XC|YC(\d+)-1)(?:_gsindex_\d+)?(?:_|$)")
KAGOME_GUTZWILLER_CASE_NAME = re.compile(r"Kagome_(finite|infinite)_Lx_\d+_Ly_(\d+)_chi_\d+_flux_[-+0-9.e]+"
                                         r"(?:_gsindex_\d+)?(?:_|$)")


def IsSupportedPostProcessType(post_process_type):
    """post_process_type is one of SUPPORTED_POST_PROCESS_TYPES or spin_correlations_Lx_<Lx>."""
    return (post_process_type in SUPPORTED_POST_PROCESS_TYPES
            or SPIN_CORRELATIONS_LX_TYPE.fullmatch(post_process_type) is not None)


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
    elif post_process_type == VIRTUAL_PARITY_DIR_NAMES:
        AddVirtualParityToDirNames(results_dir)
    elif post_process_type == DEFAULT_TAGS_DIR_NAMES:
        DropDefaultTagsFromDirNames(results_dir)
    elif SPIN_CORRELATIONS_LX_TYPE.fullmatch(post_process_type):
        CalculateSpinCorrelationsLx(results_dir, int(SPIN_CORRELATIONS_LX_TYPE.fullmatch(post_process_type).group(1)))
    else:
        raise ValueError(
            f"Unsupported post process type: {post_process_type}. "
            f"Supported types: {sorted(SUPPORTED_POST_PROCESS_TYPES)}, {SPIN_CORRELATIONS_LX}_<Lx>"
        )
