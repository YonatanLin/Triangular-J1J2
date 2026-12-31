"""
Case directories and the condor cases file of the SU(2) DMRG of the J1J2 model on the Kagome and triangular lattices
(SU2DMRG, julia), sent by JobUtilities/SendJobsSU2DMRG.sub:

    python CreateSU2DMRGInput.py <main_results_dir> <input_file>

run from the root_dir of the .sub. The input file has the header line
    lattice Lx Ly bc bc_MPS J2 sector D_list iters svd_min init remove_sites
and one line per run, e.g.
    Kagome 2 4 periodic-periodic infinite -0.02 0 500-1000-2000-4000 20 1e-7 None None
    YC 2 6 periodic-periodic infinite 0.125 1 500-1000-2000-4000 20 1e-7 None None
    YC 18 6 open-periodic finite 0.125 0 500-1000-2000 6 1e-7 None edges
lattice: Kagome, or YC / XC for the triangular lattice; Lx, Ly, bc as in the tenpy runs (bc "default": open-periodic
for finite, periodic-periodic for infinite). sector: infinite only, 0 / 1 for integer / half integer spins on the bond
between unit cells (see SU2DMRG.initial_mps). D_list: the bond dimensions (U(1) equivalent, as tenpy's chi_max) of the
DMRG stages, separated by "-". iters: the maximum number of sweeps of every stage, or one per D separated by "-"
(e.g. 6-6-4-2 for 4 D values; the run directory name has the last, of the final D). svd_min: the Schmidt value cutoff, or None for the default of run_su2_dmrg.jl (1e-7,
as the tenpy runs). init: psi.jld2 of an earlier run (relative to the current directory or absolute), or None.
remove_sites: None (the whole cylinder), or edges for a finite triangular YC cylinder (Main.ParseRemovedSites).
Optional columns after these (either or both, e.g. header ... remove_sites J1_e2 description):
J1_e2: the nematicity, the NN coupling around the YC cylinder (e2 bonds), 1 on the other NN bonds; YC only, None or 1 the
isotropic model, else _J1e2_<J1_e2> in the run directory name after J2, as in the tenpy runs (Main.ResolveJ1e2).
description: appended to the run directory name, e.g. to tell apart runs of the same parameters from different initial
states (letters, digits and _ . + -; None: none).

Each case directory gets geometry.json, the lattice of the tenpy model (SU2DMRG/export_geometry.py), and the cases
file su2_dmrg_condor_cases.txt gets the memory request of each run (SU2DMRGMemoryMB). The case directories are named as
the tenpy ones (the lattice directory of Main.KagomeJ1J2CaseDirName / Main.TriangularGeometryDirName), with an
SU2_... run directory.
"""
import os
import re
import shutil
import sys
from pathlib import Path

from Main import BcDirString, RemovedSitesDisabled, ResolveJ1e2, TriangularGeometryDirName

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "SU2DMRG"))
from export_geometry import LATTICES, ExportGeometry, ParseBC  # noqa: E402

INPUT_HEADER = ["lattice", "Lx", "Ly", "bc", "bc_MPS", "J2", "sector", "D_list", "iters", "svd_min", "init",
                "remove_sites"]
J1_E2_COLUMN, DESCRIPTION_COLUMN = "J1_e2", "description"
OPTIONAL_COLUMNS = (J1_E2_COLUMN, DESCRIPTION_COLUMN)  # after INPUT_HEADER
CONDOR_CASES_FILENAME = "su2_dmrg_condor_cases.txt"


# peak memory (maxrss_MB) of finite DMRG on the 144 sites of the triangular YC Lx 24 Ly 6 cylinder, 4 sweeps per D:
#   J2 = 1:     4411, 6499, 10306, 30022, 59461 MB at D = 500, 1000, 2000, 4000, 6000
#   J2 = 0.125: 4727, 6767, 13838 MB at D = 500, 1000, 2000 (more multiplets, ~1.4 times the D dependent part)
# a + b D + c D^2 fitted (least squares) to J2 = 1, its D dependent part times 1.4 to cover J2 = 0.125
FINITE_FIT_N_SITES = 144
FINITE_FIT_MB = (3787.74, 1.4 * 0.766071, 1.4 * 1.422151e-3)  # a (julia and the packages), b, c
# peak memory of IDMRG2 at the final (maximal) D: maxrss_MB of the last stage (the maximum so far of the process; 2 + 5
# sweeps of the final D), in GB, and per D^2 after the ~6 GB of julia (1e-3 MB, in brackets). YC Lx 2 Ly 7 / 8 of
# 2026-12-08 / 09: each J2 twice (the first run and the "logged" one); the final stages ran continued from the
# checkpoint at 70 - 100 GB, their heap size hint (90% of it) well above the peak:
#   YC Lx 2 Ly 7 (14 sites), D = 6000:  J2 = 0: 41.5, 41.1 (0.99, 0.98);  J2 = 1: 43.0, 49.0 (1.03, 1.19)
#   YC Lx 2 Ly 8 (16 sites), D = 8000:  J2 = 0: 62.5, 57.5 (0.88, 0.80);  J2 = 1: 67.8, 74.4 (0.97, 1.07)
#   Kagome Lx 2 Ly 4 (24 sites), D = 10000: 87.3 (0.81; heap size hint ~140 GB)
# The peak is mostly of the two-site update (Krylov vectors and temporaries) and of the garbage not yet collected,
# which doesn't depend on the size: the same ~1e-3 MB per D^2 on 14, 16 and 24 sites, and the 144 sites of the finite
# YC Lx 24 Ly 6 (59 GB at D = 6000, J2 = 1) take only 1.3 times the memory of the 14 sites of YC Lx 2 Ly 7. What
# grows with the size are the environments: 2 per bond of the unit cell (left and right), each of w channels (the MPO
# bond dimension of that bond, 2 + the spin 1 channels), a block sparse reduced tensor of ~0.3 (0.28 D)^2 entries of
# 8 B each: ~4e-7 MB per D^2 per unit of the sum of w over the bonds (MPOBondDimensionSum: 138 / 224 for YC Lx 2 Ly 7
# at J2 = 0 / 1, 174 / 288 for Ly 8, 362 for the Kagome Lx 2 Ly 4, 360 for YC Ly 9 at J2 = 1). The finite YC Lx 24 Ly 6
# against YC Lx 2 Ly 7 gives ~6e-7 (one environment per bond, 143 bonds of w ~ 13). So c_mpo = 5e-7: 10% of the
# peak of YC Lx 2 Ly 7 (224), 20% of the Kagome Lx 2 Ly 4 (362), 35% of the Kagome Lx 2 Ly 6 (763). The infinite runs
# can't fit it, as their sums (138 to 362) shift the peak less than the scatter between runs (10 - 20%, from the
# garbage); c is fitted to put the formula above every peak above: the highest, YC Lx 2 Ly 7 at J2 = 1 (49.0 GB), needs
# 1.08e-3 with c_mpo, so c = 1.1e-3: the formula (before the margin of 1.3) is 1 - 54% above the measured peaks (the
# most above the Kagome, whose last stage ran fewer sweeps, and the YC Lx 2 Ly 8 at J2 = 0).
# The earlier stages are below the final D's (D = 2000 - 2500: 21 - 26 GB, a transient of the first large D;
# D = 4000: 25 - 28 GB), so a run at one fixed D is requested for its peak. The memory grows with the sweeps of the
# final D (the first two: 33 - 41 GB for YC Lx 2 Ly 7, 48 - 59 GB for Ly 8; 2 + 5 sweeps: 41 - 49, 57 - 74 GB): a run
# of many more sweeps may need more than the formula.
# a (julia, SU2DMRG compiled in the run), c (the two-site update), c_mpo (the environments, per sum of the MPO bond
# dimension); c, c_mpo per U(1) state squared
INFINITE_FIT_MB = (6000, 1.1e-3, 5e-7)
# The cluster holds a job using less than 20% of its memory request (after its first hour; the YC Lx 2 Ly 9 run
# requesting 121600 MB was held at 21716 MB). A run from D = 500 uses 22-26 GB at one hour (Kagome / YC Ly 7-9,
# D = 2000-3000 by then), so a request above ~5 times that gets held: start such a run from the psi.jld2 of a run of
# its lower D (init), whose first hour is at a larger D.
HOLD_MIN_FRACTION = 0.2
FIRST_HOUR_USAGE_MB = 21716


def MPOBondDimensionSum(geometry, J2):
    """ the sum over the N_sites bonds of the unit cell of the (infinite) MPO bond dimension of
        SU2DMRG.j1j2_hamiltonian: 2 (nothing yet, complete) plus one spin 1 channel for every site (of any cell) that
        still has partners beyond the bond. geometry: the dictionary of geometry.json (0-based bonds); the nnn bonds
        count for J2 != 0 only. It sizes the environments (2 per bond) of an infinite run. """
    N = geometry["N_sites"]
    last_partner = {}  # site i of the unit cell -> its last partner (absolute index)
    for bonds, J in ((geometry["bonds_nn"], 1.0), (geometry["bonds_nnn"], J2)):
        if J != 0:
            for i, j, _ in bonds:
                last_partner[i] = max(last_partner.get(i, 0), j)
    total = 0
    for b in range(N):  # the bond right of site b: open channels of the sources s = i + k N with s <= b < last + k N
        total += 2 + sum(1 for i, last in last_partner.items() for k in range(-(last // N) - 1, 1)
                         if i + k * N <= b < last + k * N)
    return total


def SU2DMRGMemoryMB(D_max, N_sites, bc_MPS, mpo_dim_sum=None):
    """ memory request of a run reaching bond dimension D_max (U(1) equivalent), N_sites in the (unit cell of the)
        MPS, with a margin of 1.3: julia and the compiled packages, plus the MPS, its environments and the DMRG
        temporaries. The peak of the run, i.e. at its maximal D (a run at one fixed D has no smaller stages).
        finite: the parabola FINITE_FIT_MB in D_max, measured on 144 sites up to D = 6000 (extrapolated beyond), the
        larger memory of J2 = 0.125 (J2 = 1 takes ~1.4 times less above the ~3.8 GB of julia), proportional to N_sites.
        infinite: INFINITE_FIT_MB, 6 GB + (1.1e-3 + 5e-7 mpo_dim_sum) D_max^2 MB: the two-site update, independent of
        the size, and the environments, proportional to the number of tensors times their MPO channels,
        mpo_dim_sum = MPOBondDimensionSum(geometry, J2) (None: the largest of the measured per site, that of the J2 != 0
        triangular YC Lx 2 cylinder, N_sites * (N_sites + 2), too large for the Kagome). Fitted to the peak memory of
        IDMRG2 on YC Lx 2 Ly 7 (D = 6000, up to 49 GB) and Ly 8 (D = 8000, up to 74 GB) and the Kagome Lx 2 Ly 4
        (D = 10000, 87 GB). See also HoldWarning.
        The peak memory is an upper bound (garbage not yet collected); check the maxrss_MB of the stages in
        results.json of the first large D runs. RunSU2DMRG.sh passes the request to julia as its heap size hint, so
        that the garbage collector works to stay below it. """
    if bc_MPS == "finite":
        a, b, c = FINITE_FIT_MB
        return int(1.3 * (a + (b * D_max + c * D_max ** 2) * N_sites / FINITE_FIT_N_SITES))
    a, c, c_mpo = INFINITE_FIT_MB
    if mpo_dim_sum is None:
        mpo_dim_sum = N_sites * (N_sites + 2)
    return int(1.3 * (a + (c + c_mpo * mpo_dim_sum) * D_max ** 2))


def HoldWarning(mem_MB, init):
    """ a warning if the cluster would likely hold a run of memory request mem_MB starting from a small D (init None)
        for using less than HOLD_MIN_FRACTION of it in its first hour (see FIRST_HOUR_USAGE_MB), else None """
    max_MB = FIRST_HOUR_USAGE_MB / HOLD_MIN_FRACTION
    if init != "None" or mem_MB <= max_MB:
        return None
    return f"memory request {mem_MB} MB above {max_MB:.0f} MB, 1 / {HOLD_MIN_FRACTION} of the ~{FIRST_HOUR_USAGE_MB} "            f"MB of the first hour from a small D: likely held for wasting memory; start it from the psi.jld2 of a "            f"run of its lower D (init)"


def LatticeDirName(lattice, Lx, Ly, bc, bc_MPS, remove_sites=None):
    """ the lattice directory of the tenpy runs, without the trailing / """
    bc = ParseBC(bc, bc_MPS)
    if lattice == "Kagome":
        assert RemovedSitesDisabled(remove_sites), "remove_sites is implemented for the triangular lattice only"
        return f"Kagome_Lx_{Lx}_Ly_{Ly}_bc_{BcDirString(bc)}"
    return TriangularGeometryDirName(Lx, Ly, bc, lattice, remove_sites).rstrip("/")


def SU2CaseDirName(lattice, Lx, Ly, bc, bc_MPS, J2, sector, D_max, iters, init, remove_sites=None, description=None,
                   J1_e2=None):
    """ description (None / "None": none) is appended to the run directory, to tell apart runs of the same parameters;
        J1_e2 is left out for the isotropic model (Main.J1e2FromDirName reads it back) """
    params_dir = f"SU2_{bc_MPS}_J2_{J2}"
    J1_e2 = ResolveJ1e2(J1_e2, lattice)
    if J1_e2 is not None:
        params_dir += f"_J1e2_{J1_e2}"
    if bc_MPS == "infinite":
        params_dir += f"_sector_{sector}"
    params_dir += f"_D_{D_max}_iters_{iters}"
    if init != "None":
        params_dir += "_init_from_file"
    if description not in (None, "None"):
        assert re.fullmatch(r"[\w.+-]+", description), \
            f"bad description {description}: letters, digits and _ . + - only (a directory name, no condor commas)"
        params_dir += f"_{description}"
    return LatticeDirName(lattice, Lx, Ly, bc, bc_MPS, remove_sites) + "/" + params_dir


def CreateSU2DMRGInput(main_results_dir, input_file):
    with open(input_file, "r") as file:
        lines = [line.split() for line in file if line.strip()]
    header = lines[0]
    optional = header[len(INPUT_HEADER):]
    assert header[:len(INPUT_HEADER)] == INPUT_HEADER and set(optional) <= set(OPTIONAL_COLUMNS) and \
        len(set(optional)) == len(optional), \
        f"Bad input header: got {header}, expected {INPUT_HEADER} (optionally followed by {OPTIONAL_COLUMNS})"

    geometries = {}  # lattice parameters -> (exported geometry.json, its dictionary)
    case_folders = set()
    with open(CONDOR_CASES_FILENAME, "w") as cases:
        for tokens in lines[1:]:
            assert len(tokens) == len(header), f"line {tokens} has {len(tokens)} tokens, expected {len(header)}"
            params = dict(zip(header, tokens))
            lattice, Lx, Ly, bc_MPS = params["lattice"], int(params["Lx"]), int(params["Ly"]), params["bc_MPS"]
            assert lattice in LATTICES, f"bad lattice {lattice}, expected one of {LATTICES}"
            assert bc_MPS in ("finite", "infinite"), f"bad bc_MPS {bc_MPS}"
            bc = ParseBC(params["bc"], bc_MPS)
            remove_sites = params["remove_sites"]
            J1_e2 = ResolveJ1e2(params.get(J1_E2_COLUMN), lattice)  # None: isotropic
            J2, sector = float(params["J2"]), int(params["sector"])
            # None: the default of run_su2_dmrg.jl, passed on as None (RunSU2DMRG.sh then leaves --svd_min out)
            svd_min = params["svd_min"]
            if svd_min != "None":
                svd_min = float(svd_min)
                assert svd_min >= 0, f"bad svd_min {svd_min}"
            assert sector in (0, 1), f"bad sector {sector}"
            D_list = [int(D) for D in params["D_list"].split("-")]
            # the maximum sweeps of every D, or one per D (the run directory name has the last, of the final D)
            iters_list = [int(n) for n in params["iters"].split("-")]
            assert len(iters_list) in (1, len(D_list)), f"iters {params['iters']}: one number, or one per D of " \
                                                        f"{params['D_list']}"
            assert all(n >= 1 for n in iters_list), f"bad iters {params['iters']}"
            iters = str(iters_list[0]) if len(set(iters_list)) == 1 else "-".join(str(n) for n in iters_list)
            init = params["init"]
            if init != "None":
                init = os.path.abspath(init)
                assert os.path.isfile(init), f"no initial state {init}"

            case_folder = os.path.join(main_results_dir, SU2CaseDirName(lattice, Lx, Ly, bc, bc_MPS, J2, sector,
                                                                         max(D_list), iters_list[-1], init,
                                                                         remove_sites,
                                                                         params.get(DESCRIPTION_COLUMN), J1_e2))
            # two runs in one directory would overwrite each other's checkpoints
            assert case_folder not in case_folders, f"two runs in {case_folder}: tell them apart by a " \
                                                    f"{DESCRIPTION_COLUMN} column"
            case_folders.add(case_folder)
            geometry_path = os.path.join(case_folder, "geometry.json")
            key = (lattice, Lx, Ly, bc, bc_MPS, remove_sites, J1_e2)
            if key not in geometries:
                Path(case_folder).mkdir(parents=True, exist_ok=True)
                geometry = ExportGeometry(lattice, Lx, Ly, bc_MPS, geometry_path, bc=bc, remove_sites=remove_sites,
                                          J1_e2=J1_e2)
                geometries[key] = (geometry_path, geometry)
            geometry = geometries[key][1]
            N_sites = geometry["N_sites"]
            # spin-1/2 sites: an SU(2) iMPS needs an even unit cell, a finite singlet an even number of sites
            assert N_sites % 2 == 0, f"{N_sites} sites in the {'unit cell' if bc_MPS == 'infinite' else 'MPS'} of " \
                                     f"{tokens}: needs an even number (an infinite MPS: double Lx)"
            Path(case_folder).mkdir(parents=True, exist_ok=True)
            if geometries[key][0] != geometry_path:
                shutil.copyfile(geometries[key][0], geometry_path)

            mpo_dim_sum = MPOBondDimensionSum(geometry, J2) if bc_MPS == "infinite" else None
            mem_MB = SU2DMRGMemoryMB(max(D_list), N_sites, bc_MPS, mpo_dim_sum)
            cases.write(" ".join([str(J2), str(sector), "-".join(str(D) for D in D_list), iters, str(svd_min),
                                  init, str(mem_MB), case_folder]) + "\n")
            print(f"{case_folder}: {N_sites} sites, D = {D_list}, memory request {mem_MB} MB")
            warning = HoldWarning(mem_MB, init)
            if warning is not None:
                print(f"WARNING: {warning}")


if __name__ == "__main__":
    CreateSU2DMRGInput(sys.argv[1], sys.argv[2])
