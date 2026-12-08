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
An optional last column, description (header ... remove_sites description), is appended to the run directory name,
e.g. to tell apart runs of the same parameters from different initial states (letters, digits and _ . + -; None: none).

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

from Main import BcDirString, RemovedSitesDisabled, TriangularGeometryDirName

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "SU2DMRG"))
from export_geometry import LATTICES, ExportGeometry, ParseBC  # noqa: E402

INPUT_HEADER = ["lattice", "Lx", "Ly", "bc", "bc_MPS", "J2", "sector", "D_list", "iters", "svd_min", "init",
                "remove_sites"]
DESCRIPTION_COLUMN = "description"  # optional last column
CONDOR_CASES_FILENAME = "su2_dmrg_condor_cases.txt"


# peak memory (maxrss_MB) of finite DMRG on the 144 sites of the triangular YC Lx 24 Ly 6 cylinder, 4 sweeps per D:
#   J2 = 1:     4411, 6499, 10306, 30022, 59461 MB at D = 500, 1000, 2000, 4000, 6000
#   J2 = 0.125: 4727, 6767, 13838 MB at D = 500, 1000, 2000 (more multiplets, ~1.4 times the D dependent part)
# a + b D + c D^2 fitted (least squares) to J2 = 1, its D dependent part times 1.4 to cover J2 = 0.125
FINITE_FIT_N_SITES = 144
FINITE_FIT_MB = (3787.74, 1.4 * 0.766071, 1.4 * 1.422151e-3)  # a (julia and the packages), b, c
# peak memory of IDMRG2 on the 24 site unit cell of the Kagome Lx 2 Ly 4 cylinder (D = 500, 1000, 2000, 4000, 10000):
#   4370, 6800, 27073, 31758, 87327 MB (maxrss: the maximum so far of the process; 27 GB at D = 2000 is a transient or
#   garbage not yet collected, under a heap size hint of ~140 GB, as 4000 needs barely more)
# a + c D^2 N_sites through D = 1000 and 10000
INFINITE_FIT_MB = (6000, 3.4e-5)  # a (julia, SU2DMRG compiled in the run), c (per site of the unit cell)


def SU2DMRGMemoryMB(D_max, N_sites, bc_MPS):
    """ memory request of a run reaching bond dimension D_max (U(1) equivalent), N_sites in the (unit cell of the)
        MPS, with a margin of 1.3: julia and the compiled packages, plus the MPS, its environments and the DMRG
        temporaries, proportional to N_sites.
        finite: the parabola FINITE_FIT_MB in D_max, measured on 144 sites up to D = 6000 (extrapolated beyond), the
        larger memory of J2 = 0.125 (J2 = 1 takes ~1.4 times less above the ~3.8 GB of julia).
        infinite: INFINITE_FIT_MB, 6 GB + 3.4e-5 D_max^2 MB per site of the unit cell, fitted to the peak memory of
        IDMRG2 on the 24 site unit cell of the Kagome Lx 2 Ly 4 cylinder up to D = 10000 (~90 GB there).
        The peak memory is an upper bound (garbage not yet collected); check the maxrss_MB of the stages in
        results.json of the first large D runs. RunSU2DMRG.sh passes the request to julia as its heap size hint, so
        that the garbage collector works to stay below it. """
    if bc_MPS == "finite":
        a, b, c = FINITE_FIT_MB
        return int(1.3 * (a + (b * D_max + c * D_max ** 2) * N_sites / FINITE_FIT_N_SITES))
    a, c = INFINITE_FIT_MB
    return int(1.3 * (a + c * D_max ** 2 * N_sites))


def LatticeDirName(lattice, Lx, Ly, bc, bc_MPS, remove_sites=None):
    """ the lattice directory of the tenpy runs, without the trailing / """
    bc = ParseBC(bc, bc_MPS)
    if lattice == "Kagome":
        assert RemovedSitesDisabled(remove_sites), "remove_sites is implemented for the triangular lattice only"
        return f"Kagome_Lx_{Lx}_Ly_{Ly}_bc_{BcDirString(bc)}"
    return TriangularGeometryDirName(Lx, Ly, bc, lattice, remove_sites).rstrip("/")


def SU2CaseDirName(lattice, Lx, Ly, bc, bc_MPS, J2, sector, D_max, iters, init, remove_sites=None, description=None):
    """ description (None / "None": none) is appended to the run directory, to tell apart runs of the same parameters """
    params_dir = f"SU2_{bc_MPS}_J2_{J2}"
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
    assert header in (INPUT_HEADER, INPUT_HEADER + [DESCRIPTION_COLUMN]), \
        f"Bad input header: got {header}, expected {INPUT_HEADER} (optionally followed by {DESCRIPTION_COLUMN})"

    geometries = {}  # lattice parameters -> (exported geometry.json, its number of sites)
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
                                                                         params.get(DESCRIPTION_COLUMN)))
            # two runs in one directory would overwrite each other's checkpoints
            assert case_folder not in case_folders, f"two runs in {case_folder}: tell them apart by a " \
                                                    f"{DESCRIPTION_COLUMN} column"
            case_folders.add(case_folder)
            geometry_path = os.path.join(case_folder, "geometry.json")
            key = (lattice, Lx, Ly, bc, bc_MPS, remove_sites)
            if key not in geometries:
                Path(case_folder).mkdir(parents=True, exist_ok=True)
                N_sites = ExportGeometry(lattice, Lx, Ly, bc_MPS, geometry_path, bc=bc,
                                         remove_sites=remove_sites)["N_sites"]
                geometries[key] = (geometry_path, N_sites)
            N_sites = geometries[key][1]
            # spin-1/2 sites: an SU(2) iMPS needs an even unit cell, a finite singlet an even number of sites
            assert N_sites % 2 == 0, f"{N_sites} sites in the {'unit cell' if bc_MPS == 'infinite' else 'MPS'} of " \
                                     f"{tokens}: needs an even number (an infinite MPS: double Lx)"
            Path(case_folder).mkdir(parents=True, exist_ok=True)
            if geometries[key][0] != geometry_path:
                shutil.copyfile(geometries[key][0], geometry_path)

            mem_MB = SU2DMRGMemoryMB(max(D_list), N_sites, bc_MPS)
            cases.write(" ".join([str(J2), str(sector), "-".join(str(D) for D in D_list), iters, str(svd_min),
                                  init, str(mem_MB), case_folder]) + "\n")
            print(f"{case_folder}: {N_sites} sites, D = {D_list}, memory request {mem_MB} MB")


if __name__ == "__main__":
    CreateSU2DMRGInput(sys.argv[1], sys.argv[2])
