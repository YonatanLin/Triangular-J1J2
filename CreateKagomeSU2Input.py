"""
Case directories and the condor cases file of the SU(2) DMRG of the Kagome J1J2 model (KagomeSU2, julia), sent by
JobUtilities/SendJobsKagomeSU2.sub:

    python CreateKagomeSU2Input.py <main_results_dir> <input_file>

run from the root_dir of the .sub. The input file has the header line
    Lx Ly bc_MPS J2 sector D_list iters svd_min init
and one line per run, e.g.
    2 4 infinite -0.02 0 500-1000-2000-4000 20 1e-7 None
sector: infinite only, 0 / 1 for integer / half integer spins on the bond between unit cells (see
KagomeSU2DMRG.initial_mps). D_list: the bond dimensions (U(1) equivalent, as tenpy's chi_max) of the DMRG stages,
separated by "-". init: psi.jld2 of an earlier run (relative to the current directory or absolute), or None.

Each case directory gets geometry.json, the lattice of the tenpy model (KagomeSU2/export_kagome_geometry.py), and the
cases file kagome_su2_condor_cases.txt gets the memory request of each run (SU2DMRGMemoryMB).
"""
import os
import shutil
import sys
from pathlib import Path

from Main import BcDirString, KagomeCylinderBC

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "KagomeSU2"))
from export_kagome_geometry import ExportKagomeGeometry  # noqa: E402

INPUT_HEADER = ["Lx", "Ly", "bc_MPS", "J2", "sector", "D_list", "iters", "svd_min", "init"]
CONDOR_CASES_FILENAME = "kagome_su2_condor_cases.txt"


def SU2DMRGMemoryMB(D_max, N_sites, bc_MPS):
    """ memory request of a run reaching bond dimension D_max (U(1) equivalent), N_sites in the (unit cell of the)
        MPS: julia and the compiled packages (~3.5 GB), plus the MPS, its environments and the IDMRG2 temporaries,
        quadratic in D_max, with a margin of 1.3. The D_max^2 coefficient is a rough extrapolation from the peak
        memory of IDMRG2 at D = 400, 800 on the 24 site unit cell of the Lx 2 Ly 4 cylinder (1.2 GB above the 3.4 GB
        of julia at D = 800, an upper bound with garbage not yet collected); check the "max RSS" of the stages in
        run.out of the first large D runs. RunKagomeSU2.sh passes the request to julia as its heap size hint, so that
        the garbage collector works to stay below it. """
    per_site_MB = 5e-5 * D_max ** 2
    if bc_MPS == "finite":
        per_site_MB *= 0.5
    return int(1.3 * (3500 + per_site_MB * N_sites))


def SU2CaseDirName(Lx, Ly, bc_MPS, J2, sector, D_max, iters, init):
    geometry_dir = f"Kagome_Lx_{Lx}_Ly_{Ly}_bc_{BcDirString(KagomeCylinderBC(bc_MPS))}/"
    params_dir = f"SU2_{bc_MPS}_J2_{J2}"
    if bc_MPS == "infinite":
        params_dir += f"_sector_{sector}"
    params_dir += f"_D_{D_max}_iters_{iters}"
    if init != "None":
        params_dir += "_init_from_file"
    return geometry_dir + params_dir


def CreateKagomeSU2Input(main_results_dir, input_file):
    with open(input_file, "r") as file:
        lines = [line.split() for line in file if line.strip()]
    assert lines[0] == INPUT_HEADER, f"Bad input header: got {lines[0]}, expected {INPUT_HEADER}"

    geometries = {}  # (Lx, Ly, bc_MPS) -> exported geometry.json
    with open(CONDOR_CASES_FILENAME, "w") as cases:
        for tokens in lines[1:]:
            assert len(tokens) == len(INPUT_HEADER), f"line {tokens} has {len(tokens)} tokens, " \
                                                     f"expected {len(INPUT_HEADER)}"
            params = dict(zip(INPUT_HEADER, tokens))
            Lx, Ly, bc_MPS = int(params["Lx"]), int(params["Ly"]), params["bc_MPS"]
            assert bc_MPS in ("finite", "infinite"), f"bad bc_MPS {bc_MPS}"
            J2, sector, iters, svd_min = float(params["J2"]), int(params["sector"]), int(params["iters"]), \
                float(params["svd_min"])
            assert sector in (0, 1), f"bad sector {sector}"
            D_list = [int(D) for D in params["D_list"].split("-")]
            init = params["init"]
            if init != "None":
                init = os.path.abspath(init)
                assert os.path.isfile(init), f"no initial state {init}"

            case_folder = os.path.join(main_results_dir, SU2CaseDirName(Lx, Ly, bc_MPS, J2, sector, max(D_list),
                                                                         iters, init))
            Path(case_folder).mkdir(parents=True, exist_ok=True)
            key = (Lx, Ly, bc_MPS)
            if key not in geometries:
                geometries[key] = os.path.join(case_folder, "geometry.json")
                ExportKagomeGeometry(Lx, Ly, bc_MPS, geometries[key])
            elif geometries[key] != os.path.join(case_folder, "geometry.json"):
                shutil.copyfile(geometries[key], os.path.join(case_folder, "geometry.json"))

            N_sites = 3 * Lx * Ly
            mem_MB = SU2DMRGMemoryMB(max(D_list), N_sites, bc_MPS)
            cases.write(" ".join([str(J2), str(sector), "-".join(str(D) for D in D_list), str(iters), str(svd_min),
                                  init, str(mem_MB), case_folder]) + "\n")
            print(f"{case_folder}: D = {D_list}, memory request {mem_MB} MB")


if __name__ == "__main__":
    CreateKagomeSU2Input(sys.argv[1], sys.argv[2])
