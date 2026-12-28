from Main import CUT_BLOCKS_DIR_TAG, DEFAULT_DELZ, DEFAULT_J1_E2, MixerDisabled, ResolveCutBlocks
from ClusterInputConfigurations import dmrg_input_params, optional_bool
import argparse
from pathlib import Path
import re
import os


def AddTriangularCaseDirsToCondorCases(main_results_dir, condor_cases_file="condor_cases.txt", chi_input=None,
        max_sweeps_input=None, mixer_input=False, only=None, root_dir=None,
        cut_blocks=False):
    """
        condor cases continuing the DMRG runs of main_results_dir (initial_state from_file, starting from their
        psi_gs.pkl) in cont_ directories next to them.
        mixer_input: the mixer of the continuation. TeNPy restarts the mixer schedule (amplitude 1e-5, decaying by 2
                     per sweep) at the first sweep of every run, so continuing with the mixer would kick the state with
                     a much larger amplitude than the one the original run ended with (1e-5 / 2^n after n sweeps).
                     Default False (no mixer); None keeps the mixer setting of the original run.
        only: substrings, the cases whose path (relative to main_results_dir) contains none of them are skipped
        root_dir: the directory main_results_dir is relative to in initial_psi_dir (default the working directory,
                  i.e. run this from the cluster root dir); the cont_ directories are created relative to the working
                  directory in any case.
        cut_blocks: cut the initial states that are several copies of a state to one of them, see
                    Main.J1J2DMRG; infinite MPS only. _cut at the end of the continuation's directory name.
    """
    # Main.TriangularGeometryDirName: _rm_<remove_sites> after the geometry if sites are removed
    geometry_re = re.compile(r"^Lx_(.+)_Ly_(.+)_bc_([op]{2})_(YC|XC)(?:_rm_(.+))?$")
    params_re = re.compile(r"^(.+)_init_(.+)_conserve_(.+)_J2_([^_]+)(?:_Delz_([^_]+))?(?:_J1e2_([^_]+))?"
                           r"_chi_(.+)_maxsweeps_([^_]+)"
                           r"(_mix_0)?(_ramp_0)?(?:_magz_([^_]+))?(?:_.*)?$")
    root_dir = os.getcwd() if root_dir is None else root_dir

    n_cases = 0
    with open(condor_cases_file, "w") as input_for_condor:
        for geometry_dir in sorted(Path(main_results_dir).iterdir()):
            if not geometry_dir.is_dir():
                continue

            geometry_match = geometry_re.match(geometry_dir.name)
            #print(geometry_match)
            if geometry_match is None:
                continue
            Lx, Ly, bc_short, geometry, remove_sites = geometry_match.groups()
            bc = "-".join("periodic" if ax == "p" else "open" for ax in bc_short)
            for params_dir in sorted(geometry_dir.iterdir()):
                if not params_dir.is_dir():
                    continue
                case_folder = str(params_dir).replace("\\", "/") + "/"
                # the selection may be given with or without leading / trailing slashes (e.g. a tab-completed dir)
                if only is not None and not any(s.replace("\\", "/").strip("/") in case_folder for s in only):
                    continue
                params_match = params_re.match(params_dir.name)
                #print(params_match)
                if params_match is None:
                    continue

                (bc_MPS, _initial_state, conserve, J2, Delz, J1_e2, chi, max_sweeps, no_mixer, no_ramp,
                 norm_magz) = params_match.groups()
                if norm_magz is None:
                    norm_magz = 0.0
                if mixer_input is None:
                    mixer = False if no_mixer else None  # the continuation keeps the mixer setting
                else:
                    mixer = mixer_input
                # the continuation starts from file at chi_max anyway; the setting only keeps its directory name
                ramp = False if no_ramp else None
                if Delz is None:
                    Delz = DEFAULT_DELZ  # Main.J1J2ParamsDirName leaves the default out
                if J1_e2 is None:
                    J1_e2 = DEFAULT_J1_E2  # left out as well
                if "cont" in _initial_state:
                    continue

                cont_folder = str(case_folder).replace(_initial_state, f"cont_{_initial_state}")
                if chi_input is not None:
                    #print(f"replacing {chi} with ")
                    #print(cont_folder)
                    #print(f"replacing chi_{chi} with chi_{chi_input}")
                    cont_folder = str(cont_folder).replace(f"chi_{chi}", f"chi_{chi_input}")
                    chi = chi_input
                if max_sweeps_input is not None:
                    cont_folder = str(cont_folder).replace(f"maxsweeps_{max_sweeps}", f"maxsweeps_{max_sweeps_input}")
                    max_sweeps = max_sweeps_input
                # Main.J1J2ParamsDirName: _mix_0 right after _maxsweeps_<max_sweeps> if the mixer is disabled
                if MixerDisabled(mixer) and not no_mixer:
                    cont_folder = cont_folder.replace(f"_maxsweeps_{max_sweeps}", f"_maxsweeps_{max_sweeps}_mix_0", 1)
                elif not MixerDisabled(mixer) and no_mixer:
                    cont_folder = cont_folder.replace("_mix_0", "", 1)
                # Main.J1J2ParamsDirName: _cut at the end (that of the original run is not of the continuation)
                cont_folder = cont_folder.rstrip("/").removesuffix(CUT_BLOCKS_DIR_TAG)
                if ResolveCutBlocks(cut_blocks, "from_file", bc_MPS):
                    cont_folder += CUT_BLOCKS_DIR_TAG
                cont_folder += "/"
                Path(cont_folder).mkdir(parents=True, exist_ok=True)
                case_folder_absolute = str(root_dir).rstrip("/") + "/" + case_folder
                row = {
                    "Lx": Lx,
                    "Ly": Ly,
                    "bc": bc,
                    "bc_MPS": bc_MPS,
                    "flux": "0.0",
                    "initial_state": "from_file",
                    "conserve": conserve,
                    "J2": J2,
                    "geometry": geometry,
                    "chi_max": chi,
                    "max_sweeps": max_sweeps,
                    "norm_magz": norm_magz,
                    "initial_psi_dir": case_folder_absolute,
                    "Delz": Delz,
                    "mixer": mixer,
                    "ramp": ramp,
                    "remove_sites": remove_sites,
                    "J1_e2": J1_e2,
                    "cut_blocks": bool(cut_blocks),
                }
                input_for_condor.write(" ".join(str(row[field[0]]) for field in dmrg_input_params) + f" {cont_folder}\n")
                n_cases += 1
                print(f"{case_folder} -> {cont_folder} (mixer {mixer})")
    print(f"wrote {n_cases} continuation cases to {condor_cases_file}")
    if n_cases == 0:
        print(f"no case matched: the case directories must be <Lx_..._Ly_..._bc_.._YC|XC>/<..._init_..._maxsweeps_...> "
              f"directly under {main_results_dir}, not continuations already (cont_ in the initial state)"
              + (f", and contain one of {only}" if only is not None else ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="condor cases continuing the DMRG runs of a results directory")
    parser.add_argument("main_results_dir", help="relative to the cluster root dir, e.g. TriangularJ1J2DMRG_11_17")
    parser.add_argument("chi", nargs="?", default=None, help="chi_max of the continuation (default: the original)")
    parser.add_argument("max_sweeps", nargs="?", default=None, help="max sweeps of the continuation (default: the "
                                                                    "original)")
    parser.add_argument("--mixer", type=optional_bool, default=False,
                        help="mixer of the continuation: 0 (default, see AddTriangularCaseDirsToCondorCases), 1, or "
                             "None to keep the original run's setting")
    parser.add_argument("--only", nargs="+", default=None,
                        help="continue only the cases whose <geometry dir>/<params dir> contains one of these")
    parser.add_argument("--root_dir", default=None, help="prefix of initial_psi_dir (default: the working directory)")
    parser.add_argument("--cut_blocks", action="store_true",
                        help="start from a single copy of the state if the iMPS is several copies of it")
    parser.add_argument("--condor_cases_file", default="condor_cases.txt")
    args = parser.parse_args()
    AddTriangularCaseDirsToCondorCases(args.main_results_dir, condor_cases_file=args.condor_cases_file,
                                       chi_input=args.chi, max_sweeps_input=args.max_sweeps, mixer_input=args.mixer,
                                       only=args.only, root_dir=args.root_dir, cut_blocks=args.cut_blocks)
