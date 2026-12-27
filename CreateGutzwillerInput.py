"""
Case directories and the condor cases file of the Gutzwiller projected states of the triangular lattice, sent by
JobUtilities/SendJobsGutzwiller.sub. From the root_dir of the .sub:

    python CreateGutzwillerInput.py <results dir>/ <input file>
    condor_submit JobUtilities/SendJobsGutzwiller.sub

The input file has a header line of the names of gutzwiller_input_params (those with a default may be left out) and one
line per run. gutz_condor_cases.txt gets the memory request of each run (GutzwillerMemoryMB) before its directory.
"""
import sys
from Main import CreateGutzwillerCaseDir, model_type_CSL
from ClusterInputConfigurations import (CreateTriangularCaseDirFromInputFile, gutzwiller_input_params,
                                        input_param_name, input_param_type)
from JobUtilities.RunCondorWithReqMem import gutzwillerMem


def KeptChi(params):
    """ number of states that the TeMFpy iMPS run of params keeps (Gutzwiller.SlateriMPSKeptChi, in seconds), which its
        svd_min can make less than chi_max; None: chi_max (the other runs, or no svd_min) """
    types = {input_param_name(param): input_param_type(param) for param in gutzwiller_input_params}
    p = {name: types[name](value) if isinstance(value, str) else value for name, value in params.items()}
    if p["bc_MPS"] != "infinite" or p["gutz_method"] != "temfpy" or p.get("svd_min") is None:
        return None
    from Gutzwiller import SlateriMPSKeptChi, TriangularGutzwillerSpec  # only here: a slow import
    spec = TriangularGutzwillerSpec(p["geometry"], p["model_type"],
                                    **{name: p[name] for name in ("z2_bond_sign", "helical", "nnn_hopping",
                                                                  "circ_hopping", "z2_nematic_bond", "nnn_pairing",
                                                                  "onsite_pairing", "nn_pairing", "csl_theta")})
    return SlateriMPSKeptChi(spec, p["Lx"], p["Ly"], p["chi_max"], p["svd_min"], flux=p["flux"],
                             gs_manifold_index=p["gs_manifold_index"], norm_magz=p["norm_magz"],
                             monopole_Q=p["monopole_Q"])


def GutzwillerMemoryMB(params):
    """ memory request (MB) of the run of params, a dictionary of gutzwiller_input_params (the values may be strings of
        the input file): RunCondorWithReqMem.gutzwillerMem of its projection method """
    # the XC unit cell has two spin sites (Main.TriangularXC)
    N_sites = int(params["Lx"]) * int(params["Ly"]) * (2 if params["geometry"] == "XC" else 1)
    return round(gutzwillerMem({"chi": int(params["chi_max"]), "area": N_sites, "finite": params["bc_MPS"],
                                "gutz_method": params["gutz_method"], "sector_chi": params["sector_chi_max"],
                                "kept_chi": KeptChi(params),
                                "complex": params.get("model_type") == model_type_CSL
                                           and float(params["csl_theta"]) != 0.0}))


if __name__ == "__main__":
    assert(sys.argv[1][-1] == "/")
    CreateTriangularCaseDirFromInputFile(sys.argv[1], sys.argv[2], gutzwiller_input_params, [],
                                         CreateGutzwillerCaseDir, "gutz_condor_cases.txt",
                                         memory_MB=GutzwillerMemoryMB)
