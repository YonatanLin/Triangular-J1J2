"""
Case directories and the condor cases file of the Gutzwiller projected states of the triangular lattice, sent by
JobUtilities/SendJobsGutzwiller.sub. From the root_dir of the .sub:

    python CreateGutzwillerInput.py <results dir>/ <input file>
    condor_submit JobUtilities/SendJobsGutzwiller.sub

The input file has a header line of the names of gutzwiller_input_params (those with a default may be left out) and one
line per run. gutz_condor_cases.txt gets the memory request of each run (GutzwillerMemoryMB) before its directory.
"""
import sys
from Main import CreateGutzwillerCaseDir
from ClusterInputConfigurations import CreateTriangularCaseDirFromInputFile, gutzwiller_input_params
from JobUtilities.RunCondorWithReqMem import gutzwillerMem


def GutzwillerMemoryMB(params):
    """ memory request (MB) of the run of params, a dictionary of gutzwiller_input_params (the values may be strings of
        the input file): RunCondorWithReqMem.gutzwillerMem of its projection method """
    # the XC unit cell has two spin sites (Main.TriangularXC)
    N_sites = int(params["Lx"]) * int(params["Ly"]) * (2 if params["geometry"] == "XC" else 1)
    return round(gutzwillerMem({"chi": int(params["chi_max"]), "area": N_sites, "finite": params["bc_MPS"],
                                "gutz_method": params["gutz_method"], "sector_chi": params["sector_chi_max"]}))


if __name__ == "__main__":
    assert(sys.argv[1][-1] == "/")
    CreateTriangularCaseDirFromInputFile(sys.argv[1], sys.argv[2], gutzwiller_input_params, [],
                                         CreateGutzwillerCaseDir, "gutz_condor_cases.txt",
                                         memory_MB=GutzwillerMemoryMB)
