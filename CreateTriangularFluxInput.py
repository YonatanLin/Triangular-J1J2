from FluxInsertion import CreateTriangularFluxCaseDir
from ClusterInputConfigurations import flux_dmrg_input_params, CreateTriangularCaseDirFromInputFile
import sys


if __name__ == "__main__":
    # python CreateTriangularFluxInput.py <main results dir>/ <input file>, from the cluster root dir: the run
    # directories and flux_condor_cases.txt for JobUtilities/SendJobsFlux.sub
    CreateTriangularCaseDirFromInputFile(sys.argv[1], sys.argv[2], flux_dmrg_input_params, [],
                                         CreateTriangularFluxCaseDir, "flux_condor_cases.txt")
