from FluxInsertion import TriangularFluxInsertionJ1J2DMRG
from ClusterInputConfigurations import RunFromCommandLine, flux_dmrg_input_params


if __name__ == "__main__":
    # run again in the same directory to resume from its flux_checkpoint.pkl
    RunFromCommandLine(flux_dmrg_input_params, TriangularFluxInsertionJ1J2DMRG)
