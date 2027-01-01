"""
    Runs the checks of the mean field ansatze of Tests.py with pytest, which does not collect that file by itself. Some of
    them have no counterpart in the test_*.py files: the numbers of Z2MeanFieldModelOptimalQSL (TestZ2NematicBond; read
    off Fig. 6a of Iqbal et al., PRB 93, 144411) and the direction of a fractional flux on the helical cylinder
    (TestHelicalCylinder).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

import Tests


@pytest.mark.parametrize("name", ["TestZ2MeanFieldModel", "TestZ2MeanFieldSpectrum", "TestZ2NematicBond",
                                  "TestHelicalCylinder", "TestPiFluxNNNTriangleFluxes", "TestPiFluxNNNBlochSpectrum",
                                  "TestPiFluxCircumferenceAnisotropy"])
def test_ansatz_check(name):
    try:
        getattr(Tests, name)()
    except SystemExit as error:  # Gutzwiller.TestDictsAreCompatible exits on a wrong coupling
        pytest.fail(f"{name} exited with {error.code}")
    finally:
        plt.close("all")
