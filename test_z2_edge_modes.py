"""
    The zero energy edge modes of the nematic Z2 ansatz with the special bond along the YC cylinder (z2_nematic_bond e1,
    e2 - e1): the open ends cut the special bonds, which leaves 4 zero modes (2 at each end) while the YC6 bulk is
    gapped (the 2D spectrum has Dirac nodes; the edge modes are the ky channels between their projections). They
    are filled by gs_manifold_index as the Dirac zero modes (Gutzwiller.Z2EdgeModesCorrelationMatrix); for the default
    e2 a zero mode still fails the assertion.
"""
import numpy as np
import pytest
from numpy.linalg import eigh
from tenpy.networks.site import FermionSite

from Gutzwiller import (TriangularGutzwillerSpec, CreateHamiltonianMatrixFromCouplingsList, Z2EdgeModesCorrelationMatrix,
                        CalculateExactCMatrixForMeanFieldModel, Z2MeanFieldModel, getZeroModesDict)
from Main import model_type_Z2

Ly = 6


def _model(nem, Lx, flux=0, nematic_bond_attr=None):
    spec = TriangularGutzwillerSpec("YC", model_type_Z2, 1, z2_nematic_bond=nem)
    lat = spec.fermion_lattice(FermionSite("N"), Lx, Ly, True, "finite")
    params = dict(spec.mean_field_params(flux, 0, True), lattice=lat)
    if nematic_bond_attr is not None:
        params["nematic_bond"] = nematic_bond_attr  # the amplitudes of nem, labeled as another axis
    model = Z2MeanFieldModel(params)
    return model, CreateHamiltonianMatrixFromCouplingsList(model, lat.N_sites, dtype=np.complex128)


@pytest.mark.parametrize("nem,flux", [("e1", 0), ("e2-e1", 0), ("e1", 1)])
def test_z2_edge_modes_filling(nem, flux):
    """ Lx = 200 (the iMPS_Lx_factor 100 chain of a Lx = 2 unit cell): 4 zero modes below the default tolerance; every
        gs_manifold_index gives a half filled ground state, which differs from the others only at the edges """
    Lx = 200
    _, H = _model(nem, Lx, flux)
    assert np.max(np.abs(H.imag)) == 0
    e, v = eigh(H.real)
    n = e.shape[0]
    assert np.sum(np.abs(e) < 1e-9) == 4

    xs = np.arange(n) // (2 * Ly)  # the column of each MPS site
    edge = (xs < 60) | (xs >= Lx - 60)  # the middle, where the iMPS unit cell is cut, far from the edge modes tails
    Cs = []
    for gs in range(4):
        C = Z2EdgeModesCorrelationMatrix(e, v, getZeroModesDict(gs), 1e-9)
        assert np.max(np.abs(C @ C - C)) < 1e-12 and np.isclose(np.trace(C).real, n // 2)
        assert np.isclose(np.sum(H * C.T).real, np.sum(e[e < 0]), atol=1e-9, rtol=0)
        assert np.iscomplexobj(C) == (gs in [1, 2])
        Cs.append(C)
        # zero mode occupation of the left end: gs 0 fills the right end, gs 3 the left one, gs 1, 2 one at each
        n_left = np.sum(np.diag(C).real[(xs < Lx // 2)]) - np.sum(np.diag(Cs[0]).real[(xs < Lx // 2)])
        assert np.isclose(n_left, {0: 0, 1: 1, 2: 1, 3: 2}[gs], atol=1e-8)
    for a in range(4):
        for b in range(a + 1, 4):
            diff = np.abs(Cs[a] - Cs[b])
            assert np.max(diff) > 1e-2
            assert np.max(diff[np.ix_(~edge, ~edge)]) < 1e-10, "the gs_manifold_index states differ in the bulk"


def test_z2_zero_modes_assert_kept_for_default_axis():
    """ the e1 edge modes (at Lx = 40 split by ~2e-3, below the zero_energy_tol used here): filled for e1, while the
        same Hamiltonian labeled as the default axis e2 still fails as before """
    tol = 1e-2
    model, _ = _model("e1", 40)
    for gs in range(4):
        CalculateExactCMatrixForMeanFieldModel(model, model_type_Z2, gs, True, zero_energy_tol=tol)
    model_e2_label, _ = _model("e1", 40, nematic_bond_attr="e2")
    with pytest.raises(AssertionError, match="shouldn't have zero modes"):
        CalculateExactCMatrixForMeanFieldModel(model_e2_label, model_type_Z2, 0, True, zero_energy_tol=tol)


def test_z2_eight_zero_modes_fail():
    """ both edge mode families below the tolerance (at Lx = 40 split by ~2e-3 and ~5e-2, the bulk at ~0.7): 8 zero
        modes, which only a treatment of the second family would fill, are refused (on the default tolerance from
        Lx ~ 320 columns, iMPS_Lx_factor >= 160 at Lx = 2) """
    model, _ = _model("e1", 40)
    with pytest.raises(AssertionError, match="expected the 4 edge zero modes"):
        CalculateExactCMatrixForMeanFieldModel(model, model_type_Z2, 0, True, zero_energy_tol=0.1)


def test_z2_e1_short_cylinder_has_no_zero_modes():
    """ on a short cylinder the edge modes hybridize above the tolerance: the energy filling, gs_manifold_index 0 only """
    model, _ = _model("e1", 24)
    CalculateExactCMatrixForMeanFieldModel(model, model_type_Z2, 0, True)
    with pytest.raises(AssertionError, match="gs_manifold_index"):
        CalculateExactCMatrixForMeanFieldModel(model, model_type_Z2, 1, True)
