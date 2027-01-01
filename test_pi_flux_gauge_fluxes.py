"""
    The magnetic fluxes of the pi flux ansatz (MonopoleCondensatePiFluxModel) at a fractional flux through the cylinder and
    with a monopole flux, read off the hopping matrix of the pipeline as gauge invariant loops (products of the hoppings
    around closed paths), so without the formulas of the model for the gauge:
    - the up triangles have flux 0 and the down ones pi, plus the same share +-pi Q / (Lx Ly) of the monopole flux in every
      triangle, also in those on the seams of the cylinder and of the torus: 2 pi Q in total;
    - the ring of e2 bonds of column x has the flux pi flux + 2 pi Q x / Lx, up to the common sign: the monopole flux and the
      flux through the cylinder add up;
    - the down holes have -conj of the hoppings of the up spinons, i.e. the down spinons see the fluxes of the up ones and
      the mean field state is a spin singlet. At flux 0 and pi without a monopole the hoppings are real, and a missing conj
      is not seen;
    - the same with the nematic NNN hopping (without a monopole) and for the Kagome pi flux ansatz;
    - PeriodicLandauGaugePhases makes the hoppings of a long cylinder periodic with the iMPS unit cell.
"""
import numpy as np
import pytest
from tenpy.networks.site import FermionSite

from Gutzwiller import CreateHamiltonianMatrixFromCouplingsList, PeriodicLandauGaugePhases, TriangularGutzwillerSpec
from Main import model_type_dirac

CASES = [(6, 6, 0.0, 0), (6, 6, 0.3, 0), (4, 7, -0.45, 0), (6, 6, 0.0, 1), (6, 4, 0.0, -2), (4, 5, 0.3, 3)]


def _blocks(Lx, Ly, flux, monopole_Q, bc_x, **hoppings):
    """ hoppings of the up spinons and of the down holes, H[(x, y), (x', y')] = H[x Ly + y, x' Ly + y'] """
    spec = TriangularGutzwillerSpec("YC", model_type_dirac, **hoppings)
    lat = spec.fermion_lattice(FermionSite("N"), Lx, Ly, True, "finite", bc=(bc_x, "periodic"))
    model = spec.mean_field_model(dict(spec.mean_field_params(flux, monopole_Q, True), lattice=lat))
    H = CreateHamiltonianMatrixFromCouplingsList(model, lat.N_sites, dtype=np.complex128)
    up, hole = (np.array([lat.lat2mps_idx((x, y, u)) for x in range(Lx) for y in range(Ly)]) for u in (0, 1))
    assert np.allclose(H[np.ix_(up, hole)], 0)
    return H[np.ix_(up, up)], H[np.ix_(hole, hole)], lat, H


def _loop(t, path, Lx, Ly):
    """ product of the hoppings t[r, r'] over the steps r -> r' of the closed path """
    n = [(x % Lx) * Ly + y % Ly for x, y in path]
    return np.prod([t[a, b] for a, b in zip(n, n[1:] + n[:1])])


@pytest.mark.parametrize("bc_x", ["open", "periodic"])
@pytest.mark.parametrize("Lx, Ly, flux, monopole_Q", CASES)
def test_triangle_fluxes_are_uniform(Lx, Ly, flux, monopole_Q, bc_x):
    t, _, _, _ = _blocks(Lx, Ly, flux, monopole_Q, bc_x)
    # both kinds anticlockwise, from the lower left corner (x, y) of their rhombus
    up = lambda x, y: [(x, y), (x + 1, y), (x, y + 1)]
    down = lambda x, y: [(x + 1, y), (x + 1, y + 1), (x, y + 1)]
    corners = [(x, y) for x in range(Lx if bc_x == "periodic" else Lx - 1) for y in range(Ly)]
    share = np.exp(-1j * np.pi * monopole_Q / (Lx * Ly))
    for x, y in corners:
        assert abs(_loop(t, up(x, y), Lx, Ly) - share) < 1e-12, (x, y)
        assert abs(_loop(t, down(x, y), Lx, Ly) + share) < 1e-12, (x, y)


@pytest.mark.parametrize("Lx, Ly, flux, monopole_Q", CASES)
def test_ring_flux_is_the_cylinder_flux_plus_the_monopole_one(Lx, Ly, flux, monopole_Q):
    t, _, _, _ = _blocks(Lx, Ly, flux, monopole_Q, "open")
    t0, _, _, _ = _blocks(Lx, Ly, 0.0, 0, "open")
    for x in range(Lx):
        ring = [(x, y) for y in range(Ly)]
        ratio = _loop(t, ring, Lx, Ly) / _loop(t0, ring, Lx, Ly)
        assert abs(ratio - np.exp(-1j * np.pi * (flux + 2 * monopole_Q * x / Lx))) < 1e-12, x


@pytest.mark.parametrize("bc_x", ["open", "periodic"])
@pytest.mark.parametrize("Lx, Ly, flux, monopole_Q", CASES)
def test_down_spinons_see_the_fluxes_of_the_up_ones(Lx, Ly, flux, monopole_Q, bc_x):
    t, hole, _, _ = _blocks(Lx, Ly, flux, monopole_Q, bc_x)
    assert np.allclose(hole, -np.conj(t), rtol=0, atol=1e-13)
    if flux != 0 or monopole_Q != 0:
        assert np.max(np.abs(hole + t)) > 0.1   # the conj matters here


@pytest.mark.parametrize("Lx_cell, Ly, flux, monopole_Q", [(2, 6, 0.0, 1), (4, 6, 0.3, -1), (2, 5, 1.0, 3)])
def test_periodic_gauge_of_the_imps_chains(Lx_cell, Ly, flux, monopole_Q):
    """ the cylinder of n_cells unit cells with the monopole flux monopole_Q in each: g H g^dag repeats with the unit
        cell, for the up spinons and the down holes; H does not """
    n_cells = 5
    _, _, lat, H = _blocks(n_cells * Lx_cell, Ly, flux, n_cells * monopole_Q, "open")
    g = PeriodicLandauGaugePhases(lat, Lx_cell, monopole_Q, True)
    assert np.allclose(np.abs(g), 1)
    H_periodic = g[:, None] * H * np.conj(g)[None, :]
    cell = 2 * Lx_cell * Ly
    not_periodic = lambda M: np.max(np.abs(M[cell:, cell:] - M[:-cell, :-cell]))
    assert not_periodic(H_periodic) < 1e-12
    assert not_periodic(H) > 0.1


@pytest.mark.parametrize("bc_x", ["open", "periodic"])
@pytest.mark.parametrize("Lx, Ly, flux", [(6, 6, 0.3), (4, 7, -0.45), (6, 6, 1.0)])
def test_nnn_hopping_at_a_fractional_flux(Lx, Ly, flux, bc_x):
    """ with nnn_hopping = c the triangles i -> i + e1 -> i + e1 + e2 and i -> i + e2 -> i + 2 e2 - e1 of a NNN bond and two
        NN ones have the real product c, also over the seam of the cylinder: they do not see the flux through it. The
        down holes have -conj, as the NN hoppings """
    c = 0.2
    t, hole, _, _ = _blocks(Lx, Ly, flux, 0, bc_x, nnn_hopping=c)
    assert np.allclose(hole, -np.conj(t), rtol=0, atol=1e-13)
    n_checked = 0
    for x in range(Lx):
        for y in range(Ly):
            for path in ([(x, y), (x + 1, y), (x + 1, y + 1)], [(x, y), (x, y + 1), (x - 1, y + 2)]):
                if bc_x == "periodic" or all(0 <= X < Lx for X, _ in path):
                    assert abs(_loop(t, path, Lx, Ly) - c) < 1e-12, path
                    n_checked += 1
    assert n_checked == 2 * (Lx if bc_x == "periodic" else Lx - 1) * Ly


@pytest.mark.parametrize("flux", [0.3, -0.45])
def test_kagome_ring_flux(flux):
    """ Kagome: the flux through the cylinder has the direction of the triangular one, on the straight ring of the bonds
        0 -> 2 -> 0 around the cylinder, for the up spinons; the triangles do not see it; the down holes have -conj """
    from Gutzwiller import KagomeGutzwillerSpec
    Lx, Ly = 3, 4
    spec = KagomeGutzwillerSpec()
    lat = spec.fermion_lattice(FermionSite("N"), Lx, Ly, True, "finite")
    ts = []
    for f in (0.0, flux):
        model = spec.mean_field_model(dict(spec.mean_field_params(f, 0, True), lattice=lat))
        H = CreateHamiltonianMatrixFromCouplingsList(model, lat.N_sites, dtype=np.complex128)
        up, hole = (np.array([lat.lat2mps_idx((x, y, 2 * sub + u)) for x in range(Lx) for y in range(Ly)
                              for sub in range(3)]) for u in (0, 1))
        ts.append(H[np.ix_(up, up)])
        assert np.allclose(H[np.ix_(hole, hole)], -np.conj(ts[-1]), rtol=0, atol=1e-13)
    site = lambda x, y, sub: 3 * (x * Ly + y % Ly) + sub
    loop = lambda t, n: np.prod([t[a, b] for a, b in zip(n, n[1:] + n[:1])])
    for x in range(Lx):
        ring = [site(x, y, sub) for y in range(Ly) for sub in (0, 2)]
        assert abs(loop(ts[1], ring) / loop(ts[0], ring) - np.exp(-1j * np.pi * flux)) < 1e-12, x
        for y in range(Ly):
            triangles = [[site(x, y, sub) for sub in range(3)]]
            if x + 1 < Lx:
                triangles.append([site(x, y, 1), site(x + 1, y, 0), site(x + 1, y - 1, 2)])
            for triangle in triangles:   # H = -s_ij, so the product -1 is flux zero
                assert abs(loop(ts[1], triangle) + 1) < 1e-12, (x, y)
