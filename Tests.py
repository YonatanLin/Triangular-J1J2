from WaveFunctionProperties import (plot_scalar_spin_chirality, compute_structure_factor_grid,
                                    plot_structure_factor, structure_factor, ComputeMomentumSpaceStructureFactor,
                                    CalculateSpinSpinCorrelations, CalculateDimerDimerCorrelations,
                                    _nearest_neighbor_dimer_bonds_by_site)
from numpy import sin, cos, sqrt, pi
import numpy as np
from tenpy.networks.site import FermionSite, SpinHalfSite
from Main import (BuildTriangularLattice, Generate120DegOrderedState, GenerateStripeOrderedState,
                  PrintCouplings, PlotLattice, model_type_dirac, ImshowMatrix)
from Gutzwiller import CreateHamiltonianMatrixFromCouplingsList, CalculateExactCMatrixForPiFlux
from tenpy.networks.mps import MPS
import matplotlib.pyplot as plt
from TryingTemfpy import local


def TestSquareLattice(Lx=5, Ly=5, bc=('open', 'open'), J2s=[0.0],
                      bc_MPS="finite"):
    import tenpy
    from tenpy.models.spins import SpinModel
    from Main import AddAndTrackCoupling, RunDMRG
    import pickle

    for J2 in J2s:
        site = SpinHalfSite(conserve='Sz')
        square_lat = tenpy.models.lattice.Square(Lx=Lx, Ly=Ly, site=site, bc=list(bc), bc_MPS=bc_MPS)
        J = 1.0

        J1J2_model = SpinModel({"lattice": square_lat, "Jx": J, "Jy": J, "Jz": J})

        nnn_couplings_list = []
        if abs(J2) > 0.0:
            for basis_vec in ([-1, -1], [-1, 1], [1, -1], [1, 1]):
                AddAndTrackCoupling(J1J2_model, 0.5 * J2, 0, "Sp", 0, "Sm", basis_vec,
                                    nnn_couplings_list)
                AddAndTrackCoupling(J1J2_model, 0.5 * J2, 0, "Sm", 0, "Sp", basis_vec,
                                    nnn_couplings_list)
                AddAndTrackCoupling(J1J2_model, J2, 0, "Sz", 0, "Sz", basis_vec,
                                    nnn_couplings_list)

        J1J2_model.init_H_from_terms()

        results_dir = "SquareLatticeJ1J2/"
        fig_lat, ax_lat = plt.subplots(figsize=(6, 5))
        PlotLattice(square_lat, ax_lat, additional_couplings_to_plot=nnn_couplings_list)
        fig_lat.savefig(results_dir + "lattice.png", bbox_inches='tight')

        psi = MPS.from_product_state(
            square_lat.mps_sites(),
            ["up"] * (square_lat.N_sites // 2) + ["down"] * (square_lat.N_sites - square_lat.N_sites // 2),
            bc=square_lat.bc_MPS,
            unit_cell_width=square_lat.mps_unit_cell_width,
        )
        psi.canonical_form()

        initial_energy = J1J2_model.H_MPO.expectation_value(psi)
        initial_energy_per_site = initial_energy
        if bc_MPS == "finite":
            initial_energy_per_site /= square_lat.N_sites
        #if J2 == 0.0:
        #    assert(initial_energy_per_site == 0.5 * (1. - 1. / L))
        print("Initial energy per site: ", initial_energy_per_site)
        energies_fig_title = "energy_convergence_J2_" + str(J2) + ".png"
        E_initial, E_gs, sweeps, energies, info = RunDMRG(J1J2_model, psi,
                                                          print_final_results=True, results_dir=results_dir,
                                                          energies_fig_title=energies_fig_title)
        energy_per_site = E_gs

        with open("Energy_J2_"+str(J2)+".txt", "w") as f:
            f.write(f"Energy per site = {energy_per_site:.13f}")

        if bc_MPS == "finite":
            energy_per_site /= square_lat.N_sites
        print(f"Energy per site = {energy_per_site:.13f}")

        with open(results_dir + 'psi_gs_J2_'+str(J2)+".pkl", 'wb') as f:
            pickle.dump(psi, f)

        spin_corr = CalculateSpinSpinCorrelations(psi)
        ks, spin_corr_k = ComputeMomentumSpaceStructureFactor(spin_corr, square_lat,
                                                                  assert_realness=False)

        fig_corr, ax_corr = plt.subplots(figsize=(6, 5))
        title = f"Spin structure factor"
        ax_corr.set_title(title)
        plot_structure_factor(ks, spin_corr_k, square_lat, ax_corr)
        square_lat.plot_brillouin_zone(ax_corr)
        fig_corr.tight_layout()

        fig_corr.savefig("SquareLatticeJ1J2/spin_correlations_J2_"+str(J2)+".png", bbox_inches='tight')

        if local:
            plt.show()
    # return energy_per_site, psi, square_lat


def TestDimerDimerCorrelations():
    site = SpinHalfSite(conserve=None)
    lat = BuildTriangularLattice(3, 3, site, "finite", bc=("open", "open"), geometry="YC")
    psi = MPS.from_product_state(
        lat.mps_sites(),
        ["up"] * lat.N_sites,
        bc=lat.bc_MPS,
        unit_cell_width=lat.mps_unit_cell_width,
    )

    # all up: S_i . S_k = 1/4 on every bond, so <D_i D_j> = n_i n_j / 16 with n_i the number of bonds of site i
    sites = np.arange(lat.N_sites)
    n_bonds = np.array([len(bonds) for bonds in
                        _nearest_neighbor_dimer_bonds_by_site(psi, lat, sites).values()])
    dimer_corr = CalculateDimerDimerCorrelations(psi, lat)
    expected_dimer_corr = np.outer(n_bonds, n_bonds) / 16
    assert(dimer_corr.shape == expected_dimer_corr.shape)
    assert(np.max(np.abs(dimer_corr - expected_dimer_corr)) < 1e-13)

    partial_corr = CalculateDimerDimerCorrelations(psi, lat, sites1=[0, 4], sites2=[0, 4])
    assert(partial_corr.shape == (2, 2))
    assert(np.max(np.abs(partial_corr - expected_dimer_corr[np.ix_([0, 4], [0, 4])])) < 1e-13)
    print("success")


def TestDimerDimerCorrelationsExact(tol=1e-12):
    """
        CalculateDimerDimerCorrelations against the state vector of a random complex MPS on 3 x 3 YC clusters (open and
        periodic y): the transverse terms and their operator order, the full matrix (<D_j D_i> = conj(<D_i D_j>), not
        <D_i D_j>: D_i and D_j do not commute when they share a site), and different sites1 and sites2. The bonds of the
        open cluster are checked against the pairs at distance 1.
    """
    import scipy.sparse as sp
    from functools import reduce
    from tenpy.algorithms.tebd import RandomUnitaryEvolution

    site = SpinHalfSite(conserve=None)
    for bc in (("open", "open"), ("open", "periodic")):
        lat = BuildTriangularLattice(3, 3, site, "finite", bc=bc, geometry="YC")
        L = lat.N_sites
        np.random.seed(1)
        psi = MPS.from_product_state(lat.mps_sites(), ["up", "down"] * (L // 2) + ["up"] * (L % 2), bc="finite",
                                     unit_cell_width=lat.mps_unit_cell_width, dtype=np.complex128)
        RandomUnitaryEvolution(psi, dict(N_steps=4, trunc_params={"chi_max": 16})).run()
        psi.canonical_form()

        theta = psi.get_theta(0, L)
        theta.itranspose(["vL"] + [f"p{i}" for i in range(L)] + ["vR"])
        v = theta.to_ndarray().ravel()

        sites = np.arange(L)
        bonds = _nearest_neighbor_dimer_bonds_by_site(psi, lat, sites)
        if bc == ("open", "open"):
            pos = np.array([lat.position(lat.mps2lat_idx(i)) for i in sites])
            for i in sites:
                expected_bonds = sorted((min(i, j), max(i, j)) for j in sites
                                        if abs(np.linalg.norm(pos[i] - pos[j]) - 1) < 1e-10)
                assert sorted((min(b), max(b)) for b in bonds[i]) == expected_bonds, f"wrong bonds of site {i}"

        def op(name, i):
            o = sp.csr_matrix(site.get_op(name).to_ndarray())
            return reduce(lambda a, b: sp.kron(a, b, format="csr"),
                          [o if k == i else sp.identity(2, format="csr") for k in range(L)])

        S = {(name, i): op(name, i) for name in ("Sx", "Sy", "Sz") for i in sites}
        D = {i: sum(S[(name, a)] @ S[(name, b)] for a, b in bonds[i] for name in ("Sx", "Sy", "Sz")) for i in sites}
        Dv = {i: D[i] @ v for i in sites}
        exact = lambda s1, s2: np.array([[np.vdot(Dv[i], Dv[j]) for j in s2] for i in s1])  # D Hermitian

        assert np.max(np.abs(exact(sites, sites).imag)) > 1e-3, "the test state should give complex correlations"
        for s1, s2 in ((sites, sites), ([0, 1, 2], [5]), ([5], [0, 1, 2]), ([3, 7], [1, 8]), ([4, 2], [4, 2])):
            corr = CalculateDimerDimerCorrelations(psi, lat, sites1=s1, sites2=s2)
            err = np.max(np.abs(corr - exact(s1, s2)))
            assert err < tol, f"bc={bc}, sites1={list(s1)}, sites2={list(s2)}: max deviation {err:.2e}"
    print("TestDimerDimerCorrelationsExact finished successfully")


def TestCorrelationsWithNontrivialUnitCell(Lx, Ly, state="120", geometry="YC"):
    site = SpinHalfSite(conserve=None)

    unit_cell_spin_lat = None
    basis = None

    if geometry == "YC":
        unit_cell_spin_lat = [[0.0, 0.0], [1.0, 0.0]]
        basis = [[2.0, 0.0], [0.5, sqrt(3) / 2.]]
    triangular_lat = BuildTriangularLattice(Lx, Ly, site, "finite", unit_cell=unit_cell_spin_lat,
                                            basis=basis, geometry=geometry)

    if state == "120":
        spin_state = Generate120DegOrderedState(triangular_lat, Lx, Ly, False)
    elif state.startswith("stripe"):  # stripe0, stripe60 or stripe120
        spin_state = GenerateStripeOrderedState(triangular_lat, int(state[len("stripe"):]))
    else:
        ValueError("Illegal spin state option")
        return

    print(spin_state.expectation_value("Sz"))

    fig_lat, ax_lat = plt.subplots(figsize=(6, 5))
    PlotLattice(triangular_lat, ax_lat, plot_order=True)
    if local:
            plt.show()

    spin_corr_x = CalculateSpinSpinCorrelations(spin_state)
    ks, spin_corr_k = ComputeMomentumSpaceStructureFactor(spin_corr_x, triangular_lat)
    fig, ax = plt.subplots(figsize=(6, 5))
    plot_structure_factor(ks, spin_corr_k, triangular_lat, ax)
    triangular_lat = BuildTriangularLattice(Lx, Ly, site, "finite")
    triangular_lat.plot_brillouin_zone(ax)
    if local:
            plt.show()
    return spin_state


def TestZ2MeanFieldModel():
    from Gutzwiller import Z2MeanFieldModel, AddCouplingsToZ2ModelDict, TestDictsAreCompatible

    triangular_lat = BuildTriangularLattice(3, 5, FermionSite(conserve="N"), "finite",
                                            bc=("open", "open"), spinfull_fermions=True)
    zeta = 5.0
    x_nn_hopping = 1.0
    y_nn_hopping = 2.0
    nnn_hopping = 3.0
    bond_sign = -1
    model_params = {"mu": 1.0, "zeta": 5.0, "init_H_MPO": False, "lattice": triangular_lat, "bond_sign": bond_sign,
                    "flux": 0}
    model_params["hoppings"] = {(1, 0) : x_nn_hopping, (0, 1) : y_nn_hopping, (-1, 1) : x_nn_hopping,
                                (-1, 2): nnn_hopping, (1, 1): nnn_hopping, (-2, 1): nnn_hopping}
    model_params["pairings"] = model_params["hoppings"]
    z2_model = Z2MeanFieldModel(model_params)

    center_sites = [14, 15]
    couplings_dict = PrintCouplings(z2_model, include_sites=center_sites)
    # uniform (zero flux) ansatz: every bond has amplitude bond_sign * strength
    spindown_sites_coupled_to_spindown_center = [(13, bond_sign * y_nn_hopping), (17, bond_sign * y_nn_hopping),
                                                 (5, bond_sign * x_nn_hopping), (25, bond_sign * x_nn_hopping),
                                                 (7, bond_sign * x_nn_hopping), (23, bond_sign * x_nn_hopping),
                                                 (9, bond_sign * nnn_hopping), (21, bond_sign * nnn_hopping),
                                                 (3, bond_sign * nnn_hopping), (27, bond_sign * nnn_hopping)]

    expected_couplings_dict = AddCouplingsToZ2ModelDict(center_sites, spindown_sites_coupled_to_spindown_center, zeta)
    TestDictsAreCompatible(couplings_dict, expected_couplings_dict)

    tests_sites = [22, 23]
    couplings_dict = PrintCouplings(z2_model, include_sites=tests_sites)
    couplings_to_tests_sites = [(13, bond_sign * x_nn_hopping), (15, bond_sign * x_nn_hopping),
                                (25, bond_sign * y_nn_hopping), (21, bond_sign * y_nn_hopping),
                                (11, bond_sign * nnn_hopping), (17, bond_sign * nnn_hopping),
                                (5, bond_sign * nnn_hopping)]
    expected_couplings_dict = AddCouplingsToZ2ModelDict(tests_sites, couplings_to_tests_sites, zeta)
    TestDictsAreCompatible(couplings_dict, expected_couplings_dict)

    # pi flux through the cylinder: on a 3x4 cylinder (periodic y), the bonds of site (x, y) = (1, 3) (MPS sites 14, 15)
    # that cross the y boundary change sign for flux = 1, written as (x, y) -> (x', y') with y' taken mod Ly = 4:
    #   NN  dr = (0, 1):  (1, 3) -> (1, 0)   (MPS sites 8, 9)
    #   NN  dr = (-1, 1): (1, 3) -> (0, 0)   (MPS sites 0, 1)
    #   NNN dr = (1, 1):  (1, 3) -> (2, 0)   (MPS sites 16, 17)
    #   NNN dr = (-1, 2): (1, 3) -> (0, 1)   (MPS sites 2, 3)
    cylinder_lat = BuildTriangularLattice(3, 4, FermionSite(conserve="N"), "finite",
                                          bc=("open", "periodic"), spinfull_fermions=True)
    seam_sites = [14, 15]
    for flux in (0, 1):
        cylinder_params = dict(model_params, lattice=cylinder_lat, flux=flux)
        cylinder_model = Z2MeanFieldModel(cylinder_params)
        seam_sign = -1 if flux == 1 else 1
        couplings_dict = PrintCouplings(cylinder_model, include_sites=seam_sites)
        couplings_to_seam_sites = [(9, seam_sign * bond_sign * y_nn_hopping), (13, bond_sign * y_nn_hopping),
                                   (1, seam_sign * bond_sign * x_nn_hopping), (21, bond_sign * x_nn_hopping),
                                   (23, bond_sign * x_nn_hopping), (7, bond_sign * x_nn_hopping),
                                   (17, seam_sign * bond_sign * nnn_hopping), (5, bond_sign * nnn_hopping),
                                   (3, seam_sign * bond_sign * nnn_hopping), (19, bond_sign * nnn_hopping)]
        expected_couplings_dict = AddCouplingsToZ2ModelDict(seam_sites, couplings_to_seam_sites, zeta)
        TestDictsAreCompatible(couplings_dict, expected_couplings_dict)

    CreateHamiltonianMatrixFromCouplingsList(z2_model, 30)
    fig, ax = plt.subplots()
    PlotLattice(cylinder_lat, ax)
    plt.show()


def TestFreeFermionsSpinCorrelations():
    from Gutzwiller import FreeFermionSpinCorrelations

    Lx, Ly = 6, 6
    spinfull_fermions = True

    site = FermionSite('N')
    triangular_lat = BuildTriangularLattice(Lx, Ly, site, "finite",
                                            ("open", "periodic"), "XC", spinfull_fermions)
    pi_flux_parameters = {"init_H_MPO": False, "monopole_Q": 0, "flux": 0.0,
                          "particle_hole": spinfull_fermions, "lattice": triangular_lat}
    C_x_exact, _ = CalculateExactCMatrixForPiFlux(0, pi_flux_parameters, model_type_dirac,
                                                  abs_magz=Lx*Ly)

    spin_spin_corr = FreeFermionSpinCorrelations(C_x_exact, pi_flux_parameters["particle_hole"])
    spin_triangular_lat = BuildTriangularLattice(Lx, Ly, site, "finite", ("open", "periodic"),
                                                 "XC")
    momentum_space = True
    fig, ax = plt.subplots(figsize=(6, 5))
    if momentum_space:
        ks, C_k = ComputeMomentumSpaceStructureFactor(spin_spin_corr, spin_triangular_lat)
        plot_structure_factor(ks, C_k, spin_triangular_lat, ax)
        lat_for_bz = BuildTriangularLattice(1, 1, site, "finite", ("open", "open"), "YC")
        lat_for_bz.plot_brillouin_zone(ax)
    else:
        ImshowMatrix(ax, fig, np.array([0.,1.]), np.array([0.,1.0]), spin_spin_corr, "X", "Y")

    plt.show()

    for i in range(spin_spin_corr.shape[0]):
        for j in range(spin_spin_corr.shape[1]):
            if i != j:
                assert(np.abs(spin_spin_corr[i,j] - 0.25) < 1e-14), "test failed - incorrect off diagonal term"
            else:
                assert(np.abs(spin_spin_corr[i,j] - 0.75) < 1e-14), "test failed - incorrect diagonal term"


def Test120State(Lx, Ly, geometry="YC"):
    from Main import getTriangularLatticeSpecielBzPoints

    fig, ax = plt.subplots()
    YC_lat = BuildTriangularLattice(1, 1, SpinHalfSite(None), "finite",
                              ("open", "open"), "YC")

    lat = BuildTriangularLattice(Lx, Ly, SpinHalfSite(None), "finite",
                              ("open", "periodic"), geometry)
    N = lat.N_sites
    psi = Generate120DegOrderedState(lat=lat, plot=False)
    spin_corr_x = CalculateSpinSpinCorrelations(psi)
    # spin_corr_x = np.loadtxt(code_dir + "../Meetings/spin_corr_x.csv")

    # b1, b2 = lat.reciprocal_basis
    ks, Sk = compute_structure_factor_grid(spin_corr_x, lat, wrap_displacements=True)

    # exit(1)

    if geometry == "XC":
        plot_structure_factor(ks, Sk, lat, ax=ax, mode='interpolate', n_tiles=1)
    else:
        plot_structure_factor(ks, Sk, lat, ax=ax, mode='voronoi', n_tiles=1)

    YC_lat.plot_brillouin_zone(ax, draw_points=False)
    plt.show()

    special_bz_points = getTriangularLatticeSpecielBzPoints()
    K, K_prime = special_bz_points["K"], special_bz_points["K_prime"]
    structure_factor_at_K = structure_factor(spin_corr_x, lat, K)
    structure_factor_at_K_prime = structure_factor(spin_corr_x, lat, K_prime)

    expected_max = ((1. / 4.) * N * (N / 3. - 1.) + (1. / 16.) * N * (2. * N / 3.) + 0.75 * N) / N
    expected_min = 0.5

    assert (np.abs(structure_factor_at_K_prime - expected_max) < 1e-14), "unexpected value for S in K point"
    assert (np.abs(structure_factor_at_K - expected_max) < 1e-14), "unexpected value for S in K point"

    if geometry != "XC":
        ks_minus_K_norm = np.linalg.norm(ks - K, axis=1)
        ks_minus_K_prime_norm = np.linalg.norm(ks - K_prime, axis=1)
        assert (np.min(ks_minus_K_norm) < 1e-14), "should have K point in k grid"
        assert (np.min(ks_minus_K_prime_norm) < 1e-14), "should have K' point in k grid"
        assert (np.abs(Sk[np.argmin(ks_minus_K_norm)] - expected_max) < 1e-14), "unexpected value for S in K point"
        assert (np.abs(Sk[np.argmin(ks_minus_K_prime_norm)] - expected_max) < 1e-14), "unexpected value for S in K' point"

    assert (np.abs(Sk[np.argmin(np.linalg.norm(ks, axis=1))] - expected_min) < 1e-14), \
        "unexpected value for S in Gamma point"

    print("Test finished succesfully")


def TestRandomStateCorrelations(geometry="YC", bc_MPS="finite"):
    from tenpy.algorithms.tebd import RandomUnitaryEvolution
    fig, ax = plt.subplots()
    Lx, Ly = 6, 6
    L = Lx * Ly
    spin_half = SpinHalfSite(conserve=None)
    psi = MPS.from_product_state([spin_half] * L, ["up", "down"] * (L // 2), bc=bc_MPS)
    options = dict(N_steps=1, trunc_params={'chi_max': 8}, dt=0.1)
    eng = RandomUnitaryEvolution(psi, options)
    eng.run()
    psi.canonical_form()
    lat = BuildTriangularLattice(Lx, Ly, SpinHalfSite(None), bc_MPS,
                                 ("periodic", "periodic"), geometry)
    spin_corr_x = CalculateSpinSpinCorrelations(psi)
    ks, Sk = compute_structure_factor_grid(spin_corr_x, lat, wrap_displacements=True)

    for kx in np.linspace(-pi, pi, 25):
        for ky in np.linspace(-pi, pi, 25):
            Kx, Ky = np.array([kx]), np.array([ky])
            _kx, _ky, sf_my_method = ComputeMomentumSpaceStructureFactor(spin_corr_x, lat, Kx=Kx, Ky=Ky,
                                                                         new_implementation=False)
            sf_claude = structure_factor(spin_corr_x, lat, np.array([kx, ky]))
            diff_between_methods = np.abs(sf_claude - sf_my_method)
            if(diff_between_methods > 1e-13):
                print(f"Found large diff between methods: {diff_between_methods}")
                exit(1)

    plot_structure_factor(ks, Sk, lat, ax=ax, mode='interpolate', n_tiles=1)
    YC_lat = BuildTriangularLattice(1, 1, SpinHalfSite(None), "finite",
                                    ("open", "open"), "YC")
    YC_lat.plot_brillouin_zone(ax, draw_points=False)
    plt.show()


def HelicalUpSpinonHoppings(model_type, Lx, Ly, flux, helical=True):
    """ hopping matrix of the up spinons of the triangular mean field ansatz on the finite (helical) YC cylinder """
    from Gutzwiller import TriangularGutzwillerSpec
    spec = TriangularGutzwillerSpec("YC", model_type, helical=helical)
    lat = spec.fermion_lattice(FermionSite(conserve="N"), Lx, Ly, True, "finite")
    model_params = spec.mean_field_params(flux, 0, True)
    model_params["lattice"] = lat
    # asserts hermiticity
    H = CreateHamiltonianMatrixFromCouplingsList(spec.mean_field_model(model_params), lat.N_sites,
                                                 dtype=np.complex128)
    return H[0::2, 0::2] # the chain index n = x Ly + y of the spin lattice


def TestHelicalCylinder():
    """
        The helical YC cylinder YCLy-1 (Gutzwiller.helical_bc_shift): (x, y + Ly) ~ (x + 1, y), a chain n = x Ly + y with
        nearest neighbor bonds n -> n + 1, n + Ly - 1, n + Ly only.
    """
    from Gutzwiller import TriangularGutzwillerSpec, helical_bc_shift
    from Main import model_type_Z2, GutzwillerCaseDirName
    from WaveFunctionProperties import minimum_image_displacements, triangular_plaquettes
    tol = 1e-12

    for Lx, Ly in [(4, 4), (4, 5), (6, 3)]:
        N = Lx * Ly
        chain_bonds = {d: [(n, n + d) for n in range(N - d)] for d in (1, Ly - 1, Ly)}

        # the spin lattice: the bonds of the chain, in both the finite and the infinite MPS
        spin_lat = BuildTriangularLattice(Lx, Ly, SpinHalfSite(None), "finite", ("open", helical_bc_shift))
        bonds = set()
        for u1, u2, dr in spin_lat.pairs["nearest_neighbors"]:
            mps_i, mps_j, _, _ = spin_lat.possible_couplings(u1, u2, dr)
            bonds |= {(min(i, j), max(i, j)) for i, j in zip(mps_i, mps_j)}
        assert bonds == set(sum(chain_bonds.values(), [])), "helical lattice bonds are not those of the chain"
        inf_lat = BuildTriangularLattice(Lx, Ly, SpinHalfSite(None), "infinite", ("periodic", helical_bc_shift))
        for u1, u2, dr in inf_lat.pairs["nearest_neighbors"]:
            mps_i, mps_j, _, _ = inf_lat.possible_couplings(u1, u2, dr)
            assert len(mps_i) == N and set(np.abs(np.asarray(mps_j) - np.asarray(mps_i))) <= {1, Ly - 1, Ly}

        # the Dirac pi flux ansatz: hermitian, flux 0 through up and pi through down triangles, also on the seam
        t = HelicalUpSpinonHoppings(model_type_dirac, Lx, Ly, 0.0)
        for d, ds in chain_bonds.items():
            assert all(abs(abs(t[i, j]) - 1) < tol for i, j in ds), f"missing pi flux hopping along d = {d}"
        assert np.sum(np.abs(t) > tol) == 2 * sum(len(ds) for ds in chain_bonds.values())
        loop = lambda path: np.prod([t[path[k], path[(k + 1) % len(path)]] for k in range(len(path))])
        for n in range(N - Ly - 1):
            assert abs(loop([n, n + Ly, n + 1]) - 1) < tol, f"up triangle at {n} should have zero flux"
            assert abs(loop([n + 1, n + Ly, n + Ly + 1]) + 1) < tol, f"down triangle at {n} should have pi flux"

        # threaded flux: once on each loop around the helix n -> n + 1 -> ... -> n + Ly -> n, as on the YC cylinder
        flux = 0.3
        t_flux = HelicalUpSpinonHoppings(model_type_dirac, Lx, Ly, flux)
        around = lambda t, path: np.prod([t[path[k], path[k + 1]] for k in range(len(path) - 1)]) * t[path[-1], path[0]]
        for n in range(N - Ly):
            path = list(range(n, n + Ly + 1))
            assert abs(around(t_flux, path) / around(t, path) - np.exp(-1j * pi * flux)) < tol
        t_YC, t_YC_flux = (HelicalUpSpinonHoppings(model_type_dirac, Lx, Ly, f, helical=False) for f in (0.0, flux))
        path_YC = list(range(Ly, 2 * Ly))
        assert abs(around(t_YC_flux, path_YC) / around(t_YC, path_YC) - np.exp(-1j * pi * flux)) < tol

        # the Z2 ansatz is uniform, so its hoppings are translation invariant along the chain, except for the seam
        # sign of the vison (flux = 1)
        t_Z2 = HelicalUpSpinonHoppings(model_type_Z2, Lx, Ly, 0)
        for d, ds in chain_bonds.items():
            assert np.ptp([t_Z2[i, j] for i, j in ds]) < tol, f"Z2 hoppings along d = {d} are not uniform"

        # seam aware minimum image displacements and plaquettes
        rdisp = minimum_image_displacements(spin_lat, N)
        for d, ds in chain_bonds.items():
            for i, j in ds:
                assert abs(np.linalg.norm(rdisp[i, j]) - 1) < tol, f"bond {i}, {j} should have unit length"
        plaquettes = triangular_plaquettes(spin_lat)
        assert len(plaquettes) == 2 * (N - Ly) - 1
        for plaquette in plaquettes:
            i, j, k = plaquette["sites"]
            assert all(abs(np.linalg.norm(rdisp[a, b]) - 1) < tol for a, b in [(i, j), (j, k), (k, i)])

    # results directory, as generated from an input file (string parameters)
    dir_name = GutzwillerCaseDirName("r/", 2, 6, 1000, 0.0, "YC", "infinite", 0, model_type_dirac, 0.0, 0,
                                     helical="True")
    assert "_YC6-1_" in dir_name, dir_name
    assert "_YC_" in GutzwillerCaseDirName("r/", 2, 6, 1000, 0.0, "YC", "infinite", 0, model_type_dirac, 0.0, 0,
                                           helical="False")
    print("TestHelicalCylinder finished successfully")


def HelicalProjectedBondCorrelations(model_type, Ly, flux, virtual_parities, Lx=2, chi_max=600):
    """ <Sz_n Sz_n+d> for d = 1, Ly of the projected iMPS on the helical cylinder, for each virtual parity """
    from Gutzwiller import (TriangularGutzwillerSpec, GetFluxSlaterMPS, RescaleMPSForGutzwiller, iMPSAbrikosovPH,
                            svd_min_slater_default)
    trunc_par = {"chi_max": chi_max, "svd_min": svd_min_slater_default, "degeneracy_tol": 1e-12}
    psi_slater, _, _ = GetFluxSlaterMPS(TriangularGutzwillerSpec("YC", model_type, helical=True), Lx, Ly, True,
                                        FermionSite(conserve="N"), trunc_par, "infinite", 0, flux=flux)
    psi_slater.canonical_form()
    RescaleMPSForGutzwiller(psi_slater)
    correlations = {}
    for virtual_parity in virtual_parities:
        psi = psi_slater.copy()
        iMPSAbrikosovPH(psi, virtual_parity)
        psi.canonical_form()
        correlations[virtual_parity] = np.array([[np.real(psi.correlation_function("Sz", "Sz", sites1=[n],
                                                                                   sites2=[n + d])[0, 0])
                                                  for n in range(psi.L)] for d in (1, Ly)])
    return correlations


def TestHelicalProjectionTranslation(Ly=3, tol=1e-6):
    """
        On the helical cylinder, the shift by one site T maps the virtual parity sector p of the projected iMPS to 1 - p
        (each projected site changes 2 Sz of the left half by +-1), and for the Dirac pi flux ansatz also the spinon
        flux theta to theta + pi (neighboring loops around the helix differ by a pi flux rhombus). So a fixed sector
        is only invariant under a shift by two sites, and T relates the sectors:
            Z2:    <O>_(theta, p)(n) = <O>_(theta, 1 - p)(n + 1)
            Dirac: <O>_(theta, p)(n) = <O>_(theta + pi, 1 - p)(n + 1)
    """
    from Main import model_type_Z2
    shift = lambda corr: np.roll(corr, -1, axis=1)

    z2 = HelicalProjectedBondCorrelations(model_type_Z2, Ly, 0, (0, 1))
    assert np.max(np.abs(z2[0] - shift(z2[1]))) < tol, "Z2: T should map virtual parity 0 to 1"
    assert np.max(np.abs(z2[1] - np.roll(z2[1], -2, axis=1))) < tol, "Z2: a sector should be invariant under T^2"
    assert np.max(np.abs(z2[0] - z2[1])) > 1e3 * tol, "Z2: expected locally distinct sectors at this Ly"

    dirac_0 = HelicalProjectedBondCorrelations(model_type_dirac, Ly, 0.0, (0, 1))
    dirac_pi = HelicalProjectedBondCorrelations(model_type_dirac, Ly, 1.0, (0, 1))
    for p in (0, 1):
        assert np.max(np.abs(dirac_0[p] - shift(dirac_pi[1 - p]))) < tol, \
            f"Dirac: T should map (flux 0, virtual parity {p}) to (flux pi, virtual parity {1 - p})"
    print("TestHelicalProjectionTranslation finished successfully")


# ----------------------------------------------------------------------
# Z2{0}A nematic spin liquid (Iqbal et al., PRB 93, 144411): checks of the ansatz of Z2MeanFieldModelOptimalQSL
# ----------------------------------------------------------------------
# E/J1 of the optimized Z2{0}A state at J2 = J1 / 8 on the 32 x 32 torus (VMC, Sec. IV of Iqbal et al.)
IQBAL_Z2_ENERGY_J2_EIGHTH = -0.47729


def Z2BdGSpectrumAnalytic(model_params, Lx, Ly, flux=0, bond_sign=1):
    """
        Single particle spectrum of the uniform Z2 ansatz on the Lx x Ly YC torus (lattice basis a1 = (1, 0),
        a2 = (1/2, sqrt(3)/2)), in the particle-hole representation (c_up,k, h_k) of Eq. (10) of Iqbal et al.:
            H(k) = [[xi_k, D_k], [D_k, -xi_k]],  E_k = +- sqrt(xi_k^2 + D_k^2),
            xi_k = mu + 2 sum_dr chi_dr cos(k.dr),  D_k = zeta + 2 sum_dr Delta_dr cos(k.dr),
        dr over the 3 NN and 3 NNN bond directions (each bond once), with the bond amplitudes multiplied by bond_sign.
        flux = 1 makes the spinons antiperiodic around the cylinder, shifting the k_2 grid by half a step.
    """
    hoppings, pairings = model_params["hoppings"], model_params["pairings"]
    m1, m2 = np.meshgrid(np.arange(Lx), np.arange(Ly), indexing="ij")
    xi = model_params["mu"] * np.ones(m1.shape)
    D = model_params["zeta"] * np.ones(m1.shape)
    for dr in hoppings:
        k_dot_dr = 2 * pi * (m1 * dr[0] / Lx + (m2 + 0.5 * flux) * dr[1] / Ly)
        xi += 2 * bond_sign * hoppings[dr] * np.cos(k_dot_dr)
        D += 2 * bond_sign * pairings[dr] * np.cos(k_dot_dr)
    E = np.sqrt(xi ** 2 + D ** 2).ravel()
    return np.sort(np.concatenate([-E, E]))


def TestZ2MeanFieldSpectrum(sizes=((6, 6), (4, 8), (5, 4)), tol=1e-12):
    """
        Test 5: the single particle spectrum of Z2MeanFieldModel (through CreateHamiltonianMatrixFromCouplingsList, as
        used for the Slater MPS) on a YC torus equals the analytic BdG spectrum Z2BdGSpectrumAnalytic of Eq. (6), for
        both bond signs and both flux sectors. This checks the bond directions, the factors of 2 between bonds and on site
        terms, and the particle-hole signs of the hoppings, mu and the pairings. Also checks the spectrum is gapped, and
        that the two bond signs have different spectra (so they are not gauge equivalent: a gauge transformation, also a
        site dependent one, leaves the single particle spectrum invariant).
    """
    from Gutzwiller import Z2MeanFieldModel, Z2MeanFieldModelOptimalQSL

    for Lx, Ly in sizes:
        lat = BuildTriangularLattice(Lx, Ly, FermionSite(conserve="N"), "finite", bc=("periodic", "periodic"),
                                     spinfull_fermions=True)
        for flux in (0, 1):
            spectra = {}
            for bond_sign in (1, -1):
                model_params = Z2MeanFieldModelOptimalQSL(bond_sign, flux=flux)
                model_params["lattice"] = lat
                H = CreateHamiltonianMatrixFromCouplingsList(Z2MeanFieldModel(model_params), lat.N_sites,
                                                             dtype=np.complex128)
                e = np.linalg.eigvalsh(H)
                e_analytic = Z2BdGSpectrumAnalytic(Z2MeanFieldModelOptimalQSL(), Lx, Ly, flux, bond_sign)
                assert np.max(np.abs(e - e_analytic)) < tol, \
                    (f"Lx={Lx}, Ly={Ly}, flux={flux}, bond_sign={bond_sign}: spectrum differs from the analytic one "
                     f"by {np.max(np.abs(e - e_analytic)):.2e}")
                gap = 2 * np.min(np.abs(e))
                assert gap > 1e-2, f"Lx={Lx}, Ly={Ly}, flux={flux}, bond_sign={bond_sign}: gap {gap}"
                spectra[bond_sign] = e
            assert np.max(np.abs(spectra[1] - spectra[-1])) > 1e-2, \
                f"Lx={Lx}, Ly={Ly}, flux={flux}: the two bond signs have the same spectrum"

    # the 2D gap (min over a fine k grid) of both bond signs, for reference
    for bond_sign in (1, -1):
        e = Z2BdGSpectrumAnalytic(Z2MeanFieldModelOptimalQSL(), 300, 300, 0, bond_sign)
        print(f"bond_sign={bond_sign:+d}: 2D mean field gap 2 min|E_k| = {2 * np.min(np.abs(e)):.4f}, "
              f"bandwidth {np.max(e):.4f}")
    print("TestZ2MeanFieldSpectrum finished successfully")


def TestZ2NematicBond(tol=1e-12):
    """
        The nematic axis option of the Z2{0}A ansatz (Main.Z2_NEMATIC_BONDS):
            - the default (e2) is the bond assignment of Iqbal et al. as mapped before the option existed;
            - each choice puts chi_(1,1), Delta_(1,1) on its NN direction and chi_(1,-1), Delta_(1,-1) on the NNN
              direction perpendicular to it;
            - the single particle spectrum of Z2MeanFieldModel equals the analytic one for each choice (YC torus);
            - on the 2D lattice (L x L torus, mapped to itself by the 60 degree rotation) the three choices have the
              same spectrum, on the cylinder (Ly = 6, long Lx) different ones;
            - the dir name tag and the input checks.
    """
    from Gutzwiller import (Z2MeanFieldModel, Z2MeanFieldModelOptimalQSL, TriangularGutzwillerSpec)
    from Main import Z2_NEMATIC_BONDS, model_type_Z2, model_type_dirac, GutzwillerCaseDirName

    default = Z2MeanFieldModelOptimalQSL()
    assert default["hoppings"] == {(1, 0): 1.0, (-1, 1): 1.0, (0, 1): -2.6, (1, 1): 0.25, (-1, 2): 0.25, (-2, 1): -0.1}
    assert default["pairings"] == {(1, 0): 1.25, (-1, 1): 1.25, (0, 1): 1.5, (1, 1): 0.0, (-1, 2): 0.0, (-2, 1): 0.05}

    def physical(dr):
        return np.array([dr[0] + 0.5 * dr[1], sqrt(3) / 2 * dr[1]])

    for bond, (special_nn, special_nnn) in Z2_NEMATIC_BONDS.items():
        assert abs(np.dot(physical(special_nn), physical(special_nnn))) < tol
        params = Z2MeanFieldModelOptimalQSL(nematic_bond=bond)
        for dr in default["hoppings"]:
            is_nn = np.isclose(np.linalg.norm(physical(dr)), 1.0)
            special = dr == (special_nn if is_nn else special_nnn)
            expected_bond = ((0, 1) if is_nn else (-2, 1)) if special else ((1, 0) if is_nn else (1, 1))
            for amplitudes in ("hoppings", "pairings"):
                assert params[amplitudes][dr] == default[amplitudes][expected_bond], (bond, dr, amplitudes)

    for Lx, Ly in ((6, 6), (4, 6)):
        lat = BuildTriangularLattice(Lx, Ly, FermionSite(conserve="N"), "finite", bc=("periodic", "periodic"),
                                     spinfull_fermions=True)
        for bond in Z2_NEMATIC_BONDS:
            for flux in (0, 1):
                model_params = Z2MeanFieldModelOptimalQSL(flux=flux, nematic_bond=bond)
                model_params["lattice"] = lat
                H = CreateHamiltonianMatrixFromCouplingsList(Z2MeanFieldModel(model_params), lat.N_sites,
                                                             dtype=np.complex128)
                e_analytic = Z2BdGSpectrumAnalytic(Z2MeanFieldModelOptimalQSL(nematic_bond=bond), Lx, Ly, flux)
                assert np.max(np.abs(np.linalg.eigvalsh(H) - e_analytic)) < tol, (Lx, Ly, bond, flux)

    spectra_2d = [Z2BdGSpectrumAnalytic(Z2MeanFieldModelOptimalQSL(nematic_bond=bond), 24, 24)
                  for bond in Z2_NEMATIC_BONDS]
    assert all(np.max(np.abs(e - spectra_2d[0])) < 1e-10 for e in spectra_2d), \
        "the three nematic axes should have the same 2D spectrum"
    spectra_cyl = {bond: Z2BdGSpectrumAnalytic(Z2MeanFieldModelOptimalQSL(nematic_bond=bond), 120, 6)
                   for bond in Z2_NEMATIC_BONDS}
    for bond, e in spectra_cyl.items():
        print(f"nematic bond {bond}: YC6 mean field gap 2 min|E_k| = {2 * np.min(np.abs(e)):.4f}")
    # e1 and e2 - e1 are mirror images under the reflection about the e2 axis (around the cylinder), which maps the
    # cylinder to itself (Ly divides Lx): the same spectrum. e2, the special bond around the cylinder, differs.
    assert np.max(np.abs(spectra_cyl["e1"] - spectra_cyl["e2-e1"])) < 1e-10
    assert np.max(np.abs(spectra_cyl["e2"] - spectra_cyl["e1"])) > 1e-2

    base = ("r/", 24, 6, 1000, 0.0, "YC", "finite", 0, model_type_Z2, 0.0, 0)
    assert GutzwillerCaseDirName(*base) == GutzwillerCaseDirName(*base, z2_nematic_bond="e2")
    assert GutzwillerCaseDirName(*base, z2_nematic_bond="e2-e1") == \
        GutzwillerCaseDirName(*base)[:-1] + "_nem_e2-e1/"
    assert TriangularGutzwillerSpec("YC", model_type_Z2, z2_nematic_bond="e1").case_dir(
        "r/", 24, 6, 1000, 0.0, "finite", 0, 0.0, 0).endswith("_nem_e1/")
    for bad_args in (("YC", model_type_Z2, 1, False, None, 0.0, 1.0, "e3"),
                     ("YC", model_type_dirac, 1, False, None, 0.0, 1.0, "e1")):
        try:
            TriangularGutzwillerSpec(*bad_args)
        except AssertionError:
            continue
        raise AssertionError(f"TriangularGutzwillerSpec{bad_args} should be rejected")
    print("TestZ2NematicBond finished successfully")


def ProjectedZ2MPS(Lx, Ly, bc_MPS, flux=0, bond_sign=1, chi_max=1000, virtual_parity=0, svd_min=None):
    """
        The Gutzwiller projected Z2{0}A state of the Gutzwiller pipeline (SpinonMeanFieldGutzwillerProjection, without
        its outputs) on the YC cylinder, and the spin lattice of the MPS. svd_min None: svd_min_slater_default.
    """
    import temfpy.gutzwiller as gutz
    from Gutzwiller import (TriangularGutzwillerSpec, GetFluxSlaterMPS, RescaleMPSForGutzwiller, iMPSAbrikosovPH,
                            svd_min_slater_default)
    from Main import model_type_Z2

    spec = TriangularGutzwillerSpec("YC", model_type_Z2, z2_bond_sign=bond_sign)
    svd_min = svd_min_slater_default if svd_min is None else svd_min
    trunc_par = {"chi_max": chi_max, "svd_min": svd_min, "degeneracy_tol": 1e-12}
    psi, _, fermion_lat = GetFluxSlaterMPS(spec, Lx, Ly, True, FermionSite(conserve="N"), trunc_par, bc_MPS, 0,
                                           flux=flux)
    psi.canonical_form()
    RescaleMPSForGutzwiller(psi)
    if bc_MPS == "finite":
        gutz.abrikosov_ph(psi, inplace=True)
    else:
        iMPSAbrikosovPH(psi, virtual_parity)
    Lx, Ly = fermion_lat.Ls
    spin_lat = spec.spin_lattice(SpinHalfSite(conserve="Sz"), Lx, Ly, bc_MPS, fermion_lat.boundary_conditions)
    assert spin_lat.N_sites == psi.L
    assert abs(psi.overlap(psi) - 1.0) < 1e-7
    return psi, spin_lat


def BondAverages(corr, lat, pairs_key):
    """ {dr: mean of corr[i, j] over the bonds i -> i + dr of lat.pairs[pairs_key]} (finite lattice) """
    averages = {}
    for u1, u2, dr in lat.pairs[pairs_key]:
        mps_i, mps_j, _, _ = lat.possible_couplings(u1, u2, dr)
        averages[tuple(int(d) for d in dr)] = np.mean(corr[mps_i, mps_j])
    return averages


def TestZ2ProjectedStateSymmetries(Lx=4, Ly=4, chi_max=1000, tol=1e-3):
    """
        Test 4: symmetries of the projected Z2{0}A state on the finite YC cylinder (open along x), for both bond signs
        and both flux sectors:
            - spin SU(2): <S_tot^2> = 0 and <SxSx> = <SzSz> on every pair (the ansatz is a singlet),
            - translation around the cylinder T: (x, y) -> (x, y + 1),
            - the nematic reflection R about the special NN bond direction a2 (the 60 degree bond of Iqbal et al.):
              (x, y) -> (Lx - 1 - x, y + x), mapping the NN bonds (1, 0) <-> (-1, 1), (0, 1) -> (0, 1) and the NNN
              bonds (1, 1) <-> (-1, 2), (-2, 1) -> (2, -1). A wrong assignment of the bond classes breaks R.
        The bond averages are printed: the special bonds (0, 1) and (-2, 1) differ from the others (nematicity), but on
        this small cluster not necessarily by much (e.g. NN for bond_sign = -1, flux = 0), so it is not asserted.
        T and R map the open cylinder to itself, so they are exact symmetries also at the edges.
        tol: the Slater MPS truncation (svd_min_slater_default = 5e-7, chi 166 on 4 x 4) breaks them at ~1e-4
        (<S_tot^2> ~ 1e-5); svd_min = 1e-8 (chi 242) is exact to ~1e-11 but makes temfpy C_to_MPS ~50 times slower. A
        wrong sign or bond class breaks them at ~1e-1.
    """
    from WaveFunctionProperties import CalculateSpinSpinCorrelationComponents

    for bond_sign in (1, -1):
        for flux in (0, 1):
            psi, lat = ProjectedZ2MPS(Lx, Ly, "finite", flux=flux, bond_sign=bond_sign, chi_max=chi_max)
            corr = {key: np.real(value) for key, value in
                    CalculateSpinSpinCorrelationComponents(psi, lat).items()}
            total = corr["total"]
            case = f"bond_sign={bond_sign:+d}, flux={flux}"

            S_tot_squared = np.sum(total)
            assert abs(S_tot_squared) < tol, f"{case}: <S_tot^2> = {S_tot_squared}"
            assert np.max(np.abs(corr["xx"] - corr["longitudinal"])) < tol, f"{case}: <SxSx> != <SzSz>"

            T = np.array([lat.lat2mps_idx((x, (y + 1) % Ly, u)) for x, y, u in
                          (lat.mps2lat_idx(i) for i in range(lat.N_sites))])
            R = np.array([lat.lat2mps_idx((Lx - 1 - x, (y + x) % Ly, u)) for x, y, u in
                          (lat.mps2lat_idx(i) for i in range(lat.N_sites))])
            for name, perm in [("translation around the cylinder", T), ("nematic reflection", R)]:
                asym = np.max(np.abs(total[np.ix_(perm, perm)] - total))
                assert asym < tol, f"{case}: not invariant under the {name}, max deviation {asym:.2e}"

            nn = BondAverages(total, lat, "nearest_neighbors")
            nnn = BondAverages(total, lat, "next_nearest_neighbors")
            assert abs(nn[(1, 0)] - nn[(-1, 1)]) < tol and abs(nnn[(1, 1)] - nnn[(-1, 2)]) < tol
            print(f"{case}: <S.S> NN (1,0),(-1,1): {nn[(1, 0)]:.5f}, (0,1): {nn[(0, 1)]:.5f} | "
                  f"NNN (1,1),(-1,2): {nnn[(1, 1)]:.5f}, (-2,1): {nnn[(-2, 1)]:.5f} | max chi {max(psi.chi)}")
    print("TestZ2ProjectedStateSymmetries finished successfully")


def Z2CylinderEnergyVsIqbal(Lys=(4, 6), Lx=2, fluxes=(0, 1), bond_signs=(1, -1), chi_max=2000, J2=0.125,
                            E_reference=IQBAL_Z2_ENERGY_J2_EIGHTH, tol=None):
    """
        Test 1: the J1-J2 energy per site of the projected Z2{0}A iMPS on YC cylinders of circumference Ly, for each
        flux sector and bond sign, compared with the 2D VMC energy of Iqbal et al. (-0.47729 at J2 = 1/8). The state is
        gapped, so the energy of both flux sectors should approach the 2D value with Ly for the bond sign that reproduces
        their state; but the mean field gap is small (2 min|E_k| ~ 0.07 of a bandwidth ~ 10, TestZ2MeanFieldSpectrum),
        so the convergence in Ly can be slow, and the flux sectors differ a lot at Ly = 4. If tol is given, asserts
        that bond_sign = +1 is within tol of E_reference at the largest Ly, in the lower flux sector.
        Cost: ~6 minutes per (flux, bond_sign) at Ly = 4 (chi ~ 1000). Returns {(Ly, flux, bond_sign): E}.
    """
    from Main import calculateGutzwillerEnergiesJ1J2

    energies = {}
    for Ly in Lys:
        for flux in fluxes:
            for bond_sign in bond_signs:
                psi, lat = ProjectedZ2MPS(Lx, Ly, "infinite", flux=flux, bond_sign=bond_sign, chi_max=chi_max)
                E = calculateGutzwillerEnergiesJ1J2(psi, lat, [J2])[0]
                energies[(Ly, flux, bond_sign)] = E
                print(f"Ly={Ly}, flux={flux}, bond_sign={bond_sign:+d}: E={E:.6f} "
                      f"(E - E_Iqbal = {E - E_reference:+.6f}), max chi {max(psi.chi)}", flush=True)

    print(f"\nJ2={J2}, reference E_Iqbal = {E_reference} (32 x 32 torus)")
    print("Ly  flux  " + "  ".join(f"bond_sign={s:+d}" for s in bond_signs))
    for Ly in Lys:
        for flux in fluxes:
            print(f"{Ly:<3d} {flux:<4d}  " + "  ".join(f"{energies[(Ly, flux, s)]:12.6f}" for s in bond_signs))
    if tol is not None:
        E = min(energies[(max(Lys), flux, 1)] for flux in fluxes)
        assert abs(E - E_reference) < tol, f"bond_sign=+1 at Ly={max(Lys)}: E={E}, E_Iqbal={E_reference}"
    return energies


def PiFluxMeanFieldHamiltonian(Lx, Ly, bc, flux, nnn_hopping=0.0, monopole_Q=0, circ_hopping=1.0):
    """
        (lat, H0, H) of the Dirac pi flux mean field model on the spinfull YC lattice (particle-hole representation),
        with the hopping circ_hopping on the e2 bonds: H0 without and H with the nematic NNN hopping nnn_hopping
        (MonopoleCondensatePiFluxModel.AddNNNHopping).
    """
    from Gutzwiller import MonopoleCondensatePiFluxModel
    lat = BuildTriangularLattice(Lx, Ly, FermionSite(conserve="N"), "finite", bc=list(bc), geometry="YC",
                                 spinfull_fermions=True)

    def H_of(t2):
        model = MonopoleCondensatePiFluxModel({"lattice": lat, "flux": flux, "init_H_MPO": False,
                                               "monopole_Q": monopole_Q, "particle_hole": True,
                                               "circ_hopping": circ_hopping, "nnn_hopping": t2})
        return CreateHamiltonianMatrixFromCouplingsList(model, lat.N_sites, dtype=np.complex128)

    H0 = H_of(0.0)
    H = H_of(nnn_hopping) if nnn_hopping != 0.0 else H0
    return lat, H0, H


def TestPiFluxNNNTriangleFluxes(tol=1e-12):
    """
        Test of the nematic NNN hopping of the Dirac pi flux ansatz (AddNNNHopping): the NNN hopping is nonzero only on
        the NNN pairs e1 + e2 and 2 e2 - e1 (4 per bulk site of each spin block), none on e2 - 2 e1, and of each of
        their NNN rhombi (i, k, j, k') the triangle through the site k of path_steps carries no flux, the other one pi:
        for the up spinons H_ik H_kj H_ji = nnn_hopping and H_ik' H_k'j H_ji = -nnn_hopping, for the down holes (-conj
        of the down spinons) the opposite signs. On open and periodic cylinders, flux 0 / pi through the cylinder, and
        both signs of the NNN hopping.
    """
    from Gutzwiller import YCSiteIndex
    path_steps = {(1, 1): (1, 0), (-1, 2): (0, 1)}  # NNN bond dr -> its first NN step k - i
    cases = [(8, 6, ("periodic", "periodic"), 0.0), (8, 6, ("periodic", "periodic"), 1.0),
             (6, 8, ("open", "periodic"), 0.0), (6, 8, ("open", "periodic"), 1.0)]
    for Lx, Ly, bc, flux in cases:
        for nnn_hopping in (0.1, -0.3):
            lat, H0, H = PiFluxMeanFieldHamiltonian(Lx, Ly, bc, flux, nnn_hopping)
            monopole_Q = 0
            H_nnn = H - H0
            n_checked = 0
            nnn_pairs = set()
            for i in range(lat.N_sites):
                x, y, u = lat.mps2lat_idx(i)
                spin_sign = 1 if u == 0 else -1  # u = 1: the particle-hole transformed down spins
                j_special = YCSiteIndex(lat, x - 2, y + 1, u)
                assert j_special is None or abs(H_nnn[i, j_special]) < tol, "NNN hopping on e2 - 2 e1"
                for dr, d1 in path_steps.items():
                    d1_other = (dr[0] - d1[0], dr[1] - d1[1])  # the other corner of the rhombus i, k, j, k'
                    j = YCSiteIndex(lat, x + dr[0], y + dr[1], u)
                    k = YCSiteIndex(lat, x + d1[0], y + d1[1], u)
                    k_other = YCSiteIndex(lat, x + d1_other[0], y + d1_other[1], u)
                    if j is None or k is None or k_other is None:
                        continue
                    nnn_pairs.update({(i, j), (j, i)})
                    loop_path = H[i, k] * H[k, j] * H[j, i]
                    loop_other = H[i, k_other] * H[k_other, j] * H[j, i]
                    assert abs(loop_path - spin_sign * nnn_hopping) < tol, \
                        (f"Lx={Lx}, Ly={Ly}, bc={bc}, flux={flux}, Q={monopole_Q}, t2={nnn_hopping}: site {(x, y, u)} "
                         f"dr={dr}, path triangle product {loop_path}")
                    assert abs(loop_other + spin_sign * nnn_hopping) < tol, \
                        (f"Lx={Lx}, Ly={Ly}, bc={bc}, flux={flux}, Q={monopole_Q}, t2={nnn_hopping}: site {(x, y, u)} "
                         f"dr={dr}, other triangle product {loop_other}")
                    n_checked += 1
            nonzero = {(i, j) for i, j in zip(*np.nonzero(np.abs(H_nnn) > tol))}
            assert nonzero <= nnn_pairs, f"NNN hopping on non NNN pairs: {sorted(nonzero - nnn_pairs)[:5]}"
            assert np.max(np.abs(H_nnn[0::2, 1::2])) < tol, "NNN hopping mixes the spin blocks"
            if bc[0] == "periodic":
                assert n_checked == 2 * lat.N_sites
                assert np.all(np.sum(np.abs(H_nnn) > tol, axis=1) == 4), "a site without its 4 NNN bonds"
    print("TestPiFluxNNNTriangleFluxes finished successfully")


def PiFluxBlochSpectrum(Lx, Ly, flux, nnn_hopping=0.0, circ_hopping=1.0):
    """
        Up spinon spectrum of the Dirac pi flux ansatz on the periodic Lx x Ly YC torus (Lx even), from the 2 x 2 Bloch
        Hamiltonian of the two column sublattices s = x mod 2, in the gauge (written out here, not read off the code)
        H_{r, r + dr} = h_dr(s) of the up block:
            NN:  (1, 0): 1,  (0, 1): circ_hopping (-1)^(s+1),  (-1, 1): (-1)^s
            NNN: t2 times (1, 1): (-1)^s,  (-1, 2): -1,  (-2, 1): 0  (the nematic NNN hopping, AddNNNHopping)
        flux = 1 (pi through the cylinder) shifts the k_2 grid by half a step.
        H(k)_{s, s'} = sum_dr h_dr(s) exp(i k.dr) over s' = s + dr_x mod 2, plus h.c.; k.dr = k1 dr_x + k2 dr_y with
        k1 = 2 pi m / Lx, m in [0, Lx / 2) (the reduced zone of the doubled unit cell), k2 = 2 pi (n + flux / 2) / Ly.
    """
    assert Lx % 2 == 0
    hops = {(1, 0): lambda s: 1.0, (0, 1): lambda s: circ_hopping * (-1) ** (s + 1), (-1, 1): lambda s: (-1) ** s,
            (1, 1): lambda s: nnn_hopping * (-1) ** s, (-1, 2): lambda s: -nnn_hopping}
    energies = []
    for m in range(Lx // 2):
        for n in range(Ly):
            k1, k2 = 2 * pi * m / Lx, 2 * pi * (n + flux / 2) / Ly
            Hk = np.zeros((2, 2), dtype=np.complex128)
            for dr, h in hops.items():
                for s in (0, 1):
                    term = h(s) * np.exp(1j * (k1 * dr[0] + k2 * dr[1]))
                    Hk[s, (s + dr[0]) % 2] += term
                    Hk[(s + dr[0]) % 2, s] += np.conj(term)
            energies.extend(np.linalg.eigvalsh(Hk))
    return np.sort(energies)


def _AssertSpectrumIsBloch(H, Lx, Ly, flux, tol, nnn_hopping=0.0, circ_hopping=1.0):
    """ the up spinon spectrum of H is PiFluxBlochSpectrum, the down hole spectrum minus it; returns the up spectrum """
    e_up = np.linalg.eigvalsh(H[0::2, 0::2])
    e_hole = np.linalg.eigvalsh(H[1::2, 1::2])
    e_bloch = PiFluxBlochSpectrum(Lx, Ly, flux, nnn_hopping, circ_hopping)
    assert np.max(np.abs(e_up - e_bloch)) < tol, \
        (f"Lx={Lx}, Ly={Ly}, flux={flux}, t2={nnn_hopping}, t_circ={circ_hopping}: spectrum differs from the Bloch "
         f"one by {np.max(np.abs(e_up - e_bloch)):.2e}")
    assert np.max(np.abs(e_hole + e_up[::-1])) < tol, "the hole spectrum is not minus the up one"
    return e_up


def TestPiFluxNNNBlochSpectrum(tol=1e-11):
    """
        Test of the NNN hopping of the Dirac pi flux ansatz: on periodic YC tori the up spinon spectrum of the model
        (CreateHamiltonianMatrixFromCouplingsList with nnn_hopping) equals the Bloch spectrum PiFluxBlochSpectrum,
        which pins the gauge and the sign convention of nnn_hopping, and the down holes have minus that spectrum.
        Also checks that the k2 = 0, pi bands of the gapped sector of Ly = 2 mod 4 stay flat with the NNN hopping, at
        +-2 sqrt(t_circ^2 + (1 - t2)^2): there d(k) = (2 (1 - t2) cos k1, 2 (1 - t2) sin k1, -+2 t_circ).
    """
    for Lx, Ly in ((8, 6), (10, 8), (6, 10)):
        for flux in (0.0, 1.0):
            for nnn_hopping, circ_hopping in ((0.0, 1.0), (0.1, 1.0), (-0.23, 1.0), (0.17, 0.6)):
                _, _, H = PiFluxMeanFieldHamiltonian(Lx, Ly, ("periodic", "periodic"), flux, nnn_hopping,
                                                     circ_hopping=circ_hopping)
                _AssertSpectrumIsBloch(H, Lx, Ly, flux, tol, nnn_hopping=nnn_hopping, circ_hopping=circ_hopping)

    # flat bands: the k2 = 0, pi channels of the gapped sector of Ly = 6 (flux 0), Lx / 2 states each per sign
    Lx, Ly = 20, 6
    for nnn_hopping, circ_hopping in ((0.0, 1.0), (0.1, 1.0), (-0.3, 0.7)):
        e = PiFluxBlochSpectrum(Lx, Ly, 0.0, nnn_hopping, circ_hopping)
        e_flat = 2 * np.sqrt(circ_hopping ** 2 + (1 - nnn_hopping) ** 2)
        for sign in (1, -1):
            assert np.sum(np.abs(e - sign * e_flat) < 1e-9) >= Lx, f"t2={nnn_hopping}: no flat band at {sign * e_flat}"
    print("TestPiFluxNNNBlochSpectrum finished successfully")


def TestPiFluxCircumferenceAnisotropy(tol=1e-11):
    """
        Test of the hopping anisotropy of the Dirac pi flux ansatz (circ_hopping on the e2 bonds around the YC
        cylinder): on periodic YC tori the up spinon spectrum of the model equals the Bloch spectrum PiFluxBlochSpectrum
        with the e2 hopping scaled, and the down holes have minus that spectrum. The Dirac nodes at k2 = +-pi/2 do not
        move with the anisotropy, so the zero modes of the sectors whose k2 grid hits them (and k1 grid, Lx = 0 mod 4)
        are there for every circ_hopping. On an open cylinder the e2 bonds have magnitude circ_hopping, the e1 and
        e2 - e1 bonds 1.
    """
    from Gutzwiller import YCSiteIndex
    for Lx, Ly in ((8, 6), (10, 8), (6, 10), (8, 8)):
        for flux in (0.0, 1.0):
            n_zero_modes = {}
            for circ_hopping in (1.0, 0.5, 0.2, 1.7):
                _, _, H = PiFluxMeanFieldHamiltonian(Lx, Ly, ("periodic", "periodic"), flux,
                                                     circ_hopping=circ_hopping)
                e_up = _AssertSpectrumIsBloch(H, Lx, Ly, flux, tol, circ_hopping=circ_hopping)
                n_zero_modes[circ_hopping] = int(np.sum(np.abs(e_up) < 1e-9))
            assert len(set(n_zero_modes.values())) == 1, \
                f"Lx={Lx}, Ly={Ly}, flux={flux}: zero modes change with the anisotropy {n_zero_modes}"
            # nodes at k1 = pi/2 (m = Lx/4) and k2 = pi/2 (n + flux/2 = Ly/4)
            nodes_on_grid = (Lx % 4 == 0) and ((Ly / 4 - flux / 2) % 1 == 0)
            assert (n_zero_modes[1.0] > 0) == nodes_on_grid, \
                f"Lx={Lx}, Ly={Ly}, flux={flux}: {n_zero_modes[1.0]} zero modes"

    Lx, Ly, circ_hopping = 6, 6, 0.4
    lat, _, H = PiFluxMeanFieldHamiltonian(Lx, Ly, ("open", "periodic"), 1.0, circ_hopping=circ_hopping)
    for i in range(lat.N_sites):
        x, y, u = lat.mps2lat_idx(i)
        for dr, magnitude in (((1, 0), 1.0), ((0, 1), circ_hopping), ((-1, 1), 1.0)):
            j = YCSiteIndex(lat, x + dr[0], y + dr[1], u)
            if j is not None:
                assert abs(abs(H[i, j]) - magnitude) < tol, f"site {(x, y, u)}, bond {dr}: |H_ij| = {abs(H[i, j])}"
    print("TestPiFluxCircumferenceAnisotropy finished successfully")


def StaticCorrelationsTests():
    Test120State(6, 6)
    Test120State(9, 9)
    Test120State(6, 3, "XC")
    Test120State(9, 4, "XC")
    TestRandomStateCorrelations(bc_MPS="infinite")
    TestRandomStateCorrelations()


if __name__ == "__main__":
    TestPiFluxNNNTriangleFluxes()
    TestPiFluxNNNBlochSpectrum()
    TestPiFluxCircumferenceAnisotropy()
    TestZ2MeanFieldSpectrum()
    TestZ2NematicBond()
    TestZ2ProjectedStateSymmetries()
    TestHelicalCylinder()
    TestHelicalProjectionTranslation()
    TestZ2MeanFieldModel()