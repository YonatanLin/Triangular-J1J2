"""
    The NN singlet pairing nn_pairing of the nematic Z2{pi}B ansatz (MonopoleCondensatePiFluxModel.AddNNPairing, Lu's
    nematic No. 18; derivation in PSG/nematic_nnn_hopping.pdf, PSG/nematic_psg.py part E):
    - the model puts +nn_pairing times the hopping sign on e1, -nn_pairing times it on e2 - e1, nothing on e2, with the
      hoppings, circ_hopping and nnn_pairing unchanged;
    - that pattern is the only real NN pairing of its PSG class (the one of nnn_pairing), and C6 forbids it;
    - its spectrum is the one built independently from Lu's PSG, and the closed form of the pdf, whose zeros are the Dirac
      nodes +-M/2, the lines k.a2 = +-pi/2 at nn_pairing = 1, and more nodes for 1 < nn_pairing < sqrt(1 + 2 b^2);
    - flux pi through the cylinder flips the bonds crossing the y boundary;
    - it is accepted only for the Z2{pi}B model type on the non helical YC cylinder, at flux 0 or pi;
    - the pipeline: dir name, cluster input, the C matrix, a finite projection, no factorized projection.
"""
import itertools

import matplotlib
matplotlib.use("Agg")  # the projection draws figures: no window
import numpy as np
import pytest
from tenpy.networks.site import FermionSite

import Gutzwiller as G
from Gutzwiller import (TriangularGutzwillerSpec, MonopoleCondensatePiFluxModel, CreateHamiltonianMatrixFromCouplingsList,
                        PI_FLUX_NN_PAIRING_SIGNS, PI_FLUX_NNN_PAIRING_SIGNS)
from Main import model_type_dirac, model_type_Z2, model_type_Z2_pi_A, model_type_Z2_pi_B
from PSG import nematic_psg as psg

ZERO_NNN = {dr: (lambda x: 0 * x) for dr in psg.NNN}


def _torus(nn_pairing, circ_hopping=1.0, nnn_pairing=0.0):
    """ H of the pipeline's model on the periodic torus of psg, basis (up spinons, down holes) in the order psg.SITES """
    spec = TriangularGutzwillerSpec("YC", model_type_Z2_pi_B, nn_pairing=nn_pairing, circ_hopping=circ_hopping,
                                    nnn_pairing=nnn_pairing)
    lat = spec.fermion_lattice(FermionSite("N"), psg.L, psg.L, True, "finite", bc=("periodic", "periodic"))
    model = spec.mean_field_model(dict(spec.mean_field_params(0, 0, True), lattice=lat))
    H = CreateHamiltonianMatrixFromCouplingsList(model, lat.N_sites, dtype=np.complex128)
    order = np.array([lat.lat2mps_idx((x, y, u)) for u in (0, 1) for x, y in psg.SITES])
    return H[np.ix_(order, order)]


@pytest.mark.parametrize("r, b, d", [(0.4, 1.0, 0.0), (1.2, 0.77, 0.0), (-0.7, 0.9, 0.3)])
def test_model_is_the_psg_pattern(r, b, d):
    nnn = {**psg.PAIRING_18["NNN pair"], **psg.PAIRING_18["NNN special"]}
    D = r * psg.torus_matrix(psg.PAIRING_18["NN"]) + d * psg.torus_matrix(nnn)
    assert np.allclose(_torus(r, b, d), psg.nambu(psg.explicit_hoppings(1.0, b, 0.0, ZERO_NNN), D), rtol=0, atol=1e-13)


def test_pattern_is_the_unique_one_and_breaks_c6():
    t = psg.explicit_hoppings(1.0, 1.0, 0.0, ZERO_NNN)
    gauges = {g: psg.gauge_signs(t, psg.permutation(g)) for g in psg.YC_MOVES}
    # one NN pairing in the class (sigma_c, I) = (+1, -1), which holds the nnn_pairing pattern of the code too
    bonds, null = psg.symmetric_pairings(gauges, 1, -1, psg.NN)
    assert null.shape[0] == 1
    v = null[0] / null[0][bonds.index((psg.SITE[(0, 0)], psg.SITE[(1, 0)]))]
    pattern = psg.column_parity_pattern(bonds, v, psg.NN)
    for dr in psg.NN:
        expected = tuple(int(PI_FLUX_NN_PAIRING_SIGNS[dr](np.array(x))) if dr in PI_FLUX_NN_PAIRING_SIGNS else 0
                         for x in (0, 1))
        assert np.allclose(pattern[dr], expected)
    bonds, null = psg.symmetric_pairings(gauges, 1, -1, psg.NNN)
    w = np.array([PI_FLUX_NNN_PAIRING_SIGNS[dr](np.array(x)) for x, _ in psg.SITES for dr in psg.NNN], dtype=float)
    assert np.allclose(null.T @ (null @ w), w)
    for lam6 in (1, -1):
        g6 = {g: (gauges[g][0], {"sigma_c": 1, "I": -1, "C6": lam6}.get(g, 1)) for g in gauges}
        assert psg.symmetric_real_hoppings(g6, psg.NEMATIC + ["C6"], psg.NN)[1].shape[0] == 0


@pytest.mark.parametrize("r, b, d", [(0.6, 1.0, 0.0), (1.2, 0.8, 0.0), (0.9, 1.1, 0.25)])
def test_spectrum_is_lus_nematic_18(r, b, d):
    """ the state built from Lu's own PSG, NN [1,0] = tau1 + r tau3, [1,1] = b tau1, NNN [2,1] = -d tau3,
        [1,-1] = d tau3 (the relative signs of the two gauges) """
    t1, t3 = psg.TAU[1], psg.TAU[3]
    H_lu = psg.lu_nematic_H(18, {(1, 0): t1 + r * t3, (1, 1): b * t1, (2, 1): -d * t3, (1, -1): d * t3})
    assert np.allclose(np.linalg.eigvalsh(_torus(r, b, d)), np.linalg.eigvalsh(H_lu), rtol=0, atol=1e-11)


@pytest.mark.parametrize("r, b", [(0.5, 1.0), (1.0, 0.8), (1.3, 0.8)])
def test_closed_form_spectrum(r, b):
    n = 2 * np.pi * np.arange(psg.L) / psg.L
    k1, k2 = np.meshgrid(n[:psg.L // 2], n)
    E2 = psg.e18_squared(k1, k2, b, r).ravel()
    assert np.min(E2) > -1e-12
    H = _torus(r, b)
    # each E^2 twice: +-E
    assert np.allclose(np.sort(np.repeat(E2, 2)), np.linalg.eigvalsh(H @ H), rtol=0, atol=1e-10)


def test_zeros_of_the_closed_form():
    k = np.linspace(0, 2 * np.pi, 41)
    for b in (0.77, 1.0):
        for r in (0.5, 1.2, 2.0):
            assert np.allclose([psg.e18_squared(np.pi / 2, s * np.pi / 2, b, r)[0] for s in (1, -1)], 0, atol=1e-12)
        assert np.allclose(psg.e18_squared(k, np.pi / 2, b, 1.0)[..., 0], 0, atol=1e-12)
        r = 1.2
        assert r < np.sqrt(1 + 2 * b ** 2)
        k1 = np.arcsin(np.sqrt((r ** 2 - 1) / (2 * b ** 2)))
        assert abs(psg.e18_squared(k1, 2 * k1 - np.pi / 2, b, r)[0]) < 1e-12


def test_flux_pi_flips_the_crossing_bonds():
    Hs = []
    for flux in (0, 1):
        spec = TriangularGutzwillerSpec("YC", model_type_Z2_pi_B, nn_pairing=0.4)
        lat = spec.fermion_lattice(FermionSite("N"), 6, 6, True, "finite")
        model = spec.mean_field_model(dict(spec.mean_field_params(flux, 0, True), lattice=lat))
        Hs.append(CreateHamiltonianMatrixFromCouplingsList(model, lat.N_sites, dtype=np.complex128))
    ys, us = np.array([lat.mps2lat_idx(i)[1:] for i in range(lat.N_sites)]).T
    crossing = np.abs(ys[:, None] - ys[None, :]) > 2  # bonds wrapping around the cylinder
    pairing = us[:, None] != us[None, :]
    assert np.allclose(np.abs(Hs[0][pairing & (np.abs(Hs[0]) > 1e-12)]), 0.4)
    assert np.any(np.abs(Hs[0][crossing & pairing]) > 0.3)
    assert np.allclose(Hs[1][crossing], -Hs[0][crossing]) and np.allclose(Hs[1][~crossing], Hs[0][~crossing])


def test_only_the_z2_pi_b_ansatz_accepts_it():
    for model_type in (model_type_dirac, model_type_Z2, model_type_Z2_pi_A):
        with pytest.raises(AssertionError, match="Z2{pi}B"):
            TriangularGutzwillerSpec("YC", model_type, nn_pairing=0.1)
    for kwargs in ({"geometry": "XC"}, {"geometry": "YC", "helical": True}):
        with pytest.raises(AssertionError, match="non helical\\) YC"):
            TriangularGutzwillerSpec(model_type=model_type_Z2_pi_B, nn_pairing=0.1, **kwargs)
    with pytest.raises(AssertionError, match="U\\(1\\) Dirac"):
        TriangularGutzwillerSpec("YC", model_type_Z2_pi_B, nn_pairing=0.1, nnn_hopping=0.1)
    # the model itself
    lat = TriangularGutzwillerSpec("YC", model_type_dirac).fermion_lattice(FermionSite("N"), 4, 4, True, "finite")
    base = {"init_H_MPO": False, "flux": 0.0, "monopole_Q": 0, "particle_hole": True, "lattice": lat, "nn_pairing": 0.1}
    for extra, match in (({"onsite_pairing": 0.2}, "different PSGs"), ({"nnn_hopping": 0.2}, "without pairing"),
                         ({"flux": 0.5}, "fluxes 0 and pi"), ({"monopole_Q": 1}, "monopole")):
        with pytest.raises(AssertionError, match=match):
            MonopoleCondensatePiFluxModel(dict(base, **extra))


def test_dir_name_and_its_checks():
    from Main import GutzwillerCaseDirName
    args = ("r/", 4, 6, 100, 1.0, "YC", "finite", 0)
    assert GutzwillerCaseDirName(*args, model_type_Z2_pi_B, 0, 0, nn_pairing=1.1, circ_hopping=0.8) == \
        "r/Z2piB_finite_Lx_4_Ly_6_chi_100_flux_1.0_YC_dnnn_0.0_dnn_1.1_tcirc_0.8/"
    # the names of the runs without it stay
    assert GutzwillerCaseDirName(*args, model_type_Z2_pi_B, 0, 0, nnn_pairing=0.3) == \
        "r/Z2piB_finite_Lx_4_Ly_6_chi_100_flux_1.0_YC_dnnn_0.3/"
    for model_type in (model_type_dirac, model_type_Z2_pi_A):
        with pytest.raises(AssertionError, match="Z2{pi}B"):
            GutzwillerCaseDirName(*args, model_type, 0, 0, nn_pairing=0.3)


def test_cluster_input_column():
    import ClusterInputConfigurations as CIC
    parser = CIC.build_parser(CIC.gutzwiller_input_params)
    required = ["--Lx", "2", "--Ly", "6", "--chi_max", "100", "--flux", "1", "--geometry", "YC", "--bc_MPS", "infinite",
                "--gs_manifold_index", "0", "--model_type", "Z2piB", "--norm_magz", "0", "--monopole_Q", "0",
                "--svd_min", "None"]
    assert vars(parser.parse_args(required))["nn_pairing"] == 0.0
    assert vars(parser.parse_args(required + ["--nn_pairing", "1.1"]))["nn_pairing"] == 1.1
    assert "nn_pairing" not in {p[0] for p in CIC.kagome_gutzwiller_input_params}


TRUNC = {"chi_max": 64, "svd_min": 1e-7, "degeneracy_tol": 1e-12}


def test_mean_field_state_half_filled_and_paired():
    """ the C matrix of the pipeline: a projector at half filling of the particle-hole representation with S^z = 0 on
        every site and no on-site pairing (both constraints on average; the densities of the open ends deviate from 1/2
        for the Dirac state too), with up spinon - down hole correlations """
    Cs = {}
    for r in (0.0, 0.5, 1.2):
        spec = TriangularGutzwillerSpec("YC", model_type_Z2_pi_B, nn_pairing=r)
        _, C, lat = G.GetFluxSlaterMPS(spec, 6, 6, True, FermionSite("N"), TRUNC, "finite", 0, flux=1.0, build_mps=False)
        assert np.max(np.abs(C @ C - C)) < 1e-10 and np.isclose(np.trace(C).real, lat.N_sites // 2)
        n = np.diag(C).real
        assert np.allclose(n[0::2] + n[1::2], 1.0) and np.max(np.abs(np.diag(C[0::2, 1::2]))) < 1e-10
        Cs[r] = C
    assert np.max(np.abs(Cs[0.0][0::2, 1::2])) < 1e-12
    assert np.max(np.abs(Cs[0.5][0::2, 1::2])) > 0.01 and np.max(np.abs(Cs[1.2][0::2, 1::2])) > 0.01


def _exact_projected_correlations(r, Lx, Ly, flux):
    """ <S_i . S_j> of the Gutzwiller projected state by summing over all S^z = 0 spin configurations: a spin up is an up
        spinon and a down hole, a spin down none, so the amplitude is the determinant of the filled orbitals on them """
    spec = TriangularGutzwillerSpec("YC", model_type_Z2_pi_B, nn_pairing=r)
    _, C, lat = G.GetFluxSlaterMPS(spec, Lx, Ly, True, FermionSite("N"), TRUNC, "finite", 0, flux=flux, build_mps=False)
    e, v = np.linalg.eigh(C)
    v = v[:, e > 0.5]
    N = lat.N_sites // 2
    psi = {}
    for ups in itertools.combinations(range(N), N // 2):
        psi[ups] = np.linalg.det(v[[2 * i + u for i in ups for u in (0, 1)]])
    norm = sum(abs(a) ** 2 for a in psi.values())
    corr = 0.75 * np.eye(N)
    for i, j in itertools.permutations(range(N), 2):
        val = 0.0
        for ups, a in psi.items():
            val += 0.25 * (1 if (i in ups) == (j in ups) else -1) * abs(a) ** 2
            if i in ups and j not in ups:   # (S+_i S-_j + h.c.) / 2, both terms by summing over the ordered pairs
                val += 0.5 * np.real(np.conj(psi[tuple(sorted(set(ups) - {i} | {j}))]) * a)
            elif j in ups and i not in ups:
                val += 0.5 * np.real(np.conj(psi[tuple(sorted(set(ups) - {j} | {i}))]) * a)
        corr[i, j] = val / norm
    return corr


def test_finite_projection_is_exact(tmp_path, monkeypatch):
    """ the temfpy projection, as a cluster job (results in the working directory), gives the correlations of the exactly
        projected state, which differ from the Dirac ones; the factorized projection refuses the pairing """
    import matplotlib.pyplot as plt
    monkeypatch.setattr(G, "local", False)
    corr = {}
    for r in (0.0, 1.2):
        run_dir = tmp_path / f"r_{r}"
        run_dir.mkdir()
        monkeypatch.chdir(run_dir)
        try:
            G.SpinonTriangularLatticeMeanFieldGutzwillerProjection(4, "YC", "finite", 0, "Z2piB", Lx=2, chi_max=300,
                                                                   nn_pairing=r, flux=1.0)
        finally:
            plt.close("all")
        corr[r] = np.loadtxt(run_dir / "spin_corr_x.csv", ndmin=2)
        exact = _exact_projected_correlations(r, 2, 4, 1.0)
        assert abs(np.sum(exact)) < 1e-10   # a spin singlet
        assert np.max(np.abs(corr[r] - exact)) < 1e-6
    assert np.max(np.abs(corr[1.2] - corr[0.0])) > 1e-2
    with pytest.raises(NotImplementedError, match="pairing"):
        G.SpinonTriangularLatticeMeanFieldGutzwillerProjection(4, "YC", "finite", 0, "Z2piB", Lx=2, chi_max=32,
                                                               nn_pairing=1.2, flux=1.0, gutz_method="factorized")
