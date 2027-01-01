"""
    The nematic NNN hopping nnn_hopping of the U(1) Dirac pi flux ansatz (MonopoleCondensatePiFluxModel.AddNNNHopping,
    Lu's nematic No. 12 together with circ_hopping; derivation in PSG/nematic_nnn_hopping.pdf, PSG/nematic_psg.py):
    - the model puts PI_FLUX_NNN_HOPPING_SIGNS on e1 + e2 and 2 e2 - e1, nothing on e2 - 2 e1, the holes -t;
    - that pattern is the only real NNN hopping that keeps T1, T2, the YC mirror and inversion projectively (with
      the gauge of the NN hoppings), and no NNN hopping keeps C6; the model with it keeps the nematic group, not C6;
    - flux pi through the cylinder flips the bonds crossing the y boundary, NNN ones included;
    - it is accepted only for the U(1) ansatz and Z2{pi}A (test_pi_flux_onsite_pairing.py): refused with the NN and NNN
      pairings, for the other pairing model types, on the helical / XC cylinders and with a monopole flux;
    - the mean field state stays U(1) (no up spinon - down hole correlations), changes with nnn_hopping, and goes
      through the cluster input, the dir name and the factorized projection.
"""
import matplotlib
matplotlib.use("Agg")  # the projection draws figures: no window
import numpy as np
import pytest
from tenpy.networks.site import FermionSite

import Gutzwiller as G
from Gutzwiller import (TriangularGutzwillerSpec, MonopoleCondensatePiFluxModel, CreateHamiltonianMatrixFromCouplingsList,
                        PI_FLUX_NNN_HOPPING_SIGNS)
from Main import model_type_dirac, model_type_Z2, model_type_Z2_pi_A, model_type_Z2_pi_B
from PSG import nematic_psg as psg

L = psg.L


def _torus(nnn_hopping, circ_hopping=1.0):
    """ (H, lat, up spinon block t, hole block) of the model on the periodic L x L torus, site order psg.SITES """
    spec = TriangularGutzwillerSpec("YC", model_type_dirac, nnn_hopping=nnn_hopping, circ_hopping=circ_hopping)
    lat = spec.fermion_lattice(FermionSite("N"), L, L, True, "finite", bc=("periodic", "periodic"))
    params = dict(spec.mean_field_params(0, 0, True), lattice=lat)
    H = CreateHamiltonianMatrixFromCouplingsList(spec.mean_field_model(params), lat.N_sites, dtype=np.complex128)
    up = np.array([lat.lat2mps_idx((x, y, 0)) for x, y in psg.SITES])
    ho = np.array([lat.lat2mps_idx((x, y, 1)) for x, y in psg.SITES])
    assert np.allclose(H[np.ix_(up, ho)], 0)
    return H, lat, H[np.ix_(up, up)], H[np.ix_(ho, ho)]


@pytest.mark.parametrize("c, b", [(0.3, 1.0), (-0.2, 0.7)])
def test_model_hoppings_are_the_psg_pattern(c, b):
    _, _, t, hole = _torus(c, b)
    assert np.allclose(t.imag, 0) and np.allclose(hole, -t)
    pattern = {dr: (PI_FLUX_NNN_HOPPING_SIGNS[dr] if dr in PI_FLUX_NNN_HOPPING_SIGNS else (lambda x: 0 * x))
               for dr in psg.NNN}
    assert np.allclose(t.real, psg.explicit_hoppings(1.0, b, c, pattern))


def test_pattern_is_the_unique_nematic_one():
    """ the null space of the PSG equations (psg.part_a) is one dimensional for the NNN bonds and is
        PI_FLUX_NNN_HOPPING_SIGNS, with C6 it is empty """
    out = psg.part_a()[0]
    assert out["dims"] == {"symmetric NN": 1, "symmetric NNN": 0, "nematic NN": 2, "nematic NNN": 1}
    table = out["nnn_pattern_even_odd_columns"]
    for dr in psg.NNN:
        expected = [float(PI_FLUX_NNN_HOPPING_SIGNS[dr](np.array(x))) if dr in PI_FLUX_NNN_HOPPING_SIGNS else 0.0
                    for x in (0, 1)]
        assert np.allclose(table[f"{dr}"], expected)


def test_model_keeps_the_nematic_group_not_c6():
    """ t_{g i, g j} = eps_g s_i s_j t_ij on all NN and NNN bonds for T1, T2, the mirror and I; for C6 only at c = 0 """
    for c, symmetric_c6 in ((0.0, True), (0.25, False)):
        t = _torus(c, 0.8 if c else 1.0)[2].real
        for g in psg.NEMATIC:
            assert psg.gauge_signs(t, psg.permutation(g)) is not None, g
        assert (psg.gauge_signs(t, psg.permutation("C6")) is not None) == symmetric_c6


def test_flux_pi_flips_the_crossing_bonds():
    spec = TriangularGutzwillerSpec("YC", model_type_dirac, nnn_hopping=0.4)
    Hs = []
    for flux in (0, 1):
        lat = spec.fermion_lattice(FermionSite("N"), 6, 6, True, "finite")
        params = dict(spec.mean_field_params(flux, 0, True), lattice=lat)
        Hs.append(CreateHamiltonianMatrixFromCouplingsList(spec.mean_field_model(params), lat.N_sites,
                                                           dtype=np.complex128))
    ys = np.array([lat.mps2lat_idx(i)[1] for i in range(lat.N_sites)])
    crossing = np.abs(ys[:, None] - ys[None, :]) > 2  # bonds wrapping around the cylinder (|dy| <= 2)
    assert np.any(np.abs(Hs[0][crossing]) > 0.3)  # NNN bonds among them
    assert np.allclose(Hs[1][crossing], -Hs[0][crossing]) and np.allclose(Hs[1][~crossing], Hs[0][~crossing])


def test_only_the_u1_and_z2_pi_a_ansatze_accept_it():
    for model_type in (model_type_Z2, model_type_Z2_pi_B):
        with pytest.raises(AssertionError, match="U\\(1\\) Dirac"):
            TriangularGutzwillerSpec("YC", model_type, nnn_hopping=0.1)
    with pytest.raises(AssertionError, match="non helical\\) YC"):
        TriangularGutzwillerSpec("YC", model_type_dirac, helical=True, nnn_hopping=0.1)
    with pytest.raises(AssertionError, match="non helical\\) YC"):
        TriangularGutzwillerSpec("XC", model_type_dirac, nnn_hopping=0.1)
    # the model itself: not with a NN or NNN pairing, not with a monopole flux
    lat = TriangularGutzwillerSpec("YC", model_type_dirac).fermion_lattice(FermionSite("N"), 4, 4, True, "finite")
    base = {"init_H_MPO": False, "flux": 0.0, "particle_hole": True, "lattice": lat, "nnn_hopping": 0.1}
    for extra in ({"monopole_Q": 0, "nn_pairing": 0.2}, {"monopole_Q": 0, "nnn_pairing": 0.2}):
        with pytest.raises(AssertionError, match="without pairing"):
            MonopoleCondensatePiFluxModel(dict(base, **extra))
    with pytest.raises(AssertionError, match="monopole"):
        MonopoleCondensatePiFluxModel(dict(base, monopole_Q=1))
    # zero is fine everywhere
    TriangularGutzwillerSpec("YC", model_type_Z2_pi_B, nnn_hopping=0.0)
    TriangularGutzwillerSpec("YC", model_type_Z2_pi_A, nnn_hopping=0.1)


def test_dir_name_and_its_checks():
    from Main import GutzwillerCaseDirName
    args = ("r/", 4, 6, 100, 1.0, "YC", "finite", 0)
    assert GutzwillerCaseDirName(*args, model_type_dirac, 0, 0, nnn_hopping=0.25, circ_hopping=0.8) == \
        "r/Dirac_finite_Lx_4_Ly_6_chi_100_flux_1.0_YC_tnnn_0.25_tcirc_0.8/"
    with pytest.raises(AssertionError, match="U\\(1\\) Dirac"):
        GutzwillerCaseDirName(*args, model_type_Z2_pi_B, 0, 0, nnn_hopping=0.25)
    with pytest.raises(AssertionError, match="non helical\\) YC"):
        GutzwillerCaseDirName(*args, model_type_dirac, 0, 0, nnn_hopping=0.25, helical=True)
    with pytest.raises(AssertionError, match="monopole"):
        GutzwillerCaseDirName(*args, model_type_dirac, 0, 1, nnn_hopping=0.25)


def test_cluster_input_column():
    import ClusterInputConfigurations as CIC
    parser = CIC.build_parser(CIC.gutzwiller_input_params)
    required = ["--Lx", "2", "--Ly", "6", "--chi_max", "100", "--flux", "1", "--geometry", "YC", "--bc_MPS", "infinite",
                "--gs_manifold_index", "0", "--model_type", "Dirac", "--norm_magz", "0", "--monopole_Q", "0",
                "--svd_min", "None"]
    assert vars(parser.parse_args(required))["nnn_hopping"] == 0.0
    assert vars(parser.parse_args(required + ["--nnn_hopping", "-0.15"]))["nnn_hopping"] == -0.15
    assert "nnn_hopping" not in {p[0] for p in CIC.kagome_gutzwiller_input_params}


def test_mean_field_state_is_u1_and_changes():
    """ the C matrix of the pipeline: a projector at half filling, no up spinon - down hole block, different from
        the Dirac one """
    from Gutzwiller import GetFluxSlaterMPS
    trunc = {"chi_max": 64, "svd_min": 1e-7, "degeneracy_tol": 1e-12}
    Cs = {}
    for c in (0.0, 0.2):
        spec = TriangularGutzwillerSpec("YC", model_type_dirac, nnn_hopping=c)
        _, C, lat = GetFluxSlaterMPS(spec, 4, 6, True, FermionSite("N"), trunc, "finite", 0, flux=1.0,
                                     build_mps=False)
        assert np.max(np.abs(C @ C - C)) < 1e-10 and np.isclose(np.trace(C).real, lat.N_sites // 2)
        assert np.max(np.abs(C[0::2, 1::2])) < 1e-12
        Cs[c] = C
    assert np.max(np.abs(Cs[0.2] - Cs[0.0])) > 1e-2


def test_factorized_projection_runs(tmp_path, monkeypatch):
    """ the factorized projection (U(1) only) accepts it, as a cluster job (results in the working directory), and the
        projected spin correlations differ from the Dirac ones """
    import matplotlib.pyplot as plt
    monkeypatch.setattr(G, "local", False)
    corr = {}
    for c in (0.0, 0.3):
        run_dir = tmp_path / f"c_{c}"
        run_dir.mkdir()
        monkeypatch.chdir(run_dir)
        try:
            G.SpinonTriangularLatticeMeanFieldGutzwillerProjection(4, "YC", "finite", 0, "Dirac", Lx=4, chi_max=32,
                                                                   nnn_hopping=c, gutz_method="factorized",
                                                                   fact_max_sweeps=2)
        finally:
            plt.close("all")
        assert (run_dir / "psi_gutzwiller.pkl").exists()
        corr[c] = np.loadtxt(run_dir / "spin_corr_x.csv", ndmin=2)
    assert corr[0.0].shape == corr[0.3].shape and np.max(np.abs(corr[0.3] - corr[0.0])) > 1e-3


@pytest.mark.parametrize("flux", [0, 1])
@pytest.mark.parametrize("c", [0.0, 0.2, -0.3])
def test_noninteracting_band_is_the_model_spectrum(c, flux):
    """ Noninteracting.PiFluxSquaredEnergy (the plotted band) at the momenta of a periodic Lx x Ly torus with flux
        through the cylinder is the up spinon spectrum of the model """
    from Noninteracting import PiFluxSquaredEnergy, PiFluxBandStructure
    Lx, Ly = 8, 6
    spec = TriangularGutzwillerSpec("YC", model_type_dirac, nnn_hopping=c)
    lat = spec.fermion_lattice(FermionSite("N"), Lx, Ly, True, "finite", bc=("periodic", "periodic"))
    H = CreateHamiltonianMatrixFromCouplingsList(
        spec.mean_field_model(dict(spec.mean_field_params(flux, 0, True), lattice=lat)), lat.N_sites,
        dtype=np.complex128)
    # k.a1 = 2 pi m / Lx in the magnetic zone (2 column cell), k.a2 = (2 pi n + pi flux) / Ly
    k1, k2 = np.meshgrid(2 * np.pi * np.arange(Lx // 2) / Lx, np.pi * (2 * np.arange(Ly) + flux) / Ly)
    E = np.sqrt(PiFluxSquaredEnergy(k1, (2 * k2 - k1) / np.sqrt(3), c)).ravel()
    assert np.allclose(np.linalg.eigvalsh(H[0::2, 0::2]), np.sort(np.concatenate([-E, E])), rtol=0, atol=1e-11)
    if c != 0:
        with pytest.raises(AssertionError, match="non shifted"):
            PiFluxBandStructure(Ly=6, plot=False, geometry="XC", nnn_hopping=c)
