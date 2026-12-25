"""Pipeline-level tests of the factorized Gutzwiller projection (Gutzwiller.py): the spin symmetry requirement
(FactorizedSectorCorrelationMatrices) and the cut of the iMPS unit cell from the finite cylinders (GetFluxSlaterMPS
with build_mps=False, both routes take it from there)."""
import warnings

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest
from tenpy.networks.site import FermionSite

warnings.simplefilter("ignore")
import Gutzwiller as G


def _filled(h, N):
    """C[i, j] = <f^dag_j f_i> of the N lowest orbitals of the hopping matrix h"""
    w, v = np.linalg.eigh(h)
    occ = v[:, :N]
    return occ @ occ.conj().T


def _particle_hole_C(C_up, C_down):
    """the particle-hole correlation matrix of the (up spinon, down hole) pairs, the hole block 1 - C_down^T"""
    L = C_up.shape[0]
    C = np.zeros((2 * L, 2 * L), dtype=complex)
    C[0::2, 0::2] = C_up
    C[1::2, 1::2] = np.eye(L) - C_down.T
    return C


def _hopping(L, seed):
    rng = np.random.default_rng(seed)
    t = rng.normal(size=(L, L)) + 1j * rng.normal(size=(L, L))
    return (t + t.conj().T) / 2


L = 10


def test_spin_symmetric_equal_filling_uses_one_matrix():
    h = _hopping(L, 0)
    C_up = _filled(h, L // 2)
    # the down block as the pipeline produces it: equal to C_up up to rounding
    C_down = C_up + 1e-14 * _hopping(L, 1)
    a, b = G.FactorizedSectorCorrelationMatrices(_particle_hole_C(C_up, C_down))
    assert a is b
    assert np.max(np.abs(a - C_up)) < 1e-13


@pytest.mark.parametrize("field", [0.0, 0.3], ids=["same_h", "uniform_zeeman"])
def test_unequal_fillings_are_blocked(field):
    """norm_magz != 0, or a uniform magnetic field: the sectors differ, the factorized route needs them identical"""
    h = _hopping(L, 2)
    shift = field * np.eye(L)
    C = _particle_hole_C(_filled(h - shift, 6), _filled(h + shift, 4))
    with pytest.raises(NotImplementedError, match="unequal sector fillings"):
        G.FactorizedSectorCorrelationMatrices(C)


def test_spin_symmetry_breaking_hamiltonian_is_blocked():
    """a staggered Zeeman field at equal fillings: the sectors fill orbitals of different hopping matrices"""
    h = _hopping(L, 3)
    field = 0.3 * np.diag((-1.0) ** np.arange(L))
    C = _particle_hole_C(_filled(h + field, L // 2), _filled(h - field, L // 2))
    with pytest.raises(NotImplementedError, match="spin symmetry breaking"):
        G.FactorizedSectorCorrelationMatrices(C)


def test_magnetized_factorized_run_is_refused():
    """norm_magz != 0 with the factorized route stops before any work, for both boundary conditions"""
    for bc_MPS in ("finite", "infinite"):
        with pytest.raises(NotImplementedError, match="zero magnetization"):
            G.SpinonTriangularLatticeMeanFieldGutzwillerProjection(4, "YC", bc_MPS, 0, "Dirac", Lx=4, chi_max=16,
                                                                   norm_magz=0.25, gutz_method="factorized")


def test_finite_sectors_are_identical(monkeypatch):
    """one correlation matrix for both sectors: one sector MPS is built, the down sector is a copy of it"""
    import factorized_gutzwiller.core as core
    from factorized_gutzwiller.core import projected_spin_mps_from_C
    built = []
    original = core.sector_mps
    monkeypatch.setattr(core, "sector_mps", lambda *a, **k: built.append(1) or original(*a, **k))
    h = _hopping(L, 5)
    C_up, C_down = G.FactorizedSectorCorrelationMatrices(_particle_hole_C(_filled(h, L // 2), _filled(h, L // 2)))
    psi, diag = projected_spin_mps_from_C(C_up, C_down, {"chi_max": 6, "svd_min": 1e-7, "degeneracy_tol": 1e-12},
                                          chi_P=16, max_sweeps=2, track_memory=False)
    assert len(built) == 1
    assert diag["chi0_up"] == diag["chi0_dn"]
    assert diag["sector_min_schmidt2_up"] == diag["sector_min_schmidt2_dn"]


def test_projections_refuse_spin_symmetry_breaking_C(tmp_path):
    h = _hopping(L, 4)
    field = 0.3 * np.diag((-1.0) ** np.arange(L))
    C = _particle_hole_C(_filled(h + field, L // 2), _filled(h - field, L // 2))
    with pytest.raises(NotImplementedError, match="spin symmetry breaking"):
        G.FactorizedGutzwillerProjection(C, 16, 4, 1e-7, str(tmp_path) + "/")
    C_data = {"C_short": C, "C_long": C, "cut": 0, "sites_per_cell": 2}
    with pytest.raises(NotImplementedError, match="spin symmetry breaking"):
        G.FactorizedGutzwillerProjectionInfinite(C_data, 1, 16, 4, 1e-7, 0, str(tmp_path) + "/")


@pytest.fixture(scope="module", params=[(2, 3, 4), (2, 3, 5), (2, 4, 3)], ids=lambda p: "Lx%d_Ly%d_factor%d" % p)
def imps_chains(request):
    Lx, Ly, factor = request.param
    spec = G.TriangularGutzwillerSpec("YC", "Dirac")
    site = FermionSite(conserve="N")
    _, C_data, lattice = G.GetFluxSlaterMPS(spec, Lx, Ly, True, site,
                                            {"chi_max": 8, "svd_min": 5e-7, "degeneracy_tol": 1e-12}, "infinite", 0,
                                            flux=1.0, iMPS_Lx_factor=factor, build_mps=False)
    return Lx, Ly, factor, spec, site, C_data


def test_imps_cut_on_unit_cell_boundary(imps_chains):
    """the unit cell starts at column (factor // 2) * Lx of the short chain (factor * Lx // 2 for an even factor, the
    old rule), a unit cell boundary also for an odd factor, and the long chain has one unit cell more"""
    Lx, Ly, factor, spec, site, C_data = imps_chains
    cell = C_data["sites_per_cell"]
    assert cell == 2 * Lx * Ly
    assert C_data["C_short"].shape == (factor * cell, factor * cell)
    assert C_data["C_long"].shape == ((factor + 1) * cell, (factor + 1) * cell)
    assert C_data["cut"] == (factor // 2) * cell
    if factor % 2 == 0:
        assert C_data["cut"] == (factor * Lx // 2) * 2 * Ly
    lat_short = spec.fermion_lattice(site, factor * Lx, Ly, True, "finite")
    assert tuple(lat_short.mps2lat_idx(C_data["cut"])) == ((factor // 2) * Lx, 0, 0)
    # the sites before the cut are exactly the first (factor // 2) * Lx columns
    columns_before = {int(lat_short.mps2lat_idx(i)[0]) for i in range(C_data["cut"])}
    assert columns_before == set(range((factor // 2) * Lx))


def test_imps_guess_cut_on_unit_cell_boundary(imps_chains):
    """the finite cylinders of the factorized starting state: an even number of unit cells, at least
    factorized_guess_min_Lx columns, cut in the middle"""
    Lx, Ly, factor, spec, site, C_data = imps_chains
    cell, n = C_data["sites_per_cell"], C_data["n_guess"]
    assert n % 2 == 0 and n * Lx >= G.factorized_guess_min_Lx
    assert C_data["C_guess_short"].shape == (n * cell, n * cell)
    assert C_data["C_guess_long"].shape == ((n + 1) * cell, (n + 1) * cell)
    assert C_data["cut_guess"] == (n // 2) * cell
    lat_guess = spec.fermion_lattice(site, n * Lx, Ly, True, "finite")
    assert tuple(lat_guess.mps2lat_idx(C_data["cut_guess"])) == ((n // 2) * Lx, 0, 0)


def test_pipeline_C_is_spin_symmetric(imps_chains):
    """the Dirac pi flux ansatz passes the check, one matrix for both sectors"""
    C_data = imps_chains[-1]
    for key in ("C_short", "C_long", "C_guess_short", "C_guess_long"):
        a, b = G.FactorizedSectorCorrelationMatrices(C_data[key])
        assert a is b


def test_case_dir_tags_of_imps_factor_and_fit_sweeps():
    from Main import GutzwillerCaseDirName
    base = dict(main_results_dir="R/", Lx=2, Ly=6, chi_max=256, flux=1.0, geometry="YC", gs_manifold_index=0,
                model_type="Dirac", norm_magz=0.0, monopole_Q=0, virtual_parity=0, gutz_method="factorized")
    name = GutzwillerCaseDirName(bc_MPS="infinite", **base)
    assert name.endswith("_fact_chi0_128/")
    assert GutzwillerCaseDirName(bc_MPS="infinite", iMPS_Lx_factor=50, **base) == name
    assert GutzwillerCaseDirName(bc_MPS="infinite", iMPS_Lx_factor=25, fact_max_sweeps=40, **base) == \
        name[:-1] + "_Lxfac_25_fsweeps_40/"
    # the cylinder length of an iMPS cut does not apply to a finite MPS
    assert "_Lxfac_" not in GutzwillerCaseDirName(bc_MPS="finite", iMPS_Lx_factor=25, **dict(base, virtual_parity=None))


def test_case_dir_tags_of_the_fit_initial_guess():
    """_guessLx_ / _guesschi0_ / _guesschi_ after _fsweeps_, only when not the default (an explicit default, or a
    length that rounds to the default cylinders, keeps the old name); the length is the shorter cylinder's in columns"""
    from Main import GutzwillerCaseDirName
    base = dict(main_results_dir="R/", Lx=2, Ly=9, chi_max=2500, flux=1.0, geometry="YC", gs_manifold_index=0,
                model_type="Dirac", norm_magz=0.0, monopole_Q=0, virtual_parity=0, gutz_method="factorized",
                sector_chi_max=2000, bc_MPS="infinite")
    name = GutzwillerCaseDirName(**base)
    assert name.endswith("_fact_chi0_2000/")
    assert GutzwillerCaseDirName(fact_guess_Lx=12, fact_guess_sector_chi=32, fact_guess_chi=128, **base) == name
    assert GutzwillerCaseDirName(fact_guess_Lx=11, **base) == name    # 3 cells of 2 columns, rounded up to 6 cells
    assert GutzwillerCaseDirName(fact_guess_Lx="None", fact_guess_chi="None", **base) == name
    assert GutzwillerCaseDirName(fact_guess_Lx=13, **base) == name[:-1] + "_guessLx_16/"
    assert GutzwillerCaseDirName(fact_guess_Lx="20", fact_guess_sector_chi=64, fact_guess_chi=256, fact_max_sweeps=30,
                                 **base) == name[:-1] + "_fsweeps_30_guessLx_20_guesschi0_64_guesschi_256/"


@pytest.mark.parametrize("route", [dict(gutz_method="temfpy"), dict(bc_MPS="finite", virtual_parity=None)],
                         ids=["temfpy", "finite"])
def test_fit_initial_guess_settings_need_the_factorized_imps(route):
    from Main import GutzwillerCaseDirName
    base = dict(main_results_dir="R/", Lx=2, Ly=9, chi_max=2500, flux=1.0, geometry="YC", gs_manifold_index=0,
                model_type="Dirac", norm_magz=0.0, monopole_Q=0, virtual_parity=0, gutz_method="factorized",
                bc_MPS="infinite")
    base.update(route)
    GutzwillerCaseDirName(fact_guess_Lx=12, **base)   # the default is fine anywhere
    for setting in (dict(fact_guess_Lx=16), dict(fact_guess_sector_chi=64), dict(fact_guess_chi=256)):
        with pytest.raises(AssertionError, match="factorized projection of an iMPS"):
            GutzwillerCaseDirName(**setting, **base)


def test_fit_initial_guess_cylinder_length():
    """fact_guess_Lx sets the shorter guess cylinder: at least that many columns, an even number of unit cells, cut in
    the middle; the long cylinders of the unit cell do not change"""
    spec = G.TriangularGutzwillerSpec("YC", "Dirac")
    site = FermionSite(conserve="N")
    Lx, Ly, factor = 2, 3, 4
    trunc = {"chi_max": 8, "svd_min": 5e-7, "degeneracy_tol": 1e-12}
    _, default, _ = G.GetFluxSlaterMPS(spec, Lx, Ly, True, site, trunc, "infinite", 0, flux=1.0, iMPS_Lx_factor=factor,
                                       build_mps=False)
    _, longer, _ = G.GetFluxSlaterMPS(spec, Lx, Ly, True, site, trunc, "infinite", 0, flux=1.0, iMPS_Lx_factor=factor,
                                      build_mps=False, fact_guess_Lx=13)
    assert default["n_guess"] == 6 and longer["n_guess"] == 8   # 12 and 16 columns
    cell = longer["sites_per_cell"]
    assert longer["C_guess_short"].shape == (8 * cell, 8 * cell)
    assert longer["C_guess_long"].shape == (9 * cell, 9 * cell)
    assert longer["cut_guess"] == 4 * cell
    for key in ("C_short", "C_long", "cut"):
        assert np.array_equal(default[key], longer[key])


@pytest.mark.parametrize("caps, expected", [((None, None), (4, 16)), ((2, 8), (2, 8)), ((64, 512), (4, 16))],
                         ids=["default", "set", "above_the_fit"])
def test_fit_initial_guess_bond_dimensions(imps_chains, monkeypatch, tmp_path, caps, expected):
    """the guess's sector and projected bond dimensions are the inputs (default 32 / 128), at most those of the fit"""
    from factorized_gutzwiller import infinite as fg_inf
    Lx, Ly, factor, spec, site, C_data = imps_chains
    seen = {}

    class Stop(Exception):
        pass

    def record(C_short, C_long, cell, cut, chi0, chi_P, Ly, split=None):
        seen.update(chi0=chi0, chi_P=chi_P)
        raise Stop

    monkeypatch.setattr(fg_inf, "initial_imps_from_finite", record)
    with pytest.raises(Stop):
        # fit chi 16, sector chi 4: the default caps 32 / 128 are above them
        G.FactorizedGutzwillerProjectionInfinite(C_data, Ly, 16, 4, 1e-7, 0, str(tmp_path) + "/",
                                                 guess_sector_chi_max=caps[0], guess_chi_max=caps[1])
    assert (seen["chi0"], seen["chi_P"]) == expected


def test_fit_initial_guess_inputs_reach_the_cluster_job():
    """the three inputs are parsed (None by default), left out of the Kagome run, and passed by the condor submit file
    in the order of the input list"""
    import re
    from pathlib import Path
    import ClusterInputConfigurations as CIC
    names = ("fact_guess_Lx", "fact_guess_sector_chi", "fact_guess_chi")
    parser = CIC.build_parser(CIC.gutzwiller_input_params)
    required = ["--Lx", "2", "--Ly", "9", "--chi_max", "100", "--flux", "1", "--geometry", "YC", "--bc_MPS", "infinite",
                "--gs_manifold_index", "0", "--model_type", "Dirac", "--norm_magz", "0", "--monopole_Q", "0",
                "--svd_min", "None"]
    args = vars(parser.parse_args(required))
    assert all(args[name] is None for name in names)
    args = vars(parser.parse_args(required + ["--fact_guess_Lx", "20", "--fact_guess_sector_chi", "None",
                                              "--fact_guess_chi", "256"]))
    assert (args["fact_guess_Lx"], args["fact_guess_sector_chi"], args["fact_guess_chi"]) == (20, None, 256)
    assert not set(names) & {p[0] for p in CIC.kagome_gutzwiller_input_params}

    sub = (Path(__file__).parent / "JobUtilities" / "SendJobsGutzwiller.sub").read_text()
    queue = re.search(r"^queue (.*) from", sub, re.M).group(1).split(", ")
    arguments = re.findall(r"--(\w+) \$\((\w+)\)", re.search(r"^arguments = (.*)$", sub, re.M).group(1))
    expected = [p[0] for p in CIC.gutzwiller_input_params]
    # the submit file calls chi_max chi (argparse takes the unique prefix)
    assert [("chi_max" if q == "chi" else q) for q in queue] == expected + ["mem_MB", "case_folder_name"]
    assert [("chi_max" if a == "chi" else a) for a, _ in arguments] == expected
    assert all(a == v for a, v in arguments)


def _cluster_job(tmp_path, monkeypatch, chi_max=32, **kwargs):
    """the whole pipeline as a cluster job (results in the working directory): a YC4 factorized iMPS"""
    import matplotlib.pyplot as plt
    monkeypatch.setattr(G, "local", False)
    monkeypatch.chdir(tmp_path)
    try:
        G.SpinonTriangularLatticeMeanFieldGutzwillerProjection(4, "YC", "infinite", 0, "Dirac", Lx=2, chi_max=chi_max,
                                                               gutz_method="factorized", fact_max_sweeps=2, **kwargs)
    finally:
        plt.close("all")


def test_fit_initial_guess_inputs_reach_the_fit(tmp_path, monkeypatch):
    """the guess cylinders and bond dimensions of the diagnostics are the inputs (default caps 32 / 128 would give
    the fit's 16 / 32)"""
    import json
    _cluster_job(tmp_path, monkeypatch, virtual_parity=1, fact_guess_Lx=13, fact_guess_sector_chi=8, fact_guess_chi=16)
    diag = json.loads((tmp_path / G.FACTORIZED_DIAGNOSTICS_FILE).read_text())
    assert diag["guess_columns"] == [16, 18]
    assert (diag["guess_sector_chi_max"], diag["guess_chi_max"]) == (8, 16)


def test_too_small_initial_guess_is_reported(tmp_path, monkeypatch):
    """a guess too small to hold the odd c sector (YC4, fit chi 16, guess chi 4 / 8) stops with a clear error, not a
    division by the zero norm of the starting environment"""
    with pytest.raises(ValueError, match="starting state has no weight there"):
        _cluster_job(tmp_path, monkeypatch, chi_max=16, virtual_parity=1, fact_guess_sector_chi=4, fact_guess_chi=8)
