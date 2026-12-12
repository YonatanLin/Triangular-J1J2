"""virtual_parity="both" of the Gutzwiller pipeline: the Slater iMPS is built once and projected to the virtual parity
sectors 0 and 1, each saved in the case directory of the explicit virtual_parity (as a run with that parity would),
with its own correlations. Infinite MPS and the TeMFpy route only."""
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

warnings.simplefilter("ignore")
import ClusterInputConfigurations as CIC
import Gutzwiller
from Main import (GutzwillerCaseDirName, VirtualParitiesToRun, ResolveVirtualParity, VIRTUAL_PARITY_BOTH,
                  GutzwillerCaseNameSuffix)
from PostProcess import FirstBondParities
from ResultsIO import LoadPsi, MPS_LATTICE_FILE

RUN = dict(Lx=2, Ly=4, chi_max=16, flux=0.0)
OUTPUT_FILES = ("spin_corr_x.csv", "spin_corr_k.csv", "special_points_structure_factor.csv")


def _dir_name(virtual_parity, bc_MPS="infinite", **kwargs):
    return GutzwillerCaseDirName("R/", 2, 4, 16, 0.0, "YC", bc_MPS, 0, "Dirac", 0.0, 0, virtual_parity=virtual_parity,
                                 **kwargs)


def test_parities_to_run():
    assert VirtualParitiesToRun("both", "infinite") == [0, 1]
    assert VirtualParitiesToRun(" Both ", "infinite", "temfpy") == [0, 1]
    assert VirtualParitiesToRun(0, "infinite") == [0]
    assert VirtualParitiesToRun(None, "infinite") == [1]   # the default
    assert VirtualParitiesToRun(None, "finite") == [0]
    assert ResolveVirtualParity("both", "infinite") == VIRTUAL_PARITY_BOTH


def test_both_is_refused_for_finite_and_factorized():
    with pytest.raises(ValueError, match="infinite MPS"):
        VirtualParitiesToRun("both", "finite")
    with pytest.raises(NotImplementedError, match="one job per virtual_parity"):
        VirtualParitiesToRun("both", "infinite", "factorized")
    # also when the case directory of a job is created, before any job is sent
    with pytest.raises(ValueError):
        _dir_name("both", "finite")
    with pytest.raises(NotImplementedError):
        _dir_name("both", gutz_method="factorized")


def test_refusal_comes_before_any_computation(monkeypatch, tmp_path):
    def fail(*args, **kwargs):
        raise AssertionError("the Slater state was built")
    monkeypatch.setattr(Gutzwiller, "GetFluxSlaterMPS", fail)
    monkeypatch.setattr(Gutzwiller, "local", False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="infinite MPS"):
        Gutzwiller.SpinonTriangularLatticeMeanFieldGutzwillerProjection(4, "YC", "finite", 0, "Dirac", Lx=4,
                                                                        chi_max=16, virtual_parity="both")
    with pytest.raises(NotImplementedError, match="one job per virtual_parity"):
        Gutzwiller.SpinonTriangularLatticeMeanFieldGutzwillerProjection(4, "YC", "infinite", 0, "Dirac", Lx=2,
                                                                        chi_max=16, virtual_parity="both",
                                                                        gutz_method="factorized")
    assert list(tmp_path.iterdir()) == []


def test_dir_names_and_input_parsing():
    assert _dir_name("both").endswith("_vpar_both/")
    assert GutzwillerCaseNameSuffix(0.0, 0, virtual_parity="both") == "_vpar_both"
    assert CIC.optional_parity("both") == "both" and CIC.optional_parity("BOTH") == "both"
    assert CIC.optional_parity("0") == 0 and CIC.optional_parity("1") == 1 and CIC.optional_parity("None") is None
    # the sectors of "both" are in the dirs of the explicit parities
    assert _dir_name(0).endswith("_vpar_0/") and _dir_name(1).endswith("_vpar_1/")
    # the comparison with the DMRG needs one parity
    assert dict((p[0], p[1]) for p in CIC.dmrg_gutz_comp_input_params)["virtual_parity"] is CIC.optional_int
    parser = CIC.build_parser(CIC.gutzwiller_input_params)
    base = ["--Lx", "2", "--Ly", "4", "--chi_max", "16", "--flux", "0", "--geometry", "YC", "--bc_MPS", "infinite",
            "--gs_manifold_index", "0", "--norm_magz", "0", "--monopole_Q", "0", "--svd_min", "None", "--model_type", "Dirac"]
    assert parser.parse_args(base + ["--virtual_parity", "both"]).virtual_parity == "both"
    assert parser.parse_args(base).virtual_parity is None


def _run(job_dir, monkeypatch, **kwargs):
    """ the pipeline as a cluster job: the working directory is the job's case directory, the local flag off """
    job_dir.mkdir(exist_ok=True)
    monkeypatch.chdir(job_dir)
    Gutzwiller.SpinonTriangularLatticeMeanFieldGutzwillerProjection(RUN["Ly"], "YC", "infinite", 0, "Dirac",
                                                                    Lx=RUN["Lx"], chi_max=RUN["chi_max"],
                                                                    flux=RUN["flux"], **kwargs)
    plt.close("all")


@pytest.mark.parametrize("jastrow", [{}, {"jastrow_nn_zz": 0.2}], ids=["plain", "zz_jastrow"])
def test_both_equals_the_separate_runs(tmp_path, monkeypatch, jastrow):
    monkeypatch.setattr(Gutzwiller, "local", False)
    n_slater = []
    original = Gutzwiller.GetFluxSlaterMPS
    monkeypatch.setattr(Gutzwiller, "GetFluxSlaterMPS", lambda *a, **k: n_slater.append(1) or original(*a, **k))

    both_root, sep_root = tmp_path / "both", tmp_path / "separate"
    both_root.mkdir(), sep_root.mkdir()
    _run(both_root / "job_vpar_both", monkeypatch, virtual_parity="both", **jastrow)
    assert len(n_slater) == 1, "the Slater iMPS should be built once for both parities"
    sectors = {}
    for parity in (0, 1):
        n_slater.clear()
        # a single parity run writes to the job directory, 'both' to siblings named as the explicit parity
        _run(sep_root / f"job_{parity}", monkeypatch, virtual_parity=parity, **jastrow)
        assert len(n_slater) == 1
        sibling = [d for d in both_root.iterdir() if d.name.endswith(f"_vpar_{parity}")]
        assert len(sibling) == 1, [d.name for d in both_root.iterdir()]
        sectors[parity] = (sibling[0], sep_root / f"job_{parity}")

    for parity, (both_dir, single_dir) in sectors.items():
        psi_both, psi_single = (LoadPsi(d, "psi_gutzwiller.pkl") for d in (both_dir, single_dir))
        assert set(FirstBondParities(psi_both)) == set(FirstBondParities(psi_single)) == {parity}
        assert psi_both.L == psi_single.L
        assert abs(abs(psi_both.overlap(psi_both)) - 1) < 1e-7
        for name in OUTPUT_FILES:
            a, b = (np.loadtxt(d / name, dtype=complex) for d in (both_dir, single_dir))
            assert np.allclose(a, b, atol=1e-9), f"{name} of parity {parity}"
        assert (both_dir / MPS_LATTICE_FILE).exists() and (both_dir / "lattice.pkl").exists()

    # the sectors are different states: the projection of the second is not spoiled by the first (in place) one
    c0, c1 = (np.loadtxt(sectors[p][0] / "spin_corr_x.csv", dtype=complex) for p in (0, 1))
    assert np.max(np.abs(c0 - c1)) > 1e-6
