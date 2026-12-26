"""Checks of OverlapVsTruncation.py: the truncation read from the run.out of the Gutzwiller runs (the line orders of the
TeMFpy, 'both' parities, factorized, resumed, finite and incomplete runs; the real logs of ../ResultsFromCluster if
there), that the logged truncation is the discarded Schmidt weight and bounds the infidelity of the Slater iMPS, and the
table: small YC3 Gutzwiller runs of the pipeline with their logs against a small iDMRG state, its overlaps compared with
dense transfer matrices, the reuse of overlap files, and the extrapolation to zero truncation.

    python -m pytest test_overlap_vs_truncation.py
"""
import contextlib
import csv
import io
import json
import logging
import os
import pickle
import re
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

warnings.simplefilter("ignore")
import Gutzwiller
import OverlapVsTruncation as ovt
from factorized_gutzwiller.infinite import imps_fidelity_per_cell
from SU2DMRG.export_geometry import BuildCorrelationsLattice

LX, LY, FLUX = 2, 3, 1.0
CHIS = (40, 80, 160)
CLUSTER_RESULTS = Path(__file__).resolve().parent.parent / "ResultsFromCluster"


# ---- the logs ----

def IMPSLog(norms, chi=16, left="Left deviation from unitary: 1.0000e-03", mixing="2.0000e-03"):
    """ the log lines of C_to_iMPS with these norms (one per site of the cell) """
    kept = [f"INFO    : Checked {chi + 1} subsets", f"INFO    : Kept {chi} subsets in charge sectors of interest",
            f"INFO    : {chi} Schmidt vectors generated", "INFO    : Dynamical range: 1.000e+02"]
    lines = kept + [f"INFO    : Norm of Schmidt values: {norms[0]!r}"] + kept
    for i, norm in enumerate(norms[1:]):
        lines += [f"INFO    : Site {i}"] + kept + [f"INFO    : Norm of Schmidt values: {norm!r}",
                                                   f"INFO    : Tensor norm on site {i}: 0.9"]
    n = len(norms) - 1
    return lines + [f"INFO    : Site {n}", f"INFO    : Tensor norm on site {n}: 0.9", f"INFO    : {left}",
                    "Left overlap matrix deviates from unitarity by 0.001.",
                    f"INFO    : Left Schmidt value mixing:   {mixing}"]


FINITE_LOG = ["INFO    : Central bond 4", "INFO    : 4 Schmidt vectors generated", "INFO    : Norm of Schmidt values: 0.5",
              "INFO    : Site 4", "INFO    : 4 Schmidt vectors generated", "INFO    : Norm of Schmidt values: 0.5"]
NORMS = [0.99, 0.98, 0.97, 0.96]
EPS = [1 - x ** 2 for x in NORMS]


def LogDir(parent, name, lines):
    d = parent / name
    d.mkdir(parents=True)
    (d / "run.out").write_text("num threads: 10\n" + "\n".join(lines) + "\nerror from C_to_iMPS: iMPSError(\n")
    return d


def test_temfpy_log(tmp_path):
    t = ovt.SlaterTruncation(LogDir(tmp_path, "Dirac_infinite_Lx_2_Ly_1_chi_16_flux_0.0_YC_vpar_0", IMPSLog(NORMS)))
    assert t["n_sites"] == 2 and t["slater_chi"] == 16   # 4 fermion sites, 2 spin sites
    assert t["truncation_per_site"] == pytest.approx(sum(EPS) / 2, rel=1e-12)
    assert t["max_bond_truncation"] == pytest.approx(EPS[3], rel=1e-12)
    assert t["gluing_weight_per_site"] == pytest.approx(5e-6 / 2, rel=1e-12)
    assert np.isnan(t["fit_truncation"])


def test_left_unitary_line_variants(tmp_path):
    negative = ("Left devitation from unitary: The square of the unitary error -1.1990e-13 is negative, setting it to "
                "zero.")
    for i, (left, unitary) in enumerate(((negative, 0.0), ("Left deviation from unitary: 3.0000e-03+0.0000e+00j", 3e-3))):
        d = LogDir(tmp_path, f"Dirac_infinite_chi_{16 + i}_vpar_0", IMPSLog(NORMS, left=left))
        assert ovt.SlaterTruncation(d)["gluing_weight_per_site"] == pytest.approx((unitary ** 2 + 4e-6) / 2)


def test_log_of_both_parities(tmp_path):
    """ the run directories of vpar 0 and 1 have no log, the job directory next to them does """
    LogDir(tmp_path, "Z2piA_infinite_chi_16_vpar_both_zeta_0.1", IMPSLog(NORMS))
    for parity in (0, 1):
        d = tmp_path / f"Z2piA_infinite_chi_16_vpar_{parity}_zeta_0.1"
        d.mkdir()
        assert ovt.SlaterTruncation(d)["truncation_per_site"] == pytest.approx(sum(EPS) / 2)
    other = tmp_path / "Z2piA_infinite_chi_16_vpar_0_zeta_0.2"
    other.mkdir()
    with pytest.raises(FileNotFoundError):
        ovt.SlaterTruncation(other)


def test_factorized_log(tmp_path):
    """ one sector iMPS for both spins or one for each, the same total; not the finite MPS of the initial guess """
    name = "Dirac_infinite_chi_99_vpar_0_fact_chi0_16"
    one = LogDir(tmp_path / "one", name, IMPSLog(NORMS) + FINITE_LOG)
    two = LogDir(tmp_path / "two", name, IMPSLog(NORMS) + IMPSLog(NORMS) + FINITE_LOG)
    (one / "factorized_diagnostics.json").write_text(json.dumps({"sweep_history": [{"max_trunc_err": 1e-2},
                                                                                   {"max_trunc_err": 3e-4}]}))
    for d in (one, two):
        t = ovt.SlaterTruncation(d)
        assert t["n_sites"] == 4   # one fermion per spin site in a sector
        assert t["truncation_per_site"] == pytest.approx(2 * sum(EPS) / 4)
        assert t["gluing_weight_per_site"] == pytest.approx(2 * 5e-6 / 4)
    assert ovt.SlaterTruncation(one)["fit_truncation"] == 3e-4
    assert np.isnan(ovt.SlaterTruncation(two)["fit_truncation"])


@pytest.mark.parametrize("name, lines", [
    ("Dirac_finite_chi_16", FINITE_LOG),
    ("Dirac_infinite_chi_99_vpar_0_fact_chi0_16", ["factorized checkpoint: sector_imps loaded from ./x.pkl"] + FINITE_LOG),
    ("Dirac_infinite_chi_16_vpar_0", IMPSLog(NORMS)[:-1]),                             # stopped before its end
    ("Dirac_infinite_chi_16_vpar_0", IMPSLog(NORMS)[:30]),
    ("Dirac_infinite_chi_16_vpar_0", [x for x in IMPSLog(NORMS) if "0.97" not in x]),  # a missing bond
    ("Dirac_infinite_chi_16_vpar_0", [x.replace("Site 1", "Site 2") for x in IMPSLog(NORMS)]),
    ("Dirac_infinite_chi_8_vpar_0", IMPSLog(NORMS)),                                   # more states than its chi
    ("Dirac_infinite_chi_16_jasNNzz_0.1_vpar_0", IMPSLog(NORMS))])
def test_logs_without_the_truncation_raise(tmp_path, name, lines):
    with pytest.raises(ValueError):
        ovt.SlaterTruncation(LogDir(tmp_path, name, lines))


@pytest.mark.skipif(not CLUSTER_RESULTS.is_dir(), reason="no cluster results")
@pytest.mark.parametrize("name, max_eps", [   # Article/quality_Dirac.txt, parsed independently
    ("Dirac_infinite_Lx_2_Ly_6_chi_20000_flux_1.0_YC_gsindex_0_monQ_0_vpar_0", 7.766e-3),
    ("Dirac_infinite_Lx_2_Ly_7_chi_8000_flux_0.0_YC_gsindex_0_monQ_0_vpar_1", 1.572e-3),
    ("Dirac_infinite_Lx_2_Ly_8_chi_25000_flux_1.0_YC_gsindex_0_monQ_0_vpar_0", 8.842e-4)])
def test_cluster_logs(name, max_eps):
    t = ovt.SlaterTruncation(CLUSTER_RESULTS / "PiFluxGutzwiller_10_31" / name)
    assert t["max_bond_truncation"] == pytest.approx(max_eps, rel=1e-3)
    assert t["n_sites"] == 2 * int(name.split("_Ly_")[1][0])


# ---- the truncation of real Slater iMPS ----

@contextlib.contextmanager
def LoggedTo(path):
    """ stdout and the logs to path, in the format of the cluster runs (tenpy's setup_logging) """
    root = logging.getLogger()
    old_handlers, old_level = root.handlers[:], root.level
    with open(path, "w") as f, contextlib.redirect_stdout(f):
        handler = logging.StreamHandler(f)
        handler.setFormatter(logging.Formatter("%(levelname)-8s: %(message)s"))
        root.handlers[:] = [handler]
        root.setLevel(logging.INFO)
        try:
            yield
        finally:
            root.handlers[:] = old_handlers
            root.setLevel(old_level)


def ExactDiscardedWeights(Ly, flux, n_cells, kept):
    """ the discarded weight of each bond of the unit cell of the Slater iMPS cut out of the cylinders of n_cells and
        n_cells + 1 unit cells (Lx = 2), for the numbers of kept states kept: the Schmidt weights are the products of
        e or 1 - e over the eigenvalues e of the correlation matrix on one side of the cut """
    from tenpy.networks.site import FermionSite
    spec = Gutzwiller.TriangularGutzwillerSpec("YC", "Dirac")
    with contextlib.redirect_stdout(io.StringIO()):
        C_short, C_long = (Gutzwiller.iMPSChainCMatrix(spec, FermionSite(conserve="N"), LX, Ly, True,
                                                       spec.mean_field_params(flux, 0, True), n, 0, True, 1e-9, 0.)[0]
                           for n in (n_cells, n_cells + 1))
    cell, eps = 2 * LX * Ly, []
    for bond, n_kept in enumerate(kept):
        cut = n_cells // 2 * cell + bond
        e = np.clip(np.linalg.eigvalsh((C_short if bond == 0 else C_long)[:cut, :cut]), 0, 1)
        weights = np.ones(1)
        for x in e[np.minimum(e, 1 - e) > 1e-14]:   # the n_kept largest products, one mode after the other
            weights = np.sort(np.concatenate([x * weights, (1 - x) * weights]))[::-1][:n_kept]
        eps.append(1 - weights.sum())
    return np.array(eps)


def KeptStates(log_path):
    """ the number of states kept at each bond of the (first) unit cell when its norm was logged """
    return [int(n) for n in re.findall(r"(\d+) Schmidt vectors generated\n.*Dynamical range.*\n.*Norm of Schmidt values",
                                       Path(log_path).read_text(errors="replace"))]


def SlateriMPS(chi, log_path):
    from tenpy.networks.site import FermionSite
    with LoggedTo(log_path):
        psi, _, _ = Gutzwiller.GetFluxSlaterMPS(
            Gutzwiller.TriangularGutzwillerSpec("YC", "Dirac"), LX, LY, True, FermionSite(conserve="N"),
            {"chi_max": chi, "svd_min": 5e-7, "degeneracy_tol": 1e-12}, "infinite", 0, flux=FLUX, iMPS_Lx_factor=14)
    psi.canonical_form()
    return psi


def test_logged_truncation_of_slater_imps(tmp_path):
    """ the logged eps_b are the exact discarded Schmidt weights, and their sum bounds the infidelity per cell of the
        truncated Slater iMPS with an accurate one """
    accurate = SlateriMPS(400, tmp_path / "accurate.out")
    for chi in (30, 60, 120):
        d = tmp_path / f"Dirac_infinite_chi_{chi}_vpar_0"
        d.mkdir()
        psi = SlateriMPS(chi, d / "run.out")
        block, = ovt.SlateriMPSBlocks(d / "run.out")
        kept = KeptStates(d / "run.out")
        assert len(block["eps"]) == len(kept) == psi.L == 2 * LX * LY
        assert block["eps"] == pytest.approx(ExactDiscardedWeights(LY, FLUX, 14, kept), rel=1e-6)
        infidelity = -2 * np.log(abs(psi.overlap(accurate, understood_infinite=True)))
        assert 0.1 * block["eps"].sum() < infidelity < block["eps"].sum()


@pytest.mark.skipif(not CLUSTER_RESULTS.is_dir(), reason="no cluster results")
@pytest.mark.parametrize("Ly, chi, flux", [(7, 8000, 0.0)])   # also passes for (8, 25000, 1.0), slower
def test_truncation_of_cluster_runs_is_exact(Ly, chi, flux):
    """ the first bonds of the cell of a cluster run (iMPS_Lx_factor 50) """
    log = (CLUSTER_RESULTS / "PiFluxGutzwiller_10_31" /
           f"Dirac_infinite_Lx_2_Ly_{Ly}_chi_{chi}_flux_{flux}_YC_gsindex_0_monQ_0_vpar_0" / "run.out")
    block, = ovt.SlateriMPSBlocks(log)
    n = 5
    assert block["eps"][:n] == pytest.approx(ExactDiscardedWeights(Ly, flux, 50, KeptStates(log)[:n]), rel=1e-5)


# ---- the table ----

def GutzwillerRun(parent, chi, monkeypatch, parity=1):
    """ a Gutzwiller run of the pipeline as a cluster job: in its case directory, with its run.out """
    d = parent / f"Dirac_infinite_Lx_{LX}_Ly_{LY}_chi_{chi}_flux_{FLUX}_YC_vpar_{parity}"
    d.mkdir(parents=True)
    with monkeypatch.context() as m, LoggedTo(d / "run.out"):
        m.setattr(Gutzwiller, "local", False)
        m.chdir(d)
        Gutzwiller.SpinonTriangularLatticeMeanFieldGutzwillerProjection(
            LY, "YC", "infinite", 0, "Dirac", Lx=LX, chi_max=chi, flux=FLUX, virtual_parity=parity, iMPS_Lx_factor=14)
    plt.close("all")
    return d


def SmallDMRG(psi, lat, chi=60):
    """ a few iDMRG sweeps of the J1-J2 model from psi: a state near the Gutzwiller state, but not of its form """
    from tenpy.algorithms import dmrg
    import Main
    psi = psi.copy()
    dmrg.run(psi, Main.GenerateJ1J2SpinModel(0.125, 1.0, lat)[0],
             {"trunc_params": {"chi_max": chi, "svd_min": 1e-8}, "max_sweeps": 6, "min_sweeps": 2, "mixer": False,
              "N_sweeps_check": 2})
    psi.canonical_form()
    return psi


def Load(d, name="psi_gutzwiller.pkl"):
    with open(d / name, "rb") as f:
        return pickle.load(f)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """ (dmrg_dir, Gutzwiller directories of CHIS) """
    root = tmp_path_factory.mktemp("runs")
    with pytest.MonkeyPatch.context() as m:
        gutz = [GutzwillerRun(root / "PiFluxGutzwiller", chi, m) for chi in CHIS]
    dmrg_dir = root / f"Lx_{LX}_Ly_{LY}_bc_pp_YC" / "infinite_init_from_file_conserve_1_J2_0.125_chi_60"
    dmrg_dir.mkdir(parents=True)
    with open(dmrg_dir / "psi_gs.pkl", "wb") as f:
        pickle.dump(SmallDMRG(Load(gutz[-1]), Load(gutz[-1], "mps_lattice.pkl")), f)
    with open(dmrg_dir / "lattice.pkl", "wb") as f:
        pickle.dump(BuildCorrelationsLattice("YC", LX, LY, "infinite"), f)
    return dmrg_dir, gutz


def ReadTable(path):
    """ (column names, rows as dictionaries of numbers except for the run name) of the table """
    with open(path) as f:
        reader = csv.DictReader(line for line in f if not line.startswith("#"))
        rows = [{k: v if k == "gutzwiller_run" else float(v) for k, v in row.items()} for row in reader]
    return tuple(reader.fieldnames), rows


def test_table(runs):
    dmrg_dir, gutz = runs
    rows = ovt.OverlapVsTruncation(str(dmrg_dir) + "/", [str(d) for d in gutz[::-1]])
    path = dmrg_dir / "overlap_vs_truncation.csv"
    columns, table = ReadTable(path)
    assert columns == ovt.COLUMNS and len(rows) == len(table) == len(CHIS)
    # sorted by decreasing truncation, i.e. increasing chi
    assert [row["gutzwiller_run"] for row in table] == [d.name for d in gutz]
    assert np.all(np.diff([row["truncation_per_site"] for row in table]) < 0)
    psi_dmrg, n = Load(dmrg_dir, "psi_gs.pkl"), LX * LY
    for row, d in zip(table, gutz):
        F = imps_fidelity_per_cell(psi_dmrg, Load(d), normalize=True)   # dense, independent of tenpy's overlap
        assert 0.3 < F < 1 - 1e-4   # a nontrivial overlap
        assert row["sites_per_cell"] == n
        assert row["overlap_per_cell"] == pytest.approx(F, abs=1e-8)
        assert row["overlap_per_site"] == pytest.approx(F ** (1 / n), abs=1e-8)
        assert row["infidelity_per_site"] == pytest.approx(-2 * np.log(F) / n, abs=1e-8)
        block, = ovt.SlateriMPSBlocks(d / "run.out")
        assert row["truncation_per_site"] == pytest.approx(block["eps"].sum() / n, rel=1e-10)
    comments = [line for line in path.read_text().splitlines() if line.startswith("#")]
    w, y = (np.array([row[k] for row in table]) for k in ("truncation_per_site", "infidelity_per_site"))
    assert "from 3 runs" in comments[-3]
    for line, name, x in ((comments[-2], "w", w), (comments[-1], "sqrt(w)", np.sqrt(w))):
        assert f"linear in {name}: infidelity per site {ovt.Extrapolate(x, y)[0]:.6e}" in line


def test_overlap_files_are_reused_only_for_the_same_states(runs, monkeypatch):
    dmrg_dir, gutz = str(runs[0]), str(runs[1][0])
    calls = []
    calculate = ovt.CalculateOverlap
    monkeypatch.setattr(ovt, "CalculateOverlap", lambda *a, **k: (calls.append(a), calculate(*a, **k)))
    path = Path(ovt.OverlapOutputFile(dmrg_dir, gutz))
    calculate(dmrg_dir, gutz)
    first = ovt.Overlap(dmrg_dir, gutz, False)
    assert not calls
    # the same runs moved to another place, their pickles in pklFiles_
    text = path.read_text()
    case = os.path.basename(gutz)
    path.write_text(text.replace(str(Path(gutz) / "psi_gutzwiller.pkl"),
                                 f"/storage/x/PiFluxGutzwiller/pklFiles_{case}/psi_gutzwiller.pkl"))
    assert "pklFiles_" in path.read_text()
    assert ovt.Overlap(dmrg_dir, gutz, False) == first and not calls
    # the same case name of another scan: calculated
    path.write_text(path.read_text().replace("/x/PiFluxGutzwiller/", "/x/PiFluxGutzwiller_2/"))
    assert ovt.Overlap(dmrg_dir, gutz, False) == pytest.approx(first, abs=1e-10) and len(calls) == 1
    assert "PiFluxGutzwiller_2" not in path.read_text()
    # older than a state: calculated
    os.utime(path, (1, 1))
    assert ovt.Overlap(dmrg_dir, gutz, False) == pytest.approx(first, abs=1e-10) and len(calls) == 2


def test_wrong_inputs_raise_before_the_overlaps(runs, tmp_path, monkeypatch):
    dmrg_dir, gutz = str(runs[0]), [str(d) for d in runs[1]]
    monkeypatch.setattr(ovt, "CalculateOverlap", lambda *a, **k: pytest.fail("calculated an overlap"))
    with pytest.raises(ValueError, match="same overlap file"):
        ovt.OverlapVsTruncation(dmrg_dir, [gutz[0], gutz[0]])
    with pytest.raises(FileNotFoundError):
        ovt.OverlapVsTruncation(dmrg_dir, [gutz[0], str(tmp_path / "none")])
    no_state = LogDir(tmp_path, "Dirac_infinite_chi_16_vpar_0", IMPSLog(NORMS))
    with pytest.raises(FileNotFoundError, match="no MPS"):
        ovt.OverlapVsTruncation(dmrg_dir, [str(no_state)])


def test_ansatz_names():
    """ the runs that are extrapolated together differ only in their truncation """
    same = ["Dirac_infinite_Lx_2_Ly_8_chi_25000_flux_1.0_YC_gsindex_0_monQ_0_vpar_0",
            "Dirac_infinite_Lx_2_Ly_8_chi_12000_flux_1.0_YC_vpar_0",
            "Dirac_infinite_Lx_2_Ly_8_chi_12000_flux_1.0_YC_svdmin_0.001_vpar_0_Lxfac_150"]
    assert {ovt.AnsatzName(x) for x in same} == {"Dirac_infinite_Lx_2_Ly_8_flux_1.0_YC_vpar_0"}
    others = ["Dirac_infinite_Lx_2_Ly_8_chi_9_flux_1.0_YC_vpar_1", "Dirac_infinite_Lx_2_Ly_8_chi_9_flux_0.0_YC_vpar_0",
              "Z2piA_infinite_Lx_2_Ly_8_chi_9_flux_1.0_YC_vpar_0_zeta_0.1",
              "Dirac_infinite_Lx_2_Ly_7_chi_9_flux_1.0_YC_vpar_0",
              "Dirac_infinite_Lx_2_Ly_8_chi_9_flux_1.0_YC_vpar_0_tcirc_0.9",
              "Dirac_infinite_Lx_2_Ly_8_chi_9_flux_1.0_YC_gsindex_1_vpar_0",
              "Dirac_infinite_Lx_2_Ly_8_chi_9_flux_1.0_YC_monQ_1_vpar_0",
              "Dirac_infinite_Lx_2_Ly_8_chi_9_flux_1.0_YC_vpar_0_fact_chi0_5"]
    assert len({ovt.AnsatzName(x) for x in same + others}) == 1 + len(others)


def Row(ansatz, w, y):
    return {"ansatz": ansatz, "truncation_per_site": w, "infidelity_per_site": y, "sites_per_cell": 10}


def test_extrapolation():
    w = np.array([1e-2, 4e-3, 2e-3, 1e-3])
    for n in (2, 4):
        y0, err, slope = ovt.Extrapolate(w[:n], 3e-3 + 0.25 * w[:n])
        assert y0 == pytest.approx(3e-3, rel=1e-9) and slope == pytest.approx(0.25, rel=1e-9)
        assert np.isnan(err) if n == 2 else err < 1e-12
    # scatter proportional to w: the standard error is that of the intercepts of many samples
    rng = np.random.default_rng(0)
    fits = np.array([ovt.Extrapolate(w, 3e-3 + 0.25 * w * (1 + 0.4 * rng.standard_normal(4)))[:2] for _ in range(4000)])
    assert np.mean(fits[:, 0]) == pytest.approx(3e-3, rel=2e-2)
    assert np.sqrt(np.mean(fits[:, 1] ** 2)) == pytest.approx(np.std(fits[:, 0]), rel=0.1)

    lines = ovt.ExtrapolationLines([Row("a", 1e-2, 5.5e-3), Row("b", 1e-2, 9e-3), Row("a", 2e-3, 3.5e-3),
                                    Row("c_fact_chi0_5", 1e-2, 1.0), Row("c_fact_chi0_5", 2e-2, 1.0)])
    # a only, not mixed with b
    assert "linear in w: infidelity per site 3.000000e-03" in lines[1] and f"per cell {np.exp(-0.015):.8f}" in lines[1]
    slope = 2e-3 / (np.sqrt(1e-2) - np.sqrt(2e-3))
    assert f"linear in sqrt(w): infidelity per site {3.5e-3 - slope * np.sqrt(2e-3):.6e}" in lines[2]
    assert len(lines) == 5 and all("not extrapolated" in line for line in lines[3:])
    assert "negative" in ovt.ExtrapolationLines([Row("a", 1e-2, 5e-3), Row("a", 1e-3, 1e-4)])[1]
