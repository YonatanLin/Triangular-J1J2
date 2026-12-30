"""Checks of OverlapVsPairing.py with mock runs (empty states, run.out and overlap files in the formats of the cluster
runs): the values and the order of the table, the runs without a usable overlap, and that no overlap is calculated. With
the overlap files of ../ResultsFromCluster if there: the pairings and overlaps read from them.

    python -m pytest test_overlap_vs_pairing.py
"""
import csv
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import OverlapVsPairing as ovp
import OverlapVsTruncation as ovt
from OverlapRunner import OverlapOutputFile

CODE_DIR = Path(__file__).resolve().parent
CLUSTER_RESULTS = CODE_DIR.parent / "ResultsFromCluster"
L = 14   # YC7


def RunName(zeta, chi=100, vpar=1, end="_Lxfac_150"):
    return f"Z2piA_infinite_Lx_2_Ly_7_chi_{chi}_flux_0.0_YC_vpar_{vpar}_zeta_{zeta}{end}"


def WriteOverlap(dmrg_dir, run, eta, shift=False, psi2=None):
    T = "T|" if shift else ""
    Path(OverlapOutputFile(str(dmrg_dir), str(run), shift)).write_text(
        f"psi1: {dmrg_dir / 'psi_gs.pkl'} (bc=infinite, L={L}, chi=100)\n"
        f"psi2: {psi2 or run / 'psi_gutzwiller.pkl'} (bc=infinite, L={L}, chi=100)\n"
        f"<psi1|{T}psi2> = -{eta}+0.0j, abs = {eta}, abs per site = 0.9 (per unit cell)\n")


def Run(parent, name, norm=None):
    """ a mock Gutzwiller run, with the log of a Slater iMPS with this norm at all of its bonds """
    d = parent / name
    d.mkdir(parents=True)
    (d / "psi_gutzwiller.pkl").write_bytes(b"")
    if norm is not None:
        kept, norm_line = "INFO    : 16 Schmidt vectors generated", f"INFO    : Norm of Schmidt values: {norm}"
        log = [kept, norm_line, kept]
        for i in range(2 * L - 1):
            log += [f"INFO    : Site {i}", kept, norm_line]
        log += [f"INFO    : Site {2 * L - 1}", "INFO    : Left deviation from unitary: 1.0e-06",
                "INFO    : Left Schmidt value mixing:   1.0e-06"]
        (d / "run.out").write_text("\n".join(log) + "\n")
    return d


@pytest.fixture
def dmrg_dir(tmp_path):
    d = tmp_path / "Lx_2_Ly_7_bc_pp_YC" / "infinite_init_chi_100"
    d.mkdir(parents=True)
    (d / "psi_gs.pkl").write_bytes(b"")
    return d


@pytest.fixture(autouse=True)
def no_calculation(monkeypatch):
    monkeypatch.setattr(ovt, "CalculateOverlap", lambda *a, **k: pytest.fail("calculated an overlap"))


def ReadTable(path):
    lines = path.read_text().splitlines()
    return [x for x in lines if x.startswith("#")], list(csv.DictReader(x for x in lines if not x.startswith("#")))


@pytest.mark.parametrize("shift", [False, True])
def test_table(tmp_path, dmrg_dir, shift):
    """ through the command line with a list file, not in the order of zeta (10 after 2, a negative and a small one) """
    cases = {"0.2": 0.95, "10.0": 0.5, "-0.1": 0.96, "1e-05": 0.97, "2.0": 0.8}
    runs = [Run(tmp_path / "Gutz", RunName(zeta), norm=0.999) for zeta in cases]
    for run, eta in zip(runs, cases.values()):
        WriteOverlap(dmrg_dir, run, eta, shift)
        WriteOverlap(dmrg_dir, run, 0.1, not shift)   # the other shift, not to be read
    list_file = tmp_path / "list.txt"
    list_file.write_text("# YC7\n" + "\n".join(str(d) for d in runs))
    result = subprocess.run([sys.executable, str(CODE_DIR / "OverlapVsPairing.py"), str(dmrg_dir), str(list_file),
                             "--shift", str(int(shift))], capture_output=True, text=True, cwd=tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    comments, rows = ReadTable(dmrg_dir / f"overlap_vs_onsite_pairing{'_shifted' * shift}.csv")
    assert tuple(rows[0]) == ovp.COLUMNS
    assert [float(row["onsite_pairing"]) for row in rows] == [-0.1, 1e-5, 0.2, 2.0, 10.0]
    assert any("shifted" in x for x in comments) == shift
    assert "# ansatz: Z2piA_infinite_Lx_2_Ly_7_flux_0.0_YC_vpar_1" in comments
    for row in rows:
        zeta = next(z for z in cases if float(z) == float(row["onsite_pairing"]))
        eta = cases[zeta]
        assert row["gutzwiller_run"] == RunName(zeta) and int(row["sites_per_cell"]) == L
        assert float(row["overlap_per_cell"]) == pytest.approx(eta, rel=1e-11)
        assert float(row["overlap_per_site"]) == pytest.approx(eta ** (1 / L), rel=1e-11)
        assert float(row["infidelity_per_site"]) == pytest.approx(-2 * np.log(eta) / L, rel=1e-10)
        assert float(row["truncation_per_site"]) == pytest.approx(2 * (1 - 0.999 ** 2), rel=1e-10)
        assert int(row["slater_chi"]) == 16


def test_runs_without_a_usable_overlap(tmp_path, dmrg_dir):
    """ named in the table and not in its rows: no file, a file of a run of another scan, a file older than the state """
    good, none, other, old = (Run(tmp_path / "Gutz", RunName(zeta), norm=0.999) for zeta in (0.1, 0.2, 0.3, 0.4))
    WriteOverlap(dmrg_dir, good, 0.9)
    with pytest.raises(FileNotFoundError, match="no overlaps"):
        ovp.OverlapVsPairing(dmrg_dir, [none])
    WriteOverlap(dmrg_dir, other, 0.9, psi2=f"/storage/Gutz_2/{other.name}/psi_gutzwiller.pkl")
    WriteOverlap(dmrg_dir, old, 0.9)
    os.utime(OverlapOutputFile(str(dmrg_dir), str(old)), (1, 1))
    rows = ovp.OverlapVsPairing(dmrg_dir, [old, none, good, other])
    assert [row["onsite_pairing"] for row in rows] == [0.1]
    comments, table = ReadTable(dmrg_dir / "overlap_vs_onsite_pairing.csv")
    assert len(table) == 1
    for d in (none, other, old):
        assert f"# no overlap in the table for {d.name}" in comments


def test_truncation_order_and_missing_log(tmp_path, dmrg_dir):
    """ the same zeta at two truncations, by decreasing truncation; nan for a run without a log """
    runs = [Run(tmp_path / "Gutz", RunName(0.0, chi=200), norm=0.9999), Run(tmp_path / "Gutz", RunName(0.3)),
            Run(tmp_path / "Gutz", RunName(0.0, chi=100), norm=0.999)]
    for run in runs:
        WriteOverlap(dmrg_dir, run, 0.9)
    rows = ovp.OverlapVsPairing(dmrg_dir, runs)
    assert [row["gutzwiller_run"] for row in rows] == [runs[2].name, runs[0].name, runs[1].name]
    assert np.isnan(rows[2]["truncation_per_site"]) and rows[1]["truncation_per_site"] > 0


def test_runs_of_other_ansatze_raise(tmp_path, dmrg_dir):
    for name in ("Dirac_infinite_Lx_2_Ly_7_chi_100_flux_0.0_YC_vpar_1",
                 "CSL_infinite_Lx_2_Ly_7_chi_100_flux_0.0_YC_vpar_1_theta_0.1"):
        with pytest.raises(ValueError, match="not a run of the Z2{pi}A ansatz"):
            ovp.OverlapVsPairing(dmrg_dir, [Run(tmp_path / "Gutz", name)])


REAL_FILES = sorted(CLUSTER_RESULTS.glob("*/Lx_*/*/overlap_Z2piA*.txt")) if CLUSTER_RESULTS.is_dir() else []


@pytest.mark.skipif(not REAL_FILES, reason="no cluster results")
def test_overlap_files_of_the_cluster(tmp_path):
    """ the real overlap files, the states (on the cluster only) replaced by older empty files """
    for source_dir in sorted({f.parent for f in REAL_FILES}):
        dmrg = tmp_path / source_dir.parent.name / source_dir.name
        state = dmrg / ("u1/u1_mps.json" if source_dir.name.startswith("SU2") else "psi_gs.pkl")
        state.parent.mkdir(parents=True)
        state.write_bytes(b"")
        for shift in (False, True):
            texts, runs = {}, []
            for f in source_dir.glob("overlap_Z2piA*.txt"):
                if f.stem.endswith("_shifted") == shift:
                    texts[f.name] = f.read_text()
                    psi2 = Path(re.search(r"^psi2: (\S+)", texts[f.name], re.M).group(1))
                    case = psi2.parent.name.removeprefix("pklFiles_")
                    runs.append(tmp_path / psi2.parents[1].name / case)
                    runs[-1].mkdir(parents=True, exist_ok=True)
                    (runs[-1] / "psi_gutzwiller.pkl").write_bytes(b"")
            if not runs:
                continue
            for name, text in texts.items():
                (dmrg / name).write_text(text)
            rows = ovp.OverlapVsPairing(dmrg, runs, shift=shift)
            assert len(rows) == len(texts)
            for row in rows:
                text = next(t for t in texts.values() if f"{row['gutzwiller_run']}/" in t)
                assert f"abs = {row['overlap_per_cell']:.12f}," in text
                per_site = float(re.search(r"abs per site = (\S+)", text).group(1))
                assert row["overlap_per_site"] == pytest.approx(per_site, abs=2e-12)   # of the rounded abs
                assert f"_zeta_{row['onsite_pairing']}" in text
