""" The cluster input of the Gutzwiller runs: CreateGutzwillerInput.py (case directories and gutz_condor_cases.txt, with
the memory request of each run) and its columns in JobUtilities/SendJobsGutzwiller.sub """
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

import ClusterInputConfigurations as CIC
from CreateGutzwillerInput import GutzwillerMemoryMB, KeptChi

CODE_DIR = Path(__file__).resolve().parent
HEADER = "Lx Ly chi_max flux geometry bc_MPS gs_manifold_index model_type norm_magz monopole_Q svd_min"


def _params(Lx=2, Ly=6, chi_max=20000, geometry="YC", bc_MPS="infinite", gutz_method="temfpy", sector_chi_max=None):
    return dict(Lx=str(Lx), Ly=str(Ly), chi_max=str(chi_max), geometry=geometry, bc_MPS=bc_MPS, gutz_method=gutz_method,
                sector_chi_max=sector_chi_max)


@pytest.mark.parametrize("kwargs, GB", [
    ({}, 3.2e-8 * 20000 ** 2 * 12 + 1),
    ({"geometry": "XC", "Ly": 3}, 3.2e-8 * 20000 ** 2 * 12 + 1),  # XC: two sites per unit cell
    ({"bc_MPS": "finite", "Lx": 12}, 1e-8 * 20000 ** 2 * 72 + 1),
    # factorized: chi * chi0^2 per site, chi0 the input or its default (chi / 2 infinite, sqrt(chi) finite)
    ({"gutz_method": "factorized", "chi_max": 1000}, 4.2e-9 * 12 * 1000 * 500 ** 2 + 1),
    ({"gutz_method": "factorized", "chi_max": 1000, "sector_chi_max": "None"}, 4.2e-9 * 12 * 1000 * 500 ** 2 + 1),
    ({"gutz_method": "factorized", "chi_max": 1000, "sector_chi_max": "200"}, 4.2e-9 * 12 * 1000 * 200 ** 2 + 1),
    ({"gutz_method": "factorized", "chi_max": 10000, "bc_MPS": "finite", "Lx": 12}, 1.6e-8 * 72 * 10000 * 100 ** 2 + 1),
])
def test_memory(kwargs, GB):
    mem_MB = GutzwillerMemoryMB(_params(**kwargs))
    assert isinstance(mem_MB, int) and mem_MB == pytest.approx(1024 * GB, abs=1)


def _run_params(**kwargs):
    """ all the parameters of a run, the given ones as the strings of an input file, the others their defaults """
    params = {CIC.input_param_name(param): CIC.input_param_default(param) for param in CIC.gutzwiller_input_params
              if len(param) > 2}
    params.update(Lx="2", Ly="7", chi_max="12000", flux="0.0", geometry="YC", bc_MPS="infinite", gs_manifold_index="0",
                  model_type="Z2piA", norm_magz="0.0", monopole_Q="0", svd_min="0.001", onsite_pairing="0.3")
    return {**params, **kwargs}


# the root mean square of the states kept at the cuts of the unit cell and the peak memory (MB) in the run.out and run.log
# of finished runs, and the memory request of chi_max states
@pytest.mark.parametrize("chi_max, zeta, kept_log, used_MB, full_MB", [(12000, 0.3, 10470, 38680, 67085),
                                                                       (15000, 0.1, 11921, 51019, 104244)])
def test_memory_of_the_states_kept_by_svd_min(chi_max, zeta, kept_log, used_MB, full_MB):
    params = _run_params(chi_max=str(chi_max), onsite_pairing=str(zeta))
    kept = KeptChi(params)
    assert kept == pytest.approx(kept_log, rel=0.01)
    mem_MB = GutzwillerMemoryMB(params)
    assert mem_MB == pytest.approx(1024 * (3.2e-8 * kept ** 2 * 14 + 1), abs=1)
    assert 1.2 * used_MB < mem_MB < 0.8 * full_MB
    # svd_min not limiting, or not set: chi_max states
    assert GutzwillerMemoryMB({**params, "svd_min": "1e-06"}) == pytest.approx(full_MB, abs=1)
    assert KeptChi({**params, "svd_min": "None"}) is None


def test_kept_states_match_temfpy():
    """ NumKeptSchmidtStates against the bond dimensions of temfpy's Slater MPS: equal when svd_min limits, an
        upper bound when chi_max does (temfpy does not split a degenerate multiplet) """
    import Gutzwiller as G
    from temfpy import slater
    spec = G.TriangularGutzwillerSpec("YC", "Z2piA", onsite_pairing=0.3)
    C, lat, _ = G.iMPSChainCMatrix(spec, G.FermionSite(conserve="N"), 2, 3, True, spec.mean_field_params(0.0, 0, True), 3,
                                   0, True, 1e-9, 0.0)
    for chi_max, svd_min in ((1000, 0.02), (1000, 0.005), (40, 0.001)):
        psi = slater.C_to_MPS(C, trunc_par={"chi_max": chi_max, "svd_min": svd_min, "degeneracy_tol": 1e-12})
        kept = [G.NumKeptSchmidtStates(C[:cut, :cut], chi_max, svd_min) for cut in range(1, lat.N_sites)]
        if chi_max == 1000:
            assert max(kept) < chi_max and kept == list(psi.chi)
        else:
            assert max(kept) == chi_max and all(0 <= k - chi <= 4 for k, chi in zip(kept, psi.chi, strict=True))


def test_input_file_to_submitted_jobs(tmp_path):
    """ the command line of the first step on an input file of different runs, then each line of the cases file through
        the queue, request_memory and arguments of the .sub, to the parser of the runner """
    (tmp_path / "input.txt").write_text(
        HEADER + " gutz_method sector_chi_max onsite_pairing csl_theta\n"
        "2 6 5000 1.0 YC infinite 0 Z2piA 0.0 0 None temfpy None 0.05 0.0\n"
        "2 8 20000 1.0 YC infinite 0 Dirac 0.0 0 None temfpy None 0.0 0.0\n"
        "2 6 1000 1.0 YC infinite 0 Dirac 0.0 0 None factorized 300 0.0 0.0\n"
        "2 6 5000 1.0 YC infinite 0 CSL 0.0 0 None temfpy None 0.0 -0.1\n"
        "2 6 5000 1.0 YC infinite 0 CSL 0.0 0 None temfpy None 0.0 0.0\n"
        "2 6 1000 1.0 YC infinite 0 CSL 0.0 0 None factorized 300 0.0 0.1\n")
    subprocess.run([sys.executable, str(CODE_DIR / "CreateGutzwillerInput.py"), "Gutz_test/", "input.txt"], check=True,
                   cwd=tmp_path)
    lines = (tmp_path / "gutz_condor_cases.txt").read_text().splitlines()

    sub = (CODE_DIR / "JobUtilities" / "SendJobsGutzwiller.sub").read_text()
    queue = [name.strip() for name in re.search(r"^queue (.*) from", sub, re.M).group(1).split(",")]
    # one memory request, per job (condor takes the last of request_memory / RequestMemory)
    assert re.findall(r"^\s*request_?memory\s*=\s*(.*)$", sub, re.M | re.I) == ["$(mem_MB)"]
    arguments = re.search(r"^arguments = (.*)$", sub, re.M).group(1)

    cases = [dict(zip(queue, line.split(" "), strict=True)) for line in lines]
    # the chiral spin liquid has complex tensors, twice the memory (the factorized route is always complex)
    GB = [3.2e-8 * 5000 ** 2 * 12 + 1, 3.2e-8 * 20000 ** 2 * 16 + 1, 4.2e-9 * 12 * 1000 * 300 ** 2 + 1,
          6.4e-8 * 5000 ** 2 * 12 + 1, 3.2e-8 * 5000 ** 2 * 12 + 1, 4.2e-9 * 12 * 1000 * 300 ** 2 + 1]
    assert [int(case["mem_MB"]) for case in cases] == [pytest.approx(1024 * x, abs=1) for x in GB]
    for case in cases:
        assert case["case_folder_name"].startswith("Gutz_test/") and (tmp_path / case["case_folder_name"]).is_dir()
        argv = shlex.split(re.sub(r"\$\((\w+)\)", lambda m: case[m.group(1)], arguments))
        args = vars(CIC.build_parser(CIC.gutzwiller_input_params).parse_args(argv))
        assert args["chi_max"] == int(case["chi"]) and args["gutz_method"] == case["gutz_method"]
        assert args["onsite_pairing"] == float(case["onsite_pairing"]) and args["model_type"] == case["model_type"]
        assert args["csl_theta"] == float(case["csl_theta"])
    assert [case["case_folder_name"].rstrip("/").split("_theta_")[1:] for case in cases] == \
        [[], [], [], ["-0.1"], ["0.0"], ["0.1_fact_chi0_300"]]


def test_other_cases_files_have_no_memory_column(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "input.txt").write_text("Lx Ly\n2 6\n")
    CIC.CreateTriangularCaseDirFromInputFile("r/", "input.txt", [("Lx", int), ("Ly", int)], [],
                                             lambda main_dir, Lx, Ly: f"{main_dir}{Lx}_{Ly}/", "cases.txt")
    assert (tmp_path / "cases.txt").read_text() == "2 6 r/2_6/\n"
