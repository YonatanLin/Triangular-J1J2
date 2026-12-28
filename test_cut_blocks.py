"""
Tests of the cut of an iMPS that is a direct sum of several states (iMPSBlocks.CutBlocks) as the initial state of a DMRG
run (cut_blocks of Main.J1J2DMRG): copies of a real state stay real, different states (a pair of chiralities) are refused, and
the run starts from the cut state, saves it, and has its own directory name.
"""
import json
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
import tenpy.linalg.np_conserved as npc
from tenpy.models.xxz_chain import XXZChain
from tenpy.networks.mps import MPS
from tenpy.networks.site import SpinSite

import Main
from ClusterInputConfigurations import build_parser, dmrg_input_params, kagome_dmrg_input_params
from CreateTriangularJ1J2DMRGContRuns import AddTriangularCaseDirsToCondorCases
from iMPSBlocks import CutBlocks, InjectiveMPS, SeparateBlocks
from Main import J1J2ParamsDirName, TriangularJ1J2DMRG
from ResultsIO import LoadPsi


def _state(seed, real, chi=8):
    """A random iMPS with 2 sites per unit cell that conserves Sz, with real or complex tensors."""
    lat = XXZChain({"L": 2, "bc_MPS": "infinite", "sort_charge": True}).lat
    np.random.seed(seed)
    psi = MPS.from_random_unitary_evolution(lat.mps_sites(), chi, ["up", "down"], bc="infinite")
    psi.canonical_form()
    if real:
        Bs = [psi.get_B(i).unary_blockwise(np.real) for i in range(psi.L)]
        psi = MPS(psi.sites, Bs, [psi.get_SL(i) for i in (0, 1, 0)], bc="infinite", form=None)
        psi.canonical_form()
    psi.unit_cell_width = lat.mps_unit_cell_width
    return psi


def _real_double(psi, theta=0.0):
    """
    The real iMPS with the blocks exp(i theta / 2) psi and its complex conjugate: x + i y -> [[x, -y], [y, x]] on the bonds.
    For a real psi, two copies of it with a relative phase theta per unit cell.
    """
    Bs = []
    for i in range(psi.L):
        B = psi.get_B(i) * (np.exp(0.5j * theta) if i == 0 else 1)
        x, y = B.unary_blockwise(np.real), B.unary_blockwise(np.imag)
        Bs.append(npc.grid_concat([[x, -1 * y], [y, x]], axes=["vL", "vR"]))
    S = [np.tile(psi.get_SL(i), 2) / np.sqrt(2) for i in range(psi.L)]
    return MPS(psi.sites, Bs, S + S[:1], bc="infinite", form="B", unit_cell_width=psi.unit_cell_width)


def _overlap(psi_1, psi_2):
    return abs(psi_1.overlap(psi_2, understood_infinite=True))


def _conj(psi):
    psi_conj = psi.copy()
    for i in range(psi.L):
        psi_conj.set_B(i, psi.get_B(i).unary_blockwise(np.conj), form="B")
    return psi_conj


# ----------------------------------------------------------------------
# CutBlocks
# ----------------------------------------------------------------------
@pytest.mark.parametrize("theta", [0.0, 0.3, 2.0686, np.pi])
def test_copies_of_a_real_state_stay_real(theta):
    """theta != 0: the projectors to the copies are complex, as of the YC6 run with theta = 2.0686"""
    psi = _state(0, real=True)
    copies = _real_double(psi, theta)
    assert psi.dtype.kind == copies.dtype.kind == "f"
    assert abs(copies.entanglement_entropy(bonds=[0])[0] - psi.entanglement_entropy(bonds=[0])[0] - np.log(2)) < 1e-9
    single = CutBlocks(copies)
    assert single.dtype.kind == "f" and all(single.get_B(i).dtype.kind == "f" for i in range(single.L))
    assert single.chi == psi.chi
    np.testing.assert_allclose(single.norm_test(), 0, atol=1e-9)
    assert abs(_overlap(single, psi) - 1) < 1e-9
    np.testing.assert_allclose(single.entanglement_entropy(), psi.entanglement_entropy(), atol=1e-9)


def test_copies_that_differ_by_the_truncation():
    """Copies of a real state with an overlap of 1 - 3e-4 per unit cell, as in the YC6 iDMRG of init stripe0 at chi = 4000: the
    blocks are a slightly complex state and its conjugate."""
    psi = _state(0, real=True)
    rng = np.random.default_rng(0)
    Bs = [psi.get_B(i).unary_blockwise(lambda x: x * (1 + 0.0085j * rng.normal(size=x.shape))) for i in range(2)]
    almost_real = MPS(psi.sites, Bs, [psi.get_SL(i) for i in (0, 1, 0)], bc="infinite", form=None,
                      unit_cell_width=psi.unit_cell_width)
    almost_real.canonical_form()
    copies = _real_double(almost_real, 1.47)
    blocks = SeparateBlocks(copies)
    assert len(blocks) == 2 and 1e-4 < 1 - _overlap(blocks[0][1], blocks[1][1]) < 1e-3
    single = CutBlocks(copies)
    assert single.dtype.kind == "f" and single.chi == psi.chi and _overlap(single, psi) > 1 - 3e-4


def test_real_state_without_real_tensors():
    """Tensors that are real quaternions, sum_k a_k (1, i sigma): B* = sigma_y B sigma_y, a real state, but W^T = -W."""
    sigma = [np.eye(2), 1j * np.array([[0, 1], [1, 0]]), np.array([[0, 1], [-1, 0]]), 1j * np.diag([1, -1])]
    B = np.array([a * s for a, s in zip([0.8, 0.4, 0.3, np.sqrt(1 - 0.8 ** 2 - 0.4 ** 2 - 0.3 ** 2)], sigma)])
    site = SpinSite(1.5, conserve=None)
    psi = MPS.from_Bflat([site], [B.astype(complex)], [np.sqrt([0.5, 0.5])] * 2, bc="infinite", form="B")
    assert abs(_overlap(psi, _conj(psi)) - 1) < 1e-12
    copies = _real_double(psi)
    assert copies.dtype.kind == "f"
    single = CutBlocks(copies)
    assert single.dtype.kind == "c" and single.chi == [2] and abs(_overlap(single, psi) - 1) < 1e-9


def test_different_states_are_refused(capsys):
    """A complex state and its conjugate (two chiralities) in a real iMPS, and two copies of one state with another one."""
    psi = _state(0, real=False)
    assert _overlap(psi, _conj(psi)) < 0.99
    cat = _real_double(psi)
    assert cat.dtype.kind == "f"
    # the overlap per unit cell with one chirality doesn't see that the state is a superposition
    assert abs(_overlap(cat, psi) - 1) < 1e-9 and abs(_overlap(cat, _conj(psi)) - 1) < 1e-9
    with pytest.raises(ValueError, match="different states"):
        CutBlocks(cat)
    # the post-process goes on with one of them, with a warning
    single = InjectiveMPS(cat)
    assert "DIFFERENT states" in capsys.readouterr().out
    assert single.chi == psi.chi and abs(max(_overlap(single, psi), _overlap(single, _conj(psi))) - 1) < 1e-9
    model = XXZChain({"L": 2, "Jxx": 1.0, "Jz": 1.7, "hz": 0.3, "bc_MPS": "infinite", "sort_charge": True})
    np.testing.assert_allclose(model.bond_energies(single), model.bond_energies(cat), atol=1e-9)

    one, other = _state(0, real=True), _state(1, real=True)
    states = [one, one, other]
    Bs = [npc.grid_concat([[states[a].get_B(i) if a == b else None for b in range(3)] for a in range(3)],
                          axes=["vL", "vR"]) for i in range(2)]
    S = [np.concatenate([s.get_SL(i) for s in states]) / np.sqrt(3) for i in (0, 1, 0)]
    mixed = MPS(one.sites, Bs, S, bc="infinite", form="B", unit_cell_width=one.unit_cell_width)
    assert len(SeparateBlocks(mixed)) == 3
    with pytest.raises(ValueError, match="different states"):
        CutBlocks(mixed)


def test_nothing_to_cut_and_errors(capsys):
    psi = _state(0, real=True)
    assert CutBlocks(psi) is psi
    assert "nothing to cut" in capsys.readouterr().out
    finite = MPS.from_product_state(psi.sites, ["up", "down"], bc="finite")
    with pytest.raises(ValueError, match="only an infinite MPS"):
        CutBlocks(finite)
    # two states that alternate between the unit cells: not separable
    one = npc.diag(1.0, psi.get_B(0).get_leg("vL"), labels=["vL", "vR"])
    psi_2 = psi.copy()
    psi_2.set_B(0, psi.get_B(0).scale_axis(np.exp([0, 2j]), "p"), form="B")
    Bs = [npc.grid_concat([[psi.get_B(i), None], [None, psi_2.get_B(i)]], axes=["vL", "vR"]) for i in range(2)]
    swap = npc.grid_concat([[None, one], [one, None]], axes=["vL", "vR"])
    Bs[1] = npc.tensordot(Bs[1], swap, axes=["vR", "vL"])
    S = [np.tile(psi.get_SL(i), 2) / np.sqrt(2) for i in (0, 1, 0)]
    with pytest.raises(ValueError, match="could not separate"):
        CutBlocks(MPS(psi.sites, Bs, S, bc="infinite", form="B", unit_cell_width=psi.unit_cell_width))


# ----------------------------------------------------------------------
# the DMRG runs
# ----------------------------------------------------------------------
def test_names_and_inputs():
    args = ("infinite", "from_file_a", "1", "0.125", "3000", "30", 0.0)
    name = J1J2ParamsDirName(*args, mixer=False)
    assert name == J1J2ParamsDirName(*args, mixer=False, cut_blocks="False") == J1J2ParamsDirName(*args, mixer=False,
                                                                                                  cut_blocks="None")
    assert J1J2ParamsDirName(*args, mixer=False, cut_blocks="1") == name[:-1] + "_cut/"
    with pytest.raises(ValueError, match="from file"):
        J1J2ParamsDirName("infinite", "stripe0", *args[2:], cut_blocks=True)
    with pytest.raises(ValueError, match="infinite"):
        J1J2ParamsDirName("finite", *args[1:], cut_blocks=True)
    assert dmrg_input_params[-1][0] == "cut_blocks" and "cut_blocks" not in [p[0] for p in kagome_dmrg_input_params]
    sub = (Path(__file__).parent / "JobUtilities" / "SendJobs.sub").read_text()
    assert "--cut_blocks $(cut_blocks)" in sub and "J1_e2, cut_blocks, case_folder_name from" in sub
    parser = build_parser([p for p in dmrg_input_params if p[0] == "cut_blocks"])
    assert parser.parse_args([]).cut_blocks is False and parser.parse_args(["--cut_blocks", "True"]).cut_blocks is True


@pytest.mark.parametrize("cut_blocks", [False, True])
def test_continuation_cases(tmp_path, monkeypatch, cut_blocks):
    name = "infinite_init_stripe60_conserve_1_J2_0.125_chi_3000_maxsweeps_30_mix_0"
    (tmp_path / "runs" / "Lx_2_Ly_6_bc_pp_YC" / name).mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    AddTriangularCaseDirsToCondorCases("runs", chi_input="4000", cut_blocks=cut_blocks)
    row = (tmp_path / "condor_cases.txt").read_text().split()
    assert len(row) == len(dmrg_input_params) + 1
    assert row[-2] == str(cut_blocks)
    expected = name.replace("stripe60", "cont_stripe60").replace("3000", "4000") + ("_cut" if cut_blocks else "")
    assert Path(row[-1]).name == expected and (tmp_path / row[-1]).is_dir()


def _run(case_dir, monkeypatch, **kwargs):
    case_dir.mkdir()
    monkeypatch.setattr(Main, "local", False)  # results in the working directory, no plt.show()
    monkeypatch.setattr(Main, "chi_1", 10)  # a continuation asserts chi_1 < chi_2 < chi_max
    monkeypatch.setattr(Main, "chi_2", 20)
    monkeypatch.setitem(Main.default_dmrg_params, "max_trunc_err", None)  # the bond dimensions here are small
    monkeypatch.chdir(case_dir)
    TriangularJ1J2DMRG(1, 4, "periodic-periodic", "infinite", geometry="YC", J2=0.1, **kwargs)
    Main.plt.close("all")
    return LoadPsi(case_dir, "psi_gs.pkl"), np.loadtxt(case_dir / "Energies.txt")


def test_dmrg_from_copies(tmp_path, monkeypatch, capsys):
    """
    YC4 from an iMPS of two copies of a chi = 30 state, at chi_max 60: with cut_blocks the run starts from the saved single
    copy, has the energy of the copies at the start and a lower one at the end than without the cut.
    """
    psi, _ = _run(tmp_path / "one", monkeypatch, initial_state="stripe0", chi_max=30, max_sweeps=10)
    (tmp_path / "two").mkdir()
    copies = _real_double(psi, 2.0686)
    with open(tmp_path / "two" / "psi_gs.pkl", "wb") as f:
        pickle.dump(copies, f)
    kwargs = dict(initial_state="from_file", initial_psi_dir=str(tmp_path / "two") + "/", chi_max=60, max_sweeps=4,
                  mixer=False)
    capsys.readouterr()
    cut, E_cut = _run(tmp_path / "cut", monkeypatch, cut_blocks=True, **kwargs)
    assert "2 copies of one state" in capsys.readouterr().out
    initial = LoadPsi(tmp_path / "cut", "psi_initial.pkl")
    assert initial.chi == psi.chi and initial.dtype.kind == cut.dtype.kind == "f"
    assert abs(_overlap(initial, psi) - 1) < 1e-8
    assert (tmp_path / "cut" / "psi_initial_dir.txt").read_text() == kwargs["initial_psi_dir"]
    assert json.loads((tmp_path / "cut" / "dmrg_params.json").read_text())["trunc_params"]["chi_max"] == 60
    assert max(cut.chi) == 60 and E_cut[-1] < E_cut[0] - 1e-5

    _, E_copies = _run(tmp_path / "not_cut", monkeypatch, **kwargs)
    assert not (tmp_path / "not_cut" / "psi_initial.pkl").exists()
    print(f"energies: start {E_cut[0]}, after the cut {E_cut[-1]}, without it {E_copies[-1]}")
    np.testing.assert_allclose(E_cut[0], E_copies[0], atol=1e-9)
    assert E_cut[-1] < E_copies[-1] - 1e-6
