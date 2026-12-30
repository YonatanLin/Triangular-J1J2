"""
    python OverlapVsTruncation.py <dmrg_dir> <gutzwiller_dir> [<gutzwiller_dir> ...] [--shift 0|1] [--output <name>]
    python OverlapVsTruncation.py <dmrg_dir> <list file> [--shift 0|1] [--output <name>]

    A list file is a text file with the path of a Gutzwiller run in each line (ResultsIO.ReadRunList).

    Overlap of the DMRG iMPS of dmrg_dir with Gutzwiller projected iMPS of different truncations, against the truncation of
    their Slater iMPS. Writes the table dmrg_dir/overlap_vs_truncation.csv (_shifted for --shift 1, or --output),
    replacing an existing one: one row per Gutzwiller run, and for each ansatz (the runs that differ only in their
    truncation) the extrapolation to zero truncation, in '#' lines.

    Truncation (truncation_per_site): w = sum_b eps_b / N, over the bonds b of the unit cell of the Slater iMPS, N the
    number of spin sites of the cell. eps_b = 1 - (norm of the kept Schmidt values)^2 is the Schmidt weight discarded at
    bond b, from the 'Norm of Schmidt values' lines of TeMFpy in the run.out of the Gutzwiller run. The tensors are
    overlaps of exact Schmidt vectors, i.e. the MPS is a product of projectors on the exact Slater state, hence
        |<Slater|MPS>|^2 per site >= 1 - w     (to leading order in w).
    This is for the state before the Gutzwiller projection, the projected state has no such bound.
    Overlap: eta, the dominant eigenvalue of the mixed transfer matrix of the unit cell (OverlapRunner), given as |eta|,
    |eta|^(1/N) and the infidelity per site -ln|eta|^2 / N, which adds up as w does.
    Zero truncation limit: two fits of the infidelity per site, linear in w and linear in sqrt(w). The weight that the
    truncation removes from the Gutzwiller state is of order w, but its overlap with a different state, the DMRG one, may
    change by up to order sqrt(w). In small cylinders (YC3 to YC5) with a DMRG state, predicting the run of the largest chi
    from the others, neither fit was always the better one and the result was between the two or within 3% of them, but
    often many standard errors away from each. So take the difference of the two limits, not the standard error of one,
    as the uncertainty, and use runs with a truncation small enough for the two to agree.

    The other errors of the Gutzwiller iMPS, not in w:
    gluing_weight_per_site: the squared error of the first tensor of the cell (left unitary^2 + left Schmidt^2) / N, the
        cut of the iMPS out of finite cylinders. A warning is printed if it is not small compared with w.
    fit_truncation: factorized runs only (_fact_chi0_), the largest weight discarded by the last sweep of the fit of the
        projected iMPS to its bond dimension. Their w is that of both spin sectors. They are in the table but not in the
        extrapolation, since the fit is a second truncation that does not vanish with w.

    An overlap file dmrg_dir/overlap_<run>.txt of OverlapRunner for the same two runs, newer than both states, is used
    instead of calculating the overlap again. So on the cluster the overlaps can be sent in parallel first:
        python JobUtilities/SubmitOverlaps.py <dmrg_dir> <list file> [--shift 0|1]
    and this script run after all of them are done (it calculates a missing overlap itself).
"""
import argparse
import csv
import json
import os
import re
from pathlib import Path

import numpy as np

from OverlapRunner import CalculateOverlap, IsSU2Run, OverlapOutputFile, SU2_U1_INDEX, SU2U1Dir
from ResultsIO import FindPsi, ReadRunList

RUN_LOG = "run.out"
FACTORIZED_DIAGNOSTICS_FILE = "factorized_diagnostics.json"  # Gutzwiller.FACTORIZED_DIAGNOSTICS_FILE (a slow import)
FACTORIZED_TAG = "_fact_chi0_"
COLUMNS = ("gutzwiller_run", "slater_chi", "truncation_per_site", "max_bond_truncation", "gluing_weight_per_site",
           "fit_truncation", "overlap_per_cell", "overlap_per_site", "infidelity_per_site", "sites_per_cell")
# the parts of a case dir name (Main.GutzwillerCaseDirName) that are not of the ansatz: the truncation, the length of the
# finite cylinders, and the defaults that only the older names have
NOT_ANSATZ_NAME_PARTS = (r"_chi_\d+", r"_svdmin_[^_]+", r"_Lxfac_\d+", r"_gsindex_0", r"_monQ_0")
GLUING_WARNING_RATIO = 0.1
# the lines of a run.out on the Slater iMPS (TeMFpy writes "Left devitation" for a negative square). Each iMPS:
# K N K, then S K N for each site but the last, then S L M
LOG_EVENTS = {"K": re.compile(r"INFO\s*: (\d+) Schmidt vectors generated"),
              "N": re.compile(r"INFO\s*: Norm of Schmidt values: (\S+)"),
              "S": re.compile(r"INFO\s*: Site (\d+)\s*$"),
              "C": re.compile(r"INFO\s*: Central bond (\d+)"),
              "L": re.compile(r"INFO\s*: Left dev\w+ from unitary: (.+)"),
              "M": re.compile(r"INFO\s*: Left Schmidt value mixing:\s*(\S+)")}


def RunLog(gutz_dir):
    """ the run.out of the Slater iMPS of gutz_dir: its own, or that of the job of both virtual parities
        (virtual_parity 'both', which has its log in the ..._vpar_both... directory next to it) """
    gutz_dir = Path(os.path.normpath(gutz_dir))
    both_dir = gutz_dir.with_name(re.sub(r"_vpar_[01](?=_|$)", "_vpar_both", gutz_dir.name))
    for d in (gutz_dir, both_dir):
        if (d / RUN_LOG).is_file():
            return d / RUN_LOG
    raise FileNotFoundError(f"no {RUN_LOG} in {gutz_dir}" + (f" or {both_dir}" if both_dir != gutz_dir else ""))


def SlateriMPSBlocks(log_path):
    """
        The Slater iMPS built by TeMFpy's C_to_iMPS in the log: for each a dictionary of eps (the discarded weight of the
        bonds of the unit cell, 1 - norm^2), chi (the largest number of states kept) and gluing_weight (left unitary^2 +
        left Schmidt^2). Only those before the first finite MPS ('Central bond': the initial guess of a factorized run).
        Raises for any other order of lines than that of complete iMPS, so that no part of a log is taken for all of it.
    """
    events = []
    with open(log_path, errors="replace") as f:
        for line in f:
            for name, pattern in LOG_EVENTS.items():
                match = pattern.match(line)
                if match is not None:
                    events.append((name, match.group(1)))
                    break
            if events and events[-1][0] == "C":
                events.pop()
                break
    names = "".join(name for name, _ in events)
    if names == "":
        raise ValueError(f"{log_path} has no Slater iMPS before the first finite MPS, if any: a finite MPS, or a "
                         f"factorized run that loaded its sector iMPS from a checkpoint (the truncation is in the log of "
                         f"the run that built it)")
    # K N of the short chain, K of the long one; K N after each site but the last
    block = r"KNK(?:SKN)*SLM"
    if re.fullmatch(f"(?:{block})+", names) is None:
        raise ValueError(f"{log_path}: not the log of complete Slater iMPS (lines {names})")
    blocks = []
    for match in re.finditer(block, names):
        values = events[match.start():match.end()]
        sites = [int(v) for name, v in values if name == "S"]
        if sites != list(range(len(sites))):
            raise ValueError(f"{log_path}: the sites of a Slater iMPS are {sites}")
        norms = np.array([float(v) for name, v in values if name == "N"])
        assert len(norms) == len(sites) and np.all(norms > 0) and np.all(norms < 1 + 1e-10), (str(log_path), norms)
        left_unitary, left_schmidt = (next(v for name, v in values if name == kind) for kind in "LM")
        # 'The square of the unitary error <x> is negative, setting it to zero' (rounding)
        left_unitary = 0.0 if "negative" in left_unitary else abs(complex(left_unitary))
        blocks.append({"eps": np.maximum(1 - norms ** 2, 0.0),
                       "chi": max(int(v) for name, v in values if name == "K"),
                       "gluing_weight": left_unitary ** 2 + abs(complex(left_schmidt)) ** 2})
    return blocks


def FitTruncation(gutz_dir):
    """ the largest discarded weight of the last sweep of the fit of a factorized run, nan if not recorded """
    path = Path(gutz_dir) / FACTORIZED_DIAGNOSTICS_FILE
    if not path.is_file():
        return np.nan
    with open(path) as f:
        history = json.load(f).get("sweep_history") or [{}]
    return float(history[-1].get("max_trunc_err", np.nan))


def SlaterTruncation(gutz_dir):
    """ the truncation of the Gutzwiller run gutz_dir from its log, a dictionary of: n_sites (spin sites per cell),
        slater_chi, truncation_per_site, max_bond_truncation, gluing_weight_per_site, fit_truncation """
    name = os.path.basename(os.path.normpath(gutz_dir))
    if "_jasNN" in name:
        raise ValueError(f"{name} has a Jastrow factor, whose truncation is not that of the Slater iMPS")
    log_path = RunLog(gutz_dir)
    blocks = SlateriMPSBlocks(log_path)
    factorized = FACTORIZED_TAG in name
    if factorized:
        # one sector iMPS for both spins, or in the older runs one for each; the infidelities of the sectors add up
        assert len(blocks) in (1, 2) and len({len(b["eps"]) for b in blocks}) == 1, f"{log_path}: {len(blocks)} iMPS"
        n_sites, copies = len(blocks[0]["eps"]), 2 // len(blocks)
    else:
        # the interleaved chain, two fermion sites per spin site
        assert len(blocks) == 1, f"{log_path}: {len(blocks)} Slater iMPS instead of one"
        assert len(blocks[0]["eps"]) % 2 == 0, f"{log_path}: {len(blocks[0]['eps'])} fermion sites"
        n_sites, copies = len(blocks[0]["eps"]) // 2, 1
    slater_chi = max(b["chi"] for b in blocks)
    chi_max = re.search(FACTORIZED_TAG + r"(\d+)" if factorized else r"_chi_(\d+)", name)
    if chi_max is not None and slater_chi > int(chi_max.group(1)):
        raise ValueError(f"{log_path} kept {slater_chi} states, more than the chi of {name}: not the log of this run")
    return {"n_sites": n_sites, "slater_chi": slater_chi,
            "truncation_per_site": copies * sum(b["eps"].sum() for b in blocks) / n_sites,
            "max_bond_truncation": max(b["eps"].max() for b in blocks),
            "gluing_weight_per_site": copies * sum(b["gluing_weight"] for b in blocks) / n_sites,
            "fit_truncation": FitTruncation(gutz_dir) if factorized else np.nan}


def PsiFile(results_dir):
    """ the file of the state of results_dir that OverlapRunner.CalculateOverlap loads (of an SU(2) run its index) """
    if IsSU2Run(results_dir):
        return Path(SU2U1Dir(results_dir)) / SU2_U1_INDEX
    path = FindPsi(results_dir)
    if path is None:
        raise FileNotFoundError(f"no MPS in {results_dir}")
    return path


def ReadOverlapFile(path):
    """ (psi1 path, psi2 path, |eta|, L) of an output file of OverlapRunner for infinite MPS """
    text = Path(path).read_text()
    psis = [re.search(rf"^psi{i}: (.+) \(bc=(\w+), L=(\d+), chi=\d+\)$", text, re.M) for i in (1, 2)]
    overlap = re.search(r"^<psi1\|(?:T\|)?psi2> = .*?, abs = ([^,\s]+), abs per site", text, re.M)
    if None in psis or overlap is None or any(p.group(2) != "infinite" for p in psis):
        raise ValueError(f"{path} is not an overlap of two infinite MPS")
    assert psis[0].group(3) == psis[1].group(3), f"{path}: MPS of different lengths"
    return psis[0].group(1), psis[1].group(1), float(overlap.group(1)), int(psis[0].group(3))


def RunOfPsiPath(psi_path):
    """ (parent directory name, case directory name) of the run of a state path in an overlap file: the same after the
        runs were moved elsewhere, or their pickles to pklFiles_<case dir> """
    case_dir = Path(str(psi_path).replace("\\", "/")).parent   # of <case dir>/<pickle> or <case dir>/u1
    return case_dir.parent.name, re.sub(r"^pklFiles_", "", case_dir.name)


class NoStoredOverlap(Exception):
    """ no output file of OverlapRunner for two runs, or one of other or older states """


def StoredOverlap(dmrg_dir, gutz_dir, shift):
    """ (|eta|, L) of the two runs from the output file of OverlapRunner in dmrg_dir; raises NoStoredOverlap if there is
        none, or if it is of other runs or older than their states """
    path = Path(OverlapOutputFile(dmrg_dir, gutz_dir, shift))
    if not path.is_file():
        raise NoStoredOverlap(f"no {path}")
    psi1, psi2, eta, L = ReadOverlapFile(path)
    runs = [tuple(Path(os.path.abspath(d)).parts[-2:]) for d in (dmrg_dir, gutz_dir)]
    if [RunOfPsiPath(psi1), RunOfPsiPath(psi2)] != runs:
        raise NoStoredOverlap(f"{path} is of other runs, {psi1} and {psi2}")
    if path.stat().st_mtime < max(PsiFile(d).stat().st_mtime for d in (dmrg_dir, gutz_dir)):
        raise NoStoredOverlap(f"{path} is older than the states")
    print(f"using {path}")
    return eta, L


def Overlap(dmrg_dir, gutz_dir, shift):
    """ (|eta|, L) of the two runs: StoredOverlap, else calculated (which writes the output file) """
    try:
        return StoredOverlap(dmrg_dir, gutz_dir, shift)
    except NoStoredOverlap as e:
        print(f"{e}: calculating the overlap")
    CalculateOverlap(str(dmrg_dir), str(gutz_dir), shift=shift)
    _, _, eta, L = ReadOverlapFile(OverlapOutputFile(dmrg_dir, gutz_dir, shift))
    return eta, L


def AnsatzName(gutz_dir):
    """ the name of the run without its truncation: the same for the runs extrapolated together """
    name = os.path.basename(os.path.normpath(gutz_dir))
    for part in NOT_ANSATZ_NAME_PARTS:
        name = re.sub(part + r"(?=_|$)", "", name, count=1)
    return name


def Extrapolate(x, infidelity):
    """
        (intercept, its standard error, slope) of the linear fit of the infidelity per site to x, w or sqrt(w) with w the
        truncation per site. The points are weighted by 1 / x, since the scatter around the line shrinks with x. The error
        is from that scatter only, nan for two points.
    """
    x, infidelity = np.asarray(x, dtype=float), np.asarray(infidelity, dtype=float)
    if len(x) == 2:
        slope, intercept = np.polyfit(x, infidelity, 1)
        return intercept, np.nan, slope
    (slope, intercept), cov = np.polyfit(x, infidelity, 1, w=1 / x, cov=True)
    return intercept, np.sqrt(cov[1, 1]), slope


def ExtrapolationLines(rows):
    """ the '#' lines of the table: the zero truncation limits of each ansatz """
    lines = []
    for ansatz in dict.fromkeys(row["ansatz"] for row in rows):
        group = [row for row in rows if row["ansatz"] == ansatz]
        w = np.array([row["truncation_per_site"] for row in group])
        if FACTORIZED_TAG in ansatz:
            lines.append(f"{ansatz}: not extrapolated, a factorized run also has the truncation of its fit")
        elif len(np.unique(w)) < 2 or np.any(w <= 0):
            lines.append(f"{ansatz}: not extrapolated, needs two or more different nonzero truncations")
        elif len(np.unique(w)) < len(w):
            lines.append(f"{ansatz}: not extrapolated, two runs have the same truncation")
        else:
            lines.append(f"{ansatz}: zero truncation limits from {len(group)} runs, truncation per site {w.min():.3e} to "
                         f"{w.max():.3e} (their difference is the uncertainty, see OverlapVsTruncation.py)")
            for name, x in (("w", w), ("sqrt(w)", np.sqrt(w))):
                y0, err, slope = Extrapolate(x, [row["infidelity_per_site"] for row in group])
                error = "no fit error from 2 points" if np.isnan(err) else f"fit error {err:.1e}"
                overlaps = (f"overlap per site {np.exp(-y0 / 2):.8f}, per cell "
                            f"{np.exp(-y0 * group[0]['sites_per_cell'] / 2):.8f}") if y0 >= 0 else \
                    "negative, so the truncations are too large for this fit"
                lines.append(f"    linear in {name}: infidelity per site {y0:.6e} ({error}, slope {slope:.3g}), {overlaps}")
    return lines


def CheckedRunDirs(dmrg_dir, gutz_dirs, shift):
    """ (dmrg_dir, gutz_dirs) normalized; raises if one is missing or two of gutz_dirs have the same overlap file """
    dmrg_dir, gutz_dirs = os.path.normpath(dmrg_dir), [os.path.normpath(d) for d in gutz_dirs]
    for d in [dmrg_dir] + gutz_dirs:
        if not os.path.isdir(d):
            raise FileNotFoundError(f"no such directory: {d}")
    overlap_files = [OverlapOutputFile(dmrg_dir, d, shift) for d in gutz_dirs]
    for d, path in zip(gutz_dirs, overlap_files):
        if overlap_files.count(path) > 1:
            raise ValueError(f"{d}: another Gutzwiller directory has the same overlap file {path}")
    return dmrg_dir, gutz_dirs


def OverlapColumns(eta, L):
    """ the columns of a table on the overlap eta per unit cell of L sites """
    return {"sites_per_cell": L, "overlap_per_cell": eta, "overlap_per_site": eta ** (1 / L),
            "infidelity_per_site": -2 * np.log(eta) / L}


def WriteTable(path, comments, columns, rows):
    """ the csv of the columns of rows (dictionaries) after the '#' lines comments; also printed """
    with open(path, "w", newline="") as f:
        f.writelines(f"# {line}\n" for line in comments)
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows([f"{row[c]:.12g}" if isinstance(row[c], float) else row[c] for c in columns] for row in rows)
    print(Path(path).read_text() + f"written to {path}")


def TableArguments(description):
    """ the command line arguments of an overlap table: dmrg_dir, gutzwiller_dirs (the runs of the list files in their
        place), shift, output """
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dmrg_dir")
    parser.add_argument("gutzwiller_dirs", nargs="+", help="run directories, or text files listing them")
    parser.add_argument("--shift", type=int, choices=(0, 1), default=0,
                        help="1: shift the Gutzwiller states by one column (OverlapRunner.py --shift)")
    parser.add_argument("--output", default=None, help="the file name of the table in dmrg_dir")
    args = parser.parse_args()
    args.gutzwiller_dirs = [d for arg in args.gutzwiller_dirs
                            for d in (ReadRunList(arg) if os.path.isfile(arg) else [arg])]
    return args


def OverlapVsTruncation(dmrg_dir, gutz_dirs, shift=False, output=None):
    """ the table of the overlaps of dmrg_dir with gutz_dirs against their truncations (see the module docstring), written
        to output in dmrg_dir. Returns its rows. """
    dmrg_dir, gutz_dirs = CheckedRunDirs(dmrg_dir, gutz_dirs, shift)
    # all of the logs and states before the first overlap, which can take hours
    truncations = [SlaterTruncation(d) for d in gutz_dirs]
    for d in [dmrg_dir] + gutz_dirs:
        PsiFile(d)

    rows = []
    for d, trunc in zip(gutz_dirs, truncations):
        eta, L = Overlap(dmrg_dir, d, shift)
        if L != trunc["n_sites"]:
            raise ValueError(f"{d}: {L} sites per unit cell in the MPS, {trunc['n_sites']} in the log {RunLog(d)}")
        if trunc["gluing_weight_per_site"] > GLUING_WARNING_RATIO * trunc["truncation_per_site"]:
            print(f"WARNING: {d}: the gluing error of the iMPS, {trunc['gluing_weight_per_site']:.2e} per site, is not "
                  f"negligible compared with its truncation {trunc['truncation_per_site']:.2e}")
        row = {"gutzwiller_run": os.path.basename(d), "ansatz": AnsatzName(d), **trunc, **OverlapColumns(eta, L)}
        rows.append(row)
    rows.sort(key=lambda row: (row["ansatz"], -row["truncation_per_site"]))

    path = os.path.join(dmrg_dir, output or f"overlap_vs_truncation{'_shifted' if shift else ''}.csv")
    lines = [f"DMRG: {os.path.abspath(dmrg_dir)}",
             "truncation_per_site: sum of the Schmidt weights discarded at the bonds of the Slater iMPS unit cell / spin "
             "sites; infidelity_per_site: -ln|overlap_per_cell|^2 / spin sites (OverlapVsTruncation.py)"]
    if shift:
        lines.append("the Gutzwiller states are shifted by one column")
    lines += ExtrapolationLines(rows)
    WriteTable(path, lines, COLUMNS, rows)
    return rows


if __name__ == "__main__":
    args = TableArguments(__doc__)
    OverlapVsTruncation(args.dmrg_dir, args.gutzwiller_dirs, shift=bool(args.shift), output=args.output)
