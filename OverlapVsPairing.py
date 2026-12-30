"""
    python OverlapVsPairing.py <dmrg_dir> <list file> [--shift 0|1] [--output <name>]

    Table of the overlaps of the DMRG iMPS of dmrg_dir with Z2{pi}A Gutzwiller iMPS (model_type Z2piA) against their
    on-site pairing zeta. The list file has the path of a Gutzwiller run in each line (ResultsIO.ReadRunList), as for
    JobUtilities/SubmitOverlaps.py, which sends the overlap jobs; run directories may also be given instead of it.
    Writes dmrg_dir/overlap_vs_onsite_pairing.csv (_shifted for --shift 1, or --output), replacing an existing one, a
    row per run in order of zeta.

    Only collects the results of finished overlap jobs, dmrg_dir/overlap_<run>.txt. A run without one, or whose file is
    of other runs or older than the states, is not in the table but named in a '#' line and printed.

    onsite_pairing: zeta, from the _zeta_ of the run directory name.
    overlap_per_cell, overlap_per_site, infidelity_per_site, and the truncation of the Slater iMPS from the run.out of
    the Gutzwiller run (slater_chi, truncation_per_site, max_bond_truncation): as in OverlapVsTruncation.py. The
    truncation is nan if it can't be read. It also changes the overlap, so the effect of zeta is seen only between runs
    of about the same truncation, or if it is larger than the change of the overlap with the truncation at a fixed zeta.
"""
import os
import re

import numpy as np

from OverlapVsTruncation import (AnsatzName, CheckedRunDirs, NoStoredOverlap, OverlapColumns, SlaterTruncation,
                                 StoredOverlap, TableArguments, WriteTable)

MODEL_PREFIX = "Z2piA_"  # Main.model_type_Z2_pi_A (a slow import)
PAIRING_TAG = re.compile(r"_zeta_([^_]+)(?=_|$)")  # Main.GutzwillerCaseDirName
TRUNCATION_COLUMNS = ("slater_chi", "truncation_per_site", "max_bond_truncation")
COLUMNS = ("onsite_pairing", "overlap_per_cell", "overlap_per_site", "infidelity_per_site", *TRUNCATION_COLUMNS,
           "sites_per_cell", "gutzwiller_run")


def OnsitePairing(gutz_dir):
    """ zeta of a Z2{pi}A run, from its directory name """
    name = os.path.basename(os.path.normpath(gutz_dir))
    match = PAIRING_TAG.search(name)
    if not name.startswith(MODEL_PREFIX) or match is None:
        raise ValueError(f"{name} is not a run of the Z2{{pi}}A ansatz, {MODEL_PREFIX}..._zeta_<onsite pairing>")
    return float(match.group(1))


def Truncation(gutz_dir, L):
    """ TRUNCATION_COLUMNS of the run of L spin sites per cell, nan if its log doesn't have them """
    try:
        truncation = SlaterTruncation(gutz_dir)
    except (FileNotFoundError, ValueError) as e:
        print(f"WARNING: no truncation: {e}")
        return dict.fromkeys(TRUNCATION_COLUMNS, np.nan)
    if L != truncation["n_sites"]:
        raise ValueError(f"{gutz_dir}: {L} sites per unit cell in the MPS, {truncation['n_sites']} in its log")
    return {c: truncation[c] for c in TRUNCATION_COLUMNS}


def OverlapVsPairing(dmrg_dir, gutz_dirs, shift=False, output=None):
    """ the table of the stored overlaps of dmrg_dir with gutz_dirs against their on-site pairing (see the module
        docstring), written to output in dmrg_dir. Returns its rows. """
    dmrg_dir, gutz_dirs = CheckedRunDirs(dmrg_dir, gutz_dirs, shift)
    pairings = [OnsitePairing(d) for d in gutz_dirs]
    rows, missing = [], []
    for d, pairing in zip(gutz_dirs, pairings):
        name = os.path.basename(d)
        try:
            eta, L = StoredOverlap(dmrg_dir, d, shift)
        except NoStoredOverlap as e:
            print(f"WARNING: not in the table: {e}")
            missing.append(name)
            continue
        rows.append({"gutzwiller_run": name, "ansatz": PAIRING_TAG.sub("", AnsatzName(d)), "onsite_pairing": pairing,
                     **OverlapColumns(eta, L), **Truncation(d, L)})
    if not rows:
        raise FileNotFoundError(f"no overlaps{' (shifted)' if shift else ''} of the {len(gutz_dirs)} runs in "
                                f"{dmrg_dir}")
    # at the same zeta by decreasing truncation, as OverlapVsTruncation.py
    rows.sort(key=lambda row: (row["ansatz"], row["onsite_pairing"], -np.nan_to_num(row["truncation_per_site"])))

    comments = [f"DMRG: {os.path.abspath(dmrg_dir)}"]
    comments += [f"ansatz: {ansatz}" for ansatz in dict.fromkeys(row["ansatz"] for row in rows)]
    comments.append("infidelity_per_site: -ln|overlap_per_cell|^2 / spin sites; truncation_per_site: of the Slater "
                    "iMPS (OverlapVsTruncation.py)")
    if shift:
        comments.append("the Gutzwiller states are shifted by one column")
    comments += [f"no overlap in the table for {name}" for name in missing]
    path = os.path.join(dmrg_dir, output or f"overlap_vs_onsite_pairing{'_shifted' if shift else ''}.csv")
    WriteTable(path, comments, COLUMNS, rows)
    return rows


if __name__ == "__main__":
    args = TableArguments(__doc__)
    OverlapVsPairing(args.dmrg_dir, args.gutzwiller_dirs, shift=bool(args.shift), output=args.output)
