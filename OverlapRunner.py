"""
    python OverlapRunner.py <dir1> <dir2> [psi1_filename] [psi2_filename] [--shift 0|1]

    <psi1|psi2> for the MPS pickled in dir1 and dir2 (or their pklFiles_ siblings, see ResultsIO.FindPsi). A psi
    filename "auto" (or omitted) takes the DMRG or Gutzwiller MPS found. A directory of an SU(2) DMRG run
    (SU2DMRG/run_su2_dmrg.jl: psi.jld2, u1/) gives its state converted to U(1), <dir>/u1 (SU2DMRG/export_u1.jl),
    loaded by SU2StateToTenpy.LoadSU2StateAsMPS with the sites of the other MPS; an error if it has no u1 export.
    The two MPS must be on the same lattice, in the same MPS order (CheckSameLattice), else an error.
    For an infinite MPS the overlap is per unit cell: the dominant eigenvalue eta of the mixed transfer matrix (the
    overlap of N unit cells is eta^N); also |eta|^(1/L), per site.
    --shift 1: <psi1|T|psi2> instead, T the translation of the iMPS psi2 by one column, Ly MPS sites to the right
    (MPS.roll_mps_unit_cell(Ly)); only for an infinite MPS of the triangular YC cylinder, whose Ly is read from the
    lattice of dir2 and checked against its directory name (ColumnShiftLy), else an error.
    Written to dir1/overlap_<dir2 name>.txt (_shifted.txt for --shift 1), the dir2 name without Lx, Ly, bc_MPS and
    geometry (ShortRunName). Sent to the cluster by JobUtilities/SubmitOverlap.sh.
"""
import argparse
import os
import re
import warnings

from ResultsIO import FindPsi, LoadPath

SU2_PSI_FILE, SU2_U1_DIR, SU2_U1_INDEX = "psi.jld2", "u1", "u1_mps.json"
# the geometry directory of the DMRG and SU(2) DMRG runs (Main.TriangularGeometryDirName), the parent of a run directory
TRIANGULAR_GEOMETRY_DIR_NAME = re.compile(r"Lx_\d+_Ly_(\d+)_bc_[op]+_(YC|XC)(?:_rm_.+)?")
SHIFT_GEOMETRY = "YC"  # the only geometry of --shift
# the parts of a run directory name left out of the output file name, also in JobUtilities/SubmitOverlap.sh (the log)
SHARED_NAME_PARTS = (r"_(infinite|finite)_", r"_Lx_[0-9]+_", r"_Ly_[0-9]+_", r"_(YC|XC)_")


def IsSU2Run(results_dir):
    """ a results directory of an SU(2) DMRG run: its psi.jld2 or u1/ (symlinks too, after move_su2_heavy_files) """
    return any(os.path.lexists(os.path.join(results_dir, name)) for name in (SU2_PSI_FILE, SU2_U1_DIR))


def SU2U1Dir(results_dir):
    """ the U(1) export (u1/) of the SU(2) DMRG run in results_dir; raises if it has none """
    u1_dir = os.path.join(results_dir, SU2_U1_DIR)
    if not os.path.isfile(os.path.join(u1_dir, SU2_U1_INDEX)):
        raise FileNotFoundError(f"{results_dir} is an SU(2) DMRG run without the U(1) state {u1_dir}/{SU2_U1_INDEX}: "
                                f"export it with julia --project=SU2DMRG SU2DMRG/export_u1.jl "
                                f"{os.path.join(results_dir, SU2_PSI_FILE)} {u1_dir}")
    return u1_dir


def LoadCanonicalPsi(psi_file):
    psi = LoadPath(psi_file)
    psi.canonical_form()
    return psi


def LoadCanonicalSU2Psi(u1_dir, site=None):
    """ the U(1) export u1_dir of an SU(2) DMRG state as a tenpy MPS, on copies of site (default S^z conserving) """
    import json
    from SU2StateToTenpy import LoadSU2StateAsMPS
    print(f"loading {u1_dir}")
    sites = None
    if site is not None:
        with open(os.path.join(u1_dir, SU2_U1_INDEX)) as f:
            sites = [site] * json.load(f)["N_sites"]
    psi = LoadSU2StateAsMPS(u1_dir, sites=sites)
    psi.canonical_form()
    return psi


def MPSSitePositions(results_dir, psi, is_su2):
    """
        (positions, source): the lattice positions of the MPS sites of psi, the MPS of results_dir (of its unit cell
        for an iMPS), and the file they are from. An SU(2) DMRG run: its geometry.json (SU2DMRG/export_geometry.py, the
        tenpy lattice). A tenpy run: its mps_lattice.pkl (Gutzwiller), else lattice.pkl (DMRG: the lattice of the
        correlations, whose first psi.L MPS sites are those of the MPS, Main.CorrelationsLattice), else for the older
        Gutzwiller runs the lattice rebuilt from the case dir name (PostProcess); raises if none of them.
    """
    import json
    import numpy as np
    from ResultsIO import FindPkl, LoadLattice, LATTICE_FILE, MPS_LATTICE_FILE

    if is_su2:
        path = os.path.join(results_dir, "geometry.json")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{results_dir} is an SU(2) DMRG run without its {path}")
        with open(path) as f:
            geometry = json.load(f)
        assert geometry["bc_MPS"] == psi.bc and geometry["N_sites"] == psi.L, \
            f"{path}: {geometry['bc_MPS']} with {geometry['N_sites']} sites, its u1/ state {psi.bc} with {psi.L}"
        return np.array(geometry["positions"], dtype=float), path

    lat, source = None, None
    for fname in (MPS_LATTICE_FILE, LATTICE_FILE):
        if FindPkl(results_dir, fname) is not None:
            lat, source = LoadLattice(results_dir, fname), str(FindPkl(results_dir, fname))
            break
    if lat is None:
        from PostProcess import (KAGOME_GUTZWILLER_CASE_NAME, TRIANGULAR_GUTZWILLER_CASE_NAME,
                                 _legacy_kagome_mps_lattice, _legacy_triangular_mps_lattice)
        name = os.path.basename(os.path.normpath(results_dir))
        for pattern, legacy_mps_lattice in ((TRIANGULAR_GUTZWILLER_CASE_NAME, _legacy_triangular_mps_lattice),
                                            (KAGOME_GUTZWILLER_CASE_NAME, _legacy_kagome_mps_lattice)):
            if pattern.match(name):
                lat, source = legacy_mps_lattice(psi, results_dir), f"the case dir name {name}"
                break
    if lat is None:
        raise FileNotFoundError(f"the lattice of {results_dir} is unknown: no {MPS_LATTICE_FILE} or {LATTICE_FILE}, "
                                f"and not a Gutzwiller case dir name")
    assert lat.bc_MPS == psi.bc, f"{source}: bc_MPS {lat.bc_MPS}, the MPS {psi.bc}"
    assert lat.N_sites >= psi.L and (lat.N_sites == psi.L or not psi.finite), \
        f"{source}: {lat.N_sites} sites, the {psi.bc} MPS {psi.L}"
    return np.array([lat.position(lat.mps2lat_idx(i)) for i in range(psi.L)], dtype=float), source


def CheckSameLattice(dirs, psis, su2):
    """ asserts that the MPS of the two run directories are on the same lattice, in the same MPS order: the same bc,
        number of sites and positions of the MPS sites (up to a translation of the whole lattice) """
    import numpy as np
    (pos1, src1), (pos2, src2) = (MPSSitePositions(d, psi, is_su2) for d, psi, is_su2 in zip(dirs, psis, su2))
    psi1, psi2 = psis
    assert psi1.bc == psi2.bc and psi1.L == psi2.L, \
        f"different MPS: {psi1.bc} with {psi1.L} sites ({dirs[0]}), {psi2.bc} with {psi2.L} sites ({dirs[1]})"
    rel1, rel2 = pos1 - pos1[0], pos2 - pos2[0]
    diff = np.flatnonzero(np.any(np.abs(rel1 - rel2) > 1e-8, axis=1))
    assert len(diff) == 0, (f"different lattices or MPS orders: MPS site {diff[0]} is at {rel1[diff[0]]} ({src1}), "
                            f"{rel2[diff[0]]} ({src2}), relative to site 0; {len(diff)} of {len(rel1)} sites differ")
    print(f"the same lattice and MPS order: {src1}, {src2}")


def NameGeometry(results_dir):
    """
        (geometry, Ly, name) of the triangular cylinder of results_dir from its directory name: a Gutzwiller run by its
        own name (Main.GutzwillerCaseDirName, PostProcess.TRIANGULAR_GUTZWILLER_CASE_NAME), a DMRG or SU(2) DMRG run by
        that of its parent, the geometry directory Lx_<Lx>_Ly_<Ly>_bc_<bc>_<geometry> (Main.TriangularGeometryDirName).
        geometry: YC, XC or YC<Ly>-1 (the helical YC cylinder). None if neither name is of a triangular run.
    """
    from pathlib import Path
    from PostProcess import TRIANGULAR_GUTZWILLER_CASE_NAME
    path = Path(os.path.normpath(results_dir))
    match = TRIANGULAR_GUTZWILLER_CASE_NAME.match(path.name)
    if match is not None:
        return match.group(3), int(match.group(2)), path.name
    match = TRIANGULAR_GEOMETRY_DIR_NAME.fullmatch(path.parent.name)
    if match is not None:
        return match.group(2), int(match.group(1)), path.parent.name
    return None


def LatticeGeometry(results_dir, is_su2):
    """
        (geometry, Ly, bc_MPS, source) of the lattice of results_dir: an SU(2) DMRG run by its geometry.json, a tenpy run
        by its mps_lattice.pkl (Gutzwiller), else lattice.pkl (DMRG). geometry: Kagome, YC, XC or YC<Ly>-1 (helical, by
        the shift lat.bc_shift). None for a tenpy run with neither (an older Gutzwiller run).
    """
    import json
    from tenpy.models.lattice import Kagome
    from ResultsIO import FindPkl, LoadLattice, LATTICE_FILE, MPS_LATTICE_FILE

    if is_su2:
        path = os.path.join(results_dir, "geometry.json")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{results_dir} is an SU(2) DMRG run without its {path}")
        with open(path) as f:
            g = json.load(f)
        return g["lattice"], int(g["Ly"]), g["bc_MPS"], path
    for fname in (MPS_LATTICE_FILE, LATTICE_FILE):
        path = FindPkl(results_dir, fname)
        if path is None:
            continue
        lat = LoadLattice(results_dir, fname)
        Ly = int(lat.Ls[1])
        if isinstance(lat, Kagome):
            return "Kagome", Ly, lat.bc_MPS, str(path)
        from JiangAnalysis import _LatticeGeometry
        try:
            geometry = _LatticeGeometry(lat)
        except ValueError as e:
            raise ValueError(f"{path}: not a triangular lattice ({e})") from e
        if geometry == "YC" and lat.bc_shift is not None and int(lat.bc_shift[0]) != 0:
            geometry = f"YC{Ly}-1"
        return geometry, Ly, lat.bc_MPS, str(path)
    return None


def ColumnShiftLy(results_dir, is_su2):
    """
        Ly, the MPS sites of one column of the iMPS of results_dir, for --shift. Read from its lattice (LatticeGeometry;
        an older Gutzwiller run without a lattice file: its directory name alone) and checked against its directory
        name (NameGeometry): the same geometry and Ly. Raises unless it is the triangular YC cylinder (not helical)
        with an infinite MPS. Needs no MPS, so that a wrong directory fails before loading the states.
    """
    name = NameGeometry(results_dir)
    if name is None:
        raise ValueError(f"--shift: no triangular geometry and Ly in the name of {results_dir} (a Gutzwiller case dir "
                         f"name) or of its parent (Lx_<Lx>_Ly_<Ly>_bc_<bc>_<geometry>)")
    geometry, Ly, source = name
    lattice = LatticeGeometry(results_dir, is_su2)
    if lattice is not None:
        lat_geometry, lat_Ly, bc_MPS, lat_source = lattice
        if (lat_geometry, lat_Ly) != (geometry, Ly):
            raise ValueError(f"--shift: the lattice {lat_source} is {lat_geometry} with Ly = {lat_Ly}, the directory "
                             f"name {source} {geometry} with Ly = {Ly}")
        assert bc_MPS == "infinite", f"--shift needs an infinite MPS, {lat_source} is {bc_MPS}"
        source = f"{lat_source} and the directory name {source}"
    else:
        source = f"the directory name {source} (no lattice file)"
    if geometry != SHIFT_GEOMETRY:
        raise ValueError(f"--shift is for the triangular {SHIFT_GEOMETRY} cylinder only, {results_dir} is {geometry}")
    print(f"--shift: triangular {geometry}, Ly = {Ly} ({source})")
    return Ly


def ShiftByOneColumn(psi, Ly):
    """ the iMPS psi translated by one column, Ly MPS sites to the right (in place, exact: the unit cell rolled) """
    assert psi.bc == "infinite", f"--shift needs an infinite MPS, not {psi.bc}"
    assert psi.L % Ly == 0, f"the {psi.L} sites of the iMPS unit cell are not whole columns of Ly = {Ly}"
    psi.roll_mps_unit_cell(Ly)


def ShortRunName(results_dir):
    """ the name of results_dir without its bc_MPS, Lx, Ly and geometry (YC, XC), which are those of the other run of the
        overlap (CheckSameLattice). The helical YC<Ly>-1 stays: the site positions don't tell it from YC. The full name
        if nothing else is in it. """
    name = os.path.basename(os.path.normpath(results_dir))
    short = f"_{name}_"
    for part in SHARED_NAME_PARTS:
        short = re.sub(part, "_", short, count=1)
    return short.strip("_") or name


def OverlapOutputFile(dir1, dir2, shift=False):
    return os.path.join(dir1, f"overlap_{ShortRunName(dir2)}{'_shifted' if shift else ''}.txt")


def CalculateOverlap(dir1, dir2, psi1_filename="auto", psi2_filename="auto", shift=False):
    """ <psi1|psi2> (per unit cell for an infinite MPS), or for shift <psi1|T|psi2>, T the translation of psi2 by one
        column (ColumnShiftLy), written to OverlapOutputFile(dir1, dir2, shift). Returns it. """
    dirs, fnames = (dir1, dir2), (psi1_filename, psi2_filename)
    su2 = [IsSU2Run(d) for d in dirs]
    for d, fname, is_su2 in zip(dirs, fnames, su2):
        assert not (is_su2 and fname != "auto"), f"{d} is an SU(2) DMRG run, its state is u1/, not {fname}"
    shift_Ly = ColumnShiftLy(dir2, su2[1]) if shift else None  # before loading the states
    # the SU(2) states first checked to have their U(1) export, before loading anything
    psi_files = [SU2U1Dir(d) if is_su2 else FindPsi(d, None if fname == "auto" else fname)
                 for d, fname, is_su2 in zip(dirs, fnames, su2)]
    assert None not in psi_files, f"no MPS in {[d for d, f in zip(dirs, psi_files) if f is None]}"

    psis = [None if is_su2 else LoadCanonicalPsi(f) for f, is_su2 in zip(psi_files, su2)]
    # an SU(2) state on the sites of the other MPS (the same legs for the overlap)
    other_site = next((psi.sites[0] for psi in psis if psi is not None), None)
    psis = [LoadCanonicalSU2Psi(f, other_site) if is_su2 else psi for f, psi, is_su2 in zip(psi_files, psis, su2)]
    psi1, psi2 = psis
    CheckSameLattice(dirs, psis, su2)
    if shift:
        ShiftByOneColumn(psi2, shift_Ly)

    infinite = psi1.bc == "infinite"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # tenpy's warning that the iMPS overlap is per unit cell
        eta = psi1.overlap(psi2, understood_infinite=True) if infinite else psi1.overlap(psi2)

    lines = [f"psi1: {psi_files[0]} (bc={psi1.bc}, L={psi1.L}, chi={max(psi1.chi)})",
             f"psi2: {psi_files[1]} (bc={psi2.bc}, L={psi2.L}, chi={max(psi2.chi)})",
             f"<psi1|psi2> = {complex(eta):.12f}, abs = {abs(eta):.12f}"]
    if shift:
        lines.insert(2, f"T: psi2 shifted by one column, Ly = {shift_Ly} MPS sites to the right")
        lines[-1] = lines[-1].replace("<psi1|psi2>", "<psi1|T|psi2>")
    if infinite:
        lines[-1] += f", abs per site = {abs(eta) ** (1 / psi1.L):.12f} (per unit cell: dominant eigenvalue of " \
                     f"the mixed transfer matrix)"
    with open(OverlapOutputFile(dir1, dir2, shift), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return eta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dir1")
    parser.add_argument("dir2")
    parser.add_argument("psi1_filename", nargs="?", default="auto")
    parser.add_argument("psi2_filename", nargs="?", default="auto")
    parser.add_argument("--shift", type=int, choices=(0, 1), default=0,
                        help="1: shift psi2 by one column (Ly MPS sites), triangular YC iMPS only")
    args = parser.parse_args()
    CalculateOverlap(args.dir1, args.dir2, args.psi1_filename, args.psi2_filename, shift=bool(args.shift))
