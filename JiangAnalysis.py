"""
Per-case analysis of a ground state along the lines of S. Jiang, White, Kivelson and H.-C. Jiang, PRL 137, 056703
(2026) (the LE / HE states of the J1-J2 model on the triangular lattice): the sign of the real-space correlations and
its Fourier transform (their Fig. 5), the nearest neighbor correlations by bond type (their Fig. 1), the J1-J2
energies and the Schmidt spectrum. Run by the "jiang_analysis" post-process (PostProcess.py); the comparisons between
states are in Analysis.py.
"""
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from mpl_toolkits.axes_grid1 import make_axes_locatable
from tenpy.networks.site import SpinHalfSite

from Main import (BuildTriangularLattice, calculateGutzwillerEnergiesJ1J2, DEFAULT_J1_E2, DelzFromDirName,
                  J1e2FromDirName, LatticeOfMPSByRings)
from ResultsIO import LoadLattice
from WaveFunctionProperties import (_reference_site_index, WrapAroundCylinder, HasRemovedSites, LatticeSiteExists,
                                    CentralColumnCutBond)

KS_FILES = {"xx": "ks_xx.csv", "zz": "ks_zz.csv"}
CORR_FILES = {"xx": "spin_corr_xx_x.csv", "zz": "spin_corr_zz_x.csv"}
JIANG_J2S = (0.1, 0.11, 0.125, 0.13, 0.14)
SIGN_AMPLITUDE_CUTOFF = 5e-5  # Fig. 5 of Jiang et al.: sites with smaller |<S_r0.S_r>| have no definite sign

def _case_title(results_dir):
    """Short title from the directory name, e.g. 'J2=0.08, Delz=0.7' (falls back to the directory name)."""
    name = Path(results_dir).name
    j2 = re.search(r"J2_([0-9.]+?)(?:_|$)", name)
    delz = DelzFromDirName(name)
    if j2:
        J1_e2 = J1e2FromDirName(name)
        return (rf"$J_2$={j2.group(1)}" + (rf", $\Delta$={delz:g}" if delz is not None else "")
                + (rf", $J_1^{{e_2}}$={J1_e2:g}" if J1_e2 != DEFAULT_J1_E2 else ""))

    vz = re.search(r"jasNNzz_([0-9.]+?)_", name)
    if vz:
        return r"$v_{z}=$" + rf"${vz.group(1)}$"
    vxy = re.search(r"jasNNxy_([0-9.]+?)_", name)
    if vxy:
        return r"$v_{xy}=$" + rf"${vxy.group(1)}$"
    if name.startswith("Dirac"):
        return "no Jastrow"
    return name


def _reference_lattice():
    """1x1 YC triangular lattice (lattice spacing 1). the structure factor plots only need the lattice for its
    reciprocal basis (to tile the BZ), which is the same for all triangular runs, so the lattice.pkl of each
    run is not needed (it is not copied from the cluster)."""
    return BuildTriangularLattice(1, 1, SpinHalfSite(None), "finite", ("open", "open"), "YC")


def _state_label(results_dir):
    """e.g. 'flux=1.0' (+ ', monQ=1' / ', gs=1' when not 0, ', vpar=0' if in the name), falls back to _case_title."""
    name = Path(results_dir).name
    flux = re.search(r"flux_([0-9.]+?)_", name)
    if flux is None:
        return _case_title(results_dir)
    label = r"flux=$\pi$" if float(flux.group(1)) == 1.0 else f"flux={flux.group(1)}"  # flux in units of pi
    for tag, key in (("monQ", "monQ"), ("gs", "gsindex")):
        value = re.search(rf"{key}_(-?\d+)", name)
        if value and value.group(1) != "0":
            label += f", {tag}={value.group(1)}"
    if _Helical(results_dir):
        label += ", " + re.search(r"_(YC\d+-1)", name).group(1)
    vpar = re.search(r"_vpar_(\d)", name)
    if vpar:
        label += f", vpar={vpar.group(1)}"
    jastrow = _case_title(results_dir)
    return label if jastrow in ("no Jastrow", name) else f"{label}, {jastrow}"


def _LoadCorrelationsOnCylinder(results_dir, lat=None):
    """
        <S_i.S_j> = 2 <SxSx> + <SzSz> (SxSx = SySy by U(1)) from the spin_components post-process
        (spin_corr_xx_x.csv, spin_corr_zz_x.csv), and the lattice of its sites (lattice.pkl). Not spin_corr_x.csv:
        in older runs it is on a different block of sites than lattice.pkl.
        lat: the lattice of the correlations, for directories without lattice.pkl (not copied from the cluster).
    """
    results_dir = Path(results_dir)
    C_xx, C_zz = (np.loadtxt(results_dir / CORR_FILES[comp]) for comp in ("xx", "zz"))
    lat = LoadLattice(results_dir) if lat is None else lat
    assert C_xx.shape == C_zz.shape == (lat.N_sites, lat.N_sites), \
        f"correlations of shape {C_xx.shape} aren't on the {lat.N_sites} sites of the lattice"
    return 2 * C_xx + C_zz, lat


def _LoadTotalStructureFactor(results_dir):
    """ks and S(k) = 2 S_xx(k) + S_zz(k) from ks_xx.csv, ks_zz.csv."""
    xx, zz = (np.loadtxt(Path(results_dir) / KS_FILES[comp]) for comp in ("xx", "zz"))
    assert np.allclose(xx[:, :2], zz[:, :2]), "xx and zz structure factors are on different k grids"
    return xx[:, :2], 2 * xx[:, 2] + zz[:, 2]


def _Geometry(results_dir):
    """'YC' or 'XC', from the Gutzwiller case directory name (the helical YC cylinder is named YC<Ly>-1, see
    _Helical). Only for directories without lattice.pkl; otherwise use _LatticeGeometry (the DMRG case directory
    names don't carry the geometry, their parent directory does)."""
    geometry = re.search(r"_(YC|XC)(?:\d+-1)?(?:_|$)", Path(results_dir).name)
    assert geometry is not None, f"no geometry (YC / XC) in the directory name {Path(results_dir).name}"
    return geometry.group(1)


def _LatticeGeometry(lat):
    """'YC' or 'XC' of a triangular lattice of BuildTriangularLattice, by its Bravais basis: YC a_2 = (1/2, sqrt(3)/2)
    (also of the helical YC cylinder, whose shift is in lat.bc_shift), XC a_2 = (0, sqrt(3))."""
    basis = np.asarray(lat.basis)
    for geometry, a2 in (("YC", (0.5, np.sqrt(3) / 2)), ("XC", (0.0, np.sqrt(3)))):
        if np.allclose(basis, [(1.0, 0.0), a2]):
            return geometry
    raise ValueError(f"the lattice basis {basis.tolist()} is neither the YC nor the XC triangular basis")


def _Helical(results_dir):
    """Whether results_dir is of the helical YC cylinder, YC<Ly>-1 in its name (Main.GutzwillerCaseDirName)."""
    return re.search(r"_YC\d+-1(?:_|$)", Path(results_dir).name) is not None


def _LatticeBC(lat):
    """The bc argument of BuildTriangularLattice that rebuilds the boundary conditions of the tenpy lattice lat,
    with the shift of a helical cylinder (lat.bc_shift) in place of 'periodic' around it."""
    bc = ["open" if is_open else "periodic" for is_open in lat.bc]
    if lat.bc_shift is not None and int(lat.bc_shift[0]) != 0:
        bc[1] = int(lat.bc_shift[0])
    return tuple(bc)


def _ColumnsLattice(lat_pkl, n_columns, site=None):
    """The lattice of the first n_columns columns of the MPS of lattice.pkl: its geometry, circumference, bc and
    MPS order (site default SpinHalfSite(None)). Its sites are the first sites of lat_pkl, which is checked."""
    if HasRemovedSites(lat_pkl):
        raise ValueError("can't rebuild the columns of a lattice with removed sites, use lattice.pkl itself")
    lat = BuildTriangularLattice(n_columns, lat_pkl.Ls[1], SpinHalfSite(None) if site is None else site,
                                 lat_pkl.bc_MPS, _LatticeBC(lat_pkl), _LatticeGeometry(lat_pkl))
    n_common = min(lat.N_sites, lat_pkl.N_sites)
    assert np.allclose([lat.position(lat.mps2lat_idx(i)) for i in range(n_common)],
                       [lat_pkl.position(lat_pkl.mps2lat_idx(i)) for i in range(n_common)]), \
        "the rebuilt lattice doesn't match lattice.pkl"
    return lat


def _LoadLongCorrelationsBlock(results_dir):
    """
        <S_i.S_j> of spin_corr_x.csv (older runs: between the first N sites of the infinite MPS, more columns than
        lattice.pkl) and the cylinder of its N / (sites per column) columns, with the geometry, circumference and
        boundary conditions of lattice.pkl.
    """
    results_dir = Path(results_dir)
    C = np.real_if_close(np.loadtxt(results_dir / "spin_corr_x.csv", dtype=np.complex128), tol=1e6)
    lat_pkl = LoadLattice(results_dir)
    if HasRemovedSites(lat_pkl):  # finite: spin_corr_x.csv is on all the sites of lattice.pkl
        assert C.shape == (lat_pkl.N_sites, lat_pkl.N_sites), \
            f"spin_corr_x.csv is {C.shape}, not on the {lat_pkl.N_sites} sites of lattice.pkl"
        return C, lat_pkl
    sites_per_column = lat_pkl.N_sites_per_ring
    assert C.shape[0] % sites_per_column == 0, \
        f"{C.shape[0]} correlated sites are not whole columns of {sites_per_column} sites"
    return C, _ColumnsLattice(lat_pkl, C.shape[0] // sites_per_column)


def _NearestNeighborBonds(C, lat, pairs_key="nearest_neighbors"):
    """
        The nearest neighbor bonds (or those of another key of lat.pairs) of lat inside the correlated block (each
        counted once): a list of (column of the first site, r_i, r_j, <S_i.S_j>). r_j is not wrapped around the
        cylinder, so r_j - r_i is the bond vector. On a helical cylinder the bonds crossing the seam go to the next / previous column. Bonds to
        removed sites (Main.ParseRemovedSites) are skipped.
    """
    Lx, Ly = lat.Ls
    bonds = []
    for u1, u2, dx in lat.pairs[pairs_key]:
        dx = np.asarray(dx)
        for i in range(lat.N_sites):
            x, y, u = lat.mps2lat_idx(i)
            x_j, y_j = WrapAroundCylinder(lat, x + dx[0], y + dx[1])
            if u != u1 or not 0 <= x_j < Lx or not LatticeSiteExists(lat, [x_j, y_j, u2]):
                continue
            j = lat.lat2mps_idx([x_j, y_j, u2])
            bonds.append((x, lat.position([x, y, u1]), lat.position([x + dx[0], y + dx[1], u2]), C[i, j]))
    return bonds


CORR_ROW_FILE = "spin_corr_row_x.csv"
ENERGIES_FILE = "energies_vs_J2.txt"
DEFAULT_ROW_COLUMNS_PER_LY = 4  # columns of the window of CalculateCorrelationRow, in units of Ly


def CalculateCorrelationRow(psi, results_dir, n_columns=None):
    """
        <S_r0.S_r> between a reference site r0 (the closest to the center) and all the sites of a window of
        n_columns columns (default DEFAULT_ROW_COLUMNS_PER_LY * Ly; for a finite MPS, all of lattice.pkl), longer
        than the window of lattice.pkl, for the sign Fourier transform of Fig. 5 of Jiang et al. (which only needs
        the correlations with r0). For a finite MPS the row is that of r0 in spin_corr_x.csv (<S_i.S_j> of all the
        MPS sites, saved by the run), if there. Saves CORR_ROW_FILE in results_dir: site, x, y, <S_r0.S_r>, column.
    """
    from WaveFunctionProperties import CalculateSpinSpinCorrelations
    results_dir = Path(results_dir)
    lat = LoadLattice(results_dir)
    finite = lat.bc_MPS == "finite"
    if not finite:
        lat = _ColumnsLattice(lat, DEFAULT_ROW_COLUMNS_PER_LY * lat.Ls[1] if n_columns is None else n_columns)
    ref = _reference_site_index(lat, lat.N_sites)
    corr_path = results_dir / "spin_corr_x.csv"
    if finite and corr_path.exists():
        print(f"correlations of site {ref} with the {lat.N_sites} sites of {lat.Ls[0]} columns, from {corr_path}")
        C = np.loadtxt(corr_path, dtype=np.complex128)
        assert C.shape == (lat.N_sites, lat.N_sites) and lat.N_sites == psi.L, \
            f"{corr_path} is {C.shape}, not <S_i.S_j> of the {psi.L} sites of the MPS (lattice.pkl: {lat.N_sites})"
        row = C[ref]
    else:
        print(f"correlations of site {ref} with the {lat.N_sites} sites of {lat.Ls[0]} columns")
        row = CalculateSpinSpinCorrelations(psi, sites1=[ref], sites2=np.arange(lat.N_sites))[0]
    row = np.real_if_close(row, tol=1e6)
    positions = np.array([lat.position(lat.mps2lat_idx(i)) for i in range(lat.N_sites)])
    columns = np.array([lat.mps2lat_idx(i)[0] for i in range(lat.N_sites)])  # not site // Ly with removed sites
    np.savetxt(results_dir / CORR_ROW_FILE,
               np.column_stack([np.arange(lat.N_sites), positions, np.real(row), columns]),
               header=f"reference_site={ref} n_columns={lat.Ls[0]}; columns: site x y <S_r0.S_r> column")
    return row, lat, ref


SIGN_EDGE_COLUMNS = 3  # Fig. 5 of Jiang et al.: columns of the correlated window excluded on each edge
SIGN_Q_POINTS = 401  # per axis, of the q grid of the sign Fourier transform


def _LoadCorrelationRow(results_dir):
    """
        (row, positions, columns, reference site) of CORR_ROW_FILE: <S_r0.S_r>, the positions of its sites, their
        column (the MPS is ordered column by column) and r0.
    """
    path = Path(results_dir) / CORR_ROW_FILE
    with open(path) as f:
        header = f.readline()
    ref = int(re.search(r"reference_site=(\d+)", header).group(1))
    n_columns = int(re.search(r"n_columns=(\d+)", header).group(1))
    data = np.loadtxt(path, ndmin=2)
    if data.shape[1] > 4:  # the column of each site is saved
        return data[:, 3], data[:, 1:3], data[:, 4].astype(int), ref
    # older files: whole columns of equal length
    assert len(data) % n_columns == 0, f"the {len(data)} sites of {path} aren't {n_columns} whole columns"
    return data[:, 3], data[:, 1:3], data[:, 0].astype(int) // (len(data) // n_columns), ref


def _SignStructureFactor(row, positions, ref, qs, amplitude_cutoff=SIGN_AMPLITUDE_CUTOFF):
    """
        Fourier transform of the sign of the correlations row = <S_r0.S_r> with the reference site r0 = ref
        (Fig. 5 of Jiang et al.): S~(q) = sum_r e^{-iq.(r - r0)} <S_r0.S_r> / |<S_r0.S_r>|, sites with
        |<S_r0.S_r>| < amplitude_cutoff excluded. Returns (signs, S~(qs)), signs is 0 for the excluded sites.
    """
    signs = np.sign(row)
    signs[np.abs(row) < amplitude_cutoff] = 0
    S_sign = np.zeros(len(qs), dtype=np.complex128)
    for r, sign in zip(positions - positions[ref], signs):  # site by site, qs is a dense grid
        if sign != 0:
            S_sign += sign * np.exp(-1j * qs @ r)
    return signs, S_sign


def PlotSignStructureFactor(results_dir, amplitude_cutoff=SIGN_AMPLITUDE_CUTOFF, lower_cutoff=0.2,
                            edge_columns=SIGN_EDGE_COLUMNS, save=True):
    """
        As Fig. 5 of Jiang et al., on the correlated window without edge_columns columns on each edge: top, the sign
        of <S_r0.S_r> (green +, yellow -, crosses for |<S_r0.S_r>| < amplitude_cutoff, r0 in red, the Ly columns
        around r0 shaded); bottom, |S~(q)| normalized to its maximum, with a lower cutoff of the color scale, on a
        dense q grid of the parallelogram |q.a_i| <= 2 pi. Uses the correlations of CalculateCorrelationRow
        (CORR_ROW_FILE), or, for older runs without it, the row of the site closest to the center of
        spin_corr_x.csv (whose window is longer than that of lattice.pkl). Saves sign_structure_factor.pdf in
        results_dir.
    """
    results_dir = Path(results_dir)
    if (results_dir / CORR_ROW_FILE).exists():
        row, positions, columns, ref = _LoadCorrelationRow(results_dir)
    else:
        C, lat = _LoadLongCorrelationsBlock(results_dir)
        ref = _reference_site_index(lat, lat.N_sites)
        row = C[ref]
        positions = np.array([lat.position(lat.mps2lat_idx(i)) for i in range(lat.N_sites)])
        columns = np.array([lat.mps2lat_idx(i)[0] for i in range(lat.N_sites)])
    max_edge_columns = min(columns[ref], columns.max() - columns[ref])  # keeping the column of r0
    if edge_columns > max_edge_columns:
        print(f"only {columns.max() + 1} columns: excluding {max_edge_columns} edge columns, not {edge_columns}")
        edge_columns = max_edge_columns
    keep = (columns >= edge_columns) & (columns <= columns.max() - edge_columns)
    assert keep[ref], "the reference site is in the excluded edge columns"
    ref = np.count_nonzero(keep[:ref])
    row, positions, columns = row[keep], positions[keep], columns[keep]

    basis = np.asarray(_reference_lattice().basis)
    q = np.linspace(-2 * np.pi, 2 * np.pi, SIGN_Q_POINTS)
    qs = np.stack(np.meshgrid(q, q), axis=-1).reshape(-1, 2)
    signs, S_sign = _SignStructureFactor(row, positions, ref, qs, amplitude_cutoff)
    S_sign = np.abs(S_sign)
    S_sign[np.any(np.abs(qs @ basis.T) > 2 * np.pi + 1e-9, axis=1)] = np.nan  # outside the q parallelogram
    S_sign = (S_sign / np.nanmax(S_sign)).reshape(len(q), len(q))

    fig = plt.figure(figsize=(9, 6.5))
    grid = fig.add_gridspec(2, 3, height_ratios=[1, 1.3], width_ratios=[1, 1.4, 1], hspace=0.15)
    ax_x, ax_k = fig.add_subplot(grid[0, :]), fig.add_subplot(grid[1, 1])

    # the Ly columns around r0, a parallelogram in the lattice coordinates of the sites
    coords = positions @ np.linalg.inv(basis)
    sites_per_column = np.count_nonzero(columns == columns[ref])
    near = np.abs(columns - columns[ref]) <= sites_per_column // 2
    (x0, y0), (x1, y1) = coords[near].min(axis=0) - 0.5, coords[near].max(axis=0) + 0.5
    ax_x.fill(*(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) @ basis).T, color="0.85", zorder=0)
    for value, color in ((1, "#5ACD3C"), (-1, "#FFE600")):
        ax_x.scatter(*positions[signs == value].T, s=45, color=color, edgecolors="0.35", linewidths=0.6)
    ax_x.scatter(*positions[signs == 0].T, s=25, color="k", marker="x", linewidths=1)
    ax_x.scatter(*positions[ref], s=120, color="red", zorder=3)
    ax_x.set_aspect("equal")
    ax_x.set_axis_off()
    ax_x.text(-0.01, 0.5, _state_label(results_dir), transform=ax_x.transAxes, ha="right", va="center",
              fontsize="large")

    cmap = plt.get_cmap("jet").copy()
    cmap.set_bad("white")
    artist = ax_k.imshow(S_sign, origin="lower", extent=[-2, 2, -2, 2], cmap=cmap, vmin=lower_cutoff, vmax=1,
                         interpolation="nearest")
    cax = make_axes_locatable(ax_k).append_axes("right", size="6%", pad=0.15)  # as high as ax_k
    fig.colorbar(artist, cax=cax, ticks=np.arange(lower_cutoff, 1.01, 0.2))
    hexagon = 4 / 3 * np.exp(1j * np.pi / 3 * np.arange(7))  # the BZ, with K points at q = 4 pi / 3
    ax_k.plot(hexagon.real, hexagon.imag, "w--", linewidth=1)
    ax_k.set_xticks([-2, 0, 2])
    ax_k.set_yticks([-2, 0, 2])
    ax_k.grid(False)
    ax_k.set_xlabel(r"$q_x/\pi$")
    ax_k.set_ylabel(r"$q_y/\pi$")
    if save:
        fig.savefig(results_dir / "sign_structure_factor.pdf", dpi=200, bbox_inches="tight")
    return fig


def PlotNearestNeighborCorrelations(results_dir, min_width=0.5, max_width=8.0, save=True):
    """
        <S_i.S_j> on the nearest neighbor bonds of the post-process correlations (lattice.pkl), each bond colored by
        its sign (blue < 0, red > 0) with a width growing linearly with |<S_i.S_j>| from min_width (smallest |C|) to
        max_width (largest |C|), so that the differences between the bonds are visible; bonds that wrap around the
        cylinder are drawn from the lower site, beyond the top row. Saves nearest_neighbor_correlations.pdf in
        results_dir.
    """
    results_dir = Path(results_dir)
    C, lat = _LoadCorrelationsOnCylinder(results_dir)
    fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
    PlotNearestNeighborBondMap(C, lat, ax, min_width=min_width, max_width=max_width)
    fig.suptitle(_state_label(results_dir))
    if save:
        fig.savefig(results_dir / "nearest_neighbor_correlations.pdf", dpi=200)
    return fig


def PlotNearestNeighborBondMap(C, lat, ax, min_width=0.5, max_width=8.0):
    """ the bond map of PlotNearestNeighborCorrelations, of the correlations C on the sites of lat, on ax """
    bonds = [(r_i, r_j, c) for _, r_i, r_j, c in _NearestNeighborBonds(C, lat)]
    values = np.array([c for _, _, c in bonds])
    abs_min, abs_max = np.abs(values).min(), np.abs(values).max()

    def width(c):
        return min_width + (max_width - min_width) * (abs(c) - abs_min) / max(abs_max - abs_min, 1e-12)

    for r_i, r_j, c in bonds:
        ax.plot(*np.array([r_i, r_j]).T, color="tab:blue" if c < 0 else "tab:red", lw=width(c),
                solid_capstyle="butt", zorder=1)
    positions = np.array([lat.position(lat.mps2lat_idx(i)) for i in range(lat.N_sites)])
    ax.scatter(*positions.T, s=12, color="k", zorder=2)
    for c in sorted({values[np.argmin(np.abs(values))], values[np.argmax(np.abs(values))]}):  # legend entries
        ax.plot([], [], color="tab:blue" if c < 0 else "tab:red", lw=width(c),
                label=rf"$\langle \mathbf{{S}}_i\cdot\mathbf{{S}}_j\rangle = {c:.4f}$")
    ax.set_title(rf"nearest neighbor $\langle \mathbf{{S}}_i\cdot\mathbf{{S}}_j\rangle$, "
                 rf"range [{values.min():.4f}, {values.max():.4f}]", fontsize=11)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize="small")
    return ax


def PlotNextNearestNeighborCorrelations(results_dir, lat=None, save=True):
    """
        <S_i.S_j> on the next nearest neighbor bonds of the post-process correlations (lattice.pkl, or lat for
        directories without it), by color: left, the values (color scale centered at 0); right, their deviation from
        the mean over the bonds drawn, which shows the differences between the bonds. See
        PlotNextNearestNeighborBondMap for how the bonds are drawn.
        Saves next_nearest_neighbor_correlations.pdf in results_dir.
    """
    results_dir = Path(results_dir)
    C, lat = _LoadCorrelationsOnCylinder(results_dir, lat)
    values = np.array([c for *_, c in _NearestNeighborBonds(C, lat, "next_nearest_neighbors")])
    mean = values.mean()
    ss = r"\langle \mathbf{S}_i\cdot\mathbf{S}_j\rangle"
    fig, (ax, ax_dev) = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True, sharex=True, sharey=True)
    PlotNextNearestNeighborBondMap(C, lat, ax, label=f"${ss}$")
    ax.set_title(f"next nearest neighbor ${ss}$, range [{values.min():.4f}, {values.max():.4f}]", fontsize=11)
    PlotNextNearestNeighborBondMap(C, lat, ax_dev, offset=mean, label=f"${ss}$ - mean")
    ax_dev.set_title(f"deviation from the mean, {mean:.4f}", fontsize=11)
    fig.suptitle(_state_label(results_dir))
    if save:
        fig.savefig(results_dir / "next_nearest_neighbor_correlations.pdf", dpi=200)
    return fig


def PlotNextNearestNeighborBondMap(C, lat, ax, offset=0.0, label=None, linewidth=5.0):
    """
        The next nearest neighbor bonds of lat on ax, colored by C[i, j] - offset with a color scale symmetric around
        0. Only the middle third of each bond is drawn: the whole bonds meet three at a time at the centers of the
        triangles, while their middle thirds go from the center of one triangle to that of the next, and are together
        the edges of the dual honeycomb lattice, each crossing one nearest neighbor bond (thin gray lines). Bonds that
        wrap around the cylinder are drawn from the lower site, beyond the top row.
    """
    nn = [(r_i, r_j) for _, r_i, r_j, _ in _NearestNeighborBonds(C, lat)]
    ax.add_collection(LineCollection(nn, colors="0.8", linewidths=0.7, zorder=1))
    bonds = _NearestNeighborBonds(C, lat, "next_nearest_neighbors")
    values = np.array([c for *_, c in bonds]) - offset
    middle_thirds = [(r_i + (r_j - r_i) / 3, r_i + 2 * (r_j - r_i) / 3) for _, r_i, r_j, _ in bonds]
    vmax = max(np.abs(values).max(), 1e-12)
    # coolwarm: its midpoint is gray, so bonds with values close to 0 are visible on white
    artist = ax.add_collection(LineCollection(middle_thirds, array=values, cmap="coolwarm", linewidths=linewidth,
                                              clim=(-vmax, vmax), capstyle="butt", zorder=2))
    positions = np.array([lat.position(lat.mps2lat_idx(i)) for i in range(lat.N_sites)])
    ax.scatter(*positions.T, s=12, color="k", zorder=3)
    ax.autoscale_view()
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.figure.colorbar(artist, ax=ax, label=label, shrink=0.8)
    return ax


# the bond types of Fig. 1(a) of Jiang et al. as real space directions, e1 = (1, 0), e2 = (1/2, sqrt(3)/2):
# bond 1 = e2 - e1, bond 2 = e1, bond 3 = e2. On our YC cylinder (wrapping along e2) bonds 1 and 2 are mirror
# partners and bond 3 goes around the cylinder; on our XC cylinder (wrapping along (0, sqrt(3))) bond 2 is along the
# cylinder and bonds 1 and 3 are the mirror partners.
JIANG_BOND_TYPES = {"Bond 1": (-0.5, np.sqrt(3) / 2), "Bond 2": (1.0, 0.0), "Bond 3": (0.5, np.sqrt(3) / 2)}
MATLAB_COLORS = ("#0072BD", "#D95319", "#EDB120")


def _BondType(r_i, r_j):
    """The JIANG_BOND_TYPES name of the nearest neighbor bond r_j - r_i (of either orientation)."""
    d = np.asarray(r_j) - np.asarray(r_i)
    for name, v in JIANG_BOND_TYPES.items():
        if np.isclose(abs(d @ np.asarray(v)), 1.0) and np.isclose(np.linalg.norm(d), 1.0):
            return name
    raise ValueError(f"{d} is not a nearest neighbor bond")


def PlotBondCorrelationsVsLx(results_dir, save=True):
    """
        As the middle panel of Fig. 1 of Jiang et al.: <S_i.S_{i+delta}> on the three types of nearest neighbor
        bonds (JIANG_BOND_TYPES, shown in the inset), averaged around the cylinder, vs. the column l_x of site i:
        bond 1, bond 2 - bond 1 and bond 3. Uses spin_corr_x.csv when it has a longer window along the cylinder
        than the spin_components post-process correlations (older runs), else the latter.
        Saves bond_correlations_vs_lx.pdf in results_dir.
    """
    results_dir = Path(results_dir)
    C, lat = _LoadCorrelationsOnCylinder(results_dir)
    if (results_dir / "spin_corr_x.csv").exists():
        C_long, lat_long = _LoadLongCorrelationsBlock(results_dir)
        if lat_long.N_sites > lat.N_sites:
            C, lat = C_long, lat_long
    Lx, Ly = lat.Ls
    by_column = {(name, x): [] for name in JIANG_BOND_TYPES for x in range(Lx)}
    for x, r_i, r_j, c in _NearestNeighborBonds(C, lat):
        by_column[(_BondType(r_i, r_j), x)].append(c)
    # columns in which every site has its bond of each type (each site has one bond of each type, counted once); with
    # removed sites the full column has Ly * (sites per unit cell) sites, and the columns with or next to a removed
    # site are left out
    sites_per_column = lat.Ls[1] * len(lat.unit_cell)
    lxs = np.array([x for x in range(Lx) if all(len(by_column[(name, x)]) == sites_per_column
                                                 for name in JIANG_BOND_TYPES)])
    bond = {name: np.array([np.mean(by_column[(name, x)]) for x in lxs]) for name in JIANG_BOND_TYPES}

    fig, ax = plt.subplots(figsize=(3.6, 3.0), constrained_layout=True)
    for (label, values), color in zip((("Bond 1", bond["Bond 1"]), ("Bond 2 - Bond 1", bond["Bond 2"] - bond["Bond 1"]),
                                       ("Bond 3", bond["Bond 3"])), MATLAB_COLORS):
        ax.plot(lxs, values, "-", color=color, lw=1.5, label=label)
    ax.set_ylim(-0.6, 0.05)
    ax.set_yticks([0, -0.2, -0.4, -0.6])
    ax.set_xlim(lxs.min(), lxs.max())
    ax.set_xlabel(r"$l_x$")
    ax.set_ylabel(r"$\langle \vec{S}_i\cdot\vec{S}_{i+\delta i}\rangle$")
    ax.tick_params(direction="in", top=True, right=True)
    ax.legend(loc="lower left", fontsize="small", fancybox=False, edgecolor="k", framealpha=1)
    ax.text(0.6, 0.45, _state_label(results_dir), transform=ax.transAxes, ha="center", va="center")

    # inset: the bond types on the lattice
    inset = ax.inset_axes([0.72, 0.06, 0.26, 0.3])
    for (name, r), color in zip(JIANG_BOND_TYPES.items(), MATLAB_COLORS):
        r = np.asarray(r)
        inset.plot([0, r[0]], [0, r[1]], color=color, lw=2)
        inset.text(*(0.55 * r), name.split()[1], color=color, fontsize=7, ha="center", va="center",
                   bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    inset.plot(0, 0, "k.", ms=4)
    inset.set_aspect("equal")
    inset.axis("off")
    if save:
        fig.savefig(results_dir / "bond_correlations_vs_lx.pdf", dpi=200)
    return fig, lxs, bond


J1J2_BOND_KEYS = ("nearest_neighbors", "next_nearest_neighbors")  # the J1 and J2 bonds (GenerateJ1J2SpinModel)


def _UnitCellJ1J2Bonds(lat, n_mps_columns):
    """
        The J1 and J2 bonds of an infinite MPS of n_mps_columns columns per unit cell, as MPS sites (i, j) of lat (a
        block of columns of the MPS): those of lat.pairs (each bond counted once, as in GenerateJ1J2SpinModel)
        starting in the first translate x0 .. x0 + n_mps_columns - 1 of the MPS unit cell whose bonds all end inside
        lat. Returns (x0, {key of J1J2_BOND_KEYS: [(i, j)]}), None if lat is too short.
    """
    Lx, Ly = lat.Ls

    def bonds(x0, key):
        found = []
        for u1, u2, dx in lat.pairs[key]:
            for x in range(x0, x0 + n_mps_columns):
                for y in range(Ly):
                    x_j, y_j = WrapAroundCylinder(lat, x + dx[0], y + dx[1])  # crossing a helical seam shifts x
                    if not 0 <= x_j < Lx:
                        return None
                    found.append((lat.lat2mps_idx([x, y, u1]), lat.lat2mps_idx([x_j, y_j, u2])))
        return found

    for x0 in range(0, Lx - n_mps_columns + 1, n_mps_columns):
        unit_cell_bonds = {key: bonds(x0, key) for key in J1J2_BOND_KEYS}
        if all(b is not None for b in unit_cell_bonds.values()):
            return x0, unit_cell_bonds
    return None


def _UnitCellJ1J2Energies(correlation, unit_cell_bonds, n_sites, Delz=1.0):
    """ (E_J1, E_J2) per site: the sum of 2 <SxSx> + Delz <SzSz> over the bonds of each key of unit_cell_bonds
        (_UnitCellJ1J2Bonds) / n_sites, correlation(i, j) = (<SxSx>, <SzSz>) """
    def bond_energy(i, j):
        xx, zz = correlation(i, j)
        return 2 * xx + Delz * zz
    return tuple(sum(bond_energy(i, j) for i, j in unit_cell_bonds[key]) / n_sites for key in J1J2_BOND_KEYS)


def _InfiniteMPSJ1J2Energies(psi, results_dir, Delz=1.0):
    """
        (E_J1, E_J2) per site of the infinite MPS psi from the <S_i.S_j> on the J1 (J2) bonds of one unit cell (the
        correlations are periodic with it): read from the saved correlations (CORR_FILES on the sites of
        lattice.pkl) when their block covers the bonds of a unit cell (instantly), else computed from psi (only the
        unit cell sites with their bond partners, on enough columns of lattice.pkl). Replaces the MPO expectation
        value of an infinite MPS (calculateGutzwillerEnergiesJ1J2), the dominant eigenvector of the MPO transfer
        matrix, whose chi^2 x (MPO bond dimension) environments ran out of memory at large chi; computing the bond
        correlations from psi takes about as long, with chi^2 environments.
    """
    from WaveFunctionProperties import CalculateSpinSpinCorrelations

    results_dir = Path(results_dir)
    lat_pkl = LoadLattice(results_dir)
    n_mps_columns, remainder = divmod(psi.L, lat_pkl.N_sites_per_ring)
    assert remainder == 0, f"MPS length {psi.L} is not whole columns of {lat_pkl.N_sites_per_ring} sites"

    if all((results_dir / fname).exists() for fname in CORR_FILES.values()):
        C_xx, C_zz = (np.loadtxt(results_dir / CORR_FILES[comp]) for comp in ("xx", "zz"))
        found = (_UnitCellJ1J2Bonds(lat_pkl, n_mps_columns)
                 if C_xx.shape == C_zz.shape == (lat_pkl.N_sites, lat_pkl.N_sites) else None)
        if found is not None:
            x0, unit_cell_bonds = found
            print(f"J1-J2 energies from the saved correlations ({list(CORR_FILES.values())}), on the bonds of "
                  f"columns {x0}..{x0 + n_mps_columns - 1} of {lat_pkl.Ls[0]}")
            return _UnitCellJ1J2Energies(lambda i, j: (C_xx[i, j], C_zz[i, j]), unit_cell_bonds, psi.L, Delz)

    n_columns = n_mps_columns
    while (found := _UnitCellJ1J2Bonds(_ColumnsLattice(lat_pkl, n_columns), n_mps_columns)) is None:
        n_columns += n_mps_columns
    x0, unit_cell_bonds = found
    print(f"J1-J2 energies from the correlations of psi on the bonds of columns {x0}..{x0 + n_mps_columns - 1} of "
          f"{n_columns}")
    # only the correlations of the unit cell sites with their bond partners
    sites1 = np.unique([i for bonds in unit_cell_bonds.values() for i, _ in bonds])
    sites2 = np.unique([j for bonds in unit_cell_bonds.values() for _, j in bonds])
    row, column = {i: n for n, i in enumerate(sites1)}, {j: n for n, j in enumerate(sites2)}
    C = {comp: np.real_if_close(CalculateSpinSpinCorrelations(psi, sites1=sites1, sites2=sites2, component=comp),
                                tol=1e6) for comp in ("xx", "longitudinal")}
    return _UnitCellJ1J2Energies(lambda i, j: (C["xx"][row[i], column[j]], C["longitudinal"][row[i], column[j]]),
                                 unit_cell_bonds, psi.L, Delz)


def J1J2Energies(psi, results_dir, J2s=JIANG_J2S, Delz=1.0):
    """
        Energy per site of the MPS psi (Gutzwiller or DMRG) of results_dir w.r.t. the J1-J2 model, for each J2. For an
        infinite MPS, from the bond correlations of one unit cell (_InfiniteMPSJ1J2Energies); for a finite one, from
        the MPO (calculateGutzwillerEnergiesJ1J2) on the lattice of psi: lattice.pkl with removed sites, else the
        columns of psi of the lattice of lattice.pkl (its geometry, helical shift, bc and bc_MPS).
    """
    lat_pkl = LoadLattice(results_dir)
    if not psi.finite:
        E_J1, E_J2 = _InfiniteMPSJ1J2Energies(psi, results_dir, Delz)
        return np.real(np.array([E_J1 + J2 * E_J2 for J2 in np.atleast_1d(J2s)]))
    if HasRemovedSites(lat_pkl):  # a finite DMRG run: lattice.pkl is the lattice of the MPS
        lat = lat_pkl
    else:
        site = SpinHalfSite(conserve=psi.sites[0].conserve)
        lat = LatticeOfMPSByRings(psi, lambda Lx: _ColumnsLattice(lat_pkl, Lx, site), lat_pkl.Ls[1])
    return np.real(calculateGutzwillerEnergiesJ1J2(psi, lat, J2s, Delz))


def SaveEnergiesVsJ2(results_dir, J2s, energies):
    """Saves ENERGIES_FILE in results_dir: J2, energy per site."""
    np.savetxt(Path(results_dir) / ENERGIES_FILE, np.column_stack([J2s, energies]),
               header=f"J2 energy_per_site; Delz={DelzFromDirName(results_dir)}")


def LoadEnergiesVsJ2(results_dir):
    """(J2s, energies per site) of ENERGIES_FILE in results_dir."""
    data = np.loadtxt(Path(results_dir) / ENERGIES_FILE, ndmin=2)
    return data[:, 0], data[:, 1]


def PlotEnergiesVsJ2(results_dir, J2s, energies, save=True):
    """E(J2) per site of the state of results_dir. Saves energy_vs_J2.pdf in results_dir."""
    results_dir = Path(results_dir)
    print(f"{_state_label(results_dir)}: " + ", ".join(f"E(J2={J2:g})={e:.6f}" for J2, e in zip(J2s, energies)))
    fig, ax = plt.subplots(figsize=(6, 4.5), constrained_layout=True)
    ax.plot(J2s, energies, "o-")
    ax.set_xlabel(r"$J_2$")
    ax.set_ylabel(r"$E/N$")
    ax.set_title(_state_label(results_dir))
    if save:
        fig.savefig(results_dir / "energy_vs_J2.pdf", dpi=200)
    return fig


def PlotSchmidtSpectrum(psi, results_dir, bonds=None, xi_max=20.0, save=True):
    """
        Entanglement spectrum xi = -log(lambda^2) by Sz charge sector of the MPS psi of results_dir, on the given
        bonds (default: the cuts between the columns, every Ly * (sites per unit cell) bonds: of the MPS unit cell if
        infinite, the central one if finite). Bond i is left of site i. Saves schmidt_spectrum.pdf in results_dir.
    """
    results_dir = Path(results_dir)
    lat = LoadLattice(results_dir)
    if bonds is None and HasRemovedSites(lat):  # finite, columns of different lengths
        bonds = [CentralColumnCutBond(lat)]
    elif bonds is None:
        sites_per_column = lat.N_sites_per_ring
        bonds = (list(range(0, psi.L, sites_per_column)) if not psi.finite else
                 [(psi.L // sites_per_column // 2) * sites_per_column])
    # entanglement_spectrum lists only the nontrivial bonds (all for infinite, 1 .. L-1 for finite)
    nontrivial_bonds = list(range(psi.L + 1)[psi.nontrivial_bonds])
    spectra = psi.entanglement_spectrum(by_charge=True)
    spectra = {bond: spectra[nontrivial_bonds.index(bond)] for bond in bonds}

    fig, axes = plt.subplots(1, len(bonds), figsize=(5 * len(bonds), 5), squeeze=False, constrained_layout=True)
    for ax, bond in zip(axes[0], bonds):
        # the charges of the Gutzwiller MPS are offset by the number of sites to the left, so they are shown
        # relative to their lambda^2 weighted mean
        weights = [(charge[0], np.sum(np.exp(-xis))) for charge, xis in spectra[bond]]
        mean_charge = sum(q * w for q, w in weights) / sum(w for _, w in weights)
        for charge, xis in spectra[bond]:
            xis = xis[xis < xi_max]
            ax.plot(np.full(len(xis), charge[0] - mean_charge), xis, "_", ms=14, mew=1.5, color="tab:blue")
        ax.set_xlabel(r"$2S^z - \langle 2S^z \rangle$ of the left half")
        ax.set_ylabel(r"$\xi = -\log \lambda^2$")
        ax.set_ylim(top=xi_max)
        ax.set_title(f"bond {bond}, S = {psi.entanglement_entropy(bonds=[bond])[0]:.4f}")
    fig.suptitle(_state_label(results_dir))
    if save:
        fig.savefig(results_dir / "schmidt_spectrum.pdf", dpi=200)
    return fig


def AnalyzeCaseAsJiang(psi, results_dir, J2s=JIANG_J2S, n_columns=None, correlation_row=True):
    """
        The per-case analysis of Jiang et al. of the MPS psi of results_dir, figures and files saved in results_dir:
          - the nearest and next nearest neighbor correlations, and the former by bond type vs. l_x (Fig. 1), if the
            spin_components post-process files are in results_dir
          - the energies vs. J2 w.r.t. the J1-J2 model (ENERGIES_FILE), whose J1 is isotropic: skipped for a DMRG
            run with nematicity (J1_e2)
          - the Schmidt spectrum
          - last, the costly part, unless correlation_row is False: the correlations with a reference site on
            n_columns columns (CalculateCorrelationRow) and their sign Fourier transform (Fig. 5)
    """
    results_dir = Path(results_dir)
    if all((results_dir / fname).exists() for fname in CORR_FILES.values()):
        PlotNearestNeighborCorrelations(results_dir)
        PlotNextNearestNeighborCorrelations(results_dir)
        PlotBondCorrelationsVsLx(results_dir)
    else:
        print(f"no {list(CORR_FILES.values())} in {results_dir} (spin_components_structure_factor post-process), "
              f"skipping the bond correlation plots")
    J1_e2 = J1e2FromDirName(results_dir)
    if J1_e2 == DEFAULT_J1_E2:
        energies = J1J2Energies(psi, results_dir, J2s, DelzFromDirName(results_dir))
        SaveEnergiesVsJ2(results_dir, J2s, energies)
        PlotEnergiesVsJ2(results_dir, J2s, energies)
    else:
        print(f"J1_e2 = {J1_e2}: skipping the energies vs. J2 of the isotropic J1 model (the site_energies "
              f"post-process gives the energy with J1_e2)")
    PlotSchmidtSpectrum(psi, results_dir)
    if correlation_row:  # the costly part (a row of correlations on n_columns columns), after everything else is saved
        CalculateCorrelationRow(psi, results_dir, n_columns)
        PlotSignStructureFactor(results_dir)
    else:
        print(f"skipping the correlation row ({CORR_ROW_FILE}) and the sign structure factor")
    plt.close("all")
