"""
Analysis and plots of the J1J2 results (tenpy DMRG, Gutzwiller projected states, SU(2) DMRG): structure factors and
spin correlation components (e.g. PlotSpinComponents, in the spirit of Fig. 7 of Gallegos et al., PRL 134, 196702
(2025)), DMRG vs Gutzwiller comparisons, Jastrow scans, overlaps of Gutzwiller states, the noninteracting pi flux state
with removed sites, and the spin correlations of saved SU(2) DMRG states (PlotSU2SpinCorrelations).

    python Analysis.py

runs the analysis set in the __main__ block (edit it to choose); the figures and data are saved in the results
directories.
"""
import re
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from numpy import pi
from tenpy.networks.site import SpinHalfSite

from Main import (BuildTriangularLattice, getTriangularLatticeSpecielBzPoints, PlotLattice, meetings_dir,
                  GenerateJ1J2SpinModel, _parameter_plot_label, PlotKagomeBrillouinZone, DelzFromDirName)
from WaveFunctionProperties import (plot_structure_factor, CalculateSpinSpinCorrelations,
                                    ComputeMomentumSpaceStructureFactor)
from JiangAnalysis import (KS_FILES, CORR_FILES, JIANG_J2S, _case_title, _reference_lattice, _state_label,
                           _LoadTotalStructureFactor, AnalyzeCaseAsJiang, LoadEnergiesVsJ2)
from ResultsIO import FindPsi, LoadLattice, LoadPath, LoadPsi

VS_DISTANCE_FILE = "spin_components_vs_distance.csv"
DISTANCE_TOL = 1e-6
from Main import project_dir

def PlotStructureFactorComponents(results_dir, cmap="magma", save=True, show_kpoints=True):
    """S_xx(k) (<SxSx> = <SySy>, transverse) and S_zz(k) (longitudinal) side by side on a common color scale."""
    results_dir = Path(results_dir)
    lat = _reference_lattice()
    special_points = getTriangularLatticeSpecielBzPoints()

    grids = {comp: np.loadtxt(results_dir / fname) for comp, fname in KS_FILES.items()}
    vmin = min(data[:, 2].min() for data in grids.values())
    vmax = max(data[:, 2].max() for data in grids.values())

    fig, axes = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)
    titles = {"xx": r"$S^{xx}(\mathbf{k})$ (transverse)", "zz": r"$S^{zz}(\mathbf{k})$ (longitudinal)"}
    for ax, comp in zip(axes, ("xx", "zz")):
        ks, Sk = grids[comp][:, :2], grids[comp][:, 2]
        _, artist = plot_structure_factor(ks, Sk, lat, ax=ax, show_kpoints=show_kpoints)
        artist.set_clim(vmin, vmax)  # not ax.collections[-1]: with show_kpoints=True that is the k-point scatter
        lat.plot_brillouin_zone(ax)
        #for name, k in special_points.items():
        #    ax.annotate(name.replace("_prime", "'"), k, color="white", fontsize=8, bbox=dict(facecolor="black", alpha=0.4, pad=1, lw=0),
        #                xytext=(3, 3), textcoords="offset points")
        ax.set_title(titles[comp])
    fig.suptitle(_case_title(results_dir))
    if save:
        fig.savefig(results_dir / "structure_factor_components.pdf", dpi=200)
    return fig


def PlotKagomeStructureFactor(results_dir, cmap="RdBu", save=True, show_kpoints=True, n_repeat=1):
    """
    S(k) (total), S_xx(k) and S_zz(k) of a Kagome run from its saved files, on the lattice the correlations were
    calculated on (lattice.pkl), with the Kagome and the extended (dotted) Brillouin zones. Kagome Gutzwiller runs
    from before the fix of the lattice passed to plot_structure_factor (the fermion lattice, with the doubled pi
    flux unit cell) saved a wrong momentum_space_correlations.png; their csv files are correct.
    """
    results_dir = Path(results_dir)
    lat = LoadLattice(results_dir)

    ks_total = np.loadtxt(results_dir / "ks.csv")
    grids = {"total": np.column_stack([ks_total, np.loadtxt(results_dir / "spin_corr_k.csv")])}
    grids.update({comp: np.loadtxt(results_dir / fname) for comp, fname in KS_FILES.items()})

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    titles = {"total": r"$S(\mathbf{k})$", "xx": r"$S^{xx}(\mathbf{k})$ (transverse)",
              "zz": r"$S^{zz}(\mathbf{k})$ (longitudinal)"}
    for ax, (comp, data) in zip(axes, grids.items()):
        # S(k) isn't periodic in the Kagome reciprocal lattice, so it is not interpolated
        plot_structure_factor(data[:, :2], data[:, 2], lat, ax=ax, cmap=cmap, mode="voronoi",
                              show_kpoints=show_kpoints, n_repeat=n_repeat)
        PlotKagomeBrillouinZone(ax)
        ax.set_title(titles[comp])
    fig.suptitle(results_dir.name.replace("_", " "))
    if save:
        repeat_tag = f"_repeat_{n_repeat}" if n_repeat > 0 else ""
        fig.savefig(results_dir / f"structure_factor_kagome{repeat_tag}.pdf", dpi=200)
    return fig


def PlotTotalStructureFactorCheck(results_dir, cmap="magma", save=True, sanity_check=False, show_kpoints=True):
    """Sanity check: S_total(k) = 2*S_xx(k) + S_zz(k) (S_xx = S_yy by U(1)) against the S_total(k) saved by the
    original run (ks.csv, spin_corr_k.csv): both on a common color scale, and their difference."""
    results_dir = Path(results_dir)
    lat = _reference_lattice()

    xx, zz = np.loadtxt(results_dir / KS_FILES["xx"]), np.loadtxt(results_dir / KS_FILES["zz"])
    assert np.allclose(xx[:, :2], zz[:, :2]), "xx and zz structure factors are on different k grids"
    ks, S_sum = xx[:, :2], 2 * xx[:, 2] + zz[:, 2]

    panels = [(S_sum, r"$2S^{xx}+S^{zz}$")]
    Sk_path = results_dir / "spin_corr_k.csv"
    ks_path = results_dir / "ks.csv"
    ks_existing = np.loadtxt(ks_path) if ks_path.exists() else None
    same_grid = ks_existing is not None and ks_existing.shape == ks.shape and np.allclose(ks_existing, ks)
    if Sk_path.exists() and sanity_check and not same_grid:
        # e.g. an older run whose ks.csv is on the default grid, while the components are on the doubled grid
        print(f"{ks_path} is on a different k grid than ks_xx/ks_zz, plotting only 2 S_xx + S_zz")
    elif Sk_path.exists() and ks_path.exists() and sanity_check:
        S_existing = np.loadtxt(Sk_path, dtype=np.complex128)
        assert np.max(np.abs(S_existing.imag)) < 1e-10, "existing S(k) is not real"
        S_existing = S_existing.real
        max_diff = np.max(np.abs(S_sum - S_existing))
        print(f"max |(2 S_xx + S_zz) - S_total(existing)| = {max_diff:.3e}")
        panels += [(S_existing, r"existing $S_{total}$ (spin_corr_k.csv)"),
                   (S_sum - S_existing, rf"difference (max $|\Delta|$ = {max_diff:.1e})")]
    elif sanity_check:
        print(f"{ks_path} or {Sk_path} not found, plotting only 2 S_xx + S_zz")

    vmin = min(S.min() for S, _ in panels[:2])
    vmax = max(S.max() for S, _ in panels[:2])
    fig, axes = plt.subplots(1, len(panels), figsize=(5.5 * len(panels), 5), constrained_layout=True)
    for ind, (ax, (S, title)) in enumerate(zip(np.atleast_1d(axes), panels)):
        _, artist = plot_structure_factor(ks, S, lat, ax=ax, show_kpoints=show_kpoints)
        if ind < 2:  # the first two panels share a color scale; the difference has its own
            artist.set_clim(vmin, vmax)
        lat.plot_brillouin_zone(ax)
        ax.set_title(title)
    fig.suptitle(_case_title(results_dir))
    if save:
        fig.savefig(results_dir / "structure_factor_total_check.pdf", dpi=200)
    return fig


def PlotStructureFactorRatio(results_dir, rel_threshold=1e-3, cmap="RdBu", save=True, show_kpoints=True):
    """S_zz(k) / S_xx(k) on the k grid of ks_xx.csv / ks_zz.csv. Where |S_xx(k)| is below rel_threshold times
    the maximum |S_xx|, the ratio is set to 0. Saves structure_factor_ratio_zz_xx.pdf in results_dir."""
    results_dir = Path(results_dir)
    lat = _reference_lattice()

    xx, zz = np.loadtxt(results_dir / KS_FILES["xx"]), np.loadtxt(results_dir / KS_FILES["zz"])
    assert np.allclose(xx[:, :2], zz[:, :2]), "xx and zz structure factors are on different k grids"
    ks, S_xx, S_zz = xx[:, :2], xx[:, 2], zz[:, 2]

    small = np.abs(S_xx) < rel_threshold * np.max(np.abs(S_xx))
    ratio = np.zeros_like(S_xx)
    ratio[~small] = S_zz[~small] / S_xx[~small]
    print(f"S_zz/S_xx: {small.sum()} of {len(ratio)} k points below threshold, "
          f"ratio range [{ratio[~small].min():.3f}, {ratio[~small].max():.3f}]  ")

    fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    plot_structure_factor(ks, ratio, lat, ax=ax, cmap=cmap, show_kpoints=show_kpoints)
    fig.axes[-1].set_ylabel(r"$S^{zz}/S^{xx}$")  # the colorbar added by plot_structure_factor
    lat.plot_brillouin_zone(ax)
    ax.set_title(r"$S^{zz}(\mathbf{k}) / S^{xx}(\mathbf{k})$" + "\n" +
                 rf"(0 where $S^{{xx}} < {rel_threshold:g}\,\max S^{{xx}}$)", fontsize=12)
    fig.suptitle(_case_title(results_dir))
    if save:
        fig.savefig(results_dir / "structure_factor_ratio_zz_xx.pdf", dpi=200)
    return fig, ratio


def PlotStructureFactorFromMPS(results_dir, psi_fname="psi_initial.pkl", plot_mode="interpolate", save=True):
    """Total S(k) of the MPS psi_fname in results_dir, on the lattice saved with it (lattice.pkl), with the
    correlations between all N_sites of the lattice. Saves structure_factor_<psi name>.pdf in results_dir."""
    results_dir = Path(results_dir)
    lat = LoadLattice(results_dir)
    psi = LoadPsi(results_dir, psi_fname)

    sites = np.arange(lat.N_sites)
    spin_corr = CalculateSpinSpinCorrelations(psi, sites1=sites, sites2=sites)
    ks, Sk = ComputeMomentumSpaceStructureFactor(spin_corr, lat)

    fig, ax = plt.subplots(figsize=(6, 5))
    plot_structure_factor(ks, Sk, lat, ax=ax, mode=plot_mode)
    lat.plot_brillouin_zone(ax)
    ax.set_title(r"$S(\mathbf{k})$ of " + psi_fname.replace("_", r"\_"))
    if save:
        fig.savefig(results_dir / f"structure_factor_{Path(psi_fname).stem}.pdf", bbox_inches="tight")
    return fig


def _average_by_distance(distance, values):
    """Mean of values over groups of equal distance (the infinite-cylinder geometry splits equal-distance
    pairs into slightly different values), returns (unique distances, means)."""
    order = np.argsort(distance)
    distance, values = distance[order], values[order]
    group_start = np.concatenate([[0], np.where(np.diff(distance) > DISTANCE_TOL)[0] + 1])
    unique_d = distance[group_start]
    means = np.array([values[s:e].mean() for s, e in zip(group_start, list(group_start[1:]) + [len(distance)])])
    return unique_d, means


def PlotSpinCorrelationsVsDistance(results_dir, save=True):
    """<SxSx> and <SzSz> (and the total <S.S>) between the reference site and every other site vs distance.
    Left: signed values (all pairs as faint markers, distance-averaged as lines); right: |average| on a log
    scale, to see the decay."""
    results_dir = Path(results_dir)
    path = results_dir / VS_DISTANCE_FILE
    with open(path) as f:
        reference_site = re.search(r"reference_site=(\d+)", f.readline()).group(1)
    data = np.loadtxt(path)
    distance = data[:, 1]
    series = {"total": (data[:, 2], r"$\langle \mathbf{S}_{i_0}\cdot\mathbf{S}_j\rangle$", "k"),
              "xx": (data[:, 3], r"$\langle S^x_{i_0}S^x_j\rangle$", "tab:blue"),
              "zz": (data[:, 4], r"$\langle S^z_{i_0}S^z_j\rangle$", "tab:red")}

    rel_diff_corr = (np.abs(data[:,3]-data[:,4])) / (np.abs(data[:,3]) + np.abs(data[:,4]))
    print(f"max difference between xx and zz correlations in real space: {np.max(rel_diff_corr)}")

    # exclude the reference site (distance 0, <S^a S^a> = 1/4 trivially) from the decay plot
    nonzero = distance > DISTANCE_TOL
    fig, (ax_lin, ax_log) = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for name, (values, label, color) in series.items():
        ax_lin.plot(distance[nonzero], values[nonzero], ".", color=color, alpha=0.3)
        avg_d, avg = _average_by_distance(distance[nonzero], values[nonzero])
        ax_lin.plot(avg_d, avg, "o-", color=color, label=label, ms=4)
        avg_d_nz, avg_nz = _average_by_distance(distance[nonzero], values[nonzero])
        ax_log.semilogy(avg_d_nz, np.abs(avg_nz), "o-", color=color, label=label, ms=4)
    ax_lin.axhline(0, color="gray", lw=0.5)
    ax_lin.set_xlabel(r"distance from $i_0$ (lattice spacings)")
    ax_lin.set_ylabel("correlation")
    ax_lin.legend()

    ax_lin.set_ylim([-0.25, 0.1])
    ax_lin.set_xlim([0.0, 5.0])

    ax_log.set_xlabel(r"distance from $i_0$ (lattice spacings)")
    ax_log.set_ylabel("|distance-averaged correlation|")
    ax_log.legend()
    fig.suptitle(f"{_case_title(results_dir)}  (reference site {reference_site})")
    if save:
        fig.savefig(results_dir / "spin_components_vs_distance.pdf", dpi=200)
    return fig


def _find_results_dirs(path):
    path = Path(path)
    if (path / VS_DISTANCE_FILE).exists():
        return [path]
    return sorted(d for d in path.iterdir() if d.is_dir() and (d / VS_DISTANCE_FILE).exists())


def PlotSpinComponents(path, show=False, show_kpoints=True):
    results_dirs = _find_results_dirs(path)
    if not results_dirs:
        raise FileNotFoundError(f"no results directories containing {VS_DISTANCE_FILE} under {path}")
    for results_dir in results_dirs:
        print(f"plotting {results_dir}")
        if all((results_dir / fname).exists() for fname in KS_FILES.values()):
            PlotStructureFactorComponents(results_dir, show_kpoints=show_kpoints)
            PlotTotalStructureFactorCheck(results_dir, show_kpoints=show_kpoints)
        PlotSpinCorrelationsVsDistance(results_dir)
        if not show:
            plt.close("all")
    if show:
        plt.show()


def PlotDMRGVsGutzwiller(dmrg_dir, gutzwiller_dir, fig_path=None, components=("xx", "zz"), isotropic_dirs=None):
    """
    Distance-averaged spin correlations vs distance of DMRG (solid) and Gutzwiller (Jastrow, dashed) in one figure,
    for the given components ("xx" and/or "zz"). isotropic_dirs, a (DMRG dir, Gutzwiller dir) pair, adds their
    <SzSz> in black as an isotropic reference.
    """
    runs = {"DMRG": Path(dmrg_dir), "Gutzwiller": Path(gutzwiller_dir)}
    fig, ax = plt.subplots(figsize=(7, 5.5), constrained_layout=True)
    ax.set_title(" vs. ".join(f"{method} ({_case_title(d)})" for method, d in runs.items()), fontsize=12)

    linestyles = {"DMRG": "o-", "Gutzwiller": "s--"}
    colors = {"xx": "tab:blue", "zz": "tab:red"}
    columns = {"xx": 3, "zz": 4}
    labels = {"xx": r"$\langle S^x_{\mathbf{r}}S^x_{\mathbf{r}_{\mathrm{center}}}\rangle$",
              "zz": r"$\langle S^z_{\mathbf{r}}S^z_{\mathbf{r}_{\mathrm{center}}}\rangle$"}
    # a single kind of correlation: it goes in the ylabel, and the legend only names the method
    single_component = len(components) == 1 and isotropic_dirs is None

    def plot_run(method, d, comps, color=None, label_prefix=None):
        print(f"loading data from {str(Path(d) / VS_DISTANCE_FILE)}")
        data = np.loadtxt(Path(d) / VS_DISTANCE_FILE)
        distance = data[:, 1]
        nonzero = distance > DISTANCE_TOL  # exclude the reference site
        for comp in comps:
            avg_d, avg = _average_by_distance(distance[nonzero], data[nonzero, columns[comp]])
            ax.plot(avg_d, avg, linestyles[method], color=color or colors[comp], ms=4,
                    label=method if single_component else f"{label_prefix or method}: {labels[comp]}")

    for method, d in runs.items():
        plot_run(method, d, components)
    if isotropic_dirs is not None:
        for method, d in zip(runs, isotropic_dirs):
            plot_run(method, d, ("zz",), color="k", label_prefix=f"{method} ({_case_title(d)})")

    ax.axhline(0, color="gray", lw=0.5)
    ax.set_xlim([0.0, 5.0])
    ax.set_xlabel(r"$|\mathbf{r} - \mathbf{r}_{\mathrm{center}}|/a$")
    ax.set_ylabel(labels[components[0]] if single_component else
                  r"$\langle S^{\alpha}_{\mathbf{r}}S^{\alpha}_{\mathbf{r}_{\mathrm{center}}} \rangle$")
    ax.legend(loc="lower right", fontsize="small" if isotropic_dirs is not None else None)

    if fig_path is not None:
        fig.savefig(fig_path, dpi=200)
    return fig


def PlotDMRGVsGutzwillerCases(show=True, isotropic_reference=False):
    """DMRG Delz=0.7 vs Gutzwiller jasNNxy=0.25, DMRG Delz=1.5 vs Gutzwiller jasNNzz=0.2, and isotropic DMRG vs
    Gutzwiller with no Jastrow (<SzSz> only, <SxSx> is the same) (J2=0.1, YC6). With isotropic_reference, only the
    two anisotropic cases, each with the isotropic <SzSz> as reference."""
    dmrg_prefix = project_dir + "/ResultsFromCluster/TriangularJ1J2DMRG_September/Lx_2_Ly_6_bc_pp_YC/"
    gutzwiller_prefix = (project_dir + "Meetings/Utah/PiFluxGutzwiller_10_5/"
                                       "Dirac_infinite_Lx_2_Ly_6_chi_3000_flux_0.0_YC_gsindex_0_monQ_0")
    isotropic_dirs = (project_dir + "/ResultsFromCluster/TriangularJ1J2DMRG_May/Lx_2_Ly_6_bc_pp_YC/"
                                    "infinite_init_Random_conserve_1_J2_0.1/",
                      gutzwiller_prefix + "/")
    for Delz, jastrow in [(0.7, "jasNNxy_0.25"), (1.5, "jasNNzz_0.2")]:
        dmrg_dir = dmrg_prefix + f"infinite_init_Random_conserve_1_J2_0.1_Delz_{Delz}_chi_3500_maxsweeps_30/"
        gutzwiller_dir = gutzwiller_prefix + f"_{jastrow}_jaschi_3000/"
        reference_tag = "_with_isotropic" if isotropic_reference else ""
        PlotDMRGVsGutzwiller(dmrg_dir, gutzwiller_dir,
                             isotropic_dirs=isotropic_dirs if isotropic_reference else None,
                             fig_path=meetings_dir + "Grant/" + f"dmrg_Delz_{Delz}_vs_{jastrow}{reference_tag}.pdf")
    if not isotropic_reference:
        PlotDMRGVsGutzwiller(*isotropic_dirs, components=("zz",),
                             fig_path=meetings_dir + "Grant/" + "dmrg_isotropic_vs_no_jastrow.pdf")
    if show:
        plt.show()


def plotTotalSForFiniteYC6():
    delzs = [0.6, 0.8, 1.0, 1.1, 1.2, 1.5]
    total_Ss = []
    prefix = project_dir + "/ResultsFromCluster/TriangularJ1J2DMRG_September/Lx_20_Ly_6_bc_op_YC/"
    for delz in delzs:
        finite_dmrg_dir = prefix + f"finite_init_Random_conserve_1_J2_0.1_Delz_{delz}_chi_3500_maxsweeps_30/"
        spin_corr_x = np.loadtxt(finite_dmrg_dir + "spin_corr_x.csv")
        total_S = np.sum(spin_corr_x)
        print(f"total spin {total_S}")
        total_Ss.append(total_S)
    fig, ax = plt.subplots()
    ax.plot(delzs, total_Ss, "ro")
    ax.axhline(0.0, color="red", linestyle="--")
    ax.set_xlabel(r"$\Delta$")
    ax.set_ylabel(r"$S^2$")
    fig.savefig(meetings_dir + "Utah/5_10_2026/total_Ssq_vs_Deltz_YC_20_6.pdf", bbox_inches="tight")
    plt.show()

def DraftEnergyCheck():
    parent_dir = project_dir + "Meetings/Utah/PiFluxGutzwiller_10_5/"
    psi_with_jastrow = LoadPsi(parent_dir + "Dirac_infinite_Lx_2_Ly_6_chi_3000_flux_0.0_YC_gsindex_0_monQ_0_"
                                            "jasNNxy_0.025_jasN_4_jaschi_3000/")
    psi_without_jastrow = LoadPsi(parent_dir + "Dirac_infinite_Lx_2_Ly_6_chi_3000_flux_0.0_YC_gsindex_0_monQ_0/")

    lat = BuildTriangularLattice(2, 6, SpinHalfSite('Sz'), 'infinite', ('periodic', 'periodic'))
    J1J2_model, _ = GenerateJ1J2SpinModel(0.1, 1.1, lat)

    E_with_jastrow = J1J2_model.H_MPO.expectation_value(psi_with_jastrow)
    E_without_jastrow = J1J2_model.H_MPO.expectation_value(psi_without_jastrow)
    print(f"with jastrow E = {E_with_jastrow}, without E = {E_without_jastrow}")


def getDirectionalMKStructureFactorRatios():
    MK_xz_ratio = []
    MK_x_ratio = []
    MK_z_ratio = []

    J2 = 0.1
    Delzs = [0.6]
    for Delz in Delzs:
        dir = project_dir + f"/ResultsFromCluster/TriangularJ1J2DMRG_September/{geometry}/" + \
              f"{finiteness}_init_Random_conserve_1_J2_{J2}_Delz_{Delz}_chi_{chi}_maxsweeps_30/"
        PlotSpinComponents(dir, show_kpoints=False)
        special_points_sf = np.loadtxt(dir + "spin_components_structure_factor.csv")
        M_K_ratio_xx = np.min(special_points_sf[0:3, -2]) / (np.min(special_points_sf[3:5, -2]))
        M_K_ratio_zz = np.min(special_points_sf[0:3, -1]) / (np.min(special_points_sf[3:5, -1]))
        M_K_ratio_xx_zz = M_K_ratio_xx / M_K_ratio_zz
        print(f"M_K_ratio_zz_xx: {M_K_ratio_xx_zz}")
        MK_x_ratio.append(M_K_ratio_xx)
        MK_z_ratio.append(M_K_ratio_zz)
        MK_xz_ratio.append(M_K_ratio_xx_zz)

    fig, ax = plt.subplots()
    ax.plot(Delzs, MK_x_ratio, "ro", label=r"$\alpha=x$")
    ax.plot(Delzs, MK_z_ratio, "bo", label=r"$\alpha=z$", alpha=0.5)
    ax.set_xlabel(r"$\Delta$")
    ax.set_ylabel(r"$S^{\alpha\alpha}(M)/S^{\alpha\alpha}(K)$")
    ax.legend()
    fig.savefig(meetings_dir + f"Utah/5_10_2026/MK_ratios_separately_{geometry}.pdf", bbox_inches="tight")
    fig, ax = plt.subplots()
    ax.plot(Delzs, MK_xz_ratio, "ro")
    ax.axhline(1.0, color="red", linestyle="--")
    ax.set_xlabel(r"$\Delta$")
    ax.set_ylabel(r"$(S^{xx}(M)/S^{xx}(K))/(S^{zz}(M)/S^{zz}(K))$")
    fig.savefig(meetings_dir + f"Utah/5_10_2026/MK_xz_ratios_{geometry}.pdf", bbox_inches="tight")


def _LoadJastrowScans(scan_parent_dir):
    """
        Reads the data.txt of every Jastrow scan sub-directory of scan_parent_dir (GutzwillerDMRGOverlaps output).
        Returns the scanned parameter name and [(Delz, jastrow_values, E_dmrg, E_gutz)] sorted by Delz, with Delz
        read from the directory name (1.0 if absent).
    """
    scans = []
    scanned_parameter_name = None
    for case_dir in sorted(Path(scan_parent_dir).iterdir()):
        data_path = case_dir / "data.txt"
        if not data_path.is_file():
            continue
        with open(data_path) as f:
            case_scanned_parameter_name = f.readline().lstrip("#").split()[0]
        assert scanned_parameter_name in (None, case_scanned_parameter_name), \
            f"{case_dir.name} scans {case_scanned_parameter_name}, expected {scanned_parameter_name}"
        scanned_parameter_name = case_scanned_parameter_name
        # older data.txt files were written with complex columns
        data = np.real(np.loadtxt(data_path, dtype=np.complex128, ndmin=2))
        delz = DelzFromDirName(case_dir)
        assert delz is not None, f"{case_dir.name} scans Delz, expected a fixed Delz per case"
        scans.append((delz, data[:, 0], data[:, 2], data[:, 3]))
    assert scans, f"no data.txt found in the sub-directories of {scan_parent_dir}"
    return scanned_parameter_name, sorted(scans, key=lambda scan: scan[0])


def PlotJastrowRelativeEnergyVsDelz(scan_parent_dir, fig_name="relative_energy_vs_jastrow.pdf"):
    """
        plots (E_gutz - E_dmrg) / |E_dmrg| vs. the scanned Jastrow parameter, one curve per Delz, for the scans in
        the sub-directories of scan_parent_dir. The figure is saved in scan_parent_dir.
    """
    scanned_parameter_name, scans = _LoadJastrowScans(scan_parent_dir)
    fig, ax = plt.subplots(figsize=(6, 5))
    for delz, jastrow_values, E_dmrg, E_gutz in scans:
        ax.plot(jastrow_values, (E_gutz - E_dmrg) / abs(E_dmrg), "o-", label=rf"$\Delta$={delz}")
    ax.set_xlabel(_parameter_plot_label(scanned_parameter_name))
    ax.set_ylabel(r"$(E_{Gutz} - E_{DMRG}) / |E_{DMRG}|$")
    ax.legend()
    fig.savefig(str(Path(scan_parent_dir) / fig_name), bbox_inches="tight")
    return fig, ax


def PlotJastrowGutzwillerEnergyVsDelz(scan_parent_dir, fig_name="gutzwiller_energy_vs_jastrow.pdf"):
    """
        plots the Gutzwiller energy normalized by its value without a Jastrow factor, E_gutz(v) / E_gutz(0), vs. the
        scanned Jastrow parameter v, one curve per Delz, for the scans in the sub-directories of scan_parent_dir.
        The figure is saved in scan_parent_dir.
    """
    scanned_parameter_name, scans = _LoadJastrowScans(scan_parent_dir)
    fig, ax = plt.subplots(figsize=(6, 5))
    for delz, jastrow_values, E_dmrg, E_gutz in scans:
        no_jastrow = np.flatnonzero(np.abs(jastrow_values) < 1e-12)
        assert len(no_jastrow) == 1, f"Delz={delz}: expected exactly one point without a Jastrow factor"
        E_first = E_gutz[no_jastrow[0]]
        ax.plot(jastrow_values, (E_gutz -  E_first) / abs(E_first), "o-", label=rf"$\Delta$={delz}")
    ax.set_xlabel(_parameter_plot_label(scanned_parameter_name))
    ax.set_ylabel(r"$E_{Gutz}(v) / E_{Gutz}(0)$")
    ax.legend()
    fig.savefig(str(Path(scan_parent_dir) / fig_name), bbox_inches="tight")
    return fig, ax


def _FitParabolaExtremum(x, y):
    """
        Least-squares fit y = a x^2 + b x + c, returns (fit coefficients, x* = -b / 2a, error of x*). The error is
        propagated from the covariance of (a, b) given by np.polyfit, which is scaled by the fit residuals, so it
        measures how far the points are from a parabola (the data itself has no statistical noise).
    """
    coefs, cov = np.polyfit(x, y, 2, cov=True)
    a, b = coefs[0], coefs[1]
    x_opt = -b / (2 * a)
    gradient = np.array([b / (2 * a ** 2), -1 / (2 * a)])  # d x* / d(a, b)
    x_opt_err = np.sqrt(gradient @ cov[:2, :2] @ gradient)
    return coefs, x_opt, x_opt_err


def FitJastrowOptimum(scan_parent_dir, n_points=4, fig_name="jastrow_parabola_fits.pdf"):
    """
        For every Jastrow scan sub-directory of scan_parent_dir, fits a parabola to the n_points with the highest
        |overlap| and, separately, to the n_points with the lowest E_Gutzwiller, and extracts the optimal value of the
        scanned Jastrow parameter from each fit, with an error. The fits are plotted in each sub-directory (fig_name),
        and a summary table is printed. Returns [(case label, v_opt_overlap, err, v_opt_energy, err)].
    """
    results = []
    for case_dir in sorted(Path(scan_parent_dir).iterdir()):
        data_path = case_dir / "data.txt"
        if not data_path.is_file():
            continue
        with open(data_path) as f:
            scanned_parameter_name = f.readline().lstrip("#").split()[0]
        data = np.real(np.loadtxt(data_path, dtype=np.complex128, ndmin=2))
        jastrow_values, overlaps, E_gutz = data[:, 0], np.abs(data[:, 1]), data[:, 3]
        E_dmrg = data[0, 2]

        delz = DelzFromDirName(case_dir)  # None for a scan of Delz
        jasN = re.search(r"_jasN_(\d+)_", case_dir.name)
        j2 = re.search(r"_J2_([0-9.]+?)_", case_dir.name)
        label = (rf"$J_2$={j2.group(1)}, " if j2 else "") + (rf"$\Delta$={delz:g}" if delz is not None else "") \
                + (f", jasN={jasN.group(1)}" if jasN else "")

        fits = {}
        fig, axes = plt.subplots(1, 2, figsize=(12, 6.5), constrained_layout=True)
        for ax, (quantity, values, selected) in zip(axes, [
                ("overlap", overlaps, np.argsort(overlaps)[-n_points:]),
                ("energy", E_gutz, np.argsort(E_gutz)[:n_points])]):
            coefs, v_opt, v_opt_err = _FitParabolaExtremum(jastrow_values[selected], values[selected])
            # an optimum outside the fitted points is an extrapolation
            inside = jastrow_values[selected].min() <= v_opt <= jastrow_values[selected].max()
            fits[quantity] = (v_opt, v_opt_err, inside)

            ax.plot(jastrow_values, values, "o", color="gray")
            ax.plot(jastrow_values[selected], values[selected], "o", color="tab:blue")
            v_grid = np.linspace(min(jastrow_values.min(), v_opt), max(jastrow_values.max(), v_opt), 200)
            extremum = np.polyval(coefs, v_opt)
            if quantity == "overlap":
                extremum_label = rf"max fitted overlap = {extremum:.5f}"
            else:
                extremum_label = rf"min fitted $\delta E$ = {(extremum - E_dmrg) / abs(E_dmrg):.2e}"
            ax.plot(v_grid, np.polyval(coefs, v_grid), "-", color="tab:red")
            ax.axvline(v_opt, color="tab:red", ls="--", lw=1)
            ax.axvspan(v_opt - v_opt_err, v_opt + v_opt_err, color="tab:red", alpha=0.15,
                       label=rf"$v^*$={v_opt:.4f}$\pm${v_opt_err:.1e}")
            ax.plot([], [], " ", label=extremum_label)  # legend entry only
            ax.set_xlabel(_parameter_plot_label(scanned_parameter_name))
            ax.set_ylabel(r"$|\langle\psi_{Gutz}|\psi_{DMRG}\rangle|$" if quantity == "overlap" else r"$E_{Gutz}$")
            if quantity == "energy":
                ax.set_title(r"$\delta E = (E_{Gutz}-E_{DMRG})/|E_{DMRG}|$", fontsize="medium")
            # ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize="small")
            ax.legend()
        fig.suptitle(label)
        fig.savefig(case_dir / fig_name, dpi=200)
        plt.close(fig)

        results.append((label, *fits["overlap"][:2], *fits["energy"][:2]))
        print(f"{case_dir.name}:")
        for quantity, (v_opt, v_opt_err, inside) in fits.items():
            print(f"    max {quantity:8s}" if quantity == "overlap" else f"    min {quantity:8s}",
                  f"{scanned_parameter_name}* = {v_opt:.5f} +- {v_opt_err:.1e}"
                  + ("" if inside else "  (outside the fitted points, extrapolated)"))
    return results


# ----------------------------------------------------------------------------------------------------------------
# Comparison of states along the lines of Jiang et al., PRL 137, 056703 (2026); the per-case analysis, also run by the
# "jiang_analysis" post-process, is in JiangAnalysis.py
# ----------------------------------------------------------------------------------------------------------------
def PlotStructureFactorRatioBetweenStates(results_dir, other_dir, rel_threshold=1e-3, save=True):
    """
        S(k) = 2 S_xx(k) + S_zz(k) of results_dir divided by that of other_dir (where |S_other| is below rel_threshold
        times its maximum the ratio is set to 1). Saves structure_factor_ratio_to_<other label>.pdf in results_dir.
    """
    results_dir, other_dir = Path(results_dir), Path(other_dir)
    ks, S = _LoadTotalStructureFactor(results_dir)
    ks_other, S_other = _LoadTotalStructureFactor(other_dir)
    assert ks.shape == ks_other.shape and np.allclose(ks, ks_other), \
        f"{results_dir.name} and {other_dir.name} are on different k grids"
    lat = _reference_lattice()

    small = np.abs(S_other) < rel_threshold * np.max(np.abs(S_other))
    ratio = np.ones_like(S)
    ratio[~small] = S[~small] / S_other[~small]
    label, other_label = _state_label(results_dir), _state_label(other_dir)
    print(f"S[{label}]/S[{other_label}]: range [{ratio.min():.3f}, {ratio.max():.3f}]")

    fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    _, artist = plot_structure_factor(ks, ratio, lat, ax=ax, cmap="RdBu_r", show_kpoints=False)
    deviation = max(np.max(np.abs(ratio - 1)), 1e-6)
    artist.set_clim(1 - deviation, 1 + deviation)  # centered on 1, where the states are the same
    fig.axes[-1].set_ylabel(rf"$S_{{\mathrm{{{label}}}}}/S_{{\mathrm{{{other_label}}}}}$")
    lat.plot_brillouin_zone(ax)
    ax.set_title(rf"$S(\mathbf{{k}})$ of {label} / {other_label}")
    if save:
        other_tag = re.sub(r"[^0-9A-Za-z.=]+", "_", other_label)
        fig.savefig(results_dir / f"structure_factor_ratio_to_{other_tag}.pdf", dpi=200)
    return fig, ratio


def PlotEnergyDifferencesVsJ2(results_dirs, reference_index=0, save=True):
    """
        E - E_reference per site vs J2 of the states of results_dirs, from their ENERGIES_FILE (jiang_analysis
        post-process). Saves energy_difference_vs_J2.pdf in the parent directory of results_dirs[reference_index].
    """
    results_dirs = [Path(d) for d in results_dirs]
    J2s_reference, E_reference = LoadEnergiesVsJ2(results_dirs[reference_index])
    fig, ax = plt.subplots(figsize=(6, 4.5), constrained_layout=True)
    for ind, d in enumerate(results_dirs):
        if ind == reference_index:
            continue
        J2s, E = LoadEnergiesVsJ2(d)
        assert np.allclose(J2s, J2s_reference), f"{d.name} has energies at different J2s"
        ax.plot(J2s, E - E_reference, "o-", label=_state_label(d))
    ax.axhline(0, color="gray", lw=0.5)
    ax.set_xlabel(r"$J_2$")
    ax.set_ylabel(rf"$(E - E_{{\mathrm{{{_state_label(results_dirs[reference_index])}}}}})/N$")
    ax.legend()
    if save:
        fig.savefig(results_dirs[reference_index].parent / "energy_difference_vs_J2.pdf", dpi=200)
    return fig


def AnalyzeGutzwillerStatesAsJiang(parent_dir, J2s=JIANG_J2S, psi_fname="psi_gutzwiller.pkl", run_per_case=True,
                                   show=False):
    """
        The analysis of Jiang et al., PRL 137, 056703 (2026) for the states in the sub-directories of parent_dir (each
        with the spin_components post-process files and lattice.pkl; a single results directory stands for its
        parent):
          - with run_per_case, the per-case analysis of JiangAnalysis.AnalyzeCaseAsJiang (what the jiang_analysis
            post-process does), with the MPS psi_fname, in the results directory or in its sibling
            pklFiles_<results directory name>; otherwise its outputs must already be in the results directories
          - S(k) of each state divided by that of each other state, saved in the results directories
          - the energy differences from the first state vs J2, saved in parent_dir
    """
    parent_dir = Path(parent_dir)
    required = list(CORR_FILES.values()) + list(KS_FILES.values()) + ["lattice.pkl"]
    if all((parent_dir / fname).exists() for fname in required):
        parent_dir = parent_dir.parent
    results_dirs = sorted(d for d in parent_dir.iterdir()
                          if d.is_dir() and all((d / fname).exists() for fname in required))
    assert results_dirs, f"no results directories containing {required} in {parent_dir}"
    print("states: " + ", ".join(f"{_state_label(d)} ({d.name})" for d in results_dirs))

    if run_per_case:
        psi_paths = [FindPsi(d, psi_fname) for d in results_dirs]
        missing = [d.name for d, path in zip(results_dirs, psi_paths) if path is None]
        assert not missing, f"no {psi_fname} for {missing}"
        for d, psi_path in zip(results_dirs, psi_paths):
            psi = LoadPath(psi_path)
            AnalyzeCaseAsJiang(psi, d, J2s)
            del psi  # the MPS of the next state is loaded next

    for d in results_dirs:
        for other in results_dirs:
            if other != d:
                PlotStructureFactorRatioBetweenStates(d, other)
    PlotEnergyDifferencesVsJ2(results_dirs)
    if show:
        plt.show()
    else:
        plt.close("all")


def _ShiftedByOneSite(psi):
    """T|psi> for an infinite MPS, T the shift by one MPS site to the right (unit cell [A, B, C] -> [C, A, B]); on
    the helical YC cylinder (see Gutzwiller.helical_bc_shift) this is the translation by one site around the
    circumference."""
    psi_T = psi.copy()
    psi_T.roll_mps_unit_cell(1)
    return psi_T


def GutzwillerOverlapsAndShiftedOverlaps(parent_dir, psi_fname="psi_gutzwiller.pkl", out_fname="overlaps.txt",
                                         **eig_kwargs):
    """
        <psi1|psi2> and <psi1|T|psi2> for the two iMPS psi_fname in the pklFiles_* subdirectories of parent_dir
        (psi1, psi2 in sorted order of the directory names), T the shift by one MPS site. For an iMPS these are the
        dominant eigenvalues eta of the mixed transfer matrix of one unit cell (the overlap of N unit cells is eta^N);
        also |eta|^(1/L), per site. Written to parent_dir/out_fname. Returns (eta, eta_T).
    """
    import warnings
    parent_dir = Path(parent_dir)
    pkl_dirs = sorted(d for d in parent_dir.iterdir()
                      if d.is_dir() and d.name.startswith("pklFiles_") and (d / psi_fname).exists())
    assert len(pkl_dirs) == 2, f"expected 2 pklFiles_* directories with {psi_fname}, found {len(pkl_dirs)}"
    psi1, psi2 = (LoadPsi(d, psi_fname) for d in pkl_dirs)
    for psi in (psi1, psi2):
        psi.canonical_form()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # tenpy's warning that the iMPS overlap is per unit cell
        eta = psi1.overlap(psi2, understood_infinite=True, **eig_kwargs)
        eta_T = psi1.overlap(_ShiftedByOneSite(psi2), understood_infinite=True, **eig_kwargs)

    L = psi1.L
    lines = [f"psi1: {pkl_dirs[0].name}/{psi_fname} (L={psi1.L}, chi={max(psi1.chi)})",
             f"psi2: {pkl_dirs[1].name}/{psi_fname} (L={psi2.L}, chi={max(psi2.chi)})",
             "T: shift by one MPS site to the right; values are per unit cell (dominant eigenvalue of the mixed "
             "transfer matrix)",
             f"<psi1|psi2>   = {complex(eta):.12f}, abs = {abs(eta):.12f}, abs per site = {abs(eta) ** (1 / L):.12f}",
             f"<psi1|T|psi2> = {complex(eta_T):.12f}, abs = {abs(eta_T):.12f}, "
             f"abs per site = {abs(eta_T) ** (1 / L):.12f}"]
    (parent_dir / out_fname).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return eta, eta_T


NONINTERACTING_SPIN_CORR_DIR = project_dir + "Results/NoninteractingSpinCorrelations/"
# the bond types of JiangAnalysis.JIANG_BOND_TYPES on the YC cylinder (wrapping along e2)
YC_BOND_LABELS = {"Bond 1": r"$e_2 - e_1$ (diagonal)", "Bond 2": r"$e_1$ (along cylinder)",
                  "Bond 3": r"$e_2$ (around cylinder)"}


def NoninteractingPiFluxSpinCorrelations(Lx, Ly, flux, remove_sites=None, geometry="YC", gs_manifold_index=0,
                                         zero_energy_tol=1e-9):
    """
        <S_i.S_j> of the (not Gutzwiller projected) half filled pi flux Slater determinant on the finite cylinder (open
        along x), with the sites of remove_sites removed (Main.ParseRemovedSites; "edges": one site on each edge), and
        the spin lattice of its sites (MPS order). flux: the flux through the cylinder in units of pi.
    """
    from tenpy.networks.site import FermionSite
    from Gutzwiller import (TriangularGutzwillerSpec, CalculateExactCMatrixForMeanFieldModel,
                            FreeFermionSpinCorrelations, model_type_dirac)
    spec = TriangularGutzwillerSpec(geometry, model_type_dirac, remove_sites=remove_sites)
    spec.check_dimensions(Lx, Ly)
    particle_hole = True
    model_params = spec.mean_field_params(flux, 0, particle_hole)
    model_params["lattice"] = spec.fermion_lattice(FermionSite('N'), Lx, Ly, True, "finite")
    C, _ = CalculateExactCMatrixForMeanFieldModel(spec.mean_field_model(model_params), model_type_dirac,
                                                  gs_manifold_index, particle_hole, zero_energy_tol=zero_energy_tol)
    spin_corr = FreeFermionSpinCorrelations(C, particle_hole)
    assert np.max(np.abs(np.imag(spin_corr))) < 1e-12, "<S_i.S_j> should be real"
    spin_lat = spec.spin_lattice(SpinHalfSite(None), Lx, Ly, "finite", ("open", "periodic"))
    assert spin_corr.shape == (spin_lat.N_sites, spin_lat.N_sites)
    return np.real(spin_corr), spin_lat


def NearestNeighborBondProfiles(C, lat):
    """
        <S_i.S_j> on each nearest neighbor bond type (JiangAnalysis.JIANG_BOND_TYPES) averaged over the bonds of
        column x (the column of the first site of the bond), vs x. With removed sites the average is over the bonds
        of the column that exist. Returns xs and {bond type: values}.
    """
    from JiangAnalysis import _NearestNeighborBonds, _BondType
    by_column = {}
    for x, r_i, r_j, c in _NearestNeighborBonds(C, lat):
        by_column.setdefault((_BondType(r_i, r_j), x), []).append(c)
    xs = np.arange(lat.Ls[0])
    return xs, {name: np.array([np.mean(by_column[(name, x)]) if (name, x) in by_column else np.nan for x in xs])
                for name in YC_BOND_LABELS}


def _RemovalLabel(remove_sites):
    return "full cylinder" if remove_sites is None else f"sites removed ({remove_sites})"


def _FluxLabel(flux):
    return r"flux=$\pi$" if flux == 1.0 else rf"flux={flux}$\pi$"


def PlotNoninteractingSpinCorrelationsSiteRemoval(Lys=(6, 8), Lx=20, fluxes=(0.0, 1.0), removals=(None, "edges"),
                                                  n_edge_columns=3, output_dir=NONINTERACTING_SPIN_CORR_DIR,
                                                  show=False):
    """
        The effect of removing sites (Main.ParseRemovedSites) on the spin correlations of the noninteracting pi flux
        Slater determinant (NoninteractingPiFluxSpinCorrelations) on YC<Ly> cylinders of length Lx, for each flux
        through the cylinder (units of pi). Saves, in output_dir/YC<Ly>_Lx_<Lx>/:
          bond_profiles.pdf: the column averaged nearest neighbor bonds vs x (NearestNeighborBondProfiles), solid for
                             the full cylinder, dashed with the sites removed, one panel per flux
          structure_factor_bulk_n<n>.png: the bulk S(k) (Main.ComputeBulkStructureFactor, n_edge_columns removed from
                                          each edge), rows flux, columns removal
          nn_bonds_flux_<flux>_<removal>.pdf: the nearest neighbor bond map (JiangAnalysis.PlotNearestNeighborBondMap)
          spin_corr_x_flux_<flux>_<removal>.csv: <S_i.S_j> (the MPS order of the spin lattice, removed sites left out)
          special_points_structure_factor.csv: S(k) at the M and K points of the full lattice and of the bulk
    """
    from Main import ComputeBulkStructureFactor
    from JiangAnalysis import PlotNearestNeighborBondMap
    special_points = getTriangularLatticeSpecielBzPoints()
    k_special = np.array(list(special_points.values()))
    bond_colors = dict(zip(YC_BOND_LABELS, ("#0072BD", "#D95319", "#EDB120")))
    line_styles = dict(zip(removals, ("-", "--", ":")))

    for Ly in Lys:
        case_dir = Path(output_dir) / f"YC{Ly}_Lx_{Lx}"
        case_dir.mkdir(parents=True, exist_ok=True)
        fig_bonds, axs_bonds = plt.subplots(1, len(fluxes), figsize=(5 * len(fluxes) + 3, 4), squeeze=False,
                                            sharey=True, constrained_layout=True)
        fig_sk, axs_sk = plt.subplots(len(fluxes), len(removals), figsize=(6 * len(removals), 5 * len(fluxes)),
                                      squeeze=False, constrained_layout=True)
        special_rows = []
        for i_flux, flux in enumerate(fluxes):
            for i_rm, remove_sites in enumerate(removals):
                tag = f"flux_{flux}_" + ("full" if remove_sites is None else f"rm_{remove_sites}")
                C, lat = NoninteractingPiFluxSpinCorrelations(Lx, Ly, flux, remove_sites)
                np.savetxt(case_dir / f"spin_corr_x_{tag}.csv", C)

                xs, bonds = NearestNeighborBondProfiles(C, lat)
                for name, values in bonds.items():
                    axs_bonds[0, i_flux].plot(xs, values, line_styles[remove_sites], marker=".",
                                              color=bond_colors[name],
                                              label=f"{YC_BOND_LABELS[name]}, {_RemovalLabel(remove_sites)}")

                Lx_bulk = Lx - 2 * n_edge_columns
                ks, Sk = ComputeBulkStructureFactor(C, lat, n_edge_columns, n1=2 * Lx_bulk, n2=2 * Ly)
                ax = axs_sk[i_flux, i_rm]
                plot_structure_factor(ks, Sk, lat, ax, show_kpoints=False)
                _reference_lattice().plot_brillouin_zone(ax)
                ax.set_title(f"{_FluxLabel(flux)}, {_RemovalLabel(remove_sites)}\nbulk: columns "
                             f"{n_edge_columns}..{Lx - n_edge_columns - 1}")

                _, Sk_full = ComputeBulkStructureFactor(C, lat, 0, ks=k_special)
                _, Sk_bulk = ComputeBulkStructureFactor(C, lat, n_edge_columns, ks=k_special)
                special_rows.append([flux, 0 if remove_sites is None else 1, *Sk_full, *Sk_bulk])

                fig_map, ax_map = plt.subplots(figsize=(0.55 * Lx + 3, 0.5 * Ly + 1.5), constrained_layout=True)
                PlotNearestNeighborBondMap(C, lat, ax_map)
                fig_map.suptitle(f"YC{Ly}, $L_x$={Lx}, {_FluxLabel(flux)}, {_RemovalLabel(remove_sites)}")
                fig_map.savefig(case_dir / f"nn_bonds_{tag}.pdf", dpi=200)
                plt.close(fig_map)

            ax = axs_bonds[0, i_flux]
            ax.set_title(f"YC{Ly}, $L_x$={Lx}, {_FluxLabel(flux)}")
            ax.set_xlabel(r"$l_x$")
            ax.tick_params(direction="in", top=True, right=True)
        axs_bonds[0, 0].set_ylabel(r"$\langle \vec{S}_i\cdot\vec{S}_{i+\delta i}\rangle$ (column average)")
        axs_bonds[0, -1].legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize="small")
        fig_bonds.savefig(case_dir / "bond_profiles.pdf", dpi=200)
        fig_sk.savefig(case_dir / f"structure_factor_bulk_n{n_edge_columns}.png", dpi=150)
        plt.close(fig_bonds)
        plt.close(fig_sk)

        names = list(special_points)
        np.savetxt(case_dir / "special_points_structure_factor.csv", np.array(special_rows),
                   header="flux sites_removed " + " ".join(f"{n}_full" for n in names) + " "
                          + " ".join(f"{n}_bulk_n{n_edge_columns}" for n in names))
        print(f"saved YC{Ly} Lx={Lx} in {case_dir}")
    if show:
        plt.show()


def PlotSU2SpinCorrelations(parent_dir, julia="julia", threads=4):
    """
        The spin correlation outputs and figures of the tenpy runs (SU2DMRG/correlations_output.py) of the saved states
        (psi.jld2) of the SU(2) DMRG runs in the subdirectories of parent_dir, e.g. the checkpoints of runs still going:
        into <run dir>/correlations_D_<D>/, D of the last finished stage. <S_i.S_j> is computed by julia
        (SU2DMRG/spin_correlations.jl, all runs in one process) unless that directory already has spin_corr_x.csv.
    """
    import json
    import subprocess
    su2_dir = Path(__file__).resolve().parent / "SU2DMRG"
    sys.path.insert(0, str(su2_dir))
    from correlations_output import SU2CorrelationsOutput

    runs = []  # (run dir, output dir, J2)
    for run_dir in sorted(p for p in Path(parent_dir).iterdir() if (p / "psi.jld2").is_file()):
        results = json.loads((run_dir / "results.json").read_text())
        runs.append((run_dir, run_dir / f"correlations_D_{results['stages'][-1]['D']}",
                     float(results["options"]["J2"])))
    to_compute = [str(p) for run_dir, out_dir, _ in runs if not (out_dir / "spin_corr_x.csv").is_file()
                  for p in (run_dir, out_dir)]
    if to_compute:
        subprocess.run([julia, f"--project={su2_dir}", "-t", str(threads), str(su2_dir / "spin_correlations.jl"),
                        *to_compute], check=True)
    for run_dir, out_dir, J2 in runs:
        SU2CorrelationsOutput(str(out_dir), geometry_path=str(run_dir / "geometry.json"), J2=J2)


if __name__ == "__main__":
    PlotSU2SpinCorrelations(project_dir + "ResultsFromCluster/SU2Triangular_11_29/Lx_24_Ly_6_bc_op_YC/")
    sys.exit(0)
    PlotNoninteractingSpinCorrelationsSiteRemoval()
    sys.exit(0)
    GutzwillerOverlapsAndShiftedOverlaps(project_dir + "ResultsFromCluster/PiFluxGutzwiller_11_4/")
    sys.exit(0)
    AnalyzeGutzwillerStatesAsJiang(project_dir + "ResultsFromCluster/PiFluxGutzwiller_May/")
    sys.exit(0)

    #for jastrow_scans_dir in ["jasxy/", "jaszz/easyaxis/"]:
    #    FitJastrowOptimum(meetings_dir + "Utah/OverlapsWithJastrow/infinite_Lx_2_Ly_6_YC/" + jastrow_scans_dir)
    # FitJastrowOptimum(meetings_dir + "Utah/OverlapsWithJastrow/infinite_Lx_2_Ly_6_YC/jaszz/")
    # sys.exit(0)

    # PlotStructureFactorFromMPS(project_dir + "ResultsFromCluster/tmp/")
    # sys.exit(0)

    PlotDMRGVsGutzwillerCases()
    sys.exit(0)

    #PlotKagomeStructureFactor(project_dir + "ResultsFromCluster/KagomeGutzwiller_10_24/"
    #                                        "Kagome_infinite_Lx_2_Ly_4_chi_4000_flux_1.0_gsindex_0_monQ_0/",
    #                          show_kpoints=False, n_repeat=1)
    #plt.show()
    #sys.exit(0)

    #if len(sys.argv) > 1:  # python Analysis.py <results_dir>: S_zz/S_xx ratio only
    #    PlotStructureFactorRatio(sys.argv[1])
    #    sys.exit(0)
    #jastrow_scans_dir = meetings_dir + "Utah/OverlapsWithJastrow/infinite_Lx_2_Ly_6_YC/jasxy/"
    #PlotJastrowRelativeEnergyVsDelz(jastrow_scans_dir)
    #PlotJastrowGutzwillerEnergyVsDelz(jastrow_scans_dir)
    #sys.exit(0)
    #DraftEnergyCheck()
    #exit(0)
    # J2Delzs = [(0.08, 0.7), (0.08, 1.5),
    #            (0.1, 0.1), (0.1, 0.4), (0.1, 2.0), (0.1, 2.5),
    #            (0.125, 0.7), (0.125, 1.5), (0.125, 1.7)]

    # J2Delzs = [(0.1, 0.6), (0.1, 0.8), (0.1, 0.9), (0.1, 1.2), (0.1, 1.5), (0.1, 1.7)]
    # J2Delzs = [(0.1, 0.7), (0.1, 0.9)]
    J2Delzs = [(0.1, 0.7), (0.1, 1.5)]
    geometry = "Lx_2_Ly_6_bc_pp_YC"
    chi = 3500
    finiteness = "infinite"

    for J2, Delz in J2Delzs:
        # maxsweeps = 20 if Delz < 1.0 else 30
        maxsweeps = 30
        dir = project_dir + f"/ResultsFromCluster/TriangularJ1J2DMRG_September/{geometry}/" + \
              f"{finiteness}_init_Random_conserve_1_J2_{J2}_Delz_{Delz}_chi_{chi}_maxsweeps_{maxsweeps}/"
        PlotSpinComponents(dir, show_kpoints=False)
        # PlotStructureFactorRatio(dir)


    for jastrowNNzz in [0.2]:
        dir = (project_dir + "Meetings/Utah/PiFluxGutzwiller_10_5/"
                             f"Dirac_infinite_Lx_2_Ly_6_chi_3000_flux_0.0_YC_gsindex_0_monQ_0_jasNNzz_{jastrowNNzz}_jaschi_3000/")
        PlotSpinComponents(dir, show_kpoints=False)
        # PlotStructureFactorRatio(dir)
    for jastrowNNxy in [0.25]:
        dir = (project_dir + "Meetings/Utah/PiFluxGutzwiller_10_5/"
               f"Dirac_infinite_Lx_2_Ly_6_chi_3000_flux_0.0_YC_gsindex_0_monQ_0_jasNNxy_{jastrowNNxy}_jaschi_3000/")
        PlotSpinComponents(dir, show_kpoints=False)
        # PlotStructureFactorRatio(dir)

    #XC_dir = project_dir + "/ResultsFromCluster/TriangularJ1J2DMRG_September/Lx_2_Ly_4_bc_pp_XC/" \
    #                       f"infinite_init_Random_conserve_1_J2_0.1_Delz_1.85_chi_5000_maxsweeps_20/"
    # with open(XC_dir + "lattice.pkl", "rb") as f:
    #     XC_lat = pickle.load(f)
    # spin_corr_x = np.loadtxt(XC_dir + "spin_corr_x.csv")
    #isotropic_dir = project_dir + "/ResultsFromCluster/May/Lx_2_Ly_6_bc_pp_YC/infinite_init_Random_conserve_1_J2_0.1/"
    #isotropic_spin_corr_x = np.loadtxt(isotropic_dir + "spin_corr_x.csv")
    # print(f"total spin in XXZ case is {np.sum(spin_corr_x)}, and for isotropic case {np.sum(isotropic_spin_corr_x)}")

    # plotTotalSForFiniteYC6()

    #isotropic_file = project_dir + "spin_corr_x.csv"
    #isotropic_spin_corr_x = np.loadtxt(isotropic_file)
    #print(f"total spin {np.sum(isotropic_spin_corr_x)}")

    # fig_lat, ax_lat = plt.subplots(figsize=(7, 6))
    # PlotLattice(XC_lat, ax_lat)
    # plt.show()
    #PlotSpinComponents(project_dir +
    #                   "/ResultsFromCluster/May/Lx_2_Ly_6_bc_pp_YC/infinite_init_Random_conserve_1_J2_0.1/")
    # PlotSpinComponents(project_dir + "Results/LocalJ1J2TriangularDMRGResults/"
    #                                  "Lx_8_Ly_4_bc_op_YC/"
    #                                  "finite_init_Random_conserve_True_J2_0.1_Delz_1.5_chi_400_maxsweeps_15")
    #
    # plt.show()
