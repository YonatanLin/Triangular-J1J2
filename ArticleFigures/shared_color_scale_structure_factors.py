"""
Structure factor panels of the article's DMRG vs Gutzwiller figures: S(k) of each run (Voronoi cells, as in the runs'
own momentum_space_correlations plots, without the k-point dots), the runs of a group on one color scale from the
smallest minimum to the largest maximum among them. Reads ks.csv and spin_corr_k.csv of each run directory in the
Article folder and saves momentum_space_correlations_shared_cscale.pdf next to them.

    python ArticleFigures/shared_color_scale_structure_factors.py          (from the Code folder)

Fig. 2: triangular YC8 at J2 = 0.125, the two iDMRG sectors and the flux pi Dirac Gutzwiller states (vpar 0, 1), all
        four on one scale.
Fig. 3: kagome YC4, the iDMRG states at J2 = +-0.02 and the flux pi Dirac Gutzwiller states (vpar 0, 1), one scale per
        matching pair (the chevron pair has a much weaker maximum).
Fig. 5: odd triangular YC7, the flux 0 Dirac Gutzwiller states (factorized, vpar 0, 1), on one scale.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tenpy.networks.site import SpinHalfSite

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))
from Main import BuildKagomeLattice, PlotKagomeBrillouinZone
from JiangAnalysis import _reference_lattice
from WaveFunctionProperties import plot_structure_factor

ARTICLE_DIR = CODE_DIR.parent / "Article"
OUTPUT_NAME = "momentum_space_correlations_shared_cscale.pdf"

TRIANGULAR_DMRG = "TriangularJ1J2DMRG_11_14/Lx_2_Ly_8_bc_pp_YC"
TRIANGULAR_GUTZ = "PiFluxGutzwiller_10_31/Dirac_infinite_Lx_2_Ly_8_chi_25000_flux_1.0_YC_gsindex_0_monQ_0"
# color scale groups: lists of run directories sharing a color scale
TRIANGULAR_GROUPS = [[f"{TRIANGULAR_DMRG}/infinite_init_from_file_120_conserve_1_J2_0.125_chi_5000_maxsweeps_30_mix_0",
                      f"{TRIANGULAR_DMRG}/infinite_init_stripe60_conserve_1_J2_0.125_chi_10000_maxsweeps_30_mix_0",
                      f"{TRIANGULAR_GUTZ}_vpar_0",
                      f"{TRIANGULAR_GUTZ}_vpar_1"]]

ODD_GUTZ = "PiFluxGutzwiller_12_8/Dirac_infinite_Lx_2_Ly_7_chi_2500_flux_0.0_YC"
ODD_GROUPS = [[f"{ODD_GUTZ}_vpar_0_fact_chi0_1000",
               f"{ODD_GUTZ}_vpar_1_fact_chi0_1000"]]

KAGOME_DMRG = "KagomeJ1J2DMRG_11_28/Kagome_Lx_2_Ly_4_bc_pp"
KAGOME_GUTZ = "KagomeGutzwiller_11_28/Kagome_infinite_Lx_2_Ly_4_chi_10000_flux_1.0"
KAGOME_GROUPS = [[f"{KAGOME_DMRG}/infinite_init_Random_conserve_True_J2_0.02_chi_10000_maxsweeps_30",  # isotropic
                  f"{KAGOME_GUTZ}_vpar_0"],
                 [f"{KAGOME_DMRG}/infinite_init_Random_conserve_True_J2_-0.02_chi_10000_maxsweeps_30",  # chevron
                  f"{KAGOME_GUTZ}_vpar_1"]]


def _plot_triangular(ax, ks, Sk):
    # the reciprocal basis of the 1x1 YC lattice tiles the BZ; the runs don't keep their lattice.pkl
    lat = _reference_lattice()
    _, artist = plot_structure_factor(ks, Sk, lat, ax, mode="voronoi", show_kpoints=False)
    lat.plot_brillouin_zone(ax)
    return artist


def _plot_kagome(ax, ks, Sk):
    # as KagomeDMRGSpec / KagomeGutzwillerSpec: the period of S(k) is the extended BZ, drawn with its neighbours
    lat = BuildKagomeLattice(1, 1, SpinHalfSite(None), "finite", bc="periodic")
    _, artist = plot_structure_factor(ks, Sk, lat, ax, mode="voronoi", n_repeat=1, show_kpoints=False)
    PlotKagomeBrillouinZone(ax)
    return artist


def PlotSharedColorScale(runs, plot_panel, article_dir=ARTICLE_DIR):
    """S(k) of each run directory (relative to article_dir) on the color scale [min, max] over all the runs."""
    run_dirs = [Path(article_dir) / run for run in runs]
    data = {run_dir: (np.loadtxt(run_dir / "ks.csv"), np.loadtxt(run_dir / "spin_corr_k.csv")) for run_dir in run_dirs}
    ks_ref = data[run_dirs[0]][0]
    assert all(np.allclose(ks, ks_ref) for ks, _ in data.values()), "the runs are on different k grids"
    vmin = min(Sk.min() for _, Sk in data.values())
    vmax = max(Sk.max() for _, Sk in data.values())
    print(f"shared color scale: [{vmin:.4f}, {vmax:.4f}]")

    for run_dir, (ks, Sk) in data.items():
        fig, ax = plt.subplots(figsize=(6, 5))
        artist = plot_panel(ax, ks, Sk)
        artist.set_clim(vmin, vmax)  # the colorbar follows the mappable's limits
        fig.savefig(run_dir / OUTPUT_NAME, bbox_inches="tight")
        plt.close(fig)
        print(f"  {run_dir.name}: S(k) in [{Sk.min():.4f}, {Sk.max():.4f}]")
    return vmin, vmax


if __name__ == "__main__":
    print("Fig. 2, triangular YC8")
    for group in TRIANGULAR_GROUPS:
        PlotSharedColorScale(group, _plot_triangular)
    print("Fig. 3, kagome YC4")
    for group in KAGOME_GROUPS:
        PlotSharedColorScale(group, _plot_kagome)
    print("Fig. 5, triangular YC7")
    for group in ODD_GROUPS:
        PlotSharedColorScale(group, _plot_triangular)
