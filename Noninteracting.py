import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FuncFormatter
from numpy import pi, sin, cos, sqrt
from scipy.spatial import Voronoi

from TryingTemfpy import rc_params
plt.rcParams.update(rc_params)

def rotate_vector(vec, tet):
    c, s = np.cos(tet), np.sin(tet)
    rotation_matrix = np.array([[c, -s], [s, c]])

    # Perform the rotation
    return np.dot(rotation_matrix, vec)

def plot_bz1(ax, b1, b2, label='BZ1', **plot_kwargs):
    """
    Plots the 1st Brillouin Zone given two reciprocal lattice vectors.
    plot_kwargs: line style of the zone outline (default: solid black).
    Returns the vertices of the closed outline, (n_vertices + 1, 2).
    """
    # 1. Generate reciprocal lattice points (3x3 grid around origin is enough)
    points = []
    for i in [-1, 0, 1]:
        for j in [-1, 0, 1]:
            points.append(i * b1 + j * b2)
    points = np.array(points)

    vor = Voronoi(points)

    center_idx = 4
    region_idx = vor.point_region[center_idx]
    region = vor.regions[region_idx]

    if -1 not in region:  # Ensure it's a closed cell
        verts = vor.vertices[region]
        # Reorder vertices for a clean polygon plot
        centroid = np.mean(verts, axis=0)
        angles = np.arctan2(verts[:, 1] - centroid[1], verts[:, 0] - centroid[0])
        verts = verts[np.argsort(angles)]

        # Close the loop
        verts = np.vstack([verts, verts[0]])

        # 5. Plot on the provided axis
        ax.plot(verts[:, 0], verts[:, 1], label=label, **{"color": "k", "linestyle": "-", "linewidth": 1.5,
                                                            "zorder": 4, **plot_kwargs})
        return verts


def PiFluxSquaredEnergy(kx, ky, nnn_hopping=0.0):
    """
        E(k)^2 of the two bands +-E(k) of the Dirac pi flux ansatz, with the nematic NNN hopping nnn_hopping of
        Gutzwiller.MonopoleCondensatePiFluxModel.AddNNNHopping (relative to the NN hoppings, on the YC bonds e1 + e2 and
        2 e2 - e1): E = |d|, H(k) = d.tau in the space of the column parity, k1 = k.e1, k2 = k.e2. The Dirac nodes
        k1 = pi/2, k2 = +-pi/2 do not move with nnn_hopping.
    """
    k1 = kx
    k2 = kx / 2 + ky * sqrt(3) / 2
    d_x = 2 * (cos(k1) - nnn_hopping * cos(2 * k2 - k1))
    d_y = -2 * (sin(k2 - k1) + nnn_hopping * sin(k1 + k2))
    d_z = -2 * cos(k2)
    return d_x ** 2 + d_y ** 2 + d_z ** 2

def InFirstBZ(k, b1, b2, tol=1e-6, half_open=False):
    """
        whether k is in the first Brillouin zone (Wigner-Seitz cell) of the reciprocal lattice spanned by b1, b2.
        half_open: of every pair of opposite zone edges (k.G = |G|^2 / 2 and its image k.G = -|G|^2 / 2) keep only one,
        so momenta on the zone boundary, which are equivalent to their image on the opposite edge, are counted once.
    """
    for i in [-1, 0, 1]:
        for j in [-1, 0, 1]:
            if (i, j) == (0, 0):
                continue
            G = i * b1 + j * b2
            G_norm = sqrt(np.dot(G, G))
            open_edge = half_open and (i > 0 or (i == 0 and j > 0))
            if np.dot(k, G) / G_norm > G_norm / 2 + (-tol if open_edge else tol):
                return False
    return True


def YCName(Ly, shift=0):
    """ YC{Ly}, and YC{Ly}{shift:+d} for the shifted YC cylinder (YC{Ly}-1 for the helical one, as in
    Main.GutzwillerCaseDirName) """
    return f"YC{Ly}" if shift == 0 else f"YC{Ly}{shift:+d}"


def ShiftedCylinderCircumference(a_x, a_y, Ly, shift=0):
    """
        Circumference vector C = Ly a_y + shift a_x of a YC cylinder with Ly sites around it, glued with an integer shift
        along the cylinder: (x, y + Ly) is identified with (x - shift, y), tenpy's bc_shift convention
        (WaveFunctionProperties.WrapAroundCylinder). shift = Gutzwiller.helical_bc_shift = -1 is the helical cylinder YC{Ly}-1,
        shift = 0 the ordinary YC cylinder.
    """
    return Ly * np.asarray(a_y, dtype=float) + shift * np.asarray(a_x, dtype=float)


def TriangularPiFluxCutQuantization(Ly, shift=0):
    """
        (cut_spacing, cut_offset) of the momenta allowed on the triangular YC cylinder of the pi flux ansatz with
        circumference C = Ly a_y + shift a_x (ShiftedCylinderCircumference): k.C = cut_offset + pi tet + cut_spacing m.

        The gauge of Gutzwiller.MonopoleCondensatePiFluxModel has the magnetic unit cell (2 a_x, a_y) (the y and
        diagonal bond signs alternate with x). For an even shift C is a magnetic lattice vector, the cylinder is the
        plane modulo C and psi(r + C) = e^{i pi tet} psi(r): k.C = pi tet + 2 pi m, the usual quantization (shift = 0:
        k.(Ly a_y) = pi tet + 2 pi m).
        For an odd shift C is not a magnetic lattice vector: unfolding the cylinder (whose seam bonds carry the signs of
        their first site) into the plane gives the planar gauge only after the gauge transformation G(y) with
        G(y) G(y + 1) = (-1)^floor(y / Ly), and the boundary condition becomes psi(r + C) = e^{i pi tet} (-1)^y psi(r).
        The translation by a_x is a symmetry only with the gauge transformation (-1)^y = e^{i Q.r}, Q = (0, 2 pi/sqrt 3)
        (Q.a_x = 0, Q.a_y = pi), so this condition connects the Bloch states at k and k + Q (which have the same
        energies). Applying it twice gives e^{i (2 k + Q).C} = e^{2 i pi tet}, i.e.
            k.C = pi tet - pi Ly / 2 + pi m,
        cuts twice as dense as for an even shift, on which k and k + Q (Q.C = pi Ly) are both allowed and together carry
        one cylinder state per band (the condition picks one of the two combinations). The momenta on the cuts thus
        count every cylinder state twice, which doesn't change averages such as the energy per mode.
        Physically the cylinder translation by one site along y maps the flux tet to tet + 1 for an odd shift (see
        Gutzwiller.helical_bc_shift), which the offset -pi Ly / 2 and the doubled cuts encode.
    """
    if shift % 2 == 0:
        return 2 * pi, 0.0
    return pi, -pi * Ly / 2


def CylinderCutMomenta(C, tet, b1, b2, k_max=2 * pi, n_k=500, cut_spacing=2 * pi, cut_offset=0.0,
                       by_cut=False):
    """
        Momenta in the first Brillouin zone of b1, b2 allowed on a cylinder of circumference vector C with flux tet
        (in units of pi), k.C = cut_offset + pi tet + cut_spacing m, sampled on a grid of n_k kx values in
        [-k_max, k_max] (the defaults are the ordinary cylinder, k.C = 2 pi m + pi tet; for a shifted cylinder see
        TriangularPiFluxCutQuantization). All cuts crossing the zone are generated and the zone is half open, so a cut
        lying on a zone edge is counted once, independently of which m labels it.
        Returns an array (n_momenta, 2), or with by_cut a list with one array (n_momenta_on_cut, 2) per cut crossing
        the zone, ordered by kx (for drawing the cuts as lines).
    """
    C = np.asarray(C, dtype=float)
    # |k| <= k_zone for k in the zone, so the cuts crossing it have |k.C| <= k_zone |C|
    k_zone = max(sqrt(np.dot(G, G)) for G in (b1, b2, b1 + b2, b1 - b2))
    m_max = int(np.ceil((k_zone * sqrt(np.dot(C, C)) + abs(cut_offset) + pi * abs(tet)) / cut_spacing)) + 1
    ks = {m: [] for m in range(-m_max, m_max + 1)}
    for kx in np.linspace(-k_max, k_max, n_k):
        for m in range(-m_max, m_max + 1):
            ky = (cut_offset + pi * tet + cut_spacing * m - kx * C[0]) / C[1]
            k_vec = np.array([kx, ky])
            if InFirstBZ(k_vec, b1, b2, half_open=True):
                ks[m].append(k_vec)
    if by_cut:
        return [np.array(k_cut) for k_cut in ks.values() if k_cut]
    return np.array([k_vec for k_cut in ks.values() for k_vec in k_cut])


def CutSegmentInZone(C, k_dot_C, b1, b2):
    """
        End points (k_start, k_end) of the cut k.C = k_dot_C inside the closed first Brillouin zone of b1, b2 (exact,
        not limited by a kx grid), so that a drawn cut runs from one zone edge to the opposite one.
    """
    C = np.asarray(C, dtype=float)
    d = np.array([-C[1], C[0]]) / sqrt(np.dot(C, C)) # direction of the cut
    p0 = k_dot_C * C / np.dot(C, C) # point of the cut closest to the zone center
    s_min, s_max = -np.inf, np.inf
    for i in [-1, 0, 1]:
        for j in [-1, 0, 1]:
            if (i, j) == (0, 0):
                continue
            G = i * b1 + j * b2
            # zone: k.G <= |G|^2 / 2, i.e. s (d.G) <= |G|^2 / 2 - p0.G
            bound, slope = np.dot(G, G) / 2 - np.dot(p0, G), np.dot(d, G)
            if abs(slope) < 1e-12:
                continue
            if slope > 0:
                s_max = min(s_max, bound / slope)
            else:
                s_min = max(s_min, bound / slope)
    return p0 + s_min * d, p0 + s_max * d


# colors of the cylinder momentum cuts of the flux sectors drawn on one plot (on top of the RdBu band colormap)
CUT_COLORS = ["#1a9850", "#54278f", "#ffd92f"]


def FluxLabel(tet):
    """ theta = tet pi as a plot label, tet the flux in units of pi """
    if abs(tet) < 1e-15:
        return r"$\theta=0$"
    if abs(tet - 1) < 1e-15:
        return r"$\theta=\pi$"
    return fr"$\theta={tet:g}\pi$"


def FluxFileTag(tet):
    """ the flux part of a band structure file name, for one flux or a sequence of fluxes (in units of pi) """
    return "_".join(str(float(t)) for t in np.atleast_1d(tet))


def CylinderBandStructure(occupied_energies, C, tet, b1, b2, title, file_name, plot=True, k_max=2 * pi,
                          cut_spacing=2 * pi, cut_offset=0.0, lattice_b=None, lattice_name="lattice",
                          view_margin=0.08, cut_edge_color=(1.0, 1.0, 1.0, 0.7), cut_edge_width=0.4,
                          background_alpha=1.0, cut_dot_size=4.0, cut_alpha=0.9):
    """
        Mean field band structure on an infinite cylinder of circumference vector C with flux tet (in units of pi),
        momenta k.C = cut_offset + pi tet + cut_spacing m (CylinderCutMomenta).
        tet: a flux, or a sequence of fluxes whose sectors are drawn on the same plot, each in its own color.
        occupied_energies(kx, ky): energies of the occupied bands (relative to the Fermi level), with shape
        kx.shape + (n_occupied_bands,). b1, b2: reciprocal vectors of the (magnetic) unit cell.
        lattice_b: optional pair of reciprocal vectors of the lattice's own (smaller) unit cell, whose larger
        Brillouin zone, containing the magnetic one, is drawn as well and labelled "{lattice_name} BZ".
        view_margin: the plot shows the outer drawn zone with this margin, as a fraction of the zone's size (k_max is
        only the range of the kx grid on which the cut momenta are sampled).
        cut_edge_color: color of the thin outline of the cut dots (any matplotlib color, an RGBA tuple for a
        translucent outline), cut_edge_width: its width in points (0 for none). cut_dot_size: diameter of the cut
        dots in points, cut_alpha: their opacity (it does not change the outline's).
        background_alpha: opacity of the band colormap behind the cuts.
        Plots the highest occupied band in the k plane (zero at the Dirac points), the momenta allowed on the cylinder
        and the Brillouin zone(s). Returns the energy per occupied mode, a list of one per flux if tet is a sequence.
    """
    tets = list(np.atleast_1d(tet))
    cuts_per_flux = [CylinderCutMomenta(C, t, b1, b2, k_max=k_max, cut_spacing=cut_spacing, cut_offset=cut_offset,
                                        by_cut=True) for t in tets]
    E_per_mode = []
    for cuts in cuts_per_flux:
        ks = np.concatenate(cuts)
        E_per_mode.append(np.mean(occupied_energies(ks[:, 0], ks[:, 1])))

    if plot:
        for t, E in zip(tets, E_per_mode):
            print(f"flux {t}: energy per mode: {E}")
        fig, ax = plt.subplots()
        # translucent and below the cuts, so the cuts lying on the zone edges stay visible
        zone_verts = plot_bz1(ax, b1 / pi, b2 / pi, label="magnetic BZ" if lattice_b is not None else "BZ",
                              linewidth=1.8, alpha=0.45, zorder=2.5)
        if lattice_b is not None:
            zone_verts = plot_bz1(ax, lattice_b[0] / pi, lattice_b[1] / pi, label=f"{lattice_name} BZ", color="0.35",
                                  linewidth=1.2)
        # the plotted window: the (outer) drawn zone with a margin of view_margin of its size, in units of pi
        (x_min, y_min), (x_max, y_max) = zone_verts.min(axis=0), zone_verts.max(axis=0)
        margin = view_margin * max(x_max - x_min, y_max - y_min)
        x_min, x_max, y_min, y_max = x_min - margin, x_max + margin, y_min - margin, y_max + margin
        # each cut as evenly spaced dots from one zone edge to the opposite one, symmetric about the cut's center
        dot_spacing = 0.019 * max(x_max - x_min, y_max - y_min) # in units of pi, the same on screen for every window
        for i_flux, (t, cuts) in enumerate(zip(tets, cuts_per_flux)):
            label = f"{FluxLabel(t)}" if len(tets) > 1 else "cylinder momenta"
            for i_cut, k_cut in enumerate(cuts):
                k_start, k_end = CutSegmentInZone(C, np.dot(k_cut[0], C), b1, b2)
                n_dots = max(2, int(round(sqrt(np.sum((k_end - k_start) ** 2)) / pi / dot_spacing)) + 1)
                dots = np.linspace(k_start, k_end, n_dots) / pi
                # a thin white outline separates the dots from both the red and the blue of the colormap. It is a
                # larger filled dot underneath rather than a marker edge: PDF viewers draw every stroke at least one
                # device pixel wide, so a thin edge looks much thicker in the saved PDF than in plt.show, while a
                # fill is antialiased by its area
                if cut_edge_width > 0:
                    ax.plot(dots[:, 0], dots[:, 1], linestyle="none", marker="o",
                            markersize=cut_dot_size + 2 * cut_edge_width, markeredgewidth=0,
                            color=cut_edge_color, zorder=2.9)
                ax.plot(dots[:, 0], dots[:, 1], linestyle="none", marker="o", markersize=cut_dot_size,
                        markeredgewidth=0, color=CUT_COLORS[i_flux % len(CUT_COLORS)], zorder=3,
                        label=label if i_cut == 0 else None, alpha=cut_alpha)
        Kx, Ky = np.meshgrid(np.linspace(x_min, x_max, 1000) * pi, np.linspace(y_min, y_max, 1000) * pi)
        im = ax.imshow(np.max(occupied_energies(Kx, Ky), axis=-1), origin="lower",
                       extent=(x_min, x_max, y_min, y_max), cmap='RdBu', alpha=background_alpha)
        ax.set_xlabel(r"$k_x[\pi]$")
        ax.set_ylabel(r"$k_y[\pi]$")
        # the kx ticks with the spacing matplotlib picks for ky (it picks a coarser one for the wider kx axis)
        y_ticks = ax.get_yticks()
        ax.xaxis.set_major_locator(MultipleLocator(y_ticks[1] - y_ticks[0]))
        for axis in (ax.xaxis, ax.yaxis): # -1 rather than -1.0, so the denser kx labels do not crowd
            axis.set_major_formatter(FuncFormatter(lambda k, _: f"{k:g}".replace("-", "\N{MINUS SIGN}")))
        # if the kx labels still overlap (e.g. -0.6 -0.4 at the kagome window), keep the ky tick marks but label
        # every other one
        fig.canvas.draw()
        x_labels = [label.get_window_extent() for label in ax.get_xticklabels()
                    if label.get_visible() and label.get_text()]
        if any(left.x1 > right.x0 for left, right in zip(x_labels, x_labels[1:])):
            ax.xaxis.set_major_locator(MultipleLocator(2 * (y_ticks[1] - y_ticks[0])))
            ax.xaxis.set_minor_locator(MultipleLocator(y_ticks[1] - y_ticks[0]))
        # ax.set_title(title if len(tets) > 1 else f"{title}, {FluxLabel(tets[0])}")
        cbar = fig.colorbar(im)
        cbar.ax.tick_params(labelsize=16)
        #ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize="small", frameon=False,
        #          handlelength=2.5, numpoints=4)
        # the cuts first in the legend (the zones are drawn first, to set the window)
        handles, labels = ax.get_legend_handles_labels()
        n_zones = 1 if lattice_b is None else 2
        handles, labels = handles[n_zones:] + handles[:n_zones], labels[n_zones:] + labels[:n_zones]
        ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False,
                  handlelength=2.5, numpoints=4)
        fig.savefig(file_name, bbox_inches='tight')

    return E_per_mode if np.ndim(tet) > 0 else E_per_mode[0]


def PiFluxBandStructure(Ly=4, plot=True, tet=0., geometry="YC", shift=0, nnn_hopping=0.0, **plot_options):
    """
        Lower band of the pi-flux model on an infinite cylinder, returns the energy per occupied mode (one per magnetic
        unit cell). tet is the flux through the cylinder in units of pi (tet=1.0 is flux=1.0 in Gutzwiller.py), or a
        sequence of fluxes, whose sectors are drawn on the same plot (then a list of energies is returned).
        Ly is the number of sites around the cylinder: for XC this is the number of rows, i.e. twice the Ly of
        Gutzwiller.py / TriangularXC.
        shift: YC only, the shifted YC cylinder of circumference C = Ly a_y + shift a_x (ShiftedCylinderCircumference,
        tenpy's bc_shift), shift = -1 is the helical cylinder YC{Ly}-1 of Gutzwiller.py (helical=True). The allowed
        momenta are k.C = pi tet + 2 pi m for an even shift and k.C = pi tet - pi Ly / 2 + pi m for an odd shift (see
        TriangularPiFluxCutQuantization).
        nnn_hopping: the nematic NNN hopping of Gutzwiller.py (AddNNNHopping, the input of the same name), as there for
        the YC cylinder without a shift only; _tnnn_<nnn_hopping> in the file name when nonzero.
        plot_options: passed on to CylinderBandStructure (e.g. view_margin, cut_edge_color, cut_edge_width,
        background_alpha).
    """
    assert shift == round(shift), "the shift must be an integer"
    shift = int(shift)
    assert shift == 0 or geometry == "YC", "the shifted cylinder is implemented for YC only"
    nnn_hopping = float(nnn_hopping)
    assert nnn_hopping == 0.0 or (geometry == "YC" and shift == 0), \
        "the NNN hopping is implemented for the (non shifted) YC cylinder"
    nnn_tag = "" if nnn_hopping == 0.0 else f"_tnnn_{nnn_hopping}"
    if geometry == "XC":
        assert Ly % 2 == 0, "XC cylinder needs an even number of rows"
    cut_spacing, cut_offset = 2 * pi, 0.0
    # reciprocal vectors of the triangular lattice a_x = (1, 0), a_y = (1/2, sqrt(3)/2), the same lattice for YC and
    # XC (PiFluxSquaredEnergy); the pi flux magnetic unit cell is twice as large, its zone half of this one
    triangular_b = (2 * pi * np.array([1.0, -1.0 / sqrt(3)]), 2 * pi * np.array([0.0, 2.0 / sqrt(3)]))
    if geometry == "YC":
        k1_bz = 2 * pi * np.array([-0.5, -sqrt(3) / 2])
        k2_bz = 2 * pi * np.array([0.5, -1.0 / (2 * sqrt(3))])
        a_x, a_y = np.array([1.0, 0.0]), np.array([0.5, sqrt(3) / 2]) # Main.BuildTriangularLattice
        C = ShiftedCylinderCircumference(a_x, a_y, Ly, shift)
        cut_spacing, cut_offset = TriangularPiFluxCutQuantization(Ly, shift)
        name = YCName(Ly, shift)
    else:
        k1_bz = 2 * pi * np.array([1.0, 0.0])
        k2_bz = 2 * pi * np.array([0.0, 1./sqrt(3)])
        C = Ly * np.array([0.0, sqrt(3) / 2]) # half the XC circumference vector per row
        name = f"{geometry}{Ly}"

    E_per_mode = CylinderBandStructure(lambda kx, ky: (-1) * sqrt(PiFluxSquaredEnergy(kx, ky, nnn_hopping))[..., None],
                                       C, tet,
                                       k1_bz, k2_bz, name,
                                       f"noninteracting_band_structure_{name if shift != 0 else geometry}_Ly_{Ly}"
                                       f"_flux_{FluxFileTag(tet)}{nnn_tag}.pdf", plot=plot, cut_spacing=cut_spacing,
                                       cut_offset=cut_offset, lattice_b=triangular_b, lattice_name="triangular",
                                       **plot_options)

    if plot:
        Kx, Ky = np.meshgrid(np.linspace(-2 * pi, 2 * pi, 1000), np.linspace(-2 * pi, 2 * pi, 1000))
        E_sq = PiFluxSquaredEnergy(Kx, Ky, nnn_hopping)
        E_sq_theory = 2 * (3 + cos(2*Kx) - cos(Kx - sqrt(3)*Ky) + cos(Kx + sqrt(3)*Ky))
        E_sq_theory += 4 * nnn_hopping * (cos(2*Kx) - cos(Kx - sqrt(3)*Ky) - 2 * cos(Kx + sqrt(3)*Ky))
        E_sq_theory += 2 * nnn_hopping ** 2 * (2 + cos(2*sqrt(3)*Ky) - cos(3*Kx + sqrt(3)*Ky))
        print("diff from theory: ", np.max(np.abs(E_sq - E_sq_theory)))
        print("E_sq minimum: ", np.min(E_sq))
    return E_per_mode


def KagomePiFluxBlochEnergies(kx, ky):
    """
        Bands of the Kagome Dirac pi flux ansatz (KagomeMonopoleCondensatePiFluxModel, including the chemical potential
        that puts the Dirac points at zero energy), with shape kx.shape + (6,), sorted. Magnetic unit cell
        (a_x, 2 a_y), a_x = (2, 0), a_y = (1, sqrt(3)), orbitals 3 * (y mod 2) + sublattice.
    """
    from Gutzwiller import KagomePiFluxBondSigns, kagome_pi_flux_dirac_energy

    a_x, a_y = np.array([2.0, 0.0]), np.array([1.0, sqrt(3)])
    kagome_NN = [(0, 1, (0, 0)), (0, 2, (0, 0)), (1, 2, (0, 0)), (1, 0, (1, 0)), (2, 0, (0, 1)), (2, 1, (-1, 1))]
    kx, ky = np.asarray(kx, dtype=float), np.asarray(ky, dtype=float)
    h = np.zeros(kx.shape + (6, 6), dtype=np.complex128)
    for y in range(2):
        for u1, u2, dr in kagome_NN:
            y2 = y + dr[1]
            R = dr[0] * a_x + (y2 // 2) * 2 * a_y # magnetic unit cell displacement
            phase = np.exp(1j * (kx * R[0] + ky * R[1]))
            t = -KagomePiFluxBondSigns(u1, u2, dr, np.array([y]))[0]
            h[..., 3 * y + u1, 3 * (y2 % 2) + u2] += t * phase
            h[..., 3 * (y2 % 2) + u2, 3 * y + u1] += t * np.conj(phase)
    return np.linalg.eigvalsh(h) - kagome_pi_flux_dirac_energy


def KagomePiFluxBandStructure(Ly=4, plot=True, tet=0., shift=0, **plot_options):
    """
        Kagome Dirac pi flux ansatz on an infinite YC(2 Ly) cylinder of circumference Ly * a_y (Ly as in Gutzwiller.py)
        with flux tet (in units of pi). Plots the highest occupied band (3 of the 6 bands of the magnetic unit cell are
        occupied at half filling) and returns the energy per occupied mode, relative to the Dirac energy.
        shift: the shifted YC cylinder of circumference C = Ly a_y + shift a_x (ShiftedCylinderCircumference, tenpy's
        bc_shift). The magnetic unit cell (a_x, 2 a_y) contains a_x and the bond signs depend on y only, so for the even
        Ly C is a magnetic lattice vector for every shift and the momenta are k.C = pi tet + 2 pi m.
        tet may be a sequence of fluxes, drawn on the same plot. plot_options: passed on to CylinderBandStructure.
    """
    assert Ly % 2 == 0, "the pi flux magnetic unit cell is doubled along a_y, Ly must be even"
    assert shift == round(shift), "the shift must be an integer"
    shift = int(shift)

    # reciprocal vectors of the magnetic unit cell (a_x, 2 a_y)
    b1 = 2 * pi * np.array([0.5, -1.0 / (2 * sqrt(3))])
    b2 = 2 * pi * np.array([0.0, 1.0 / (2 * sqrt(3))])
    C = ShiftedCylinderCircumference(np.array([2.0, 0.0]), np.array([1.0, sqrt(3)]), Ly, shift)
    name = YCName(2 * Ly, shift)
    return CylinderBandStructure(lambda kx, ky: KagomePiFluxBlochEnergies(kx, ky)[..., 0:3], C, tet, b1, b2,
                                 f"Kagome {name}", f"noninteracting_band_structure_Kagome_{name}_flux_{FluxFileTag(tet)}.pdf",
                                 plot=plot, k_max=pi,
                                 # zone of the kagome unit cell (a_x, a_y), twice the magnetic one
                                 lattice_b=(pi * np.array([1.0, -1.0 / sqrt(3)]), pi * np.array([0.0, 2.0 / sqrt(3)])),
                                 lattice_name="kagome", **plot_options)


def ParamagnonSpectrum():
    kx = np.linspace(-pi, pi, 1000)
    ky = np.linspace(-pi, pi, 1000)
    Kx, Ky = np.meshgrid(kx, ky)
    delta = 0.5
    K = np.array([pi, pi])

    spectrum = lambda _kx, _ky: cos(_kx) + cos(_ky)
    eps_k = spectrum(Kx, Ky)
    eps_kpK = spectrum(Kx + K[0], Ky + K[1])
    asym_term = np.sqrt(0.25*((eps_k - eps_kpK)**2) + delta**2)
    sym_term = 0.5 * (eps_k + eps_kpK)
    Ep = sym_term + asym_term
    Em = sym_term - asym_term

    neg_energy_indicator = (Ep < 0) + (Em < 0)
    fig, ax = plt.subplots(figsize=(5, 6))
    #image = ax.imshow(neg_energy_indicator, origin="lower", extent=(np.min(Kx), np.max(Kx), np.min(Ky), np.max(Ky)),
    #                  cmap='RdBu')
    image = ax.imshow(Ep, origin="lower", extent=(np.min(Kx), np.max(Kx), np.min(Ky), np.max(Ky)),
                      cmap='RdBu')
    fig.colorbar(image, ax=ax, pad=0.02)
    plt.show()


if __name__ == "__main__":
    # ParamagnonSpectrum()
    # PiFluxBandStructure(Ly=10, plot=True, tet=0, geometry="XC")
    # PiFluxBandStructure(Ly=10, plot=True, tet=1.0, geometry="XC")

    # PiFluxBandStructure(Ly=6, plot=True, tet=1.0, geometry="YC", shift=-1)

    #PiFluxBandStructure(Ly=7, plot=True, tet=0.0, geometry="YC")
    #PiFluxBandStructure(Ly=7, plot=True, tet=1.0, geometry="YC")
    #PiFluxBandStructure(Ly=8, plot=True, tet=1.0, geometry="YC")
    #PiFluxBandStructure(Ly=6, plot=True, tet=0.0, geometry="YC")
    # PiFluxBandStructure(Ly=8, plot=True, tet=0.0, geometry="YC")
    PiFluxBandStructure(Ly=6, plot=True, tet=[0.0, 1.0], geometry="YC", background_alpha=0.8)
    #PiFluxBandStructure(Ly=9, plot=True, tet=0.0, geometry="YC")
    #PiFluxBandStructure(Ly=9, plot=True, tet=1.0, geometry="YC")

    # PiFluxBandStructure(Ly=5, plot=True, tet=1.0, geometry="YC")
    # PiFluxBandStructure(Ly=6, plot=True, tet=0.0, geometry="XC")
    # PiFluxBandStructure(Ly=6, plot=True, tet=1.0, geometry="XC")
    # PiFluxBandStructure(Ly=8, plot=True, tet=0.0, geometry="XC")
    # PiFluxBandStructure(Ly=8, plot=True, tet=1.0, geometry="XC")
    # PiFluxBandStructure(Ly=10, plot=True, tet=0.0, geometry="XC")
    # PiFluxBandStructure(Ly=10, plot=True, tet=1.0, geometry="XC")

    # PiFluxBandStructure(Ly=6, plot=True, tet=0.0, geometry="XC")
    # PiFluxBandStructure(Ly=6, plot=True, tet=1.0, geometry="XC")
    # PiFluxBandStructure(Ly=8, plot=True, tet=0.0, geometry="XC")
    # PiFluxBandStructure(Ly=8, plot=True, tet=1.0, geometry="XC")
    # PiFluxBandStructure(Ly=9, plot=True, tet=0.0, geometry="YC")
    # PiFluxBandStructure(Ly=9, plot=True, tet=1.0, geometry="YC")

    # KagomePiFluxBandStructure(Ly=5)
    # KagomePiFluxBandStructure(Ly=5, tet=1.0)

    # PiFluxBandStructure(Ly=6, plot=True, tet=0.5, geometry="XC")
    # PiFluxBandStructure(Ly=6, plot=True, tet=1.0, geometry="XC")
    # PiFluxBandStructure(Ly=6, plot=True, tet=1.5, geometry="XC")
    # Es = []
    # tets = np.linspace(0.0, 2.0, 25)
    # for tet in tets:
    #    E = PiFluxBandStructure(Ly=6, plot=False, tet=tet, geometry="XC")
    #    Es.append(E)
    # plt.plot(tets, Es, "o")
    plt.show()
    # PiFluxBandStructure(Ly=8, plot=True, tet
    # =1.0, geometry="YC")
    # PiFluxBandStructure(Ly=9, plot=True, tet=0, geometry="YC")
    # PiFluxBandStructure(Ly=9, plot=True, tet=1.0, geometry="YC")
    # PiFluxBandStructure(Ly=5, plot=True, tet=1.0)
