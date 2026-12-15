import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.collections import PatchCollection
from numpy import pi
from tenpy.models.lattice import IrregularLattice


# ----------------------------------------------------------------------
# Lattices with removed sites (tenpy IrregularLattice, see Main.ParseRemovedSites)
# ----------------------------------------------------------------------
def HasRemovedSites(lat):
    """ whether lat is a tenpy IrregularLattice with removed sites: then N_sites < prod(Ls) * len(unit_cell),
        N_sites_per_ring is None, and lat2mps_idx of a removed site is IrregularLattice._REMOVED (no error) """
    return isinstance(lat, IrregularLattice) and lat.remove is not None and len(lat.remove) > 0


def LatticeSiteExists(lat, lat_idx):
    """ whether the lattice index (x, y, u) (inside the lattice) is a site of lat, i.e. not removed """
    return not HasRemovedSites(lat) or int(lat.lat2mps_idx(lat_idx)) != IrregularLattice._REMOVED


def ColumnCutBonds(lat):
    """
        The MPS sites i after which a column (x) of lat ends, for all columns but the last: cutting between i and i + 1
        cuts the cylinder between two columns. Works with removed sites. In the bond convention of tenpy
        (S[b], entanglement_entropy(bonds=[b]), chi[b]: bond b is left of site b) the cuts are the bonds i + 1.
    """
    columns = np.array([lat.mps2lat_idx(i)[0] for i in range(lat.N_sites)])
    assert np.all(np.diff(columns) >= 0), "the columns of the lattice are not contiguous in its MPS order"
    return np.flatnonzero(np.diff(columns) > 0)


def CentralColumnCutBond(lat):
    """ the tenpy bond (left of its site) between the columns Lx // 2 - 1 and Lx // 2 of the finite lattice lat """
    return int(ColumnCutBonds(lat)[lat.Ls[0] // 2 - 1]) + 1


# ----------------------------------------------------------------------
# 1) Scalar chirality of a single triangle, <S_i . (S_j x S_k)>
# ----------------------------------------------------------------------
def scalar_chirality_term(psi, i, j, k):
    """Expectation value chi = <psi| S_i . (S_j x S_k) |psi>.

    Written out,

        chi = Sx_i (Sy_j Sz_k - Sz_j Sy_k)
            + Sy_i (Sz_j Sx_k - Sx_j Sz_k)
            + Sz_i (Sx_j Sy_k - Sy_j Sx_k)

    Using Sx = (Sp + Sm)/2 and Sy = -i(Sp - Sm)/2 and expanding, every
    Sx/Sy pair combines into a single Sp/Sm pair, so chi can be written
    purely in terms of Sp, Sm, Sz:

        chi = -(i/2) [ Sm_i Sp_j Sz_k - Sm_i Sz_j Sp_k
                       - Sp_i Sm_j Sz_k + Sz_i Sm_j Sp_k
                       + Sp_i Sz_j Sm_k - Sz_i Sp_j Sm_k ]

    Each term contains exactly one Sp and one Sm (so it conserves total
    Sz), which is why this form works even if the site/MPS uses
    `conserve='Sz'` -- TeNPy does not even define Sx/Sy operators in that
    case, only Sp, Sm, Sz.

    The 6 terms are evaluated with `MPS.expectation_value_term`, which
    TeNPy can evaluate for three arbitrary (not necessarily neighboring)
    sites.

    Parameters
    ----------
    psi : tenpy.networks.mps.MPS
    i, j, k : int
        MPS site indices of the three corners of the triangle
        (any consistent cyclic order; chi changes sign under an odd
        permutation of i, j, k, as expected for a triple product).

    Returns
    -------
    chi : float
        The (real) scalar spin chirality of the triangle (i, j, k).
    """
    terms = [
        (-0.5j, 'Sm', 'Sp', 'Sz'),
        (+0.5j, 'Sm', 'Sz', 'Sp'),
        (+0.5j, 'Sp', 'Sm', 'Sz'),
        (-0.5j, 'Sz', 'Sm', 'Sp'),
        (-0.5j, 'Sp', 'Sz', 'Sm'),
        (+0.5j, 'Sz', 'Sp', 'Sm'),
    ]
    chi = 0.0
    for coeff, op_i, op_j, op_k in terms:
        chi += coeff * psi.expectation_value_term([(op_i, i), (op_j, j), (op_k, k)])
    # chi is the expectation value of a Hermitian operator -> real
    assert(abs(np.imag(chi)) < 1e-14), "imaginary part of chirality should be 0"
    return np.real(chi)

def WrapAroundCylinder(lattice, x, y):
    """
        Lattice coordinates (x, y) (scalars or arrays) wrapped into 0 <= y < Ly when y is periodic; on a helical
        cylinder (see Gutzwiller.helical_bc_shift) (x, y + Ly) is (x - bc_shift, y), which lat2mps_idx doesn't do.
    """
    if lattice.bc[1]:  # open around the cylinder: nothing to wrap
        return x, y
    Ly = lattice.Ls[1]
    shift = 0 if lattice.bc_shift is None else int(lattice.bc_shift[0])
    winding = np.floor_divide(y, Ly)
    return x - winding * shift, y - winding * Ly


# ----------------------------------------------------------------------
# 2) Enumerate the elementary 'up' and 'down' triangles of the lattice
# ----------------------------------------------------------------------
def triangular_plaquettes(lattice, u=0):
    """List all elementary triangular plaquettes of a `Triangular` lattice.

    For a `tenpy.models.lattice.Triangular` lattice (one site per unit
    cell, basis vectors a1, a2 at 60 degrees), every unit cell at lattice
    coordinate (x, y) hosts an 'up'-pointing triangle with corners

        (x, y), (x+1, y), (x, y+1)

    and a 'down'-pointing triangle with corners

        (x+1, y), (x, y+1), (x+1, y+1).

    Together these tile the lattice into the two orientations of
    elementary triangles. Plaquettes that would wrap around an *open*
    boundary are skipped; for *periodic* directions, TeNPy's
    `lat2mps_idx` takes care of the wrap-around automatically.

    Parameters
    ----------
    lattice : tenpy.models.lattice.Triangular
    u : int
        Index of the site within the unit cell (0 for `Triangular`,
        which has a single site per unit cell).

    Returns
    -------
    plaquettes : list of dict
        Each entry has keys
            'sites'       : tuple of 3 MPS site indices (i, j, k)
            'corners'     : list of 3 real-space (x, y) corner positions
            'center'      : real-space (x, y) of the triangle's centroid
            'orientation' : 'up' or 'down'
    """
    Lx, Ly = lattice.Ls
    # lattice.bc[d] is True for 'open', False for 'periodic'
    open_x, open_y = bool(lattice.bc[0]), bool(lattice.bc[1])

    def in_bounds(cx, cy):
        cx, cy = WrapAroundCylinder(lattice, cx, cy)
        if open_x and not (0 <= cx < Lx):
            return False
        if open_y and not (0 <= cy < Ly):
            return False
        return LatticeSiteExists(lattice, [cx, cy, u])

    def site_index(cx, cy):
        cx, cy = WrapAroundCylinder(lattice, cx, cy)
        return int(lattice.lat2mps_idx(np.array([cx, cy, u])))

    def site_pos(cx, cy):
        return lattice.position(np.array([cx, cy, u]))

    plaquettes = []
    for x in range(Lx):
        for y in range(Ly):
            for orientation, corner_list in (
                ('up',   [(x, y), (x + 1, y), (x, y + 1)]),
                ('down', [(x + 1, y), (x + 1, y + 1), (x, y + 1)]),
            ):
                if not all(in_bounds(cx, cy) for cx, cy in corner_list):
                    continue
                sites = tuple(site_index(cx, cy) for cx, cy in corner_list)
                corners = [site_pos(cx, cy) for cx, cy in corner_list]
                center = np.mean(corners, axis=0)
                plaquettes.append({
                    'sites': sites,
                    'corners': corners,
                    'center': center,
                    'orientation': orientation,
                })
    return plaquettes


# ----------------------------------------------------------------------
# 3) Compute chi for every plaquette
# ----------------------------------------------------------------------
def compute_chirality_map(psi, lattice, u=0):
    """Compute the scalar spin chirality for every triangular plaquette.

    Parameters
    ----------
    psi : tenpy.networks.mps.MPS
        The state (e.g. a DMRG ground state) living on `lattice`.
    lattice : tenpy.models.lattice.Triangular
    u : int
        Sublattice index within the unit cell (default 0).

    Returns
    -------
    plaquettes : list of dict
        As returned by `triangular_plaquettes`, with an additional key
        'chirality' containing chi_{ijk} = <S_i . (S_j x S_k)> for the
        three corner sites (i, j, k), taken in the order returned by
        `triangular_plaquettes` (i.e. consistent counter-clockwise
        ordering around the triangle).
    """
    plaquettes = triangular_plaquettes(lattice, u=u)
    for plaq in plaquettes:
        i, j, k = plaq['sites']
        plaq['chirality'] = scalar_chirality_term(psi, i, j, k)
    return plaquettes


# ----------------------------------------------------------------------
# 4) Plot the chirality map
# ----------------------------------------------------------------------
def plot_chirality_map(plaquettes, ax=None, cmap='RdBu_r', vmax=None,
                        show_lattice=True, lattice=None):
    """Plot the scalar spin chirality on every triangular plaquette.

    Each elementary triangle is drawn as a filled patch, colored
    according to its scalar chirality with a diverging colormap centered
    at zero -- this is the type of real-space chirality map used e.g.
    in arXiv:2601.14458 to visualize the (staggered) finite-flux pattern.

    Parameters
    ----------
    plaquettes : list of dict
        Output of `compute_chirality_map`.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is created if not given.
    cmap : str or Colormap
        Diverging colormap (default 'RdBu_r').
    vmax : float, optional
        Symmetric color scale limit; if None, set to
        max(|chi|) over all plaquettes.
    show_lattice : bool
        If True, also scatter the underlying lattice sites.
    lattice : tenpy.models.lattice.Triangular, optional
        Needed only if `show_lattice=True`, to draw the site positions.

    Returns
    -------
    ax : matplotlib.axes.Axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 6))

    chis = np.array([p['chirality'] for p in plaquettes])
    if vmax is None:
        vmax = np.max(np.abs(chis)) if len(chis) else 1.0
        if vmax == 0:
            vmax = 1.0

    patches = [Polygon(p['corners'], closed=True) for p in plaquettes]
    collection = PatchCollection(patches, cmap=cmap, edgecolor='k', linewidths=0.5)
    collection.set_array(chis)
    collection.set_clim(-vmax, vmax)
    ax.add_collection(collection)

    if show_lattice and lattice is not None:
        Lx, Ly = lattice.Ls
        pts = np.array([lattice.position(np.array([x, y, 0]))
                         for x in range(Lx) for y in range(Ly) if LatticeSiteExists(lattice, [x, y, 0])])
        ax.scatter(pts[:, 0], pts[:, 1], s=15, color='k', zorder=3)

    all_corners = np.concatenate([p['corners'] for p in plaquettes], axis=0)
    pad = 0.5
    ax.set_xlim(all_corners[:, 0].min() - pad, all_corners[:, 0].max() + pad)
    ax.set_ylim(all_corners[:, 1].min() - pad, all_corners[:, 1].max() + pad)
    ax.set_aspect('equal')
    ax.set_xlabel('x')
    ax.set_ylabel('y')

    cbar = plt.colorbar(collection, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(r'$\chi = \mathbf{S}_i \cdot (\mathbf{S}_j \times \mathbf{S}_k)$')
    return fig, ax


# ----------------------------------------------------------------------
# Convenience all-in-one wrapper
# ----------------------------------------------------------------------
def plot_scalar_spin_chirality(psi, lattice, u=0, **plot_kwargs):
    """Compute and plot the scalar spin chirality map in one call.

    Returns (plaquettes, ax).
    """
    plaquettes = compute_chirality_map(psi, lattice, u=u)
    fig, ax = plot_chirality_map(plaquettes, lattice=lattice, **plot_kwargs)
    return plaquettes, fig, ax


# ----------------------------------------------------------------------
# 5) Momentum-space spin structure factor
# ----------------------------------------------------------------------
def minimum_image_displacements(lattice, N, wrap_displacements=True):
    """Minimum-image real-space displacement r_i - r_j for every site pair.

    `lattice.position(...)` returns *unwrapped* coordinates: a site at
    lattice-vector index L-1 along a periodic direction is placed L-1
    lattice spacings away from the site at index 0, even though on the
    periodic torus they are actually nearest neighbors (1 lattice spacing
    apart, wrapping the other way). Using the raw, unwrapped positions in
    a Fourier sum would therefore assign the wrong phase to pairs that
    wrap around a periodic boundary.

    This function splits the displacement r_i - r_j into two parts:

    * **Lattice-vector part** ``(n_i - n_j) @ basis``, where (n_i, n_j)
      are the integer unit-cell coordinates returned by
      ``lattice.mps2lat_idx``.  This part is reduced modulo the lattice
      length along each *periodic* direction into (-L/2, L/2] before
      being converted to real space, giving the minimum-image wrap.
      Open directions are left unwrapped.

    * **Sublattice-offset part** ``tau_ui - tau_uj``, where tau_u =
      ``lattice.unit_cell_positions[u]`` is the fractional real-space
      offset of sublattice u within the unit cell.  For a single-site
      unit cell all tau are zero; for multi-site lattices (Kagome,
      Honeycomb, XC, …) the offsets are non-zero fractions of the basis
      vectors.  This part is *never* wrapped: the sublattice offset is
      strictly smaller than one lattice spacing and has nothing to do
      with the periodic boundary conditions.

    The total displacement is therefore::

        rdisp[i, j] = wrap(n_i - n_j) @ basis + (tau_ui - tau_uj)

    which is exactly ``position(i) - position(j)`` evaluated with the
    correct periodic images of the integer unit-cell part.

    Because the minimum image is two-fold degenerate exactly at
    separation L/2 (when L is even), reducing n_i - n_j this way is not
    perfectly antisymmetric under i <-> j at those special pairs (it
    always picks the same branch). To keep the resulting phase matrix,
    and hence the structure factor, manifestly Hermitian/real for *any*
    k, the returned displacement tensor is symmetrized; the antisymmetric
    "tie-breaking" ambiguity then only ever shows up as a slight
    (physically sensible) damping of those particular phase entries,
    rather than as a spurious imaginary part in S(k).

    Returns
    -------
    rdisp : ndarray, shape (N_sites, N_sites, 2)
        rdisp[i, j] is the minimum-image displacement r_i - r_j.
    """
    # N = lattice.N_sites
    lat_idx = np.array([lattice.mps2lat_idx(i) for i in range(N)])
    xy = lat_idx[:, :2].astype(float)  # integer unit-cell coords
    us = lat_idx[:, 2]  # sublattice indices
    tau = lattice.unit_cell_positions[us]  # (N, 2) real-space offsets

    periodic = ~np.asarray(lattice.bc)  # lattice.bc: True = open, False = periodic
    # helical (shifted) bc: (x, y + Ly) is identified with (x - bc_shift, y), so wrapping y by m Ly shifts x by m bc_shift
    y_shift = 0 if lattice.bc_shift is None else int(lattice.bc_shift[0])

    diff_xy = xy[:, None, :] - xy[None, :, :]  # (N, N, 2), n_i - n_j
    if wrap_displacements:
        for d in (1, 0): # y first, its wrap with a shift changes x
            bc_MPS = lattice.bc_MPS
            infinite = (bc_MPS == "infinite")
            infinite_axis = (infinite and d == 0)
            if periodic[d] and not infinite_axis:
                L = lattice.Ls[d]
                not_half_len = np.where(np.abs(diff_xy[..., d]) != L/2)
                unwrapped = diff_xy[..., d][not_half_len]
                wrapped = (unwrapped + L / 2) % L - L / 2  # wrap into (-L/2, L/2]
                diff_xy[..., d][not_half_len] = wrapped
                if d == 1 and y_shift != 0:
                    diff_xy[..., 0][not_half_len] += np.round((wrapped - unwrapped) / L) * y_shift

    dtau = tau[:, None, :] - tau[None, :, :]  # (N, N, 2), tau_ui - tau_uj

    # Lattice-vector part (wrapped) converted to real space, plus exact sublattice offset
    return diff_xy @ lattice.basis + dtau  # (N, N, 2)


def _phase_matrix(rdisp, k):
    """
        Hermitian phase matrix exp(i k.(r_i - r_j)).
    """
    return np.exp(1j * (rdisp @ k))


def structure_factor(C, lattice, k, ops=('Sx', 'Sy', 'Sz'), wrap_displacements=True):
    """Static spin structure factor S(k) at a single momentum k.

        S(k) = (1/N) sum_{i,j} e^{i k.(r_i - r_j)} <S_i . S_j>

    where (r_i - r_j) is the *minimum-image* displacement on the
    (possibly periodic) lattice torus -- see `minimum_image_displacements`
    for why this matters: along a periodic direction, the site at the
    far edge is actually only 1 lattice spacing away from the site at
    the near edge (wrapping around), not L-1 spacings away as the raw,
    unwrapped `lattice.position(...)` would suggest. Using unwrapped
    positions would give the wrong Fourier phase to pairs that wrap
    around a periodic boundary.

    The sum runs over *all* ordered pairs (i, j) of sites (i.e. it is
    not restricted to i <= j or to a single reference site), which is
    what makes S(k) manifestly real: writing C_ij = <S_i . S_j>, one has
    C_ji = C_ij^* (since S_i . S_j is Hermitian), so pairing each term
    e^{i k.(r_i-r_j)} C_ij with its partner e^{i k.(r_j-r_i)} C_ji = c.c.
    makes every i != j contribution manifestly real; the i = j (onsite)
    terms are real to begin with. The normalization by 1/N (number of
    sites) is the standard convention so that S(k) stays O(1) when N is
    increased while the local moment is kept fixed (instead of growing
    extensively, as the unnormalized double sum would).

    Parameters
    ----------
    C : numpy.ndarray
        The correlations in x space.
    lattice : tenpy.models.lattice.Lattice
        The (e.g. `Triangular`) lattice psi lives on.
    k : array-like, shape (2,)
        Momentum, in the same units as `lattice.reciprocal_basis`
        (i.e. as a 2-vector in the lab xy-plane, *not* in reduced
        coordinates of the reciprocal lattice vectors).
    ops : tuple of str
        The three spin operators whose dot product is correlated;
        default ``('Sx', 'Sy', 'Sz')`` gives the full SU(2) structure
        factor <S_i . S_j>. Pass e.g. ``('Sz',)`` for the longitudinal
        S^zz(k) structure factor alone.

    Returns
    -------
    Sk : float
        The (real) structure factor at momentum k.
    """
    rdisp = minimum_image_displacements(lattice, C.shape[0], wrap_displacements=wrap_displacements)
    k = np.asarray(k, dtype=float)
    N = lattice.N_sites

    phase = _phase_matrix(rdisp, k)  # shape (N, N), Hermitian
    Sk = np.einsum('ij,ij->', phase, C) / N
    # phase is Hermitian and C is Hermitian, so their entrywise product
    # summed over all i,j is real up to numerical noise; drop the
    # negligible imaginary part explicitly.
    return float(np.real(Sk))


def k_grid(lattice, n1, n2, b1, b2):
    """Regular grid of momenta spanning the lattice's reciprocal cell.

    Builds k = (m1/n1) * b1 + (m2/n2) * b2 for integers m1 in [0, n1)
    and m2 in [0, n2) (shifted to be centered on k=0 if `centered=True`),
    where b1, b2 = `lattice.reciprocal_basis`.

    Parameters
    ----------
    lattice : tenpy.models.lattice.Lattice
    n1, n2 : int
        Number of grid points along each reciprocal basis vector.
        A natural choice is n1, n2 = lattice.Ls, which gives exactly the
        momenta compatible with the (finite, periodic) simulation cell.
    centered : bool
        If True, shift the grid to lie in (roughly) [-0.5, 0.5) x b1, b2
        instead of [0, 1) x b1, b2, i.e. centered around the Gamma point.

    Returns
    -------
    ks : ndarray, shape (n1*n2, 2)
        The grid of momenta, in lab xy-coordinates.
    """
    # b1, b2 = lattice.reciprocal_basis
    #m1 = np.arange(n1)
    #m2 = np.arange(n2)
    m1 = np.linspace(-n1, n1-1, 2*n1)
    m2 = np.linspace(-n2, n2-1, 2*n2)
    #if centered:
    #    m1 = ((m1 + n1 // 2) % n1) - n1 // 2
    #    m2 = ((m2 + n2 // 2) % n2) - n2 // 2
    f1, f2 = np.meshgrid(m1 / n1, m2 / n2, indexing='ij')
    ks = f1.reshape(-1, 1) * b1 + f2.reshape(-1, 1) * b2
    return ks


def _structure_factor_reciprocal_basis(lattice):
    """Reciprocal basis for plotting/sampling the physical spin lattice.

    TeNPy's ``lattice.reciprocal_basis`` is the reciprocal basis of the
    chosen unit cell.  For XC triangular lattices,
    the implementation uses a rectangular two-site unit cell whose
    reciprocal cell is folded relative to the one-site triangular
    Brillouin zone.  The spin structure factor is an extended-zone
    quantity over the physical site positions, so sample it with the
    unfolded triangular primitive reciprocal basis.
    """
    basis = np.asarray(lattice.basis, dtype=float)
    positions = np.asarray(lattice.unit_cell_positions, dtype=float)

    if positions.shape == (2, 2):
        delta = positions[1] - positions[0]
        if np.allclose(2.0 * delta, basis[0] + basis[1]):
            short_axis = int(np.argmin(np.linalg.norm(basis, axis=1)))
            primitive = np.array([basis[short_axis], delta])
            return 2.0 * np.pi * np.linalg.inv(primitive).T

    return StructureFactorPeriodBasis(lattice)


def StructureFactorPeriodBasis(lattice, n_max=4, tol=1e-9):
    """
    Basis of the reciprocal lattice under which S(k) is periodic: the vectors G = n1 b1 + n2 b2 of the unit cell
    reciprocal lattice (b1, b2 = lattice.reciprocal_basis) with exp(i G.(tau_u - tau_v)) = 1 for all the sublattice
    positions tau_u. For a single site unit cell this is b1, b2 itself. For the Kagome lattice the sublattice offsets
    are half lattice vectors, and S(k) is only periodic under 2 b1, 2 b2 (the extended Brillouin zone of the triangular
    lattice of the sites and the hexagon centers).
    """
    b = np.asarray(lattice.reciprocal_basis, dtype=float)
    tau = np.asarray(lattice.unit_cell_positions, dtype=float)
    offsets = tau - tau[0]

    def is_period(n):
        phases = offsets @ (n @ b) / (2 * np.pi)
        return np.allclose(phases, np.round(phases), rtol=0, atol=tol)

    if is_period(np.array([1, 0])) and is_period(np.array([0, 1])):
        return b
    ns = [np.array([n1, n2]) for n1 in range(-n_max, n_max + 1) for n2 in range(-n_max, n_max + 1)
          if (n1, n2) != (0, 0) and is_period(np.array([n1, n2]))]
    # the pair of periods spanning the smallest cell is a basis of the period lattice
    best = None
    for i, n in enumerate(ns):
        for m in ns[i + 1:]:
            det = abs(n[0] * m[1] - n[1] * m[0])
            if det > 0 and (best is None or det < best[0] or
                            (det == best[0] and np.linalg.norm(n @ b) + np.linalg.norm(m @ b) < best[3])):
                best = (det, n, m, np.linalg.norm(n @ b) + np.linalg.norm(m @ b))
    if best is None:
        raise ValueError("sublattice positions aren't commensurate with the lattice, S(k) has no period lattice "
                         "(pass the spin lattice, not a fermion lattice with shifted flavor positions)")
    return np.array([best[1] @ b, best[2] @ b])


def compute_structure_factor_grid(C, lattice, n1=None, n2=None,
                                  ops=('Sx', 'Sy', 'Sz'), centered=True, wrap_displacements=True,
                                  ks=None):
    """Evaluate S(k) on a regular grid of momenta.

    Parameters
    ----------
    n1, n2 : int, optional
        Grid resolution; defaults to `lattice.Ls` (the number of unit
        cells along each lattice direction), which is the natural/native
        momentum resolution for a lattice of that size.
    centered : bool
        See `k_grid`.

    Returns
    -------
    ks : ndarray, shape (n1*n2, 2)
        The momenta (lab xy-coordinates).
    Sk : ndarray, shape (n1*n2,)
        S(k) evaluated at each momentum in `ks`.
    """

    if ks is None:
        # b1, b2 = _structure_factor_reciprocal_basis(lattice)
        b1, b2 = lattice.reciprocal_basis
        if n1 is None or n2 is None:
            n1, n2 = lattice.Ls
        ks = k_grid(lattice, n1, n2, b1, b2)

    # Precompute C and the minimum-image displacements once and reuse
    # across all k (much cheaper than calling `structure_factor`
    # independently for every k, which would recompute the same
    # correlation_function calls n1*n2 times).
    rdisp = minimum_image_displacements(lattice, C.shape[0], wrap_displacements=wrap_displacements)
    N = lattice.N_sites

    Sk = np.empty(len(ks))
    for m, k in enumerate(ks):
        phase = _phase_matrix(rdisp, k)
        Sk[m] = np.real(np.einsum('ij,ij->', phase, C)) / N
    return ks, Sk


# ----------------------------------------------------------------------
# 6) Plot the structure factor as a 2D image
# ----------------------------------------------------------------------
def _tile_kpoints(ks, Sk, lattice, n_tiles):
    """Tile (ks, Sk) periodically over n_tiles BZ images in each direction.

    Returns (ks_tiled, Sk_tiled, central_slice) where central_slice is
    the index slice that selects the original (un-shifted) points from
    the tiled arrays.
    """
    # b1, b2 = lattice.reciprocal_basis
    b1, b2 = _structure_factor_reciprocal_basis(lattice)
    ns = range(-n_tiles, n_tiles + 1)
    shifts = [n1 * b1 + n2 * b2 for n1 in ns for n2 in ns]
    # Find which shift is (0,0) so we can identify the central tile
    zero_idx = next(i for i, s in enumerate(shifts) if np.allclose(s, 0))
    ks_tiled = np.concatenate([ks + s for s in shifts])
    Sk_tiled = np.tile(Sk, len(shifts))
    Nk = len(ks)
    central_slice = slice(zero_idx * Nk, (zero_idx + 1) * Nk)
    return ks_tiled, Sk_tiled, central_slice


def _largest_covered_square(ks_tiled, drawn, n_samples=200, n_bisections=30):
    """
    Half width of the largest square (-k, k)^2 covered by the Voronoi cells of the points ks_tiled[drawn]: a point is
    covered iff its nearest point of ks_tiled is drawn. The drawn tiles cover a convex region around the origin, so
    the coverage is monotonic in k and is found by bisection on a grid of n_samples^2 points of the square.
    """
    from scipy.spatial import cKDTree

    tree = cKDTree(ks_tiled)
    is_drawn = np.zeros(len(ks_tiled), dtype=bool)
    is_drawn[drawn] = True
    grid = np.stack(np.meshgrid(np.linspace(-1, 1, n_samples), np.linspace(-1, 1, n_samples)), axis=-1).reshape(-1, 2)

    def covered(k_half):
        return is_drawn[tree.query(k_half * grid)[1]].all()

    k_low, k_high = 0.0, np.abs(ks_tiled[drawn]).max()
    for _ in range(n_bisections):
        k_mid = 0.5 * (k_low + k_high)
        k_low, k_high = (k_mid, k_high) if covered(k_mid) else (k_low, k_mid)
    return k_low


def plot_structure_factor(ks, Sk, lat, ax=None, cmap='RdBu',
                          mode='interpolate', n_interp=300,
                          show_kpoints=True, n_tiles=1,
                          edge_color='none', n_repeat=0):
    """Plot S(k) as a 2D image in the lab-frame (kx, ky) plane.

    Because the reciprocal lattice vectors b1, b2 of a general lattice
    are not orthogonal (e.g. they are at 120 degrees for the triangular
    lattice), the native k-point grid is *not* a rectangular grid in
    (kx, ky) space -- ``imshow`` or ``pcolormesh`` on a reshaped array
    would place pixels at the wrong positions.

    Two rendering modes are available via the `mode` argument:

    ``'interpolate'`` (default)
        Tiles the data periodically using S(k+G)=S(k), then
        interpolates onto a fine rectangular (kx, ky) pixel grid with
        ``scipy.interpolate.griddata``.  Gives a smooth image; works
        best when the native k-grid is dense enough that interpolation
        does not introduce visible artefacts.

    ``'voronoi'``
        Draws the exact Voronoi cell of each k-point, filled with its
        S(k) value.  No interpolation is performed: every pixel in a
        cell has exactly the value of its k-point.  This is the honest,
        data-faithful view -- for a coarse grid it clearly shows the
        native resolution, and for a fine grid it converges to the same
        image as ``'interpolate'``.

        The Voronoi tessellation is computed on the tiled point set so
        that boundary cells are correctly bounded by the neighbouring BZ
        images, giving proper hexagonal (or other lattice-appropriate)
        cells for all k-points including those near the BZ edge.

    Parameters
    ----------
    ks : ndarray, shape (M, 2)
        k-point coordinates in the lab xy-plane, as returned by
        ``compute_structure_factor_grid``.
    Sk : ndarray, shape (M,)
        Structure factor values at each k-point.
    lat : tenpy.models.lattice.Lattice
        The lattice; its ``reciprocal_basis`` is used to build the
        tiling vectors G = n1*b1 + n2*b2 for the BZ repetition.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a new figure is created if not given.
    cmap : str or Colormap
        Colormap for the S(k) image (default ``'inferno'``).
    mode : {'interpolate', 'voronoi'}
        Rendering mode (default ``'interpolate'``).
    n_interp : int
        Number of pixels along each axis of the rectangular
        interpolation grid; only used when ``mode='interpolate'``
        (default 300).
    show_kpoints : bool
        If True, overlay small white dots at the native k-point
        positions (default True).
    n_tiles : int
        How many BZ images to tile in each direction, i.e. the tiling
        covers offsets n1*b1 + n2*b2 for n1,n2 in [-n_tiles, n_tiles]
        (default 1, meaning the 8 nearest BZ images are added).
        Increase to 2 for very small/sparse grids.
    edge_color : color or 'none'
        Edge color of the Voronoi cells; only used when
        ``mode='voronoi'`` (default ``'none'``, i.e. no edges).
        Pass e.g. ``'white'`` or ``'0.3'`` to draw cell boundaries.
    n_repeat : int
        Number of periods of S(k) drawn on each side of the central one,
        i.e. the (2*n_repeat+1)^2 tiles n1*b1 + n2*b2 with |n1|, |n2| <=
        n_repeat are drawn, with b1, b2 the periods of S(k) (default 0,
        only the central tile within (-2pi, 2pi)^2).

    Returns
    -------
    ax : matplotlib.axes.Axes
    artist : QuadMesh or PatchCollection
        The artist added to the axes (useful for further clim / colorbar
        adjustments).
    """
    from matplotlib.patches import Polygon as MplPolygon
    from matplotlib.collections import PatchCollection

    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))

    n_tiles = max(n_tiles, n_repeat + 1)  # the drawn tiles need neighbouring images to bound their Voronoi cells
    ks_tiled, Sk_tiled, _ = _tile_kpoints(ks, Sk, lat, n_tiles)
    # indices of the points of the drawn tiles; _tile_kpoints orders the tiles by n1, then n2
    Nk, n_side = len(ks), 2 * n_tiles + 1
    drawn = np.concatenate([np.arange(t * Nk, (t + 1) * Nk) for t in range(n_side ** 2)
                            if max(abs(t // n_side - n_tiles), abs(t % n_side - n_tiles)) <= n_repeat])

    if mode == 'interpolate':
        from scipy.interpolate import griddata
        kx = np.linspace(ks_tiled[:, 0].min(), ks_tiled[:, 0].max(), n_interp)
        ky = np.linspace(ks_tiled[:, 1].min(), ks_tiled[:, 1].max(), n_interp)
        KX, KY = np.meshgrid(kx, ky)
        SK_img = griddata(ks_tiled, Sk_tiled, (KX, KY), method='linear')
        # pixels outside the convex hull of the tiled data are NaN -> transparent
        cmap_obj = plt.get_cmap(cmap).copy()
        cmap_obj.set_bad(alpha=0.0)
        artist = ax.pcolormesh(KX, KY, SK_img, cmap=cmap_obj, shading='auto')

    elif mode == 'voronoi':
        from scipy.spatial import Voronoi

        vor = Voronoi(ks_tiled)

        patches = []
        values = []
        for pt_idx in drawn:
            region_idx = vor.point_region[pt_idx]
            region = vor.regions[region_idx]
            if -1 in region or len(region) == 0:
                # Should not happen with tiled data, but skip if it does
                continue
            verts = vor.vertices[region]
            patches.append(MplPolygon(verts, closed=True))
            values.append(Sk_tiled[pt_idx])

        artist = PatchCollection(patches, cmap=cmap,
                                 edgecolor=edge_color, linewidths=0.5)
        artist.set_array(np.array(values))
        ax.add_collection(artist)
        # Let the collection set its own limits
        ax.autoscale_view()

    else:
        raise ValueError(f"mode must be 'interpolate' or 'voronoi', got {mode!r}")

    if show_kpoints:
        shown = drawn if n_repeat > 0 else slice(None)  # all the images by default, beyond the axes limits
        ax.scatter(ks_tiled[shown, 0], ks_tiled[shown, 1],
                   color='white', s=12, linewidths=0,
                   alpha=0.5, zorder=3)

    ax.set_aspect('equal')
    ax.set_xlabel(r'$k_x$')
    ax.set_ylabel(r'$k_y$')
    if n_repeat == 0:
        ax.set_xlim((-2 * pi, 2 * pi))
        ax.set_ylim((-2 * pi, 2 * pi))
    else:
        # the largest centered square covered by the drawn tiles, so that the plot fills the axes; S(k) is periodic,
        # so the tiles cut at its edges lose nothing
        k_half = _largest_covered_square(ks_tiled, drawn)
        ax.set_xlim((-k_half, k_half))
        ax.set_ylim((-k_half, k_half))
    plt.colorbar(artist, ax=ax, label=r'$S(\mathbf{k})$')

    return ax, artist


def getShortestDistanceOnLatticeAxis(ax_coor_site1, ax_coor_site2, ax_bc, ax_L, finite_axis):
    coor_diff = ax_coor_site1 - ax_coor_site2
    coor_dist = abs(coor_diff)
    if ax_bc == "periodic" and finite_axis:
        assert (coor_dist < ax_L)
        dist_orig = coor_dist
        dist_opposite = ax_L - coor_dist
        if dist_orig <= dist_opposite:
            return coor_diff
        else:
            return (-1) * np.sign(coor_diff) * dist_opposite
    return coor_diff


def StructureFactorPairPhases(coor_i, coor_j, bc_MPS, bcs, Ls, basis_vectors, unit_cell_pos, Kx, Ky):
    finite = (bc_MPS != "infinite")
    coor_diff_x = getShortestDistanceOnLatticeAxis(coor_i[0], coor_j[0], bcs[0], Ls[0], finite)
    coor_diff_y = getShortestDistanceOnLatticeAxis(coor_i[1], coor_j[1], bcs[1], Ls[1], True)

    coor_diff = np.array([coor_diff_x, coor_diff_y])
    r_ij = np.dot(coor_diff, basis_vectors) + (unit_cell_pos[coor_i[-1], :] - unit_cell_pos[coor_j[-1], :])

    phases = np.exp(-1j * (Kx * r_ij[0] + Ky * r_ij[1]))
    return phases


def ComputeMomentumSpaceStructureFactor(corr_x, lat, assert_realness=True,
                                        transform_expectation_value=False, Kx=None, Ky=None,
                                        new_implementation=True, n1=None, n2=None):
    # n1, n2: k-grid resolution along the two reciprocal basis vectors (new implementation only);
    # default lat.Ls. For an infinite cylinder with a one-column unit cell (Ls[0] = 1) the default
    # grid only contains kx = 0, -2pi, so pass e.g. n1 = 4 to sample kx = pi.
    if new_implementation:
        ks = None
        if Kx is not None:
            assert(Ky is not None)
            ks = np.array([[Kx, Ky]])
        return compute_structure_factor_grid(corr_x, lat, n1=n1, n2=n2, wrap_displacements=True,
                                             ks=ks)
    print("Warning: using legacy implementation in ComputeMomentumSpaceStructureFactor")
    if transform_expectation_value:
        assert (corr_x.ndim == 1)
    elif lat.bc_MPS != "infinite":
        assert (lat.N_sites == corr_x.shape[0] and lat.N_sites == corr_x.shape[1])

    corr_x_shape = corr_x.shape
    Ls = lat.Ls
    if Kx is None:
        assert (Ky is None), "need to specify momentum along both axes"
        kx = np.linspace(-2 * np.pi, 2 * np.pi, 100)
        ky = np.linspace(-2 * np.pi, 2 * np.pi, 100)
        Kx, Ky = np.meshgrid(kx, ky)
    bcs = lat.boundary_conditions
    corr_k = np.zeros(Kx.shape, dtype=complex)
    bc_MPS = lat.bc_MPS
    unit_cell_pos = lat.unit_cell_positions
    basis_vectors = np.asarray(lat.basis, dtype=float)

    for i in range(corr_x_shape[0]):
        coor_i = lat.mps2lat_idx(i)
        if transform_expectation_value:
            coor_center = [(Ls[0] - 1) / 2., (Ls[1] - 1) / 2., len(unit_cell_pos) // 2]
            phases = StructureFactorPairPhases(coor_i, coor_center, bc_MPS, bcs, Ls, basis_vectors,
                                               unit_cell_pos, Kx, Ky)
            corr_k += corr_x[i] * phases
        else:
            for j in range(corr_x_shape[1]):
                coor_j = lat.mps2lat_idx(j)
                phases = StructureFactorPairPhases(coor_i, coor_j, bc_MPS, bcs, Ls, basis_vectors,
                                                   unit_cell_pos, Kx, Ky)
                corr_k += corr_x[i, j] * phases

    corr_k = corr_k / lat.N_sites
    if assert_realness:
        assert (np.max(np.abs(np.imag(corr_k))) < 1e-13)

    return Kx, Ky, corr_k


def _spin_dot_component_terms(site1, site2):
    return [
        (0.5, [("Sp", site1), ("Sm", site2)]),
        (0.5, [("Sm", site1), ("Sp", site2)]),
        (1.0, [("Sz", site1), ("Sz", site2)]),
    ]


def _site_array_for_correlations(psi, lat, sites, inf_mps_unitcell_fac):
    if sites is not None:
        return np.asarray(sites, dtype=int)
    if psi.bc == "infinite":
        return np.arange(0, inf_mps_unitcell_fac * psi.L)
    return np.arange(0, lat.N_sites)


def _nearest_neighbor_dimer_bonds_by_site(psi, lat, sites, pair_key="nearest_neighbors"):
    bonds_by_site = {int(site): [] for site in sites}
    base_bonds = []
    for u1, u2, dx in lat.pairs[pair_key]:
        mps_sites_1, mps_sites_2, _, _ = lat.possible_couplings(u1, u2, dx)
        for site1, site2 in zip(mps_sites_1, mps_sites_2):
            site1 = int(site1)
            site2 = int(site2)
            base_bonds.append((site1, site2))

    if psi.bc == "infinite":
        min_requested_site = min(bonds_by_site)
        max_requested_site = max(bonds_by_site)
        min_base_site = min(min(bond) for bond in base_bonds)
        max_base_site = max(max(bond) for bond in base_bonds)
        min_shift = (min_requested_site - max_base_site) // psi.L - 1
        max_shift = (max_requested_site - min_base_site) // psi.L + 2
        shifts = [shift * psi.L for shift in range(min_shift, max_shift)]
    else:
        shifts = [0]

    for shift in shifts:
        for site1, site2 in base_bonds:
            shifted_bond = (site1 + shift, site2 + shift)
            if shifted_bond[0] in bonds_by_site:
                bonds_by_site[shifted_bond[0]].append(shifted_bond)
            if shifted_bond[1] in bonds_by_site:
                bonds_by_site[shifted_bond[1]].append(shifted_bond)
    return bonds_by_site


def CalculateDimerDimerCorrelations(psi, lat, sites1=None, sites2=None, inf_mps_unitcell_fac=3,
                                    pair_key="nearest_neighbors"):
    """
    Calculate <D_i D_j>, where D_i = sum_{k nearest neighbor of i} S_i . S_k.

    The result is not connected, matching CalculateSpinSpinCorrelations.
    """
    sites1 = _site_array_for_correlations(psi, lat, sites1, inf_mps_unitcell_fac)
    sites2 = _site_array_for_correlations(psi, lat, sites2, inf_mps_unitcell_fac)
    if len(sites1) == 0 or len(sites2) == 0:
        return np.zeros((len(sites1), len(sites2)), dtype=float)

    min_requested_site = min(np.min(sites1), np.min(sites2))
    max_requested_site = max(np.max(sites1), np.max(sites2))
    if psi.bc != "infinite" and (min_requested_site < 0 or max_requested_site >= lat.N_sites):
        raise ValueError("lat.N_sites must cover all requested correlation sites")

    sites = np.unique(np.concatenate([sites1, sites2]))
    bonds_by_site = _nearest_neighbor_dimer_bonds_by_site(psi, lat, sites, pair_key)
    dimer_corr = np.zeros((len(sites1), len(sites2)), dtype=complex)
    # with the same sites on both axes, only i <= j is computed: D_i is Hermitian, so <D_j D_i> = conj(<D_i D_j>)
    # (not <D_i D_j>: D_i and D_j do not commute when they share a site, so this differs for complex states)
    same_sites = np.array_equal(sites1, sites2)
    for ind1, site1 in enumerate(sites1):
        for ind2, site2 in enumerate(sites2):
            if same_sites and ind2 < ind1:
                continue
            corr = 0.0
            print(f"Calculating avg. dimer corr. for (i,j)={(ind1, ind2)}")
            for bond1 in bonds_by_site[int(site1)]:
                for strength1, term1 in _spin_dot_component_terms(*bond1):
                    for bond2 in bonds_by_site[int(site2)]:
                        for strength2, term2 in _spin_dot_component_terms(*bond2):
                            corr += strength1 * strength2 * (psi.expectation_value_term(term1 + term2))
            dimer_corr[ind1, ind2] = corr
            if same_sites and ind2 != ind1:
                dimer_corr[ind2, ind1] = np.conj(corr)

    if np.max(np.abs(np.imag(dimer_corr))) < 1e-13:
        return np.real(dimer_corr)
    return dimer_corr


SPIN_CORRELATION_COMPONENTS = ("total", "transverse", "xx", "longitudinal")
def CalculateSpinSpinCorrelations(psi, sites1=None, sites2=None, inf_mps_unitcell_fac=3, transverse_correlations=False,
                                  component=None):
    """
    Spin-spin correlation matrix <S_i . S_j> or one of its components.

    component (default "total", or "transverse" if transverse_correlations=True):
        "total":        <S_i.S_j> = 0.5(<S+S-> + <S-S+>) + <SzSz>
        "transverse":   0.5(<S+S-> + <S-S+>) = <SxSx> + <SySy>
        "xx":           0.25(<S+S-> + <S-S+>) = <SxSx>; equals <SySy> when U(1) (Sz conservation) is a symmetry
        "longitudinal": <SzSz>
    """
    if component is None:
        component = "transverse" if transverse_correlations else "total"
    assert component in SPIN_CORRELATION_COMPONENTS, f"component must be one of {SPIN_CORRELATION_COMPONENTS}"

    if psi.bc == "infinite" and sites1 is None and sites2 is None:
        L = psi.L
        sites1 = np.arange(0, inf_mps_unitcell_fac*L)
        sites2 = np.arange(0, inf_mps_unitcell_fac*L)

    if component == "longitudinal":
        return psi.correlation_function("Sz", "Sz", sites1=sites1, sites2=sites2)

    pm_corr = psi.correlation_function("Sp", "Sm", sites1=sites1, sites2=sites2)
    mp_corr = psi.correlation_function("Sm", "Sp", sites1=sites1, sites2=sites2)
    spin_corr_transverse = 0.5 * (pm_corr + mp_corr)
    if component == "transverse":
        return spin_corr_transverse
    if component == "xx":
        return 0.5 * spin_corr_transverse
    zz_corr = psi.correlation_function("Sz", "Sz", sites1=sites1, sites2=sites2)
    spin_corr = spin_corr_transverse + zz_corr
    return spin_corr


def CalculateSpinSpinCorrelationComponents(psi, lat, sites1=None, sites2=None):
    """Dict with the "total", "transverse", "xx" and "longitudinal" correlation matrices, computing each
    expectation value once.

    For an infinite MPS the default sites are the first lat.N_sites MPS sites, i.e. the lattice the structure
    factor is later evaluated on; for a finite MPS all sites are used. For an infinite MPS on whole unit cells the
    default sites use the unit cell translation invariance (CalculateInfiniteMPSSpinCorrelationComponents, same
    result); pass sites1 = sites2 = np.arange(lat.N_sites) for the brute force calculation of all pairs."""
    if psi.bc == "infinite" and sites1 is None and sites2 is None:
        if lat.N_sites % psi.L == 0:
            return CalculateInfiniteMPSSpinCorrelationComponents(psi, lat.N_sites)
        sites1 = sites2 = np.arange(0, lat.N_sites)
    pm_corr = psi.correlation_function("Sp", "Sm", sites1=sites1, sites2=sites2)
    mp_corr = psi.correlation_function("Sm", "Sp", sites1=sites1, sites2=sites2)
    zz_corr = psi.correlation_function("Sz", "Sz", sites1=sites1, sites2=sites2)
    transverse = 0.5 * (pm_corr + mp_corr)
    return {"total": transverse + zz_corr, "transverse": transverse, "xx": 0.5 * transverse,
            "longitudinal": zz_corr}


def _UnitCellTranslatedMatrix(block, L):
    """
    The n_sites x n_sites matrix C of a two-site correlation symmetric in its sites, C[a, b] = C[b, a] (such as
    <Sz_a Sz_b> or 1/2 <Sp_a Sm_b + Sm_a Sp_b>), of an iMPS of unit cell L, from its block = C[:L, :] (the sites of
    the first unit cell with all n_sites sites) by the translation invariance of the iMPS by its unit cell,
    C[a + nL, b + nL] = C[a, b]: C[a, b] = block[a % L, b - (a // L) L] if a // L <= b // L, else C[b, a].
    """
    n_sites = block.shape[1]
    a = np.arange(n_sites)[:, None]
    b = np.arange(n_sites)[None, :]
    upper = (a // L) <= (b // L)
    first, second = np.where(upper, a, b), np.where(upper, b, a)
    return block[first % L, second - (first // L) * L]


def CalculateInfiniteMPSSpinCorrelationComponents(psi, n_sites):
    """
    CalculateSpinSpinCorrelationComponents of the infinite MPS psi on its first n_sites sites (a multiple of psi.L),
    using that psi is invariant under translation by its unit cell (exact, no further symmetry assumed): only the
    correlations of the psi.L sites of the first unit cell with all n_sites sites are calculated, psi.L instead of
    n_sites sweeps per operator. Also <Sm_i Sp_j> = conj(<Sp_i Sm_j>) for i != j (Hermitian conjugation), so the
    transverse correlations need only <Sp_i Sm_j> (and <Sm_i Sp_i> on site, from the first unit cell).
    """
    assert psi.bc == "infinite", "for an infinite MPS only"
    L = psi.L
    assert n_sites % L == 0, f"{n_sites} sites are not whole unit cells of the iMPS ({L} sites)"
    cell, sites = np.arange(L), np.arange(n_sites)
    pm = psi.correlation_function("Sp", "Sm", sites1=cell, sites2=sites)
    zz = psi.correlation_function("Sz", "Sz", sites1=cell, sites2=sites)
    mp_onsite = np.diag(psi.correlation_function("Sm", "Sp", sites1=cell, sites2=cell))
    transverse = np.real(pm).copy()  # 1/2 (<Sp_i Sm_j> + <Sm_i Sp_j>) = Re<Sp_i Sm_j> for i != j
    transverse[cell, cell] = np.real(0.5 * (pm[cell, cell] + mp_onsite))
    transverse = _UnitCellTranslatedMatrix(transverse, L)
    zz_corr = _UnitCellTranslatedMatrix(zz, L)
    return {"total": transverse + zz_corr, "transverse": transverse, "xx": 0.5 * transverse,
            "longitudinal": zz_corr}


# ----------------------------------------------------------------------
# Local (per site) energies
# ----------------------------------------------------------------------
def SiteEnergies(psi, model, cache=None):
    """
    The energy E_i of each MPS site i of psi w.r.t. model: its onsite terms, and half of each two-site coupling term
    on it, E_i = sum_j 1/2 <h_ij> (the bulk energy per site, independent of which bonds are attributed to which site
    in a translation invariant bulk). For a finite psi sum_i E_i = <H>; for an infinite psi the coupling terms leaving
    the unit cell are folded back into it (by translation invariance), so mean_i E_i is the energy per site.

    The coupling terms op1_i op2_j are evaluated grouped by (i, op1, op2), with one correlation_function call from i
    to the farthest j. cache, a dict {(i, op1, op2, j): <op1_i op2_j>}, is filled and reused, e.g. between models of
    different coupling strengths on the same lattice. Only two-site terms without operator strings (spins).
    """
    from tenpy.networks.terms import CouplingTerms

    L = psi.L
    cache = {} if cache is None else cache
    E = np.zeros(L)
    for i, terms_i in enumerate(model.all_onsite_terms().onsite_terms):
        for op, strength in terms_i.items():
            if strength != 0:
                E[i] += np.real(strength * psi.expectation_value(op, [i])[0])

    coupling_terms = model.all_coupling_terms()
    assert type(coupling_terms) is CouplingTerms, f"only two-site couplings, got {type(coupling_terms).__name__}"
    for i, terms_i in coupling_terms.coupling_terms.items():
        i = int(i)
        for (op1, op_str), terms_ij in terms_i.items():
            assert op_str == "Id", f"coupling {op1}_{i} with operator string {op_str} (fermions?) is not supported"
            by_op2 = {}  # op2: [(j, strength)]
            for j, terms_j in terms_ij.items():
                for op2, strength in terms_j.items():
                    by_op2.setdefault(op2, []).append((int(j), strength))
            for op2, j_strengths in by_op2.items():
                missing = sorted({j for j, _ in j_strengths if (i, op1, op2, j) not in cache})
                if missing:
                    values = psi.correlation_function(op1, op2, sites1=[i], sites2=missing)[0]
                    cache.update({(i, op1, op2, j): value for j, value in zip(missing, values)})
                for j, strength in j_strengths:
                    half_bond = 0.5 * np.real(strength * cache[(i, op1, op2, j)])
                    E[i % L] += half_bond
                    E[j % L] += half_bond
    return E


def BulkSites(lat):
    """
    The MPS indices of the bulk sites of lat: for a finite MPS the central column(s), those with
    |x - (Lx - 1) / 2| < 1, i.e. the two central columns for even Lx (averaging out the even / odd in x alternation
    induced by the open edges) and the central one for odd Lx; for an infinite MPS all the sites of the unit cell.
    """
    if lat.bc_MPS == "infinite":
        return np.arange(lat.N_sites)
    Lx = lat.Ls[0]
    columns = np.array([lat.mps2lat_idx(i)[0] for i in range(lat.N_sites)])
    return np.flatnonzero(np.abs(columns - (Lx - 1) / 2) < 1)


def BulkEnergyPerSite(site_energies, lat):
    """The mean of site_energies (SiteEnergies) over the BulkSites of lat."""
    assert len(site_energies) == lat.N_sites, f"{len(site_energies)} site energies != {lat.N_sites} lattice sites"
    return np.mean(np.asarray(site_energies)[BulkSites(lat)])


def _site_positions(lattice, n_sites):
    return np.array([lattice.position(lattice.mps2lat_idx(i)) for i in range(n_sites)])


def _reference_site_index(lattice, n_sites):
    """MPS index of the site closest to the geometric center of the first n_sites sites."""
    positions = _site_positions(lattice, n_sites)
    return int(np.argmin(np.linalg.norm(positions - positions.mean(axis=0), axis=1)))


def SpinComponentsOutput(psi, lattice, special_bz_points, i0=None, save_full_grid=True, n1=None, n2=None):
    """
    The transverse (<SxSx> = 1/4(<S+S-> + <S-S+>), using U(1) symmetry) and longitudinal (<SzSz>) spin
    correlations of psi, and their structure factors, as in Fig. 7 of Gallegos et al., PRL 134, 196702 (2025).
    Used both by the DMRG run (Main.py) and by the post-process (PostProcess.py); save with SaveSpinComponentsOutput.

    Returns a dict:
      corr:           {"total", "xx", "longitudinal"}: real-space <S_i.S_j>, <SxSx>, <SzSz> matrices
      point_names, special_points:  names of special_bz_points and array (n_points, 5): kx ky S_total S_xx S_zz
      ks, S_xx, S_zz: full-grid structure factors (only if save_full_grid; n1, n2 are the grid resolution)
      reference_site, vs_distance:  site i0 (default: closest to the lattice center) and array (n_sites, 5):
                      site, distance from i0, <S_i0.S_j>, <SxSx>, <SzSz>, sorted by distance
    """
    corrs = CalculateSpinSpinCorrelationComponents(psi, lattice)
    return SpinComponentsOutputFromCorrelations(corrs, lattice, special_bz_points, i0=i0,
                                                save_full_grid=save_full_grid, n1=n1, n2=n2)


def SpinComponentsOutputFromCorrelations(corrs, lattice, special_bz_points, i0=None, save_full_grid=True, n1=None,
                                         n2=None):
    """
    SpinComponentsOutput from the correlation matrices corrs (in the format of CalculateSpinSpinCorrelationComponents,
    the "total", "xx" and "longitudinal" ones are used) instead of an MPS, e.g. those of the SU(2) DMRG (SU2DMRG).
    """
    components = ("total", "xx", "longitudinal")
    corrs = {name: np.real_if_close(corrs[name], tol=1e6) for name in components}

    point_names = list(special_bz_points.keys())
    special_points = np.zeros((len(point_names), 5))
    for ind_point, point_name in enumerate(point_names):
        k = special_bz_points[point_name]
        sf = [structure_factor(corrs[name], lattice, k) for name in components]
        special_points[ind_point] = [k[0], k[1], *sf]
    output = {"corr": corrs, "point_names": point_names, "special_points": special_points}

    if save_full_grid:
        for name, key in (("xx", "S_xx"), ("longitudinal", "S_zz")):
            ks, output[key] = ComputeMomentumSpaceStructureFactor(corrs[name], lattice, n1=n1, n2=n2)
        output["ks"] = ks

    n_sites = corrs["total"].shape[0]
    ref = _reference_site_index(lattice, n_sites) if i0 is None else i0
    positions = _site_positions(lattice, n_sites)
    distances = np.linalg.norm(positions - positions[ref], axis=1)
    order = np.argsort(distances, kind="stable")
    output["reference_site"] = ref
    output["vs_distance"] = np.column_stack([order, distances[order], corrs["total"][ref, order],
                                             corrs["xx"][ref, order], corrs["longitudinal"][ref, order]])
    return output


def SaveSpinComponentsOutput(results_dir, output):
    """Save the SpinComponentsOutput of a run in results_dir."""
    from pathlib import Path
    results_dir = Path(results_dir)
    np.savetxt(results_dir / "spin_corr_xx_x.csv", output["corr"]["xx"])
    np.savetxt(results_dir / "spin_corr_zz_x.csv", output["corr"]["longitudinal"])
    np.savetxt(results_dir / "spin_components_structure_factor.csv", output["special_points"],
               header="kx ky S_total S_xx S_zz; point_names=" + ",".join(output["point_names"]))
    if "ks" in output:
        for key, fname in (("S_xx", "ks_xx.csv"), ("S_zz", "ks_zz.csv")):
            np.savetxt(results_dir / fname, np.column_stack([output["ks"], output[key]]), header="kx ky S(k)")
    np.savetxt(results_dir / "spin_components_vs_distance.csv", output["vs_distance"],
               header=f"reference_site={output['reference_site']}; columns: site distance S_total S_xx S_zz")


def testConeStateChirality():
    import numpy as np
    import matplotlib.pyplot as plt
    from tenpy.networks.site import SpinHalfSite
    from tenpy.networks.mps import MPS
    from tenpy.models.lattice import Triangular

    # --- set up a triangular lattice ---------------------------------
    site = SpinHalfSite(conserve=None)
    Lx, Ly = 6, 3
    # finite in x, periodic in y (a typical DMRG "cylinder")
    lattice = Triangular(Lx, Ly, site, bc=['open', 'periodic'], bc_MPS='finite')

    # --- build (or load) a state --------------------------------------
    # Here: a "magnetized cone" state -- three-sublattice 120deg order in
    # the xy-plane, canted out of plane by `theta`. This is the kind of
    # non-coplanar, finite-chirality state studied in arXiv:2601.14458.
    # In practice, replace this block with a DMRG ground state, e.g.
    #
    #   from tenpy.algorithms import dmrg
    #   from tenpy.models.spins import SpinModel
    #   model = SpinModel({'lattice': lattice, 'Jx': 1, 'Jy': 1, 'Jz': 1, ...})
    #   psi = MPS.from_lattice_product_state(lattice, [[...]])
    #   dmrg.run(psi, model, {...})
    theta = np.pi / 4  # canting angle from the z axis

    def spinor(theta, phi):
        return np.array([np.cos(theta / 2),
                         np.sin(theta / 2) * np.exp(1j * phi)], dtype=complex)

    states = []
    for i in range(lattice.N_sites):
        x, y, u = lattice.mps2lat_idx(i)
        sublattice = (x - y) % 3  # 3-sublattice 120deg pattern
        phi = 2 * np.pi * sublattice / 3
        states.append(spinor(theta, phi))

    psi = MPS.from_product_state([site] * lattice.N_sites, states,
                                 bc='finite', dtype=complex)

    # --- compute & plot -------------------------------------------------
    plaquettes, fig, ax = plot_scalar_spin_chirality(psi, lattice)
    ax.set_title(r"Scalar spin chirality $\chi_{ijk}=\mathbf{S}_i\cdot(\mathbf{S}_j\times\mathbf{S}_k)$")
    plt.tight_layout()
    plt.savefig("scalar_spin_chirality.png", dpi=150)
    plt.show()
