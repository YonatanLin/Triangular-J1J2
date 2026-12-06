"""Hopping matrices of simple mean-field ansatzes on triangular-lattice cylinders (for tests,
benchmarks and the README example)."""
import numpy as np


def yc_index(x, y, Ly):
    """MPS index of site (x, y) on a YC cylinder: column-major (TeNPy's default order)."""
    return x * Ly + y


def triangular_yc_hoppings(Lx, Ly, flux=np.pi / 2, t=1.0, twist=0.0, staggered=True):
    """Hopping matrix of a flux ansatz on an Lx x Ly YC triangular cylinder (open in x,
    periodic in y).

    Bonds of site (x, y): (x, y+1) [vertical], (x+1, y) and (x+1, y-1).
    The vertical bond of column x carries phase ``exp(i * flux * s_x)`` with ``s_x = (-1)^x``
    for ``staggered`` (else 1), so up and down triangles thread opposite fluxes +-flux.
    ``twist`` adds a phase on the y-boundary bonds (a flux through the cylinder), useful to lift
    degeneracies at the Fermi level.  Returns the L x L matrix ``H = -t sum e^{i phi} c^dag_i c_j``.
    """
    L = Lx * Ly
    H = np.zeros((L, L), dtype=np.complex128)

    def add(i, j, amp):
        H[i, j] += amp
        H[j, i] += np.conj(amp)

    for x in range(Lx):
        s = (-1) ** x if staggered else 1
        for y in range(Ly):
            i = yc_index(x, y, Ly)
            phase = flux * s + (twist if y == Ly - 1 else 0.0)
            if Ly > 2 or y < Ly - 1:
                add(i, yc_index(x, (y + 1) % Ly, Ly), -t * np.exp(1j * phase))
            if x + 1 < Lx:
                add(i, yc_index(x + 1, y, Ly), -t)
                tw = -twist if y == 0 else 0.0
                add(i, yc_index(x + 1, (y - 1) % Ly, Ly), -t * np.exp(1j * tw))
    return H


def nn_bonds(Lx, Ly):
    """Nearest-neighbour bonds (i, j) of the YC triangular cylinder."""
    bonds = set()
    for x in range(Lx):
        for y in range(Ly):
            i = yc_index(x, y, Ly)
            nbrs = [(x, (y + 1) % Ly)]
            if x + 1 < Lx:
                nbrs += [(x + 1, y), (x + 1, (y - 1) % Ly)]
            for xx, yy in nbrs:
                j = yc_index(xx, yy, Ly)
                if i != j:
                    bonds.add((min(i, j), max(i, j)))
    return sorted(bonds)
