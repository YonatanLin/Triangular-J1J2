import numpy as np
import pytest

# svd_min must stay >~ 1e-7: TeMFpy classifies modes by eigenvalue > svd_min**2, and 1e-16 noise
# eigenvalues otherwise break its left/right entangled-mode count (see NOTES.md)
EXACT = {"chi_max": 10 ** 6, "svd_min": 1e-7, "degeneracy_tol": 1e-12}


def random_hermitian(L, seed):
    rng = np.random.default_rng(seed)
    t = rng.normal(size=(L, L)) + 1j * rng.normal(size=(L, L))
    return (t + t.conj().T) / 2


def flux_chain(L, flux, seed=0, nnn=0.3):
    """Chain with nn and nnn hoppings threading a flux: complex phases, nondegenerate."""
    rng = np.random.default_rng(seed)
    t = np.zeros((L, L), dtype=complex)
    for i in range(L - 1):
        t[i, i + 1] = -(1 + 0.1 * rng.normal())
    for i in range(L - 2):
        t[i, i + 2] = -nnn * np.exp(1j * flux)
    t += 0.05 * np.diag(rng.normal(size=L))
    return t + t.conj().T - np.diag(t.diagonal())


@pytest.fixture
def exact_trunc():
    return dict(EXACT)
