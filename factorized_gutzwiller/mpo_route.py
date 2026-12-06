"""Step 8 (optional): P_G|psi> as an MPO built from the up sector, applied to the down MPS
with TeNPy's own MPO-application routines.

The MPO has input leg n (down occupation) and output leg s (spin):
``W[s=up, n=0] = B_up^{n=1}``, ``W[s=dn, n=1] = B_up^{n=0} D``, all other blocks zero;
MPO bond dimension chi_up.

TeNPy applies an MPO in place and keeps ``psi.sites``.  Both physical legs have dimension 2 and
no charges, so the down MPS is put on ``SpinHalfSite(conserve=None)`` from the start, its
physical index meaning the occupation n (0 -> index 0, 1 -> index 1).  After the MPO acts, the
same index means the spin (0 = up, 1 = down), so no site swap is needed.
"""
import numpy as np

from tenpy.networks.mpo import MPO
from tenpy.networks.mps import MPS
from tenpy.networks.site import SpinHalfSite
import tenpy.linalg.np_conserved as npc

from .core import SectorData, DTYPE


def _down_as_spin_mps(sd: SectorData):
    sites = [SpinHalfSite(conserve=None)] * sd.L
    Bflat = [np.transpose(B, (1, 0, 2)) for B in sd.Bd]
    psi = MPS.from_Bflat(sites, Bflat, SVs=None, form='B', dtype=DTYPE)
    psi.norm = 1.
    return psi


def up_sector_as_mpo(psi_up, N_up, psi_dn=None, sector_data=None):
    """MPO of the up sector (bond dimension chi_up) on ``SpinHalfSite(None)`` sites.

    Returns ``(mpo, psi_dn_spin)``: the MPO and the down MPS re-expressed on spin sites
    (needs ``psi_dn`` or a prebuilt ``sector_data``)."""
    sd = sector_data if sector_data is not None else SectorData(psi_up, psi_dn, N_up)
    site = SpinHalfSite(conserve=None)
    Ws = []
    for j in range(sd.L):
        Bu, D = sd.Bu[j], sd.D[j]
        W = np.zeros((Bu.shape[0], Bu.shape[2], 2, 2), dtype=DTYPE)   # wL, wR, p, p*
        W[:, :, 0, 0] = Bu[:, 1, :]
        W[:, :, 1, 1] = Bu[:, 0, :] * D[None, :]
        legs = [npc.LegCharge.from_trivial(W.shape[0], site.leg.chinfo, +1),
                npc.LegCharge.from_trivial(W.shape[1], site.leg.chinfo, -1),
                site.leg, site.leg.conj()]
        Ws.append(npc.Array.from_ndarray(W, legs, labels=['wL', 'wR', 'p', 'p*']))
    mpo = MPO([site] * sd.L, Ws, bc='finite', IdL=0, IdR=0)
    psi = _down_as_spin_mps(sd) if (psi_dn is not None or sector_data is not None) else None
    return mpo, psi


def mpo_project(psi_up, psi_dn, N_up, chi_P, method="zip_up", svd_min=1e-12, m_temp=2, max_sweeps=10,
                sector_data=None):
    """P_G|psi> via ``MPO.apply`` with ``compression_method`` in {'zip_up', 'variational', 'SVD'}.

    Returns ``(mps, log_norm)`` with ``mps`` normalized and ``log_norm`` TeNPy's tracked norm."""
    sd = sector_data if sector_data is not None else SectorData(psi_up, psi_dn, N_up)
    mpo, psi = up_sector_as_mpo(None, N_up, sector_data=sd)
    opts = {'compression_method': method, 'trunc_params': {'chi_max': chi_P, 'svd_min': svd_min}}
    if method == 'zip_up':
        opts['m_temp'] = m_temp
    elif method == 'variational':
        # P_G is far from unitary: TeNPy's max_trunc_err consistency check (meant for U ~ 1) fires
        opts.update({'max_sweeps': max_sweeps, 'min_sweeps': 2, 'max_trunc_err': None})
    mpo.apply(psi, opts)
    psi.canonical_form_finite(renormalize=False)
    log_norm = np.log(abs(psi.norm))
    psi.norm = 1.
    return psi, log_norm
