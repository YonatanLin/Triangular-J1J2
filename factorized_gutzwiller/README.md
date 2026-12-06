# factorized_gutzwiller

Gutzwiller-projected spin-1/2 MPS of a hopping-only (U(1)) parton state, built from the two
spin-sector Slater determinants without ever forming the unprojected MPS of bond dimension
chi_up * chi_down.

Pipeline: one TeMFpy MPS per sector (bond dimension chi0), then a zip-up sweep that projects
site by site with the fermionic reordering sign (a diagonal on the up-sector bond charges),
compressed to chi_P, then a two-site variational fit of |<phi|P_G psi>|.

The old pipeline (one `C_to_MPS` on the interleaved 2L chain, then `abrikosov_ph`) is untouched
in `Gutzwiller.py`. A copy for comparisons is in `reference.old_pipeline_projected`.

## Usage

```python
import numpy as np
from factorized_gutzwiller import projected_spin_mps
from factorized_gutzwiller.lattice import triangular_yc_hoppings, nn_bonds
from factorized_gutzwiller.reference import spin_correlations_mps

Lx, Ly = 8, 4                                    # YC4 cylinder, L = 32 sites, column-major MPS order
H = triangular_yc_hoppings(Lx, Ly, flux=np.pi / 2, twist=0.3)   # staggered flux; twist lifts the Dirac degeneracy
L = Lx * Ly

mps, diag = projected_spin_mps(
    t_up=H, t_dn=H, N_up=L // 2, N_dn=L // 2,
    sector_trunc={"chi_max": 64, "svd_min": 1e-7},  # TeMFpy truncation per sector (chi0)
    chi_P=128,                                      # bond dimension of the projected MPS
    method="fit",                                   # "zipup" skips the variational sweeps
)
SS = spin_correlations_mps(mps)
print(np.mean([SS[i, j] for i, j in nn_bonds(Lx, Ly)]), diag["overlap_history"], diag["timings"])
```

* `t_up`, `t_dn`: L x L Hermitian hopping matrices **in MPS site order** (complex allowed; use
  different matrices for spin-dependent ansatzes). `N_up + N_dn == L`; `N_up != N_dn` is fine.
* The output is a normalized, right-canonical TeNPy `MPS` on `SpinHalfSite(conserve=None)`,
  in the plain Abrikosov basis `prod_i f^dag_{i s_i}|0>`. This basis equals the one produced by
  `temfpy.gutzwiller.abrikosov_ph` (no gauge sign, see NOTES.md).
* A degenerate Fermi level raises `ValueError`: add a small flux or twist. Pairing raises
  `NotImplementedError`.
* The output conserves Sz (`SpinHalfSite('Sz')`): the zip-up and fit split every tensor by its 2 Sz
  charge block. Pass `conserve=None` for `SpinHalfSite(None)`.
* `projected_spin_mps_from_C(C_up, C_dn, sector_trunc, chi_P)` takes the sector correlation matrices
  directly (e.g. from an existing mean-field code that handles zero modes and magnetization).
* `diag`: `chi0_up/dn`, `zipup_chi`, `zipup_discarded`, `compress_trunc_err`, `log_norm_zipup`
  (estimate of log ||P_G psi||), `overlap_history` (|<phi|P_G psi>| per sweep, never
  decreasing), `timings`, `peak_memory_MB` (tracemalloc peak).

Accuracy is set by chi0: each sector is truncated in its own unprojected norm. Check
convergence in chi0 as well as chi_P.

Lower-level pieces (`core.py`): `sector_orbitals`, `sector_mps`, `up_bond_charges`,
`SectorData`, `projected_product_mps` (exact oracle, small chi only), `zipup_project`,
`fit_projected`, `overlap_with_target`. TeNPy MPO route: `mpo_route.mpo_project`.

## Cluster pipeline

`Gutzwiller.SpinonMeanFieldGutzwillerProjection(..., gutz_method="factorized", sector_chi_max=None)`
(input columns `gutz_method`, `sector_chi_max` of `CreateGutzwillerInput` / `SendJobsGutzwiller.sub`):
the pipeline's own particle-hole C is split into `C_up = C[up, up]`, `C_dn = 1 - C[hole, hole]^T`, each
sector gets a TeMFpy MPS with bond dimension `sector_chi_max` (default `ceil(sqrt(chi_max))`), and the
projected MPS has bond dimension `chi_max`. Finite MPS, no pairing. The case dir gets `_fact_chi0_<chi0>`
and `factorized_diagnostics.json`.

## Tests and benchmark

```
cd factorized_gutzwiller
python -m pytest tests                 # all but the L = 16 cross-check
python -m pytest tests -m slow         # YC4x4 cross-check (minutes, a few GB)
python -m factorized_gutzwiller.benchmarks.benchmark --Lx 3 4 6 8 --chi0 16 32 64 --chi-P 128 --out bench.csv
```

The benchmark runs from the `Code` directory and writes a CSV with time, peak memory,
mean nearest-neighbour <S.S> and the fidelity between the two pipelines. The old pipeline runs
only where chi0^2 <= `--old-chi-limit`.

See `NOTES.md` for the TeNPy/TeMFpy API findings and every sign and charge convention.
