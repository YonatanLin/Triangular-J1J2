# NOTES: API findings and conventions

Versions checked: **TeMFpy 0.3.3**, **TeNPy (physics-tenpy) 1.1.1**, Python 3.14, numpy 2.x.
Nothing in either package is modified.

## TeMFpy

* `slater.correlation_matrix(H, N) -> (C, N)`: fills the N lowest eigenvectors of `H`;
  `C_ij = <c_j^dag c_i> = (V V^dag)_ij`. `core.sector_orbitals` reproduces this (tested) and in
  addition raises on a degenerate Fermi level (`e[N] - e[N-1] < degeneracy_tol`).
* `slater.C_to_MPS(C, trunc_par, *, diag_tol, ortho_center=L//2, spinful=None, unit_cell_width)`
  returns a finite `MPS` on `FermionSite(conserve='N')`; tensors left of `ortho_center` are in
  'A' form, the rest 'B'. `trunc_par` is a `StoppingCondition` or a dict with
  `chi_max`, `svd_min` (relative Schmidt value; default 1e-6), `degeneracy_tol` (default 1e-12),
  `sectors`.
* **`svd_min` must be >~ 1e-7.** TeMFpy classifies a correlation-submatrix eigenvalue as
  "entangled" if it lies in `(svd_min^2, 1 - svd_min^2)`. With `svd_min = 1e-15` (or anything
  whose square is below ~1e-16) the left and right halves count numerical-noise eigenvalues
  (~1e-16) differently and `SchmidtModes.from_correlation_matrix` hits `assert kL == kR`.
  This happened for weakly entangled flux chains. The tests use `svd_min = 1e-7` as "exact".
* `slater.spinful_correlation_matrix(C, ph=True)` puts `1 - C` on the down block. The correct
  particle-hole block is `<h_j^dag h_i> = delta_ij - C_dn[j, i] = (1 - C_dn^T)_ij` with
  `h_i = f_{i,dn}^dag`; the two agree only for real C. `reference.interleaved_C` uses
  `1 - C_dn^T` and works for general `C_up != C_dn` (Zeeman, complex hoppings).
* `gutzwiller.abrikosov_ph(mps, inplace, return_canonical=True, cutoff=1e-12, ...)`: groups
  site pairs (c_up, h_dn) and keeps the even-parity states: (0,0) = spin down, (1,1) = spin up;
  output on `SpinHalfSite('Sz')` when the input conserves N.
* `gutzwiller.abrikosov(mps, ...)`: keeps the singly occupied states of (c_up, c_dn) and outputs
  `SpinHalfSite(None)`. **Its physical index 0 is (n_up, n_dn) = (0, 1), i.e. spin down**, which
  is opposite to `SpinHalfSite`'s own labels (0 = 'up'). Its amplitudes agree with the plain basis
  below after swapping up <-> down on every site (fidelity 1 in the cross-check).

### Charge conventions of the TeMFpy sector MPS (empirical, asserted in `up_bond_charges`)

For `psi.get_B(i, 'B')` with labels (vL, p, vR): `qtotal = 0`, `vL` has `qconj = +1`, `vR`
has `qconj = -1`, and the charges are directly **Q_j = number of particles on sites < j**:
`vL` of site 0 is `[0]`, `vR` of the last site is `[N]`, and every nonzero element satisfies
`Q_R = Q_L + n`. `up_bond_charges` does not rely on this offset: it subtracts the left-edge
charge, fixes the sign so the right edge is +N, and then asserts the edge values, the range
[0, N] and the charge rule `Q_R - Q_L = n` element by element. A test also contracts the
left Schmidt states explicitly and checks that their particle number equals Q.

The charges are read **before** any tensor is turned into a dense array.

## TeNPy

| name | signature / behaviour found |
|---|---|
| `MPS.from_Bflat(sites, Bflat, SVs=None, bc='finite', dtype=None, permute=True, form='B', legL=None, unit_cell_width=None)` | **Bflat legs are (p, vL, vR)**, not (vL, p, vR). `form=None` is allowed. `permute=True` applies `site.perm` (no-op for `conserve=None`). |
| `MPS.from_Arrays` | does not exist in 1.1.1 |
| `MPS.get_B(i, form='B', copy=False, cutoff=1e-16, label_p=None)` | labels `vL, p, vR` (transpose explicitly before `to_ndarray`) |
| `MPS.canonical_form(**kw)` | dispatches to `canonical_form_finite(renormalize=True, cutoff=0., envs_to_update=None)` for finite MPS; with any `form=None` it ignores `S`; result is right-canonical 'B'. |
| `MPS.compress_svd(trunc_par)` | one SVD sweep; returns a `TruncationError`; the result is only approximately canonical, so we call `canonical_form_finite` afterwards |
| `MPS.overlap(other, ...)` | needs identical legs (charges); for MPS with different conventions use `reference.mps_overlap` |
| `MPO.apply(psi, options)` | in place; `compression_method` in `'SVD'`, `'variational'`, `'zip_up'`, `'variationalQR'`; `trunc_params` subconfig |
| `MPO.apply_zipup(psi, options)` | options `trunc_params`, `m_temp` (default 2), `trunc_weight`; needs `psi` in 'B' form |
| `mps_common.VariationalApplyMPO(psi, U_MPO, options)` | raises `TenpyInconsistencyError` from its `max_trunc_err` check, because P_G is far from unitary; pass `max_trunc_err=None` |
| `SpinHalfSite('Sz')` | sorts its basis by charge: **index 0 is 'down'**. Use `site.state_labels` (`reference`/`core.mps_to_vector` do) |
| `SpinHalfSite('Sz')` | has no `Sx`/`Sy`; S.S is computed as `Sz Sz + (Sp Sm + Sm Sp)/2` |

MPO route: TeNPy keeps `psi.sites` when applying an MPO. Both physical legs are 2-dimensional and
charge-free, so the down MPS is put on `SpinHalfSite(None)` from the start (index = occupation
n), and the MPO maps index n -> index s (0 = up, 1 = down). No site swap is needed. All three
compression methods work and agree with brute force (`tests/test_mpo_route.py`); TeNPy's zip-up
gives the same result as `core.zipup_project` to 1e-8 in fidelity.

## Sign convention

Plain Abrikosov reference basis `|s> = prod_{i ascending} f^dag_{i, s_i} |0>`, `SpinHalfSite`
index 0 = up, 1 = down. Sector amplitudes are `psi_sigma(x) = det Phi_sigma[x, :]` for ascending
x, which is what a TeMFpy `FermionSite` MPS represents. Ordering the merged operator string gives

    <s|P_G|psi> = (-1)^{#{(x, y): x > y}} psi_up(x) psi_dn(y)
               = prod_j (-1)^{n^dn_j (N_up - Q^up_{j+1})} psi_up(x) psi_dn(y)

with `Q^up_{j+1}` the charge of the up bond right of site j (= the left bond too, since a down
site has no up particle). Hence `D_j = diag((-1)^(N_up - Q^up_{j+1}))` multiplies the n_up = 0
block of the up tensor on its right leg:

    M^up_j = B_up^{1} (x) B_dn^{0},   M^dn_j = (B_up^{0} D_j) (x) B_dn^{1}

Checks:

* exact product MPS == brute force (fidelity > 1 - 1e-10, norm^2 matches; random complex t and flux
  chains, N_up = N_dn and N_up != N_dn);
* removing D gives fidelity < 0.9 but identical <Sz Sz> (the test can see sign bugs);
* **cross-check with TeMFpy**: the old pipeline (`C_to_MPS` on the interleaved chain with down
  block `1 - C_dn^T`, then `abrikosov_ph`) gives the *same* state as the new one, configuration by
  configuration (amplitude ratio constant, fidelity 1 - 6e-13 on YC4x3 with staggered pi/2 flux).
  **There is no configuration-dependent gauge sign**, so no convention option was added:
  the particle-hole transform's signs cancel against the reordering of the interleaved string.
  If the old pipeline is fed TeMFpy's `spinful_correlation_matrix(C, ph=True)` with complex C,
  it describes a different state (down sector with conjugated hoppings); to reproduce such a
  state with the new code pass `t_dn = t_up.conj()`.

## Numerical notes

* Zip-up truncation is not optimal: the right part (b, b') is still unprojected and not
  orthonormal after projection, and theta can have up to min(2 chi_temp, chi_up chi_dn) relevant
  singular values. An "exact" zip-up needs chi_temp above the exact projected rank; on L = 12,
  chi_temp = 64 = 2^(L/2) gave 1 - F = 1e-3, chi_temp = 512 was exact.
* The zip-up theta is very wide (2 chi_temp rows, chi_up * chi_dn columns: 1024 x 57600 on YC4x4).
  LAPACK's SVD took ~70 s on such a matrix and QR + SVD ~50 s. Diagonalizing the Gram matrix
  theta theta^dag and carrying X = U^dag theta took ~10 s, so `_left_split` uses that route when
  theta has > 4x more columns than rows. It resolves singular values only down to ~1e-7 relative
  (`GRAM_SVD_MIN`). That is harmless for the zip-up, which truncates to chi_temp long before.
* YC4x4 (L = 16, staggered pi/2 flux, twist 0.3): sector chi0 = 240 is exact. The new pipeline
  with chi_P = 256 reaches 1 - F = 2e-13 vs brute force in ~95 s. The old pipeline reaches
  1 - F = 8e-4 / 1.3e-4 / 6.6e-6 at chi = 512 / 1024 / 2048 (10 / 31 / 96 s); its exact chi is
  ~ chi_up * chi_dn.
* The fit's overlap |<phi|P_G psi>| is relative to the *truncated* sector states. Small sector
  truncations are amplified by 1/||P_G psi||^2 in the projected fidelity (e.g. svd_min = 1e-7 on
  L = 14 gave a 3.6e-8 relative offset between overlap^2/||ref||^2 and the brute-force fidelity).
  Accuracy is set by chi0, not chi_P: report convergence in both.
* `log_norm` (zip-up estimate of log ||P_G psi||) is accumulated site by site; all MPS stay
  normalized.
* **Sz conservation.** The projected state has fixed total Sz, but a dense SVD of theta can rotate
  exactly degenerate singular values of different Sz sectors (common: Sz <-> -Sz pairs) into each
  other, and a truncation through such a multiplet leaves a non-symmetric MPS. `_block_split` therefore
  splits theta by the 2 Sz charge of its rows (output bond charge + 2 Sz(s)), using only the columns
  reachable from that charge (`SectorData.bond_sz2` for the zip-up, the right phi bond for the fit),
  truncates the singular values of all blocks together, and gives every new bond index a definite
  charge. Off-block entries stay exact zeros, so `_sz_mps` builds a `SpinHalfSite('Sz')` MPS
  (npc legs bunched after sorting each bond by charge). TeNPy's compress_svd / canonical_form then
  keep the charges. The output with `conserve=None` is the same state (test_sz_and_from_C).
* **Cluster pipeline** (`Gutzwiller.FactorizedGutzwillerProjection`): the particle-hole C of the
  interleaved (up spinon, down hole) chain gives `C_up = C[0::2, 0::2]` and
  `C_dn = 1 - C[1::2, 1::2]^T`; a nonzero up-hole block (pairing, spin-mixing zero modes) raises.
  YC4x4 Dirac, finite, chi_max = 1024: with exact sectors (chi0 = 64) the factorized state equals the
  brute-force projected state (1 - F = 0); TeMFpy at chi 1024 has 1 - F = 1.5e-4. The default
  sector chi ceil(sqrt(chi_max)) = 32 gives 1 - F = 1.2e-3 against TeMFpy.
* Memory: zip-up and fit hold one site's (chi_temp or chi_P) x chi_up x chi_dn object at a time,
  plus the fit environments, L x chi_P x chi_up x chi_dn complex numbers in total. The step-5
  oracle is the only place that forms all M tensors.
