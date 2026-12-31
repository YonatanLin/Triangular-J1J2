# SU2DMRG: SU(2) symmetric DMRG of the J1-J2 model on the Kagome and triangular lattices (MPSKit / TensorKit, julia)

Same lattices, boundary conditions and MPS site order as the tenpy runs (`Main.BuildKagomeLattice`,
`Main.BuildTriangularLattice` with geometry YC / XC and `remove_sites`, `Main.GenerateJ1J2SpinModel`): the bonds are
exported from the tenpy model by `export_geometry.py`, and the julia code only sees the bond list.

| file | |
|---|---|
| `src/SU2DMRG.jl` | the package SU2DMRG (this directory): MPO, initial states (sectors), finite / infinite DMRG drivers,
  observables, and a precompile workload (small runs, compiled once into the package cache) |
| `run_su2_dmrg.jl` | command line driver (options in its header), checkpoints after every stage and resumes |
| `spin_correlations.jl` | `spin_corr_x.csv` of saved states (e.g. checkpoints of runs still going; `Analysis.PlotSU2SpinCorrelations`) |
| `export_u1.jl`, `../SU2StateToTenpy.py` | a finite or infinite state as a tenpy MPS with S^z conservation (e.g.
  overlaps with the Gutzwiller states): the U(1) blocks of its Clebsch-Gordan expansion, ~1.5 GB / 80 s for YC6x24 at
  D = 2000 (∝ D²); written by `run_su2_dmrg.jl` at the end of each run (`<out_dir>/u1`), or by hand for any `psi.jld2`;
  tested by `../test_su2_state_to_tenpy.py` (pytest, with `test/export_u1_cases.jl`) |
| `export_geometry.py` | geometry JSON of the tenpy model (`Kagome`, `YC`, `XC`) |
| `correlations_output.py` | the spin correlation outputs and figures of the tenpy runs, from the run's `spin_corr_x.csv` |
| `geometries/` | the geometries of the tests (exported by `export_geometry.py`) |
| `test/` | tests: exact diagonalization, MPO, sectors, driver (checkpoints, resume, a nematic run vs the U(1) DMRG, which it runs by `test/tenpy_nematic_reference.py` with `PYTHON`, default `python`); `test/runtests.jl` runs all |
| `../test_su2_dmrg_input.py` | tests of the geometry export, condor case files and job wrapper (pytest) |
| `cluster_env/Project.toml` | the julia environment of the cluster runs (installed by the cluster admin) |
| `../CreateSU2DMRGInput.py`, `../JobUtilities/SendJobsSU2DMRG.sub`, `../JobUtilities/RunSU2DMRG.sh` | condor runs |
| `../JobUtilities/SendJobsExportU1.sub`, `ExportU1.sh` | condor job writing the `u1/` of a run directory that has none: `condor_submit SendJobsExportU1.sub dir=<full path>` |
| `../JobUtilities/move_su2_heavy_files.py` | moves `psi.jld2` and `u1/` of the runs to `heavyFiles_<run_dir>` next to each run directory, with symlinks in their place (as `move_pkl_files.py` for tenpy), tested by `../test_move_su2_heavy_files.py` |
| `../JobUtilities/BenchmarkSU2Threads.sh`, `.sub` | one sweep from a saved state per setting (julia / BLAS / GC / block threads, MKL / OpenBLAS) |

Bond dimensions `D` are U(1) equivalent (each multiplet counts 2j+1), comparable to tenpy's `chi_max`.
`sector` 0 / 1: integer / half integer spins on the bond between unit cells (infinite MPS). An SU(2) MPS of spin-1/2
sites needs an even number of sites (in the unit cell of an infinite MPS: double `Lx` otherwise; a finite MPS is a
total spin 0 state). The triangular iMPS have bonds longer than the unit cell (the nnn bonds span two columns), which
the MPO handles.

## Local

```
julia --project=. -e "using Pkg; Pkg.instantiate()"     # once; also precompiles SU2DMRG (~15 min, its workload)
julia --project=. -t 4 test/runtests.jl                    # tests
python export_geometry.py YC 2 6 infinite yc6.json         # any lattice of the tenpy runs (--bc, --remove_sites, --J1_e2)
julia --project=. -t 4 run_su2_dmrg.jl yc6.json 0.125 out --D 200,500 --iters 20 --sector 0
```

## Cluster (condor)

1. Once: the cluster admin installs and precompiles the packages of `cluster_env/Project.toml` (those of SU2DMRG and
   `run_su2_dmrg.jl`, and MKL) into the shared depot, which isn't writable for the users. Then, after
   `source /Local/ph_keselman/julia-1.10.4/bin/setup.sh` (it sets julia's depots: don't set `JULIA_DEPOT_PATH`
   yourself, the admin's rule), in `cluster_env`: `rm -f Manifest.toml` and
   `JULIA_PKG_PRECOMPILE_AUTO=0 julia --project=. -e 'using Pkg; Pkg.offline(true); Pkg.instantiate()'`. This writes
   `cluster_env/Manifest.toml` from the installed packages only (no downloads, nothing compiled); again after a change
   of the packages of `cluster_env/Project.toml`. SU2DMRG isn't a package there: `run_su2_dmrg.jl` includes
   `src/SU2DMRG.jl` from the source, which julia compiles in each run (a few minutes at its start, and ~2.5 GB more
   memory than precompiled), so nothing is written to the depot.
   `JobUtilities/RunSU2DMRG.sh` sources the setup script and runs the correlation output with the python of the tenpy runs
   (`/Local/ph_keselman/anaconda3/envs/tenpy/bin/python`); change `JULIA_SETUP` / `PYTHON` at its top if they move.
   `cluster_env` has MKL, which `run_su2_dmrg.jl` loads instead of OpenBLAS where the environment has it (not the local
   one; `SU2DMRG_BLAS=openblas` keeps OpenBLAS). Its library is downloaded the first time it is loaded, which the
   admin did once into the shared depot. `run.out` names the BLAS library in use.
2. In the results root directory (`root_dir` of the .sub), with an input file like
   ```
   lattice Lx Ly bc bc_MPS J2 sector D_list iters svd_min init remove_sites
   Kagome 2 4 periodic-periodic infinite -0.02 0 500-1000-2000-4000 20 1e-7 None None
   YC 2 6 periodic-periodic infinite 0.125 1 500-1000-2000-4000 20 1e-7 None None
   YC 18 6 open-periodic finite 0.125 0 500-1000-2000 6 None None edges
   ```
   `None` takes the default: `bc` (also `default`) open-periodic for finite and periodic-periodic for infinite,
   `svd_min` 1e-7 (the default of `run_su2_dmrg.jl`, as the tenpy runs), `init` a random initial state,
   `remove_sites` the whole cylinder. `sector` matters only for infinite runs (0 or 1 for finite too).
   `iters` is the maximum number of sweeps of every D, or one per D separated by "-" like `D_list` (e.g. `6-6-4-2`
   for 4 D values); the run directory name has the last one, of the final D.
   An optional column `J1_e2` after these is the nematicity, the NN coupling around the YC cylinder (1 on the other NN
   bonds; YC only), as in the tenpy runs: `_J1e2_<J1_e2>` in the run directory name, and the couplings of the NN bonds in
   `geometry.json` (`None` or 1: isotropic). To follow a state in J1_e2, start each run from the `psi.jld2` of the
   previous value (`init`).
   An optional column `description` (header `... remove_sites J1_e2 description`) is appended to the run directory
   name, to tell apart runs of the same parameters, e.g. from different initial states (letters, digits, `_.+-`;
   `None`: nothing appended). Two runs that would share a directory are rejected.
   `python <code>/CreateSU2DMRGInput.py SU2DMRG_<date>/ input.txt` creates the case directories (named as the tenpy
   ones, with `geometry.json`) and `su2_dmrg_condor_cases.txt` (with the memory request of each run).
3. `condor_submit <code>/JobUtilities/SendJobsSU2DMRG.sub` (or set `root_dir` with `JobUtilities/RunCondor.py`).
   `cpus` in the .sub (16) sets the julia and BLAS threads, and cpus / 2 garbage collector threads: the fastest
   setting of `BenchmarkSU2Threads.sh` (YC6x24, J2 = 0.125, D = 2000, one sweep on 16 cpus: OpenBLAS 6776 s, MKL
   3441 s, MKL with 8 GC threads 2338 s; with 8 cpus 2560 s, with 4 cpus 3860 s).

Each case directory gets `psi.jld2` and `results.json` after every stage. `psi.jld2` of the last stage is the final
state; `results.json` keeps `"status": "running"` until the correlations and the bond energies (read from them) are
done. At the end the julia run writes
`spin_corr_x.csv` (⟨S_i.S_j⟩ of all pairs, on the lattice of the tenpy runs: the whole cylinder for finite, a window
of `Lx_correlations` columns for infinite), and `correlations_output.py` (run by `RunSU2DMRG.sh`, with `PYTHON` the
python of the tenpy runs) writes the same correlation files and figures as the tenpy runs (`Main.J1J2CorrelationsOutput`:
`spin_corr_k.csv`, `ks.csv`, `special_points_structure_factor.csv`, the xx / zz components, which are ⟨S_i.S_j⟩ / 3
by SU(2) symmetry, `momentum_space_correlations.png`, `lattice.png`, `lattice.pkl`, ...). For a run done without it:
`python <code>/SU2DMRG/correlations_output.py <case_dir>`. Last, the julia run writes the final state as a U(1)
(S^z conserving) MPS to `u1/` (`export_u1.jl`; `--no_u1` skips it): `SU2StateToTenpy.LoadSU2StateAsMPS(<case_dir>/u1)`
makes the tenpy MPS. Its size grows as D² (~1.5 GB for YC6x24 at D = 2000, ~40 GB at D = 10000).
To copy the light results only: `python <code>/JobUtilities/move_su2_heavy_files.py [<dir>]` moves the heavy files
(`psi.jld2`, `u1/`) of every run directory under `<dir>` to `heavyFiles_<run_dir>` beside it and leaves relative
symlinks in their place; then copy without the `heavyFiles_*` directories. It deletes and overwrites nothing, and
can be run again (also on runs still going or held: julia reads and writes the heavy files through the symlinks, so
a restarted job continues from the moved checkpoint; a broken symlink stops it rather than starting over). A job that is restarted (for example
released after a memory hold, with more memory: `condor_qedit <id> RequestMemory <MB>; condor_release <id>`)
continues after the last finished stage. A run whose `J2`, bonds or couplings differ from those of the checkpoint in its
directory stops with an error (`--fresh` overwrites the checkpoint). To go on to larger D, add a run with `init` the `psi.jld2` of the finished
one and `D_list` the new bond dimensions only.

`run.out` has a line per sweep (MPSKit's `DMRG2 n: ... err = ... time = ...`; the last sweep of a stage,
`DMRG2 cancel` or `DMRG2 conv` if it converged, with the time of the whole stage) and one per stage (`D = ...`, with
the stage's time and the garbage collection's part of it, `gc_time` in `results.json`).

Convergence data of every sweep (`sweeps` of each stage in `results.json`, and a `DMRG2 sweep n` / `IDMRG2 sweep n`
line in `run.out`): `E` (energy per site), `dE_rel` (|E − E of the previous sweep| / |E|), `trunc_max` / `trunc_mean`
(the largest / mean discarded weight of the sweep's two-site updates: the squared norm of the discarded Schmidt
values, multiplets weighted by 2j+1, recorded by the truncation strategy `RecordedTruncation`, since MPSKit drops the
truncation error of its SVD), `err` (infinite: MPSKit's error, the change of the bond-0 center matrix in the sweep),
`time`. A stage's `trunc_max` is that of its last sweep: E against it extrapolates to zero truncation.
Infinite: `E` is MPSKit's iDMRG energy per unit cell (the `obj` of its log) / N_sites. The first sweep of every stage
has none: there MPSKit compares the two-site eigenvalue with the energy of the initial state, a meaningless number
(the `obj` of sweep 1 in older logs, e.g. −5.95 instead of −7.70 per unit cell for YC7). So a stage of one sweep
says nothing about its convergence; give a stage at least 3.
With SU2DMRG precompiled (its workload; locally), a julia process starts in ~30-50 s and takes ~1 GB before the MPS
gets large; from its source (the cluster runs) ~7-10 minutes of compilation, mostly on one core, and ~3.5 GB.
The memory request of `CreateSU2DMRGInput.SU2DMRGMemoryMB` (1.3 times the expected peak, at the largest D of the run) is,
for finite runs, a parabola in D fitted to the peak memory of the YC Lx 24 Ly 6 cylinder up to D = 6000 (scaled by the
number of sites), and for infinite runs 6 GB + (1.1e-3 + 5e-7 S) D² MB, with S the sum over the bonds of the unit cell
of the MPO bond dimension (`MPOBondDimensionSum`, from the geometry and J2: 138 / 224 for YC Lx 2 Ly 7 at J2 = 0 / 1,
174 / 288 for Ly 8, 362 for the Kagome Lx 2 Ly 4). The peak is mostly of the two-site update, independent of the size;
the environments (2 per bond, S channels) are 10% of it on YC Ly 7 and grow with the size of the unit cell. Fitted to
the final stages (`maxrss_MB`) of YC Lx 2 Ly 7 (D = 6000, 41 - 49 GB), Ly 8 (D = 8000, 58 - 74 GB) and the Kagome Lx 2
Ly 4 (D = 10000, 87 GB), see the comments in `CreateSU2DMRGInput.py`; the memory grows with the sweeps of the final D
(2 + 5 sweeps there). Check `maxrss_MB` of the stages in `results.json` of the first large D runs.
Julia fills its heap up to the heap size hint (90% of the request) before collecting, so `maxrss_MB` near the hint
says little about what the run needs.
The cluster also holds a job using less than 20% of its request after its first hour, and a run from D = 500 uses
only 22–26 GB then: `CreateSU2DMRGInput.py` warns of a request above ~110 GB (e.g. D = 10000). Start such a run
from the `psi.jld2` of a run of its lower D (`init`). After `condor_qedit` of a request, the heap size hint (from the
`mem_MB` argument) stays that of the old request.
