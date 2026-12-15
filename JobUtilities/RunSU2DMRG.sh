#!/bin/bash
# condor executable of SendJobsSU2DMRG.sub: SU(2) DMRG of the J1J2 model, Kagome / triangular (SU2DMRG/run_su2_dmrg.jl)
#   RunSU2DMRG.sh <geometry.json> <J2> <sector> <D_list> <iters> <svd_min> <init> <cpus> <mem_MB> <out_dir>
# D_list: bond dimensions separated by "-" (condor splits queue items on commas), e.g. 500-1000-2000
# iters: the maximum sweeps of every D, or one per D separated by "-", e.g. 6-4-2
# svd_min: the Schmidt value cutoff, or None (the default of run_su2_dmrg.jl)
# init: psi.jld2 of an earlier run, or None (random initial state)
# cpus: the job's cpus, request_cpus; in a condor job its RequestCpus (the job ad) replaces the argument, so that a
# request changed with condor_qedit is the one used. JULIA_THREADS julia threads (default 2) and BLAS_THREADS MKL threads
# each (default cpus / JULIA_THREADS): every julia thread in a BLAS call runs its own MKL threads, so their product is
# kept <= cpus, or the job uses more cpus than it requested and condor holds it ("CPU usage exceeded request_cpus",
# YC8 infinite D = 15000: 16 julia x 16 MKL threads used ~33 cpus, 3/4 of it system time). cpus / 2 threads of the
# garbage collector (its mark phase, while the julia threads are stopped). BenchmarkSU2Threads.sh, YC8 infinite,
# D = 8000, 30 cpus (2026-12-15), one sweep / the whole stage (environments, correlation lengths) / average cpus:
# 1 x 30: 37.5 min / 9199 s / 19.2, 2 x 15: 34.7 min / 7343 s / 17.6, 4 x 7: 42.3 min / 7189 s / 12.3,
# 8 x 3: 64.6 min / 8670 s / 6.8 (julia x MKL threads): 2 x 15 is the fastest stage of 5 sweeps. Earlier (YC6x24,
# D = 2000, 16 cpus, 1 julia thread x 16 MKL threads): one sweep 2338 s, against 3441 s with 1 GC thread and 6776 s
# with OpenBLAS.
# mem_MB: the memory request of the job; 90% of it is julia's heap size hint (the garbage collector works harder near it)
# A job that is restarted (e.g. after a memory hold) continues from the checkpoint in out_dir, see run_su2_dmrg.jl.
#
# The julia packages are those of the environment SU2DMRG/cluster_env (installed by the cluster admin, see its
# Project.toml). JULIA_SETUP, the cluster's julia setup script, is sourced first: the julia on the PATH and its depots
# (set by the setup only); JULIA (default: julia, from the PATH after the setup) can be set on top of it.
# After julia, SU2DMRG/correlations_output.py writes the correlation outputs and figures of the tenpy runs from the
# julia run's spin_corr_x.csv, with PYTHON, the python of the tenpy runs (its conda environment).
# All three can be overridden from the environment of the job (e.g. for tests).
JULIA_SETUP=${JULIA_SETUP:-/Local/ph_keselman/julia-1.10.4/bin/setup.sh}
PYTHON=${PYTHON:-/Local/ph_keselman/anaconda3/envs/tenpy/bin/python}
JULIA=${JULIA:-julia}
if [ $# -ne 10 ]; then
    echo "usage: $0 <geometry.json> <J2> <sector> <D_list> <iters> <svd_min> <init> <cpus> <mem_MB> <out_dir>"
    exit 1
fi
geometry=$1; J2=$2; sector=$3; D_list=${4//-/,}; iters=${5//-/,}; svd_min=$6; init=$7; cpus=$8; mem_MB=$9; out_dir=${10}

code_dir=$(dirname "$(dirname "$(realpath "$0")")")

# the julia setup, before set -e (a setup script isn't written for it), without this script's arguments (read above)
# The setup sets PYTHON (to the base anaconda, without temfpy: the job of 2026-12-08 failed on it), so its value is
# kept and restored after the setup.
if [ -f "$JULIA_SETUP" ]; then
    tenpy_python=$PYTHON
    set --
    source "$JULIA_SETUP"
    PYTHON=$tenpy_python
else
    echo "no julia setup script $JULIA_SETUP, using the julia on the PATH"
fi
set -e
# both checked before the (long) julia run, so that a wrong path fails right away
command -v "$JULIA" > /dev/null || { echo "no julia: $JULIA"; exit 1; }
command -v "$PYTHON" > /dev/null || { echo "no python: $PYTHON"; exit 1; }

init_opt=()
[ "$init" != "None" ] && init_opt=(--init "$init")
svd_min_opt=()
[ "$svd_min" != "None" ] && svd_min_opt=(--svd_min "$svd_min")

# the cpus of the job ad (RequestCpus), when there is one, in place of the argument
job_cpus=$(sed -n 's/^RequestCpus = \([0-9][0-9]*\)$/\1/p' "${_CONDOR_JOB_AD:-/dev/null}" 2>/dev/null)
if [ -n "$job_cpus" ] && [ "$job_cpus" != "$cpus" ]; then
    echo "cpus: $job_cpus of the job ad (RequestCpus), in place of the argument $cpus"
    cpus=$job_cpus
fi
julia_threads=${JULIA_THREADS:-2}
(( julia_threads > cpus )) && julia_threads=$cpus
blas_threads=${BLAS_THREADS:-$(( cpus / julia_threads ))}
(( blas_threads < 1 )) && blas_threads=1
gc_threads=$(( cpus / 2 > 0 ? cpus / 2 : 1 ))
echo "host: $(hostname), cpus: $cpus (julia threads $julia_threads x MKL threads $blas_threads, GC threads $gc_threads)," \
     "memory: $mem_MB MB, code: $code_dir, julia: $(command -v "$JULIA"), python: $PYTHON"
(( julia_threads * blas_threads > cpus )) && echo "warning: julia x MKL threads $((julia_threads * blas_threads)) > cpus $cpus"
"$JULIA" --project="$code_dir/SU2DMRG/cluster_env" -t "$julia_threads" --gcthreads="$gc_threads" \
    --heap-size-hint="$((mem_MB * 9 / 10))M" "$code_dir/SU2DMRG/run_su2_dmrg.jl" \
    "$geometry" "$J2" "$out_dir" --D "$D_list" --iters "$iters" "${svd_min_opt[@]}" --sector "$sector" \
    --blas_threads "$blas_threads" "${init_opt[@]}"

"$PYTHON" "$code_dir/SU2DMRG/correlations_output.py" "$out_dir"
