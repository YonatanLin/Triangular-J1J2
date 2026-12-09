#!/bin/bash
# condor executable of SendJobsSU2DMRG.sub: SU(2) DMRG of the J1J2 model, Kagome / triangular (SU2DMRG/run_su2_dmrg.jl)
#   RunSU2DMRG.sh <geometry.json> <J2> <sector> <D_list> <iters> <svd_min> <init> <cpus> <mem_MB> <out_dir>
# D_list: bond dimensions separated by "-" (condor splits queue items on commas), e.g. 500-1000-2000
# iters: the maximum sweeps of every D, or one per D separated by "-", e.g. 6-4-2
# svd_min: the Schmidt value cutoff, or None (the default of run_su2_dmrg.jl)
# init: psi.jld2 of an earlier run, or None (random initial state)
# cpus: the julia and BLAS threads (MKL), and cpus / 2 threads of the garbage collector (its mark phase), the fastest
# setting of BenchmarkSU2Threads.sh (YC6x24, D = 2000, 16 cpus: one sweep 2338 s, against 3441 s with 1 GC thread and
# 6776 s with OpenBLAS)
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

echo "host: $(hostname), cpus: $cpus, memory: $mem_MB MB, code: $code_dir, julia: $(command -v "$JULIA"), python: $PYTHON"
gc_threads=$(( cpus / 2 > 0 ? cpus / 2 : 1 ))
"$JULIA" --project="$code_dir/SU2DMRG/cluster_env" -t "$cpus" --gcthreads="$gc_threads" \
    --heap-size-hint="$((mem_MB * 9 / 10))M" "$code_dir/SU2DMRG/run_su2_dmrg.jl" \
    "$geometry" "$J2" "$out_dir" --D "$D_list" --iters "$iters" "${svd_min_opt[@]}" --sector "$sector" \
    --blas_threads "$cpus" "${init_opt[@]}"

"$PYTHON" "$code_dir/SU2DMRG/correlations_output.py" "$out_dir"
