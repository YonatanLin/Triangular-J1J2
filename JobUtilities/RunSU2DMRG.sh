#!/bin/bash
# condor executable of SendJobsSU2DMRG.sub: SU(2) DMRG of the J1J2 model, Kagome / triangular (SU2DMRG/run_su2_dmrg.jl)
#   RunSU2DMRG.sh <geometry.json> <J2> <sector> <D_list> <iters> <svd_min> <init> <cpus> <mem_MB> <out_dir>
# D_list: bond dimensions separated by "-" (condor splits queue items on commas), e.g. 500-1000-2000
# svd_min: the Schmidt value cutoff, or None (the default of run_su2_dmrg.jl)
# init: psi.jld2 of an earlier run, or None (random initial state)
# mem_MB: the memory request of the job; 90% of it is julia's heap size hint (the garbage collector works harder near it)
# A job that is restarted (e.g. after a memory hold) continues from the checkpoint in out_dir, see run_su2_dmrg.jl.
#
# The julia packages are those of the environment SU2DMRG/cluster_env (installed by the cluster admin, see its
# Project.toml). Set JULIA to the cluster's julia if it is not on the PATH of the jobs, and JULIA_DEPOT_PATH if the
# installed packages are not in a depot julia finds by default.
# After julia, SU2DMRG/correlations_output.py writes the correlation outputs and figures of the tenpy runs from the
# julia run's spin_corr_x.csv: set PYTHON to the python of the tenpy runs if it is not the python on the PATH.
JULIA=${JULIA:-julia}
PYTHON=${PYTHON:-python}
# export JULIA_DEPOT_PATH=<shared depot>:$JULIA_DEPOT_PATH
set -e
if [ $# -ne 10 ]; then
    echo "usage: $0 <geometry.json> <J2> <sector> <D_list> <iters> <svd_min> <init> <cpus> <mem_MB> <out_dir>"
    exit 1
fi
geometry=$1; J2=$2; sector=$3; D_list=${4//-/,}; iters=$5; svd_min=$6; init=$7; cpus=$8; mem_MB=$9; out_dir=${10}

code_dir=$(dirname "$(dirname "$(realpath "$0")")")
command -v "$JULIA" > /dev/null || { echo "no julia: $JULIA"; exit 1; }

init_opt=()
[ "$init" != "None" ] && init_opt=(--init "$init")
svd_min_opt=()
[ "$svd_min" != "None" ] && svd_min_opt=(--svd_min "$svd_min")

echo "host: $(hostname), cpus: $cpus, memory: $mem_MB MB, code: $code_dir, julia: $(command -v "$JULIA")"
"$JULIA" --project="$code_dir/SU2DMRG/cluster_env" -t "$cpus" --heap-size-hint="$((mem_MB * 9 / 10))M" "$code_dir/SU2DMRG/run_su2_dmrg.jl" \
    "$geometry" "$J2" "$out_dir" --D "$D_list" --iters "$iters" "${svd_min_opt[@]}" --sector "$sector" \
    --blas_threads "$cpus" "${init_opt[@]}"

"$PYTHON" "$code_dir/SU2DMRG/correlations_output.py" "$out_dir"
