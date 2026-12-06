#!/bin/bash
# threading benchmark of the SU(2) DMRG (condor executable of BenchmarkSU2Threads.sub): one DMRG2 sweep from a saved
# state, at bond dimension D, with each thread setting below, one after another in the same job (the same node), then
# a summary of their times:
#   BenchmarkSU2Threads.sh <psi.jld2> <geometry.json> <J2> <D> <cpus> <mem_MB> <out_dir>
# psi.jld2 is copied to out_dir first (a running job may overwrite it); D: the D of the saved state, so that the sweep
# is a converged one. The settings: <name> <julia threads> <BLAS threads> <GC threads> <BLAS library> <options>:
#   default       cpus  cpus    (julia's)  MKL       (RunSU2DMRG.sh)
#   blas1         cpus  1       (julia's)  MKL
#   blas1_blocks  cpus  1       (julia's)  MKL       --block_threads (the SU(2) blocks of each tensor, julia threads)
#   julia1        1     cpus    (julia's)  MKL
#   openblas      1     cpus    (julia's)  OpenBLAS
#   mkl           1     cpus    (julia's)  MKL
#   mkl_gc        1     cpus    cpus/2     MKL       (the garbage collection's mark phase in parallel)
#   mkl_half      1     cpus/2  cpus/4     MKL       (a job with half the cpus)
#   mkl_quarter   1     cpus/4  cpus/8     MKL
# MKL where the julia environment has it (run_su2_dmrg.jl), else OpenBLAS. SETTINGS (names, separated by spaces;
# default: openblas mkl mkl_gc mkl_half mkl_quarter) runs a subset. Each setting is a run_su2_dmrg.jl run in out_dir/<name> with
# --iters 1: its run.out has MPSKit's line of the sweep ("DMRG2 cancel 1: ... time = ...") and the stage line
# ("D = ...: ..., <seconds> s, max RSS ..."; the stage also builds the environments of the initial state).
# The julia setup as in RunSU2DMRG.sh (JULIA_SETUP, JULIA_USER_DEPOT, JULIA).
JULIA_SETUP=${JULIA_SETUP:-/Local/ph_keselman/julia-1.10.4/bin/setup.sh}
JULIA=${JULIA:-julia}
if [ $# -ne 7 ]; then
    echo "usage: $0 <psi.jld2> <geometry.json> <J2> <D> <cpus> <mem_MB> <out_dir>"
    exit 1
fi
psi=$1; geometry=$2; J2=$3; D=$4; cpus=$5; mem_MB=$6; out_dir=$7
SETTINGS=${SETTINGS:-"openblas mkl mkl_gc mkl_half mkl_quarter"}

code_dir=$(dirname "$(dirname "$(realpath "$0")")")
if [ -f "$JULIA_SETUP" ]; then
    set --
    source "$JULIA_SETUP"
else
    echo "no julia setup script $JULIA_SETUP, using the julia on the PATH"
fi
# condor jobs have no HOME: the home directory from the passwd entry then
user_home=${HOME:-$(getent passwd "$(id -un)" | cut -d: -f6)}
export JULIA_DEPOT_PATH="${JULIA_USER_DEPOT:-$user_home/.julia}:$JULIA_DEPOT_PATH"
command -v "$JULIA" > /dev/null || { echo "no julia: $JULIA"; exit 1; }

mkdir -p "$out_dir"
cp "$psi" "$out_dir/psi_initial.jld2" || exit 1
echo "host: $(hostname), cpus: $cpus, memory: $mem_MB MB, D = $D, J2 = $J2, state: $psi"
echo "settings: $SETTINGS"

for name in $SETTINGS; do
    gc=(); blas=mkl
    case $name in
        default)      julia_threads=$cpus; blas_threads=$cpus; extra=() ;;
        blas1)        julia_threads=$cpus; blas_threads=1;     extra=() ;;
        blas1_blocks) julia_threads=$cpus; blas_threads=1;     extra=(--block_threads) ;;
        julia1)       julia_threads=1;     blas_threads=$cpus; extra=() ;;
        openblas)     julia_threads=1;     blas_threads=$cpus; extra=(); blas=openblas ;;
        mkl)          julia_threads=1;     blas_threads=$cpus; extra=() ;;
        mkl_gc)       julia_threads=1;     blas_threads=$cpus; extra=(); gc=(--gcthreads=$((cpus / 2))) ;;
        mkl_half)     julia_threads=1;     blas_threads=$((cpus / 2)); extra=(); gc=(--gcthreads=$((cpus / 4))) ;;
        mkl_quarter)  julia_threads=1;     blas_threads=$((cpus / 4)); extra=(); gc=(--gcthreads=$((cpus / 8))) ;;
        *) echo "unknown setting $name"; continue ;;
    esac
    mkdir -p "$out_dir/$name"
    echo "$(date '+%F %T') $name: julia threads $julia_threads, BLAS threads $blas_threads, $blas ${gc[*]} ${extra[*]}"
    SU2DMRG_BLAS=$blas "$JULIA" --project="$code_dir/SU2DMRG/cluster_env" -t "$julia_threads" "${gc[@]}" \
        --heap-size-hint="$((mem_MB * 9 / 10))M" \
        "$code_dir/SU2DMRG/run_su2_dmrg.jl" "$geometry" "$J2" "$out_dir/$name" --D "$D" --iters 1 \
        --init "$out_dir/psi_initial.jld2" --blas_threads "$blas_threads" "${extra[@]}" --fresh --no_corr \
        > "$out_dir/$name/run.out" 2>&1
    echo "$(date '+%F %T') $name done (exit $?)"
done

echo
echo "summary (D = $D, one sweep):"
for name in $SETTINGS; do
    [ -f "$out_dir/$name/run.out" ] || continue
    echo "$name:"
    grep -E "^julia threads|DMRG2|^D = " "$out_dir/$name/run.out" | sed 's/^/    /'
done
