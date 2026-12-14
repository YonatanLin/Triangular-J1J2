#!/bin/bash
# threading benchmark of the SU(2) DMRG (condor executable of BenchmarkSU2Threads.sub): one DMRG2 sweep from a saved
# state, at bond dimension D, with each thread setting below, one after another in the same job (the same node), then
# a summary of their times:
#   BenchmarkSU2Threads.sh <psi.jld2> <geometry.json> <J2> <D> <cpus> <mem_MB> <out_dir>
# psi.jld2 is copied to out_dir first (a running job may overwrite it); D: the D of the saved state, so that the sweep
# is a converged one. The settings: <name> <julia threads> <BLAS threads> <GC threads> <BLAS library> <options>:
#   default       cpus  cpus    (julia's)  MKL       (RunSU2DMRG.sh until 2026-12-14: up to cpus^2 busy threads)
#   blas1         cpus  1       (julia's)  MKL
#   blas1_blocks  cpus  1       (julia's)  MKL       --block_threads (the SU(2) blocks of each tensor, julia threads)
#   julia1        1     cpus    (julia's)  MKL
#   openblas      1     cpus    (julia's)  OpenBLAS
#   mkl           1     cpus    (julia's)  MKL
#   mkl_gc        1     cpus    cpus/2     MKL       (the garbage collection's mark phase in parallel)
#   mkl_half      1     cpus/2  cpus/4     MKL       (a job with half the cpus)
#   mkl_quarter   1     cpus/4  cpus/8     MKL
#   j<N>          N     cpus/N  cpus/2     MKL       (e.g. j4: N julia threads, julia x MKL threads <= cpus, so that
#                                                    condor doesn't hold the job; RunSU2DMRG.sh: j4)
# MKL where the julia environment has it (run_su2_dmrg.jl), else OpenBLAS. SETTINGS (names, separated by spaces;
# default: mkl_gc j2 j4 j8, the julia threads at a fixed cpus) runs a subset. Each setting is a run_su2_dmrg.jl run in out_dir/<name> with
# --iters 1: its run.out has MPSKit's line of the sweep ("DMRG2 cancel 1: ... time = ...") and the stage line
# ("D = ...: ..., <seconds> s, max RSS ..."; the stage also builds the environments of the initial state), and the
# line "cpu time: real, user, sys, cpus" of the whole julia run: cpus = (user + sys) / real, the average cpus the job
# uses (condor holds it above request_cpus), and a large sys, time in the kernel, marks too many threads.
# The julia setup as in RunSU2DMRG.sh (JULIA_SETUP, JULIA).
JULIA_SETUP=${JULIA_SETUP:-/Local/ph_keselman/julia-1.10.4/bin/setup.sh}
JULIA=${JULIA:-julia}
if [ $# -ne 7 ]; then
    echo "usage: $0 <psi.jld2> <geometry.json> <J2> <D> <cpus> <mem_MB> <out_dir>"
    exit 1
fi
psi=$1; geometry=$2; J2=$3; D=$4; cpus=$5; mem_MB=$6; out_dir=$7
SETTINGS=${SETTINGS:-"mkl_gc j2 j4 j8"}

code_dir=$(dirname "$(dirname "$(realpath "$0")")")
if [ -f "$JULIA_SETUP" ]; then
    set --
    source "$JULIA_SETUP"
else
    echo "no julia setup script $JULIA_SETUP, using the julia on the PATH"
fi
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
        j[0-9]*)      julia_threads=${name#j}; blas_threads=$((cpus / julia_threads)); extra=()
                      gc=(--gcthreads=$((cpus / 2 > 0 ? cpus / 2 : 1))) ;;
        *) echo "unknown setting $name"; continue ;;
    esac
    mkdir -p "$out_dir/$name"
    echo "$(date '+%F %T') $name: julia threads $julia_threads, BLAS threads $blas_threads, $blas ${gc[*]} ${extra[*]}"
    # bash's time of the julia run (real, user and sys seconds) into the end of its run.out
    TIMEFORMAT="cpu time: real %R s, user %U s, sys %S s"
    { time SU2DMRG_BLAS=$blas "$JULIA" --project="$code_dir/SU2DMRG/cluster_env" -t "$julia_threads" "${gc[@]}" \
        --heap-size-hint="$((mem_MB * 9 / 10))M" \
        "$code_dir/SU2DMRG/run_su2_dmrg.jl" "$geometry" "$J2" "$out_dir/$name" --D "$D" --iters 1 \
        --init "$out_dir/psi_initial.jld2" --blas_threads "$blas_threads" "${extra[@]}" --fresh --no_corr \
        > "$out_dir/$name/run.out" 2>&1 ; } 2>> "$out_dir/$name/run.out"
    status=$?
    # the average cpus of the run, (user + sys) / real
    awk '/^cpu time:/ { printf "%s, cpus %.1f\n", $0, ($7 + $10) / $4 }' "$out_dir/$name/run.out" > "$out_dir/$name/cpu.txt"
    echo "$(date '+%F %T') $name done (exit $status)"
done

echo
echo "summary (D = $D, one sweep):"
for name in $SETTINGS; do
    [ -f "$out_dir/$name/run.out" ] || continue
    echo "$name:"
    grep -E "^julia threads|DMRG2|^D = " "$out_dir/$name/run.out" | sed 's/^/    /'
    [ -f "$out_dir/$name/cpu.txt" ] && sed 's/^/    /' "$out_dir/$name/cpu.txt"
done
