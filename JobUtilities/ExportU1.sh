#!/bin/bash
# The job of SendJobsExportU1.sub: the state psi.jld2 of an SU(2) DMRG run directory as a U(1) MPS in <dir>/u1
# (SU2DMRG/export_u1.jl), unless <dir>/u1 exists.
#   ExportU1.sh <dir> <cpus> <mem_MB>
# Written to <dir>/u1_partial, renamed to u1 when it is complete, so a job that is held or killed midway can be rerun.
JULIA_SETUP=${JULIA_SETUP:-/Local/ph_keselman/julia-1.10.4/bin/setup.sh}
JULIA=${JULIA:-julia}
[ $# -eq 3 ] || { echo "usage: $0 <dir> <cpus> <mem_MB>"; exit 1; }
dir=${1%/}; cpus=$2; mem_MB=$3
code_dir=$(dirname "$(dirname "$(realpath "$0")")")

if [ -e "$dir/u1" ] || [ -L "$dir/u1" ]; then  # a symlink too, after move_su2_heavy_files.py
    [ -f "$dir/u1/u1_mps.json" ] && { echo "$dir/u1 exists, nothing to do"; exit 0; }
    echo "$dir/u1 exists without u1_mps.json (being written, or killed midway): remove it to convert again"
    exit 1
fi
[ -f "$dir/psi.jld2" ] || { echo "no $dir/psi.jld2"; exit 1; }

# the julia setup before set -e and without this script's arguments, as in RunSU2DMRG.sh
set --
[ -f "$JULIA_SETUP" ] && source "$JULIA_SETUP"
set -e
export OPENBLAS_NUM_THREADS=$cpus  # else all the cores of the host, and condor holds the job
"$JULIA" --project="$code_dir/SU2DMRG/cluster_env" -t 1 --heap-size-hint="$((mem_MB * 9 / 10))M" \
    "$code_dir/SU2DMRG/export_u1.jl" "$dir/psi.jld2" "$dir/u1_partial"
mv -T "$dir/u1_partial" "$dir/u1"
echo "done: $dir/u1"
