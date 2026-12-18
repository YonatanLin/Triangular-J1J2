#!/bin/bash
# Send a job computing <psi1|psi2> of the wavefunctions in two results directories (OverlapRunner.py).
#   ./SubmitOverlap.sh <dir1> <dir2> <log name> [--shift 0|1] [mem=<MB>] [cpus=<n>] [psi1=<pkl>] [psi2=<pkl>]
# The directories may be relative or have a trailing slash. <log name> is the name of the log, out and err files,
# <dir1>/<log name>.{log,out,err} (a file name without a path or extension).
# --shift 1: <psi1|T|psi2>, T the shift of psi2 by one column (Ly MPS sites); triangular YC iMPS only, else the job
# fails (OverlapRunner.ColumnShiftLy). Default 0.
# Result: <dir1>/overlap_with_<dir2 name>.txt (overlap_with_<dir2 name>_shifted.txt for --shift 1)
export PATH="/Local/ph_keselman/anaconda3/envs/tenpy/bin/:$PATH"
# A directory of an SU(2) DMRG run uses its state converted to U(1), <dir>/u1 (an error if it has none).
set -e
if [ $# -lt 3 ]; then
    echo "usage: $0 <dir1> <dir2> <log name> [--shift 0|1] [mem=<MB>] [cpus=<n>] [psi1=<pkl>] [psi2=<pkl>]"
    exit 1
fi
dir1=$(realpath "$1")
dir2=$(realpath "$2")
log_name="$3"
shift 3
case "$log_name" in
    */* | "") echo "the log name is a file name without a path: $log_name"; exit 1 ;;
esac
shift_columns=0
condor_args=()
while [ $# -gt 0 ]; do
    case "$1" in
        --shift)
            [ $# -ge 2 ] || { echo "--shift needs a value, 0 or 1"; exit 1; }
            shift_columns="$2"; shift 2 ;;
        --shift=*) shift_columns="${1#--shift=}"; shift ;;
        *) condor_args+=("$1"); shift ;;
    esac
done
case "$shift_columns" in
    0 | 1) ;;
    *) echo "--shift is 0 or 1, not: $shift_columns"; exit 1 ;;
esac
for d in "$dir1" "$dir2"; do
    [ -d "$d" ] || { echo "no such directory: $d"; exit 1; }
    # an SU(2) DMRG run (psi.jld2 or u1/, symlinks too): its state is the U(1) export u1/ (SU2DMRG/export_u1.jl)
    if [ -e "$d/psi.jld2" ] || [ -L "$d/psi.jld2" ] || [ -e "$d/u1" ] || [ -L "$d/u1" ]; then
        [ -f "$d/u1/u1_mps.json" ] || { echo "SU(2) DMRG run without the U(1) state $d/u1/u1_mps.json" \
            "(julia --project=SU2DMRG SU2DMRG/export_u1.jl $d/psi.jld2 $d/u1)"; exit 1; }
        echo "SU(2) DMRG run, the U(1) state: $d/u1"
    fi
done
condor_submit "$(dirname "$(realpath "$0")")/SendJobsOverlap.sub" dir1="$dir1" dir2="$dir2" log_name="$log_name" \
    shift="$shift_columns" "${condor_args[@]}"
