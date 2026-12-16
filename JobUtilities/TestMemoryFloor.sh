#!/bin/bash
# test of the memory floor of RunSU2DMRG.sh (memory_floor.py): the same SU(2) iDMRG run, with and without the floor,
# must give the same results, and the floor run must have held its ballast. On a cluster node (Linux: the floor reads
# /proc), as a condor job (TestMemoryFloor.sub) or directly:
#   TestMemoryFloor.sh <out_dir>
# YC4 infinite (Lx = 2, SU2DMRG/geometries), J2 = 0.125, D = 100, 200 (3 sweeps each) from one initial state (out_dir/init,
# made first without the floor: the runs would otherwise start from different random states), each run in
# out_dir/floor and out_dir/no_floor (the floor run first: as a condor job, its ballast is the job's peak memory early,
# so that the job itself isn't held for using < 20% of its request). One julia thread and one MKL thread, so that the two runs do the same arithmetic.
# The request is 16000 MB, so the floor (25%) is 4000 MB, above julia's ~1-2 GB here: the ballast is up all along, the
# hardest case for the run next to it. Takes ~15-30 min (julia compiles SU2DMRG in each of the 3 runs on the cluster).
# Compared: every number in results.json but the times and memory (energies per sweep and stage, discarded weights,
# errors, bond dimensions, nn / nnn bond energies, entanglement spectrum), to 1e-10 relative; the correlation lengths
# (from KrylovKit's eigsolve, converged to its own tolerance) to 1e-6; spin_corr_x.csv to 1e-10. Exit 0 if they agree.
# The julia setup and python as in RunSU2DMRG.sh (JULIA_SETUP, JULIA, PYTHON).
if [ $# -ne 1 ]; then
    echo "usage: $0 <out_dir>"
    exit 1
fi
out_dir=$(realpath -m "$1")
code_dir=$(dirname "$(dirname "$(realpath "$0")")")
wrapper=$code_dir/JobUtilities/RunSU2DMRG.sh
geometry=$code_dir/SU2DMRG/geometries/triangular_YC_infinite_Lx2_Ly4.json
PYTHON=${PYTHON:-/Local/ph_keselman/anaconda3/envs/tenpy/bin/python}
mem_MB=16000
export JULIA_THREADS=1 BLAS_THREADS=1 MEMORY_LOG_EVERY=20 PYTHON
set -e
mkdir -p "$out_dir"
echo "$(date '+%F %T') host $(hostname), out_dir $out_dir"

echo "$(date '+%F %T') the initial state (no floor)"
MEMORY_FLOOR_PERCENT=0 bash "$wrapper" "$geometry" 0.125 0 50 2 None None 1 "$mem_MB" "$out_dir/init" \
    > "$out_dir/init.out" 2>&1
for name in floor no_floor; do
    percent=0
    [ "$name" = floor ] && percent=25
    echo "$(date '+%F %T') run $name (MEMORY_FLOOR_PERCENT=$percent)"
    rm -rf "${out_dir:?}/$name"  # a fresh run (the wrapper would continue from a checkpoint)
    MEMORY_FLOOR_PERCENT=$percent bash "$wrapper" "$geometry" 0.125 0 100-200 3 None "$out_dir/init/psi.jld2" 1 \
        "$mem_MB" "$out_dir/$name" > "$out_dir/$name.out" 2>&1
done
echo "$(date '+%F %T') comparing"

"$PYTHON" - "$out_dir" <<'EOF'
import json, sys
from pathlib import Path
import numpy as np

out_dir = Path(sys.argv[1])
NOT_COMPARED = {"time", "gc_time", "maxrss_MB", "out_dir"}  # differ between any two runs
LOOSE = {"correlation_lengths_sites"}
failures, max_dev, n_numbers, n_identical = [], {}, 0, 0

def compare(a, b, path, tol):
    global n_numbers, n_identical
    key = path.rsplit(".", 1)[-1]
    if key in NOT_COMPARED:
        return
    tol = 1e-6 if key in LOOSE else tol
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            failures.append(f"{path}: keys {sorted(a)} != {sorted(b)}")
        for k in a.keys() & b.keys():
            compare(a[k], b[k], f"{path}.{k}", tol)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            failures.append(f"{path}: length {len(a)} != {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, f"{path}[{i}]", tol)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        n_numbers += 1
        n_identical += a == b
        dev = abs(a - b) / max(abs(a), abs(b), 1e-300) if a != b else 0.0
        group = "correlation lengths" if tol > 1e-10 else "results.json"
        max_dev[group] = max(max_dev.get(group, 0.0), dev)
        if dev > tol:
            failures.append(f"{path}: {a!r} != {b!r} (relative {dev:.1e})")
    elif a != b:
        failures.append(f"{path}: {a!r} != {b!r}")

results = {name: json.loads((out_dir / name / "results.json").read_text()) for name in ("no_floor", "floor")}
for name, r in results.items():
    if r.get("status") != "done":
        failures.append(f"{name}: status {r.get('status')}")
compare(results["no_floor"], results["floor"], "results", 1e-10)

C = {name: np.loadtxt(out_dir / name / "spin_corr_x.csv") for name in ("no_floor", "floor")}
dev_C = np.max(np.abs(C["no_floor"] - C["floor"]))
max_dev["spin_corr_x.csv (absolute)"] = dev_C
if C["no_floor"].shape != C["floor"].shape or dev_C > 1e-10:
    failures.append(f"spin_corr_x.csv: max deviation {dev_C:.1e}")

# the floor run held ballast (memory.log: time, julia RSS, julia peak, ballast, sum), the other none
def ballast(name):
    rows = [line.split(", ") for line in (out_dir / name / "memory.log").read_text().splitlines()
            if line[:2] == "20" and line.count(", ") == 4]
    return [(float(r[1]), float(r[3])) for r in rows]
floor_rows, no_floor_rows = ballast("floor"), ballast("no_floor")
# the ballast must be up whenever julia was below the floor by more than a chunk (julia may outgrow the floor)
floor_MB = float((out_dir / "floor" / "memory.log").read_text().split("memory floor: ")[1].split(" MB")[0])
if not floor_rows or not any(b > 0 for _, b in floor_rows):
    failures.append(f"floor run: no ballast in memory.log ({floor_rows})")
if any(b == 0 and rss < floor_MB - 1024 for rss, b in floor_rows):
    failures.append(f"floor run: no ballast while julia was below the floor of {floor_MB:.0f} MB ({floor_rows})")
if any(b > 0 for _, b in no_floor_rows):
    failures.append("no_floor run: ballast in memory.log")

print(f"E per site: no floor {results['no_floor']['E_per_site']!r}, floor {results['floor']['E_per_site']!r}")
print(f"{n_numbers} numbers of results.json compared, {n_identical} identical; largest relative deviations:",
      {k: f"{v:.1e}" for k, v in max_dev.items()})
print("floor run, julia RSS / ballast (MB) at its log lines:", [f"{r:.0f} / {b:.0f}" for r, b in floor_rows])
if failures:
    print("FAILED:\n  " + "\n  ".join(failures[:50]))
    sys.exit(1)
print("PASSED: the memory floor doesn't change the results")
EOF
