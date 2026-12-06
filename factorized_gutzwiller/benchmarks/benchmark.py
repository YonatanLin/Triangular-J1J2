"""Benchmark: factorized projection vs the old TeMFpy pipeline on YC triangular cylinders.

For each (Lx, chi0) the new pipeline builds the sector MPS at chi0 and projects with zip-up +
fit to chi_P.  The old pipeline builds the interleaved 2L-site MPS with chi_max = chi0^2
(the bond dimension the product state would need) and runs abrikosov_ph + SVD compression;
it is skipped where chi0^2 exceeds ``--old-chi-limit``.

Output CSV columns: Lx, Ly, L, chi0, chi_P, pipeline, time_s, peak_MB, chi_unprojected,
mean_nn_SS, fidelity_vs_old, fidelity_bf (L <= --bf-max-L), overlap_final, sweeps.

Usage:  python -m factorized_gutzwiller.benchmarks.benchmark --Ly 4 --Lx 3 4 6 8 --chi0 32 64 128 --chi-P 128
"""
import argparse
import csv
import time
import tracemalloc
import warnings

import numpy as np

from factorized_gutzwiller.core import projected_spin_mps, sector_orbitals
from factorized_gutzwiller.lattice import triangular_yc_hoppings, nn_bonds
from factorized_gutzwiller.reference import (old_pipeline_projected, spin_correlations_mps, mps_fidelity,
                                             brute_force_projected, fidelity)


def mean_nn(SS, Lx, Ly):
    return float(np.mean([SS[i, j].real for i, j in nn_bonds(Lx, Ly)]))


def run(args):
    rows = []
    for Lx in args.Lx:
        L = Lx * args.Ly
        H = triangular_yc_hoppings(Lx, args.Ly, args.flux, twist=args.twist)
        N_up = L // 2 + args.Sz2 // 2 if args.Sz2 else L // 2
        N_dn = L - N_up
        try:
            sector_orbitals(H, N_up), sector_orbitals(H, N_dn)
        except ValueError as ex:
            print(f"Lx={Lx}: skipped ({ex})")
            continue
        ref = None
        if L <= args.bf_max_L:
            ref = brute_force_projected(sector_orbitals(H, N_up)[0], sector_orbitals(H, N_dn)[0])
        for chi0 in args.chi0:
            trunc = {"chi_max": chi0, "svd_min": args.svd_min, "degeneracy_tol": 1e-12}
            new, diag = projected_spin_mps(H, H, N_up, N_dn, trunc, args.chi_P, method="fit",
                                           max_sweeps=args.max_sweeps, tol=args.tol)
            SS_new = mean_nn(spin_correlations_mps(new), Lx, args.Ly)
            row_new = dict(Lx=Lx, Ly=args.Ly, L=L, chi0=f"{diag['chi0_up']}/{diag['chi0_dn']}",
                           chi_P=diag["chi_P"], pipeline="factorized", time_s=diag["timings"]["total"],
                           peak_MB=diag["peak_memory_MB"], chi_unprojected="", mean_nn_SS=SS_new,
                           fidelity_vs_old="", fidelity_bf=fidelity(new, ref) if ref is not None else "",
                           overlap_final=diag["overlap_history"][-1],
                           sweeps=len(diag["overlap_history"]) - 1)
            row_old = None
            if chi0 ** 2 <= args.old_chi_limit:
                _, C_up, _ = sector_orbitals(H, N_up)
                _, C_dn, _ = sector_orbitals(H, N_dn)
                tracemalloc.start()
                tracemalloc.reset_peak()
                t0 = time.perf_counter()
                old, chi_unproj = old_pipeline_projected(
                    C_up, C_dn, {"chi_max": chi0 ** 2, "svd_min": args.svd_min, "degeneracy_tol": 1e-12},
                    chi_P=args.chi_P)
                t_old = time.perf_counter() - t0
                peak_old = tracemalloc.get_traced_memory()[1] / 2 ** 20
                tracemalloc.stop()
                fid = mps_fidelity(new, old)
                row_new["fidelity_vs_old"] = fid
                row_old = dict(Lx=Lx, Ly=args.Ly, L=L, chi0=chi0 ** 2, chi_P=max(old.chi), pipeline="old",
                               time_s=t_old, peak_MB=peak_old, chi_unprojected=chi_unproj,
                               mean_nn_SS=mean_nn(spin_correlations_mps(old), Lx, args.Ly),
                               fidelity_vs_old=1.0, fidelity_bf=fidelity(old, ref) if ref is not None else "",
                               overlap_final="", sweeps="")
            for r in (row_new, row_old):
                if r is not None:
                    rows.append(r)
                    print({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
            with open(args.out, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--Ly", type=int, default=4)
    p.add_argument("--Lx", type=int, nargs="+", default=[3, 4, 6, 8])
    p.add_argument("--chi0", type=int, nargs="+", default=[16, 32, 64])
    p.add_argument("--chi-P", dest="chi_P", type=int, default=128)
    p.add_argument("--flux", type=float, default=np.pi / 2)
    p.add_argument("--twist", type=float, default=0.3, help="boundary twist lifting Dirac degeneracies")
    p.add_argument("--Sz2", type=int, default=0, help="2*Sz = N_up - N_dn (Zeeman sector)")
    p.add_argument("--svd-min", dest="svd_min", type=float, default=1e-7)
    p.add_argument("--max-sweeps", dest="max_sweeps", type=int, default=4)
    p.add_argument("--tol", type=float, default=1e-8)
    p.add_argument("--old-chi-limit", dest="old_chi_limit", type=int, default=4096)
    p.add_argument("--bf-max-L", dest="bf_max_L", type=int, default=16, help="brute-force fidelity up to this L")
    p.add_argument("--out", default="benchmark_results.csv")
    args = p.parse_args()
    warnings.simplefilter("ignore")
    run(args)


if __name__ == "__main__":
    main()
