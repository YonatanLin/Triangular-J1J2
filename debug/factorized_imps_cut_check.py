"""
Cluster diagnostic for the factorized Gutzwiller iMPS runs on YC6 (Lx 2, flux 1), which failed in
factorized_gutzwiller.infinite.initial_imps_from_finite -> temfpy MPS_to_iMPS -> MPS.extract_segment with
"Number of sites must be an integer multiple of 6", while the same call works locally (tenpy 1.1.1, temfpy 0.3.3,
cut 36). Prints the environment (versions, optimize flag, the python line of RunGutzwiller.sh), the cuts the pipeline
computes, the lattice order around them, and then runs the failing step and the whole pipeline (virtual parity 1) at
small bond dimensions. Cause: tenpy 1.1.0's extract_segment (divmod(last - first, ...), fixed in 1.1.1); the guess is
now cut out as a chain (initial_imps_from_finite).
Submit with condor_submit debug/factorized_imps_cut_check.sub (from the code directory); output goes to
/storage/ph_keselman/yonlin/TriangularJ1J2/factorized_imps_cut_check.out / .err
"""
import os
import sys
import platform
import traceback
import warnings
import logging

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE_DIR)
warnings.simplefilter("ignore")
logging.disable(logging.INFO)
import matplotlib
matplotlib.use("Agg")
import numpy as np
import tenpy
import temfpy

print(f"host {platform.node()}, python {sys.executable} {platform.python_version()}, optimize flag {sys.flags.optimize}, "
      f"PYTHONOPTIMIZE={os.environ.get('PYTHONOPTIMIZE')}")
print(f"tenpy {tenpy.__version__} ({tenpy.__file__}), temfpy {temfpy.__version__} ({temfpy.__file__}), "
      f"numpy {np.__version__}")
run_script = os.path.join(CODE_DIR, "JobUtilities", "RunGutzwiller.sh")
if os.path.isfile(run_script):
    print(f"--- {run_script}:")
    print(open(run_script).read())
    print("---")
else:
    print(f"no {run_script}")

from tenpy.networks.site import FermionSite
import Gutzwiller as G
import factorized_gutzwiller.infinite as FI

Lx, Ly, flux = 2, 6, 1.0
spec = G.TriangularGutzwillerSpec("YC", "Dirac")
_, C, lat = G.GetFluxSlaterMPS(spec, Lx, Ly, True, FermionSite(conserve="N"),
                               {"chi_max": 8, "svd_min": 5e-7, "degeneracy_tol": 1e-12}, "infinite", 0, flux=flux,
                               build_mps=False)
print(f"cut {C['cut']} cut_guess {C['cut_guess']} n_guess {C['n_guess']} sites_per_cell {C['sites_per_cell']} "
      f"(local: cut 600 cut_guess 72 n_guess 6 sites_per_cell 24)")
lat_guess = spec.fermion_lattice(FermionSite(conserve="N"), C["n_guess"] * Lx, Ly, True, "finite")
print(f"guess lattice: Ls {lat_guess.Ls}, N_sites {lat_guess.N_sites}, order rows 0..{2 * Ly + 1}:\n"
      f"{lat_guess.order[:2 * Ly + 2]}")
print(f"mps index of [x, 0, 0], x = 0..{C['n_guess'] * Lx - 1}: "
      f"{[int(lat_guess.lat2mps_idx([x, 0, 0])) for x in range(C['n_guess'] * Lx)]}")

cell, cut = C["sites_per_cell"] // 2, C["cut_guess"] // 2
print(f"MPS_to_iMPS arguments: sites_per_cell {cell}, cut {cut}, unit_cell_width {cell // Ly}; "
      f"cut % Ly = {cut % Ly} (must be 0)")
try:
    g, err, _ = FI.initial_imps_from_finite(C["C_guess_short"], C["C_guess_long"], cell, cut, 8, 16, Ly)
    print(f"OK: iMPS L {g.L}, unit_cell_width {g.unit_cell_width}, chi {max(g.chi)}, MPS_to_iMPS error {err}")
except Exception:
    traceback.print_exc(file=sys.stdout)
    print("FAILED")

# the whole pipeline at small bond dimensions (chi0 16, chi 32), outputs in a temporary directory
import tempfile
out_dir = tempfile.mkdtemp(prefix="factorized_imps_check_")
os.chdir(out_dir)
G.local = False
try:
    G.SpinonMeanFieldGutzwillerProjection(spec, Ly, "infinite", 0, Lx=Lx, chi_max=32, flux=flux, virtual_parity=1,
                                          gutz_method="factorized", sector_chi_max=16)
    print(f"pipeline OK, outputs in {out_dir}: {sorted(os.listdir(out_dir))}")
    print(open(G.FACTORIZED_DIAGNOSTICS_FILE).read())
except Exception:
    traceback.print_exc(file=sys.stdout)
    print("pipeline FAILED")
