"""
Adiabatic flux insertion in the J1J2 DMRG (He, Zaletel, Oshikawa, Pollmann, PRX 7, 031020 (2017); Hu, Zhu, Eggert, He,
PRL 123, 207203 (2019)): the spin flux theta through the cylinder is increased in small steps, the DMRG at each flux
starting from the state (and, for an iMPS, the environments) of the previous one.

The flux is in units of pi throughout (flux = theta / pi), as the "flux" of the Gutzwiller runs. The model is
Main.GenerateJ1J2SpinModel with theta = pi * flux (tenpy's coupling_strength_add_ext_flux: the phase on the bonds
across the cylinder's boundary, the same MPO at every flux). In this gauge the xy correlations across the boundary
carry the phase too, so they are not translation invariant around the cylinder (the zz ones are).

FluxInsertionJ1J2DMRG writes into its results directory:
    flux_params.json      the parameters of the run (checked when resuming)
    flux_scan.csv         one row per accepted flux (FLUX_SCAN_COLUMNS), appended as the run goes
    flux_rejected.csv     the steps rejected by the adiabaticity check, before they were refined
    flux_status.txt       running / done / adiabaticity_lost, with the last accepted flux
    flux_checkpoint.pkl   the state at the last accepted flux (and flux_checkpoint_prev.pkl at the one before), from
                          which a run in the same directory resumes
    flux_<flux>pi/        the correlations (J1J2CorrelationsOutput), entanglement spectrum and, for an iMPS, the
                          transfer matrix spectrum at each accepted flux
and, on the cluster, CreateTriangularFluxInput.py writes initial_psi_dir.txt, the path of the initial state.

ramp = "J1_e2" ramps instead the NN coupling J1_e2 around the YC cylinder (Main.GenerateJ1J2SpinModel with J1_e2, no
flux, the real model) from the isotropic 1.0 to J1_e2_max in steps of J1_e2_step, with the same adiabatic steps,
checks, checkpoints and outputs: the files have the same names, the columns flux, flux_step, flux_dir of the scan
are J1_e2, J1_e2_step, J1_e2_dir (RampScanColumns) and the directories J1_e2_<value>/ (RampDirName).
"""
import copy
import csv
import json
import os
import pickle
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tenpy.algorithms import dmrg
from tenpy.networks.mps import TransferMatrix
from tenpy.networks.site import SpinHalfSite
from tenpy.tools.misc import TenpyInconsistencyError

from Main import (GenerateJ1J2SpinModel, TriangularDMRGSpec, KagomeDMRGSpec, CorrelationsLattice,
                  J1J2CorrelationsOutput, PlotLattice, CheckU1SymmetricMPS, TriangularGeometryDirName, glob_results_dir,
                  local, DEFAULT_DELZ, IsDefaultDelz)
from ResultsIO import LoadPsi
from WaveFunctionProperties import CalculateSpinSpinCorrelationComponents

FLUX_PARAMS_FILE = "flux_params.json"
FLUX_SCAN_FILE = "flux_scan.csv"
FLUX_REJECTED_FILE = "flux_rejected.csv"
FLUX_STATUS_FILE = "flux_status.txt"
CHECKPOINT_FILE = "flux_checkpoint.pkl"
CHECKPOINT_PREV_FILE = "flux_checkpoint_prev.pkl"
INITIAL_PSI_DIR_FILE = "initial_psi_dir.txt"

FLUX_SCAN_COLUMNS = ["index", "flux", "flux_step", "E", "S_cut", "S_max", "max_chi", "max_trunc_err", "sweeps",
                     "converged", "Delta_E", "Delta_S", "fidelity", "infidelity_per_step2", "minus_log_lambda_Sz0", "minus_log_lambda_Sz1",
                     "flux_dir"]

# the parameters of flux_params.json that a resumed run must share with the run it resumes (the others, e.g.
# flux_max, flux_step, max_sweeps, chi_max and the adiabaticity thresholds, may change between the two)
PHYSICAL_PARAMS = ("lattice", "geometry", "Lx", "Ly", "bc", "bc_MPS", "conserve", "J2", "Delz", "initial_psi_dir",
                   "ramp")

FLUX_TOL = 1e-10
FLUX_STEP_DEFAULT = 0.1  # flux_step (units of pi), left out of the run directory name
J1_E2_STEP_DEFAULT = 0.05  # J1_e2_step of the J1_e2 ramp, left out of the run directory name
MAX_E_DROP_DEFAULT = 1.0e-7  # the energy noise allowed in the energy check of the flux steps (MinimalStepEnergy)
# the ramped parameters and their starting values (the isotropic model without flux)
RAMP_START = {"flux": 0.0, "J1_e2": 1.0}
# defaults of the PHYSICAL_PARAMS missing from the flux_params.json of the runs from before they existed
PHYSICAL_PARAMS_DEFAULTS = {"ramp": "flux"}

# exceptions of the DMRG of a flux step that reject the step (and refine it) instead of stopping the run: tenpy's
# consistency checks (e.g. the truncation error above max_trunc_err) and an SVD that did not converge
STEP_FAILURES = (TenpyInconsistencyError, np.linalg.LinAlgError)


class FluxConvergenceWarning(UserWarning):
    """ The DMRG at a flux reached max_sweeps without converging (energy and entropy, DMRGEngine.is_converged) """


class AdiabaticityLost(RuntimeError):
    """ A flux step failed the adiabaticity check even after max_refinements halvings. The checkpoint still holds
        the last accepted state. """


class EnergyDropped(RuntimeError):
    """ The DMRG of a flux step was stopped, its energy (.E) being below that of the previous flux """

    def __init__(self, E, E_min, sweeps):
        super().__init__(f"energy {E:.10f} after {sweeps} sweeps, {E_min - E:.2e} below the allowed {E_min:.10f} (the "
                         f"energy of the previous flux minus max_E_drop)")
        self.E = E


class InitialStateNotConverged(RuntimeError):
    """ The DMRG at the starting flux (from the initial state, or the checkpoint when resuming) did not converge or
        moved away from the state it started from. """


# every non converged flux is reported, not only the first one of each line of code
warnings.simplefilter("always", FluxConvergenceWarning)


def FluxDirName(flux):
    """ the directory of the outputs at flux (units of pi) inside the results directory """
    return f"flux_{flux:.6f}pi/"


def RampDirName(ramp, value):
    """ the directory of the outputs at value of the ramped parameter inside the results directory """
    return FluxDirName(value) if ramp == "flux" else f"{ramp}_{value:.6f}/"


def RampScanColumns(ramp):
    """ the columns of flux_scan.csv of a ramp of ramp: FLUX_SCAN_COLUMNS with flux renamed """
    return [col.replace("flux", ramp, 1) if col.startswith("flux") else col for col in FLUX_SCAN_COLUMNS]


def RampLabel(ramp, value):
    return f"flux {value} pi" if ramp == "flux" else f"{ramp} {value}"


def FluxDMRGOptions(chi_max, max_sweeps, min_sweeps=2, max_E_err=1.0e-8, max_S_err=1.0e-5, svd_min=1.0e-7,
                    start_env=1):
    """ The tenpy DMRG options of a flux step: no mixer (it helps the DMRG leave a metastable state, which past
        flux pi is the state tracked), chi_max from the first sweep (no chi_list, the environments are reused),
        converged when both the energy and the entropy changes of a sweep are below max_E_err (relative) and
        max_S_err (DMRGEngine.is_converged), at most max_sweeps sweeps (tenpy stops once its sweep count exceeds
        its max_sweeps, so it gets max_sweeps - 1). start_env: sweeps of the iMPS environments before the
        optimization. """
    if not 2 <= min_sweeps <= max_sweeps:
        raise ValueError(f"need 2 <= min_sweeps <= max_sweeps (the convergence compares two sweeps), got "
                         f"min_sweeps = {min_sweeps}, max_sweeps = {max_sweeps}")
    return {"mixer": False, "trunc_params": {"chi_max": int(chi_max), "svd_min": svd_min}, "combine": True,
            "max_E_err": max_E_err, "max_S_err": max_S_err, "min_sweeps": int(min_sweeps),
            "max_sweeps": int(max_sweeps) - 1, "N_sweeps_check": 1, "start_env": int(start_env)}


class _EnergyBoundDMRGEngine(dmrg.TwoSiteDMRGEngine):
    """ TwoSiteDMRGEngine that stops with EnergyDropped once the energy is below E_min (None: no bound) after two
        consecutive sweeps, or after the last one (check_final_energy, called when the run is over). The first sweep
        does not count: the reused environments are still those of the previous flux, which lowers the energy per site
        read from their growth by much more than a flux step changes it (YC4: by 1e-4 - 1e-2, at every step). """

    def __init__(self, psi, model, options, E_min=None, **kwargs):
        super().__init__(psi, model, options, **kwargs)
        self.E_min = E_min

    def status_update(self, *args, **kwargs):  # called by tenpy after each sweep (N_sweeps_check = 1)
        super().status_update(*args, **kwargs)
        energies = np.real(self.sweep_stats["E"][1:])
        if self.E_min is not None and len(energies) >= 2 and max(energies[-2:]) < self.E_min:
            raise EnergyDropped(float(energies[-1]), self.E_min, self.sweeps)

    def check_final_energy(self):
        E = float(np.real(self.sweep_stats["E"][-1]))
        if self.E_min is not None and E < self.E_min:
            raise EnergyDropped(E, self.E_min, self.sweeps)


def MinimalStepEnergy(ramp, value, E_prev, max_E_drop):
    """ the energy below which the DMRG at value of the ramped parameter is stopped, E_prev being the energy at the
        last accepted value: E_prev - max_E_drop max(1, |E_prev|) for a flux up to 2 pi, None (no bound) beyond it, for
        the other ramps and for max_E_drop = None. """
    if ramp != "flux" or max_E_drop is None or value > 2.0 + FLUX_TOL:
        return None
    return E_prev - max_E_drop * max(1.0, abs(E_prev))


def Fidelity(psi_a, psi_b):
    """ |<psi_a|psi_b>|: per unit cell for an iMPS (the dominant eigenvalue of the mixed transfer matrix, the whole
        overlap of two different iMPS is 0), the whole overlap for a finite MPS """
    if psi_a.finite:
        return float(abs(psi_a.overlap(psi_b)))
    return float(abs(psi_a.overlap(psi_b, understood_infinite=True)))


def AdiabaticStepCheck(fidelity, flux_step, prev_infidelity_per_step2, min_fidelity, max_infidelity_ratio,
                       infidelity_floor):
    """
        Whether the step of flux_step from the last accepted state, of fidelity with it, is adiabatic: (ok, reason).
        - fidelity >= min_fidelity, and
        - for an adiabatic evolution 1 - F ~ chi_F flux_step^2 with a smooth fidelity susceptibility chi_F, while a
          jump to another state (a level crossing, or the DMRG tunneling out of the tracked state) does not vanish
          with the step. So (1 - F) / flux_step^2 must not exceed max_infidelity_ratio times its value at the last
          accepted step (taken at least infidelity_floor / flux_step^2 there, so that the truncation noise of a tiny
          infidelity does not count as a jump). max_infidelity_ratio = None skips this check.
    """
    infidelity = 1.0 - fidelity
    if fidelity < min_fidelity:
        return False, f"fidelity {fidelity:.6f} < min_fidelity {min_fidelity}"
    if max_infidelity_ratio is not None and prev_infidelity_per_step2 is not None and infidelity > infidelity_floor:
        reference = max(prev_infidelity_per_step2, infidelity_floor / flux_step ** 2)
        ratio = (infidelity / flux_step ** 2) / reference
        if ratio > max_infidelity_ratio:
            return False, (f"(1 - F) / step^2 = {infidelity / flux_step ** 2:.3e} is {ratio:.1f} times that of the "
                           f"previous step (max_infidelity_ratio {max_infidelity_ratio})")
    return True, ""


def TransferMatrixSpectrum(psi, charge_sector, n_eigs):
    """ the n_eigs largest (in magnitude) eigenvalues of the transfer matrix of the unit cell of the iMPS psi in
        charge_sector (2 Sz of the operator, e.g. [2] for Sz = 1), largest first. -ln|lambda| is the inverse
        correlation length in unit cells, arg(lambda) the momentum along the cylinder per unit cell """
    T = TransferMatrix(psi, psi, charge_sector=charge_sector, form="B")
    eigs, _ = T.eigenvectors(n_eigs, which="LM")
    eigs = np.asarray(eigs)
    return eigs[np.argsort(-np.abs(eigs))]


def _SaveTransferMatrixSpectrum(flux_dir, name, eigs):
    np.savetxt(flux_dir + f"transfer_matrix_{name}.csv",
               np.column_stack([np.abs(eigs), np.angle(eigs), -np.log(np.abs(eigs))]),
               header="abs_lambda arg_lambda minus_log_abs_lambda")


def _SaveEntanglementSpectrum(flux_dir, psi):
    """ the Schmidt values of the cut of S_cut (CutBond) with their 2 Sz charges: charge -ln(s^2) per row """
    rows = []
    for charges, s in psi.entanglement_spectrum(by_charge=True)[_CutBond(psi)]:
        for value in s:
            rows.append([np.asarray(charges).ravel()[0], value])
    np.savetxt(flux_dir + "entanglement_spectrum.csv", np.array(rows), header="two_Sz minus_log_s2")


def _CutBond(psi):
    """ the bond of S_cut: between the unit cells of an iMPS, the middle of a finite MPS """
    return 0 if not psi.finite else psi.L // 2


def _EntanglementEntropies(psi):
    S = psi.entanglement_entropy()
    if psi.finite:
        # entanglement_entropy of a finite MPS has the L - 1 inner bonds, bond i at index i - 1
        return float(S[psi.L // 2 - 1]), float(np.max(S))
    return float(S[0]), float(np.max(S))


def _Csv(path, columns, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(columns)
        writer.writerow(row)
        f.flush()
        os.fsync(f.fileno())


def ReadFluxScan(results_dir):
    """ flux_scan.csv of results_dir as a dict column: np.array (the directory column, flux_dir or J1_e2_dir, as
        strings) """
    with open(os.path.join(results_dir, FLUX_SCAN_FILE), newline="") as f:
        reader = csv.DictReader(f)
        rows, columns = list(reader), reader.fieldnames
    return {col: np.array([row[col] for row in rows]) if col.endswith("_dir")
            else np.array([float(row[col]) for row in rows]) for col in columns}


def _TruncateFluxScan(results_dir, max_flux):
    """ drops the rows of flux_scan.csv beyond max_flux (resuming from the previous checkpoint) """
    path = os.path.join(results_dir, FLUX_SCAN_FILE)
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    kept = [rows[0]] + [row for row in rows[1:] if float(row[1]) <= max_flux + FLUX_TOL]
    dropped = [row[-1] for row in rows[1:] if float(row[1]) > max_flux + FLUX_TOL]
    if dropped:
        print(f"resuming from flux {max_flux}: dropped the rows of {dropped} from {FLUX_SCAN_FILE} (their "
              f"directories are stale until recomputed)")
        with open(path, "w", newline="") as f:
            csv.writer(f).writerows(kept)


def _WriteStatus(results_dir, status, flux, detail="", ramp="flux"):
    with open(results_dir + FLUX_STATUS_FILE, "w") as f:
        f.write(f"{status}\nlast accepted {RampLabel(ramp, flux)}\n{detail}\n")


def SaveCheckpoint(results_dir, state):
    """ state (psi, flux, ...) to flux_checkpoint.pkl, the one before moved to flux_checkpoint_prev.pkl. The new
        file is written in full before anything is moved, so that an interruption at any point leaves a complete
        checkpoint (flux_checkpoint.pkl, or flux_checkpoint_prev.pkl if it stopped between the two moves). """
    path, prev_path, tmp_path = (results_dir + CHECKPOINT_FILE, results_dir + CHECKPOINT_PREV_FILE,
                                 results_dir + CHECKPOINT_FILE + ".tmp")
    with open(tmp_path, "wb") as f:
        pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
        f.flush()
        os.fsync(f.fileno())
    if os.path.exists(path):
        os.replace(path, prev_path)
    os.replace(tmp_path, path)


def LoadCheckpoint(results_dir):
    """ the state of flux_checkpoint.pkl, or of flux_checkpoint_prev.pkl if the former is missing or unreadable;
        None if there is no checkpoint """
    for fname in (CHECKPOINT_FILE, CHECKPOINT_PREV_FILE):
        path = results_dir + fname
        if not os.path.exists(path):
            continue
        try:
            with open(path, "rb") as f:
                state = pickle.load(f)
        except Exception as e:  # a truncated file: fall back to the previous checkpoint
            print(f"could not read {path} ({e!r})")
            continue
        if fname == CHECKPOINT_PREV_FILE:
            warnings.warn(f"resuming from {CHECKPOINT_PREV_FILE} (flux {state['flux']} pi)")
        return state
    return None


def FluxInsertionCaseDirName(spec, Lx, Ly, bc, bc_MPS, init_name, J2, Delz, chi_max, flux_step, ramp="flux",
                             J1_e2_step=J1_E2_STEP_DEFAULT):
    """ (geometry dir, params dir) of a flux insertion, as the DMRG case directories:
        <bc_MPS>_init_<init_name>_J2_<J2>[_Delz_<Delz>]_chi_<chi_max>[_dflux_<flux_step>]/, Delz and flux_step only
        when not the defaults (DEFAULT_DELZ, FLUX_STEP_DEFAULT). init_name: a short name of the initial state, given by
        hand (its path is in INITIAL_PSI_DIR_FILE of the directory, CreateTriangularFluxCaseDir).
        The J1_e2 ramp: _rampJ1e2[_dJ1e2_<J1_e2_step>] in place of _dflux_ (J1_e2_step when not J1_E2_STEP_DEFAULT). """
    if ramp not in RAMP_START:
        raise ValueError(f"ramp must be one of {list(RAMP_START)}, got {ramp!r}")
    geometry_dir = (TriangularGeometryDirName(Lx, Ly, bc, spec.geometry) if isinstance(spec, TriangularDMRGSpec)
                    else f"Kagome_Lx_{Lx}_Ly_{Ly}/")
    params_dir = f"{bc_MPS}_init_{init_name}_J2_{J2}"
    if not IsDefaultDelz(Delz):
        params_dir += f"_Delz_{Delz}"
    params_dir += f"_chi_{chi_max}"
    if ramp == "J1_e2":
        params_dir += "_rampJ1e2"
        if abs(float(J1_e2_step) - J1_E2_STEP_DEFAULT) > FLUX_TOL:
            params_dir += f"_dJ1e2_{J1_e2_step}"
    elif abs(float(flux_step) - FLUX_STEP_DEFAULT) > FLUX_TOL:
        params_dir += f"_dflux_{flux_step}"
    return geometry_dir, params_dir + "/"


def FluxInsertionResultsDir(spec, Lx, Ly, bc, bc_MPS, init_name, J2, Delz, chi_max, flux_step, ramp="flux",
                            J1_e2_step=J1_E2_STEP_DEFAULT):
    """ the local results directory of the flux insertion (on the cluster the run directory, ./) """
    return (glob_results_dir + spec.local_results_dir_name + "FluxInsertion/" +
            "".join(FluxInsertionCaseDirName(spec, Lx, Ly, bc, bc_MPS, init_name, J2, Delz, chi_max, flux_step, ramp,
                                             J1_e2_step)))


def CreateTriangularFluxCaseDir(main_results_dir, Lx, Ly, bc, bc_MPS, geometry, initial_psi_dir, init_name, J2,
                                chi_max, Delz=DEFAULT_DELZ, flux_step=FLUX_STEP_DEFAULT, ramp="flux",
                                J1_e2_step=J1_E2_STEP_DEFAULT, **_):
    """ the cluster run directory of a triangular flux insertion, main_results_dir + FluxInsertionCaseDirName, created
        (CreateTriangularFluxInput.py) with the path of the initial state in its INITIAL_PSI_DIR_FILE; the other run
        parameters are not in the name """
    results_dir = main_results_dir + "".join(FluxInsertionCaseDirName(
        TriangularDMRGSpec(geometry), Lx, Ly, bc, bc_MPS, init_name, J2, Delz, chi_max, flux_step, ramp, J1_e2_step))
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    with open(results_dir + INITIAL_PSI_DIR_FILE, "w") as f:
        f.write(str(initial_psi_dir) + "\n")
    return results_dir


class _FluxRun:
    """ The state of a flux insertion between the steps of FluxInsertionJ1J2DMRG """

    def __init__(self, spec, lat, lat_for_corr, fig_lat, J2, Delz, results_dir, save_correlations, n_tm_eigs,
                 ramp="flux"):
        self.spec, self.lat, self.lat_for_corr, self.fig_lat = spec, lat, lat_for_corr, fig_lat
        self.J2, self.Delz = J2, Delz
        self.ramp = ramp
        self.results_dir = results_dir
        self.save_correlations = save_correlations
        self.n_tm_eigs = n_tm_eigs

    def run_dmrg(self, psi, flux, options, init_env_data=None, E_min=None):
        """ DMRG of the model at flux from psi (changed in place), from the environments init_env_data (iMPS);
            returns the engine and the energy (per site for an iMPS), warns if it did not converge. Raises EnergyDropped
            if the energy falls below E_min (_EnergyBoundDMRGEngine). """
        model = self.model(flux)
        resume_data = {"init_env_data": init_env_data} if init_env_data else None
        options = copy.deepcopy(options)
        if psi.finite:
            del options["start_env"]  # the environment sweeps of an iMPS
        eng = _EnergyBoundDMRGEngine(psi, model, options, E_min=E_min, resume_data=resume_data)
        E, _ = eng.run()
        eng.check_final_energy()
        converged = bool(eng.is_converged())
        if not converged:
            msg = (f"DMRG at {RampLabel(self.ramp, flux)} not converged after {eng.sweeps} sweeps (max_sweeps "
                   f"{options['max_sweeps'] + 1}): Delta E = {eng.sweep_stats['Delta_E'][-1]:.2e}, Delta S = "
                   f"{eng.sweep_stats['Delta_S'][-1]:.2e}")
            print("WARNING: " + msg)
            warnings.warn(msg, FluxConvergenceWarning, stacklevel=2)
        return eng, float(np.real(E)), converged

    def model(self, value):
        """ the J1J2 model at value of the ramped parameter: the flux (units of pi) or J1_e2 (without flux) """
        if self.ramp == "flux":
            return GenerateJ1J2SpinModel(self.J2, self.Delz, self.lat, theta=np.pi * value)[0]
        return GenerateJ1J2SpinModel(self.J2, self.Delz, self.lat, J1_e2=value)[0]

    def output(self, index, flux, flux_step, eng, E, converged, fidelity, infidelity_per_step2):
        """ the outputs of an accepted flux: its row of flux_scan.csv and its flux directory """
        psi = eng.psi
        flux_dir = self.results_dir + RampDirName(self.ramp, flux)
        Path(flux_dir).mkdir(parents=True, exist_ok=True)
        _SaveEntanglementSpectrum(flux_dir, psi)
        minus_log_lambda = [np.nan, np.nan]
        if not psi.finite and self.n_tm_eigs > 0:
            for i, (name, sector) in enumerate((("Sz0", [0]), ("Sz1", [2]))):
                eigs = TransferMatrixSpectrum(psi, sector, self.n_tm_eigs)
                _SaveTransferMatrixSpectrum(flux_dir, name, eigs)
                # the Sz = 0 sector has the eigenvalue 1 of the identity, the correlation length is its next one
                lam = eigs[1] if name == "Sz0" else eigs[0]
                minus_log_lambda[i] = -np.log(np.abs(lam))
        if self.save_correlations:
            corrs = CalculateSpinSpinCorrelationComponents(psi, self.lat_for_corr)
            J1J2CorrelationsOutput(self.spec, self.lat, self.lat_for_corr, corrs, self.fig_lat, flux_dir)
            plt.close("all")
        S_cut, S_max = _EntanglementEntropies(psi)
        stats = eng.sweep_stats
        row = [index, flux, flux_step, E, S_cut, S_max, int(max(psi.chi)), float(stats["max_trunc_err"][-1]),
               eng.sweeps, int(converged), float(stats["Delta_E"][-1]), float(stats["Delta_S"][-1]), fidelity, infidelity_per_step2, *minus_log_lambda, RampDirName(self.ramp, flux)]
        _Csv(self.results_dir + FLUX_SCAN_FILE, RampScanColumns(self.ramp), row)
        print(f"{RampLabel(self.ramp, f'{flux:.6f}')}: E = {E:.12f}, S = {S_cut:.6f}, fidelity {fidelity:.8f}, sweeps {eng.sweeps}, "
              f"converged {converged}")

    def verify_start(self, psi_start, flux, options, min_fidelity, what):
        """ the DMRG at flux from psi_start must not leave psi_start (fidelity >= min_fidelity, per unit cell for an
            iMPS): a converged ground state stays put, any other state is moved by the sweeps. Raises
            InitialStateNotConverged otherwise. Not meeting the energy and entropy thresholds only warns (run_dmrg):
            at fixed chi the truncation keeps Delta E and Delta S from going to zero (an iDMRG limit cycle of a few
            sweeps), so thresholds below that floor are never met even by a converged state. Returns the engine, its
            energy, convergence and the fidelity with psi_start """
        psi = psi_start.copy()
        eng, E, converged = self.run_dmrg(psi, flux, options)
        fidelity = Fidelity(psi_start, psi)
        if fidelity < min_fidelity:
            raise InitialStateNotConverged(
                f"{what}: the DMRG at {RampLabel(self.ramp, flux)} moved away from it (fidelity {fidelity:.6f} < {min_fidelity}); "
                f"it is not a converged ground state of this Hamiltonian")
        print(f"{what} verified at {RampLabel(self.ramp, flux)}: E = {E:.12f}, fidelity with it {fidelity:.8f}, {eng.sweeps} sweeps")
        return eng, E, converged, fidelity


def _RunParams(spec, Lx, Ly, bc, bc_MPS, conserve, J2, Delz, initial_psi_dir, **kwargs):
    params = {"lattice": type(spec).__name__, "geometry": getattr(spec, "geometry", None), "Lx": Lx, "Ly": Ly,
              "bc": list(bc), "bc_MPS": bc_MPS, "conserve": conserve, "J2": J2, "Delz": Delz,
              "initial_psi_dir": str(initial_psi_dir)}
    params.update(kwargs)
    return params


def _CheckResumeParams(results_dir, params):
    with open(results_dir + FLUX_PARAMS_FILE) as f:
        old = json.load(f)
    old = {k: old.get(k, PHYSICAL_PARAMS_DEFAULTS.get(k)) for k in PHYSICAL_PARAMS}
    diff = {k: (old[k], params[k]) for k in PHYSICAL_PARAMS if old[k] != params[k]}
    if diff:
        raise ValueError(f"{results_dir} has a flux insertion of other parameters (old, new): {diff}")


def _CheckInitialState(psi, lat, bc_MPS, conserve, initial_psi_dir):
    if psi.L != lat.N_sites:
        raise ValueError(f"the MPS of {initial_psi_dir} has {psi.L} sites, the lattice {lat.N_sites}")
    if psi.bc != bc_MPS:
        raise ValueError(f"the MPS of {initial_psi_dir} has bc {psi.bc}, expected {bc_MPS}")
    if conserve:
        CheckU1SymmetricMPS(psi, lat.mps_sites()[0], name=f"initial state of {initial_psi_dir}")


def FluxGrid(flux_start, flux_max, flux_step):
    """ the flux values (units of pi) after flux_start the insertion reaches: multiples of flux_step up to and with
        flux_max """
    k0 = int(np.floor(flux_start / flux_step + FLUX_TOL)) + 1
    grid = [k * flux_step for k in range(k0, int(np.floor(flux_max / flux_step + FLUX_TOL)) + 1)]
    if not grid or grid[-1] < flux_max - FLUX_TOL:
        grid.append(flux_max)
    return [f for f in grid if f > flux_start + FLUX_TOL]


def FluxInsertionJ1J2DMRG(spec, Lx, Ly, bc, bc_MPS, initial_psi_dir, init_name=None, J2=0.0, Delz=DEFAULT_DELZ,
                          conserve=True, chi_max=None, flux_max=2.0, flux_step=FLUX_STEP_DEFAULT, max_sweeps=5, min_sweeps=2, max_E_err=1.0e-8,
                          max_S_err=1.0e-5, svd_min=1.0e-7, max_sweeps_start=20, start_env_restart=10,
                          min_fidelity=0.95, min_start_fidelity=0.999, max_infidelity_ratio=10.0, infidelity_floor=1.0e-4, max_refinements=3,
                          n_tm_eigs=10, save_correlations=True, results_dir=None, initial_psi_fname=None, ramp="flux",
                          J1_e2_max=2.0, J1_e2_step=J1_E2_STEP_DEFAULT, max_E_drop=MAX_E_DROP_DEFAULT):
    """
        Adiabatic insertion of the flux (units of pi) from 0 to flux_max through the cylinder of the J1J2 model on the
        lattice of spec (a DMRGLatticeSpec), from the converged zero flux state of initial_psi_dir.

        Start: the state of initial_psi_dir (LoadPsi; psi_gs.pkl of a DMRG run, initial_psi_fname to pick another
        file) is checked against the lattice, and the DMRG of max_sweeps_start sweeps at zero flux from it must not
        leave it (fidelity >= min_start_fidelity, _FluxRun.verify_start), else InitialStateNotConverged: the
        insertion never starts from an unconverged state. Its iMPS environments are first built by start_env_restart
        environment sweeps.
        Convergence thresholds: at fixed chi the truncation keeps Delta E and Delta S of a sweep above a floor (an
        iDMRG limit cycle; e.g. |Delta E| ~ 5e-8, |Delta S| ~ 8e-6 for YC4 at chi 64 with truncation error 7e-7), so
        max_E_err and max_S_err below it warn at every step. The Delta_E and Delta_S columns of flux_scan.csv show it.
        Steps: the flux goes through the multiples of flux_step (FluxGrid). Each step is a DMRG of at most max_sweeps
        sweeps (at least min_sweeps) from the state and environments of the last accepted flux, converged when the
        energy and entropy changes of a sweep are below max_E_err and max_S_err (FluxDMRGOptions); otherwise a
        FluxConvergenceWarning, and the step still counts. The step is accepted if AdiabaticStepCheck passes (its
        fidelity with the last accepted state), otherwise it is redone from the last accepted state with half the
        step, up to max_refinements times, after which the run stops with AdiabaticityLost. Steps after a
        refinement keep the refined step until the next multiple of flux_step.
        Energy: a state followed adiabatically from the ground state of the sector of lower energy rises in energy up
        to flux 2 pi, where it is the state of the other sector (its spinons see half the flux). A DMRG whose energy
        falls below that of the last accepted flux by more than max_E_drop (relative, for |E| > 1) left it for a lower
        state, and is stopped: the step is rejected and halved as above (MinimalStepEnergy, _EnergyBoundDMRGEngine).
        max_E_drop has to be above the noise of the energy at fixed chi. None: no energy check, needed beyond flux pi
        for a state that 2 pi brings back to itself (e.g. magnetic order), whose energy falls again after pi, and for
        the sector of higher energy, whose energy falls from the start.
        Outputs (see the module docstring): every accepted flux is a row of flux_scan.csv and a directory with its
        correlations (save_correlations), entanglement spectrum and n_tm_eigs transfer matrix eigenvalues in the
        Sz = 0, 1 sectors (iMPS, 0 to skip), and the checkpoint is replaced by its state, so that only accepted
        states are ever saved.
        Resuming: if results_dir has a checkpoint (from a stopped, failed or finished run with the same lattice and
        model, PHYSICAL_PARAMS), the run continues from it to flux_max, with the other parameters as given now (e.g.
        a smaller flux_step or more max_sweeps after AdiabaticityLost, or a larger flux_max). Its environments are
        rebuilt and verified as the start.
        results_dir: None for ./ on the cluster, FluxInsertionResultsDir locally.
        ramp: "flux", or "J1_e2" for the ramp of the NN coupling around the YC cylinder from 1.0 to J1_e2_max in steps
              of J1_e2_step without flux (flux_max and flux_step unused), everything else as for the flux.
        init_name: the short name of the initial state in the run directory name (FluxInsertionCaseDirName); only the
                   local results directory uses it (on the cluster CreateTriangularFluxInput.py names the directory);
                   None: the directory name of initial_psi_dir.
        Returns the flux scan (ReadFluxScan).
    """
    if isinstance(bc, str):
        bc = tuple(bc.split("-"))
    site = SpinHalfSite(conserve="Sz" if conserve else None)
    lat = spec.lattice(site, Lx, Ly, bc_MPS, bc)
    if chi_max is None:
        raise ValueError("the flux insertion needs chi_max")
    if ramp not in RAMP_START:
        raise ValueError(f"ramp must be one of {list(RAMP_START)}, got {ramp!r}")
    ramp_start = RAMP_START[ramp]
    ramp_max, ramp_step = (flux_max, flux_step) if ramp == "flux" else (float(J1_e2_max), float(J1_e2_step))
    if not (ramp_step > 0 and ramp_max > ramp_start):
        raise ValueError(f"the {ramp} ramp goes up from {ramp_start}: need a positive step and a larger maximum, got "
                         f"step {ramp_step}, maximum {ramp_max}")
    if results_dir is None:
        if init_name is None:
            init_name = Path(str(initial_psi_dir).rstrip("/\\")).name
        results_dir = "./" if not local else FluxInsertionResultsDir(spec, Lx, Ly, bc, bc_MPS, init_name, J2, Delz,
                                                                     chi_max, flux_step, ramp, J1_e2_step)
    Path(results_dir).mkdir(parents=True, exist_ok=True)

    params = _RunParams(spec, Lx, Ly, bc, bc_MPS, conserve, J2, Delz, initial_psi_dir, chi_max=chi_max,
                        flux_max=flux_max, flux_step=flux_step, max_sweeps=max_sweeps, min_sweeps=min_sweeps,
                        max_E_err=max_E_err, max_S_err=max_S_err, svd_min=svd_min, max_sweeps_start=max_sweeps_start,
                        start_env_restart=start_env_restart, min_fidelity=min_fidelity,
                        min_start_fidelity=min_start_fidelity,
                        max_infidelity_ratio=max_infidelity_ratio, infidelity_floor=infidelity_floor,
                        max_refinements=max_refinements, n_tm_eigs=n_tm_eigs, initial_psi_fname=initial_psi_fname,
                        ramp=ramp, J1_e2_max=J1_e2_max, J1_e2_step=J1_e2_step, max_E_drop=max_E_drop)
    step_options = FluxDMRGOptions(chi_max, max_sweeps, min_sweeps, max_E_err, max_S_err, svd_min)
    start_options = FluxDMRGOptions(chi_max, max_sweeps_start, min_sweeps, max_E_err, max_S_err, svd_min,
                                    start_env=start_env_restart)

    fig_lat, ax_lat = plt.subplots(figsize=(6, 5))
    PlotLattice(lat, ax_lat, additional_couplings_to_plot=GenerateJ1J2SpinModel(J2, Delz, lat, theta=0.0)[1])
    run = _FluxRun(spec, lat, CorrelationsLattice(spec, site, Lx, Ly, bc_MPS, bc, lat), fig_lat, J2, Delz,
                   results_dir, save_correlations, n_tm_eigs, ramp)

    checkpoint = LoadCheckpoint(results_dir)
    if checkpoint is None:
        if os.path.exists(results_dir + FLUX_SCAN_FILE):
            # a start that stopped between its zero flux row and its first checkpoint: kept aside, started again
            os.replace(results_dir + FLUX_SCAN_FILE, results_dir + FLUX_SCAN_FILE + ".stale")
            print(f"{results_dir} had a {FLUX_SCAN_FILE} without a checkpoint: moved to {FLUX_SCAN_FILE}.stale")
        with open(results_dir + FLUX_PARAMS_FILE, "w") as f:
            json.dump(params, f, indent=4)
        psi_start = LoadPsi(initial_psi_dir, initial_psi_fname)
        _CheckInitialState(psi_start, lat, bc_MPS, conserve, initial_psi_dir)
        flux, index, current_step, prev_norm = ramp_start, 0, ramp_step, None
        eng, E, converged, fidelity = run.verify_start(psi_start, flux, start_options, min_start_fidelity,
                                                       f"initial state of {initial_psi_dir}")
        run.output(index, flux, 0.0, eng, E, converged, fidelity, np.nan)
        SaveCheckpoint(results_dir, {"psi": eng.psi, "flux": flux, "index": index, "current_step": current_step,
                                     "prev_infidelity_per_step2": prev_norm, "params": params})
    else:
        _CheckResumeParams(results_dir, params)
        flux, index = checkpoint["flux"], checkpoint["index"]
        current_step, prev_norm = min(checkpoint["current_step"], ramp_step), checkpoint["prev_infidelity_per_step2"]
        _TruncateFluxScan(results_dir, flux)
        eng, E, converged, fidelity = run.verify_start(checkpoint["psi"], flux, start_options, min_start_fidelity,
                                                       f"checkpoint at {RampLabel(ramp, flux)}")
        with open(results_dir + FLUX_PARAMS_FILE, "w") as f:
            json.dump(params, f, indent=4)
    E_prev = E  # of the last accepted value
    psi, env_data = eng.psi, (eng.env.get_initialization_data() if not eng.psi.finite else None)
    del eng
    _WriteStatus(results_dir, "running", flux, ramp=ramp)

    for target in FluxGrid(flux, ramp_max, ramp_step):
        while flux < target - FLUX_TOL:
            step = min(current_step, target - flux)
            for refinement in range(max_refinements + 1):
                new_flux = flux + step
                psi_trial = psi.copy()
                try:
                    eng, E, converged = run.run_dmrg(psi_trial, new_flux, step_options, env_data,
                                                     MinimalStepEnergy(ramp, new_flux, E_prev, max_E_drop))
                except EnergyDropped as e:
                    eng, E, converged, fidelity = None, e.E, False, np.nan
                    ok, reason = False, str(e)
                except STEP_FAILURES as e:  # e.g. tenpy's max_trunc_err check: a failed step, not a failed run
                    eng, E, converged, fidelity = None, np.nan, False, np.nan
                    ok, reason = False, f"DMRG failed: {e!r}"
                else:
                    fidelity = Fidelity(psi, psi_trial)
                    ok, reason = AdiabaticStepCheck(fidelity, step, prev_norm, min_fidelity, max_infidelity_ratio,
                                                    infidelity_floor)
                if ok:
                    break
                print(f"step {RampLabel(ramp, flux)} -> {new_flux} rejected: {reason}")
                _Csv(results_dir + FLUX_REJECTED_FILE, ["flux_from", "flux_to", "E", "fidelity", "converged", "reason"],
                     [flux, new_flux, E, fidelity, int(converged), reason])
                del eng, psi_trial
                step /= 2
            else:
                detail = (f"the step from {RampLabel(ramp, flux)} failed the adiabaticity check down to step "
                          f"{2 * step} ({reason}); the checkpoint holds {RampLabel(ramp, flux)}")
                _WriteStatus(results_dir, "adiabaticity_lost", flux, detail, ramp=ramp)
                raise AdiabaticityLost(detail)
            index += 1
            prev_norm = (1.0 - fidelity) / step ** 2
            flux, current_step, E_prev = new_flux, step, E
            run.output(index, flux, step, eng, E, converged, fidelity, prev_norm)
            psi = eng.psi
            env_data = eng.env.get_initialization_data() if not psi.finite else None
            del eng, psi_trial
            SaveCheckpoint(results_dir, {"psi": psi, "flux": flux, "index": index, "current_step": current_step,
                                         "prev_infidelity_per_step2": prev_norm, "params": params})
            _WriteStatus(results_dir, "running", flux, ramp=ramp)
        current_step = ramp_step
    _WriteStatus(results_dir, "done", flux, ramp=ramp)
    plt.close(fig_lat)
    return ReadFluxScan(results_dir)


def TriangularFluxInsertionJ1J2DMRG(Lx, Ly, bc, bc_MPS, geometry="YC", **kwargs):
    """ FluxInsertionJ1J2DMRG on the triangular lattice of geometry (YC / XC) """
    return FluxInsertionJ1J2DMRG(TriangularDMRGSpec(geometry), Lx, Ly, bc, bc_MPS, **kwargs)


def KagomeFluxInsertionJ1J2DMRG(Lx, Ly, bc, bc_MPS, **kwargs):
    """ FluxInsertionJ1J2DMRG on the Kagome lattice """
    return FluxInsertionJ1J2DMRG(KagomeDMRGSpec(), Lx, Ly, bc, bc_MPS, **kwargs)


def FluxBranchSymmetryResiduals(scan_A, scan_B, fluxes=None):
    """
        The check E_A(flux) = E_B(2 - flux) (flux in units of pi) of two flux insertions, scan_A and scan_B
        (ReadFluxScan), from the two zero flux states A and B that the 2 pi flux exchanges (by time reversal,
        E_A(-theta) = E_A(theta), and threading -2 pi takes A to B). E_B is interpolated linearly on the fluxes of
        scan_B. Returns (fluxes, E_A(fluxes) - E_B(2 - fluxes)) for the fluxes of scan_A (or the given ones) whose
        2 - flux is inside scan_B.
    """
    flux_A, E_A = scan_A["flux"], scan_A["E"]
    flux_B, E_B = scan_B["flux"], scan_B["E"]
    if fluxes is None:
        fluxes = flux_A
    fluxes = np.asarray([f for f in fluxes if flux_B.min() - FLUX_TOL <= 2.0 - f <= flux_B.max() + FLUX_TOL])
    return fluxes, np.interp(fluxes, flux_A, E_A) - np.interp(2.0 - fluxes, flux_B, E_B)
