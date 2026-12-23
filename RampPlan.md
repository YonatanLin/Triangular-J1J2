# Plan: adiabatic ramps in both directions, with a J2 ramp

Status: not implemented, saved 2026-12-23. The code it refers to is FluxInsertion.py at commit f6bbb98 (ramps `flux`
and `J1_e2`, both upward only).

Goal: ramp J2 down (e.g. 0.125 -> 0) with the mechanism of the flux insertion and of the J1_e2 ramp.

## Interface

- New input columns `ramp_start`, `ramp_end`, `ramp_step`; the direction follows from start and end.
- The step stays positive. A signed step could contradict start and end, and would break the step halving and the
  resuming, which compare step sizes with `min(...)`.
- For `ramp = J2` the start is the `J2` column, the value at which the initial state was converged; a different
  `ramp_start` is an error.
- `flux_max`, `flux_step`, `J1_e2_max`, `J1_e2_step` keep working, so that queued or held jobs can be released.
- Assumed: zero flux and isotropic J1. A J2 ramp from a nematic state (fixed J1_e2 != 1) is supported by the model but
  needs one more input column.

## What breaks when ramping down

| Where | Problem now | Fix |
|---|---|---|
| `FluxGrid` | returns an empty list | grid in either direction, landing exactly on the end value |
| main loop | assumes that the value grows | step by direction x step size |
| `_TruncateFluxScan` (resuming) | drops the rows above the checkpoint value: going down, all the valid earlier rows | truncate by the row index |
| `_CheckResumeParams` | does not compare direction and start | refuse if either differs; runs from before count as upward |
| directory name | up and down would share a directory | `_rampJ2down` / `_rampJ2up`; the existing names unchanged |

J2 = 0: the model drops the NNN terms, so the MPO bond dimension falls from 26 to 14-17 (checked on YC4). TeNPy then
drops the reused environments with only a warning ("dropping `init_LP` with incompatible MPO legs"), and the step starts
from a single environment sweep. Detect the mismatch and rebuild the environments with `start_env_restart` (10) sweeps.

## Tests

1. Grid: up, down, start off the grid, through zero, start = end.
2. The flux and J1_e2 tests still pass (`test_ramp_dir_names` expects `ramp="J2"` to be refused: update it).
3. Finite ramp down against ED at every J2, including 0; first check with ED that the range has no level crossing.
4. iMPS ramp down to J2 = 0 against a direct DMRG there.
5. Down and back up returns to the starting energy and state (needs starting a run from another run's checkpoint).
6. Halving, crash and resume while going down: no rows lost; a reversed direction is refused.
7. Cluster input: a J2 input file through SendJobsFlux.sub and the runner's parser.

## Physics to watch

- A smooth ramp does not prove that the state is the ground state: without the mixer the DMRG can follow a metastable
  state through a transition with a good fidelity at every step. Compare the end with a direct DMRG, and ramp back up to
  look for hysteresis.
- `Lx = 2` may bias low J2: the 120 degree order has a period of three sites along the cylinder, which does not fit two
  columns. Check the end against a direct run with Lx = 3 or 6.
- Step: the transition from the DSL to the 120 degree order is expected around J2 ~ 0.07-0.08, so 0.0125 or smaller;
  the halving refines further only where a step fails the check.
