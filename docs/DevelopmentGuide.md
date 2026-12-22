# Development Guide

The continuing development branch is `devel`. `AIMC` is the separate branch
for the proposed microscopic aging model. The Python package remains
`solarlab==0.1.0`; a working development baseline is not a declaration of
complete scientific or release qualification.

## Start from the root package

The root `pyproject.toml` and `uv.lock` define the new-core environment.
With uv and Node installed, use:

```sh
uv sync --frozen --all-extras
npm ci --prefix web
.venv/bin/python scripts/test_all.py
```

The test runner reproduces the ordinary root pytest selections and their
isolated process groups from `.github/workflows/ci.yml`. It retains skipped
and expected-failure cases in its summary. It does not run the separate
legacy suite, every CI installation mode, the full Python matrix, the
standalone TypeScript build, or the optional slow/coverage campaigns.

Run the frontend checks separately when frontend or cross-language contracts
change:

```sh
SOLARLAB_PYTHON="$PWD/.venv/bin/python" npm --prefix web run test:run
npm --prefix web run build
```

Start a scientific workflow with the existing [1D examples](../examples/research_1d/README.md)
or [2D examples](../examples/research_2d/README.md). Their input restrictions,
run commands and interpretation limits are part of the example contract.
Use a fresh local RunStore for a new calculation; use its reader to inspect
an existing calculation.

## The code to extend

| Layer | Location | Responsibility |
| --- | --- | --- |
| Input and material declarations | `src/solarlab/config/`, `materials/` | Explicit units, validated input and immutable material declarations |
| Device compilation | `src/solarlab/device/` | Resolve an admitted declaration into a bound device |
| Local physical laws | `src/solarlab/physics/` | Constitutive values and derivatives, independent of experiment orchestration |
| Geometry and discretization | `src/solarlab/mesh/`, `discretization/` | Control volumes, connectivity and stable numerical primitives |
| Equation composition | `src/solarlab/equations/assembly/` | Shared `SystemLayout`, `Term`, storage and `Assembler` contracts |
| Numerical solution | `src/solarlab/solvers/` | Nonlinear, time and linear solvers acting on equation contracts |
| Experiment orchestration | `src/solarlab/experiments/`, `sweeps/` | Protocols, preparation, execution and measurements |
| Persistence and identity | `src/solarlab/io/`, `reproducibility/` | RunStore, source/input identities, original attempts and lossless readers |
| Service and browser | `src/solarlab_server/`, `web/` | Registered execution, HTTP/events and client contracts |
| Physics & numerical contracts | `docs/contracts/`, `reproducibility/` | Promoted active physical model contracts (`34` `.md` specifications) and frozen comparison/performance contracts (`AnalyticGatesV1.json`, `ScapsComparisonContractV1.json`, `HysteresisReferenceContractV2.json`, `PerformanceCasesV1.json`, `ScapsParams.xlsx`) |
| Retired legacy engine | Removed from `devel` (`archive/pre-slim-be973ac5`; see [RetiredModelsV1.md](RetiredModelsV1.md)) | Both `solarlab_server/legacy_engine/` and `perovskite-sim/` are retired and absent from `devel`; historical source snapshots remain addressable via Git tag `archive/pre-slim-be973ac5` |
| Research companion | `src/solarlab_research/` | Ships migrated `R1` short-window/codec/witness contracts, `CBO` scan, and research CLI entry points (`solarlab-cbo-scan`, `solarlab-r1-short-window`, `solarlab-r1-verify-sources`), alongside runnable workflows in `examples/` |

The import contracts in `pyproject.toml` enforce these boundaries. In
particular, the core does not import the server, research companion or legacy
engine; solvers do not import experiment orchestration. Keep optional quantum
or GPU backends outside ordinary core imports.

## Current behavior and limits

The supported 1D steady, transient and small-signal entry points and the
supported 2D steady entry points use the unified equation assembly by default.
Their explicit original-equation opt-out is
`with equation_implementation(LEGACY): ...`, or
`NEWCORE_EQUATIONS=legacy` for an independently started process. This opt-out
selects the original new-core equation classes; it does not select the
separate `perovskite_sim` engine.

Backward Euler remains the general transient default. Adaptive BDF1/2 is an
explicit, bounded research route; its admitted electronic and single-positive-ion
adapters already use assembled equations. Equation implementation and time
integration method are separate choices.

CND2 adds admission-bound method selection and the proposed BDF default
switch. Its V4 candidate is preserved outside the production branch. The
November 2, 2026 decision requires a fresh review under the interface trust
standard; a recorded green committed-tree CI run does not complete that
review. November 8 was an earliest permitted switch date, not an automatic
deadline that changes the running default.

Product release engineering gates (`G0`–`G6`, `G8`, `P09-01`..`P09-04` -> `G9P`)
separate engineering delivery and clean wheel/server cutover from scientific
qualification. `scientific_qualification=False` remains explicit until external
SCAPS validation, hysteresis `1/3` reference-error closure, formal performance
baseline denominators, `G2`/`C2` reference evidence, mesh/time/voltage
refinement, and decoupled `RS-G7` 100s `R1-L2/L3` campaigns are independently
closed. Existing bounded working examples and historical legacy results retain
their own scope; neither cleanup nor a green test suite promotes those
scientific gates.

## Add a physical model without duplicating the solver

1. Define the physical state, units, conserved inventory, supported input
   domain and unavailable cases before adding a numerical path.
2. Add the local law and its derivatives in `physics/`; resolve declared
   parameters through configuration/material/device compilation.
3. Bind the law through the existing layout and term/assembly contracts.
   Extend storage, residuals and Jacobians together when the model adds a
   dynamic state. Do not copy a steady or time solver into a model-specific
   module.
4. Add the experiment and measurement protocol above the solver layer.
   Preserve source, input, method and model identities in persisted results;
   record failed attempts without replacing them with accepted results.
5. Verify zero-effect and limiting cases, units, conservation, derivative
   consistency and unsupported-input refusals. Compare unchanged quantities
   with the existing implementation; bind any new scientific claim to its
   own declared reference and refinement evidence.
6. Add service/UI registration only after the Python contract and saved
   reader are usable. Keep optional runtime dependencies optional.

The executable local recombination extension in the 1D workflow is the
smallest existing example of this pattern. Broader dynamic defects and
microscopic charge/event coupling need their own contracts and tests.

## Calibrate an iodine aging benchmark

Use `scripts/benchmarks/iodine_experimental_aging_repro.py` with an external
YAML or JSON recipe. Under `term3_vacancy_srh_recombination_cgs`, the optional
`k_S_n_cm4_s` and `k_S_p_cm4_s` entries supply the electron and hole slopes
at the HTL/absorber interface. Both default to zero. The existing
`htl_absorber_interface_S0_cm_s` sets both intercepts. A positive slope is
allowed even with zero intercept. Each slope multiplies the local smooth
vacancy excess using the recipe's `bulk_threshold_cm3` and `bulk_scale_cm3`.
The device compiler performs the conversion from cm⁴/s to m⁴/s. The
[physical equations](contracts/IodineVacancyDynamicsAndMpptContractV2.md)
are unchanged.

Pair `mppt_main` with the dynamic `checkpoints` from the same protocol.
`mppt_merged` can include a separate inset run with a different update
interval. Its existing definition and the reported `t80_mppt_hours` are
preserved. Run without `--quick` to collect dynamic scans.

For a custom coupling, supply the generation and external circuit laws to
the existing `IodineMPPTProtocol`. Give each law an ID that includes its
version and parameter values. Export the solved terminal observables directly
from that same protocol with the following helper.

```python
from scripts.benchmarks.iodine_experimental_aging_repro import serialize_aging_result
from solarlab.experiments.iodine import run_iodine_mppt_protocol

result = run_iodine_mppt_protocol(device, protocol)
payload = serialize_aging_result(result, protocol)
```

The helper checks completion, the protocol fingerprint, the checkpoint
count and the final MPPT time. It reads the actual terminal voltage, current
and power, applied generation scale, series resistance and optional shunt
resistance. Both resistances use Ω cm². An open shunt has value `None`.
On `mppt_main`, `g_eff` is the operating generation scale. At a checkpoint,
`g_eff` retains its legacy meaning of the state-dependent retention factor.
Multiply that factor by `protocol.probe.generation_scale` to obtain the
applied scan scale. Export reads the solution and never calls either law again.

Pass one measured trajectory as a mapping of three time-ordered row lists.
All times are in hours. The current density is positive for delivered power.

| List | Required row keys |
| --- | --- |
| `mppt_hourly` | `t_h`, `vmp_V`, `jmp_mA_cm2` |
| `jv_rev`, `jv_fwd` | `t_h`, Boolean `valid`, and for valid scans `voc_V`, `jsc_mA_cm2`, `ff` (fraction) |

The following function uses the caller's positive scales and time split.
Use its returned vector in a least-squares objective. Fit only with the
calibration window and evaluate later measurements after freezing parameters.

```python
from scripts.benchmarks.iodine_aging_calibration import (
    AgingScales,
    joint_aging_residuals,
)


def residuals(payload, measurements, scales, cutoff_h, tolerance_h, end_h=None):
    return joint_aging_residuals(
        payload,
        measurements,
        AgingScales(**scales),
        after_h=None if end_h is None else cutoff_h,
        through_h=cutoff_h if end_h is None else end_h,
        scan_tolerance_h=tolerance_h,
    )
```

The time interval is open on the left and closed on the right. The function
interpolates simulated MPPT values at measured times without extrapolation.
Each direction needs at least one valid scan in the window. Set the scan
tolerance from the acquisition timing. The default requires exact timestamps.
Unmatched, ambiguous and duplicate matches raise an error. A missing
simulation metric for a valid measurement also raises an error, keeping the
residual length fixed across parameter trials. With a lossless connection
the intrinsic scans already give the terminal values. A connected external
resistance requires the corresponding circuit-corrected scans.

Specify `vmp_V`, `jmp_mA_cm2`, `voc_V`, `jsc_mA_cm2` and `ff_pct` in
`scales`. FF is compared in percentage points. Each channel receives one
fifth of the total weight, split equally across scan directions where
applicable. Concatenate the device vectors and divide by the square root of
the device count for an equally weighted comparison. Evaluate power and
threshold crossings separately. This benchmark retains
`scientific_qualification=False`.

## The AIMC branch

AIMC currently contains design and analytic research, not an implemented VMC,
atomistic event or device-coupling engine. Its branch-specific
`docs/AimcIntegration.md` records the agreed objective and next development
steps. Advance shared engineering changes from `devel` before changing the
physical model. Do not merge design status into production capability flags.

The existing requirement is a real electronic VMC solve after each accepted
ion/vacancy position update. A cache, surrogate, or coarsened event schedule
must not silently replace that requirement. The contact, electronic charge
sectors, event mechanism, error targets and resource measurements still need
to be frozen before a target simulation is claimed.

## Git and evidence workflow

Use `devel` for shared engineering work and `AIMC` for the new model.
Keep one active writer per checkout. Commit only cohesive, reviewed changes;
check the actual branch and HEAD before staging. Remote `main` is retained
as published history and is not rewritten by workspace cleanup.

Code, test fixtures and the operational guidance needed to use the repository
belong in Git. Research reports, raw outputs, historical candidate patches and
session recovery indexes belong in the existing SolarLab archive. Local
`.codex/` settings and `work/ignis/` runs are not production source.

The sole execution-state record remains archive
`test/ArchitectureRefactor/ExecutionStateV2.json`; its older formal task counts
must not be read as a current implementation percentage. The consolidation
snapshot, per-worktree decisions, checked restoration material and validation
receipts are under
`test/ArchitectureRefactor/WorkspaceConsolidationV1/`.

Use that folder's restoration tool to reopen a historical candidate in a fresh
directory. Do not reapply an old patch wholesale to the current branch merely
because a retired checkout had uncommitted files. Preserve each candidate's
base commit and review standard when continuing it.
