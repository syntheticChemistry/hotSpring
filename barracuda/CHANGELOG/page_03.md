# CHANGELOG — page 3 of 3

## [0.5.0] — 2026-02-16

### Added

- **`validate_barracuda_pipeline`** binary — end-to-end Yukawa OCP MD through
  BarraCuda's abstracted ops (YukawaForceF64, VelocityVerletKickDrift/HalfKick,
  BerendsenThermostat, KineticEnergy). 12/12 checks pass; 0.000% energy drift
  over 300 production steps; force magnitude error 1.86e-7.
- **`validate_barracuda_hfb`** binary — GPU BCS bisection + batched eigensolve
  vs CPU reference. 14/14 checks pass; BCS μ error 6.2e-11; eigenvalue error
  2.4e-12; O-16 proton BCS with nuclear degeneracy validated.
- **`bcs_gpu`** module — local GPU BCS bisection solver with corrected WGSL
  shader (fixes `target` reserved keyword in ToadStool's
  `batched_bisection_f64.wgsl`). Full Rust wrapper with f64 buffer management.
- **`bcs_bisection_f64.wgsl`** shader — hotSpring's local copy of the batched
  BCS bisection shader with the WGSL keyword fix applied.
- `HANDOFF_HOTSPRING_TO_TOADSTOOL_FEB_16_2026.md` — pipeline validation
  handoff documenting 26 new GPU op checks, device creation bug, and tier
  status updates.
- Grand total: **195/195 quantitative checks** across all phases + pipeline.

### Changed

- Bumped version to 0.5.0 (pipeline validation milestone).
- README: check count 186→195 (added Phase F 9 checks), binary count 16→18,
  RAM corrected 64→32 GB DDR5.
- CONTROL_EXPERIMENT_STATUS: added Phase F (9) + Pipeline (26) rows, total 195.
- whitePaper/: METHODOLOGY, STUDY, SUMMARY, README all updated to 195.

### Found (ToadStool bugs — documented for handoff)

- `batched_bisection_f64.wgsl` line 154: `let target = ...` — `target` is a
  WGSL reserved keyword. Fix: rename to `target_val`.
- `WgpuDevice::from_adapter_index()` line 333: `required_features: Features::empty()`
  — does not request SHADER_F64 even on f64-capable adapters. Fix: check
  adapter features and request SHADER_F64 when available.

## [0.4.0] — 2026-02-16

### Added

- **`error`** module — typed `HotSpringError` enum replacing `Result<_, String>`
  in `GpuF64::new()`, `run_simulation()`, and `run_simulation_celllist()`.
  Callers can now pattern-match on `NoAdapter`, `DeviceCreation`, `NoShaderF64`.
- **`hfb_common`** module — shared types/utilities for HFB solver family:
  `Mat` (row-major square matrix), `hermite_value`, `factorial_f64`. Eliminates
  duplication across spherical HFB (L2), deformed HFB (L3), and GPU HFB.
- 12 new tests (81 total, up from 70):
  - Bitwise determinism: `semf`, `nuclear_matter`, `prescreen`, `hfb_common`,
    `hfb_deformed` basis construction
  - `hfb_common` unit tests: `Mat`, Hermite polynomials, factorials
  - Integration: JSON round-trip consistency, discovery→load→SEMF pipeline

### Changed

- **GPU: capability-based discovery** — backend, power preference, and fallback
  adapter controlled via `HOTSPRING_WGPU_BACKEND`, `HOTSPRING_GPU_POWER`,
  `HOTSPRING_ALLOW_FALLBACK` environment variables. Buffer limits derived from
  `adapter.limits()` instead of hardcoded values.
- **NaN-safe sorting** — all 28 instances of `partial_cmp().unwrap()` across
  12 files replaced with `f64::total_cmp()` (stable since Rust 1.62).
- **Merged `compute_energy` / `compute_energy_debug`** in `hfb.rs` into a
  single function with `verbose: bool` flag (saved 106 lines).
- **Smart refactoring** of HFB solvers: `hfb.rs` 1176→1070 LOC,
  `hfb_deformed.rs` 1322→1257 LOC, `hfb_deformed_gpu.rs` 1211→1182 LOC.
- **Pure-Rust ISO 8601** — `bench.rs` `now_iso8601()` replaced external `date`
  command with `SystemTime` + Hinnant's `civil_from_days` algorithm.
- Hardened all GPU readback / channel `.unwrap()` calls with descriptive
  `.expect()` messages in `gpu.rs`, `md/simulation.rs`, `hfb_gpu_resident.rs`.
- Added `#[derive(Debug)]` to `GpuF64`, `MdSimulation`, `CylindricalGrid`,
  `PowerMonitor`; `#[derive(Debug, Clone)]` to `Mat`.
- Documented inline shader reductions as intentional performance choices
  (fused force+accumulation avoids separate reduce dispatches).

### Fixed

- `clippy::pedantic` warning in `bench.rs`: `yoe as i64` → `i64::from(yoe)`.

## [0.3.0] — 2026-02-16

### Added

- **`provenance`** module — traces every hardcoded validation value to its
  Python origin (script, commit `fd908c41`, date, exact command).
- **`tolerances`** module — centralizes all validation thresholds with
  physical justification (machine precision, numerical method, model,
  literature). No more ad-hoc magic numbers.
- **`validation`** module — harness for pass/fail binaries with structured
  check tracking and exit code 0 (pass) / 1 (fail).
- **`discovery`** module — capability-based data path resolution via
  `HOTSPRING_DATA_ROOT` env var, `CARGO_MANIFEST_DIR`, or CWD discovery.
  Replaces scattered hardcoded `PathBuf` construction.
- 62 new unit tests across all library modules:
  - `constants`: CODATA 2018 values, derived quantities
  - `semf`: known nuclei, pairing, monotonicity
  - `nuclear_matter`: SLy4 NMP (ρ₀, E/A, K∞, m*/m, J), saturation minimum
  - `prescreen`: NMP cascade, classifier, constraint bounds
  - `data`: param names, nuclei set parsing, file loading
  - `config`: box side, DSF cases, paper parity, reduced units
  - `cpu_reference`: FCC lattice, velocity initialization, Yukawa force
  - `observables`: energy validation, RDF, VACF

### Changed

- All WGSL shader string constants use `r"..."` instead of `r#"..."#`
  (clippy `needless_raw_string_hashes`).
- Heavy GPU test `test_deformed_hfb_runs` marked `#[ignore]` with
  instructions for manual invocation.
- Crate-level documentation expanded with evolution path and architecture.

### Fixed

- `cargo fmt` applied to all 34 source files.
- Pre-existing compile warnings addressed (unused variables, dead code).

## [0.2.0] — 2026-02-12

### Added

- Phase E: Paper-parity Yukawa OCP — 9/9 PP cases at N=10,000, 80k steps.
- Phase D: N-scaling with native f64 builtins and cell-list forces.
- L3 deformed HFB (CPU and GPU paths).
- GPU-resident HFB prototype (Experiment 005b).
- Cell-list `i32 %` bug fix (branch-based wrapping).
- 160/160 quantitative checks passing.

### Baselines

All Python baselines from:
- **Sarkas** v1.0.0 (commit `fd908c41`), environment `envs/sarkas.yaml`
- **Surrogate** from Zenodo DOI 10.5281/zenodo.10908462, environment `envs/surrogate.yaml`
- **TTM** from Two-Temperature-Model repo, environment `envs/ttm.yaml`
- **AME2020** from Wang et al. 2021 (IAEA/AMDC)

### Tolerance changes

None — all thresholds stable since Phase B.

## [0.1.0] — 2026-01-15

### Added

- Initial L1/L2 nuclear EOS validation.
- BarraCuda L1: χ²=2.27, 478× faster than Python.
- BarraCuda L2: χ²=16.11, 1.7× faster than Python.
- Sarkas MD Phase A (60/60 checks).
- Surrogate learning (15/15 checks).
- TTM validation (6/6 checks).
