  because `workloads/thread02_plasma/` did not exist. Foundation targets existed
  (12 targets, all validated) but had no execution path via the validate script.
- **Resolution:** Created `workloads/thread02_plasma/hs-sarkas-md.toml` pointing
  to UniBin `validate --scenario sarkas-yukawa-md`. Also fixed foundation
  workload `hs-sarkas-md-validation.toml` scenario ID. Fixed targets file
  `[meta].expression` to reference `PLASMA_QCD_SOVEREIGN_GPU.md`.

### GAP-HS-084: Fleet Discovery legacy `/run/coralreef/` paths — RESOLVED

- **Primal:** toadStool (fleet discovery; superseded coralReef-era `/run/coralreef` hardcoding)
- **Severity:** Low (portability)
- **Status:** **Resolved** (May 11, 2026)
- **Description:** `discover_diesel_ember_socket()` in `fleet_client.rs`
  hardcoded `/run/coralreef` as the ember socket directory. Not portable
  to non-standard installations or containerized environments.
- **Resolution:** Added runtime-dir discovery with cascade:
  `$TOADSTOOL_RUN_DIR` → `$XDG_RUNTIME_DIR/toadstool` → `/run/toadstool`.
  Legacy `$CORALREEF_RUN_DIR` → `$XDG_RUNTIME_DIR/coralreef` → `/run/coralreef` retained as deprecated fallbacks (prefer `TOADSTOOL_*`).
  Consistent with XDG Base Directory Specification.

### GAP-HS-085: DOWNSTREAM_PATTERNS.md Stale — RESOLVED

- **Primal:** hotSpring (documentation)
- **Severity:** Low (docs alignment)
- **Status:** **Resolved** (May 11, 2026)
- **Description:** Several items stale: expression doc listed as "needed"
  (was created), scenario name mismatched code, foundation workload listed
  as "Pending" (was created), no mention of spectral scenario barracuda-local
  requirement.
- **Resolution:** Updated all stale items to current status. Added scenario
  registry listing with tier requirements.

### GAP-HS-086: Deep Debt Consolidation — Magic Numbers + Path Agnosticism — RESOLVED

- **Primal:** hotSpring (code hygiene)
- **Severity:** Low (maintainability)
- **Status:** **Resolved** (May 12, 2026)
- **Description:** Audit found 3 duplicated `CG_BACKOFF_CAP = 2000` constants,
  5 hardcoded timeout literals, hardcoded `/proc/` paths, and repeated
  benchmark report save logic across multiple binaries.
- **Resolution:** `CG_BACKOFF_CAP` consolidated to `tolerances/lattice.rs`.
  Timeout constants extracted: `EMBER_ADOPT_TIMEOUT`, `EMBER_STATUS_TIMEOUT`,
  `GPU_POLL_INTERVAL`, `TITAN_WARM_RECV_TIMEOUT`. `/proc/` paths overridable
  via `PROC_CPUINFO`, `PROC_MEMINFO`, `PROC_SELF_STATUS` env vars.
  `BenchReport::save_and_print()` eliminates duplicated discovery+save pattern.
  579 tests (default) / 1,028 (barracuda-local) — zero clippy warnings.

### GAP-HS-087: Compute Trio Rewire Sprint

- **Primal:** toadStool / barraCuda / coralReef (cross-primal)
- **Severity:** Medium (architectural alignment)
- **Status:** Mostly complete — remaining items deferred (TensorSession: GAP-HS-027, Phase C cutover: blocked on toadStool)
- **Description:** hotSpring's interfaces with the compute trio
  (toadStool, barraCuda, coralReef) need rewiring after the trio's
  May 2026 evolution: Phase A+B ember/glowplug absorption, barraCuda
  Sprint 56d PrecisionTier/PhysicsDomain formalization, coralReef
  Iter 100 PTX atomics/barriers, and Phase C coral-driver split plan.
- **Completed:**
  - Local `PrecisionTier` (4 variants) and `PhysicsDomain` (12 variants)
    replaced with re-exports from `barracuda::device::precision_tier`
    (15-tier and 15-variant upstream enums). All 10 consumer files compile
    clean with upstream types.
  - `FmaPolicy` and `domain_requires_separate_fma` re-exported from
    `barracuda::device::fma_policy`.
  - `toadstool-dispatch` feature flag added with `ToadStoolDispatchClient`
    in `fleet_toadstool.rs` — parallel IPC path alongside direct ember
    sockets, preparing for Phase C cutover.
  - `HardwareHint` field added to `PrecisionRoute` with domain-based
    default routing (`hardware_hint_for_domain()`). Inference/Training
    route to `TensorCore`; all physics domains route to `Compute`.
  - `validate_compute_trio_pipeline` binary created: Yukawa force +
    Wilson plaquette through full barraCuda→coralReef→toadStool→hardware
    chain with CPU reference parity checks.
  - Barrier shader compilation validation: 9 WGSL shaders using
    `workgroupBarrier()` cataloged with `validate_barrier_shaders()`
    for coralReef's `membar.{cta,gl}` emitter validation.
- **Remaining:**
  - Wire `TensorSession` into `gpu_hmc/mod.rs` (GAP-HS-027).
  - Cut over default dispatch path from ember to toadStool after Phase C.
  - Cross-generation validation: run `validate_compute_trio_pipeline`
    on K80 (SM35), Titan V (SM70), RTX 5060 (SM120), RTX 4070 (Ada),
    MI50 (GFX906) once trio daemons are available on all hardware.

### GAP-HS-088: Deep Debt Rewire — Capability Discovery & Code Health — RESOLVED

- **Primal:** hotSpring (self)
- **Severity:** Low (code health / architectural alignment)
- **Status:** **RESOLVED** (May 12, 2026)
- **Description:** Systematic evolution of hardcoded primal knowledge,
  non-idiomatic Rust patterns, and unsafe code to modern capability-based
  discovery and safe abstractions.
- **Completed:**
  - `detect_sovereign_available()` in `precision_brain.rs`: Inverted
    discovery order — NUCLEUS `by_domain("shader")` is now primary, env
    vars (`CORALREEF_SOCKET`, `CORALREEF_MANIFEST` — deprecated; prefer `TOADSTOOL_SOCKET` / manifest equivalents) are CI/lab fallbacks.
    Removed XDG_DATA_DIRS coralReef manifest filesystem scan.
  - IPC provenance clients (`sweetgrass.rs`, `rhizocrypt.rs`,
    `loamspine.rs`): Replaced `niche::socket_dirs()` + hardcoded
    `biomeos/*.sock` path construction with `by_domain("attribution")`
    / `by_domain("dag")` / `by_domain("ledger")` NUCLEUS discovery.
  - `skunkbat.rs`: Replaced hardcoded `skunkbat/skunkbat.sock` path
    construction with `by_domain("security")` NUCLEUS discovery.
  - `certification/deployment.rs`: Replaced `REQUIRED_PRIMALS` hardcoded
    9-entry name list with `required_primals()` derived from
    `niche::DEPENDENCIES` (single source of truth for required primals).
  - `compute_dispatch.rs`: Evolved barrier shader validation from direct
    `send_jsonrpc` on coralReef socket to `call_by_capability("shader",
    "shader.compile.wgsl", ...)` NUCLEUS routing.
  - `toadstool_report.rs`: Added NUCLEUS `by_domain("compute")` as
    primary discovery for `toadstool_socket()`. Evolved
    `report_to_toadstool_with_nucleus()` to prefer `call_by_capability`
    over direct socket IPC.
  - `fleet_client.rs`: Fixed `Vec<&String>` → `Vec<&str>` with
    `sort_unstable()`.
  - `low_level/bar0.rs`: BAR0 map size now discovered from file metadata
    (`bar0_map_size()`) instead of hardcoded 16 MiB. Sysfs PCI base path
    overridable via `HOTSPRING_SYSFS_PCI` env var.
  - `register_maps/mod.rs`: Extracted PCI vendor IDs to named constants
    (`PCI_VENDOR_NVIDIA`, `PCI_VENDOR_AMD`).
- **Validation:** 1,031 library tests pass, zero clippy warnings.

### GAP-HS-089: River Delta Upstream Audit Response (May 12, 2026) — RESOLVED

- **Primal:** hotSpring (self) / cross-primal
- **Severity:** Medium (convergence readiness)
- **Status:** **RESOLVED** (May 12, 2026)
- **Description:** Response to primalSpring L2 gate "River Delta Evolution"
  upstream audit. hotSpring is gS L6 (highest delta spring), Tier 4
  IPC-first, LTEE B2 complete. Audit identified three gaps:
  (1) `--format json` for Tier 2 `toadstool.validate` readiness,
  (2) standard `control/ltee_b2_anderson/` layout for lithoSpore handoff,
  (3) upstream PRIMAL_GAPS staleness (B2 listed as "started" vs "complete").
- **Completed:**
  - `--format json` flag added to `hotspring_unibin validate` CLI. New
    `finish_json()` method on `ValidationHarness` produces structured JSON
    to stdout: `{"status":"PASS","checks":N,"passed":N,"values":[...]}`.
    Compatible with `toadstool.validate` Tier 2 ingestion (Pass 14).
  - `control/ltee_b2_anderson/` directory created with `README.md` and
    symlink to `experiments/results/ltee/ltee_b2_anderson_expected.json`
    as `expected_values.json` for standard lithoSpore consumption layout.
  - Upstream audit status corrections documented: LTEE B2 is **COMPLETE**
    (Tier 1 + Tier 2), not "started" as in primalSpring PRIMAL_GAPS snapshot.
    Thread 2 (plasma/QCD) is **ACTIVE** with sources + targets validated
    (GAP-HS-068/072/083 resolved). Titan V FECS + K80 livepatch remain
    blocked on coralReef Pass 12 (upstream sentinel).
- **Upstream action:** primalSpring PRIMAL_GAPS Layer 3 row for hotSpring
  should update LTEE column from "B2 started" to "B2 complete" and note
  `--format json` readiness for Pass 14.
- **Validation:** 1,031 library tests pass, `hotspring_unibin` compiles
  with `--format json` flag.

---

### GAP-HS-090 — Downstream Repo Audit + Scenario Registry Expansion (May 12 2026) — RESOLVED

- **Severity:** Medium
- **Classification:** Evolution → registry expansion + cross-repo alignment
- **Description:** Cloned and reviewed projectNUCLEUS, foundation, and lithoSpore
  from sporeGarden. Identified hotSpring-side gaps and downstream staleness.
- **Completed:**
  - **Scenario registry expanded** from 7 → 11 (+ barracuda-local gated):
    `screened-coulomb`, `gradient-flow`, `dielectric-mermin`, `transport-stanton-murillo`
    added to `build_registry()`. Each scenario validates core physics with published
    fits/limits. gradient-flow and dielectric-mermin require `barracuda-local` feature
    (modules are feature-gated).
  - **biomeOS IPC capability evolution:** `ipc/biome_status.rs` and `ipc/method_register.rs`
    evolved from hardcoded `biomeos/biomeos.sock` path to `by_domain("composition")`
    capability discovery, with `BIOMEOS_SOCKET` env var and socket-dir scanning as
    fallbacks. Last two hardcoded socket paths in library IPC code.
  - **validate_all.rs** tier range comment corrected (58–62 → 58–64 for NUCLEUS suites).
  - **Downstream repos cloned** to `ecoPrimals/gardens/`:
    projectNUCLEUS, foundation, lithoSpore.
- **Downstream findings (not hotSpring code gaps — cross-repo process gaps):**
  - lithoSpore `crates/ltee-anderson` module 7 still SKIP-stubbed with
    `validation/expected/module7_anderson.json` path that does not exist.
    hotSpring's `control/ltee_b2_anderson/expected_values.json` is the correct
    artifact; litho needs to either symlink or reference it.
  - foundation `expressions/LTEE_EVOLUTION.md` still marks hotSpring B2 as "STARTED"
    (should be "COMPLETE"). lithoSpore `docs/UPSTREAM_GAPS.md` lists B2 as "QUEUED".
  - foundation `foundation_validate.sh` Phase 5 only scans `workloads/thread*`
    directories — `workloads/hotspring/` (containing Chuna validation) is orphaned
    from automated runs. Either consolidate under `thread02_plasma/` or broaden scan.
  - foundation Phase 6 target comparison expects `metric` field but
    `thread02_plasma_targets.toml` uses `expected_value` — structural mismatch.
- **Upstream actions:**
  - lithoSpore: unblock module 7 with hotSpring B2 artifacts.
  - foundation: update LTEE narrative docs, fix Phase 5/6 tooling alignment.
  - projectNUCLEUS: workload TOMLs for new scenarios (screened-coulomb, transport,
    gradient-flow, dielectric) pending hotSpring scenario stabilization.
- **Benchmarks:** Python baselines exist for all major physics domains in
  `control/*/scripts/` (Sarkas, nuclear EOS, lattice QCD, BGK, kinetic-fluid,
  gradient flow, spectral, TTM, Abelian Higgs, screened Coulomb, transport).
  Kokkos/LAMMPS parity wired for 9 Yukawa MD cases via `benchmarks/kokkos-lammps/`.
  No Galaxy/OpenMM/GROMACS benchmarks (not applicable to our physics domains).
- **Paper queue gaps:** Papers 25–31 (Folding@home, SETI@home, BOINC), 32–42
  (Tier 4 warm-dense-matter / NIF roadmap), B9 (DFE evolution LTEE) remain queued.
- **Dataset gaps:** Dense Plasma Properties Database (off-repo download),
  Zenodo surrogate archive (optional 6GB), full Militzer FPEOS corpus (partial),
  atoMEC (partial at 7/9), Sulfolobus genomes (wetSpring pipeline queued).

---

### GAP-HS-091 — Tier 2 Live Science API Convergence (May 12 2026)

- **Severity:** Medium → Low (wired, awaiting upstream method availability)
- **Classification:** Evolution → Tier 2 IPC convergence
- **Trigger:** Ecosystem Wave Sync May 12 — toadStool S250 shipped `toadstool.validate`,
  barraCuda shipped `precision.route`, Tier 2 declared UNBLOCKED.
- **Completed:**
  - **`ipc/tier2.rs` created:** Tier 2 Live Science API client module with:
    - `workload_preflight()` — calls `toadstool.validate` for workload pre-flight
      (GPU availability, precision tier, dispatch time estimate, warnings)
    - `list_workloads()` — calls `toadstool.list_workloads` for workload catalog
    - `precision_advisory()` — calls `precision.route` for barraCuda precision
      routing advisory (domain + operation → tier/hardware/notes)
    - `tier2_status()` — probes both Tier 2 services, reports readiness
    - `Tier2Status::check()` — records readiness on `ValidationHarness`
  - **`niche.rs` ROUTED_CAPABILITIES updated:** Added `toadstool.validate`,
    `toadstool.list_workloads`, `precision.route` to routed capability table.
  - **`capability_registry.toml` synced:** 3 new entries matching niche.
  - **5 new tests** (584 total lib tests, up from 579).
- **Remaining:**
  - Upstream `toadstool.validate` JSON-RPC handler completion (S250 shipped
    CLI preflight; JSON-RPC handler may still be pending per `LIVE_SCIENCE_API.md`
    which describes it as aspirational contract).
  - `barracuda.precision.route` may be library-level only (not yet a JSON-RPC
    method in barraCuda's `REGISTERED_METHODS`); client will degrade gracefully.
  - ~~Wire `tier2_status()` into `hotspring_unibin status` subcommand.~~ **DONE** (May 12)
  - ~~Wire `workload_preflight()` into scenario runner pre-check.~~ **DONE** (May 12)
- **Validation:** 590/590 lib tests pass. Zero clippy warnings.

---

### GAP-HS-092 — IPC Transport Evolution: call_by_capability Proliferation (May 12 2026) — RESOLVED

- **Severity:** Low (all modules already had NUCLEUS discovery; transport now unified)
- **Classification:** Deep Debt → IPC transport evolution
- **Trigger:** Continued deep debt pass — IPC modules were split between
  `by_domain()` discovery and `send_jsonrpc()` transport. The `call_by_capability()`
  API unifies both in a single call, reducing coupling and socket-path leakage.
- **Completed:**
  - **`ipc/biome_status.rs`**: `query_composition_status()` now uses
    `call_by_capability("composition", "composition.status", ...)` as primary
    transport, falling back to env-var and socket-dir scan.
  - **`ipc/method_register.rs`**: `register_rpc()` helper uses
    `call_by_capability("composition", "method.register", ...)`, replacing the
    `biomeos_socket()` + `send_jsonrpc()` two-step pattern.
  - **`ipc/skunkbat.rs`**: `query_audit_log()` uses
    `call_by_capability("security", "security.audit_log", ...)` with direct
    socket fallback.
  - **`ipc/provenance/sweetgrass.rs`**: `submit_braid()` uses
    `call_by_capability("attribution", ...)` with direct socket fallback.
  - **`ipc/provenance/rhizocrypt.rs`**: `submit_witness()` uses
    `call_by_capability("dag", ...)` with direct socket fallback.
  - **`ipc/provenance/loamspine.rs`**: `record_entry()` uses
    `call_by_capability("ledger", ...)` with direct socket fallback.
  - **`fleet_toadstool.rs`**: `capabilities()` and `submit()` now try
    `call_by_capability("compute", ...)` before falling back to cached
    socket transport.
  - **`fleet_client.rs`**: `discover_diesel_ember_socket()` now tries NUCLEUS
    `by_domain("ember")` before falling back to filesystem diesel layout scan.
  - **`hardware_calibration.rs`**: `TierCapability::failed()` and
    `TierCapability::compiled_only()` constructors eliminate ~50 lines of
    repeated boilerplate.
- **Pattern:** Every IPC client module now follows the same 3-tier resolution:
  1. `call_by_capability(domain, method, params)` — unified discovery + transport
  2. Direct `send_jsonrpc` to discovered socket — when NUCLEUS routing unavailable
     but endpoint discovered
  3. Env var / socket-dir fallback — for CI/lab environments
- **Validation:** 590/590 lib tests pass. Zero clippy warnings.

---

### GAP-HS-093 — Sovereign GPU Validation Niche Wiring (May 12 2026)

- **Severity:** Medium (new functionality for upstream audit compliance)
- **Classification:** Feature evolution → sovereign GPU validation
- **Trigger:** primalSpring upstream audit designating hotSpring as "Sovereign GPU
  Validation Niche" — requiring validation of warm/cold boot, Phase D local dispatch,
  and compute trio E2E through Tier 2 Science API.
- **Completed:**
  - **`hotspring_unibin status`**: now includes Tier 2 readiness section
    (`toadstool.validate`, `precision.route`, fully_wired status).
  - **Scenario runner pre-check**: `workload_preflight("hotspring-scenarios")`
    called before running scenarios — reports toadStool preflight status.
  - **`s_sovereign_dispatch` scenario**: new `GpuCompute`-track Live-tier scenario
    exercising: `tier2_status`, `workload_preflight`, `precision_advisory`,
    `compute.dispatch.submit` probe, `ember.fecs.state` probe, and
    `ember.warm_cycle` routable check. Gracefully degrades in standalone mode.
  - **`ROUTED_CAPABILITIES` expanded**: `compute.dispatch.result`, `ember.status`,
    `ember.warm_cycle`, `ember.adopt_device`, `ember.fecs.state` added to niche
    routing table + `capability_registry.toml` (lockstep test passes).
  - **`FecsState` typed struct**: replaces `serde_json::Value` return from
    `fecs_state()` — typed `running`, `pc`, `cpuctl`, `mailbox0`, `sctl`,
    `error`, `timed_out` fields with `is_faulted()` helper. 3 new tests.
  - **`fleet_ember.rs` call_by_capability evolution**: `status()`, `warm_cycle()`,
    `adopt_device()`, and `fecs_state()` now prefer NUCLEUS
    `call_by_capability("compute", ...)` with direct socket fallback.
  - **Phase D `try_local_dispatch()`**: `fleet_toadstool.rs` gains
    `try_local_dispatch()` function + `LocalDispatchResult` struct.
    Sets `local_dispatch: true` and `phase_d: true` in dispatch params.
    `local-dispatch` feature flag added to `Cargo.toml`.
  - **6 new tests** (590 total lib tests, up from 584).
  - **`s_cold_boot_sentinel` scenario**: Second `GpuCompute`-track scenario
    exercising typed `FecsState` response parsing, device health/recovery
    routing, and dispatch result routable checks.
  - **`FusedPipeline` concept** (`compute_dispatch.rs`): Multi-op session
    dispatch via `compute.dispatch.submit_fused` with sequential fallback.
    `FusedOp` with dependency graph, `FusedResult` with per-op outcomes.
    3 new tests.
  - **`fleet_ember.rs`**: `device_health()` and `device_recover()` evolved
    to `call_by_capability` with socket fallback.
  - **lithoSpore B2 handoff**: `expected_values.json` symlink verified intact.
- **Remaining:**
  - Exercise `try_local_dispatch()` on biomeGate hardware (RTX 3090 / Titan V)
    and compare parity with coralReef-forwarded dispatch.
  - Exercise cold boot validation via `falcon_boot()` on K80, capture structured
    `FecsState` errors, and hand back to coralReef.
  - Expand `s_sovereign_dispatch` with real workload dispatch once toadStool
    Phase D `try_local_dispatch()` becomes production default.
  - Sovereign dispatch timeout exercise with cold boot structured errors.
  - TensorSession: upstream barraCuda adoption still deferred (GAP-HS-027);
    `FusedPipeline` is the hotSpring-side wiring. Wire into lattice
    `resident_CG` / Hasenbusch paths once upstream ships.
- **Validation:** 590/590 lib tests pass. Zero clippy warnings.

---

### GAP-HS-094 — Compute Trio Rewire: GlowplugClient + Dispatch Pipeline (May 12 2026)

- **Severity:** Medium (architectural evolution — glowplug→toadStool transition)
- **Classification:** Deep Debt → compute trio IPC transport evolution
- **Trigger:** toadStool Phase C absorbed glowplug/cylinder/ember from coralReef.
  hotSpring's `GlowplugClient` was the last major IPC module using pre-toadStool
  direct socket dispatch without NUCLEUS `call_by_capability` preference.
- **Completed:**
  - **`GlowplugClient` NUCLEUS evolution:** Added `call_with_nucleus_fallback()`
    helper method that attempts `call_by_capability` routing before falling back
    to direct socket RPC. Applied to 7 methods:
    - `list_devices()` → `device.list` via compute domain
    - `dispatch_with_options()` → `device.dispatch` via compute domain
    - `device_swap()` → `device.swap` via compute domain
    - `device_health()` → `device.health` via compute domain
    - `device_resurrect()` → `device.resurrect` via compute domain
    - `sovereign_boot()` → `sovereign.boot` via compute domain
    - All with glowplug socket fallback when NUCLEUS unavailable.
  - **ROUTED_CAPABILITIES expanded:** Added `ember.device.health`,
    `ember.device.recover`, `device.list`, `sovereign.boot` to `niche.rs`
    and `capability_registry.toml`.
  - **`s_compute_trio` scenario:** New `GpuCompute`-track Live-tier scenario
    exercising the full barraCuda→coralReef→toadStool pipeline:
    - Phase 1: precision advisory via `precision.route`
    - Phase 2: shader compilation via `shader.compile.wgsl`
    - Phase 3: toadStool workload preflight
    - Phase 4: toadStool dispatch probe (dry-run)
    - Phase 5: per-GPU hardware readiness (RTX 5060, Titan V, K80)
  - **`s_hotqcd_dispatch` scenario:** New `GpuCompute`-track Live-tier scenario
    exercising the full lattice QCD dispatch pipeline:
    - 6 core QCD shaders compiled through coralReef IPC
    - 3 silicon routing (barrier-heavy) shaders compiled
    - Precision advisory confirms f64/mixed/df64 tier for lattice QCD
    - toadStool dispatch probe with QCD-specific workload metadata
- **Per-GPU dispatch status (biomeGate):**
  | GPU | Warm Boot | Engine State | Dispatch | Blocker |
  |-----|-----------|-------------|----------|---------|
  | RTX 5060 (SM120) | nvidia shared | All engines | PROVEN (12/12 wgpu) | None |
  | Titan V (SM70) | warm-catch FECS running | PMC/FECS/GPC | BLOCKED | wgpu can't enumerate VFIO device |
  | K80 (SM37) | warm-catch GDDR5 trained | PMC/FECS/5 GPCs | BLOCKED | wgpu can't enumerate VFIO device |
- **Remaining:**
  - `GlowplugClient` low-level methods (`register_dump`, `register_snapshot`,
    `read_bar0_range`, `oracle_capture`, `capture_training`,
    `experiment_start/end`, `device_reset`) intentionally remain on direct
    socket — these are device-specific hardware operations that cannot be
    load-balanced or routed through toadStool.
  - Titan V + K80 dispatch validation blocked on wgpu VFIO adapter enumeration.
    Terminal architecture: coralReef SM70/SM37 wgpu backend rebuild removes
    VFIO adapter dependency entirely.
  - `fleet_client.rs` FleetRouter still reads glowplug fleet JSON — not yet
    NUCLEUS compute domain topology. This is expected until Phase C
    consolidates all ember routing through toadStool.
- **Validation:** 590/590 lib tests pass. 13/16 scenarios (default/barracuda-local).

---

### GAP-HS-095 — VFIO Sovereign Dispatch Wiring (May 12 2026) — RESOLVED

- **Severity:** Critical (unblocks Titan V + K80 sovereign dispatch)
- **Classification:** Feature evolution → in-process VFIO dispatch
- **Trigger:** GAP-HS-094 identified that wgpu cannot enumerate VFIO-bound GPUs
  (no Vulkan ICD). coral-gpu's `vfio` feature provides an alternative path:
  `GpuContext::from_vfio(bdf)` opens `NvVfioComputeDevice` directly, bypassing
  wgpu and Vulkan entirely.
- **Root cause:** Three dispatch paths exist, none fully connected for VFIO GPUs:
  1. **wgpu** — blind to VFIO GPUs (no Vulkan adapter exposed to host)
  2. **coral-gpu VFIO** — works but `vfio` feature was not enabled in hotSpring's
     `coral-gpu` dependency
  3. **toadStool IPC** — forwards `compute.dispatch.submit` to
     `compute.dispatch.execute`, a method coralReef does not implement
- **Completed:**
  - **`barracuda/Cargo.toml`**: `coral-gpu` dependency now includes
    `features = ["vfio"]`, unlocking `discover_vfio_nvidia_bdf()`,
    `GpuContext::from_vfio(bdf)`, `GpuContext::from_vfio_with_sm(bdf, sm)`,
    and VFIO backend preference in `GpuContext::auto()`.
  - **`validate_vfio_sovereign` binary**: New validation binary exercising
    VFIO dispatch on all known biomeGate GPUs:
    - Phase 1: VFIO GPU discovery via sysfs probing
    - Phase 2: Per-GPU validation (Titan V SM70 at `02:00.0`,
      K80 die0 SM37 at `4b:00.0`, K80 die1 SM37 at `4c:00.0`):
      - `GpuContext::from_vfio_with_sm()` open
      - WGSL → native SASS compile (`write_constant`, `wilson_plaquette_f64`,
        `su3_gauge_force_f64`)
      - Dispatch + readback with sentinel verification
    - CLI: `--bdf <BDF>` and `--sm <SM>` for targeting specific devices
  - **`s_vfio_dispatch` scenario**: New `GpuCompute`-track Live-tier scenario
    in the validation harness:
    - VFIO driver presence check
    - Per-target sysfs presence + vfio-pci binding verification
    - Full dispatch pipeline when `sovereign-dispatch` feature enabled:
      VFIO open → target detect → WGSL compile → alloc → upload →
      dispatch → readback → value verification (42)
    - Graceful degradation: reports `sovereign_dispatch_feature = false`
      without the feature, skips unbound GPUs
  - **Scenario registry**: 17 scenarios total (14 default / 17 with
    `barracuda-local` + `sovereign-dispatch`).
- **Upstream Phase C/D gaps blocking IPC dispatch for other springs:**
  1. **toadStool `compute.dispatch.execute` miswiring:** `compute.dispatch.submit`
     handler in toadStool forwards to `compute.dispatch.execute` on coralReef,
     but coralReef's `REGISTERED_METHODS` does not include that method.
     Phase C should absorb `NvVfioComputeDevice` from `coral-driver` into
     toadStool so dispatch executes locally without IPC forwarding.
  2. **toadStool `VfioResourceHandle` is metadata-only:** `VfioResourceHandle`
     (`crates/core/ember/src/vfio_handle.rs`) stores BDF, IOMMU group, and
     resource token but does not open real VFIO file descriptors or create
     compute contexts. Phase D should integrate the `NvVfioComputeDevice::open()`
     stack (VFIO group fd → device fd → BAR0 mmap → DMA context → GPFIFO)
     into the absorbed toadStool device factory.
  3. **coralReef `enumerate_all()` is DRM-only:** Even with the `vfio` feature
     enabled, `GpuContext::enumerate_all()` uses DRM render nodes
     (`/dev/dri/renderD*`). VFIO-bound GPUs have no DRM node. Needs either
     `enumerate_all_with_vfio()` or merge of VFIO discovery into the unified
     enumeration path so `auto()` sees all available GPUs regardless of backend.
  4. **Dispatch ownership confusion:** hotSpring uses in-process `coral-gpu`
     (Option A, proven on RTX 5060 via DRM, now wired for VFIO on Titan V/K80).
     Other springs using toadStool IPC (Option B) cannot dispatch until
     Phase C/D completes. Both paths must converge post-Phase D so that
     `compute.dispatch.submit` works for all springs uniformly.
- **Evolution (May 12, 2026 — warm API + kernel-module roadmap):**
  - **Cold vs warm init mismatch fixed:** `GpuContext::from_vfio()` called
    `NvVfioComputeDevice::open()` which runs cold init — destroying warm
    state from `toadstool device warm-catch`. Added three warm-aware entry points
    to `coral-gpu/src/context.rs`:
    - `from_vfio_warm(bdf)` — auto-detect SM, warm open with deferred bus-master
    - `from_vfio_warm_with_sm(bdf, sm)` — explicit SM, warm handoff
    - `from_vfio_warm_legacy(bdf, sm)` — legacy VFIO group path for K80
      (no iommufd FLR that kills PLX 8747 bridge)
  - **Validation binary updated:** `validate_vfio_sovereign` defaults to warm
    mode, `--cold` flag for cold init, K80 uses legacy variant automatically.
  - **Scenario updated:** `s_vfio_dispatch` uses `from_vfio_warm_with_sm()` for
    Titan V and `from_vfio_warm_legacy()` for K80.
  - **Hardware validation blocked:** Ember subprocess crashes on startup
    (zombie `[toadstool-ember] <defunct>` processes). `toadstool device warm-fecs` cannot
    relay to ember. GPUs are cold (FECS PRI timeout). Warm API wiring is
    correct but hardware E2E requires upstream ember fix.
  - **Kernel-module evolution roadmap:** ~~`coral-kmod` already proxies nvidia
    RM via `/dev/coral-rm` for Blackwell.~~ **S276: coral-kmod fossilized.** RM ABI
    absorbed into `toadstool_cylinder::nv::rm_abi` (22 repr(C) structs). Userspace
    RM path now via catalyst pipeline + `rm_trigger` Rust binary. Long-term: if kernel
    module path resurfaces, it will be built fresh from Rust types, not resurrected C.
    Warm boot experiments are R&D for register sequences; pattern: hotSpring solves
    locally, hands patterns upstream, primals absorb and abstract.
- **Validation:** 590/590 lib tests pass. `cargo check --features sovereign-dispatch`
  compiles clean with VFIO feature and warm API.
- **Ownership audit (May 12, 2026 — ember/glowplug dual-existence resolved):**
  - **Root cause of ember crash:** Stale `/usr/local/bin/toadstool-ember` binary
    (pre-absorption build) caused zombie `<defunct>` processes. Fixed by
    rebuilding from current toadStool / plasmidBin ecoBin sources.
  - **Cylinder device.swap translation bug FIXED:** In diesel engine mode,
    the ECU forwards `device.swap` to cylinder→ember, but ember only knows
    `ember.swap`. Added translation layer in `cylinder.rs` to convert
    `device.*` methods to `ember.*` before forwarding to ember.
  - **Titan V warm dispatch results (post-fix):**
    - VFIO warm open: PASS (Nvidia Sm70)
    - WGSL compile (write_constant): PASS (192 bytes, 22 GPRs)
    - WGSL compile (wilson_plaquette_f64): PASS (6000 bytes, 38 GPRs)
    - WGSL compile (su3_gauge_force_f64): PASS (20096 bytes, 54 GPRs)
    - Dispatch + readback: FAIL (sentinel 0xDEADBEEF — FECS compute context
      not fully initialized from single nouveau round-trip)
  - **Dual-existence (May 12 snapshot; superseded May 13):** Diesel runtime was split between legacy coralReef-hosted binaries (`coral-ember`, `coral-glowplug`, `coralctl` → now **`toadstool-ember`**, **`toadstool`**, **`toadstool device`**) and early toadStool library crates. **Resolved:** diesel daemon + sockets consolidated under toadStool (`/run/toadstool`); coralReef is shader-compile-only (see Evolution Pass below).

---

### GAP-HS-096 — Ember/Glowplug Ownership: Dual-Existence Audit (May 12 2026)

- **Severity:** Critical (architectural — blocks toadStool as sole hardware lifecycle daemon)
- **Classification:** Ownership evolution → primal boundary resolution
- **Trigger:** Ember subprocess crashes traced to stale diesel-stack binary install (historically coralReef-built paths; use **plasmidBin ecoBins** / toadStool rebuilds).
  Investigation revealed ember/glowplug/cylinder exist in both primals
  with different maturity levels.
- **Ownership map (May 12 audit — superseded May 13; see Evolution Pass below):**
  - **coralReef:** Shader compilation primal (`shader.compile.*`) only; diesel stack excised from coralReef.
  - **toadStool:** Diesel engine (ember / glowplug / cylinder / driver), hardware lifecycle IPC, **`toadstool device`** CLI — deploy via **plasmidBin ecoBins**; runtime dirs **`/run/toadstool`** (legacy **`/run/coralreef`** / **`CORALREEF_*`** env vars deprecated → **`TOADSTOOL_*`**).
  - **Post-audit resolution:** Phase C/D items below were tracked May 12; **toadStool S243/S254** (sections below) record absorption completion (`toadstool-ember.service`, `toadstool-glowplug.service`, warm-catch, VFIO parity).
- **Fixes applied:**
  1. Rebuilt diesel stack binaries from source (toadStool / plasmidBin ecoBins), reinstalled
  2. Fixed cylinder `device.*` → `ember.*` method translation in `cylinder.rs`
  3. Titan V warm VFIO open + compilation proven (3/4 tests PASS)
- **Remaining gaps (May 12 snapshot — largely cleared May 13; see S243/S254 below):**
  - RPC/service parity items below were tracked during dual-existence; treat as **historical** unless reopened upstream.
  - **`toadstool device`** CLI parity (~20 legacy `coralctl` subcommands) — shipped S253+
  - systemd: **`toadstool-glowplug.service`**, **`toadstool-ember.service`**
- **Validation:** 590/590 lib tests pass.

---

### Evolution Pass — May 13, 2026 (updated: post-excision alignment)

All three GAPs (094, 095, 096) have been consolidated into a per-primal
evolution pass handoff:
`infra/wateringHole/handoffs/HOTSPRING_SOVEREIGN_COMPUTE_EVOLUTION_PASS_MAY13_2026.md`

**Post-excision update**: coralReef Sprint 9 excised the entire diesel engine
stack. `coral-gpu` path dependency broken and commented out in `Cargo.toml`.
`sovereign-dispatch` feature is now a stub. 590/590 lib tests pass.

Updated directives:

- **coralReef** (E1–E2 SUPERSEDED, E3 RESOLVED, E4 DONE): Diesel stack fully
  excised. coralReef is a pure compiler primal. No remaining hardware work.
- **toadStool** (E1–E3, CRITICAL PATH): Phase C is now sole critical path for
  sovereign compute. No coralReef fallback exists. Parity gaps and C1–C7
  execution plan remain the roadmap.
- **hotSpring** (self): Rewire sovereign-dispatch to toadStool post-Phase C,
  validate each C-item on hardware, adopt barraCuda v0.4.0 dispatch wire,
  migrate fleet discovery from coralReef to toadStool paths.

The upstream evolution pass document has been updated with post-excision state:
`infra/wateringHole/handoffs/UPSTREAM_PRIMAL_EVOLUTION_PASS_12_14_MAY12_2026.md`

---

### Rewire Pass — May 13, 2026

hotSpring rewired to fully modern architecture post-excision:

- **`glowplug_client.rs`**: `from_nucleus` now resolves `compute` domain
  (toadStool) first, falls back to `shader` (legacy). Error variant renamed
  `NoCoralreefEndpoint` → `NoComputeEndpoint`. Module doc updated.
- **Sovereign bins** (`validate_vfio_sovereign`, `validate_coral_sovereign`,
  `bench_sovereign_parity`): Docs updated to reflect coral-gpu excision and
  toadStool Phase C dependency. All behind `sovereign-dispatch` feature gate.
- **`s_vfio_dispatch.rs`**: Description and scenario doc updated.
- **`hardware_calibration.rs`**: Reference updated from `coral-driver` to
  `toadStool Phase C`.
- **Compile IPC**: `GLOBAL_CORAL` / `compile_wgsl_direct` path confirmed
  correct — still talks to coralReef as pure compiler.
- **Capability registry + niche**: Already modern (`compute.dispatch.*` →
  toadstool, `shader.compile.*` → coralreef, `precision.route` → barracuda).
- **Fleet discovery**: Already toadStool-first (NUCLEUS → compute.sock → legacy).
- **590/590** lib tests pass.

---

### toadStool S243 Audit + Rewire — May 13, 2026

Deep audit of toadStool S237–S243 with hotSpring capability alignment.

**toadStool state (S243, 22,843+ tests, ~83.6% coverage):**

- **Phase A (ember absorption): COMPLETE** — `toadstool-ember`,
  `VfioResourceHandle`, vendor lifecycle, sysfs, device pool, dispatch
  path. `compute.dispatch.capabilities` reports `ember.phase: "B"`.
- **Phase B (glowplug absorption): COMPLETE** — `SwapOrchestrator` with
  real `SysfsSwapExecutor` (PCI unbind/rebind), `GpuPersonality`,
  `GlowPlugClient` using orchestrator, 7-step swap+boot.
- **Phase C (cylinder + coral-driver): PLANNING ONLY** — Split plan
  created (S241), recon complete (S243), legacy `swap_device` removed,
  but no `toadstool-cylinder` crate yet. No coral-driver absorption.
  VFIO PBDMA dispatch WIRED (S258) — full `ComputeDevice` trait impl.
- **Phase D (local dispatch): WIRED** (S254 AMD, S258 NVIDIA PBDMA)

**67 live JSON-RPC methods** confirmed in handler, including:
- `compute.dispatch.*` (submit, status, result, forward, capabilities)
- `compute.dispatch.pipeline.submit/status` — multi-stage ordered dispatch
- `compute.performance_surface.report/query/list` — silicon performance
- `compute.route.multi_unit` — multi-GPU routing
- `compute.hardware.*` (observe, status, vfio_devices, distill, apply,
  share_recipe, auto_init, auto_init_all) — full HW learning surface
- `shader.dispatch` — compiled binary dispatch
- `gpu.query_info/memory/telemetry` — GPU introspection
- `ember.list/status` — sysfs-based device listing (Phase A/B)
- `auth.check/mode/peer_info` — MethodGate (JH-0+JH-2)
- `provenance.query` — local provenance

**Phase C pending (confirmed NOT served as JSON-RPC):**
- `ember.swap` / `device.swap` — internal via SwapOrchestrator only
- `ember.warm_cycle` / `ember.adopt_device` — not present
- `ember.fecs.state` / `ember.device.health` / `ember.device.recover`
- `device.list` — use `ember.list` instead
- `sovereign.boot` — Rust API only (`SwapOrchestrator::execute_boot`)

**VFIO reality:** `VfioResourceHandle` is metadata + optional fd number;
ember crate does **not** own ioctl/open path. `compute.hardware.vfio_devices`
is sysfs/metadata listing, not VFIO fd acquisition.

**hotSpring rewire:**
- Capability registry + niche expanded: +15 new toadStool methods
  (pipeline, performance surface, HW learning expanded, auth, provenance)
- `ipc/tier2.rs`: Added `dispatch_capabilities()` helper for S243 response
- `glowplug_client.rs`: Phase C pending annotations on `device.swap`,
  `device.list`, `sovereign.boot`, `device.dispatch`
- `fleet_client.rs`: Ember phase B documentation
- Registry↔niche lockstep test passes
- **591/591** lib tests pass (up from 590)

**Previously listed blockers (all RESOLVED by toadStool S245-S254):**
1. ~~`toadstool-cylinder` crate~~ — **DONE (S245)**
2. ~~Coral-driver absorption~~ — **DONE (S246-S248)**
3. ~~Real VFIO fd holding~~ — **DONE (S253, OwnedFd)**
4. ~~`ember.swap` / `sovereign.boot`~~ — **DONE: `device.swap` + `device.warm_catch` (S252)**
5. ~~Warm-catch pipeline~~ — **DONE (S252)**
6. ~~CLI parity~~ — **DONE: `toadstool device` CLI (S253)**

All Phase C blockers RESOLVED. Phase D (LocalDeviceFactory) WIRED (S254).

---

### toadStool S254 Phase C+D Rewire — May 13, 2026

toadStool shipped Phase C complete (S245-S253) and Phase D factory (S254).
hotSpring rewired to match:

- **Env vars:** Prefer **`TOADSTOOL_*`** (`TOADSTOOL_RUN_DIR`, `TOADSTOOL_SOCKET`, manifest discovery). Legacy **`CORALREEF_RUN_DIR`**, **`CORALREEF_SOCKET`**, **`CORALREEF_MANIFEST`**, **`CORALREEF_GLOWPLUG_SOCKET`** are deprecated compatibility aliases only.
- **Socket paths**: `/run/toadstool` default (legacy `/run/coralreef` retained only as fallback). Discovery accepts both `toadstool-ember-*` and legacy `ember-*` socket names.
- **Capability registry**: +10 new methods (device.swap, device.warm_catch,
  device.list/status/reacquire, ember.reacquire, mmio.read32/write32/batch,
  mmio.pramin.read32, mmio.bar0.probe, mmio.falcon.status). All
  phase-c-pending entries promoted to routed.
- **`glowplug_client.rs`**: Phase C complete annotations — device management
  and dispatch all now served by toadStool.
- **74 toadStool JSON-RPC methods**, 8,832+ lib tests upstream.
- **Phase D**: AMD sovereign dispatch live (GEM/PM4/fence). NVIDIA
  `NvVfioComputeDevice` FECS-gated (returns Unsupported until firmware bridge).
- **591/591** hotSpring lib tests pass.

**NVIDIA PBDMA dispatch WIRED** (toadStool S258): `NvVfioComputeDevice` now
implements full `ComputeDevice` trait: `alloc()` → VFIO DMA, `upload()` →
host memcpy, `dispatch()` → GPFIFO pushbuf + doorbell, `readback()` → host read,
`sync()` → poll GP_GET. FECS-gated (warm probe S256). AMD DRM path live.
Next: hardware validation on Titan V and K80.

---

### GAP-HS-097 — Deep Debt Resolution + Evolution Sprint (May 13 2026) — RESOLVED

- **Severity:** Low (code health / ecosystem compliance)
- **Classification:** Deep Debt → evolution sprint
- **Trigger:** primalSpring "Deep Debt Resolution + Evolution Sprint" directive.
- **Completed:**
  1. **println/eprintln migration:** 10 library-core modules migrated from
     `eprintln!`/`println!` to `log::info!`/`log::warn!`/`log::error!`/`log::debug!`:
     `precision_brain`, `hardware_calibration`, `compute_dispatch`, `composition`,
     `gpu/adapter`, `low_level/bar0`, `certification`, `receipt_signing`,
     `dag_provenance`, `data`, `validation/harness`.
  2. **Hardcoded lab BDFs evolved:** `s_compute_trio`, `s_vfio_dispatch`,
     `s_hotqcd_dispatch` — all hardcoded PCI BDFs replaced with env var
     overrides (`HOTSPRING_RTX5060_BDF`, `HOTSPRING_TITAN_V_BDF`,
     `HOTSPRING_K80_BDF`) with lab defaults. Shader paths resolved via
     `CARGO_MANIFEST_DIR` with `HOTSPRING_QCD_SHADER_DIR` override.
  3. **blake3 pure Rust:** `default-features = false` drops `cc` C build
     dependency. Default build has zero C dependencies.
  4. **Boot scripts migrated:** Created `toadstool-ember.service` and
     `toadstool-glowplug.service`. `k80-wake-and-run.sh` updated to use
     `TOADSTOOL_*` vars and `toadstoolctl`. 9 coral-era scripts archived
     to `scripts/archive/`.
  5. **unwrap() evolution:** Top 10 concerning binary targets evolved:
     `validate_gpu_gradient_flow` (8), `validate_precision_matrix` (4),
     `validate_gradient_flow` (4), `gpu_physics_proxy` (3),
     `validate_sovereign_roundtrip` (3), `meta_table_scan` (2),
     `validate_multi_observable_npu` (2), `validate_silicon_science` (2),
     `compare_flow_integrators` (2). Patterns: `.unwrap()` → `let Some(x) = .. else`,
     `.map_or(NAN, ..)`, `.expect("context")`, `.is_ok_and(..)`.
  6. **CI gate:** `.github/workflows/ci.yml` — `cargo check`, `cargo clippy`,
     `cargo test --lib`, `cargo fmt --check`. No prior CI workflow existed.
  7. **Dependency audit:** `docs/DEPENDENCY_AUDIT.md` — full ecoBin compliance
     assessment. Default build: zero C deps. wgpu/tokio documented as
     ecosystem boundaries. cudarc/rustix feature-gated.
- **Validation:** 591/591 lib tests pass. Zero clippy warnings.
- **Handoff:** `wateringHole/handoffs/HOTSPRING_DEEP_DEBT_SPRINT_MAY13_2026.md`

### GAP-HS-098 — Niche Convergence: Wire Hygiene + Node Atomic Scenario (May 13 2026) — RESOLVED

- **Severity:** Low (wire correctness + scenario coverage)
- **Classification:** Niche convergence → atomic deployment prep
- **Trigger:** primalSpring "Delta Spring Directive — Niche Convergence → Atomic Deployment"
  (May 13, 2026). ludoSpring found bearDog wire name discrepancy; all springs
  directed to verify. Node atomic live validation path needed scenario in
  UniBin registry.
- **Completed:**
  1. **bearDog wire name fix:** `receipt_signing.rs` corrected from `payload`/`encoding`
     params to canonical `message` (base64) per bearDog `handle_sign_ed25519` spec.
     `validate_nucleus_tower.rs` also fixed to base64-encode probe message.
  2. **`base64_encode` crate module:** Extracted from `dag_provenance.rs` inline module
     to shared `src/base64_encode.rs` for reuse across receipt signing and tower validation.
  3. **skunkBat wire verified:** Already using `security.audit_log` — correct.
  4. **`s_node_atomic` scenario:** Structural validation of Node atomic (proton) added to
     UniBin registry — 5 domain checks, Tower superset, standalone behavior, SEMF/plaquette
     science baselines (15 checks).
  5. **Harvest script evolved:** `scripts/harvest-ecobin.sh` updated from retired
     `hotspring_primal` binary to `hotspring_unibin`. All UniBin modes registered.
  6. **8 clippy errors resolved:** 5 default + 3 barracuda-local (doc paragraph, if_not_else,
     bool_to_int_with_if, manual_let_else, map_unwrap_or, unwrap_used).
- **Validation:** 595 (default) / 1,041 (barracuda-local) lib tests pass. Zero clippy warnings.

### GAP-HS-099 — Deep Debt Resolution + Evolution Sprint (May 13 2026) — RESOLVED

- **Severity:** Low (code health / ecosystem compliance)
- **Classification:** Deep debt → evolution audit + resolution
- **Trigger:** primalSpring "Deep Debt Resolution + Evolution Sprint" directive.
- **Full audit completed across all 7 dimensions:**
  1. **TODO/FIXME/HACK:** Zero markers in library or binary code.
  2. **Modern Rust idioms:** `#![forbid(unsafe_code)]`, `#![deny(clippy::unwrap_used)]`,
     zero clippy, `#[expect]` over `#[allow]`, `let...else`, `is_ok_and()`.
  3. **External deps:** Zero C deps on default build. `deny.toml` bans 12 categories.
  4. **Large files:** All 17 files >800L are standalone bin targets. Library max is
     `niche.rs` (846L) — proper structure, not a split candidate.
  5. **Unsafe:** 2 files, both feature-gated (`low-level`, `cuda-validation`).
     Library has `#![forbid(unsafe_code)]`.
  6. **Hardcoding:** coralReef socket paths evolved to env-var discovery.
     8 binaries migrated. All `/proc/`, `/sys/`, BDF, NPU paths already discoverable.
  7. **Mocks:** Zero production mocks. All outside `#[cfg(test)]`.
- **Resolved:**
  1. `fleet_client::ember_socket_candidates(bdf)` + `glowplug_socket_path()` with
     `TOADSTOOL_GLOWPLUG_SOCKET` / `TOADSTOOL_RUN_DIR` env-var discovery.
  2. 8 experiment binaries migrated from `/run/coralreef/` hardcoded paths.
  3. `gpu_flow.rs` placeholder buffer labels → `*_unused`.
  4. `silicon_qcd/flow.rs` removed `_uni: ()` placeholder parameter.
  5. Clippy `collapsible_str_replace` fix.
- **Documented for future evolution:**
  25 binary targets use `panic!` in unrecoverable paths (tokio runtime, GPU init,
  weight export). Library has zero panic paths. Evolution to `Result` mains is polish.
- **Validation:** 625 (default) / 1,045 (barracuda-local). Zero clippy. Zero TODO.
- **Handoff:** `wateringHole/handoffs/HOTSPRING_DEEP_DEBT_SPRINT_MAY13_2026.md`

---

### GAP-HS-098 — Compute Trio Pipeline Rewire (May 13, 2026) — RESOLVED

- **Scope:** Pull + review + rewire from toadStool S255-S257, barraCuda Sprint 64-67,
  coralReef Sprint 5-6.
- **What was rewired:**
  1. **toadStool S255-S257:**
     - Capability registry: added `ember.swap`, `sovereign.boot` semantic aliases
       (both → `device_swap`), `auth.peer_info`, `provenance.get`.
     - `niche.rs` ROUTED_CAPABILITIES aligned to 77 toadStool methods.
     - FECS warm-state detection (`probe_warm_fecs()`) now in `NvVfioComputeDevice`:
       BAR0 probe for PMC_ENABLE, FECS CPUCTL HALTED (bit 5 — reconciled from
       incorrect bit 4), FECS MAILBOX0.
     - CPUCTL HALTED bit fix: bit 5 (0x20) is HALTED, bit 4 was HRESET. Fixed
       in toadStool `mmio.rs` and `firmware.rs`.
  2. **barraCuda Sprint 64-67:**
     - `PrecisionAdvisory` struct: added `dispatch_path` field
       (`"wgpu"` | `"sovereign"` | `"unavailable"`).
     - `dispatch_path` consumed in `s_compute_trio` and `s_hotqcd_dispatch`
       validation scenarios.
     - GAP-HS-041 RESOLVED: `stats.entropy` available (alias of `stats.shannon`).
     - GAP-HS-027 updated: `TensorSession::sub()` and `negate()` shipped (Sprint 66).
       IPC `tensor.batch.submit` handles `sub`/`negate` ops. GEMM routing wired
       with `MatmulPrecision` and tensor-core hints. OOM detection available.
  3. **coralReef Sprint 5-6:**
     - **IPC param fix:** hotSpring was sending `"source"` to `shader.compile.wgsl`;
       coralReef expects `"wgsl_source"`. Fixed in `s_compute_trio.rs`,
       `s_hotqcd_dispatch.rs` (2 call sites), and `compute_dispatch.rs`.
     - Capability registry: added `shader.compile.wgsl.multi`,
       `shader.compile.status`, `shader.compile.capabilities` (new coralReef methods).
     - `naga::Module` direct ingest (`compile_module`/`compile_module_full`) available.
     - PTX SM120: switch lowering, math builtins, atomics/barriers/subgroups shipped.
       Full SM120 texture instruction set still in progress.
     - **HMMA GEMM codegen SHIPPED**: `shader.compile.gemm` endpoint generates PTX
       using `mma.sync.aligned` for SM80+ (f16→f32, f16→f16, TF32). `compile_gemm()`
       produces native tensor-core kernels. Wire compat aliases added (`source` →
       `wgsl_source`, `binary` → `binary_b64`, `info` → `shader_info`).
       `CompilationInfoResponse` wire fields: `gprs`, `shared_memory`, `barriers`,
       `workgroup`, `wave_size`, `local_memory`.
  4. **Env var deprecation:** Legacy **`CORALREEF_SOCKET`** (and related **`CORALREEF_*`** overrides) in `precision_brain.rs` emit warnings — prefer **`TOADSTOOL_SOCKET`**. **`CORALREEF_MANIFEST`** fallback removed.
- **Remaining:**
  - Wire `TensorSession` into `gpu_hmc/mod.rs` (GAP-HS-027 — upstream unblocked).
  - **Hardware validation**: Run DMA roundtrip, GPFIFO NOP submission, warm channel
    creation, and sync timing on Titan V and K80 with toadStool S258 PBDMA dispatch.
  - Run `s_compute_trio` and `s_vfio_dispatch` live with all three GPUs.
  - **HMMA GEMM E2E**: coralReef `shader.compile.gemm` → PTX with `mma.sync.aligned`
    → toadStool PBDMA dispatch. The compile side is ready (SM80+). E2E requires
    Compute QMD construction: coralReef builds Volta compute class method headers
    (SET_SHADER_PROGRAM, LAUNCH); toadStool submits via PBDMA GPFIFO.
  - `CompileResponse` wire compat: coralReef now serves both canonical (`binary_b64`,
    `shader_info`, `gprs`) and legacy aliases (`binary`, `info`, `gpr_count`).
    hotSpring parsers handle both forms.
- **Validation:** 591/591 lib tests pass. Zero clippy warnings.

---

### GAP-HS-100 — Local Debt Resolution + Composition Evolution (May 14, 2026) — RESOLVED

- **Scope:** Seven-item sprint resolving fragile composition patterns.
- **What was implemented:**
  1. **Compile-then-dispatch pipeline:** `compile_and_submit()` chains coralReef compile → toadStool dispatch.
  2. **Circuit-breaker discovery:** `PrimalEndpoint` tracks failures, marks dead after 3, re-probes after 30s.
  3. **Dispatch unification:** `compute_dispatch.rs` canonical; `fleet_toadstool.rs` submit/dispatch deprecated.
  4. **FusedPipeline typed errors:** `FusedSubmitReport` with per-op `Submitted`/`Failed` outcomes.
  5. **`parse_jsonrpc_response()`:** Centralized JSON-RPC envelope parsing.
  6. **TOML-loaded aliases:** `[primal_aliases]` in `capability_registry.toml` at runtime.
  7. **Tiered validation:** `validate_all --tier smoke|nucleus|silicon` (65 suites: 35/7/23).
- **Upstream gaps discovered:**
  - **coralReef:** `sum_reduce_subgroup_f64.wgsl` causes assertion panic killing daemon (GAP for coralReef team).
  - **toadStool:** `compute.dispatch.submit` returns no structured error on invalid binary (empty result, no error field).
  - **plasmidBin:** ecoBin pipeline lag — pre-subgroup-ops / pre-S259 harvests. Automated CI harvest would prevent.
- **Validation:** 596/596 lib tests pass (default). Zero clippy warnings.
- **Handoff:** `wateringHole/handoffs/HOTSPRING_LOCAL_DEBT_COMPOSITION_EVOLUTION_HANDOFF_MAY14_2026.md`

---

### GAP-HS-101 — plasmidBin Local Debt Resolution (May 14, 2026) — RESOLVED

- **Scope:** plasmidBin ecoBin harvest lag, tooling bugs, deployment gaps.
- **What was implemented:**
  1. **Release cascade in `fetch.sh`:** Cascades through 5 most recent releases when a binary is missing from `latest`, solving the incremental-release problem.
  2. **Symlink-aware `doctor.sh`:** Fixed `file` → `file -L` and `du -h` → `du -hL` to correctly identify `static-pie` ecoBins behind backward-compat symlinks.
  3. **Generalized `upgrade-primal.sh`:** Unified upgrade script supporting `--all`, `--trio`, `--status`, `--check`, with automatic rollback on service failure.
  4. **User-mode systemd services:** `barracuda-user.service` and `coralreef-user.service` for `systemctl --user` deployment.
  5. **Full NUCLEUS deployment:** 13/13 primals deployed to `/usr/local/bin/`, all ecoBin (static-pie, stripped).
- **Upstream gaps discovered:**
  - **GAP-PB-001:** `skunkbat` missing checksum entry in `checksums.toml` for `x86_64-unknown-linux-musl` (plasmidBin/primalSpring).
  - **GAP-PB-002:** barracuda does not implement `health.version` RPC (barraCuda team).
- **Validation:** 596/596 lib tests pass. Zero clippy warnings. 13/13 primals deployed. 3/3 compute trio live on IPC.
- **Handoff:** `wateringHole/handoffs/HOTSPRING_PLASMIDBIN_LOCAL_OWNERSHIP_HANDOFF_MAY14B_2026.md`

### GAP-HS-102 — Upstream Absorption + Deep Debt Sprint (May 14, 2026) — RESOLVED

- **Severity:** Low (lint hygiene + composition alignment)
- **Classification:** Upstream absorption + deep debt lint evolution
- **Trigger:** primalSpring "Ecosystem Status Update — May 14, 2026" directive.
  barraCuda v0.4.0 released back, coralReef v0.1.0 released back as pure sovereign compiler,
  plasmidBin composition evolved with skunkBat per atomic model.
- **Completed:**
  1. **Clippy zero warnings restored** across `--all-targets --features barracuda-local`:
     ~25 warnings fixed across bins, tests, and lib (auto-fix + manual).
  2. **Test lint expectations aligned:** 5 `#[cfg(test)]` modules gained `#![expect]`,
     3 unfulfilled expectations removed, 4 integration tests migrated `#[allow]` → `#[expect]`.
  3. **plasmidBin composition:** `[niches.hotspring]` and `ports.env` updated to include
     skunkBat per Tower = bearDog + songBird + skunkBat atomic model. `COMP_TOWER` aligned.
  4. **barraCuda v0.4.0 alignment confirmed:** precision/E2E, VFIO dispatch, health.version
     already wired by biomeGate. No stale `*_cpu` scalar names in codebase.
  5. **coralReef v0.1.0 alignment confirmed:** IPC-only (no direct Rust dependency).
     Blackwell SM120, naga::Module ingest, dual-vendor all accessible via IPC.
- **Validation:** 596/596 lib tests pass. Zero clippy warnings (all-targets barracuda-local).
  Zero unfulfilled lint expectations. `cargo fmt --check` clean.

### GAP-HS-103 — Wave 17 Signal Adoption + Deep Debt Sprint (May 16, 2026) — RESOLVED

- **Severity:** Low (forward evolution + structural improvements, no regressions)
- **Classification:** Neural API signal adoption + deep debt refactoring audit

#### Signal adoption (per primalSpring Wave 17)
  1. **`primal.announce` registration**: `niche.rs` refactored — `register_with_target()`
     now tries `primal.announce` first, falling back to legacy multi-call for older biomeOS.
  2. **`node.compute` signal dispatch**: `dispatch_node_compute()` in `compute_dispatch.rs`.
  3. **`tower.publish` signed publication**: `publish_result()` in `compute_dispatch.rs`.
  4. **Capability registry signals**: `[signals]` section with adopted/candidate tiers.
- **Signal candidates remaining:** `nest.store` (awaiting nestGate evolution).
  `nest.commit` was promoted to adopted in Wave 20 (GAP-HS-104).

#### Deep debt refactoring
  5. **`niche.rs` (932L) → `niche/mod.rs` (516L) + `niche/tables.rs` (394L)**: Table
     extraction. Registration logic visible without scrolling past 400L of data.
  6. **`compute_dispatch.rs` (926L) → `compute_dispatch/mod.rs` (592L) + `fused.rs` (335L)**:
     FusedPipeline and 5 types extracted with their own tests.

#### Comprehensive audit results
- **TODO/FIXME/HACK:** Zero in codebase.
- **`unsafe`:** 10 sites, all necessary (8 BAR0 MMIO mmap/volatile, 2 `Send` impls, 1 CUDA FFI).
- **Large files (>800L):** 19 files. 2 refactored this sprint (`niche.rs`, `compute_dispatch.rs`).
  Remaining 17 are experiment binaries (biomeGate-owned sovereign compute):
  `sarkas_gpu.rs` (856L), `nuclear_eos_l2_hetero.rs` (858L), `nuclear_eos_gpu.rs` (870L),
  `validate_silicon_capabilities.rs` (867L), `validate_precision_matrix.rs` (885L),
  `validate_chuna.rs` (887L), `bench_qcd_silicon.rs` (908L), `bench_silicon_saturation.rs` (923L),
  `bench_silicon_budget.rs` (845L), `validate_silicon_science.rs` (844L),
  `bench_cross_spring_evolution.rs` (934L), `cross_substrate_esn_benchmark.rs` (942L),
  `celllist_diag.rs` (951L), `exp184_k80_gr_sovereign.rs` (932L),
  `glowplug_client.rs` (938L), and 2 fossilized bins.
- **External deps:** 14 crates, all pure Rust except `cudarc` (CUDA FFI, feature-gated) and
  `wgpu` (inherent to GPU mission). `blake3` configured C-free.
- **Mock leakage:** None. `NpuSimulator` is intentional production simulation.
- **Hardcoded paths:** ~45 socket path literals. Production paths use env-var fallback chains
  (`BIOMEOS_SOCKET_DIR` → `XDG_RUNTIME_DIR` → `/run/toadstool` → `temp_dir`). Test paths
  are appropriately isolated in `#[cfg(test)]` modules.

#### Benchmark & paper audit
- **Python CPU benchmarks:** Yes — `control/` + `validate_*` + `run_all_parity.py`, 9/9 papers green.
- **Kokkos/LAMMPS GPU parity:** Yes — `bench_md_parity`, `bench_kokkos_complexity`. Gap 27× → 3.7×.
- **OpenMM/GROMACS/Galaxy:** Not applicable per project physics scope.
- **Papers remaining:** ~25 queued (Paper 23, Track 5 [25-31], Tier 4 [32-42], LTEE B9).
- **Datasets partial:** Militzer FPEOS (partial), atoMEC (7/9), Zenodo surrogate (optional 6GB).

- **Validation:** 596/596 lib tests pass. Zero clippy warnings. `cargo fmt --check` clean.

### GAP-HS-104 — Wave 20 Schema Standardization (May 16, 2026) — RESOLVED

- **Severity:** Low (schema alignment, no regressions)
- **Classification:** primalSpring Wave 20 absorption
- **Trigger:** primalSpring "Wave 20 Delta Spring Evolution — Schema Standardization + E2E Validation"
  directive. Registry expanded to 445 methods. `capability.list` canonical envelope defined.
  `nest.commit` E2E validation scenario added upstream.
- **Completed:**
  1. **`capabilities_list_response()`**: New canonical response builder in `niche/tables.rs`.
     Returns `{ "capabilities": [...], "count": N, "primal": "hotspring" }` per Wave 20 schema.
  2. **`primal.list` registered**: Added to `capability_registry.toml` as routed capability
     (biomeOS-served) and to `ROUTED_CAPABILITIES` in `niche/tables.rs`.
  3. **`nest.commit` signal dispatch**: `commit_provenance()` in `dag_provenance.rs` dispatches
     via `signal.dispatch("nest.commit", ...)` with fallback to direct `ledger.record` +
     `attribution.braid`. Signal promoted from candidate to adopted in `[signals]`.
  4. **`s_schema_standard` scenario**: Validates capability.list envelope shape (array, count,
     primal), signal registry presence (3 adopted, 1 candidate), niche identity constants.
- **Validation:** 596 (default) / 1,045 (barracuda-local) lib tests pass. Zero clippy warnings.
  `cargo fmt --check` clean.

### GAP-HS-105 — Deep Debt Sprint: glowplug_client Refactor + Full Audit (May 16, 2026) — RESOLVED

- **Severity:** Low (refactoring, no regressions)
- **Classification:** Deep debt resolution
- **Trigger:** Reiterated deep debt directive — modernize, refactor large files, audit all debt dimensions.
- **Completed:**
  1. **`glowplug_client.rs` refactored (938L → 647 + 221):** Split into `glowplug_client/mod.rs`
     (client impl, free functions, tests — 647L) and `glowplug_client/types.rs` (protocol types,
     error variants, response structs — 221L). **Zero library files >800L remain** — highest is
     `gpu_rhmc.rs` at 796L.
  2. **`#[allow(deprecated)]` → `#[expect(deprecated)]`** in `compute_dispatch/mod.rs:359`:
     upgraded to idiomatic Rust 1.81+ lint expectation.
  3. **Full audit re-confirmed:**
     - **TODO/FIXME/HACK:** Zero in all library code.
     - **`unsafe`:** `low_level/` module (`bar0.rs` + `falcon.rs`) uses `#[allow(unsafe_code)]`
       for MMIO mmap/volatile — inherently unsafe, well-audited. Lib uses `#![deny(unsafe_code)]`.
       1 in `validate_5060_dual_use.rs` (CUDA FFI, binary only). No evolution possible.
     - **External deps:** All pure Rust except `cudarc` (CUDA FFI, feature-gated) and `wgpu`
       (Vulkan backend, unavoidable for GPU). `blake3` explicitly avoids C build path.
     - **Hardcoding:** Production paths (`/run/toadstool`) have env-var fallbacks. Routing tables
       in `niche/tables.rs` are compile-time self-knowledge by design.
     - **Mocks:** `NpuSimulator` is intentional cross-substrate math, not test leakage.
     - **`.unwrap()`:** `#![deny(clippy::unwrap_used)]` enforced at crate level — zero in lib code.
     - **`Box<dyn>`:** Zero in hot paths.
  4. **Benchmark status confirmed:**
     - Python CPU parity: 10 papers wired (6, 8–13, 43–45), `run_all_parity.py` green.
     - Kokkos GPU parity: `bench_md_parity`, `bench_kokkos_complexity` — gap 27× → 3.7×.
     - OpenMM/GROMACS/Galaxy: Not applicable per physics scope.
  5. **Paper queue:** ~25 queued (Paper 23/Sulfolobus, Track 5 [25–31], Tier 4 [32–42], LTEE B9).
     LTEE B1–B7 complete per primalSpring `LTEE_PAPER_QUEUE_TRACKER.md`.
  6. **Dataset status:** Militzer FPEOS (partial), atoMEC (7/9), Zenodo surrogate (optional 6GB),
     Dense Plasma Properties DB (off-repo), Sulfolobus genomes (wetSpring queued).
- **Validation:** 596 (default) / 1,045 (barracuda-local) lib tests pass. Zero clippy warnings.
  `cargo fmt --check` clean.

### GAP-HS-106 — Wave 20 Debt Resolution (May 17, 2026) — RESOLVED

- **Severity:** Low (documentation drift + fossilized binary alignment)
- **Classification:** primalSpring Wave 20 debt resolution audit
- **Trigger:** `WAVE20_DEBT_RESOLUTION_MAY17_2026.md` — primalSpring audited all delta springs
  post-Wave 20 and identified 4 hotSpring-specific debt items.
- **Completed:**
  1. **Fossilized RPC shape fixed**: `hotspring_primal.rs` `capability.list` handler now returns
     canonical `{ "capabilities": [...], "count": N, "primal": "hotspring" }` envelope.
  2. **`nest.commit` doc drift resolved**: Removed `nest.commit` from candidate lists in
     `PRIMAL_GAPS.md` (GAP-HS-103), Wave 17 handoff, and doc evolution handoff.
     Only `nest.store` remains as candidate (awaiting nestGate).
  3. **`commit_provenance()` documented as scaffolding**: Added wiring status doc to
     `dag_provenance.rs` — ready for Titan V pipeline session finalization or any
     `validate_*` binary running a full DAG lifecycle.
  4. **Test count verified**: 596 (default lib) / 1,045 (barracuda-local lib) confirmed.
     Workspace `cargo test` compile errors in biomeGate binaries (feature-gate debt) —
     not strandGate-side issue. primalSpring's cited 1,607 figure includes binary tests
     that require biomeGate's `barracuda-local` feature gating fix.
- **Validation:** 596 (default) / 1,045 (barracuda-local) lib tests pass. Zero clippy warnings.

### GAP-HS-107 — Tier 2 Sovereign Compute Blocker: TPC PRI Ring Wall (May 21, 2026)

- **Severity:** High (blocks all sovereign shader execution on Titan V)
- **Classification:** TPC PRI ring station missing — blocks vendor-atheistic compute
- **Root Cause (refined Exp 215):** After binary-patched nouveau warm handoff, GPC
  **fabric** survives (6/6 GPCs alive at `0x8780029F`) but **TPC PRI ring stations
  are never created** by nouveau on Volta. The `0xBADF5040` at TPC control registers
  is not power-gating — it is a PRI ring routing fault indicating the TPC station was
  never registered with the ringmaster. Nouveau on Volta cannot load signed PMU firmware
  (`pmu: firmware unavailable`), so the compute domain initialization that creates TPC
  stations never runs. This is distinct from the original Exp 210 framing which
  characterized the entire GPC domain as power-gated.
- **PMU Software Path: CLOSED (Exp 211):** PMU is HS-locked (SCTL=`0x3002`), DMEM
  returns `0xDEAD5EC2` sentinel, queue HEAD read-only, interrupt injection blocked.
  Six ungating strategies attempted — all failed.
- **Evidence (Exp 215):**
  - GPC0 per-unit (`0x500000`) → `0x8780029F` (**alive** — GPC fabric preserved)
  - GPC0 TPC0 control (`0x504000`) → `0xBADF5040` (**missing** — PRI station not registered)
  - GPC0 TPC0 SM0 (`0x504200`) → `0x000900F0` (**alive** — SM on different PRI sub-path)
  - CE4 (`0x108000`) → `0x01004005` (**alive**)
