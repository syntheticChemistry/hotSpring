# CHANGELOG — page 2 of 3

## Sovereign VFIO Dispatch Bridge (May 18, 2026)

### Added
- **Experiment 209 — Sovereign VFIO Dispatch Bridge**: anchor-fd adoption
  bridges ember→dispatch gap. `ComputeDevice::adopt_anchor_fds()` trait
  method + `NvVfioComputeDevice::open_vfio_from_received()` enable VFIO
  dispatch when ember holds the VFIO group (EBUSY workaround).
- **`dup_received_fds_from_anchor()`**: Server helper that extracts
  anchor VFIO fds (device + iommufd/container) into `ReceivedVfioFds`.
- **FECS setup in adopted path**: `fecs_setup_channel()` called after
  `open_vfio_from_received()` to send INIT_CTXSW/BIND_CHANNEL/COMMIT.

### Validated
- **VFIO device from anchor fds**: `VfioDevice::from_received()` on dup'd
  anchor fds — BAR0 mmap, DMA backend, PFIFO channel, all working.
- **PBDMA pushbuffer submission on warm Titan V**: GP_PUT advances, GPFIFO
  entry ingested by hardware.
- **coralReef SM70 compile**: WGSL → SM70 SASS (240B, 15 instructions, 30ms).
- **compute.dispatch.submit → local_cylinder**: Full dispatch pipeline
  (alloc → upload → dispatch → sync → readback) returns `completed`.

### Known Gap
- **PGRAPH power gating**: FECS method mailbox (0x409xxx) returns PRI fault
  (0xbadf5545) after nouveau→vfio-pci handoff. FECS alive but GR engine
  power-gated — context switching blocked. PMC toggle insufficient.

## Reboot-Efficient Sovereign Evolution (May 18, 2026)

### Added
- **Experiment 208 — Reboot-Efficient Sovereign Evolution**: fd store chain
  proven end-to-end. Warm keepalive validated across daemon restarts.
- **`sovereign.warm_status` RPC**: Lightweight method reporting anchor state,
  boot state probe (via sysfs BAR0), PMC_ENABLE, PRAMIN sentinel, and fd store
  capability per GPU. No pipeline execution required.
- **Cold pipeline early-exit**: New `skip_cold_memory_training` flag on
  `SovereignInitOptions`. Cold GPUs skip doomed `memory_training` stage,
  reducing pipeline from ~14s to ~200ms (70× faster).
- **Anchor confirmation logging**: `sovereign.init` and `sovereign.profile`
  handlers now log `anchor_held` status at pipeline completion.

### Validated
- **systemd FileDescriptorStore**: 4 VFIO fds (2 device + 2 iommufd) stored
  on SIGTERM, retrieved on startup, anchors reconstructed — proven with cold
  and warm GPUs.
- **Post-reboot warm keepalive**: Both Titan Vs warm after power cycle
  (`compute_ready: true`, 3.9s pipeline). Warm state **persists across
  `systemctl restart`** — first-ever warm keepalive on sovereign hardware.
- **Twin-card warm profiles**: falcon_boot ACR dominates at 94.5% (3.7s).

### Optimized
- **Falcon warm preservation — VALIDATED**: Early falcon probe before
  `pgraph_reset` detects `WarmPreserved`/`WarmRunning` FECS state. When
  detected, skips `pgraph_reset` + `falcon_boot`. **Warm pipeline: 183ms**
  (76× faster than cold, 21× faster than pre-falcon-fix warm). Boot ROM
  FECS firmware survives VFIO device open (PC=0xB0+), so the first
  sovereign.init after power cycle benefits — no ACR boot needed.
- **FLR PC threshold (>= 0x40)**: Prevents false-positive warm detection
  from Function Level Reset residual PCs (0x00–0x10). ACR firmware entry
  points are 0x80+ (code section). Correctly classifies post-FLR cold
  state vs genuine running firmware.

## Unreleased — Sovereign Boot Abstraction + Profiling (May 18, 2026)

### Added
- **Experiment 207 — Sovereign Boot Abstraction + Twin Profiling**: Unified
  warm/cold boot model with `SovereignBootState` enum, `WarmKeepalive` facade,
  `sovereign.profile` RPC method, and twin-card profiling experiments.
- **`boot_state.rs`** (cylinder): `SovereignBootState::Warm`/`Cold`,
  `ColdBootReason` enum (PowerOnReset/BusReset/D3Cold/FdLost/Unknown),
  `BootCapability` flags, `probe_boot_state()` — single source of truth
  replacing scattered `is_warm_gpu()` + `FalconWarmState` + `warm_detected`.
  Module-level docs codify the **hardware line**: cold boot = power-on reset
  = boot ROM trains HBM2 = same wall NVIDIA faces. 10 unit tests.
- **`warm_keepalive.rs`** (ember): `WarmKeepalive` owning wrapper,
  `WarmKeepaliveRef` non-owning view, `KeepaliveStore`, `DmaSpec` —
  facade over VfioAnchor + Clutch + systemd fd store. 5 unit tests.
- **`sovereign_profile.rs`** (cylinder): `SovereignProfile` struct with
  per-stage µs timings, `RegisterSnapshot` (BOOT0/PMC/PTIMER/FECS/GPCCS),
  pre/post-pipeline snapshots. 2 serde tests.
- **`sovereign.profile` RPC**: JSON-RPC method returning detailed profiling
  data. Enables twin-card experimentation without log scraping.
- **Twin-card cold profiling**: Both Titan Vs profiled in cold state.
  Card 1: falcon=3697ms, memory=5419ms (11.3s total).
  Card 2: falcon=224ms, memory=10537ms (13.0s total).
  Hardware line confirmed — HBM2 untrained, only power cycle recovers.

### Changed
- **`sovereign_init.rs`**: Pipeline now runs `boot_state_probe` stage,
  `SovereignInitResult` gains `boot_state: Option<SovereignBootState>`.
  `warm_detected` kept for backward compatibility.
- **`FalconWarmState`**: Added `Serialize`/`Deserialize` derives for
  embedding in `SovereignBootState::Warm`.
- **Dispatch handler**: `try_engage_clutch` simplified using `WarmKeepaliveRef`.
- **Method list**: `sovereign.profile` added to core method registry.

## Unreleased — Falcon ACR DMA Boot Solved (May 17, 2026 PM)

### Added
- **Experiment 206 — Falcon ACR DMA Boot Solved**: Wired DMA backend to
  sovereign falcon boot, resolving the ACR HS boot blocker since Exp 080.
  `boot_falcon_hs` loads GR firmware via iommufd-mapped DMA buffers,
  GPCCS+FECS boot successfully. FECS cpuctl=0x10 (halted in command-wait).

### Changed
- **toadStool `sovereign.rs`**: Stateless handler now acquires `DmaBackend`
  from VFIO device. `EmberGateBypass` entered for self-opens. Sysfs path
  probes iommufd cdev for DMA as fallback.
- **toadStool `sovereign_init.rs`**: `gr_init` skipped after successful
  ACR boot (FECS already running, PIO re-upload would conflict).
- **toadStool `open.rs`**: iommufd/cdev failure log promoted to `warn`.

### Fixed
- **02:00.0 unbound**: Titan V #1 had no driver; bound to vfio-pci via
  `driver_override` enabling iommufd cdev path.
- **Stale coral-ember**: Legacy coral-ember processes holding VFIO cdev fds
  blocked iommufd bind (EINVAL). Killed and disabled coral services.

## Unreleased — Dual Titan V Twin Study Baseline (May 17, 2026 PM)

### Added
- **Experiment 205 — Dual Titan V Twin Study Baseline**: Second Titan V
  installed in former K80 PCIe slot. Both GV100 cards validated through
  sovereign.init pipeline with identical results: boot0=0x140000a1,
  PMC_ENABLE=0x5fecdff1, all registers match except PTIMER (expected).
  VBIOS ROM byte-identical (sha256=af04a2c6). IOMMU groups 65+32 provide
  clean isolation for independent VFIO access.

### Changed
- **`/etc/toadstool/glowplug.toml`**: K80 device entries replaced with
  Titan V #2 (`0000:49:00.0`, name: `titan-v-2`, role: `compute`,
  health_policy: `active`). Daemon header updated from "Dual Titan V + K80"
  to "Dual Titan V + RTX 5060".

## Unreleased — primalSpring Audit Absorption (May 17, 2026 PM)

### Added (lithoSpore R1–R4 absorption)
- **`s_anderson_parity` validation scenario**: Cross-tier parity for Anderson
  module (Python spectral_control.py vs Rust validate_spectral). 6 checks:
  Herman/Lyapunov, level statistics, 3D bandwidth, GOE→Poisson, dimensional
  hierarchy, mobility edge. `barracuda-local` feature gate.
- **`spectral_parity.py`**: Python-side cross-tier parity checker comparing
  spectral_control.json against Rust reference values. 6/6 ALL PASS.
- **`docs/DEGRADATION_BEHAVIOR.md`**: Consolidated degradation behavior
  for all 14 primal interactions. Documents what happens when each primal is
  down (all return `Err`/`None`, never panic), circuit breaker (3 failures →
  dead, 30s reprobe), and validation degradation (honest failures, skip-pass
  for standalone mode).
- **Stability tier annotations**: All 117 capabilities in
  `barracuda/config/capability_registry.toml` now have `stability` field
  (`stable`/`evolving`) aligned with primalSpring upstream registry.

### Changed
- **`commit_provenance()`**: Now reports `primals_reached` in return value
  listing which trio components (rhizoCrypt/loamSpine/sweetGrass) were
  successfully contacted. Partial completion is explicit per trio semantics.
- **`dag_provenance.rs` module docs**: Added trio transaction semantics
  documentation (non-atomic commit, partial states, no rollback, domain
  logic never gates on provenance).
- **`spectral_control.py`**: Fixed numpy bool JSON serialization for `--json`
  output mode.

## Unreleased — Wave 20 Experiment Buildouts + Compute Parity (May 17, 2026)

### Added (4-phase experiment + compute evolution sprint)
- **Experiment 197 + 198 standalone files**: `experiments/197_SOVEREIGN_INIT_RPC_WARM_COLD.md`
  and `experiments/198_VENDOR_AGNOSTIC_BOOT_PIPELINE.md` — extracted from EXPERIMENT_INDEX
  entries into full dedicated experiment journals.
- **`s_cpu_gpu_parity` validation scenario**: CPU reference stability checks across
  7 physics domains (QCD, SEMF, Transport, Spectral SpMV, BGK, Euler, Coupled
  Kinetic-Fluid). `barracuda-local` feature gate.
- **`s_toadstool_dispatch` validation scenario**: Offline toadStool dispatch validation
  (parameter assembly, input hashing, barrier shader paths, witness construction,
  serialization, `commit_provenance` parameter checks). No IPC required.
- **`s_mixed_hardware` validation scenario**: forge dispatch routing, pipeline topology
  construction, NUCLEUS atomic composition, and biomeOS graph coordination. Offline.
  `barracuda-local` feature gate.
- **`dispatch_cpu_fallback()`** in `compute_dispatch/mod.rs`: Local CPU execution for
  `vector_add` and `semf_batch` workloads when toadStool is unavailable.
- **`forge::nucleus` module**: NUCLEUS atomic types (Tower/Node/Nest/FullNucleus) with
  domain mappings, substrate compatibility, and `AtomicBinding` for substrate dispatch.
- **`ChannelKind::PcieDirect`**: GPU→NPU PCIe peer-to-peer (no CPU roundtrip) in
  `metalForge/forge/src/pipeline.rs`. New topologies: `mixed_pcie_direct()`,
  `nucleus_atomic()`.
- **`forge::biome_graph` module**: NUCLEUS atomic coordination as directed graph —
  nodes are `(AtomicType, SubstrateKind)` instances, edges are `ChannelKind` connections.
  Pathfinding, reachability, `pcie_direct_hops()`. Standard and PCIe-direct graph
  constructors.

### Changed
- **`validate_mixed_substrate` binary**: Extended with NUCLEUS atomic binding checks,
  PCIe direct topology validation, and biomeOS graph coordination tests.
- **Parity greenboard**: Regenerated to ALL GREEN (10/10 papers). Paper 45 kinetic-fluid
  gap resolved (control JSON already existed, greenboard was stale).
- **`PAPER_REVIEW_QUEUE.md`**: GPU coverage clarified — papers 2,7 CPU-only by design;
  6,17,21,22 CPU-natural; 20 GPU-promotable via SpMV+Lanczos.
- **Doc metrics normalized**: 198 experiments, 596/1,045 lib tests, 22 validation
  scenarios (17 default + 5 barracuda-local) across README, specs, experiments,
  whitePaper/baseCamp docs.

### Metrics
- Validation scenarios: 22 (17 default + 5 barracuda-local)
- Lib tests: 596 (default) / 1,045 (barracuda-local) — all pass
- Clippy: zero warnings
- metalForge/forge tests: 32/32 non-GPU pass (4 wgpu-backend expected in headless)

## Unreleased — Wave 20 Debt Resolution (May 17, 2026)

### Fixed (primalSpring Wave 20 audit response)
- **Fossilized RPC canonical envelope**: `hotspring_primal.rs` `capability.list` handler
  now returns `"count"` and `"primal"` fields per Wave 20 schema standard.
- **`nest.commit` doc drift**: Removed from candidate lists in PRIMAL_GAPS.md, Wave 17
  handoff, and doc evolution handoff. Signal was promoted to adopted in Wave 20.
- **`commit_provenance()` wiring doc**: Added scaffolding status documentation to
  `dag_provenance.rs` — ready for Titan V pipeline integration.

### Metrics
- Lib tests: 596 (default) / 1,045 (barracuda-local)
- Clippy: zero warnings
- Workspace binary compile: biomeGate feature-gate debt (not strandGate scope)

## Unreleased — Deep Debt Sprint: glowplug_client Refactor (May 16, 2026)

### Changed (deep debt — large file refactoring)
- **`glowplug_client.rs` (938L) → `glowplug_client/mod.rs` (647L) + `glowplug_client/types.rs`
  (221L)**: Protocol types (GlowplugDispatchOptions, GlowplugDeviceSummary, GlowplugDeviceDetail,
  GlowplugDaemonHealth, GlowplugError, CaptureTrainingResult, WarmCatchResult,
  SovereignBootResult, BootStepResult) extracted to `types.rs`. Client impl, free functions, and
  tests remain in `mod.rs`. **Zero library files >800L remain.**
- `#[allow(deprecated)]` upgraded to `#[expect(deprecated, reason = "...")]` in
  `compute_dispatch/mod.rs` for idiomatic Rust 1.81+ lint expectations.
- **Full deep debt audit re-confirmed:** zero TODO/FIXME/HACK, zero `.unwrap()` in lib,
  zero `Box<dyn>` in hot paths, `unsafe` confined to `bar0.rs` MMIO + CUDA FFI binary.

### Documentation evolution (same sprint)
- All docs normalized to 596/1,045 test counts, 198 experiments
- README directory tree updated for `niche/`, `compute_dispatch/`, `glowplug_client/` modules
- `hotspring_primal.rs` → `_fossilized/` path corrected in tree
- Notebook upgraded to Level 6 CERTIFIED, stale counts fixed
- whitePaper/README.md date updated to May 16, 2026; experiment count 190 → 198
- whitePaper/baseCamp/README.md date updated to May 16, 2026
- 5 May 13–14 handoffs archived to `wateringHole/handoffs/archive/`
- scripts/README.md: `tools/` path clarified, archive date description improved
- Upstream handoff: `infra/wateringHole/handoffs/HOTSPRING_DEEP_DEBT_DOC_EVOLUTION_MAY16_2026.md`

### Metrics
- Lib tests: 596 (default) / 1,045 (barracuda-local)
- Clippy: zero warnings
- Library files >800L: **zero** (highest: gpu_rhmc.rs 796L)

## Unreleased — Wave 20 Schema Standardization (May 16, 2026)

### Added (Wave 20 absorption — primalSpring schema standard)
- **`capabilities_list_response()`** in `niche/tables.rs` — canonical response
  builder for `capability.list` per Wave 20 schema: `{ "capabilities": [...],
  "count": N, "primal": "hotspring" }`. All downstream consumers get the required
  canonical subset.
- **`primal.list`** added to `capability_registry.toml` as routed capability
  (biomeOS-served). Corresponding entry in `ROUTED_CAPABILITIES`. Ready for
  biomeOS Wave 20 rollout.
- **`commit_provenance()`** in `dag_provenance.rs` — `nest.commit` signal
  dispatch (Wave 20). Dispatches `nest.commit` signal which biomeOS decomposes
  into event.append → crypto.sign → content.put → session.commit → braid.create.
  Falls back to direct `ledger.record` + `attribution.braid` multi-call for
  pre-v3.57 biomeOS.
- **`s_schema_standard` scenario** — validates Wave 20 canonical response shapes:
  capability.list envelope (capabilities array, count, primal), signal registry
  presence (adopted + candidate), niche identity constants.
- **`nest.commit` promoted** from signal candidate to adopted in
  `capability_registry.toml` `[signals]`.

### Metrics
- 596 (default) / 1,045 (barracuda-local) lib tests pass
- Zero clippy warnings
- Zero format drift
- 18 registered scenarios (default) / 21 (barracuda-local)

## Unreleased — Post-BootPipeline Documentation + Cross-Team Handoff (May 16, 2026)

## Unreleased — VBIOS Interpreter Live Validation (Exp 204, May 17, 2026)

### Fixed (toadStool cylinder — VBIOS interpreter `opcodes.rs`)
- **`0x56` INIT_CONDITION_TIME stride**: 5 → 3. Our Maxwell+ path assumed an
  extended u16 delay field; nouveau uses stride 3 for all generations.
- **`0x3A` INIT_GENERIC_CONDITION stride**: Now uses `3 + size` for unknown
  conditions (sovereign mode has no display connector info).
- **`0x4F` INIT_TMDS stride**: 9 → 5. Corrected to match nouveau.

### Added (toadStool cylinder — VBIOS interpreter `opcodes.rs`)
- **Volta-specific opcodes**: `0xAC` (stride 13), `0xB0` (stride 10),
  `0xB1` (stride 3), `0x9E` (stride 1 prefix). Not in upstream nouveau.
- **Consecutive `0xFF` end-of-script**: Erased ROM regions terminate scripts
  gracefully instead of desyncing.
- **Graceful desync recovery**: 100 unknown opcodes → clean script termination
  with warning, allowing pipeline to continue.

### Validated (Experiment 204)
- **Cold Titan V VBIOS execution**: 422 ops, 231 BAR0 writes including PLL
  programming on real GV100 hardware.
- **PMC cold state confirmed**: PMC_ENABLE=0x00000000 on VFIO-bound GPU.
- **PGRAPH status improved**: 0x00000000 after PGOB (engines responding after
  PLL init).

## Unreleased — Warm/Cold Boot Convergence (Exp 203, May 17, 2026)

### Added (toadStool cylinder — `sovereign_strategy.rs`)
- **`FalconWarmState` enum**: `Cold`, `WarmPreserved`, `WarmRunning`, `Inconsistent` —
  classifies falcon thermal state for warm/cold dispatch.
- **`detect_falcon_warm_state()`**: Default trait method reads FECS CPUCTL/MAILBOX0/PC.
  `NvKeplerStrategy` overrides to always return `Cold`.
- **`pfifo_config()`**: Default trait method selects `PfifoInitConfig` based on
  `FalconWarmState` (warm_fecs_alive / warm_handoff / default).

### Changed (toadStool cylinder — `sovereign_stages.rs`)
- **`falcon_boot()` signature**: `warm_detected: bool` replaced with
  `warm_state: FalconWarmState`. Dispatches on enum variants instead of
  inline BAR0 register reads.

### Added (toadStool cylinder — `pfifo.rs`)
- **`PfifoInitConfig::for_thermal_state(warm, fecs_preserved)`**: Unified config
  selection method replacing scattered if/else branches.

### Changed (toadStool cylinder — VBIOS interpreter `opcodes.rs`)
- **6 PLL opcodes activated**: 0x79 (INIT_PLL), 0x4B (INIT_PLL_INDIRECT),
  0x34 (INIT_RAM_RESTRICT_PLL), 0x4A (variant), 0x59 (INIT_PLL2),
  0x87 (INIT_RAM_RESTRICT_ZM_REG) — now perform actual BAR0 writes with
  pre-computed coefficient words from the VBIOS ROM.
- **4 register copy opcodes activated**: 0x88 (INIT_RAM_RESTRICT_ZM_REG_GROUP),
  0x8F (variant), 0x90 (INIT_COPY_ZM_REG), 0x5F (INIT_COPY_NV_REG) —
  previously stub-handled, now perform register reads/writes.

### Documentation (toadStool cylinder)
- **`NvGspBridge`** and **`GspBridge` trait**: Documented as frozen dependency —
  firmware blobs are pinned artifacts, upload mechanisms are hardware-defined,
  Rust code evolves glacially. Future bridges (AMD, NPU) follow the same pattern.

## Unreleased — Experiment Surface Rewire (Exp 202, May 17, 2026)

### Added (toadStool cylinder — `sovereign_strategy.rs`)
- **`ProbeIdentity`**: Vendor-neutral struct for device identity probing.
- **`probe_identity()`**: Default trait method on `SovereignStrategy` — delegates
  to `bar0_probe()` for NVIDIA, overrideable for AMD/NPU.
- **`verify_device()`**: Default trait method — delegates to existing `verify()`
  for NVIDIA, overrideable for vendor-specific health checks.
- **`pre_channel_init()`**: Default trait method — no-op for Kepler, runs
  CG sweep + PRI recovery + PGOB ungating for Volta+ (NvAcrStrategy).

### Changed (toadStool cylinder — `sovereign_stages.rs`)
- **`falcon_boot()`**: Now accepts `FalconBootStyle` parameter and dispatches
  on enum variant instead of internally re-deriving generation via
  `profile_for_sm()` / `is_kepler()`.
- **`NoFalcons` variant**: Immediate success path for hardware without falcon
  microcontrollers.

### Changed (toadStool cylinder — `sovereign_types.rs`)
- **`SovereignInitResult` fields renamed**: `chip_id` → `identity_chip`,
  `boot0` → `identity_raw`, `hbm2_writes` → `training_writes`. Serde aliases
  preserve backward compatibility with persisted JSON.
- **`HaltBefore` expanded**: `CgSweep` and `PgobUngate` variants added between
  `PmcEnable` and `MemoryTraining`, enabling observation of raw post-PMC
  state and post-CG-sweep state during experiments.

### Changed (toadStool cylinder — `sovereign_init.rs`)
- Pipeline stage 1 renamed from `bar0_probe` to `identity_probe`, delegates
  to `strategy.probe_identity()`.
- Verify stage delegates to `strategy.verify_device()`.
- New halt points wired for `CgSweep` and `PgobUngate`.

### Changed (toadStool server — `dispatch/mod.rs`)
- `sovereign_init_ember` calls `strategy.pre_channel_init()` before
  `sovereign_init`, running CG sweep on raw BAR0 before factory channel
  creation.

## Unreleased — Volta Cold Boot CG Sweep (Exp 201, May 17, 2026)

### Added (toadStool cylinder — `sovereign_stages.rs`)
- **`cg_sweep()`**: Disables ELCG/BLCG/SLCG across PTHERM, PMC CG slots,
  PRIV_RING, PFB, PCLOCK, per-FBPA (4), and per-LTC (6) domains. Writes
  `CG_DISABLE` (0x0) to each register. Returns `CgSweepResult` with change
  and fault counts.
- **`pri_bus_recover()`**: Probes all PRI domains via `PriBusMonitor`,
  acknowledges PRIV_RING faults, and re-probes. Clears stale backpressure
  after CG transition.
- **`pgob_ungating()`**: Delegates to `bridge.pgob_disable()` for PGRAPH
  GPC broadcast ungating. Previously only called from Kepler's falcon_boot.

### Changed (toadStool cylinder — `sovereign_init.rs`)
- **Pipeline stages 2b/2c/2d**: New `cg_sweep` → `pri_recovery` →
  `pgob_ungating` stages run for all non-NoAcr generations (Volta+) between
  `pmc_enable` and `memory_training`. Unblocks cold HBM2 training and
  falcon DMA boot by clearing `0xBADF` PRI faults from clock-gated domains.

### Changed (toadStool cylinder — `registers.rs`)
- **`cg` module**: Removed `#[expect(dead_code)]` — constants now actively
  used by `sovereign_stages::cg_sweep`.

### Architecture Note
The CG sweep, PRI recovery, and PGOB ungating were already implemented in
glowplug's warm path (`warm.rs::run_step_clock_gating`). This change
extracts the same register-level logic into `MappedBar`-only functions
(no GlowPlug dependency) and wires them into the sovereign cold pipeline.
This is the first step toward warm/cold convergence — both paths now share
the same CG ungating constants and PGOB sequence.

## Diesel Engine Power Safety (Exp 200, May 17, 2026)

### Added (toadStool cylinder — `generation.rs`)
- **`PowerSafetyProfile` struct**: Generation-aware PMC_ENABLE sequencing
  policy with `initial_pmc_mask`, `full_enable_after_devinit`, and
  `rollback_on_devinit_failure` fields.
- **`PowerSafetyProfile::PRE_FIRMWARE`**: Conservative mask (0xC000_2030) for
  Kepler/Maxwell — enables only PPCI + PBUS + PTIMER + PFIFO. Rolls back
  PMC_ENABLE on devinit failure.
- **`PowerSafetyProfile::FIRMWARE_MANAGED`**: Full ungating (0xFFFF_FFFF)
  for Pascal+ where firmware manages power rails.
- **`GenerationProfile.power_safety`**: New field on all 10 generation
  profiles, wired to the appropriate safety level.

### Changed (toadStool cylinder — `sovereign_stages.rs`)
- **`pmc_enable()`**: Now accepts `&PowerSafetyProfile` and writes only the
  profile's `initial_pmc_mask` instead of blanket 0xFFFF_FFFF. Returns
  `PmcEnableResult` for rollback tracking.
- **`pmc_enable_rollback()`**: New function — restores PMC_ENABLE to its
  pre-pipeline value when devinit fails on pre-firmware GPUs.
- **`pmc_enable_full()`**: New function — writes 0xFFFF_FFFF post-devinit
  for firmware-managed generations only.

### Changed (toadStool cylinder — `sovereign_init.rs`)
- **Pipeline restructured**: Generation profile now resolved before stage 2
  (was after stage 3). PMC_ENABLE is staged: conservative mask in stage 2,
  full ungating in new stage 3b (post-devinit, firmware-managed only).
- **Devinit failure rollback**: If memory training fails on a
  `rollback_on_devinit_failure` generation, PMC_ENABLE is restored to its
  pre-pipeline value before returning.

### Root Cause — K80 Fire (Exp 199 Post-Mortem)
Writing `0xFFFF_FFFF` to PMC_ENABLE on a cold Kepler GPU with uninitialised
GDDR5 instantly ungated all engine clock domains, causing inrush current
beyond the aged VRM's capacity. The new staged approach prevents this by
limiting initial PMC_ENABLE to essential buses and rolling back on failure.

## Diesel Engine Sovereign Boot (Exp 199, May 16, 2026)

### Added (toadStool cylinder — `lib.rs`)
- **`ComputeDevice::bar0()`**: Returns `Option<&MappedBar>` to expose cached
  BAR0 mapping from VFIO devices. Default `None`.
- **`ComputeDevice::dma_backend()`**: Returns `Option<&DmaBackend>` for ACR
  falcon boot. Default `None`.

### Added (toadStool cylinder — `compute_device.rs`)
- **`NvVfioComputeDevice::bar0()`**: Returns `&VfioDispatchState.bar0`.
- **`NvVfioComputeDevice::dma_backend()`**: Returns `&VfioDispatchState.dma_backend`.

### Added (toadStool server — `dispatch/mod.rs`)
- **`DispatchHandler::sovereign_init_ember()`**: Runs sovereign pipeline using
  diesel engine's cached `MappedBar` + `DmaBackend`. Dynamically selects
  `NvGspBridge` vs `StubGspBridge` based on firmware availability.

### Changed (toadStool server — `handler/mod.rs`)
- **`sovereign.init` routing**: When `bar0_source=ember`, routes to
  `DispatchHandler::sovereign_init_ember()` instead of stateless handler.

### Changed (toadStool cylinder — `nv_gsp_bridge.rs`)
- **`NvGspBridge::acr_boot()`**: Real implementation using `boot_falcon_hs`
  for GPCCS then FECS when DMA backend is provided. Replaces stub.
- **`NvGspBridge::supports_acr()`**: Returns `true` when firmware is available.

### Experiment 199 Results
- **Titan V**: bar0_probe/pmc_enable OK, memory_training FAILED (PGRAPH CG
  gated, PRAMIN PRI faults). FECS HS boot times out at pc=0x8 (FBIF PRI).
- **K80 x2**: bar0_probe OK (GK210 identified), PMC_ENABLE 0xc0002020→0xfc37b1ef,
  VBIOS interpreter ran 268 writes but PRAMIN still dead.
- **Architecture validated**: `bar0_source=ember` pipeline borrows BAR0/DMA
  from diesel engine. No EBUSY conflicts.

### Remaining Sovereign Boot Issues
- **Titan V cold**: PGRAPH CG ungating needed before falcon DMA boot.
  HBM2 controller inaccessible post-FLR.
- **K80 cold**: VBIOS script 1 hits unknown opcode 0x0a. GDDR5 training
  incomplete — PRAMIN inaccessible after 268 register writes.
- **coral-ember coexistence**: Both services cannot hold VFIO devices
  simultaneously. Needs lifecycle coordination or shared VFIO ownership.

## Post-BootPipeline Documentation + Cross-Team Handoff (May 16, 2026)

### Changed (documentation)
- **Test counts updated**: 591→606 (cylinder), experiment count 196→198 across
  README, EXPERIMENT_INDEX, experiments/README, whitePaper/baseCamp.
- **Science ladder**: Added Sovereign Init RPC (Exp 197) + Vendor-Agnostic
  BootPipeline (Exp 198) to README progression.
- **sovereign_gpu_compute.md**: Added BootPipeline section with trait signature,
  DeviceTopology vocabulary, VBIOS interpreter fix details, updated next steps.
- **nucleus_composition_evolution.md**: Updated test counts, added BootPipeline
  validation status.

### Added (handoffs)
- **`HOTSPRING_BOOT_PIPELINE_VBIOS_HANDOFF_MAY16C_2026.md`**: BootPipeline trait,
  VBIOS fixes, DeviceTopology, VegaInit stub — upstream asks for toadStool and
  coralReef teams.
- **`HOTSPRING_PRIMALS_SPRINGS_EVOLUTION_HANDOFF_MAY16D_2026.md`**: Cross-team
  handoff covering primal use/evolution review, NUCLEUS composition patterns,
  neuralAPI signal adoption, sovereign boot insights, atomic instantiation
  patterns, and upstream asks for all primal and spring teams.

## Sovereign Boot: Hardware-Agnostic BootPipeline + VBIOS Interpreter Fixes (Exp 198, May 16, 2026)

### Added (toadStool cylinder — `hardware.rs`)
- **`BootPipeline` trait**: Vendor-agnostic boot pipeline trait using `&dyn RegisterAccess`.
  Associated types `ProbeResult`/`InitResult` allow vendor-specific detail while the
  trait signature is universal: `probe → is_warm → devinit → engine_init → verify`.
- **`DeviceTopology` + `DeviceFunction`**: Replace NVIDIA-specific `DeviceInit`/`DieInfo`
  with vocabulary that works for AMD chiplets, Intel tiles, FPGAs. `single()`, `dual()`,
  `with_firmware()` builders.
- **`BootProbeInfo`, `BootInitInfo`, `DeviceBootResult`, `FunctionBootResult`**:
  Cross-vendor summary types bridging vendor-specific results to universal consumers.

### Added (toadStool cylinder — `init_kepler.rs`, `init_volta.rs`)
- **`BootPipeline` impl for `KeplerInit` + `VoltaInit`**: NVIDIA pipelines now implement
  both `InitPipeline` (NV-specific, `&MappedBar`) and `BootPipeline` (vendor-agnostic,
  `&dyn RegisterAccess`). Warm path fully functional; cold path returns `Unsupported`
  via `BootPipeline` (requires fork-isolated MMIO via `InitPipeline`).

### Added (toadStool cylinder — `amd_metal.rs`)
- **`VegaInit` BootPipeline stub**: AMD Vega 20 (MI50) `BootPipeline` implementation
  using GRBM_STATUS/SRBM_STATUS register map. Probe detects warm/cold, verify checks
  engine idle bits. Proves the trait works cross-vendor without AMD hardware.
  8 new tests with `FakeBar` mock.

### Fixed (toadStool cylinder — VBIOS interpreter)
- **Opcode `0x50` (`INIT_IO_RESTRICT_PROG`)**: Wrong format `4 + count*2` corrected to
  `11 + count*4` per nouveau `init_io_restrict_prog`. Root cause of K80 Script 1 going
  off-script and hitting "too many unknown opcodes" error.
- **Opcode `0x88` (`INIT_RAM_RESTRICT_ZM_REG_GROUP`)**: Added missing opcode for
  ram-restrict register group writes needed by GDDR5 memory training tables.
- **`ram_restrict_group_count()`**: Was reading from raw BIT M data offset `M+2`;
  corrected to dereference the M table pointer and read `snr` field from rammap table
  header at offset +4.
- **Opcode `0x70` (`INIT_EON`)**: Added end-of-nested-condition complement.

### Validated (Experiment 198)
- **Titan V (GV100, warm)**: `sovereign.init` re-confirmed: `compute_ready=true`,
  `all_ok=true`, 6 stages (3 ok + 3 skipped), 101ms total. PTIMER alive, VRAM ok,
  FECS warm-preserved.
- **toadStool cylinder**: 591 → 606 tests (15 new: 7 hardware, 8 AMD stub).
- **VBIOS interpreter**: K80 Script 1 opcode stream now parses correctly through
  INIT_IO_RESTRICT_PROG blocks. K80 bound to vfio-pci (BARs unassigned) — hardware
  validation pending proper VFIO device open.

## Sovereign Init RPC — Warm/Cold Cross-Hardware (Exp 197, May 16, 2026)

### Added (toadStool server — `sovereign.rs`)
- **`sovereign.init` JSON-RPC method**: First direct diesel engine invocation over IPC.
  Opens BAR0 via sysfs, runs the staged `sovereign_init` pipeline, returns per-stage
  results with timing. Params: `bdf` (required), `halt_before`, `skip_gr_init`,
  `golden_state_path`, `vbios_rom_path`, `sm_version`, `fbpa_count`.

### Added (toadStool cylinder — `mapped_bar.rs`)
- **`MappedBar::from_sysfs_rw(bdf, size)`**: Opens BAR0 via sysfs `resource0` with
  read-write mmap. Enables sovereign init without a full VFIO device open (iommufd FDs
  not needed for BAR0-only stages).

### Validated (Experiment 197)
- **Titan V (GV100, warm)**: BAR0 probe OK (12ms), PMC enable OK (75ms),
  memory training skipped (warm detected), falcon boot halted at StubGspBridge.
  Pipeline total: 88ms. Stages 1-3 proven sovereign.
- **K80 GPU0 + GPU1 (GK210, cold VFIO)**: BAR0 probe OK (12ms), PMC enable OK (75ms),
  memory training failed ("PRAMIN dead" — GDDR5 DEVINIT replay needed). 206-208ms total.
- **Next steps**: K80 VBIOS ROM extraction + DEVINIT replay. Titan V: real GspBridge
  (coralReef IPC or warm-handoff FECS state).

## Unreleased — Documentation Evolution + Upstream Handoff (May 16, 2026)

### Changed (documentation normalization)
- **Test/binary/suite counts**: All living docs updated 592→595 (default),
  64→65 (validation suites), 166→167 (binaries).
- **`hotspring_primal` → `hotspring_unibin`**: Living docs normalized.
  Historical entries in PRIMAL_GAPS.md and CHANGELOG.md kept as fossil record.
- **experiments/README.md**: Experiments 192–196 added to Active table.
- **wateringHole archival**: 7 May 12 handoffs moved to `archive/`.
  Titan V DMATRF May 7 status corrected to `upstream`.
- **scripts/README.md**: Archived script paths corrected `lab/` → `archive/`.
- **PRIMAL_GAPS.md**: Stale handoff filename and test count fixed.
- **EXPERIMENT_INDEX.md**: Stray `||` typo on Exp 194 corrected.
- **notebook**: `01-composition-validation.ipynb` counts and deploy node updated.

### Added
- **Upstream handoff**: `HOTSPRING_DOC_EVOLUTION_UPSTREAM_HANDOFF_MAY16_2026.md`
  — composition patterns, signal adoption summary, deep debt status, upstream
  asks for primalSpring + sibling springs.

## Unreleased — Wave 17 Signal Adoption + Deep Debt Refactoring (May 16, 2026)

### Added (Neural API signals)
- **`primal.announce`** registration in `niche.rs` — single atomic call replaces
  the legacy `lifecycle.register` + N × `capability.register` + `method.register`
  pattern. Automatic fallback to legacy multi-call for older biomeOS.
- **`dispatch_node_compute()`** in `compute_dispatch.rs` — dispatches GPU workloads
  via the `node.compute` signal. biomeOS decomposes compile → submit → execute
  through the graph. Falls back to `compile_and_submit()` for older biomeOS.
- **`publish_result()`** in `compute_dispatch.rs` — publishes signed results via
  `tower.publish` signal (sign → announce → audit). Falls back to direct
  `crypto.sign_ed25519` + `discovery.announce` for older biomeOS.
- **Signal tier annotations** in `capability_registry.toml` — declares `node.compute`
  and `tower.publish` as adopted, `nest.store` and `nest.commit` as candidates.

### Refactored (deep debt — large file evolution)
- **`niche.rs` (932L) → `niche/mod.rs` (516L) + `niche/tables.rs` (394L)**:
  Static capability tables, dependency declarations, semantic mappings, and cost
  estimates extracted to `tables.rs`. Runtime logic (socket resolution, registration,
  standalone mode) remains in `mod.rs`. Registration logic is now visible without
  scrolling past 400 lines of data tables.
- **`compute_dispatch.rs` (926L) → `compute_dispatch/mod.rs` (592L) + `compute_dispatch/fused.rs` (335L)**:
  `FusedPipeline` and its 5 types (`FusedOp`, `FusedOpSubmitOutcome`, `FusedSubmitReport`,
  `FusedResult`, `FusedOpResult`) extracted to `fused.rs` with their own tests. Dispatch
  validation and signal APIs remain in `mod.rs`.

### Deep Debt Audit Results
- **Zero TODO/FIXME/HACK** markers in codebase
- **10 `unsafe` sites** — all necessary (BAR0 MMIO mmap/volatile in `low_level/bar0.rs` + 1 CUDA FFI)
- **Zero mock leakage** into production code (`NpuSimulator` is intentional)
- **19 files >800L** — 2 refactored this sprint, remainder are experiment binaries (biomeGate)
- **14 external deps** — all pure Rust except `cudarc` (CUDA FFI) and `wgpu` (GPU drivers)

### Metrics
- 595 lib tests pass, zero clippy warnings, zero format drift
- niche.rs: 932 → 516 + 394 (table extraction, not just splitting)
- compute_dispatch.rs: 926 → 592 + 335 (FusedPipeline extraction)

## Diesel Engine Capability Abstraction (May 16, 2026)

### Changed (toadStool ember — `plx_keepalive.rs`)
- **`PlxKeepalive` → `PcieBridgeKeepalive`**: Generalized naming. PLX discovery retained
  as a priority hint, not the identity of the subsystem. `PlxKeepalive` preserved as a
  type alias for backward compatibility.
- **`detect_pcie_bridges()`**: Returns all upstream bridge BDFs with PLX bridges first.
  `detect_plx_bridge()` is now a thin wrapper.
- **`PLX_VENDOR_ID`**: Consolidated as a shared `pub const` — server no longer has its own copy.

### Changed (toadStool glowplug — `plx.rs`)
- **`PlxGuardian` → `BridgeGuardian`**: Generalized to protect any PCIe-bridged device.
  `PlxGuardian` preserved as type alias. `scan_and_protect()` now uses
  `detect_pcie_bridges()` with PLX hint logging.

### Added (toadStool cylinder — `gsp_bridge.rs`)
- **`GspBridge` capability queries**: `supports_acr()`, `supports_pgob()`, `supports_pmu()`,
  `supports_gr_init()` — all default to `false`. Enables callers to introspect bridge
  capabilities instead of matching on `BootStrategy` externally.
- **`GspBridge::pmu_boot()`**: Default method for PMU falcon bootstrap (returns `Unsupported`).

### Added (toadStool cylinder — `sovereign_stages.rs`)
- **`MemoryTrainingStrategy`**: Enum dispatch keyed by `MemoryType`. Maps GDDR5 → DEVINIT,
  HBM2 → typestate controller, GDDR6/GDDR6X/GDDR7/HBM3 → explicit `Unsupported`.
- **`dispatch_memory_training()`**: Centralizes warm-detection + training execution. The
  100+ lines of if/else in `sovereign_init` collapsed to a single `match`.

### Changed (toadStool cylinder — `sovereign_init.rs`)
- **`engine_ungate()`**: Generalized from Kepler-only `kepler_pgraph_ungate` to support
  arbitrary engines. Takes `engine_name` and optional `status_reg` for post-replay
  validation. Stage names are now `engine_ungate:PGRAPH`, `engine_ungate:CE`, etc.
- **`SovereignInitOptions::engine_init_sequences`**: Vec of (name, sequence, status_reg)
  tuples for per-engine ungating. Legacy `kepler_gr_init` preserved as fallback.

### Added (toadStool cylinder — `pmu_init.rs`)
- **`PmuBootstrap::for_chip(ChipFamily)`**: Parametric constructor — makes PMU bootstrap
  available beyond Kepler.

### Added (toadStool glowplug — `warm_init.rs`)
- **`DriverLabExecutor`**: Callback-driven executor for `DriverLabPlan`. Orchestrates
  power cycle → swap → settle → capture → persist → pairwise diff. Composable with
  any swap mechanism (bare-metal, VM, manual).
- **`LabExecutionResult`**, **`TrialExecutionResult`**, **`DiffSummary`**: Structured
  result types for lab execution reporting.

### Validated
- **6,989 tests pass**, 0 failures, 0 new warnings
- Deployed to `toadstool-ember.service` — PCIe bridge keepalive confirmed:
  3 PLX bridges discovered, 2 K80 GPUs protected, 8 hierarchies pinned
- All 3 GPUs alive: K80 (D0, vfio-pci), Titan V (D0, vfio-pci), RTX 5060 (nvidia)

## PLX Keepalive Boot-Catch + Event-Driven Evolution (May 16, 2026)

### Fixed (toadStool server — `pcie_keepalive.rs`)
- **PCI class code extraction bug**: `(class >> 8) & 0xFFFFFF` produced 24-bit values
  compared against 16-bit constants (`0x0604`, `0x0300`, `0x0302`) — bridge and GPU
  class checks **never matched**. Fixed to `(class >> 16) & 0xFFFF` via new
  `pci_base_subclass()` helper with named constants (`PCI_CLASS_BRIDGE_PCI`,
  `PCI_CLASS_VGA`, `PCI_CLASS_3D`).
- **PLX bridge discovery at boot**: Class scan now correctly discovers PLX PEX 8747
  bridges (vendor `0x10b5`, class `0x0604`). Three-phase discovery: class scan →
  GPU ancestry walk (handles dead config space) → retry with delay (3 attempts, 1s each).
- **`pci0000:40` root complex inclusion**: Ancestry walk now uses `is_pci_bdf()` (checks
  for both `:` and `.`) to reject PCI domain roots.

### Added (toadStool ember — `plx_keepalive.rs`)
- **`ActivityTracker`**: Shared `Arc<AtomicU64>` for PCIe activity-aware backpressure.
  Keepalive skips synthetic heartbeats when real PCIe traffic was recent. Uses
  `epoch_ms()` from `observation.rs` instead of inline `SystemTime` boilerplate.
- **`is_pci_bdf(name)`**: Shared BDF format validator — rejects PCI domain roots
  like `pci0000:40` that contain a colon but no dot.
- **`PlxKeepalive::with_activity_tracker()`**: Builder method to attach an activity
  tracker for backpressure.

### Changed
- **`tokio::time::sleep` → `tokio::time::interval`**: Both server `pcie_keepalive` and
  ember `PlxKeepalive` now use `interval` with `MissedTickBehavior::Skip`. First
  heartbeat fires immediately at t=0 (no initial delay).
- **Server activity tracking**: Replaced static `LAST_PCIE_ACTIVITY_MS` + `record_pcie_activity()`
  with ember's `ActivityTracker` via `OnceLock<ActivityTracker>`. Single implementation,
  no duplicated timestamp logic.
- **Dead-bridge recovery**: Ancestry walk adds parent bridges with dead config space (`0xFFFF`)
  as keepalive targets and pins their power — handles the case where the PLX fabric is
  already in D3cold when the service starts.

### Metrics
- 17 new tests across `pcie_keepalive.rs` and `plx_keepalive.rs` — all pass
- Full workspace: `cargo check` clean, `cargo test` 0 failures
- PLX keepalive **validated at boot** — 3 PLX bridges discovered, 2 K80 GPUs
  downstream, 8 hierarchy nodes pinned, first heartbeat at t=0

## Unreleased — Diesel Engine Driver Sketch + PRI Refactor (May 16, 2026)

### Added (toadStool cylinder)
- **`nv::pri` module**: Single source of truth for PRI fault detection (`is_pri_fault`,
  `is_error_or_zero`, `domain_for_offset`). Eliminates 4 duplicate implementations
  across `gr_init`, `driver_probe`, `pmu_init`, `warm_capture`, and `sovereign_init`.
- **`GrInitSequence::apply(bar0)`**: Replays captured init sequence onto hardware
  via BAR0 MMIO writes. Handles read-modify-write for masked registers.
- **`GrInitSequence::validate(bar0)`**: Reads back registers and returns mismatches
  against expected values for post-replay verification.
- **`GrInitSequence`**: Ordered register write list built from BAR0 cold/warm diffs.
  Serialize/deserialize via JSON for cross-session capture and replay. Domain
  filtering, merge, and summary methods.
- **`WarmStateCapture`**: Automated cold/warm snapshot pipeline — captures two
  `Bar0Snapshot`s, computes `Bar0Diff`, derives `GrInitSequence`. Bridges
  glowplug orchestration with cylinder hardware capture.
- **`DriverProbe` + `TrialResult`**: Multi-driver comparison tool. `FalconState`
  enum (NotStarted/Halted/Running/HsLocked/PriGated) probes falcons at arbitrary
  BAR0 bases. `DriverProbe` tracks trials across drivers with analysis methods
  (`best_by_engines`, `pgraph_alive_trials`, `fecs_uploadable_trials`).
- **`PmuBootstrap`**: Kepler PMU falcon bootstrap — reset, IMEM/DMEM upload via
  PIO, start with mailbox handshake, PFIFO writability test. `PmuSnapshot`
  captures PMU register state with `falcon_state()` bridge to shared `FalconState`.
- **Kepler PGRAPH ungating stage**: `sovereign_init.rs` Stage 3b replays
  `GrInitSequence` to ungate PGRAPH before falcon boot on NoAcr GPUs. Now
  delegates to `GrInitSequence::apply()` instead of inline write logic.

### Changed
- **`ChipFamily::from_sm`** now delegates to `profile_for_sm()` — eliminates
  SM→family range drift between `ChipFamily` and `GenerationProfile`.
- **`kepler_pgraph_ungate`** refactored from 35-line inline write loop to 10-line
  delegation to `GrInitSequence::apply()` + shared `is_pri_fault()`.
- **`PmuSnapshot` gains `falcon_state()`** bridge method — reuses `FalconState`
  from `driver_probe` instead of independent boolean `is_running`.

### Metrics
- 40 new tests across `nv::pri`, `nv::gr_init`, `nv::driver_probe`, `nv::pmu_init`,
  `vfio::warm_capture` — all pass
- Full workspace: 585+ tests pass, zero lint errors, zero new warnings
- Zero code duplication for PRI fault detection (was 4 copies)

## Unreleased — Upstream Absorption + Deep Debt Sprint (May 14, 2026)

### Fixed
- **Clippy zero warnings restored** across `--all-targets --features barracuda-local`:
  `div_ceil`, `needless_borrow`, `map_unwrap_or`, `unnecessary_ne`, `unnested_or_patterns`,
  `redundant_closure`, `needless_range_loop`, `unnecessary_raw_string_hashes`,
  `variables_in_format_string`, `multiplication_by_neg_one`, `unused_import`.
- **Test module lint expectations** updated: 5 `#[cfg(test)]` modules gained proper
  `#![expect(clippy::expect_used)]` / `#![expect(clippy::unwrap_used)]`.
  3 unfulfilled expectations removed (`hfb/tests.rs`, `hfb_deformed/potentials.rs`).
- **Integration test `#[allow]` → `#[expect]`**: 4 test crates migrated to Rust 2024 idiom.
- **`validate_streaming_pipeline.rs`**: `needless_pass_by_ref_mut` expectation restored,
  unused `unwrap_used` expectation in `integration_prescreen` removed.

### Changed
- **plasmidBin composition aligned with atomic model:** `[niches.hotspring]` in
  `manifest.toml` and `ports.env` now include `skunkbat` per Tower = bearDog + songBird
  + skunkBat definition. `COMP_TOWER` also updated.

### Metrics
- 595/595 lib tests pass (default features)
- 65 validation suites in 3 tiers (35 smoke / 7 nucleus / 23 silicon)
- 0 clippy warnings (`--all-targets --features barracuda-local`)
- 0 unfulfilled lint expectations

## Unreleased — plasmidBin Local Debt Resolution + Full Deployment (May 14, 2026)

### Added
- **Release cascade in `fetch.sh`:** plasmidBin cascades through 5 recent releases when
  a binary is missing from `latest`, solving the incremental-release ecoBin harvest lag.
- **Generalized `upgrade-primal.sh`:** Unified upgrade script replacing `upgrade-toadstool.sh`.
  Supports `--all`, `--trio`, `--status`, `--check`, `--force` with automatic rollback.
- **User-mode systemd services:** `barracuda-user.service` and `coralreef-user.service`.
- **Full NUCLEUS deployment:** 13/13 primals deployed to `/usr/local/bin/` from plasmidBin ecoBins.

### Fixed
- **`doctor.sh` symlink detection:** `file` → `file -L`, `du -h` → `du -hL` to correctly
  identify `static-pie` ecoBins behind backward-compat symlinks (was reporting DYNAMIC/0).

### Metrics
- 595/595 lib tests pass (default features)
- 65 validation suites in 3 tiers (35 smoke / 7 nucleus / 23 silicon)
- 0 clippy warnings
- 13/13 NUCLEUS primals deployed, 3/3 compute trio IPC live

---

## Unreleased — Local Debt Resolution + Composition Evolution (May 14, 2026)

### Added
- **Compile-then-dispatch pipeline:** `compile_and_submit()` in `compute_dispatch.rs` chains
  coralReef `shader.compile.wgsl` → toadStool `compute.dispatch.submit` with compiled binary.
  `submit_binary()` for pre-compiled payloads.
- **Circuit-breaker discovery:** `PrimalEndpoint` tracks `fail_count`/`dead_since`.
  `NucleusContext` gains `record_failure()`/`record_success()`/`maybe_reprobe()`/`refresh()`.
  `call_tracked()` applies circuit-breaker logic (3 failures = mark dead, 30s cooldown).
- **`parse_jsonrpc_response()` helper:** Centralized JSON-RPC envelope parsing with typed errors.
- **`FusedSubmitReport`/`FusedOpSubmitOutcome`:** Typed error handling for batched submissions.
- **TOML-loaded primal aliases:** `[primal_aliases]` in `capability_registry.toml` loaded at runtime.
- **Tiered validation:** `validate_all --tier smoke|nucleus|silicon` (65 suites: 35/7/23).

### Changed
- `fleet_toadstool.rs` `submit()`/`dispatch()` deprecated → use `compute_dispatch.rs`.
- `glowplug_client.rs` docs clarify device-management-only scope.
- `validate_compute_trio_pipeline` uses `compile_and_submit()` for yukawa/plaquette.
- Experiment 190 archived (coral-ember era); 191 is active toadStool-era journal.

### Metrics
- **Tests:** 595 (default) / 1,041 (barracuda-local)
- **Clippy:** zero warnings
- **TODO/FIXME/HACK:** zero
- **Validation suites:** 65 (3 tiers: smoke/nucleus/silicon)

## Unreleased — Deep Debt Resolution + Evolution Sprint (May 13, 2026)

### Changed
- **coralReef socket discovery evolved:** `fleet_client::ember_socket_candidates(bdf)`
  and `fleet_client::glowplug_socket_path()` added with env-var discovery
  (`TOADSTOOL_GLOWPLUG_SOCKET`, `TOADSTOOL_RUN_DIR` fallback chain).
  8 experiment binaries migrated from hardcoded `/run/coralreef/` paths.
- **`gpu_flow.rs`** buffer labels `*_placeholder` → `*_unused` (accurate naming).
- **`silicon_qcd/flow.rs`** removed `_uni: ()` placeholder parameter +
  updated caller in `runner.rs`.
- **`collapsible_str_replace`** fix in `ember_socket_candidates`.

### Metrics
- **Tests:** 592 (default) / 1,041 (barracuda-local)
- **Clippy:** zero warnings (both feature sets)
- **TODO/FIXME/HACK:** zero
- **Production mocks:** zero
- **Library unsafe:** zero (`#![forbid(unsafe_code)]`)
- **C deps (default):** zero

