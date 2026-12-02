# CHANGELOG — page 1 of 3

# Changelog

All notable changes to hotSpring.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

This file covers the spring as a whole. For crate-level details see
`barracuda/CHANGELOG.md`.

## AMD Full Silicon Activation + arXiv Analysis — Wave 157k (August 16-17, 2026)

### Added
- **Dark silicon exploration binaries:** `bench_rop_force_ab`, `bench_voronoi_coarsening`,
  `bench_tessellation_poc` — benchmarks for ROPs, rasterizer+depth buffer, mesh shaders.
- **Video archival module:** `src/lattice/gpu_hmc/video_archival.rs` — NVENC/VAAPI
  hardware encoder integration for zero-ALU config archival.
- **arXiv analysis report:** `analysis_report_wave157k.md` — 45 production configs,
  9 grid points, jackknife statistics, literature comparison.
- **Cross-GPU campaign support:** `BARRACUDA_GPU_ADAPTER` + `CAMPAIGN_BETAS` env vars
  for dual-GPU production runs.
- **Streaming encoder:** NodeAtomicQcd activates streaming (2.83× speedup on NVIDIA).
- **FP64 throughput probing:** NodeAtomicQcd probes and reports FP64 rate at init.
- **Sovereign compile Level 5:** coralReef SPIR-V emission validation in `validate_sovereign_compile`.

### Fixed
- **32⁴ campaign stability:** Node-Atomic path replaces broken GPU PRNG pipeline.
- **Hot start:** seed RNG before generating random links; ε=3.0 for proper thermalization.
- **Campaign gossip:** `campaign_complete` emits actual wall_clock_hours.

### Changed
- **GPU HMC fossilized:** Old `gpu_hmc/` Concurrent path archived; production uses
  Node-Atomic upstream path.
- **Campaign receipts:** Moved stray JSON from barracuda root to `data/campaign_receipts/`.
- **abg.md fossilized:** Original ABG document moved to `fossilRecord/`.

### Metrics
- 45 SU(3) production configs banked (3 volumes × 3 betas × 5 seeds)
- 7/8 GPU silicon unit classes activated (ROPs, RT, rasterizer, depth, video, mesh, FP64)
- Cross-GPU agreement: 0.19% at β=6.20 32⁴
- cargo clean: 12.2 GB reclaimed

---

## Deep Debt Sprint + Modernization — Wave 155n (August 1, 2026)

### Changed
- **`serve.rs` refactored:** Monolithic 944-line file split into `serve/` module
  directory: `mod.rs` (310L, public types + server), `dispatch.rs` (434L, routing),
  `transport.rs` (181L, UDS/TCP/riboCipher), `params.rs` (56L, JSON parsing helpers).
- **`cazyme-fel` refactored:** Monolithic 1303-line `lib.rs` split into 12
  domain-focused modules, all under 800 lines. Edition upgraded to 2024,
  `rust-version = "1.87"`.
- **Error types migrated to `thiserror`:** 8 error types across `error.rs`,
  `squirrel_client.rs`, `ttm.rs`, `base64_encode.rs`, `compchem/topology/gromacs.rs`,
  `bench/compute_backend.rs`, `low_level/bar0.rs` — manual `Display`/`From` impls
  replaced with `#[derive(thiserror::Error)]`.
- **`.expect()` violations fixed:** 6 GPU readback `.expect()` calls in
  `resident_cg.rs` and `resident_cg_brain.rs` replaced with `Result` propagation.
- **`gpu_dot_re` evolved:** Returns `Result<f64, HotSpringError>` instead of
  `f64::NAN` sentinel on failure.
- **`naga` made optional:** Shader introspection dependency gated behind `naga`
  feature flag, reducing default build footprint.

### Added
- **`thiserror` dependency** (v2).
- **SPMV CPU fallback:** Dense matrix-vector product implemented in
  `compute_dispatch/mod.rs` (was placeholder stub).
- **BCS density pass:** `run_bcs_density_pass` in `physics/hfb_gpu_types.rs`
  implemented with GPU dispatch for BCS v² and density reconstruction.
- **Hardcoded path constants:** `FALLBACK_RUN_DIR` and `FALLBACK_HOSTNAME_PATH`
  centralized in `niche/mod.rs` with environment variable overrides.

### Removed
- **`rhmc_shifted_cg.rs`:** Entire deprecated legacy RHMC module removed.
- **`mapped_bytes_to_f32`:** Dead code in `gpu/buffers.rs` removed.
- **`primal-proof` feature:** Unused feature flag cleaned from `Cargo.toml`.

### Fixed
- Test count: 627 lib tests (unchanged from Wave 111).
- 0 clippy warnings on lib code.
- No files exceed 800 lines.

## riboCipher Transport Signal Convergence — Wave 111 (June 13, 2026)

### Added
- **riboCipher server-side detection:** `serve.rs` accept loop now reads the first byte
  before routing. `0xEC 0x01` → direct NDJSON route. Legacy `{`/`[` → fallback with WARN.
  Unsupported protocol types are rejected.
- **riboCipher client-side signal:** All IPC client paths (`primal_bridge.rs`,
  `fleet_ember.rs`, `toadstool_report.rs`) prepend `[0xEC, 0x01]` before JSON payload.
- **2 new riboCipher tests:** `ribocipher_clear_signal_routes_ndjson`,
  `ribocipher_legacy_json_still_works`.
- **PrefixedStream adapter:** Zero-copy stream wrapper that re-injects the consumed first
  byte for legacy connections without buffering the entire stream.

### Changed
- `handle_connection_generic` now peeks 1 byte and routes via riboCipher signal envelope
  before falling through to NDJSON.
- Test count: 627 lib tests (was 625).

## guideStone Convergence + Deep Debt Resolution — Waves 106–110 (June 11, 2026)

### Added
- **guideStone HEALTH-01 compliance:** Bare `"health"` method alias added to JSON-RPC
  handler. All health endpoints return `{status, primal, version, uptime_s}`.
- **TCP fallback server:** `PRIMAL_BIND_MODE=tcp_only` startup contract implemented in
  `serve.rs` — TCP listener on `HOTSPRING_PORT` (default 9800) when UDS unavailable.
- **6 new guideStone compliance tests:** `health_bare_alias_returns_guidestone_schema`,
  `health_check_returns_guidestone_schema`, `health_liveness_returns_guidestone_schema`,
  `health_readiness_returns_uptime`, `health_with_primal_prefix_normalizes`,
  `capabilities_list_succeeds`.
- **`"health"` capability** added to `capability_registry.toml` and `niche/tables.rs`.
- **Integration test gates:** 6 integration tests gated with
  `required-features = ["barracuda-local"]` in Cargo.toml.
- **AAR:** `AAR_STRANDGATE_WAVE110_GUIDESTONE_CONVERGENCE_JUN11_2026.md` documenting
  Waves 106–110 shipped items.

### Fixed
- **22 bin target crate alias conflicts:** `use hotspring_barracuda as barracuda`
  shadowed the `barracuda` primal dependency — resolved by removing alias.
- **GlowplugClient API mismatches:** `experiment_start`/`experiment_end` → single
  `experiment_lifecycle` call; `device_swap` 3-arg → 2-arg.
- **21 clippy pedantic warnings:** `needless_range_loop`, `manual_let_else`,
  `map_unwrap_or`, float comparison in while loops, `manual_memcpy`,
  `case_sensitive_extension`.
- **DH-1 `/tmp` hardcode elimination:** `main.rs` and `exp234_sovereign_warm_handoff.rs`
  now use `BIOMEOS_SOCKET_DIR` 3-tier resolution instead of hardcoded `/tmp` paths.
- **Lib warnings:** Removed unused imports, `#[allow(dead_code)]` for WIP GPU scaffolding.
- **Type inference errors:** `E0282` in `integration_physics.rs` resolved with explicit
  `_f64` suffixes and `&f64` type annotations.
- **Niche semantic naming test:** Updated to allow guideStone-mandated bare aliases.
- **Stale relative paths:** `barracuda/README.md` primal paths updated from
  `../../barraCuda/` to `../../../primals/barraCuda/`.

### Changed
- **Test count:** 625 lib tests (up from 619). 0 clippy. 0 errors.
- **PRIMAL_GAPS.md:** 4 GAPs promoted to RESOLVED (108, 109, 111, 120).
- **Connection handling:** `handle_connection` / `write_response` generalized over
  `Read + Write` trait bounds for UDS + TCP transport.

## Sovereign Pipeline Validation + First VFIO Dispatch — S284 (June 1, 2026)

### Added
- **Post-primordial QCD evolution (8 phases):** Rewired 46 lattice shader `include_str!`
  to barraCuda canonical sources. Absorbed 40 physics+MD WGSL shaders into barraCuda
  upstream. Collapsed hotSpring GPU runtime → barraCuda device API delegation. Built
  WGSL preamble merge pipeline for 51 QCD shaders. Built `LatticeDispatchAdapter` for
  QCD bind groups → toadStool wire format. Deprecated `low_level/` → toadStool RPCs.
  Built `TrioGpuBackend` (gpu_hmc through primal compute trio). Created systemd units
  (`hotspring.service`, `ecoprimals-node.target`) and `validate_node_atomic` binary.
- **Sovereign compute validation on hardware:** Lockup defense matrix 11/11. Compute
  trio pipeline 16/19 (Yukawa + Wilson plaquette E2E). Compute dispatch FULL PASS with
  BLAKE3 witness. Silicon capabilities 9/12 on RTX 5060 Blackwell. MMIO probes on both
  Titan Vs alive (23 engines, PTIMER ticking).
- **First sovereign VFIO shader dispatch:** coralReef WGSL → SPIR-V (sm_70) compilation
  + toadStool local_cylinder bare-metal execution on both Titan V GPUs. No vendor runtime.
  Pipeline: compile ~120ms, dispatch ~1-4s. Readback gap identified (GAP-HS-118).
- **Safe warm_handoff caller (`exp234_sovereign_warm_handoff`):** File-lock mutex,
  NMI watchdog preflight, MMIO liveness probe, PCI config health check, stale module
  detection. Prevents the double-RPC race that caused Run #6 kernel deadlock.
- **NMI watchdog hardening:** `nmi_watchdog=1`, `softlockup_panic=1`,
  `hardlockup_panic=1` — persistent via `/etc/sysctl.d/99-hotspring-watchdog.conf`.
- **Pipeline intelligence handbacks:** GAP-HS-118 through GAP-HS-122 filed.
  5 toadStool, 3 coralReef, 2 barraCuda, 2 songbird gaps documented with severity,
  evidence, and fix recommendations.
- **wateringHole handoffs:**
  - `HOTSPRING_SOVEREIGN_COMPUTE_TRIO_VALIDATED_JUN01_2026.md`
  - `HOTSPRING_PIPELINE_INTELLIGENCE_JUN01_2026.md`
  - `HOTSPRING_NUCLEUS_DEPLOYMENT_LESSONS_JUN01_2026.md`

### Fixed
- `complex_f64.rs`: restored minimal `Complex64` fallback for non-`barracuda-local`
  builds — the Phase 1 absorption removed the local definition, breaking IPC-only bins.
- `md/shaders.rs`: added `cfg(feature)` gates with `include_str!` fallbacks for 15 MD
  shader constants — Phase 2 absorption broke the default (non-barracuda-local) build.
- `compute_dispatch/mod.rs`: fixed `binary_b64` extraction to handle coralReef's
  byte-array response format (was expecting string, got `[u8]` array); added inline
  base64 encoder.

### Changed
- `README.md`: fixed directory tree (191-234), deduped Quick Start, added sovereign
  compute trio validation results to footer.
- `.gitignore`: updated fossil script paths to `scripts/fossils/`, livepatch paths to
  `scripts/archive/`.
- `EVOLUTION_READINESS.md`: refreshed stale banner with current metrics.
- `specs/SOVEREIGN_VALIDATION_MATRIX.md`: corrected RPC count (87 → 27).
- `specs/README.md`: corrected license to AGPL-3.0-or-later.
- `docs/PRIMAL_GAPS.md`: updated audit date to June 1, 2026.

## Catalyst Minimal NOP + Sprint 1+2 Evolution — Exp 234 (May 30 – June 1, 2026)

### Added
- **Experiment 234**: Catalyst Minimal NOP — `nvidia_catalyst_minimal_nop` patch set
  (21 targets) to restore RM cap infrastructure blocked by the catalyst_handoff
  NOP set. Adds `Ret0AtEntry` patch strategy for functions returning `int` where
  0 = success. FECS ACR catalyst dispatch path exercised through full DEVINIT
  (23 engines, firmware captured).
- **Sprint 1+2 evolution (26 workstreams):** lint migrations (`#[expect]` over
  `#[allow]`), SPDX alignment across `.rs`/`.wgsl`, LOC refactoring (files
  under 1000L), tolerance centralization in `barracuda/src/tolerances/`, serve
  port configuration, capability-based discovery hardening, and
  `OffsetValidator` safe BAR0 access pattern in `low_level/bar0.rs`.

### Fixed
- **`cleanup_module` NOP regression** — RetAtEntry on `cleanup_module` left the PCI
  driver registered after module free; `driver_override` writes hung in D-state
  waiting on `device_lock`. Reverted: let `nvidia_exit_module` unregister the
  PCI driver.
- **`nv_close_device` usage_count leak** — RetAtEntry prevented `usage_count`
  decrement when `rm_trigger` closed `/dev/nvidia0`; `nv_pci_remove` busy-waited
  331s for `usage_count == 0`. Un-NOP'd `nv_close_device` (dangerous teardown
  calls remain separately NOP'd).
- **Fire-and-poll `device_lock` race** — `sysfs_unbind_fire_and_poll` detected
  driver symlink removal before `nv_pci_remove` completed; parent wrote
  `driver_override` while child still held `device_lock`. Fixed: poll `waitpid`
  on child after symlink clears.

### Changed
- GPU sovereignty work **PAUSED** at Exp 234 — teardown/rebind path still
  locks system despite three sequential bug fixes. Run #6 pending clean reboot.
- Patch count trajectory: catalyst_handoff 20 → minimal_nop 21 targets
  (cap subsystem partially restored, procfs collisions stubbed with Ret0AtEntry).

## Hybrid RM Dispatch + Science Pipeline Hardening — Exp 233 (May 29–30, 2026)

### Added
- **Experiment 233**: Hybrid RM Dispatch — retry RM compute channel creation
  (`--channel` mode) under diesel engine crash protections (Exp 232 defense
  matrix). Characterized `device_alloc` status=0x22 (NV_ERR_OBJECT_NOT_FOUND)
  root cause: catalyst NOP set blocks RM GPU manager device registration.
- **Nuclear EOS L2 hetero pipeline** — RBF surrogate (GPU cdist shader) +
  Nelder-Mead optimization in `nuclear_eos_l2_hetero.rs`; three-tier
  pre-screening cascade before expensive HFB evaluation.
- **Production dynamical campaign extensions** — expanded mixed-precision
  dynamical HMC scan orchestration in the production pipeline.
- **Brain persistence refinements** — Sarkas harness brain save/load paths
  tightened for concurrent pipeline runs.

### Fixed
- **Validation harness hardening** — `ValidationHarness` exit-code semantics,
  provenance printing, and skip-aware composition checks consolidated across
  validation binaries.

### Changed
- Exp 233 Run #1: Tier 2 WarmCompute confirmed (PMC_ENABLE 23 engines,
  catalyst capture 63,310 registers) but RM channel not established
  (`channel_id: null`, `steps_completed: 3/18`). Diesel protections validated:
  kernel sentinel caught A6 oops, watchdog detected zombie (B2), no system loss.

## Crash Vector Reprofile + Diesel Engine Defense Matrix — Exp 232 (May 28, 2026)

### Added
- **Experiment 232**: Crash Vector Reprofile — systematic reprofile of all known
  crash vectors through the abstracted diesel engine. 4 probes executed, all
  success criteria met.
- **Kernel Oops Sentinel** (`kernel_sentinel.rs`) — new background OS thread
  monitoring `/dev/kmsg` in real-time for kernel crash signatures (Oops, BUG,
  RIP, panic, irq_domain). On detection: saves full crash report with GPU BAR0
  registers, module state, PCI config, and kernel log context to
  `/var/lib/toadstool/crash-reports/`. Triggers emergency quench if handoff active.
- **IRQ Storm Detector** — watchdog now samples INTR_EN_0 via BAR0 mmap during
  active handoffs at 500ms intervals. Pre-emptively quenches if unexpected hot
  bits (beyond PBDMA bit 9) appear.
- **Watchdog cross-module API** — `is_active()` and `force_emergency_quench()`
  exported for sentinel integration.
- **Zombie module defense** — `rmmod_guarded` retries with `O_NONBLOCK|O_TRUNC`
  flags as zombie-killer fallback. Pipeline preflight detects zombies, attempts
  burial, halts gracefully if permanent.
- **`ModuleSnapshot` struct** — point-in-time kernel module state capture
  (name, size, refcount, state, is_zombie). Used by watchdog during module
  cleanup phase for 200ms high-frequency polling.
- **`PipelineSignal` enum** — lifecycle events (`EnterModuleCleanup`,
  `ExitModuleCleanup`) between pipeline and watchdog.
- **`execute_handoff_with_signals()`** — accepts signal callback for watchdog
  phase transitions.

### Fixed
- **A6 crash vector identified and reverted** — `cleanup_module` RetAtEntry patch
  caused kernel oops in `irq_domain_remove` + `msi_device_data_release` during
  PCI unbind. Zombie module (B2) accepted as non-fatal instead.

### Changed
- Patch count for `nvidia_catalyst_handoff`: 21→20 (cleanup_module reverted).
- `toadstool-ember.service`: added `CAP_SYSLOG` to capability bounding set
  (required for `/dev/kmsg` sentinel).
- Server crate: added `libc` dependency for sentinel mmap/lseek operations.

### Crash Vector Taxonomy (Exp 232)
- **A1–A5**: Confirmed kills — all defended (no regression)
- **A6**: NEW — irq_domain_remove crash from cleanup_module NOP (reverted)
- **B1–B3**: Confirmed hangs — detected and reported gracefully
- **C3**: PRI ring faults — SAFE (GPU-internal, zero PCIe AER)
- **C7**: Pending interrupts — SAFE (masked by INTR_EN)

## Diesel Engine Silicon Deistic Abstraction — Exp 230/231 (May 28, 2026)

### Added
- **`InterruptProfile` struct** in `pmc.rs` — per-generation interrupt register
  semantics (direct-write for Kepler/Maxwell/Pascal, SET/CLEAR pair for Volta+).
  `for_sm()` factory, `disable_offset()` / `disable_value()` helpers.
- **`HandoffCapabilityProfile` struct** — generation-aware hardware profile with
  GPC count, TPC base/stride, PCCSR base, FECS/GPCCS/PMU bases, BAR0 domain map,
  PMC warm threshold. Built from SM version via `GenerationProfile`.
- **`PatchSet::from_recipe_toml()`** — loads patch sets from catalyst recipe TOML
  files (e.g. `gv100_nvidia470.toml`). Enables new GPU+driver combos without
  recompiling cylinder.
- **`PatchSet::by_profile()`** — dispatches patch sets from `(ChipFamily, driver, strategy)`
  instead of magic string names. Keeps compiled-in defaults with TOML override.
- **`PatchStrategy::from_str()`** — parser for TOML string format
  (`"RetAtEntry"`, `"NopCallAt(0x7f)"`, etc.).
- **`execute_handoff_with_heartbeat()`** — accepts heartbeat callback for external
  watchdog integration. 13 heartbeat calls wired at pipeline step boundaries.
- **Experiment 230**: Diesel Abstraction Revalidation — validation plan for Titan V.
- **Experiment 231**: K80 Cross-Gen Quench Probe — Kepler interrupt quench test plan.

### Changed
- **`GenerationProfile`** — added `interrupt_profile: InterruptProfile` field to
  all 11 generation consts (Kepler through Blackwell B).
- **`HandoffConfig`** — added `sm_version: Option<u32>` field. All 7 config
  presets now specify SM version (70 for Titan V, 35 for K80).
- **Pipeline** — replaced ~15 hardcoded Volta register offsets with
  `HandoffCapabilityProfile` lookups (GPC topology, PCCSR scan, FECS capture,
  PMC warm threshold, firmware artifact naming, BAR0 domain map).
- **`post_exit_quench`** / **`emergency_quench`** / **`quench_gpu_interrupts`** —
  refactored to use shared `pmc::quench_interrupts()` driven by `InterruptProfile`.
- **`rm_trigger` binary** — accepts `--bdf` CLI arg. All 6 hardcoded
  `"0000:49:00.0"` references replaced with parameterized BDF.
- **`catalyst_watchdog::activate()`** — accepts `InterruptProfile` + configurable
  timeout (was hardcoded 120s, now 450s for catalyst).
- **`pri_recovery::recover_pri_ring()`** — accepts `chip_name` parameter for
  generation-aware firmware artifact naming.

## Catalyst Channel + Lockup Forensics — Exp 229 (May 28, 2026)

### Added
- **Experiment 229**: Catalyst Channel — RM Compute Channel Before Warm Swap.
  Full end-to-end Tier 2 WarmCompute handoff achieved (Run #9: `success=true`,
  `total_ms=80886`, 20/20 patches, GPU warm at 23 engines throughout).
- **`nv_close_device` RetAtEntry patch** — prevents nvidia_close from
  tearing down RM thread stacks, IRQ handler, and MSI while RM threads
  are still running. Root cause of lockups #4–#7 (interrupt storm + stack
  use-after-free).
- **`nv_pci_remove` RetAtEntry patch** — prevents PCI unbind callback from
  hanging in `os_delay` polling loop (GPU not quiesced). Enables clean
  nvsov→vfio-pci warm swap.
- **`post_exit_quench()`** in `trigger_rm_init` — writes 0xFFFFFFFF to
  `NV_PMC_INTR_EN_CLEAR_0` (BAR0+0x180) AFTER `nvidia_close` completes,
  catching re-enabled interrupts. Belt-and-suspenders defense.
- **`post_exit_intx_disable()`** — sets PCI CMD bit 10 (INTx Disable) after
  nvidia_close MSI teardown, preventing legacy INTx storm.
- **`catalyst_watchdog`** background thread — monitors handoff liveness,
  performs emergency interrupt quench + process kill if pipeline hangs.
- **`catalyst-sentinel.sh` v2** — BAR0/sysfs-only forensic logger (removed
  PCI config reads that acquired `pci_lock` and were a secondary lockup
  vector). Captured evidence for all 9 runs across power cycles.
- **`docs/exp229-lockup-analysis.md`** — complete forensic record: 5 distinct
  lockup vectors identified, mitigated, and proven across 9 runs.

### Fixed
- **System lockup on catalyst handoff** — 7 lockups triaged across power
  cycles using diesel engine sentinel data. Five distinct vectors cataloged:
  1. `pci_lock` deadlock from keepalive reads (exclusion guard)
  2. INTR_EN quench to read-only register 0x140 (fixed: CLEAR@0x180)
  3. nvidia_close re-enables INTR_EN after quench (post-exit pipeline quench)
  4. `nv_dev_free_stacks` use-after-free on RM thread stacks (nv_close_device NOP)
  5. `nv_pci_remove` os_delay hang on unbind (nv_pci_remove NOP)

### Changed
- **`trigger_rm_init()`** now accepts `bdf` parameter for post-exit quench.
- **`nvidia_catalyst_handoff` patch set** — 20 targets (was 18): added
  `nv_close_device` and `nv_pci_remove` RetAtEntry.

## SBR Bus Reset Suppression — Exp 226 (May 26, 2026)

### Added
- **Experiment 226**: SBR Bus Reset Suppression — Exp 225 FLR-first fix
  suppressed per-device resets via `reset_method`, but the kernel's
  `vfio_pci_dev_set_try_reset()` fires `pci_reset_bus()` (Secondary Bus
  Reset) when all devices in the dev_set have `open_count==0`. SBR resets
  everything behind the PCIe bridge (`00:01.3`), bypassing per-device
  `reset_method` entirely.
- **`suppress_bus_reset()`** in `guarded_sysfs/driver_ops.rs` (was `guarded_sysfs.rs` — split S276) — compiles a tiny GPL
  kernel module (`no_bus_reset.ko`) via kbuild that sets
  `PCI_DEV_FLAGS_NO_BUS_RESET` on the target device, making
  `pci_bus_resetable()` return false and `pci_reset_bus()` return
  `-ENOTTY`.
- **`restore_bus_reset()`** in `guarded_sysfs/driver_ops.rs` — unloads the module
  and cleans up build artifacts.
- **Three-layer reset defense** in `prepare_anchor_release()`: (1) bridge
  power pinning, (2) per-device FLR/PM suppression, (3) bus-level SBR
  suppression via `no_bus_reset.ko`.

### Changed
- **Step 0e diagnostic** updated to reference SBR/Exp 226 instead of
  FLR/Exp 225.
- **Step 9** now calls `restore_bus_reset()` after `restore_flr()` to
  unload the module and re-enable SBR for subsequent operations.

## Diesel Engine Evolution: Reset-on-Release Fix (May 26, 2026)

### Added
- **Experiment 225**: Catalyst TPC Persistence Test — tested whether TPC PRI
  stations survive nvidia-470 catalyst unbind → vfio-pci rebind. **RESULT:**
  nvidia RM failed to initialize GPU; `vfio-pci` reset-on-release destroyed
  VBIOS warm state (`PMC_ENABLE 0x5fecdff1 → 0x40000020`). Titan V #1 ended
  at Tier 0 (Cold). Root cause: FLR suppression applied too late in handoff
  pipeline — after `VfioAnchor` drop triggered `vfio_pci_core_release()`.
- **`prepare_anchor_release()`** in `guarded_sysfs.rs` — composable helper
  that pins bridges, disables FLR on target + IOMMU siblings before anchor
  drop. Foundation for the FLR-first anchor release pattern.
- **`VfioAnchor::release_prepared()`** in `vfio_anchor.rs` — self-consuming
  release method with debug assertion that `reset_method` is empty, catching
  callers that skip `prepare_anchor_release()`.
- **Step 0e anchor release guard** in `execute_handoff` — reads PMC_ENABLE
  after anchor release and halts with clear diagnostic if GPU went cold
  (popcount < 10). Prevents wasting 60s on doomed catalyst settle.
- **Post-settle RM health check** — after seeder settle period, verifies
  nvidia RM completed DEVINIT. Logs failure but continues for forensics.

### Changed
- **RPC handler**: Both `sovereign_warm_handoff` and `sovereign_catalyst_boot`
  now call `prepare_anchor_release()` BEFORE `VfioAnchor` drop, and use
  `release_prepared()` instead of implicit drop. This is the Exp 225 fix.
- **Step 5 FLR** in `execute_handoff` documented as safety belt (idempotent
  for direct callers; RPC handler already suppresses FLR before anchor release).
- **`is_catalyst`** detection moved earlier in `execute_handoff` (before
  Step 0e) to enable anchor release guard; duplicate definition removed.

## Sovereignty Audit + PostPrimordial Checkpoint (May 26, 2026)

### Changed
- **Sovereignty audit**: `sovereign.classify_tier` confirmed both Titan Vs at
  **Tier 1 (WarmInfrastructure)**: `tpc_alive=false`, `tpc_status=0xBADF5040`,
  `gpc_enables=0x00000000`. Tier 2 sovereign compute NOT achieved.
- **Documentation corrected**: README, EXPERIMENT_INDEX, Exp 223 all updated to
  reflect honest Tier 1 status. `compute_ready` documented as init health check,
  not dispatch readiness. VBIOS POST is the source of warm state, not toadStool.
- **PostPrimordial transition**: local wateringHole archived to infra hub,
  hotSpring aligned to live plasmidBin deployments (except toadStool = local build).

## ACR Sovereign Boot Catalyst — Infrastructure Hardening (May 26, 2026)

### Added
- **Experiment 223**: ACR Sovereign Boot Catalyst — HS mode architecture mapped,
  ENGCTL destruction identified, CPUCTL_ALIAS boot path validated. Python
  catalyst superseded by Rust `exp224_pmu_acr_catalyst`. **Tier 1 confirmed**
  via `classify_tier` (TPC wall intact, GPCCS HS fuse-locked).
- **`low_level/falcon.rs`** — shared Falcon v5 register map module: 24 canonical
  register offsets, 5 engine bases (PMU/FECS/GPCCS/SEC2/NVDEC), `FalconSnapshot`
  struct with `sec_mode()`/`cpu_state()`/`imem_size()`/`dmem_size()`, PIO
  upload/verify helpers, `Bar0Domain` presets.
- **`Bar0Error` enum** — typed errors for BAR0 access: `DeadLink`, `Unaligned`,
  `OutOfDomain`, `DenyListed`, `Overflow`, `OutOfBounds`.
- **`Bar0Map::r32_checked`** — dead-link sentinel detection (`0xFFFF_FFFF`).
- **`Bar0Map::open_bdf`** — BDF-based open with `HOTSPRING_SYSFS_PCI` env support.
- **`SafeBar0::with_deny_list`** — write deny-list for dangerous registers
  (ENGCTL destroys falcon security state irreversibly).
- **16 unit tests** for `bar0.rs` (alignment, domain, deny-list, sentinel) and
  `falcon.rs` (SEC_MODE decode, CPUCTL bits, IMEM/DMEM sizing, engine offsets).
- **`pub mod low_level`** exported from crate lib behind `low-level` feature gate.

### Changed
- **`#![forbid(unsafe_code)]` → `#![deny(unsafe_code)]`** on barracuda lib to
  allow `#[allow(unsafe_code)]` on the `low_level` module. Unsafe remains
  confined to BAR0 MMIO (mmap/volatile) and not allowed elsewhere.
- **Alignment checks** added to `Bar0Map::r32`/`w32` — panics on non-4-byte-aligned offsets.
- **exp224 rewired** to use `hotspring_barracuda::low_level::{bar0::*, falcon::*}`
  instead of inline `#[path]` inclusion and duplicated register constants.
- **Superseded Python scripts** (`acr_sovereign_boot.py`, `post_reboot_acr_boot.py`)
  documented as fossils in `infra/catalysts/reagents/`.

### Discovered
- Direct host PIO to PMU is **blocked in HS mode 2** (VBIOS-initialized state).
  The PMU is a firmware fortress — the correct boot path uses an intermediate
  Boot Falcon (NVDEC/SEC2) for ACR, which is what toadStool's `sovereign.init`
  implements.
- ENGCTL (0x3C0) toggle is an irreversible engine reset (HS→NS), not an "HS
  unlock". CPU execution permanently disabled. Only recoverable via power cycle.
- CPUCTL_ALIAS (0x130) is the correct host control register for HS falcons, but
  it is unresponsive in the pre-DEVINIT VBIOS state.

## UEFI Model GPU Sovereignty — PRI Ring Recovery (May 25, 2026)

### Added
- **Experiment 221**: UEFI Model GPU Sovereignty — tested "Firmware as Boot
  Service" hypothesis. PRI ring recovery proven: PGRAPH re-enable
  (PMC_ENABLE bit 12) + PRI ring master enumerate restores routing after
  kernel PCI framework destroys it. Falcon registers accessible post-recovery.
- **`recover_pri_ring()`** in `sovereign_handoff.rs` — integrated into handoff
  pipeline as step 6c (between warm_swap and tier_classify).
- **Diagnostic probe enhancements** — PCI config space reads (command register,
  PM state), correct falcon PC register (`0x40911c`), PGRAPH and PRI ring
  master status capture.
- **GAP-TS-221-A through D**: Runtime Services model, GPC sub-ring recovery,
  PCI bus master disable, firmware extraction from nvidia.ko.
- **Handoff**: `HOTSPRING_UEFI_MODEL_PRI_RING_RECOVERY_EXP221_MAY25_2026.md`
  posted to wateringHole.

### Changed
- **`nvidia_boot_services` patch set** — no longer uses `RetAtEntry` on
  `nv_pci_remove` (leaks iomem without preserving PRI ring). Now delegates to
  `nvidia_catalyst_handoff` (clean unbind + post-swap recovery).
- **`PriRingAnchor` health classification** — probes post-recovery BAR0 state
  instead of pre-swap catalyst_tier. Correctly classifies as Degraded.
- **Falcon register addresses** — `FALCON_PC` corrected to `0x11c` (hardware
  PC). Added `FALCON_BOOTVEC` (`0x104`) and `FALCON_STATUS` (`0x108`).
- **Sovereignty Tier Model** — added Tier 1+ (PRI Recovery) between Tier 1
  and Tier 2. Tier 2 now documented as requiring Runtime Services model.

### Discovered
- PRI ring destruction occurs in **kernel PCI framework** (`pci_device_remove`
  clears PMC_ENABLE), not in nvidia's `nv_pci_remove`.
- `RetAtEntry` on `nv_pci_remove` is a dead end — still kills PRI ring AND
  leaks iomem (`request_mem_region` stale claims).
- FECS/GPCCS on GV100 are **fuse-enforced HS (high-security)** mode — host
  IMEM PIO upload blocked by hardware fuses.
- FECS IMEM is genuinely wiped during PCI unbind, not just PRI-gated.
- ACR boot from vfio-pci not viable — WPR not configured on GV100 (pre-GSP).
- **Architecture pivot**: Tier 2 (WarmCompute) requires nvidia as persistent
  Runtime Service, not exitable boot service.

### Validated
- Both Titan V cards (02:00.0, 49:00.0): PRI ring recovery stable and
  repeatable. Zero D-state threads. Zero iomem leaks. No system instability.

## CAZyme FEL — Phase 0.5 Validated (May 24, 2026)

### Added
- **Phase 0.5 complete**: Free beta-D-xylopyranose ring puckering FEL.
  CHARMM36 force field (carb.rtp BXYL), TIP3P water (863 molecules),
  10 ns WTMetaD on Cremer-Pople theta (PLUMED PUCKERING CV).
  Three basins resolved: two chairs (theta~8°, ~172°) + boat (~91°).
  Barriers 40-54 kJ/mol consistent with pyranose literature.
  Full carbohydrate MD pipeline validated: RDKit → pdb2gmx → solvation →
  EM → NVT/NPT → PLUMED puckering CV → WTMetaD → sum_hills → FEL.
  Report: `control/gromacs_fel/cazyme_gh10/VALIDATION_REPORT.md`
- **CHARMM36-jul2022**: Downloaded and validated carbohydrate force field
  (364 carbohydrate residue definitions including AXYL, BXYL, ALXYL, BLXYL).
- **PDB 1E0X**: GH10 xylanase (Xyl10A, Streptomyces lividans) structure
  downloaded and analyzed. Xylobiosyl-enzyme intermediate with X2F + XYP
  sugars covalently linked to Glu-236.

## CAZyme FEL — Phase 0.4 Validated (May 24, 2026)

### Added
- **Phase 0.4 complete**: Alanine dipeptide well-tempered metadynamics tutorial
  executed end-to-end. 10 ns production run, GROMACS 2026.0 + PLUMED 2.9.2.
  C7eq global minimum at phi=-81.2°, psi=52.9°; C7ax at phi=+60°, ΔF=5.57 kJ/mol.
  Converged within ±0.5 kJ/mol. Matches literature (AMBER99SB-ILDN).
  Full report: `control/gromacs_fel/tutorial/alanine_dipeptide/wtmetad/VALIDATION_REPORT.md`
- **PLUMED 2.9.2** installed in gromacs-fel environment (PLUMED_KERNEL linkage).
- **Tutorial workspace**: `control/gromacs_fel/tutorial/alanine_dipeptide/wtmetad/`
  with md.mdp, plumed.dat, HILLS, COLVAR, fes_2d.dat, fes_phi.dat, fes_psi.dat.
## CAZyme FEL — Biomolecular MD Evolution (May 24, 2026)

### Added
- **Experiment 220**: CAZyme Conformational Energy Landscapes — GROMACS 2026.0
  installed as industry control (CUDA, PLUMED, Colvars built-in). 4-phase plan:
  GROMACS tutorial → barraCuda bonded FF shaders → hotSpring topology/MD loop →
  metadynamics bias → parity validation.
- **GROMACS 2026.0 control environment**: `conda activate gromacs-fel` on
  strandGate RTX 3090. GPU-accelerated, CUDA 12.9.
- **GAP-HS-111**: Biomolecular force field evolution — bonded FF terms
  (harmonic bond/angle, dihedral torsion, improper), topology reader
  (GROMOS 45a4 / GLYCAM06), metadynamics bias layer.
- **GAP-HS-112**: petalTongue FEL visualization evolution — 2D/3D FEL surfaces,
  Cremer-Pople CV plots, interactive ring puckering viz.
- **helixVision downstream feed**: Documented predict→validate→confirm→visualize
  loop (coralForge predicts → hotSpring MD validates → GROMACS confirms →
  petalTongue renders).
- **`control/gromacs_fel/`**: GROMACS industry control workspace.
- **Handoff**: `HOTSPRING_CAZYME_FEL_EVOLUTION_MAY24_2026.md` posted to local
  and upstream wateringHole.

### Context
- Collaborators: Alistaire (domain expert — CAZyme biochemistry, QM/MM),
  Mark (NSF HPC — Texas A&M ACES, A100 GPUs).
- Scientific question: Do AutoDock Vina docking scores correlate with
  metadynamics FEL in CAZyme active sites? (5 min docking vs 12–48 hr FEL)
- Pilot system: GH10 β-xylanase (PDB 1E0X).
- Domain: specs/ updated with biomolecular MD scope.

## Covalent Gate Deployment — Wave 46+ (May 23, 2026)

### Added
- **biomeGate deployment handoff**: `HOTSPRING_GATE_DEPLOYMENT_MAY23_2026.md` —
  confirms sole-tenant assignment on biomeGate (TR 3970X, 2× Titan V, 256GB),
  documents proto-nucleate composition (9 primals), deployment flow, validation
  status, and contention assessment (none — sole tenant).
- **GAP-HS-108**: Hardware doc drift (K80 still listed upstream, actually retired).
- **GAP-HS-109**: skunkBat niche-hotspring vs proto-nucleate mismatch.
- **GAP-HS-110**: Sovereign stack not integrated into validate-primal-proof.sh.

### Validated
- Deploy graphs (7) pass Dark Forest Glacial Gate (all 5 pillars).
- 24 validation scenarios compile clean.
- Proto-nucleate composition wired: 9 primals, proton_heavy profile.
- Sovereign GPU stack operational: VFIO boot, ember daemon, catalyst pipeline.
- Deployment path confirmed: `fetch_primals.sh` → `nucleus_launcher.sh` →
  `validate_composition.sh` → `validate-primal-proof.sh --full`.

### Status
- **Live NUCLEUS validation**: PENDING — requires biomeGate plasmidBin pull.
- **Rewiring tier**: 3 (~15-25% IPC coverage).
- **Next**: Pull v2026.05.23 binaries on biomeGate, start NUCLEUS, run full chain.

## Catalyst Driver Pattern HW Validated — Exp 219 (May 24, 2026)

### Changed
- **Domain-scoped BAR0 capture**: `Bar0Snapshot::capture_domains()` reads only
  known Volta BAR0 domains (641K registers) instead of full 16 MiB linear scan
  (4.2M registers). **515× faster** — 897ms vs 462s.
- **Surgical `nv_pci_remove` patches**: Replaced blanket `RetAtEntry` with four
  `NopCallAt` patches at offsets 0x374/0x3a0/0x1fe/0x2a0 — allows PCI resource
  cleanup (`__release_region`, `pci_disable_device`) while NOP-ing GPU teardown
  functions (`nv_shutdown_adapter`, `rm_disable_gpu_state`, etc.).
- **Pipeline reordering**: BAR0 capture moved before sibling rebind to avoid
  PCI device lock contention with NVIDIA RM teardown.
- **Fire-and-poll unbind**: `sysfs_unbind_fire_and_poll` replaces blocking
  unbind for the 7s NVIDIA RM teardown, keeping toadstool-ember responsive.

### Added
- `Bar0Snapshot::capture_domains()` in `warm_capture.rs`.
- SBR bridge reset recovery path — `setpci BRIDGE_CONTROL.W` bit 6 toggle
  recovers GPUs from dirty catalyst states without full power cycle.
- `profile-catalyst-teardown.sh` ftrace script for kernel function profiling.

### Validated
- Catalyst pipeline completes in **26s** (first clean end-to-end success).
- 83,623 alive registers captured across 22 Volta BAR0 domains.
- Tier 1 (WarmInfrastructure) confirmed on live Titan V hardware.
- 3-layer preservation operational: frozen .ko (41MB) + recipe JSON + replay
  sequence (83K writes) persisted.
- Zero TODO/FIXME in changed hotSpring files.
## nvidia-470 nvsov Dual-Load Injection — Exp 218 (May 21, 2026)

### Added
- **Co-load isolation NOP set**: 5 new targets (`nv_cap_init`, `nv_cap_drv_init`,
  `nv_procfs_init`, `nvidia_register_module`, `nv_cap_procfs_init`) in
  `PatchSet::nvidia_warm_handoff()` — prevent procfs/chardev/capabilities
  conflicts when loading `nvsov` alongside host nvidia-580.
- **`strip_ksymtab()`**: ELF section zeroing for `__ksymtab`, `__kcrctab`,
  `__ksymtab_strings` to prevent kernel "exports duplicate symbol" rejection.
- **`objcopy`-based ksymtab stripping**: Post-patch `objcopy --remove-section`
  in the DKMS handoff path — robust section removal before `insmod`.
- **`sovereign.snapshot` RPC**: Read-only GPU state capture endpoint.
- **`sovereign.compare` RPC**: Twin-card structured diff (captures two
  snapshots, returns `SnapshotDelta` list).
- **`SnapshotDelta` + `diff_structured()`**: Structured comparison of
  `SovereignSnapshot` pairs.
- **`SymbolResolver` trait + `NmResolver`**: Abstracted symbol resolution
  from patch application.
- **`PatchSet::from_json()`**: Runtime patch set definition via JSON.
- **`HandoffConfig` extensions**: `patch_set_override`, `skip_preflight`.
- **`WarmInitPlan::from_handoff_config()`**: Unified config derivation.
- **Generation-dispatched experiment stages**: Stages 4-6 accept optional
  `chip` parameter with auto-detection from BOOT0.

### Fixed
- **R_X86_64_PC32/PLT32 normalization**: `normalize_relocations()` now handles
  type 2 (PC32) and type 4 (PLT32) 32-bit relocations — required for
  kernel 6.17+ which rejects nonzero values at these target locations.
- **`RetAtEntry` relocation conflict**: Patches at offset+5 (after ftrace
  `call __fentry__` preamble) to avoid clobbering PLT32 relocation
  displacement at bytes 1-4.
- **`RetAtEntry` return value**: Now emits `xor eax,eax; ret` (return 0)
  instead of bare `ret`, fixing nvidia init failures from garbage `eax`.

### Validated
- `nvsov` module loads alongside nvidia-580 (ksymtab stripped, co-load
  isolation NOPs applied, PC32/PLT32 relocations normalized). Module enters
  `nvidia_init_module` without kernel oops.
- `sovereign.snapshot` on both Titan Vs: consistent Tier 1.
- `sovereign.compare` on twin Titan Vs: one register delta (`THERM_GATE`).
- `sovereign.warm_handoff` on both Titan Vs: consistent 6/8 patches, Tier 1.
- 700 cylinder + 109 glowplug unit tests pass.

## Driver Infra Evolution — Exp 217 (May 21, 2026)

### Added
- **Exp 217 — TPC PRI Station Creation**: BAR0 path definitively CLOSED.
  Full ungating sequence + sw_nonctx.bin replay + PGRAPH reset all fail to
  create TPC PRI ring stations — confirmed firmware-mediated (GPCCS required).

### Validated
- BAR0-only Tier 2 sovereignty is impossible on Volta. Strategic pivot to
  nvidia-470 `nvsov` dual-load injection path (Exp 218).

## D-State Hardening & Kernel Health — Exps 214-216 (May 20-21, 2026)

### Added
- **`guarded_sysfs` module**: All sysfs writes through timeout-guarded
  helpers preventing D-state hangs. FLR disable/restore for warm swap.
- **`kernel_health.rs`**: 3-layer detection for kernel header corruption
  (autoconf.h freshness, struct layout probe, reference module cross-check).
- **`sovereign.kernel_health` RPC**: Exposes kernel health check via RPC.

### Fixed
- **Exp 216**: Corrupted `autoconf.h` (out-of-tree build shifted
  `struct module` by 24 bytes) — root-caused and auto-repairable.

## Live Hardware Warm Handoff & IOMMU Fix — Exp 213 (May 20, 2026)

### Added
- **`sovereign.classify_tier` RPC**: Generation-aware tier classification endpoint.
  Auto-detects SM version from BOOT0, looks up `GenerationProfile`, returns full
  evidence with profile metadata (CE class, register offsets, tier level).
- **IOMMU group sibling handling**: `iommu_group_siblings()` discovers sibling BDFs
  in the same IOMMU group. `rebind_siblings_to_vfio()` restores siblings after
  warm swap. Handoff Step 2 now unbinds all siblings before seeder bind.
- **VFIO anchor release**: `sovereign_warm_handoff` RPC releases VFIO anchor and
  cached device before spawning the handoff pipeline. Prevents IOMMU group
  deadlock from daemon-held FDs.

### Fixed
- **systemd `/tmp` access**: Added `/tmp` to `ReadWritePaths` in
  `toadstool-ember.service` for patched module staging.

### Validated
- `sovereign.classify_tier` on 2× Titan V: SM 70 auto-detected, CE class
  0xC3B5 (VOLTA_DMA_COPY_A), correct profile offsets, Tier 0 (cold) confirmed.
- `sovereign.init` cold start: 203-205ms on both cards.

### Discovered
- Cascading kernel failure: stuck nouveau probe → zombie VFIO thread → IOMMU
  group lock. Root cause: daemon held anchor FDs during handoff. Fixed.

## Sovereignty Consolidation Sprint — Exp 212 (May 20, 2026)

### Added
- **Warm capture → engine ungate wire**: `SovereignStrategy` now accepts golden-state
  `GrInitSequence` via `with_golden_sequences()`. `engine_ungate_sequences()` returns
  them for replay. `SovereignInitOptions.engine_init_path` loads golden-state JSON.
  RPC handler `sovereign.init` deserializes `GrInitSequence` from file path.
  Silicon-deistic bridge: learn from vendor driver once, replay forever.
- **`classify_tier_for_profile()`**: Generation-aware tier classification using offsets
  from `GenerationProfile` instead of hardcoded Volta values. Backward-compatible
  `classify_tier()` preserved as convenience.
- **`validate_ce_with_profile()`**: CE validation with generation-aware DMA class
  from `GenerationProfile`.
- **`GenerationProfile` tier fields**: 5 new fields (`fecs_pc_offset`,
  `gpc_broadcast_offset`, `ce0_base_offset`, `pgraph_status_offset`, `ce_class`)
  across all 11 generation profiles.
- **`ChipFamily::engine_label()`**: Default engine name for golden sequences.

### Changed
- **`pipeline_for_family()`** returns `Option<Box<dyn InitPipeline>>` — unknown
  families get `None` instead of silently falling back to VoltaInit.
- **`BootPipeline` warm heuristic** fixed from `count_ones() > 8` to
  `count_ones() >= 8 && pramin_accessible`, matching `is_warm_gpu()`.
  Applied to both `init_volta.rs` and `init_kepler.rs`.
- **Init pipeline hierarchy documented**: module-level doc clarifies that
  `InitPipeline`/`BootPipeline` is the thin cross-vendor probe surface,
  `sovereign_init` is the production NVIDIA orchestrator.

## Sovereign Driver Rotation Codified (May 20, 2026)

### Added
- **`sovereign.warm_handoff` RPC endpoint**: Single JSON-RPC call orchestrates the
  full driver rotation pipeline — find stock `.ko` → binary-patch → insmod → seeder
  bind → settle → warm swap to vfio-pci → tier classification → rmmod + cleanup.
  Per-GPU granularity. Operator never touches the kernel.
- **`cylinder::vfio::kmod`**: Kernel module lifecycle management via `Command`
  (`insmod`/`rmmod`/`modinfo`). Module presence check via `/sys/module/`.
- **`cylinder::vfio::module_patch`**: Binary NOP patcher with predefined `PatchSet`s
  (volta_warm_handoff, kepler_warm_handoff). Resolves ELF symbols via `nm`, patches
  function prologues at offset +5 (ret after ftrace — proven technique from Exp 211).
- **`cylinder::vfio::sovereign_handoff`**: 8-step pipeline orchestrator composing kmod,
  module_patch, sysfs bind/unbind, bridge pinning, FLR disable, and tier classification.
- **`glowplug::warm_init::ModuleSource`**: New enum on `SeederDriver` — `System` (stock
  module) or `Patched { stock_module, patch_set }` (diesel engine patches at runtime).
  `nouveau_titanv()` now uses `Patched` with `volta_warm_handoff`; K80 stays `System`.
- **Experiment index updated**: Exp 211 status → Complete. 17 RPC methods.

### Changed
- **Sovereign compute philosophy confirmed**: "with the primals we never need to touch
  the kernel of the OS ever." Driver rotation is a diesel engine operation, not a manual
  shell script. Display GPU (nvidia-580) is never disturbed. Conflicting drivers
  (nvidia-470) go in agentReagents VMs, never on bare metal.

## Warm Handoff Executed — Binary Patch Proven (May 20, 2026)

### Added
- **Binary-patch technique for kernel modules**: Patches function prologues at
  offset +5 (after ftrace call site) to bypass kernel 6.17 strict ELF relocation
  checks. Proven on stock `nouveau.ko` — source-patch and livepatch approaches
  both fail on 6.17+ due to `Invalid relocation target` errors.
- **Warm handoff execution results**: PMC_ENABLE preserved at 0x5fecdff1 (23 engines)
  through full nouveau→unbind→vfio-pci cycle. GPC broadcast fabric preserved.
  TPC/CE sub-units remain gated because nouveau lacks signed PMU firmware for Volta.
- **Phase C: DMEM Access Probe** — Volta HS lock is total: DMEM returns `0xDEAD5EC2`
  sentinel, writes silently dropped, queue HEAD read-only, interrupts blocked.
  PMU software path conclusively closed.

### Fixed
- **Dev environment stabilized**: cleaned ~470GB of cargo debug artifacts across
  5 projects. Fixed rustup proxy issue (Cursor AppImage `argv[0]` leaking into
  rustup). Killed 3 duplicate toadstool daemons.

### Changed
- **Exp 211 status**: All phases complete. Binary-patch technique validated.
  Warm handoff proven (PMC preserved, TPC gated on Volta due to missing firmware).
  K80 cross-gen promoted to Priority 1 (unsigned falcons — nouveau fully initializes).
  nvidia-470 handoff deprioritized (requires DRM contamination — violates
  non-disruption principle).

## Unreleased — River Delta Audit + Dark Forest Gate (May 19, 2026)

### Added
- **`s_dark_forest_gate` validation scenario**: Structural validation of all 7
  deploy graphs against the five Dark Forest Glacial Gate pillars (zero port
  exposure, BTSP enforced, secure_by_default, Songbird-only network, nucleated
  composition). 7×7 = 49 assertions. Default (no feature gate).
- **`secure_by_default = true`** added to all 7 deploy graph metadata sections,
  resolving the Dark Forest PENDING on the cross-spring parity scorecard.

### Changed
- **Scenario count**: 17/23 → 18/24 (18 default + 6 barracuda-local). Updated
  across README, specs, whitePaper, EXPERIMENT_INDEX, sporeprint, DOWNSTREAM_PATTERNS.
- **Experiment count drift fixed**: 207/208 → 210 in experiments/README.md,
  README.md directory tree, whitePaper/README.md.
- **May 17 handoffs archived** (3 files) per 48h rule.

## Fossilize & Reframe Sovereign Evolution (May 19, 2026)

### Added
- **Experiment 211 stub — PMU Mailbox Tier 2 Investigation**: Forward-looking
  experiment framing the PMU mailbox protocol at 0x10A000+ as the primary path
  to Tier 2 sovereign compute. Five-phase investigation plan (liveness, commands,
  injection, PGOB fallback, kernel patch fallback).
- **GAP-HS-107**: Tier 2 sovereign compute blocker — GPC power domain wall.
  Highest severity gap, cross-references Exp 210/211.

### Changed
- **Exp 210 reframed**: Added fleet sovereign status matrix (Titan V / RTX 5060 /
  K80 incoming / AMD RDNA2), four-priority remaining-work roadmap, K80 unsigned-falcon
  angle (may reach Tier 2 before Volta), VBIOS interpreter progress (422 ops,
  ~100 unknown opcodes).
- **README sovereign GPU row**: Reframed with evolution ladder reference
  (agnostic → atheistic → deistic), PMU mailbox as Tier 2 unlock, K80 incoming
  angle, SILICON_DEISM.md cross-reference.
- **EXPERIMENT_INDEX**: Narrative updated with sovereign evolution ladder framing,
  Exp 211 row added, experiment count 210 → 211.
- **wateringHole handoff**: Added evolution ladder section, fleet sovereign status
  matrix, and upstream next-steps broken down by team (toadStool, coralReef,
  primalSpring/composition).
- **PRIMAL_GAPS.md**: GAP-HS-107 added for Tier 2 blocker.

## Sovereign GPC Boundary Analysis (May 19, 2026)

### Added
- **Experiment 210 — Sovereign GPC Boundary Analysis**: Systematic analysis of
  hardware power domain boundaries after nouveau unbind. Fixed PTOP_DEVICE_INFO_V2
  parser for GV100 (runlist in kind==2 entries at bits [17:14]).
- **`discover_ce_runlist()`**: Standalone topology parser to find CE engine runlist
  ID from PTOP table at 0x22700+. Correctly handles GV100 multi-kind entry format.
- **`find_pbdma_for_runlist()`**: Runlist-indexed PBDMA lookup from 0x2390 table
  (bitmask extraction, returns lowest PBDMA for a given runlist).
- **`validate_ce()`**: End-to-end CE DMA validation — discovers CE runlist, creates
  channel on non-GR runlist, allocates DMA buffers, builds CE pushbuffer, submits
  via GPFIFO with CE PBDMA force-programming.
- **`sovereign.ce_validate` RPC**: New JSON-RPC method to trigger CE validation
  from server handler.
- **`SovereignTier` enum**: Tier 0 (Cold), Tier 1 (WarmInfrastructure), Tier 2
  (WarmCompute), Tier 3 (FullSovereign) — with `classify_tier()`, `TierCapabilities`,
  and `TierEvidence` structs.
- **Tier classification in warm_status**: `sovereign.warm_status` now returns
  `sovereign_tier` (level + name) based on live register probing.

### Validated
- **CE runlist discovery**: Runlist 10 identified for CE engine via fixed PTOP parser.
- **PBDMA mapping**: PBDMA 9 correctly mapped to CE runlist 10 from 0x2390 table.
- **CE channel creation**: Non-GR channel created on runlist 10 (first non-GR
  sovereign channel).
- **Tier 1 (Warm Infrastructure)**: VFIO bind, DMA, PFIFO scheduling, FECS liveness,
  channel creation, pushbuffer encoding all validated as sovereign.

### Known Gap
- **All engine domains power-gated**: CE0 (0x104000), GPCCS, PGRAPH, NVDEC all
  return PRI faults (0xbadfXXXX) after nouveau unbind. Tier 2 blocked by GPC
  power domain. PMU mailbox or kernel-level clock gating override required.
- **NVK does not support Volta**: nouveau Vulkan driver requires SM75+ (Turing).
  No local compute path for Titan V via DRM/wgpu.

