# sovereign gpu compute — page 2 of 2

## March 30, 2026 — Livepatch Strategy and Upstream Wiring

### Kernel Livepatch for Warm Handoff (Exp 125)

The warm handoff from nouveau to vfio-pci now uses a kernel livepatch module that NOPs four nouveau functions during teardown:

1. `nvkm_mc_reset` — prevents PMC engine-level reset (preserves IMEM/DMEM)
2. `gf100_gr_fini` — prevents GR engine teardown (FECS/GPCCS stay running)
3. `nvkm_falcon_fini` — prevents falcon CPU halt
4. `gk104_runl_commit` — prevents empty runlist submission (FECS self-reset)

The livepatch is dynamically controlled: disabled during nouveau init (all functions run normally), then enabled before teardown (all NOPs active). This prevents FECS from entering an unrecoverable HRESET state during channel teardown.

### Upstream Pipeline Complete

- **toadStool S168** landed `shader.dispatch` — the orchestration layer that delegates to coralReef's `compute.dispatch.execute`.
- **barraCuda Sprint 23** fixed the f64 precision pipeline — systematic correction across Bessel, Legendre, Hermite, Laguerre, PPPM.

### Validation Matrix

A new `specs/SOVEREIGN_VALIDATION_MATRIX.md` maps every pipeline layer (L1-L11) against dispatch paths (VFIO cold/warm, nouveau DRM, nvidia+UVM, NVK/wgpu, AMD DRM) and hardware substrates (Titan V, K80, RTX 5060, RX 6950 XT).

### DRM from Both Sides (Exp 126)

Four dispatch paths to Titan V compute:

- **VFIO warm handoff** — livepatch tested, FECS preserved but in idle-HALT (Exp 127)
- **nvidia-drm + UVM** — code-complete, pending on-site validation
- **nouveau DRM** — blocked by missing PMU firmware
- **NVK/wgpu** — proven for physics (4-tier QCD validated)

The nvidia+UVM path is valuable even if not sovereign: it reveals exactly how RM initializes FECS/GPCCS on Volta, informing our sovereign boot strategy.

### Warm FECS Dispatch Attack (Exp 127)

FECS firmware **survives** the nouveau→vfio-pci driver swap via livepatch — CPUCTL goes from `0xbadf1201` (dead) to `0x00000010` (halted), SCTL reads `0x00003000` (HS+), 23 engines powered. But FECS enters an idle HALT (`CPUCTL bit 4`) after nouveau's DRM close handler runs, and cannot be woken by host-side register writes (CPUCTL writes are ignored in HS+ mode). The problem shifted from **preservation** to **resumption**.

### Puzzle Box Matrix (Exp 128)

Two GPUs, related generations, solving the same fundamental problem from different angles:

**K80 (Kepler):** Full nvidia-470 recipe replay + FECS PIO boot + GPFIFO channel dispatch. No HS security barriers — validates dispatch infrastructure in isolation.

**Titan V (Volta):** Keepalive subprocess (hold DRM fd during swap), nvidia proprietary warm handoff (learn RM's FECS init), timing attack (catch FECS running before idle-halt), STOP_CTXSW method (freeze scheduling without halting).

**Cross-cutting:** FECS method enumeration (STOP/START_CTXSW), CPUCTL bit labeling fix (bit 4 = halted, bit 5 = stopped — was inverted), serde aliases for backward compatibility.

### Livepatch and GPU Toggles Wired Into Daemons (2026-03-30)

All GPU lifecycle control operations moved from shell scripts and `coralctl` into the `ember`/`glowplug` daemon layer as first-class JSON-RPC operations:

| RPC | Description |
|-----|-------------|
| `ember.livepatch.status` | Query loaded/enabled/transition state + patched functions |
| `ember.livepatch.enable` | `modprobe` + sysfs enable + transition polling (idempotent) |
| `ember.livepatch.disable` | Sysfs disable + transition polling (idempotent) |
| `ember.mmio.read` | BAR0 register read via mmap (replaces File::seek) |
| `ember.fecs.state` | Structured FECS register snapshot (CPUCTL, SCTL, PC, MB0/1, EXCI + derived booleans) |
| `device.warm_handoff` | Full orchestrated warm handoff (livepatch → swap → settle → poll FECS → swap back) |

Architectural wins: FECS register constants shared from `coral-driver::nv::bar0`, hex parsing consolidated into `coral-driver::parse_hex_u32`, `Bar0Access` DRY'd via `mmap_file` helper, `enrich_fecs_via_ember` uses typed booleans from the JSON response. 808 tests pass across all three crates.

---

## April 2, 2026 — Dual GPU Sovereign Boot + ACR Root Cause (Exp 132-141)

### Phase 12: Ember Diesel Engine + Kepler Compute (Exp 132-134)

**Exp 132 (Ember Frozen Warm Dispatch):** Evolved warm handoff to "diesel engine" pattern — glowplug orchestrates driver swap, ember holds VFIO fds and provides active intervention via `mmio.write`. STOP_CTXSW freezes FECS scheduling during swap. Accepts that PFIFO is destroyed by nouveau teardown and rebuilds it while FECS is frozen.

**Exp 133 (Kepler Sovereign Compute):** Correct Kepler compute dispatch path: QMD v1.7 (`cla1c0qmd.h`), Kepler-specific push buffer methods, `SEND_PCAS_A` at 0x02B4 (not Volta's 0x0D00), `SET_PROGRAM_REGION_A/B` for code address. Architecture-aware dispatch branching in `coral-driver`.

**Exp 134 (K80 Cold Boot Pipeline):** Single-command sovereign cold boot wired into `coralctl cold-boot <BDF> --recipe <path>` — D3cold→FECS-running without any vendor driver involvement.

### Phase 13: Dual GPU Sovereign Boot (Exp 135-136)

Both GPUs booted in parallel. Both hit fundamental barriers:

| GPU | What Worked | Blocker |
|-----|-------------|---------|
| **K80** (GK210) | Clock init (258 regs), DEVINIT (315 regs), FECS PIO upload, falcon running (CPUCTL=0x00) | PGRAPH CTXSW domain PRI-faults above 0x409504. VBIOS POST (memory training) required |
| **Titan V** (GV100) | SEC2 engine reset, ACR BL execution, DMA enabled | ACR HS authentication loop at PC 0x2d78 — never completes |

### Phase 14: SEC2 DMA Deep Dive (Exp 136-139)

Six progressive discoveries resolved all DMA issues:

| Discovery | Impact |
|-----------|--------|
| **FBIF locked in VIRT mode** | HS+ boot ROM sets FBIF_TRANSCFG=0x0100 for all DMA indices. Host writes blocked. Falcon always uses virtual addressing |
| **System memory page tables** | PT0 pages 384-389 rewritten as SYS_MEM_COH PTEs → ACR payload. New PT1 at VRAM 0x16000 → WPR buffer. All via PRAMIN |
| **ctx_dma = VIRT** | BL uses falcon MMU → our patched PTEs → IOMMU → system memory. PHYS_SYS_COH was wrong |
| **DMEM repair** | BL descriptor (84B) overwrites data_section[0..84] at DMEM@0. Repair after BL reads descriptor |
| **No warm-up STARTCPU** | `falcon_engine_reset` includes PMC reset → boot ROM = priming. Extra STARTCPU re-locks FBIF |
| **IOMMU clean** | No faults at ACR/WPR DMA addresses — DMA succeeds or is not attempted |

### Phase 15: Uncrashable GPU Safety Architecture (Exp 138, 140, Survivability Hardening Apr 7)

D-state root cause: sysfs writes to GPU power/driver files can enter uninterruptible kernel sleep if the GPU is in a bad state. Three-phase hardening:

**Phase 1 — Eliminate Critical Lockup Vectors:**
- **Fork-isolated MMIO everywhere** — preflight_check, low_level read/write/batch, post_swap_quiesce all run in expendable child processes
- **Zero-I/O recovery** — removed all parent-side sysfs writes (disable_bus_master) from fault/recovery/shutdown paths
- **`abort()` not `exit()`** — `std::process::exit` runs destructors that can stall; `abort()` terminates immediately
- **Removed `sync_all()` from trace** — disk flush before fork could stall on frozen NVMe

**Phase 2 — Harden Moderate Debt:**
- **Guarded sysfs everywhere** — `sysfs_write_direct` → `guarded_sysfs_write` with timeout, `guarded_sysfs_read` for power state queries
- **Non-blocking tracing** — critical fault paths use fire-and-forget background threads for tracing (prevents journald backpressure stalls)

**Phase 3 — Evolve Glowplug Resurrection:**
- **GPU warm cycle in resurrection** — glowplug performs nouveau bind/unbind before restarting ember, retraining GPU memory controller
- **`ember.warm_cycle` RPC** — live warm cycle without restarting ember (release → nouveau → unbind → reacquire)
- **FdVault integration** — periodic fd checkpoint keeps VFIO binding alive through ember death, enabling skip of warm cycle when vault has live fds

**Validated**: 8 consecutive exp145 runs — zero lockups. Cold VRAM (`0xbad0ac0X`) detected and reported as clean error. System stays responsive throughout.

### Phase 16: ACR HS Authentication Root Cause (Exp 141)

**ROOT CAUSE IDENTIFIED: Missing VBIOS DEVINIT**

The ACR Boot Loader executes, loads ACR code, and enters the HS authentication loop at PC 0x2d78 — but authentication never completes. After fixing all DMA/page-table issues, the persistent loop was traced to uninitialized security hardware:

1. **Recipe source**: Captured from nouveau's init (AFTER VBIOS POST)
2. **Missing**: The VBIOS DEVINIT scripts that run BEFORE nouveau
3. **VBIOS DEVINIT configures**: ROOT_PLL, NVPLL, MEMPLL, power sequencing, crypto engine, fuse access, memory controller calibration, clock domain routing
4. **Without it**: SEC2 crypto engine cannot verify HS signatures → auth loop retries and fails silently

**Evidence chain:**
- Strategy 12 (direct IMEM, DMA disabled): mb0=0x36 — ACR runs correctly but WPR read fails (no DMA)
- Strategy 7c (BL + DMA): mb0=0x00 — ACR passes WPR check (DMA works) but HS authentication fails
- IOMMU: no faults at DMA addresses — the DMA path is correct
- The loop is consistent across ALL DMA-enabled strategies → hardware-level issue, not software

### Updated Sovereign Pipeline Layer Status (April 7, 2026)

| Layer | Component | Status |
|-------|-----------|--------|
| 0 | PCIe / VFIO | ✅ BAR0 MMIO, DMA buffers, IOMMU (iommufd/cdev) |
| 1 | PFB / MMU | ✅ Alive via warm-state transfer from nouveau |
| 2 | PFIFO Engine | ✅ Re-initialized |
| 3 | Scheduler | ✅ Processes runlists |
| 4 | Channel | ✅ Accepted by scheduler |
| 5 | PBDMA Context | ✅ Loaded correctly |
| 6 | MMU Translation | ✅ Volta FBHUB fault buffer config |
| 7 | SEC2 Falcon Binding + DMA | ✅ bind_stat=5, DMA active, sysmem PTEs |
| 8 | WPR/ACR Payload | ✅ WPR format correct, ACR firmware alive |
| 9 | ACR DMA + Page Tables | ✅ PDE slot fix, FBIF VIRT mode, falcon MMU routing |
| 10 | HS Authentication | 🔴 **BLOCKED** — missing VBIOS DEVINIT (crypto engine uninitialized) |
| 11 | GR Context Init + Shader Dispatch | 🔓 Unblocked when L10 achieved |
| — | **Safety Infrastructure** | ✅ **Ember Survivability Hardening COMPLETE** — all MMIO fork-isolated, zero-I/O recovery, FdVault checkpoint, warm cycle resurrection. 8 consecutive fault runs survived. |

### Phase 17: Multi-Ember Fleet Architecture (2026-04-07)

**Architectural evolution**: Ember transformed from a monolithic process (one ember holds all GPUs) into a per-device fleet model:

- **Per-device ember**: Each GPU gets its own ember process (`coral-ember server --bdf 0000:03:00.0`), with per-device socket (`/run/coralreef/ember-{slug}.sock`)
- **Systemd template units**: `coral-ember@.service` spawns per-device instances; `coral-ember-standby@.service` spawns hot-standby pool
- **Glowplug fleet orchestrator**: `EmberFleet` manages N active + M standby embers with independent heartbeat/checkpoint/resurrection per device
- **Hot-standby pool**: Pre-spawned ember processes with no devices; receive `ember.adopt_device` RPC to take over a dead ember's device instantly
- **Fault-informed resurrection**: `FaultRecord` history drives strategy selection — `HotAdopt` (instant), `WarmThenRespawn`, `FullRecovery` (remove+rescan), `ColdRespawn`
- **Discovery file**: Glowplug writes `/tmp/biomeos/coral-ember-fleet.json` with BDF → socket mappings for external clients
- **Backward compatible**: Without `fleet_mode = true` in config, single-ember legacy mode preserved

**Key isolation gain**: K80 ember crash has zero impact on Titan V. Each GPU's fault domain is fully isolated.

**Config**: `[daemon] fleet_mode = true` and `standby_pool_size = 1` in `glowplug.toml`.

### Phase 18: Firmware Boundary — Architectural Pivot (Exp 159-163, 2026-04-07)

**The fundamental insight**: Falcon firmware (PMU, SEC2, FECS, GPCCS) is the GPU's internal operating system — to be **interfaced with**, not replaced. Previous phases attempted to replicate firmware functionality in the driver layer. This phase pivots to a firmware-agnostic interfacing approach, analogous to how toadStool interfaces with platform BIOS/UEFI.

**Three-layer delineation:**
- **Driver** (host, what we write): BAR0 MMIO, DMA buffers, channel structures, firmware mailbox communication
- **Firmware** (falcon processors): PMU (PRI gates, clocks, power), SEC2 (ACR trust root), FECS (GR scheduler), GPCCS (GPC context)
- **Hardware** (silicon): PBDMAs, PFIFO, copy engines, GR compute, GPU MMU, HBM2

**Key discoveries:**
1. **HBM2 training persists through nouveau warm-cycle** (Exp 159): `reset_method` clear on vfio-pci bind avoids FLR, preserving HBM2
2. **PFIFO scheduler is firmware-controlled** (Exp 163): Direct BAR0 writes to PFIFO_ENABLE/SCHED_EN are PRI-gated. Scheduler only responds to firmware commands.
3. **GV100 PMU uses register-based mailbox** (Exp 163): MBOX0/MBOX1 + IRQSSET, not queue-based RPC (Turing+). Queue offsets return 0xBADF5040.
4. **Hot-handoff channel injection works** (Exp 163): Channel 500 injected via PRAMIN alongside running nouveau — scheduler accepted it.
5. **NOP dispatch via DRM: SUCCEEDED** (Exp 163): Both raw C and pure Rust paths proven end-to-end.

**NOP dispatch pipeline (pure Rust):**
```
VM_INIT → CHANNEL_ALLOC(VOLTA_COMPUTE_A) → SYNCOBJ → GEM_NEW → VM_BIND → mmap → EXEC → SYNCOBJ_WAIT
```
New UAPI (kernel 6.6+) confirmed required and working on kernel 6.17 + GV100. Zero C, zero libc.

**`PmuInterface` struct created:** Encapsulates register-based mailbox protocol (MBOX0/MBOX1 + IRQSSET). Provides `attach()`, `mailbox_exchange()`, `poll_mbox0_bits()`, state probing. Firmware-agnostic — works with whatever PMU firmware is loaded.

**Scaling across GPU generations:**

| Era | Firmware Interface | Driver Role |
|-----|-------------------|-------------|
| Kepler (K80) | None — direct register writes | Full hardware control |
| Volta (GV100) | PMU mailbox + SEC2 ACR + FECS scheduling | Firmware interface + channel structures |
| Turing/Ampere | GSP RPC — host driver becomes thin RPC client | RPC message formatting |
| Hopper/Blackwell | GSP with extended offloaded functionality | Even thinner RPC layer |

Learning the Volta firmware interface is the foundation for ALL modern NVIDIA cards.

### Updated Sovereign Pipeline Layer Status (April 7, 2026)

| Layer | Component | Status |
|-------|-----------|--------|
| 0 | PCIe / VFIO | ✅ BAR0 MMIO, DMA buffers, IOMMU (iommufd/cdev) |
| 1 | PFB / MMU | ✅ Alive via warm-state transfer from nouveau |
| 2 | PFIFO Engine | ✅ Re-initialized (firmware-controlled) |
| 3 | Scheduler | ✅ Processes runlists (via firmware, not direct BAR0) |
| 4 | Channel | ✅ Accepted by scheduler (hot-handoff proven) |
| 5 | PBDMA Context | ✅ Loaded correctly |
| 6 | MMU Translation | ✅ Volta FBHUB fault buffer config |
| 7 | SEC2 Falcon Binding + DMA | ✅ bind_stat=5, DMA active, sysmem PTEs |
| 8 | WPR/ACR Payload | ✅ WPR format correct, ACR firmware alive |
| 9 | ACR DMA + Page Tables | ✅ PDE slot fix, FBIF VIRT mode, falcon MMU routing |
| 10 | HS Authentication | 🔴 **BLOCKED** (VFIO path) — firmware-agnostic DRM path bypasses this entirely |
| 11 | **NOP Dispatch via DRM** | ✅ **PROVEN** — pure Rust, new UAPI, SET_OBJECT(0xC3C0) on Titan V |
| — | **Firmware Interface** | ✅ `PmuInterface` struct, `FalconProbe`, register-based mailbox protocol |
| — | **Safety Infrastructure** | ✅ Ember Survivability Hardening COMPLETE |

### Phase 19: Full Compute Dispatch — PROVEN (Exp 164, 2026-04-08)

**5/5 E2E phases pass on Titan V via nouveau DRM.**

| Phase | Shader | Result |
|-------|--------|--------|
| A | f32 write (64 threads → 42.0) | PASS |
| B | f32 arithmetic (6×7=42) | PASS |
| C | Multi-workgroup (4×64=256 threads) | PASS |
| D | f64 write (64 threads → 42.0) | PASS |
| E | f64 Lennard-Jones (2-particle, Newton's 3rd law) | PASS |

**7 bugs found and fixed** between NOP dispatch (Exp 163) and full compute:

1. **NVIF object creation** — `CTXNOTVALID`: bare GPFIFO channel lacks GR context. Fixed with `DRM_NOUVEAU_NVIF` ioctl.
2. **Subchannel assignment** — `CLASS_SUBCH_MISMATCH`: compute (0xC3C0) must use subchannel 1, not 0 (reserved for GR 0xC397).
3. **NVC3C0 method offsets** — `ILLEGAL_MTHD`: all 5 compute methods had wrong offsets. Corrected from `clc3c0.h`.
4. **Local memory window** — `INVALID_BITFIELD`: 64-bit address exceeded 17-bit upper field. Corrected to 49-bit address.
5. **QMD v02_02 bitfields** — `SKED` errors: complete rewrite from `clc3c0qmd.h` (every field relocated from v2.1).
6. **SPH header offset** — `ILLEGAL_INSTR_ENCODING`: binary always has 128-byte header but dispatch used 80 for SM70.
7. **Phase E sign convention** — test comparison, not GPU: signs swapped in assertion.

**Dispatch pipeline:**
```
WGSL → coral-reef (SM70) → 128B SPH + SASS → NvDevice::dispatch()
  → GEM_NEW + VM_BIND (shader, CBUF desc, QMD)
  → Push: SET_OBJECT(sc1,0xC3C0) + INVALIDATE + LOCAL_MEM + SEND_PCAS
  → EXEC → SYNCOBJ_WAIT → readback
```

**Significance**: First end-to-end sovereign GPU compute — WGSL source to verified physics output on NVIDIA silicon, zero CUDA, zero C, pure Rust.

### Updated Sovereign Pipeline Layer Status (April 8, 2026)

| Layer | Component | Status |
|-------|-----------|--------|
| 0 | PCIe / VFIO | ✅ BAR0 MMIO, DMA buffers, IOMMU (iommufd/cdev) |
| 1 | PFB / MMU | ✅ Alive via warm-state transfer from nouveau |
| 2 | PFIFO Engine | ✅ Re-initialized (firmware-controlled) |
| 3 | Scheduler | ✅ Processes runlists (via firmware, not direct BAR0) |
| 4 | Channel | ✅ Accepted by scheduler (hot-handoff proven) |
| 5 | PBDMA Context | ✅ Loaded correctly |
| 6 | MMU Translation | ✅ Volta FBHUB fault buffer config |
| 7 | SEC2 Falcon Binding + DMA | ✅ bind_stat=5, DMA active, sysmem PTEs |
| 8 | WPR/ACR Payload | ✅ WPR format correct, ACR firmware alive |
| 9 | ACR DMA + Page Tables | ✅ PDE slot fix, FBIF VIRT mode, falcon MMU routing |
| 10 | HS Authentication | 🔴 **BLOCKED** (VFIO path) — firmware-agnostic DRM path bypasses this entirely |
| 11 | **Full Compute Dispatch via DRM** | ✅ **PROVEN** — f32, f64, multi-workgroup, Lennard-Jones. 5/5 phases pass. |
| — | **Firmware Interface** | ✅ `PmuInterface` struct, `FalconProbe`, register-based mailbox protocol |
| — | **Safety Infrastructure** | ✅ Ember Survivability Hardening COMPLETE |

### Phase 20: SovereignInit Pipeline — nouveau Replaced (Exp 165, 2026-04-08)

**Full pure Rust GPU initialization pipeline — zero nouveau, zero DRM.**

The `SovereignInit` orchestrator replaces nouveau's initialization subsystem by subsystem.
Firmware is treated as an **ingredient** (proprietary microcode loaded as blobs), not a subsystem to rebuild.

**8-Stage Pipeline:**

| Stage | Module | What It Does |
|-------|--------|-------------|
| 0 | HBM2 Training | Cold/warm detection. Cold boot: VBIOS DEVINIT interpreter trains HBM2/VRAM. Warm: skip. |
| 1 | PMC Engine Gating | Clock-gate engines via PMC registers. Matches nouveau `mc_init()`. |
| 2 | Topology Discovery | GPC/TPC/SM/FBP/PBDMA enumeration. Fuse reads + mask registers. |
| 3 | PFB Memory Controller | FBPA configuration, memory partitions, MMU setup. |
| 4 | Falcon Boot Chain | `FalconBootSolver` — 15 strategies to boot SEC2→ACR→FECS/GPCCS. `legacy-acr` feature flag gates older paths. |
| 5 | GR Engine Init | Standalone `apply_gr_bar0_init()` applies firmware register writes. FECS method probe validates responsiveness. |
| 6 | PFIFO Discovery | PBDMA/runlist enumeration, engine→runlist binding. |
| 7 | GR Context Setup | Optional. FECS exception config, context size discovery, DMA buffer allocation, bind + golden save. |

**Key Architectural Decisions:**

- **Firmware as ingredient**: Proprietary firmware blobs (PMU, SEC2, FECS, GPCCS) are loaded and executed by the hardware. We manage the loading, not the code inside.
- **`NvVfioComputeDevice::open_sovereign(bdf)`**: Single entry point. Takes a BDF string, runs all 8 stages, returns `(device, SovereignInitResult)`.
- **`SovereignInitResult`**: Structured reporting with `compute_ready()`, `diagnostic_summary()`, per-subsystem booleans.
- **GR init extraction**: `apply_gr_bar0_init`, `apply_nonctx_writes`, `apply_dynamic_gr_init` are standalone module-level functions, callable by both sovereign and DRM paths.
- **`TrainingBackend`**: Enum selecting HBM2 training method — VBIOS interpreter (current), differential replay (future), falcon upload (future).
- **`Hbm2Controller`**: Typestate pipeline (`Configured → Training → Trained`) enforcing correct sequencing.

**ember integration**: `ember.gpu.train_hbm2` RPC triggers HBM2 training via fork-isolated MMIO for crash safety.

**Test results**: 429 coral-driver tests pass. 171 coral-ember tests pass. `cargo check --features vfio` clean.

### Updated Sovereign Pipeline Layer Status (April 8, 2026)

| Layer | Component | Status |
|-------|-----------|--------|
| 0 | PCIe / VFIO | ✅ BAR0 MMIO, DMA buffers, IOMMU (iommufd/cdev) |
| 1 | PFB / MMU | ✅ Alive via warm-state transfer from nouveau |
| 2 | PFIFO Engine | ✅ Re-initialized (firmware-controlled) |
| 3 | Scheduler | ✅ Processes runlists (via firmware, not direct BAR0) |
| 4 | Channel | ✅ Accepted by scheduler (hot-handoff proven) |
| 5 | PBDMA Context | ✅ Loaded correctly |
| 6 | MMU Translation | ✅ Volta FBHUB fault buffer config |
| 7 | SEC2 Falcon Binding + DMA | ✅ bind_stat=5, DMA active, sysmem PTEs |
| 8 | WPR/ACR Payload | ✅ WPR format correct, ACR firmware alive |
| 9 | ACR DMA + Page Tables | ✅ PDE slot fix, FBIF VIRT mode, falcon MMU routing |
| 10 | HS Authentication | 🔴 **BLOCKED** (VFIO path) — bypassed by SovereignInit pipeline + DRM path |
| 11 | **Full Compute Dispatch via DRM** | ✅ **PROVEN** — f32, f64, multi-workgroup, Lennard-Jones. 5/5 phases pass. |
| 12 | **SovereignInit Pipeline** | ✅ **IMPLEMENTED** — 8-stage pure Rust init. `open_sovereign()`. GR context + golden save. |
| — | **Firmware Interface** | ✅ `PmuInterface`, `FalconProbe`, `FalconBootSolver` (15 strategies), `Hbm2Controller` |
| — | **Safety Infrastructure** | ✅ Ember Survivability Hardening COMPLETE. Fork-isolated HBM2 training. |

### Phase 21: Staged Sovereign Init — Ember Sacrificial Pattern (Exp 165+, 2026-04-12)

**Architectural principle: ember sacrifices rather than locks.**

Direct VFIO access from any process (including sovereign init examples) can cause PCIe bus hangs that freeze the entire system. Fork isolation kills the child process, but a hardware-level bus hang propagates through the AMD NBIO/data fabric and locks all CPU cores. The solution: all GPU interaction routes through ember, and ember runs each dangerous operation in a sacrificial child.

**Three hardening changes:**

1. **Zero-MMIO startup**: Ember startup opens VFIO fds but does NOT map BAR0 or run `post_swap_quiesce`. The device is held with zero hardware I/O. BAR0 mapping is deferred to explicit RPC calls. This eliminates the startup lockup vector entirely.

2. **Per-stage fork isolation**: The monolithic `SovereignInit::init_all()` previously ran inside a single fork child with a 60s timeout. Now each stage runs in its own fork-isolated child with a short timeout (3-15s). If a stage hangs, ember kills just that child and reports which stage failed:

| Stage | Timeout | What It Does |
|-------|---------|-------------|
| probe | 3s | Read-only: BOOT0, PMC_ENABLE, DEVINIT check |
| hbm2 | 10s | HBM2 training (cold only, auto-detected) |
| pmc | 5s | PMC engine ungating |
| topology | 5s | GPC/TPC/SM/FBP enumeration (read-only) |
| pfb | 5s | Memory controller configuration |
| pri_ring_reset | 5s | PRI ring fault drain + GR engine reset |
| falcons | 15s | SEC2 -> ACR -> FECS/GPCCS boot solver |
| gr | 10s | GR engine init |
| pfifo | 5s | PFIFO/PBDMA discovery |

3. **PRI ring reset stage**: After PMC ungating, stale engine state floods the PRI ring with faults, making falcon registers read as `0xbad00100`. A new `reset_pri_ring()` stage toggles the GR engine via PMC, enumerates the PRI ring master, and drains faults. This restored falcon register access.

**Hardware validation results (April 12, 2026):**

| Stage | Result | Detail |
|-------|--------|--------|
| probe | OK | PMC_ENABLE=0x40000020 (2 bits), warm |
| hbm2 | OK | DEVINIT done, VRAM alive |
| pmc | OK | 5 writes, engines ungated |
| topology | OK | 1 GPC, 16 SM, 12 FBP, 4 PBDMA |
| pfb | OK | Memory controller configured |
| pri_ring_reset | OK | 4 writes, PRI faults cleared |
| falcons | TIMEOUT | SEC2 started but hit trap (exci=0x041f0000) |

Stages 0-5 proven safe with system alive throughout. Falcon boot (stage 6) times out and ember sacrifices the child — no system lockup. The falcon trap is caused by FBP=0 after nouveau teardown (memory controller goes back to sleep when nouveau unbinds).

**Warm detection relaxed**: After nouveau teardown, PMC_ENABLE is minimal (2 bits) but HBM2 was trained. Changed from `count_ones() >= 4` to `pmc != 0` — any PMC bit means some initialization ran.

**coralctl updated**: `coralctl sovereign init` now displays per-stage results, including status (OK/FAIL/TIMEOUT/BLOCKED), write counts, topology detail, and halt location.

**Remaining gap**: Falcon boot needs active VRAM (FBP > 0) to upload firmware via PRAMIN. Nouveau teardown puts the memory controller to sleep. Two paths:
1. Capture the "hot" state before nouveau unbinds (FBP=12)
2. Wake the memory controller in the PFB stage via VBIOS DEVINIT interpreter

### Sovereign Pipeline Complete (April 16, 2026 — Exp 166–168)

**Warm handoff validated**: Full vfio→nouveau→vfio round-trip on Titan V. No D-state.
HBM2 training preserved across swap cycle. Three critical bugs fixed in ember:
- `AdaptiveLifecycle` delegation (forwarded `skip_sysfs_unbind` to inner lifecycle)
- `reset_method` permission error (best-effort write, not fatal)
- `vfio-pci.ids` kernel parameter (force-unbind wrong driver after PCI rescan)

**Fork-isolated MMIO gateway**: All BAR0 operations run in sacrificial child processes
via `rustix::runtime::kernel_fork`. Parent kills child on timeout. 11 new JSON-RPC
methods in ember (mmio.*, ember.sovereign.init, ember.devinit.*, ember.vbios.read).

**6-stage sovereign init**: bar0_probe → pmc_enable → hbm2_training → falcon_boot →
gr_init → verify. Uses existing HBM2 typestate controller + FECS boot infrastructure.
`SovereignInitResult` matches glowplug contract (all_ok, compute_ready, halted_at).

**908 tests** across coral-driver (680) + coral-ember (228), zero failures.

### Sovereign Compile Parity (April 18, 2026 — Exp 176)

**Full HMC pipeline compiles to native SASS on all 3 GPU generations**:
- SM35 (Kepler/K80): 10/10 shaders → native SASS
- SM70 (Volta/Titan V): 10/10 shaders → native SASS
- SM120 (Blackwell/RTX 5060): 10/10 shaders → native SASS

coralReef f64 transcendental lowering fixed — the `lower_f64_function` pass previously
skipped NVIDIA GPUs below SM70, leaving `f64rcp`/`f64exp2` ops in the IR which panicked
the SM32 encoder. Fix: removed the SM < 70 guard, added SM-aware `emit_iadd` (IAdd2
for Kepler, IAdd3 for Volta+) and `emit_shl_imm` (OpShl for Kepler, OpShf for Volta+).
All f64 transcendentals now lower via MUFU seed + Newton-Raphson sequences on all
NVIDIA generations.

Additionally, `as_imm_not_i20`/`as_imm_not_f20` in the IR source encoder now gracefully
fall back when source modifiers are attached to immediates (copy propagation artifact),
instead of asserting.

**QMD v5.0**: Blackwell (SM120+) uses a 384-byte QMD layout vs 256-byte for pre-Hopper.
Implemented in `coral-driver::nv::qmd::build_qmd_v50()`, dispatched via `build_qmd_for_sm()`.

**Vendor wgpu dispatch validated**: RTX 5060 via Vulkan — Wilson plaquette and sum
reduction run correctly through wgpu.

**validate_pure_gauge integration**: 16/16 checks pass including sovereign compile on
all three GPU generations.

**10 HMC pipeline shaders**: `wilson_plaquette_f64`, `sum_reduce_f64`,
`cg_compute_alpha_f64`, `su3_gauge_force_f64`, `metropolis_f64`,
`dirac_staggered_f64`, `staggered_fermion_force_f64`, `fermion_action_sum_f64`,
`hamiltonian_assembly_f64`, `cg_kernels_f64`.

### RTX 5060 Sovereign Dispatch LIVE (April 19, 2026 — Exp 176+)

**Full sovereign VFIO dispatch on RTX 5060 (SM120/Blackwell)**. Four hardware-level
bugs fixed in coralReef Iter 85:

| Bug | Fix |
|-----|-----|
| f64 division: `MUFU.RCP64H` returns 0 on SM120 | F2F(f64→f32) + MUFU.RCP + F2F(f32→f64) seed, 2 Newton-Raphson iterations |
| f64 sqrt: `MUFU.RSQ64H` returns 0 on SM120 | F2F(f64→f32) + MUFU.RSQ + F2F(f32→f64) seed, 2 Newton-Raphson iterations |
| `@builtin(num_workgroups)`: S2R NCTAID returns [0,0,0] on SM120 | LDC c[7][0/4/8] from driver constants CBUF |
| Semaphore fence ordering | SET_REPORT_SEMAPHORE on compute engine subchannel (not PBDMA) |

UVM write access: `gpu_mapping_type = 1` (ReadWriteAtomic). QMD v5.0 completeness:
GRID_RESUME fields, SM_CONFIG_SHARED_MEM_SIZE, QMD_GROUP_ID = 0x1f.

### GPU Solve Tighten and Refactor (April 27, 2026)

**coralReef coral-driver**: The monolithic `vfio_compute/init.rs` (5466 LOC) was split
into 11 focused modules, each under 1200 LOC:

| Module | LOC | Responsibility |
|--------|-----|---------------|
| `gr_bar0.rs` | 214 | Firmware-blob-driven BAR0 register writes |
| `warm_channel.rs` | 338 | Warm falcon restart and FECS channel init |
| `kepler_cold.rs` | 425 | Kepler cold-boot (PRI ring → clocks → FECS) |
| `kepler_warm.rs` | 1183 | Warm Kepler GR init |
| `kepler_recovery.rs` | 223 | Cold recovery after bus reset |
| `kepler_fecs_boot.rs` | 1687 | FECS/GPCCS firmware upload and boot |
| `pmu.rs` | 176 | PMU falcon firmware boot |
| `pgob.rs` | 174 | PGOB power gating control |
| `pri.rs` | 321 | PRI ring management |
| `quiesce.rs` | 66 | Engine quiesce before teardown |
| `vbios_devinit.rs` | 561 | VBIOS DEVINIT script interpreter |

Shared abstractions extracted:
- `write_kepler_hub_station_params()` deduplicated across 3 files
- `PGOB_POWER_STEPS` table deduplicated in `pgob.rs`
- Dead code removed: `kepler_pclock_pre_init`, `kepler_pri_station_probe`
- `kepler_csdata.rs`: visibility narrowed to `pub(crate)`, debug_assert for xfer==0
- `hardware_guard.rs`: named constants (`PMC_ENABLE`, `PGRAPH_BIT`, `DEAD_SENTINEL`)

**hotSpring barracuda**:
- IPC dedup: shared `primal_bridge::jsonrpc_request()` envelope builder
- GPU module DRY: `open_from_adapter_inner()`, `summarize_tiers()`, `finish()` extracted
- Experiment bin hygiene: 6 bins use `HOTSPRING_BDF` env var, exp154/158 cross-referenced
- `#[allow(dead_code)]` replaced with `#[expect(dead_code, reason="...")]`

Both repos: `cargo fmt` clean, `cargo clippy -- -W clippy::pedantic -W clippy::nursery` pass.

### nvidia-470 Binary Analysis (April 2026)

Static disassembly of `nv-kernel.o_binary` from nvidia-470.256.02 revealed the
proprietary driver uses a simpler PGOB sequence than Nouveau:

- **PSW-only at `0x10a78c`**: bits 0 (trigger) and 1 (state). No `0x0205xx` power
  domain steps. Functions `_nv029216rm` (ungate) and `_nv029114rm` (gate).
- **Implemented**: `nvidia470_pgob_disable()` / `_enable()` in `coral-driver/pgob.rs`.
- **Tried first** in `kepler_warm.rs` before Nouveau fallback.
- **Result**: PSW writes are no-ops when PMU is halted (no firmware). Nouveau's
  `0x0205xx` steps succeed but GPCs remain absent from PRI ring (`pri_gpc_cnt=0`).

Root cause narrowed to **PRI ring GPC enrollment** — the GPCs aren't just
power-gated, they're absent from the PRI routing table entirely.

### Warm-Catch Breakthrough (Exp 188-190, May 2026)

The PRI ring / PGOB block was bypassed entirely by a different strategy:
temporarily load a **binary-patched `nouveau.ko`** that has its teardown
functions NOP'd, allow it to train memory and initialize GPCs, then swap
back to `vfio-pci` before nouveau tears anything down.

**Why it works**: `nouveau` contains battle-tested firmware loading and memory
training code for each GPU generation. By patching 4 teardown functions
(`gf100_gr_fini`, `nvkm_pmu_fini`, `nvkm_mc_disable`, `nvkm_fifo_fini`) to
`return 0` via machine-code NOP, the driver initializes everything — GDDR5 on
K80, FECS via ACR/SEC2 on Titan V — but when unbound, it cannot tear down what
it built. The warm state persists across the `vfio-pci` rebind.

**K80 (GK210) — GAP-HS-076 RESOLVED**:
- Patched nouveau recognizes GK210 (requires upstream one-line fix: `case 0x0f2`)
- Trains 12 GiB GDDR5, initializes 5 GPCs / 6 TPC per GPC
- Post-rebind: PMC_ENABLE = 0xfc37b1ef (pop=22), FECS_MC = 0x00060005 (running)

**Titan V (GV100) — GAP-HS-073 RESOLVED**:
- Patched nouveau loads ACR/SEC2 firmware, brings up FECS
- FECS_MC = 0x0c060006 (RUNNING), PGRAPH enabled, 1 GPC active
- PMU absence is non-fatal (Volta ACR chain bypasses PMU)

**RTX 5060 (GB206)**: Already sovereign (12/12 dispatch PASS). No warm-catch needed.

### Sovereign Rust Evolution — From Jelly Strings to Pure Primals

The warm-catch pipeline was initially proven via shell scripts and Python
("jelly strings"). These have been elevated to pure Rust in `coralReef`:

| Component | Jelly String | Pure Rust Replacement |
|-----------|-------------|----------------------|
| ELF binary patcher | `patch_nouveau_teardown.py` | `coral-driver/src/tools/elf_patcher.rs` (`KmodPatcher`, `object` crate) |
| K80 warm-catch | `k80_warm_catch.sh` | `coralctl warm-catch <BDF> --memory-type gddr5` |
| Titan V warm-catch | `titanv_warm_handoff.sh` | `coralctl warm-catch <BDF> --memory-type hbm2` |
| Warm state probe | inline shell reads | `coral-driver/src/vfio/warm_probe.rs` (`WarmStateSnapshot`) |
| Orchestration | scripts + manual timing | `coral-ember/src/ipc/handlers_warm_catch.rs` (`ember.warm_catch` RPC) |
| Pre-check | ad-hoc register reads | `sovereign_init.rs::warm_catch_pre_check()` |

The pure Rust pipeline is era-aware: `MemoryType::Gddr5` settles 10s,
`MemoryType::Hbm2` settles 12s, `MemoryType::Gddr6` settles 8s.
`ModuleCleanupGuard` (RAII) ensures stock `nouveau.ko` restoration even on
panic. `--dry-run` mode validates the patching without loading.

Original scripts archived in `scripts/archive/` as fossil record.

### Three-GPU Sovereign Status (May 2026)

| GPU | Generation | Memory | Warm-Catch | Sovereign Init | Compute Dispatch |
|-----|-----------|--------|-----------|----------------|-----------------|
| RTX 5060 | GB206 / SM120 | GDDR6 | Not needed | ✅ Direct VFIO | ✅ 8/8 QCD/HMC/MD |
| Titan V | GV100 / SM70 | HBM2 | ✅ `coralctl warm-catch` | ✅ FECS RUNNING | Next: dispatch validation |
| Tesla K80 | GK210 / SM35 | GDDR5 | ✅ `coralctl warm-catch` | ✅ GPCs active | Next: dispatch validation |

### Vendor-Agnostic BootPipeline (Exp 198, May 2026)

The sovereign boot pipeline has been abstracted into a vendor-agnostic trait
in `toadstool-cylinder/src/hardware.rs`:

```rust
pub trait BootPipeline: Send + Sync + Debug {
    type ProbeResult: Debug + Clone;
    type InitResult: Debug + Clone;
    fn probe(&self, bar: &dyn RegisterAccess) -> Result<Self::ProbeResult, DriverError>;
    fn is_warm(&self, probe: &Self::ProbeResult) -> bool;
    fn devinit(&self, bar: &dyn RegisterAccess, probe: &Self::ProbeResult) -> Result<Self::InitResult, DriverError>;
    fn engine_init(&self, bar: &dyn RegisterAccess, probe: &Self::ProbeResult) -> Result<(), DriverError>;
    fn verify(&self, bar: &dyn RegisterAccess) -> Result<bool, DriverError>;
}
```

Three implementations proven:

| Pipeline | GPU | Warm Detect | Cold Path | Tests |
|----------|-----|-------------|-----------|-------|
| `KeplerInit` | GK210 (K80) | PMC_ENABLE + PTIMER | via `InitPipeline` (VBIOS DEVINIT) | 7 existing + BootPipeline |
| `VoltaInit` | GV100 (Titan V) | PMC_ENABLE + PTIMER | via `InitPipeline` (staged SovereignInit) | 7 existing + BootPipeline |
| `VegaInit` | Vega 20 (MI50) | GRBM_STATUS + SRBM_STATUS | stub (Unsupported) | 8 new with FakeBar mock |

`DeviceTopology` replaces NVIDIA-specific multi-die models:

```rust
pub struct DeviceTopology {
    pub name: String,
    pub functions: Vec<DeviceFunction>,  // one per PCIe function/die
    pub shared_firmware: Option<Vec<u8>>,
}
```

This lets K80 (2 GK210 dies) and AMD chiplet designs share the same
vocabulary. The `single()` / `dual()` / `with_firmware()` builders
cover the common cases without boilerplate.

**VBIOS interpreter fixes** resolved the K80 Script 1 parse failure:
- Opcode 0x50 (`INIT_IO_RESTRICT_PROG`): stride corrected from `4+count*2` to `11+count*4`
- Opcode 0x88 (`INIT_RAM_RESTRICT_ZM_REG_GROUP`): added missing handler
- `ram_restrict_group_count()`: fixed to dereference M table pointer
- Opcode 0x70 (`INIT_EON`): added end-of-nested-condition complement

### Next Steps

1. **K80 cold boot via VBIOS DEVINIT replay**: VBIOS ROM extracted (0x10000 bytes). Interpreter fixes proven. Need proper VFIO device open (K80 currently bound to vfio-pci — BAR access requires iommufd FDs, not sysfs resource0).
2. **Titan V real GspBridge**: warm-catch preserves FECS — need real GspBridge over coralReef IPC or warm-handoff FECS state to complete compute dispatch.
3. **Cross-vendor BootPipeline validation**: VegaInit stub is tested with FakeBar — needs real AMD hardware to validate GRBM_STATUS warm detection.
4. **BootPipeline → neuralAPI**: expose `BootPipeline::probe` / `verify` as `sovereign.probe` / `sovereign.verify` JSON-RPC methods via toadStool's server, enabling biomeOS to orchestrate boot sequences across heterogeneous GPU fleets.
5. **Upstream primal absorption**: `BootPipeline` + `DeviceTopology` are candidates for toadStool's public API surface — any spring that needs device-level boot orchestration gets it for free.
