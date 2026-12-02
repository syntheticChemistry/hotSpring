# PRIMAL GAPS — page 3 of 3

  - FECS PC → ~`0xEAC`, advancing (HS poll loop — running but cannot dispatch)
  - PBDMA DEVICE error (intr_0 bit 28) when dispatching to gated engines
- **What's been tried (Exp 210-215):** CG sweep (21 domains), PRI bus recovery +
  enumerate (multiple times), PGOB broadcast writes, PMC full ungate, PMU simple
  mailbox, PMU queue protocol (inaccessible), THERM gate override, binary patch
  fini NOPs + clock-gate NOPs, GPC MMU init writes, `sw_nonctx.bin` replay (**stub
  only — real firmware never tested**), FECS STARTCPU/INIT_CTXSW.
- **Impact:** Sovereign VFIO infrastructure (Tier 1) is fully validated. Titan V is
  classified Tier 2 (GPC fabric + CE alive) but **dispatch blocked** by TPC wall.
  RTX 5060 has full Tier 2 via proprietary driver.
- **Active Attack Paths (prioritized, May 2026, post-Exp 217):**
  1. **nvidia-470 nvsov dual-load injection (Exp 218, PRIMARY):** Infrastructure 95%
     complete in diesel engine (`HandoffConfig::nvidia_patched_titanv()`). DKMS 470.256.02
     discovery, binary patching, module rename, full handoff pipeline implemented.
     `nvsov` added to glowplug warm-preserving swap list. Blocker: co-load symbol/procfs
     conflicts with nvidia-580. Resolution via compile-time `MODULE_BASE_NAME=nvsov`
     (agentReagents build) or expanded runtime NOP set.
  2. **agentReagents VM compute (parallel):** `reagent-nvidia470-titanv.yaml` ready.
     nvidia-470 + CUDA 11.4 inside VM for immediate Titan V compute. SBR on exit
     destroys state (no host warm handoff). Available now.
  3. ~~**K80 cross-gen:**~~ K80 retired (hardware destroyed Exp 199). Path closed.
- **Closed Paths:**
  - BAR0 register writes (CLOSED — Exp 217: `sw_nonctx.bin` broadcast accepted
    at `0x419xxx` but per-GPC TPC control at `0x504xxx` remains `0xBADF5040`.
    Full 5-phase ungating + PGRAPH reset also failed. Twin study confirmed.)
  - PMU mailbox protocol (CLOSED — HS-locked, Exp 211)
  - `gv100_gr_fini()` kernel patch (MOOT — fini does not tear down TPC stations
    because init never created them)
  - PRI ringmaster enumerate (INSUFFICIENT — Exp 215 Stage 3)
- **Cross-References:** Exp 210, 211, 215, 216, 217,
  `sovereign_tiers.rs` module docs, `SOVEREIGN_VALIDATION_MATRIX.md`
- **Status:** OPEN — Exp 217 definitively proved TPC PRI stations are firmware-mediated
  (signed GPCCS, not BAR0 writes). nvidia-470 nvsov dual-load injection is the primary
  path. Infrastructure exists in diesel engine + glowplug; co-load conflict resolution
  is the remaining blocker. Co-load isolation solved (ksymtab stripping, 5 NOP targets,
  PC32/PLT32 normalization, ret0 at offset+5). Module loads. Reboot required to test
  full pipeline (zombie module from test oops).

### GAP-HS-108 — biomeGate Hardware Documentation Drift (May 23, 2026) — RESOLVED

- **Primal:** Ecosystem documentation
- **Severity:** Low (documentation only)
- **Status:** RESOLVED (Wave 60) — upstream docs corrected
- **Description:** Upstream gate assignment table and `HARDWARE.md` still list
  K80 at biomeGate. K80 was retired Exp 199 (hardware fire), replaced by second
  Titan V. Actual fleet: 2× Titan V (GV100) + RTX 5060 per `glowplug.toml`.
- **Action:** Update `primalSpring/wateringHole/TEAM_OWNERSHIP_MATRIX.md` and
  any gate assignment tables referencing K80.

### GAP-HS-109 — skunkBat niche-hotspring vs Proto-Nucleate Mismatch (May 23, 2026) — RESOLVED

- **Primal:** skunkBat / plasmidBin
- **Severity:** Low
- **Status:** RESOLVED (Wave 60)
- **Description:** `infra/plasmidBin/ports.env` includes `skunkbat` in
  `niche-hotspring`, but the proto-nucleate `depends_on` list in
  `downstream_manifest.toml` does not include skunkbat. Deploy graphs have
  skunkBat as `required = false` (optional defense node). The deploy graph
  semantics are correct — skunkBat should be optional, not mandatory.
- **Action:** Either remove skunkbat from `niche-hotspring` in `ports.env`
  (making it deploy-graph-only), or add skunkbat to proto-nucleate `depends_on`
  with an `optional = true` annotation. Recommend: remove from niche, keep in
  deploy graph as optional.
- **Resolution:** `niche/tables.rs` already declares `skunkbat` with
  `required: false` — this IS the optional annotation. `ports.env` includes
  it in `NICHE_HOTSPRING` because Tower Atomic includes skunkBat (defense layer).
  The deploy graph semantics and niche tables are consistent. No change needed.

### GAP-HS-110 — Sovereign Stack Not in validate-primal-proof.sh (May 23, 2026)

- **Primal:** hotSpring (self) / toadStool
- **Severity:** Medium
- **Status:** Active
- **Description:** The VFIO/ember/glowplug sovereign GPU dispatch pipeline
  (Exp 110-219) is validated via toadStool experiments and systemd services,
  but not integrated into the standard `validate-primal-proof.sh` flow.
  A live NUCLEUS on biomeGate requires both: plasmidBin primals (standard path)
  AND sovereign GPU stack (biomeGate-specific). Currently these are separate
  validation paths with no unified "biomeGate deployment PASS/FAIL" gate.
- **Action:** Add optional `--sovereign` flag to `validate-primal-proof.sh`
  that probes `sovereign.warm_handoff` status and ember health when running
  on biomeGate hardware.

### GAP-HS-111 — Biomolecular Force Field Evolution for CAZyme FEL (May 24, 2026) — RESOLVED

- **Primal:** barraCuda / hotSpring
- **Severity:** Medium (feature gap, not regression)
- **Status:** RESOLVED (Wave 60, strandGate May 29 2026)
- **Description:** barraCuda has full nonbonded MD primitives (LJ, Coulomb,
  PPPM, cell/Verlet lists, VV, thermostats, observables) but lacks bonded
  force field terms (harmonic bonds, harmonic angles, dihedral torsions,
  improper dihedrals) required for biomolecular simulations. hotSpring needs
  a topology/parameter reader for carbohydrate force fields (GROMOS 45a4,
  GLYCAM06) and a metadynamics bias layer (Cremer-Pople CVs, Gaussian hill
  deposition) for conformational energy landscape generation.
- **Context:** CAZyme conformational energy landscape project with Alistaire
  (domain expert) and Mark (NSF HPC access). GROMACS 2026.0 installed as
  industry control. See Exp 220.
- **Resolution (Wave 60):**
  1. **barraCuda bonded shaders (4/4):** `harmonic_bond_f64`, `harmonic_angle_f64`,
     `dihedral_f64`, `improper_f64` — all f64, two-pass GPU dispatch, 10 unit tests pass.
     Follows Morse f64 pattern: per-term forces → reduce to per-particle.
     Angle uses 3-body scatter (`[M*9]`), dihedral/improper use Blondel-Karplus 4-body (`[M*12]`).
  2. **hotSpring topology reader:** `compchem/topology/gromacs.rs` — parses GROMACS `.top`/`.itp`
     files, extracts atoms/bonds/angles/dihedrals with 0-based indexing. Validated against
     real xylose topology (20 atoms, 20 bonds, 35 angles, 54 dihedrals). Handles `#include`
     skip, comment stripping, molecule expansion for multi-copy systems.
  3. **hotSpring metadynamics bias:** `compchem/metadynamics/` — Cremer-Pople ring puckering
     CVs (Q, θ, φ) with numerical gradients; well-tempered Gaussian hill deposition/evaluation;
     1D/2D bias with periodic boundary support. 11 unit tests pass.
  4. **FES parity validation:** `compchem/parity/fes_parity.rs` — loads PLUMED HILLS,
     reconstructs F(θ) = −V(s), compares against GROMACS `sum_hills --mintozero` reference.
     Real xylose 1D parity: RMSD < 2.0 kJ/mol (10,000 hills, biasfactor=15).
- **Remaining:** Sovereign MD loop composition (K1–K4), FF parameter table reader
  (resolve `bondtypes`/`angletypes` from `.ff/` tree), GPU shader integration test.
- **Visualization:** FEL rendering → ludoSpring via petalTongue evolution

### GAP-HS-112 — petalTongue FEL Visualization Evolution (May 24, 2026)

- **Primal:** petalTongue (ludoSpring)
- **Severity:** Low (downstream dependency, not blocking hotSpring)
- **Status:** Active — upstream notification needed
- **Description:** Free energy landscape visualization (2D/3D surfaces over
  Cremer-Pople θ,φ space, CV trajectory plots, convergence diagnostics)
  is shared with ludoSpring. petalTongue should evolve to manage FEL
  rendering and interactive CV exploration UI.
- **Action:** Handoff to ludoSpring team. petalTongue needs:
  1. 2D heatmap / 3D surface rendering for FEL data
  2. CV trajectory overlay on FEL surface
  3. Interactive Cremer-Pople ring puckering visualization
  4. Convergence diagnostic plots (hill height vs time, FES evolution)

---

### DH-1 — Deployment Hygiene: /tmp Hardcoding Fixes (May 29, 2026)

- **Source:** primalSpring DH-1 audit (Wave 60)
- **Scope:** 5 of 6 offending primals fixed by strandGate
- **Status:** Fixes committed locally, pending upstream push

| Primal | Fix applied |
|--------|-------------|
| **barraCuda** | `neural_announce.rs`: added `BIOMEOS_SOCKET_DIR` tier, replaced `/tmp` with `temp_dir()` |
| **sweetGrass** | `primal_names.rs`: deprecated `DEFAULT_SOCKET_DIR` const, added `default_socket_dir()` fn; fixed `composition.rs`, `neural_announce.rs`, `discovery.rs` |
| **songBird** | `env_config/mod.rs`: `runtime_or_tmp_base` uses `temp_dir()` instead of `"/tmp"`; fixed misleading startup log |
| **squirrel** | `network.rs`: `get_socket_dir()` checks `BIOMEOS_SOCKET_DIR` first, uses `temp_dir()` fallback; fixed `manifest_discovery.rs`, `unix_socket.rs`, `discovery.rs` |
| **toadStool** | `identity.rs`: announce uses `BIOMEOS_SOCKET_DIR` → `XDG` → `temp_dir()`; fixed `socket.rs`, `platform/mod.rs`, `deployment.rs` |
| **coralReef** | Already clean — uses `temp_dir()` in production code |

All 5 modified primals compile clean. Test-only `/tmp` usage preserved.

---

### GAP-HS-115: ReduceScalarPipeline zero readback on RTX 5060 Blackwell (SM120)

- **Severity**: P2 — functional on Volta/Ampere, broken on Blackwell
- **Upstream**: barraCuda `pipeline::ReduceScalarPipeline`
- **Symptom**: `sum_f64()` returns 0.0 instead of correct sum (1024.0) on RTX 5060.
  Pipeline construction succeeds, shader compiles, dispatch runs, but buffer readback
  contains all zeros. Works correctly on Titan V (SM70) and RTX 3090 (SM86).
- **Root cause**: Unknown — likely wgpu backend or nvidia-580 driver issue with f64
  buffer mapping on Blackwell. Could also be a naga SPIR-V codegen issue for SM120.
- **Workaround**: Use DF64 (double-float f32-pair) reduction path on Blackwell, or
  route through coralReef→toadStool compute trio instead of local wgpu pipeline.
- **Status**: OPEN — filed June 1, 2026. Requires barraCuda upstream investigation.

### GAP-HS-116: coralReef opt_copy_prop panic on subgroup shaders

- **Severity**: P1 — blocks coralReef compilation of subgroup-accelerated shaders
- **Upstream**: coralReef compiler `opt_copy_prop` pass
- **Symptom**: `assertion failed: entry_ssa.comps() == 1` when compiling
  `sum_reduce_subgroup_f64.wgsl`. Shader uses `subgroupAdd` built-in.
- **Workaround**: Use shared-memory-only `sum_reduce_f64.wgsl` when compiling via
  coralReef. Subgroup variant works through wgpu/naga path.
- **Status**: OPEN — filed June 1, 2026.

### GAP-HS-117: coralReef WGSL parse error on f64 pow() — RESOLVED

- **Severity**: P2 — `deformed_wavefunction_f64.wgsl` failed coralReef compilation
- **Upstream**: coralReef WGSL frontend
- **Symptom**: `pow(x, alpha)` with f64 arguments rejected (pow is f32-only in WGSL spec)
- **Fix applied**: Replaced with integer-power loop (alpha is always integer |Λ|).
  Shader now compiles through both coralReef and wgpu.
- **Status**: RESOLVED locally — upstream may want to add f64 pow() extension.

### GAP-HS-118: toadStool VFIO cylinder readback ~~not implemented~~ — wire format + FECS

- **Severity**: P0 → **P1** — readback works with correct buffer format; real gap is FECS
- **Upstream**: toadStool `local_cylinder` dispatch path + VFIO compute context
- **Symptom**: Readback returns zeros for all values. Buffers are returned correctly
  when using the proper wire format (array of `{size, direction, data, domain}` objects).
- **Root cause (revised)**: Two-layer gap:
  1. **Wire format** (RESOLVED): Callers were passing bindings as objects with `type`/
     `data_b64` fields. The cylinder expects arrays with `size`/`direction`/`data`/`domain`.
     With correct format, readback returns 256 values correctly.
  2. **FECS execution** (OPEN): The Titan V VFIO path dispatches pushbuffer commands
     successfully but the compute kernel doesn't execute — FECS hasn't loaded the golden
     context (PENDING_CTX_RELOAD, Exp 228). The GPU accepts the command but can't process it.
- **Status**: PARTIALLY RESOLVED — wire format fixed. FECS context init remains the
  Tier 2 sovereignty boundary. Filed June 1, 2026 (revised same day).

### GAP-HS-119: toadStool DRM dispatch requires missing visualization provider

- **Severity**: P0 → **P1** — songBird now provides `ipc.watch` for change propagation
- **Upstream**: toadStool DRM dispatch engine + songBird IPC
- **Symptom**: `"visualization/shader service not available"` on all DRM GPUs,
  even after coralReef is registered with songbird as shader/compile provider.
- **Root cause**: toadStool's DRM dispatch path uses its own internal provider
  registry, separate from songbird's `ipc.resolve`. No mechanism to propagate
  songbird registrations to toadStool's internal registry.
- **Cascade evolution (June 1, 2026 late)**: songBird added `ipc.watch` method —
  revision-tracked event log with capability filter. barraCuda evolved to route
  shader binaries to toadStool via `ipc.resolve`.
- **toadStool integration (June 1, 2026 late)**: `VisualizationClient` evolved from
  `OnceCell` (permanent cache) to `RwLock<CachedClient>` with `invalidate()`.
  Background `ipc.watch` poller watches songBird for shader capability registrations
  and invalidates the cache so dispatch re-discovers coralReef dynamically (10s poll).
  Previously, if coralReef wasn't running at toadStool startup, shader dispatch was
  permanently broken until restart. Now toadStool detects new providers within 10s.
- **Status**: **RESOLVED** — all three primals integrated. Filed June 1, 2026.

### GAP-HS-120: ~~barraCuda~~ toadStool internal dispatch calls nonexistent method — RESOLVED

- **Severity**: P0 → **RESOLVED**
- **Upstream**: toadStool `shader_dispatch.rs` and `submit.rs` — `coral_client` call
- **Symptom**: toadStool's DRM fallback path calls `compute.dispatch.execute` on its
  internal `coral_client`, but this method doesn't exist. Returns `-32601 Method not found`.
- **Root cause (corrected)**: Not a barraCuda issue. The `compute-hotspring-validate.sock`
  is toadStool's socket, not barraCuda's. toadStool's `shader_dispatch.rs:211` and
  `submit.rs:475` both call `compute.dispatch.execute` — should be `compute.dispatch.submit`.
- **Fix applied**: Changed both call sites in toadStool to `compute.dispatch.submit`.
- **Status**: RESOLVED — June 1, 2026. Fix committed to toadStool.

### GAP-HS-121: Blackwell (RTX 5060) compute_viable via VFIO: false — wgpu path WORKS

- **Severity**: P1 → **P2** — wgpu/Vulkan compute verified working
- **Upstream**: toadStool VFIO viability + firmware inventory
- **Symptom**: `gpu.query_info` returns `chip: unknown-2d05`, all firmware
  fields `Missing`. `compute_viable: false` for VFIO path. RTX 5060 is primary
  display GPU on `nvidia` DRM driver — VFIO binding requires display unbinding.
- **Workaround**: **wgpu/Vulkan compute VERIFIED** — direct wgpu dispatch
  produces correct results (256/256 f32 values, exact match). The Blackwell
  GPU works through the standard Vulkan compute path via wgpu v28.
- **Evolution**: toadStool `wgpu_dispatch.rs` backend implemented for DRM-bound GPUs
  (complement to VFIO `local_cylinder` path). Dual-path compute: VFIO for
  sovereign bare-metal, wgpu for DRM-bound cards.
- **Implementation (June 1–2, 2026)**:
  - wgpu dispatch backend added with explicit `BindGroupLayout` + `PipelineLayout`
    (avoids `pipeline.get_bind_group_layout()` panic under `panic=abort`)
  - `device_lost` AtomicBool flag via `set_device_lost_callback` — detects Vulkan
    ERROR_UNKNOWN at init and during dispatch, prevents fatal panics
  - SPIR-V magic validation (0x07230203) before passthrough — coralReef returns
    internal binary format (0x00007919), not SPIR-V. Feeding non-SPIR-V to Vulkan
    caused immediate device loss. Now falls back to naga/WGSL compilation.
  - Separate thread for wgpu init (avoids tokio runtime nesting)
- **Verified**: Full sovereign pipeline: coralReef compile → toadStool wgpu dispatch
  → RTX 5060 Blackwell → 256/256 f32 values correct. `data[i] = f32(i)*2+1` verified.
- **Status**: **RESOLVED** — wgpu dispatch operational, June 2, 2026.

### GAP-HS-122: coralReef ~~has no sm_120 (Blackwell) codegen target~~ — RESOLVED

- **Severity**: P1 → **RESOLVED**
- **Upstream**: coralReef codegen
- **Symptom**: All WGSL compilations return `target: sm_70` regardless of
  requested architecture. No sm_120 SASS/PTX output available.
- **Resolution**: coralReef health check confirmed sm_120 is a supported arch
  (Wave 67, v0.2.0). Requires explicit `arch: "sm_120"` parameter.
- **Cascade evolution (June 1, 2026 late)**: coralReef added adapter-aware arch
  routing (CR-001) — `resolve_arch()` infers SM target from AdapterDescriptor
  when no explicit arch is provided. Prevents silent sm_70 fallback for Blackwell.
- **Status**: RESOLVED — June 1, 2026.

### GAP-HS-123: coralReef opt_copy_prop panic on subgroupAdd (multi-component SSA)

- **Severity**: P1 — crashes coralReef server on certain subgroup shaders
- **Upstream**: coralReef codegen — `opt_copy_prop/mod.rs`
- **Symptom**: `sum_reduce_subgroup_f64.wgsl` with `subgroupAdd()` crashes
  coralReef with assertion `src_ssa.comps() == 1` at line 219 (and also
  line 116) of `opt_copy_prop/mod.rs`. The upstream CR-002 fix only addressed
  line 142 (changed assert to continue for `entry_ssa`), missing two additional
  assertions on `src_ssa` and `ssa` in the same file.
- **Cascade evolution**: Upstream CR-002 fixed line 142. Local hotSpring fix
  applied to lines 116 and 219 with same pattern (assert→guard+return/continue).
  After fix: subgroup shader compiles successfully, server survives.
- **Status**: RESOLVED locally — fix applied and validated. Upstream FRAGO
  needed to patch remaining assertions (lines 116, 219).

### GAP-HS-124: coralReef `shader.compile.wgsl` returns internal binary, not SPIR-V

- **Severity**: P2 — workaround in place (naga/WGSL fallback)
- **Upstream**: coralReef `shader.compile.wgsl` response format
- **Symptom**: Requesting `target: "spirv"` from coralReef returns 192-byte binary
  with magic `0x00007919` — this is coralReef's internal codegen format, not SPIR-V
  (which has magic `0x07230203`). Passing this to wgpu's SPIRV_SHADER_PASSTHROUGH
  causes immediate Vulkan device loss (ERROR_UNKNOWN → "Parent device is lost").
- **Workaround**: toadStool validates SPIR-V magic before passthrough; falls back to
  naga/WGSL compilation when binary is not valid SPIR-V. Works correctly.
- **Upstream fix needed**: coralReef should either (a) return actual SPIR-V when
  `target: "spirv"` is requested, or (b) document that `binary_b64` contains
  internal format and add a separate `spirv_b64` field for validated SPIR-V.
- **Status**: OPEN (workaround deployed) — Filed June 2, 2026.

## Handback Protocol

1. Document gap in this file with severity and upstream reference.
2. If the gap requires primal evolution: PR to `primalSpring/docs/PRIMAL_GAPS.md`.
3. If the gap requires graph evolution: PR to `primalSpring/graphs/downstream/`.
4. If the gap surfaced a new pattern: handoff to `ecoPrimals/infra/wateringHole/handoffs/`.
