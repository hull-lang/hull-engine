# Architecture & Layer Rules

`@hull-lang/engine` enforces strict module boundaries at compile time rather than by convention. Every `.hull` and `.ts` file belongs to one layer in an acyclic dependency graph.

## The `core -> parts -> game` DAG

```text
core/  <──  parts/  <──  game/
```

| Layer | May import | Purpose |
| :--- | :--- | :--- |
| **`core`** | `core` only | Universal slab layout, 3D spatial physics, deterministic SoA CSR fact-graph (`core/fact_graph.hull`, `core/host/fact_graph.ts`), 5-mode camera, GPU frustum culling, render targets, debug lines, mesh codecs, host runtime, micro-bench/parity harness (`core/host/bench.ts`), and CLI inspector. Zero genre assumptions. |
| **`parts`** | `core`, `parts` | Optional drop-in systems (`atmosphere`, `water`, `particles`, `nn` — MLP, damped online adaptation, DyT + Householder orthogonal cell, `net`) with typed presets and per-frame overrides. Games pay zero cost for unused parts. |
| **`game`** | `core`, `parts` (optional), `self` | Game-specific rules, entities, UI, art direction, and custom shaders composed over engine `@shared fn` helpers. |

Two compilers enforce this graph on every check:

1. **Zig Hull compiler (`.config.hull`)**: `[layers]` validates every `.hull` `use` statement during `hull check`.
2. **TypeScript project references (`tsconfig.core.json`, `tsconfig.parts.json`, `tsconfig.json`)**: `bun run typecheck` (`tsc -b --force`) rejects illegal cross-layer TypeScript imports and emits `.d.ts` declarations into `dist/types/`.

```hull
// .config.hull
config {
  strict: true
  layers {
    layer core { dir: "core", allow: ["core"], deny_libs: ["libs/hull-3d", "libs/hull-physics"] }
    layer parts { dir: "parts", allow: ["core", "parts"], deny_libs: ["libs/hull-3d", "libs/hull-physics"] }
    layer fixture_arena { dir: "tests/fixtures/arena", allow: ["core", "self"], deny_libs: ["libs/hull-3d", "libs/hull-physics"] }
    layer fixture_cove { dir: "tests/fixtures/cove", allow: ["core", "parts", "self"], deny_libs: ["libs/hull-3d", "libs/hull-physics"] }
  }
}
```

## Package Exports

`package.json` exposes both raw `.hull` sources and typed TypeScript modules so external consumers can import `.hull` modules without wildcard shadowing:

```json
{
  "exports": {
    "./core/*.hull": "./core/*.hull",
    "./parts/*.hull": "./parts/*.hull",
    "./core/*": {
      "types": "./dist/types/core/*.d.ts",
      "default": "./core/*.ts"
    },
    "./parts/*": {
      "types": "./dist/types/parts/*.d.ts",
      "default": "./parts/*.ts"
    }
  }
}
```

Because `./core/*.hull` and `./parts/*.hull` precede the `./core/*` wildcards, both Node/Bun resolution and `@hull-lang/vite` resolve `@hull-lang/engine/core/slab.hull` and `@hull-lang/engine/parts/water/ocean.hull?render` directly from `node_modules`.

## Core Invariants

### 1. Zero hand-written `.wgsl`
Every GPU compute and render shader in `@hull-lang/engine` is authored in `.hull` (`@compute`, `@vertex`, `@fragment`, `@shared fn`) and compiled via `.hull?compute` or `.hull?render`.
- Layout sizes (`STRUCT_SIZES`), table offsets (`GPU_TABLES`), entry points (`ENTRY_POINTS`), and bind-group layouts (`ENTRY_BINDINGS`) come straight from the compiler—never hardcoded magic byte offsets.
- Every shader passes offline `hull check --wgsl` and Naga cross-backend validation (SPIR-V, MSL, HLSL).

### 2. Authoritative vs. `@ephemeral` memory
Simulation tables in `core/slab.hull` and `parts/` split into two classes:
- **Authoritative tables** (`Clock`, `Input`, `Camera`, `Transforms`, `Colliders`, `Contacts`, `WaveParams`, `BuoyancyParams`, `AgentObs`, `Episode`): included in `hull_slab_hash()` and preserved across deterministic rollback/replay.
- **`@ephemeral` tables** (`SoundEvents`, `VfxSpawns`, `DebugDraws`, `RayHit`, `BuoyancyOut`, `FloatBodyOut`): excluded from `hull_slab_hash()` so one-frame audio/VFX/debug rings and scratch outputs never pollute determinism hashes.

### 3. Transactional GPU allocation and `0/0/0` leaks
Every GPU factory (`createCoreRenderTargets`, `createGpuFrustumCuller`, `createDebugLinePass`, `createSkyPass`, `createOceanPass`, `createGpuParticlePool`, `createParticleRenderPass`) tracks owned buffers/textures during construction and destroys all previously allocated handles if any step throws. Every factory exposes an idempotent `dispose()` method verified under `installCoreGpuLeakGuard` (`0` leaked buffers, `0` leaked textures, `0` leaked query sets).

### 4. Zero per-frame hot-path allocations
Camera math (`computeCameraViewProj`, `mat4InvertInto`, `screenToWorldRayInto`), frustum extraction, uniform uploads, `SlabRuntime.snapshotInto`, `SnapshotRing`, `NetTimingController.updateClock`, and `FixedStepAccumulator` all write into caller-supplied or preallocated typed arrays to keep 120 Hz pacing free of GC stalls.

### 5. Compile-time table capacity sizing (`.config.hull` `capacities`)
Every core and part `.hull` loop, bounds check, GPU shader, and TypeScript host (`core/slab.hull`, `core/surface.hull`, `core/physics.hull`, `core/render/cull.{hull,ts}`, `core/render/debug.{hull,ts}`, `parts/particles/{pool,render}.{hull,ts}`) reads `.cap` / `GPU_TABLES.*.capacity` / `HULL_LAYOUT.tables.*.capacity` rather than hardcoded capacity literals. Consuming games can scale engine tables up or shrink them down (e.g. for tighter rollback snapshots and lower RAM) in `.config.hull` via `capacities { Transforms: 128, SurfaceMaterials: 512, ... }` with Hull `0.7.0+` (keep `ring` tables and `VfxParticles` power-of-2, and keep `CullVisible` capacity `>=` the culled input table `Transforms` or `CullItems`).
