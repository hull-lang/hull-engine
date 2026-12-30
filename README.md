# `@hull-lang/engine`

> [!WARNING]
> **Early beta — very unstable.** `@hull-lang/engine` is under active development. Slab layouts, presets, and TypeScript APIs may change without notice.

**`@hull-lang/engine`** is an opt-in, deterministic Struct-of-Arrays (SoA) game engine layer built on top of **[Hull](https://hull-lang.org)** (`hull 0.15.0`, `@hull-lang/sdk@^0.15.0`, `@hull-lang/vite@^0.15.0`). It gives humans and coding agents a shared simulation slab, 3D physics, a deterministic CSR fact-graph, a 5-mode camera, GPU frustum culling, First-Principles PBR + `hull-ntc` neural materials + pluggable shader hooks, drop-in sky/water/particle systems, rollback netcode, CPU/GPU `@tune` autotuning, headless kernel micro-bench/parity tooling, and deterministic neural primitives—with **zero hand-written `.wgsl` files** and **zero UI framework dependencies**.

Use Hull directly when you are building standalone shaders, simulations, CAD tools, or charts. Add `@hull-lang/engine` when you want reusable game infrastructure with strict architectural boundaries.

- **Flagship Example:** **[Helm & Hull](https://github.com/hull-lang/examples/tree/main/helm-and-hull)** ([Play Live](https://hull-lang.github.io/examples/helm-and-hull/)) — 3D stormy-seas naval combat (`1v1` & `4v4`) built externally on `@hull-lang/engine`, featuring 4-point wave buoyancy, GPU frustum culling, GPU compute particle VFX, and a Wasm SIMD128 micro-NN captain.

## Why `@hull-lang/engine`?

1. **One canonical SoA slab across CPU, GPU, and netcode.** `Clock`, `Input`, `Camera`, `Transforms`, `Colliders`, `Contacts`, and ephemeral event rings live in flat Wasm linear memory (`core/slab.hull`). Snapshots, rollbacks, hot-module reloads, and GPU uploads read the same byte layout with zero serialization boilerplate.
2. **Drop-in systems that bend without forks.** Start with one-call presets—`clear_day` to `space` skies, `calm` to `storm` oceans, GPU particles with optional kill planes, and 2D/isometric/3D/FPS/TPS cameras—then override any parameter per frame or compose your own `.hull` shaders over the engine's `@shared fn` math.
3. **Glass-box debugging built for agents.** Inspect any table row, mutate live state, fork parallel timelines, and diff exact memory cells from the terminal (`bun core/host/inspect.ts`) without attaching a browser debugger.
4. **Compiler-enforced architecture.** `.config.hull` (`[layers]`) and `tsc -b` project references enforce a strict acyclic graph (`core -> parts -> game`) so game logic never leaks back into reusable engine code.

## Start Building With an Agent

Install the Hull CLI and portable skills once:

```sh
curl -fsSL https://hull-lang.org/install.sh | sh
npx skills add hull-lang/skills
```

Then copy-paste any prompt below into your coding agent to get a playable WebGPU game running fast:

> **Sunny Island Explorer (3D Water + Buoyancy + Particles)**
> *"Create a 3D island boat/kayak game using Hull and `@hull-lang/engine`. Use `core/slab.hull` + `core/physics.hull` for rotated OBB docks and rocks, `parts/atmosphere/sky.ts` (`clear_day`), `parts/water/ocean.ts` (`calm`) + `buoyancy.hull` for floating physics, `parts/particles` for wakes and underwater bubbles (`killY: null`), and a `third_person` `CameraRig`. Verify with `hull check --budget`, `hull run --rollback-check`, and headless Dawn capture."*

> **Isometric Action Dungeon (Ortho Camera + OBB Collisions)**
> *"Build a fast isometric action arena with Hull and `@hull-lang/engine`. Use `core/slab.hull` + `core/physics.hull` for multi-height OBB walls and 3D raycast line-of-sight, `CameraRig` (`kind: "isometric"`), `screenToWorldRayInto` for cursor aiming, `createGpuFrustumCuller` for batched instancing, and `createDebugLinePass` for live hitbox toggles. Keep all shaders in `.hull?render`."*

> **2D Physics Arcade (Ortho2D + GPU VFX)**
> *"Build a 120 Hz 2D physics arcade game with Hull and `@hull-lang/engine`. Use `CameraRig` (`kind: "ortho2d"`), `core/physics.hull` for sphere/OBB collisions, `createGpuParticlePool` + `createParticleRenderPass` (`blendMode: "additive"`) for sparks and trails, `KeyboardState` + `createFixedStepAccumulator({ hz: 60 })`, and verify zero GPU leaks."*

> **Self-Play Bot Arena (Wasm SIMD128 Micro-NN + Rollback)**
> *"Build a deterministic 1v1 bot arena with Hull and `@hull-lang/engine`. Write observations into `parts/nn/rl_slab.hull` (`AgentObs[32]`, `Episode[1]`), drive bots with `createWasmMlpRunner` (`parts/nn/mlp_infer.hull`), add `SnapshotRing` rollback support, and verify bit-exact replay with `hull run --rollback-check` and `core/host/inspect.ts fork`."*

## Architecture at a Glance

```text
core/                 Minimal, domain-neutral primitives (depends only on core)
├── slab.hull         Canonical SoA tables: Clock, Input, Camera, Transforms, Colliders, Contacts, events
├── surface.hull      Domain-neutral physics + PBR surface material LUT (`SurfaceMaterials[256]`, open `flags` bitmask)
├── physics.hull      3D OBB raycasts, sphere overlaps, 3D solid collisions, clearance, opt-in circle bounds
├── spatial.hull      Rollback-safe O(1) deterministic SoA 2D/3D uniform spatial hash grid (`SpatialBuckets`, `SpatialHits`)
├── fact_graph.hull   Deterministic zero-forgetting SoA CSR fact-graph (`O(1)` tombstones, exact lookup, IDF-weighted PPR)
├── render/           5-mode CameraRig, 3-pass GPU frustum culler, MSAA targets, debug lines, pass timer, projection
├── mesh/             glTF 2.0 scene parser (`parseGlbScene`, quantization, Packed ORM/PNG), MegaBuf, `@gpu_fn` skinning
├── assets/           `AssetCatalog`, studio turntable `renderAssetSheet` (4-view & custom poses + PNG), fail-closed `cookAssets`
├── level/            Data-driven JSON, LDtk, and 3D GLB marker level loaders + zero-alloc slab hydration
├── scene/            256B std140 `SceneUniforms`, opt-in lighting palettes, transactional `SceneManager`, readability metrics
└── host/             SlabRuntime, `fact_graph.ts`, `bench.ts` (parity + interleaved A/B + WGSL cost parser), fixed-step, input, audio, capture, inspect CLI

parts/                Opt-in subsystems with drop-in presets (depends on core + parts)
├── pbr/              First-Principles Cook-Torrance GGX PBR (3D Euler Ry*Rx*Rz, ACES/AgX/linear HDR), shader hooks, material bank, `hull-ntc`
├── lighting/         Dynamic `Lights[64]` point/spot lights + texel-snapped directional shadow map (3D Euler, PCF 3x3) + `createLitPbrMeshPass`
├── cinema/           Centripetal Catmull-Rom camera tracks (`camera_track.{hull,ts}`), SO(3) continuity gate (`camera_verify.ts`), and `beat_grid.hull`
├── sprites/          GPU-instanced 2D & 2.5D sprites (`Sprites[4096]`), LDtk tilemap helper, animation stepper, normal-map relighting
├── character/        Deterministic 3D/2.5D/2D kinematic character controller (`CharState`/`CharParams`, move-and-slide, coyote, jump buffer, step-up)
├── audio/            Zero-dep spatial WebAudio SFX bank draining `SoundEvents[64]` with 7 built-in synth presets & polyphony cap
├── ui/               Single-draw instanced SDF 2D HUD (`HudQuads[2048]`) + built-in 8x8 bitmap font (browser & Dawn VQA)
├── post/             Depth-aware post-process pass (Sobel depth/luma outlines, bloom, pixel-grid, vignette, `Camera.shake` / hit-flash)
├── atmosphere/       Procedural sky pass (clear_day | overcast | storm | night | space) + @shared fog/tonemap
├── water/            4-wave @shared surface, 4-point buoyancy, drop-in ocean pass (calm | swell | storm)
├── particles/        GPU compute particle pool (`createGpuParticlePool`, `@tune` `createTunedGpuParticlePool`, configurable killY) + default renderer
├── nn/               Wasm SIMD128 64->64->6 MLP, damped logit-space Kaczmarz (`online_adapt`), reduction-free DyT + Householder (`ortho_cell`), RL slab
└── net/              Zero-alloc SnapshotRing and RTT/jitter clock-slew NetTimingController

templates/            Starter project templates with compile-time guardrails
└── game/             5-layer starter (`content`/`sim`/`assets`/`render`/`host`), `.config.hull`, `AGENTS.md`, zero `.wgsl`

tests/                Contract, core, Dawn GPU tests, and headless verification fixtures
└── fixtures/         Headless core-only (arena), core+parts (cove), and GPU skinning (skin) verification harnesses
```

## Documentation

Read the system guides before extending or consuming `@hull-lang/engine`:

| Guide | Covers |
| :--- | :--- |
| **[Architecture & Layer Rules](docs/architecture.md)** | `core -> parts -> game` DAG, `.config.hull` `[layers]`, package exports, determinism, zero-WGSL rule |
| **[Slab & 3D Physics](docs/slab-and-physics.md)** | `core/slab.hull` table schemas, `core/physics.hull` raycasts, 3D sphere/OBB/capsule collisions, clearance |
| **[Camera, Culling & Rendering](docs/camera-and-rendering.md)** | 5-mode `CameraRig`, 3-pass GPU culler, glTF 2.0 `.glb` + `@gpu_fn` skinning, `AssetCatalog`/turntable, `core/level/`, `core/scene/` |
| **[Optional Parts](docs/parts.md)** | `createSkyPass`, `createOceanPass`, `WaveParams`/`BuoyancyParams`, GPU particles, Wasm SIMD MLP, netcode |
| **[Host Runtime & Verification](docs/host-and-testing.md)** | `SlabRuntime`, `inspect.ts` CLI, fixed-step/input/audio/capture, rollback checks, Dawn & Naga gates |

## Quickstart

### 1. Start from the 5-layer game template (optional)

Copy `templates/game/` directly from this repo (kept out of the npm library tarball):

```sh
npx degit hull-lang/hull-engine/templates/game my-hull-game
cd my-hull-game && bun install && bun run dev
```

### 2. Import `.hull` and `.ts` modules in your game

`@hull-lang/vite` resolves both `.hull` and `.ts` subpaths directly from `@hull-lang/engine`:

```hull
use "@hull-lang/engine/core/slab.hull"
use "@hull-lang/engine/core/physics.hull"
use "@hull-lang/engine/parts/water/buoyancy.hull"
```

```ts
import { computeCameraViewProj, cameraRigFromSlab } from "@hull-lang/engine/core/render/camera";
import { createSlabRuntime } from "@hull-lang/engine/core/host/runtime";
import { createSkyPass } from "@hull-lang/engine/parts/atmosphere/sky";
import { createOceanPass } from "@hull-lang/engine/parts/water/ocean";
import { createTunedGpuParticlePool } from "@hull-lang/engine/parts/particles/pool";
```

When using **Hull 0.9.0+** `@tune` kernels, call `await runtime.autotune((fn, prog) => ...)` on any `SlabRuntime` for slab-safe CPU Wasm tile/unroll tuning, or `await createTunedGpuParticlePool({ device })` to autotune `step_particles` over `(workgroup, items, vec)` against isolated scratch GPU buffers with zero leaks.

Declare the package path, optional per-workspace table `capacities`, and your game's allowed imports in `.config.hull` so `hull check` enforces layer isolation and resizes engine tables at compile time without forking `@hull-lang/engine`:

```hull
config {
  strict: true
  packages {
    "@hull-lang/engine": "./node_modules/@hull-lang/engine"
  }
  capacities {
    Transforms: 4096
    Colliders: 4096
    Contacts: 1024
    SurfaceMaterials: 512
    CullItems: 4096
    CullVisible: 4096
    VfxParticles: 8192
  }
  layers {
    layer my_game { dir: "src", allow: ["self", "@hull-lang/engine"] }
  }
}
```

### 2. Develop and verify this repository

```sh
bun install
bun run test:all      # Builds fixture Wasm, generates .d.ts, runs hull check --budget, tsc -b, unit + Dawn GPU tests
```

Inspect a compiled module directly from the CLI:

```sh
bun run inspect -- look --module=dist/sunny-cove/program.js --reset="reset_cove(42,0.0166667)" --ticks=10
bun run inspect -- fork --module=dist/fixture-arena/program.js --reset="reset_arena(7,0.0166667)" --ticks=30 --set Bots.0.vel_x=12
```

## License

MIT — see [LICENSE](LICENSE).
