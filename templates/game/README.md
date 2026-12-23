# Hull Game Starter

Deterministic 5-layer Wasm + WebGPU game starter built on [`@hull-lang/engine`](https://github.com/hull-lang/hull-engine), [`@hull-lang/sdk`](https://hull-lang.org), and `@hull-lang/vite` — with zero hand-written `.wgsl` shaders and zero UI framework dependencies.

## Quickstart

Install the Hull CLI once (`@hull-lang/vite` also auto-fetches `hull` during Vite runs, while direct CLI gates use `hull` on `PATH`):

```sh
npx degit hull-lang/hull-engine/templates/game my-hull-game
cd my-hull-game
curl -fsSL https://hull-lang.org/install.sh | sh
bun install
bun run dev
```

Run the full verification loop from the terminal:

```sh
bun run check        # hull fmt --check + hull check --budget + shader check
bun run verify:det   # Wasm VM rollback bit-exactness + reset-leak proof
bun run typecheck    # hull-vite types --check + strict tsc --noEmit
bun run build        # production Vite bundle
```

## Controls

- **`WASD` / Arrow keys** — move across the courtyard (solid collision with pillars)
- **`Space`** — directional dash with cooldown
- **`R`** — deterministic reset (`seed = 42`)

## 5-Layer Layout

```text
.config.hull           Layer DAG, capacities, and lint.max_file_lines guardrail
src/
├── content/defs.hull  Layer 1 (data_only): SurfaceMaterials & ArchetypeDefs
├── sim/
│   ├── schema.hull    Layer 2: compact state tables (< 200 lines) & ActorPhase enum
│   └── step.hull      Layer 2: deterministic Wasm sim (reset_game, step_game)
├── assets/meshes.ts   Layer 3: procedural MegaBuf kit + drop-in .glb hook
├── render/
│   ├── scene.hull     Layer 4: typed .hull?render vertex/fragment shader (ACES + rim)
│   └── renderer.ts    Layer 4: WebGPU pipeline, MSAA targets, pass timer, leak guard
└── host/main.ts       Layer 5: fixed 60 Hz loop, KeyboardState, SlabRuntime
```

## Starter Prompts for Coding Agents

Install the Hull agent skills (`npx skills add hull-lang/skills`) and paste any prompt below into your agent:

> **Add Enemies, Pickups & Scoring**
> *"Extend `src/content/defs.hull`, `src/sim/schema.hull`, and `src/sim/step.hull` to turn the orbiting beacons into collectible energy cores and add two patrolling drone actors that chase the player around the pillars using `clearance_at` from `core/physics.hull`. Keep `schema.hull` under 200 lines and verify with `bun run check`, `bun run verify:det`, and `bun run typecheck`."*

> **Drop In Headless `.glb` Models & Sky**
> *"Replace the procedural player and pillar entries in `createStarterCatalog()` (`src/assets/meshes.ts`) with `.glb` meshes from an external headless 3D tool (`sculta` / `hullyeah` / `bonedry`) using `defineAsset({ source: { kind: "glb", bytes } })` (parsed automatically with `parseGlbScene`), cook under fail-closed budgets with `cookAssets`, verify silhouettes on a `renderAssetSheet` turntable, add `createSkyPass` (`clear_day`) from `@hull-lang/engine/parts/atmosphere/sky`, and keep zero hand-written `.wgsl` files."*

> **Switch to Isometric Action Arena**
> *"Switch `Camera.mode[0]` in `src/sim/step.hull` to isometric (`2`), project pointer clicks via `screenToWorldRayInto` from `@hull-lang/engine/core/render/camera` to fire swept projectiles (`raycast_collider_hit`), and verify bit-exact rollback with `bun run verify:det`."*
