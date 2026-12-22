# `@hull-lang/engine` Agent Instructions

- **Scope:** Standalone deterministic SoA game engine built on top of `hull` (`@hull-lang/sdk`, `@hull-lang/vite`). Strictly domain-neutral (`core/`, `parts/`) with zero game-specific entities, zero hand-written `.wgsl` files, and zero UI framework dependencies.
- **Layer DAG (enforced by `.config.hull` `[layers]` and `tsconfig.*.json`):**
  - `core/` -> imports only `core/`
  - `parts/` -> imports only `core/` and `parts/`
  - `games/fixture-arena/` -> imports only `core/` (core-only proof game)
  - `games/sunny-cove/` -> imports `core/` and `parts/` (full engine proof game: `clear_day` sky, `calm` ocean, underwater particles, SIMD MLP buoy, 3D OBB pier)
- **Strict TypeScript:** Zero `as any`, `as unknown`, `as never`, `!` non-null assertions, or `@ts-ignore`. Keep every `.ts` file under 350 lines.
- **Shaders:** Author all compute and render shaders in `.hull` (`@compute`, `@vertex`, `@fragment`, `@shared fn`). Import via `.hull?compute` / `.hull?render` and consume compiler-emitted `ENTRY_BINDINGS`, `STRUCT_SIZES`, and `GPU_TABLES` column offsets.
- **Camera & Physics Contracts:**
  - `CameraRig` supports all 5 modes (`perspective`, `ortho2d`, `isometric`, `first_person`, `third_person`) plus `screenToWorldRayInto`.
  - `core/physics.hull` enforces 3D raycast normals (`nx, ny, nz`), Y-overlap, sphere-vs-rotated-OBB static walls, and symmetric `layer`/`mask` checks. Keep circular arena boundaries opt-in (`emit_circle_bounds_contacts`).
- **Parts Presets:** Keep `parts/atmosphere/sky.ts` (`createSkyPass`), `parts/water/ocean.ts` (`createOceanPass`), `parts/particles/{pool,render}.ts` (`killY: null` default), `parts/nn/` (`inferVector`), and `parts/net/` domain-neutral and tweakable via presets + overrides without editing engine source.
- **Verification:** Run `bun run test:all` (builds Wasm, generates `.hull-types/*.d.ts`, runs `hull check --budget`, `tsc -b --force`, `bun test tests/`, `vite build`, and `hull-vite smoke`).
- **Docs:** Keep [README.md](README.md) and [docs/](docs/architecture.md) synced with live exports whenever public APIs change.
