# Hull Game Starter — Agent Instructions

Canonical 5-layer deterministic SoA Wasm + WebGPU game starter built on `@hull-lang/engine`, `@hull-lang/sdk`, and `@hull-lang/vite` with **zero hand-written `.wgsl`** and **zero UI framework dependencies**.

## First Commands

1. Install portable Hull agent skills once per environment:
   ```sh
   npx skills add hull-lang/skills
   ```
2. Read the version-locked offline compiler docs before editing `.hull` modules:
   ```sh
   hull guide
   hull guide render
   hull guide verify
   ```

## 5-Layer Architecture (Enforced by `.config.hull`)

Keep layers strictly acyclic (`content -> sim -> render`, with TypeScript `assets` and `host`):

1. **`src/content/` (`data_only: true`)** — Pure definitions (`defs.hull`): `use`, `hull`, `enum`, and literal `populate_defs_*` actions only. Zero branching, loops, or host effects.
2. **`src/sim/`** — Pure deterministic Wasm simulation:
   - Keep `src/sim/schema.hull` compact (`< 200` lines) with explicit `enum` state machines (zero boolean state soup) and `@budget(...)`.
   - Keep `src/sim/step.hull` pure and deterministic over `core/slab.hull`, `core/physics.hull`, and `core/surface.hull`. For hot CPU SIMD loops (`hull >= 0.9.1`), opt in with `@tune` (verified via `hull run --tune`, whose budget is set by `.config.hull` `tune { enabled, budget_ms }`; SDK `runtime.autotune(...)` takes its own `budgetMs`).
3. **`src/assets/`** — Typed `AssetCatalog` + fail-closed `cookAssets` (`meshes.ts`):
   - Prefer `.glb` assets authored with headless 3D tools (`sculta`, `hullyeah`, `bonedry`, `caulker`) registered via `defineAsset({ source: { kind: "glb", bytes } })` (parsed automatically with `parseGlbScene`: quantization, multi-primitive PBR, `UCX_*` colliders, `partId`, animations) or loaded into levels with `extractLevelFromGlb`.
   - Inspect new assets on the studio turntable (`renderAssetSheet` + `encodeRgbaPng` from `@hull-lang/engine/core/assets/*`) before placing them into a level.
4. **`src/render/`** — Typed `.hull?render` shaders (`scene.hull` over `core/scene/uniforms.hull` `SceneUniforms`) and WebGPU pass host (`renderer.ts` using `createSceneEnvironment` + `writeSceneUniforms`):
   - **Zero hand-written `.wgsl` files.** Consume compiler-emitted `ENTRY_BINDINGS`, `ENTRY_POINTS`, `GPU_TABLES`, and `STRUCT_SIZES`.
   - Maintain transactional init rollback and idempotent `dispose()` with zero GPU leaks.
5. **`src/host/`** — Thin browser/input/fixed-step glue (`main.ts`) wiring `createProgramStreaming`, `createSlabRuntime`, `createFixedStepAccumulator`, and `KeyboardState`.
   - When `src/sim/` defines CPU `@tune` functions, call `await runtime.autotune(...)` once after boot (`runtime.fork()` and `forkAsync()` preserve the tuned config). When adding GPU particles, prefer `await createTunedGpuParticlePool({ device })` from `@hull-lang/engine/parts/particles/pool`.

## Code & Modularity Guardrails

- Respect `.config.hull` `lint.max_file_lines: 500` (`W_FILE_TOO_LARGE` warns per `.hull` module; set to `0` only if intentionally overriding).
- Keep every `.ts` file under `350` lines.
- Strict TypeScript only: zero `as any`, `as unknown`, `as never`, `!` non-null assertions, or `@ts-ignore`.

## Required Verification Loop

Run all gates before finishing any change:

```sh
hull fmt --check src/content/defs.hull src/sim/schema.hull src/sim/step.hull src/render/scene.hull
hull check --budget src/sim/step.hull
hull check src/render/scene.hull
hull run src/sim/step.hull \
  --rollback-check="reset_game(42,0.016666668):step_game_scripted():60:16" \
  --reset-leak-check="reset_game(42,0.016666668):step_game_scripted()" \
  --json
bunx hull-vite types --check && bunx tsc --noEmit
```

When you capture rendered PNG frames (consecutive-tick frames; add `--keyframes` for sparse captures), run offline visual QA:

```sh
hull vqa --json --expect-motion --max-frozen-ssim=0.999 .vqa/frame0.png .vqa/frame1.png .vqa/frame2.png
```
