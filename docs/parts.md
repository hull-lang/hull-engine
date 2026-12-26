# Optional Parts (`parts/`)

Every directory under `parts/` is opt-in and depends only on `core/`. Import only what your game needs.

## Atmosphere (`parts/atmosphere/`)

`createSkyPass` compiles `parts/atmosphere/sky.hull?render` into a full-screen sky triangle pass with 5 typed presets and per-frame overrides.

| Preset | Look | `rainStrength` | `starIntensity` |
| :--- | :--- | :--- | :--- |
| **`"clear_day"`** *(default)* | Blue zenith, warm sun disc, crisp horizon haze | `0.0` | `0.0` |
| **`"overcast"`** | Flat slate cloud deck, soft diffused sun | `0.0` | `0.0` |
| **`"storm"`** | Dark convective clouds, low amber break, rain curtains | `0.95` | `0.0` |
| **`"night"`** | Deep navy sky, moonlight tint, starfield | `0.0` | `0.90` |
| **`"space"`** | Zero haze, zero fog, sharp sun, full starfield | `0.0` | `1.0` |

When `rainStrength === 0`, all rain-bank darkening and rain-curtain math is completely disabled.

```ts
import { createSkyPass } from "@hull-lang/engine/parts/atmosphere/sky";

const sky = createSkyPass({
  device,
  format,
  preset: "clear_day",
  msaaCount: 4,
  overrides: { cloudCover: 0.25, sunIntensity: 1.4 },
});

// Per frame (zero allocations):
sky.update(invViewProj, [camX, camY, camZ], simTime);
sky.draw(renderPass);
```

Custom `.hull` shaders can import `parts/atmosphere/sky.hull` to reuse its `@shared fn` utilities: `tonemap_output`, `atmos_fog`, `atmos_horizon`, and `atmos_reflection`.

## Water & Buoyancy (`parts/water/`)

Water is split into three composable pieces sharing one 4-wave spectrum so CPU buoyancy and GPU vertex/fragment displacement stay bit-exact:

### 1. Shared Wave Surface (`parts/water/surface.hull`)
- `WaveParams[1]` stores `amp_scale`, foam thresholds, and all 4 wave components (`w0..w3` `dx, dz, freq, speed, amp, steep`).
- `init_wave_preset(preset_id: u32)`: `0 = calm (~0.06 m)`, `1 = swell (~0.5 m)`, `2 = storm`, `3 = flat (0.0 m glass)`. There is **no hidden amplitude floor** (`amp_scale = 0.0` yields exact `0.0`).
- Scalar `@shared fn` evaluators (`wave_height_ex`, `wave_slope_x_ex`, `wave_slope_z_ex`, `wave_normal_x_ex`, `wave_normal_z_ex`, plus canonical shorthand `wave_height`, `wave_normal_x`, `wave_normal_z`, `wave_foam`) run identically in Wasm and WGSL.

### 2. Buoyancy Physics (`parts/water/buoyancy.hull`)
- `BuoyancyParams[1]` holds tunable constants (`gravity`, `stiffness`, `vert_damping`, `horiz_drag`, `air_drag`, `slope_force`, `wind_coupling`, `max_submersion`, slam thresholds, tilt response) initialized via `init_buoyancy_defaults()`.
- Both `sample_buoyancy_4pt` and `step_floating_body` evaluate `WaveParams[0]` directly via `wave_height_params` / `wave_normal_*_params`, guaranteeing bit-exact CPU/GPU parity across every preset (`calm`, `swell`, `storm`, `flat`) and custom spectrum.
- `sample_buoyancy_4pt(cx, cz, yaw, half_len, half_beam, prev_vy, sim_time, amp_scale) -> f32` writes `{ heave, pitch, roll, slam_impulse }` into `@ephemeral BuoyancyOut[1]`.
- `step_floating_body(x, y, z, vx, vy, vz, pitch, roll, dt, sim_time, amp_scale, wind_x, wind_z)` integrates a floating rigid body into `@ephemeral FloatBodyOut[1]`.

### 3. Drop-In Ocean Pass (`parts/water/ocean.ts` & `ocean.hull`)
`createOceanPass` builds the ocean index grid and compiles `ocean.hull?render` with presets `"calm"`, `"swell"`, and `"storm"`. It accepts custom 4-wave `waves` spectra (or `readWaveParamsFromSlab(prog.tables.WaveParams)` directly from Wasm for one source of truth) and up to 4 parameterized `wakes` (`{ x, z, vx, vz }` + `wakeHalfLength`, `wakeBeam`, `wakeStrength`, `wakeTrailLength`).

```ts
import { createOceanPass } from "@hull-lang/engine/parts/water/ocean";

const ocean = createOceanPass({
  device,
  format,
  preset: "calm",
  msaaCount: 4,
  overrides: { wakes: [{ x: boatX, z: boatZ, vx: boatVx, vz: boatVz }] },
});

ocean.update(viewProj, [camX, camY, camZ], simTime);
ocean.draw(renderPass);
```

Games that need custom water overlays (targeting rings, shoreline foam, caustics) can import `parts/water/ocean.hull` and call `@shared fn ocean_surface_shade(...)` from their own `.hull` fragment shader without editing engine code.

## GPU Particles (`parts/particles/`)

### Compute Pool (`parts/particles/pool.ts` & `pool.hull`)
`createGpuParticlePool` maintains a power-of-two `gpu hull VfxParticles` storage slab, stages only newly spawned contiguous ring slices, and steps all particles on the GPU via `dispatchCoalescedCompute`. `parts/particles/pool.hull` annotates `step_particles` with Hull 0.9.0 `@tune(workgroup: [32, 64, 128, 256], items: [1, 2, 4], vec: [1, 4])`:

- **`createGpuParticlePool(opts)`** stays synchronous and zero-cost, dispatching with `TUNE_SPACES.step_particles` defaults.
- **`await createTunedGpuParticlePool({ device, ..., tune })`** autotunes `step_particles` over `(workgroup, items, vec)` against isolated scratch GPU buffers via `@hull-lang/sdk`'s `tuneComputeKernel`, destroys all scratch buffers with `0/0/0` GPU leaks, and returns a live `TunedGpuParticlePool` (`pool.tuneResult`) wired to the winning pipeline and dispatch dimensions.
- **`killY`** defaults to `null` (disabled) so caves, submarines, and lower-half 3D worlds keep particles alive at any negative `Y`. Pass a finite number (or call `pool.setKillY(-4.0)`) to enable a kill plane.
- **`windCoupling`** (default `0.35`) and **`maxWindCoupling`** (default `0.75`) configure wind advection per pool.

```ts
import { createGpuParticlePool } from "@hull-lang/engine/parts/particles/pool";
import { createParticleRenderPass } from "@hull-lang/engine/parts/particles/render";

const pool = createGpuParticlePool({ device, killY: null });
const particlesPass = createParticleRenderPass({
  device,
  format,
  pool,
  msaaCount: 4,
  depthFormat: "depth24plus",
  blendMode: "alpha", // or "additive"
});

pool.spawn({ x: 0, y: -12, z: 0, vy: 2.0, radius: 0.35, maxLife: 2.5, style: 0, shade: 0.1 });
pool.step(encoder, dt, windX, windZ);
particlesPass.update(viewProj, camBasis, { tintCool: [0.75, 0.92, 1.0] });
particlesPass.draw(renderPass);
```

`createParticleRenderPass` (`parts/particles/render.ts`) defaults to `msaaCount: 4` and automatic sRGB encoding (`!format.endsWith("-srgb")`) to compose cleanly with `createCoreRenderTargets`, `createSkyPass`, and `createOceanPass`, rendering soft billboards and velocity/axis-aligned streaks directly from `pool.buffer` with zero CPU readback.

## Deterministic Neural Primitives (`parts/nn/`)

`parts/nn/` ships three pure `.hull` Wasm neural primitives with zero duplicated JS math:

- **`parts/nn/mlp_infer.hull` + `parts/nn/weights.ts`**: Deterministic `64 -> 64 -> 6` MLP (`4,550` `f32` weights = `18,200 B`) compiled to Wasm SIMD128 (`createWasmMlpRunner`, `encodeWeightsBinary`/`decodeWeightsBinary`, `quantizeWeightsInt8`/`dequantizeWeightsInt8`, `createRandomWeights`).
- **`parts/nn/rl_slab.hull`**: Domain-neutral `AgentObs[32]` (`obs: [2048]f32`, 32 actors × 64 normalized floats) and `Episode[1]` (`done`, `truncated`, `outcome`, `reward`, `score`, `progress`, `step`) plus `rl_reset_slab()`.
- **`parts/nn/online_adapt.hull` + `parts/nn/online_adapt.ts`**: Damped logit-space Kaczmarz / Gauss-Newton online adaptation head (configurable up to `16 -> 4`, using Hull `0.12.0` native `tanh()` and exact `0.5 * log((1 + g) / (1 - g))`, with scale-safe norm math and nonfinite guards). `DEFAULT_ONLINE_ADAPT_CONFIG` (`gain: 0.9, ridge: 0.1, dzClamp: 3.5, biasLr: 0.02`) is verified to pass all three multi-regime thresholds (`>50%` 1-shot RMSE reduction, `100%` saturated sign-reversal recovery, and `<0.25` held-out forgetting RMSE).
- **`parts/nn/ortho_cell.hull` + `parts/nn/ortho_cell.ts`**: Elementwise reduction-free `DyT` (`gamma * tanh(alpha * x) + shift`) + `O(k)` scale-invariant rank-1 Householder orthogonal state-transition cell (`k <= 16`, `H = I - beta * u u^T / ||u||^2`, using `O(k)` dot/norm reductions with zero `k x k` matrix materialization). Supports both pure orthogonal reflection (`apply_householder_step`, conserving `||h||_2` within `1e-4` over 64 steps) and bounded `DyT`-snapped recurrent stepping (`step_dyt_ortho_cell`).

```ts
import { createProgram } from "@hull-lang/engine/parts/nn/mlp_infer.hull?wasm";
import { createWasmMlpRunner, createRandomWeights } from "@hull-lang/engine/parts/nn/weights";
import { createOnlineAdaptRunner, loadOnlineAdaptProgram } from "@hull-lang/engine/parts/nn/online_adapt";
import { createOrthoCellRunner, loadOrthoCellProgram } from "@hull-lang/engine/parts/nn/ortho_cell";

const runner = createWasmMlpRunner(createProgram(), createRandomWeights(1337));
const obs = new Float32Array(64);
const action = new Float32Array(6);
runner.inferVector(obs, 0, action);

const adapter = createOnlineAdaptRunner(await loadOnlineAdaptProgram());
adapter.adapt(features16, targetGoal4);

const ortho = createOrthoCellRunner(await loadOrthoCellProgram());
ortho.stepDyT(input16, reflectionV16);
```

## Rollback Netcode Primitives (`parts/net/`)

Both netcode primitives are transport-agnostic and allocate zero objects on the tick hot path:

- **`SnapshotRing` (`parts/net/snapshot_ring.ts`)**: Fixed-capacity `(tick, bytes)` ring buffer with $O(1)$ tick lookup (`has`, `getView`), direct `WebAssembly.Memory` zero-alloc copy (`saveFromMemory`, `restoreToMemory`), `pruneBefore`, and `clear`. Negative ticks throw `RangeError`.
- **`NetTimingController` (`parts/net/timing.ts`)**: RFC 6298 RTT/jitter EWMA (`recordRttSample`, `recordPong`), one-way client tick-lead calculation (`getTargetLeadTicks`, `computeDesiredClientTick`), and proportional deadband clock-slew control (`updateClock`, `scaleDeltaMs`, `getSnapshot`).
