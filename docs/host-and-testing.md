# Host Runtime, Inspector CLI & Verification

`core/host/` supplies the zero-framework host primitives for running, stepping, recording, and inspecting any compiled Hull simulation in browsers, Bun/Node, or headless Dawn.

## Glass-Box `SlabRuntime` (`core/host/runtime.ts`)

`SlabRuntime` wraps any compiled `.hull?wasm` module with deterministic snapshotting, live schema migration, instant timeline forking, trap-safe stepping, and structured cell diffing:

```ts
import * as simMod from "./game.hull?wasm";
import { createSlabRuntime } from "@hull-lang/engine/core/host/runtime";

const rt = createSlabRuntime(simMod);
rt.program.actions.reset_game(42, 1 / 60);

// Pre-tick snapshot guard: rolls back linear memory automatically on Wasm traps
const res = rt.safeStep((prog) => prog.actions.step_tick(), "step_tick");
if (!res.ok) console.error(res.trap.func, res.trap.tick, res.trap.message);

// Fork into an isolated Wasm instance, mutate one cell, step both, and diff
const branch = rt.fork();
branch.writeCell("Transforms", "pos_x", 0, 25.0);
rt.program.actions.step_tick();
branch.program.actions.step_tick();
const diffs = rt.diffWith(branch.snapshot());

branch.dispose();
rt.dispose();
```

Key methods: `snapshot()`, `snapshotInto(dst)`, `restore(snap, fromLayout?)`, `fork()`, `forkAsync()`, `safeStep(fn, label?)`, `autotune(probeInvoke, opts?)`, `readTick()`, `readCell(table, col, row)`, `writeCell(table, col, row, value)`, `inspectTable(name, limit?)`, `inspectAllTables(limit?)`, `diffWith(otherSnap, opts?)`, `dispose()`.

- **`autotune(probeInvoke, opts?)`** delegates to `@hull-lang/sdk`'s `tuneWasmProgram` using `this.module.HULL_TUNE_SPACES` and `this.layout`, snapshotting and restoring linear memory `[0, totalBytes)` around every probe so live simulation state is bit-exact invariant. Programs without `@tune` functions remain 100% compatible (returning an empty `kernels` record).
- **`fork()` & `forkAsync()`** clone `[0, totalBytes)` linear memory and copy every active `@tune` `(tile, unroll)` configuration in `HULL_TUNE_SPACES` onto the child instance, disposing the child transactionally if cloning fails or if the parent is disposed during `forkAsync()`.

## Fixed-Step Loop, Input, Audio & Capture

### `core/host/fixed_step.ts`
`createFixedStepAccumulator({ hz, maxSubsteps = 4 })` runs deterministic fixed-dt steps with spiral-of-death clamping and returns `getAlpha()` in `[0, 1]` for interpolating `Transforms.prev_* -> Transforms.*`.

### `core/host/input_devices.ts`
- **`KeyboardState`**: Tracks held and edge-triggered (`consumePressed`) keys, builds signed `axis(negCodes, posCodes)` values, and automatically clears all latched keys on `window.blur` and `document.visibilitychange` (hidden).
- **`PointerTracker`**: Tracks multi-pointer coordinates relative to a target element with pointer capture and automatic full reset on `pointercancel`, `lostpointercapture`, `blur`, and hidden visibility.

### `core/host/audio_context.ts`
`createCoreAudioContext({ masterGain?, noiseSeconds?, noiseSeed? })` lazily creates and unlocks a Web Audio `AudioContext` on user gesture with a deterministic shared white-noise buffer. Acts as a silent no-op in headless Node/Bun/Dawn.

### `core/host/capture.ts`
- **`RollingCommandTape(capacity = 360)`**: Zero-alloc ring buffer recording `(tick, slot, axisX, axisY, aimYaw, buttons)`.
- **`encodeBytesBase64` / `decodeBytesBase64`**: Deterministic slab encoding for `CaptureEnvelope` (v2).
- **`saveCapture(envelope, { endpoint?, prefix? })`**: Posts to dev middleware, falls back to browser download, or returns `{ ok: false, channel: "none" }` in headless runtimes without silently faking success.

### `core/host/fact_graph.ts` & `core/fact_graph.hull`
- **`createFactGraphHost(program, { initialize? })`**: Zero-forgetting SoA CSR fact-graph controller (`2048` atom slots, `8192` weighted CSR edges) with atomic capacity-checked `supersedeAtom`/`setEdges`, `O(1)` `tombstoneAtom`, `O(numAtoms)` `tombstoneDoc`, live-only exact 64-bit symbol lookup (`lookupExact`, `hashSymbol64`), and probability-conserving IDF-weighted multi-hop Personalized PageRank (`runPpr`) computed over the live induced subgraph (`0%` stale leakage).

### `core/host/bench.ts`
- **`measureParity(actual, reference)`**: Overflow/underflow-safe max-scaled numerical parity report (`count`, `finiteCount`, `nonFiniteCount`, `allFinite`, `maxAbsErr`, `rmsErr`, `meanAbsErr`) failing closed (`Infinity`) on any NaN/Inf.
- **`runInterleavedAB({ baseline, candidate, warmup?, iterations?, control?, maxControlDriftPct? })`**: Alternating back-to-back micro-bench reporting `baselineMs`, `candidateMs`, `speedup`, `median`, `min`, `p95`, untouched-control drift rejection (`controlValid`, default ceiling `1.5%`), and coarse/unresolved clock rejection.
- **`parseWgslCostReport(jsonText, budget?)`**: Fail-closed typed parser for Hull `0.12.0+` `hull check --wgsl --json` output (`compute_costs[].peak_line`, `peak_live_vars`, `peak_live_scalars`, `frag_costs`, `diagnostics`) enforcing optional `maxLiveScalars` and `maxUnconditionalTaps` budgets.

## Terminal Glass-Box CLI (`core/host/inspect.ts`)

Every agent and developer can inspect, edit, step, fork, and diff any compiled Hull module without opening a browser. Both `look`, `edit`, `step`, and `fork` fail closed unless you pass `--reset=<action(args)>` or `--snap=<file>`.

```sh
# Inspect tables after stepping 10 ticks
bun core/host/inspect.ts look \
  --module=dist/sunny-cove/program.js \
  --reset="reset_cove(42,0.0166667)" \
  --ticks=10 --table=Clock --table=Transforms --json

# Mutate a cell and save a binary slab snapshot
bun core/host/inspect.ts edit \
  --module=dist/fixture-arena/program.js \
  --reset="reset_arena(1,0.0166667)" \
  --set Transforms.0.pos_x=15.5 --out=snap.bin

# Step from a saved snapshot with injected inputs
bun core/host/inspect.ts step \
  --module=dist/fixture-arena/program.js \
  --snap=snap.bin --ticks=60 --input=0:1:0:0:0 --out=after.bin

# Fork a timeline, mutate state, step both, and print only changed cells
bun core/host/inspect.ts fork \
  --module=dist/fixture-arena/program.js \
  --reset="reset_arena(1,0.0166667)" \
  --ticks=30 --set Bots.0.vel_x=12 --json

# Diff two binary snapshots
bun core/host/inspect.ts diff snap.bin after.bin --module=dist/fixture-arena/program.js
```

## Fail-Closed Verification Gates

Run the full verification pipeline before landing any engine or game change:

1. **Static proofs & layer boundaries (`<5 ms`)**:
   ```sh
   hull check --budget tests/fixtures/cove/cove.hull
   hull build parts/water/ocean.hull --target=wasm --format=esm --out=dist/ocean && hull check --wgsl dist/ocean/render.wgsl
   ```
2. **Determinism & reset hygiene (`hull run`)**:
   ```sh
   hull run tests/fixtures/cove/cove.hull \
     --rollback-check="reset_cove(42,0.0166667):step_tick:60:16" \
     --reset-leak-check="reset_cove(42,0.0166667):step_tick"
   ```
3. **TypeScript layer & declaration build**:
   ```sh
   bun run types && bun run typecheck
   ```
4. **Unit, external-resolution & headless Dawn GPU tests**:
   ```sh
   bun run test:unit
   ```
   Verifies 3D raycasts/OBBs, all 5 camera modes, GPU frustum culling clamp (`270 -> 256`) and double-encode guard, `killY: null` underwater particles, external `@hull-lang/engine/*` `.hull` resolution, and headless Dawn rendering of the `arena` + `cove` fixtures with `0/0/0` GPU leaks.
