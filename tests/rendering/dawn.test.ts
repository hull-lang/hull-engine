// Headless Dawn/Metal WebGPU rendering, GPU leak guard, partial-init rollback, and offline WGSL tests
// for @hull-lang/engine (core + parts + fixture-arena).

import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { existsSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import {
  alignBytesPerRow,
  compileHullFile,
  installGpuLeakGuard,
  requestDawnDevice,
  resolveHullBin,
  type DawnAdapterLike,
  type GpuLeakGuardHandle,
} from "@hull-lang/vite";
import { createServer, type ViteDevServer } from "vite";
import type { ArenaProgramLike, ArenaRenderer, ArenaRendererOptions } from "../fixtures/arena/render.ts";

const ROOT = resolve(import.meta.dir, "../..");
const SIBLING_HULL = resolve(ROOT, "../hull/zig-out/bin/hull");
const HULL_BIN =
  process.env.HULL_BIN ?? (existsSync(SIBLING_HULL) ? SIBLING_HULL : resolveHullBin(ROOT));
function makeHullEnv(): Record<string, string> {
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(process.env)) if (v !== undefined) out[k] = v;
  out["HULL_BIN"] = HULL_BIN;
  return out;
}
const HULL_ENV = makeHullEnv();
const DAWN_CANDIDATES = [
  ...(process.env.DAWN_WEBGPU_PATH ? [resolve(process.env.DAWN_WEBGPU_PATH)] : []),
  resolve(ROOT, "node_modules/webgpu/index.js"),
  resolve(ROOT, "../hull-cosmos/node_modules/webgpu/index.js"),
];
const HAS_DAWN_MODULE = DAWN_CANDIDATES.some((p) => existsSync(p));
const TEX_COPY_SRC = 0x01;
const TEX_RENDER_ATTACHMENT = 0x10;
const BUF_MAP_READ = 0x0001;
const BUF_COPY_DST = 0x0008;

interface DawnProvider {
  requestAdapter(): Promise<DawnAdapterLike | null>;
}
interface ArenaProg extends ArenaProgramLike {
  readonly actions: { readonly reset_arena: (s: number, dt: number) => void; readonly step_tick: () => void };
  dispose(): void;
}

let keepDawnAlive: DawnProvider | null = null;
let sharedDevice: GPUDevice | null = null;
let sharedGuard: GpuLeakGuardHandle | null = null;
let sharedVite: ViteDevServer | null = null;
let gpuErrors: string[] = [];

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function isGpuDevice(v: unknown): v is GPUDevice {
  return (
    isRecord(v) &&
    "queue" in v &&
    typeof v["createBuffer"] === "function" &&
    typeof v["createTexture"] === "function" &&
    typeof v["createRenderPipeline"] === "function" &&
    typeof v["createCommandEncoder"] === "function"
  );
}

async function acquireDawnDeviceWithTimestamps(): Promise<GPUDevice> {
  const candidates = DAWN_CANDIDATES;
  let mod: unknown = null;
  for (const p of candidates) {
    if (existsSync(p)) {
      mod = await import(pathToFileURL(p).href);
      break;
    }
  }
  if (!isRecord(mod) || typeof mod["create"] !== "function") {
    throw new Error(`Dawn 'webgpu' package not found in: ${candidates.join(", ")}`);
  }
  const globals = mod["globals"];
  if (isRecord(globals)) {
    for (const [k, v] of Object.entries(globals)) {
      if (!(k in globalThis)) Reflect.set(globalThis, k, v);
    }
  }
  // Disable Dawn's 65.5 us timestamp quantization so fast (<65 us) Apple Silicon passes report real durations.
  const gpuRaw: unknown = mod["create"](["disable-dawn-features=timestamp_quantization"]);
  if (!isRecord(gpuRaw)) throw new Error("Dawn create() did not return a GPU provider");
  const reqAdapter = gpuRaw["requestAdapter"];
  if (typeof reqAdapter !== "function") throw new Error("Dawn GPU provider missing requestAdapter");
  keepDawnAlive = { requestAdapter: () => reqAdapter.call(gpuRaw) };
  const adapter = await keepDawnAlive.requestAdapter();
  if (!adapter) throw new Error("Dawn WebGPU adapter unavailable");
  const dev = await requestDawnDevice(adapter);
  if (!isGpuDevice(dev)) throw new Error("Dawn device missing GPUDevice interface");
  return dev;
}

function assertZeroLeaks(label: string): void {
  expect(gpuErrors).toEqual([]);
  const stats = sharedGuard?.getStats();
  expect(stats).toBeDefined();
  if (!stats) return;
  expect({ label, t: stats.liveTextures, b: stats.liveBuffers, m: stats.msaaStoreViolations }).toEqual({
    label,
    t: 0,
    b: 0,
    m: 0,
  });
}

interface ArenaColorCounts {
  readonly cyan: number;
  readonly orange: number;
  readonly slate: number;
}

async function readbackArenaEntities(
  device: GPUDevice,
  tex: GPUTexture,
  width: number,
  height: number,
): Promise<ArenaColorCounts> {
  const bytesPerRow = alignBytesPerRow(width * 4);
  const readBuf = device.createBuffer({
    label: "readback",
    size: bytesPerRow * height,
    usage: BUF_MAP_READ | BUF_COPY_DST,
  });
  try {
    const enc = device.createCommandEncoder({ label: "readback-enc" });
    enc.copyTextureToBuffer(
      { texture: tex },
      { buffer: readBuf, bytesPerRow, rowsPerImage: height },
      { width, height, depthOrArrayLayers: 1 },
    );
    device.queue.submit([enc.finish()]);
    await readBuf.mapAsync(BUF_MAP_READ);
    const px = new Uint8Array(readBuf.getMappedRange());
    let cyan = 0;
    let orange = 0;
    let slate = 0;
    for (let y = 0; y < height; y += 2) {
      const row = y * bytesPerRow;
      for (let x = 0; x < width; x += 2) {
        const off = row + x * 4;
        const r = px[off] ?? 0;
        const g = px[off + 1] ?? 0;
        const b = px[off + 2] ?? 0;
        if (g > 110 && b > 130 && b > r + 40 && g > r + 35) cyan += 1;
        else if (r > 130 && r > b + 50 && r > g + 15) orange += 1;
        else if (r >= 95 && g >= 100 && b >= 110 && Math.abs(r - g) < 30 && b >= r && r < 220) slate += 1;
      }
    }
    readBuf.unmap();
    return { cyan, orange, slate };
  } finally {
    readBuf.destroy();
  }
}

describe("Offline WGSL verification across all 7 engine .hull shader modules", () => {
  test("all 7 compiled render.wgsl / compute.wgsl modules pass hull check --wgsl --json with 0 diagnostics & 0 taps", () => {
    const shaders: ReadonlyArray<{ readonly rel: string; readonly target: "render" | "compute" }> = [
      { rel: "core/render/cull.hull", target: "compute" },
      { rel: "core/render/debug.hull", target: "render" },
      { rel: "parts/atmosphere/sky.hull", target: "render" },
      { rel: "parts/water/ocean.hull", target: "render" },
      { rel: "parts/particles/pool.hull", target: "compute" },
      { rel: "parts/particles/render.hull", target: "render" },
      { rel: "tests/fixtures/arena/arena_render.hull", target: "render" },
    ];
    for (const s of shaders) {
      const compiled = compileHullFile({
        hullBin: HULL_BIN,
        root: ROOT,
        entryFile: resolve(ROOT, s.rel),
        target: s.target,
        check: true,
      });
      const wgslPath = s.target === "compute" ? compiled.wgslComputePath : compiled.wgslRenderPath;
      expect(wgslPath).toBeTruthy();
      if (!wgslPath) continue;
      const proc = Bun.spawnSync([HULL_BIN, "check", "--wgsl", "--json", wgslPath], {
        cwd: ROOT,
        env: HULL_ENV,
        stdout: "pipe",
        stderr: "pipe",
      });
      expect(proc.exitCode).toBe(0);
      const parsed: unknown = JSON.parse(proc.stdout.toString());
      expect(isRecord(parsed) && parsed["ok"] === true).toBe(true);
      if (!isRecord(parsed)) continue;
      expect(Array.isArray(parsed["diagnostics"]) ? parsed["diagnostics"].length : -1).toBe(0);
      if (Array.isArray(parsed["frag_costs"])) {
        for (const fc of parsed["frag_costs"]) if (isRecord(fc)) expect(fc["total_taps"] ?? 0).toBe(0);
      }
    }
  });
});

describe.skipIf(!HAS_DAWN_MODULE && process.env.HULL_REQUIRE_DAWN !== "1")(
  "Dawn/Metal headless WebGPU rendering & 0/0/0 leak verification",
  () => {
  beforeAll(async () => {
    process.env.HULL_BIN = HULL_BIN;
    sharedDevice = await acquireDawnDeviceWithTimestamps();
    sharedDevice.addEventListener("uncapturederror", (ev) => {
      ev.preventDefault();
      gpuErrors.push(ev.error.message.trim());
    });
    sharedGuard = installGpuLeakGuard(sharedDevice);
    sharedVite = await createServer({
      root: ROOT,
      server: { middlewareMode: true },
      logLevel: "error",
      appType: "custom",
    });
  }, 30_000);

  afterAll(async () => {
    await sharedVite?.close();
    sharedGuard?.dispose();
    sharedDevice?.destroy();
    sharedVite = null;
    sharedGuard = null;
    sharedDevice = null;
  });

  test("fixture-arena renders 6 frames at 640x360 with non-black output, valid passTimer, and 0/0/0 leaks", async () => {
    const device = sharedDevice;
    const vite = sharedVite;
    if (!device || !vite) throw new Error("Dawn test fixture unavailable");
    gpuErrors = [];

    const arenaModRaw = await vite.ssrLoadModule("/tests/fixtures/arena/arena.hull?wasm");
    const renderModRaw = await vite.ssrLoadModule("/tests/fixtures/arena/render.ts");
    const createArenaProg: () => ArenaProg = arenaModRaw["createProgram"];
    const createArenaRenderer: (o: ArenaRendererOptions) => ArenaRenderer = renderModRaw["createArenaRenderer"];

    const prog = createArenaProg();
    const renderer = createArenaRenderer({
      device,
      targetFormat: "rgba8unorm",
      width: 640,
      height: 360,
      msaaCount: 4,
      showDebugLines: true,
    });
    const colorTex = device.createTexture({
      label: "arena-color",
      size: [640, 360, 1],
      format: "rgba8unorm",
      usage: TEX_RENDER_ATTACHMENT | TEX_COPY_SRC,
    });
    try {
      prog.actions.reset_arena(42, 0.016666668);
      const colorView = colorTex.createView();
      for (let f = 0; f < 6; f++) {
        prog.actions.step_tick();
        renderer.renderFrame(prog, colorView, 640, 360, { showDebugLines: true });
      }
      await device.queue.onSubmittedWorkDone();
      renderer.pollTimings();
      await new Promise((r) => setTimeout(r, 20));
      const counts = await readbackArenaEntities(device, colorTex, 640, 360);
      expect(counts.cyan).toBeGreaterThan(0);
      expect(counts.orange).toBeGreaterThan(0);
      expect(counts.slate).toBeGreaterThan(0);
      if (device.features.has("timestamp-query")) {
        expect(renderer.timerSupported).toBe(true);
        const passUs = renderer.getPassUs();
        expect(passUs["totalUs"] ?? 0).toBeGreaterThan(0);
      }
    } finally {
      colorTex.destroy();
      renderer.dispose();
      prog.dispose();
    }
    assertZeroLeaks("fixture-arena-640x360");
  }, 30_000);

  test("partial-init fault injection (throw on 3rd createBuffer) unwinds ArenaRenderer cleanly with 0/0/0 leaks", async () => {
    const device = sharedDevice;
    const vite = sharedVite;
    if (!device || !vite) throw new Error("Dawn test fixture unavailable");
    gpuErrors = [];

    const renderModRaw = await vite.ssrLoadModule("/tests/fixtures/arena/render.ts");
    const createArenaRenderer: (o: ArenaRendererOptions) => ArenaRenderer = renderModRaw["createArenaRenderer"];

    const origCreateBuffer = device.createBuffer.bind(device);
    let bufferCalls = 0;
    device.createBuffer = (desc: GPUBufferDescriptor): GPUBuffer => {
      bufferCalls += 1;
      if (bufferCalls === 3) throw new Error("fault-injection: 3rd createBuffer failed");
      return origCreateBuffer(desc);
    };
    try {
      expect(() =>
        createArenaRenderer({
          device,
          targetFormat: "rgba8unorm",
          width: 640,
          height: 360,
          msaaCount: 4,
          showDebugLines: true,
        }),
      ).toThrow("fault-injection: 3rd createBuffer failed");
    } finally {
      device.createBuffer = origCreateBuffer;
    }
    expect(bufferCalls).toBe(3);
    assertZeroLeaks("arena-partial-init-fault-injection");
  }, 30_000);

  test("core/render/cull GPU compute culls out-of-frustum spheres and compacts visible indices with 0/0/0 leaks", async () => {
    const device = sharedDevice;
    const vite = sharedVite;
    if (!device || !vite) throw new Error("Dawn test fixture unavailable");
    gpuErrors = [];

    const camModRaw = await vite.ssrLoadModule("/core/render/camera.ts");
    const cullModRaw = await vite.ssrLoadModule("/core/render/cull.ts");
    const computeViewProjInto: (
      v: Float32Array, p: Float32Array, vp: Float32Array,
      opts: { eyeX: number; eyeY: number; eyeZ: number; targetX: number; targetY: number; targetZ: number; fovRad: number; aspect: number; near: number; far: number },
    ) => void = camModRaw["computeViewProjInto"];

    const culler = cullModRaw["createGpuFrustumCuller"]({
      device,
      batches: [{ count: 36 }, { count: 24 }],
      allowReadback: true,
      label: "test-cull",
    });
    const visBytes: number = cullModRaw["CULL_VISIBLE_SLAB_BYTES"];
    const readIndirect = device.createBuffer({ label: "read-ind", size: 64, usage: BUF_MAP_READ | BUF_COPY_DST });
    const readVis = device.createBuffer({ label: "read-vis", size: visBytes, usage: BUF_MAP_READ | BUF_COPY_DST });
    try {
      const view = new Float32Array(16);
      const proj = new Float32Array(16);
      const vp = new Float32Array(16);
      computeViewProjInto(view, proj, vp, {
        eyeX: 0, eyeY: 5, eyeZ: -20, targetX: 0, targetY: 0, targetZ: 0,
        fovRad: 0.8, aspect: 16 / 9, near: 0.5, far: 100,
      });

      const pack: (b: number, a: boolean, s: number) => number = cullModRaw["packCullItemMeta"];
      const cx = new Float32Array([0, 0, 4, 200, 0]);
      const cy = new Float32Array([0, 0, 1, 0, 0]);
      const cz = new Float32Array([0, -60, 5, 0, 10]);
      const rad = new Float32Array([2.0, 2.0, 2.0, 2.0, 2.0]);
      const packed = new Uint32Array([
        pack(0, true, 10),   // item 0: batch 0, visible (origin)
        pack(0, true, 11),   // item 1: batch 0, behind camera -> culled
        pack(1, true, 20),   // item 2: batch 1, visible
        pack(1, true, 21),   // item 3: batch 1, far right -> culled
        pack(0, false, 12),  // item 4: batch 0, inactive -> culled
      ]);
      culler.uploadItems(cx, cy, cz, rad, packed, 5);

      const enc = device.createCommandEncoder({ label: "cull-test-enc" });
      culler.encode(enc, vp, 5);
      enc.copyBufferToBuffer(culler.indirectBuffer, culler.batchIndirectOffset(0), readIndirect, 0, 40);
      enc.copyBufferToBuffer(culler.visibleBuffer, 0, readVis, 0, visBytes);
      device.queue.submit([enc.finish()]);

      await readIndirect.mapAsync(BUF_MAP_READ);
      const ind = new Uint32Array(readIndirect.getMappedRange().slice(0));
      readIndirect.unmap();

      await readVis.mapAsync(BUF_MAP_READ);
      const visU32 = new Uint32Array(readVis.getMappedRange().slice(0));
      readVis.unmap();

      expect(ind[0]).toBe(36);
      expect(ind[1]).toBe(1);
      expect(ind[5]).toBe(24);
      expect(ind[6]).toBe(1);
      const visOffRaw: unknown = cullModRaw["CULL_VISIBLE_INDICES_OFFSET"];
      expect(typeof visOffRaw).toBe("number");
      const visBase = (typeof visOffRaw === "number" ? visOffRaw : 0) / 4;
      expect(visU32[visBase]).toBe(10);
      expect(visU32[visBase + culler.batchBase(1)]).toBe(20);

      // Fail-closed double-encode guard on same GPUCommandEncoder & RangeError bounds checks
      const enc2 = device.createCommandEncoder({ label: "cull-double-enc" });
      culler.encode(enc2, vp, 5);
      expect(() => culler.encode(enc2, vp, 5)).toThrow(/called twice/);
      enc2.finish();
      expect(() => culler.batchBase(-1)).toThrow(RangeError);
      expect(() => culler.batchIndirectOffset(2)).toThrow(RangeError);
      expect(() => pack(8, true, 0)).toThrow(RangeError);
      expect(() => pack(-1, true, 0)).toThrow(RangeError);
      expect(() => cullModRaw["createGpuFrustumCuller"]({ device, batches: [] })).toThrow(RangeError);

      // Two separate encoders submitted together in one queue.submit must NOT clobber each other's frustum
      const vpAway = new Float32Array(16);
      computeViewProjInto(view, proj, vpAway, {
        eyeX: 0, eyeY: 500, eyeZ: 0, targetX: 0, targetY: 500, targetZ: 10,
        fovRad: 0.8, aspect: 16 / 9, near: 0.5, far: 100,
      });
      const readA = device.createBuffer({ label: "read-ind-a", size: 20, usage: BUF_MAP_READ | BUF_COPY_DST });
      const readB = device.createBuffer({ label: "read-ind-b", size: 20, usage: BUF_MAP_READ | BUF_COPY_DST });
      try {
        const encA = device.createCommandEncoder({ label: "cull-multi-a" });
        culler.encode(encA, vp, 5);
        encA.copyBufferToBuffer(culler.indirectBuffer, culler.batchIndirectOffset(0), readA, 0, 20);
        const encB = device.createCommandEncoder({ label: "cull-multi-b" });
        culler.encode(encB, vpAway, 5);
        encB.copyBufferToBuffer(culler.indirectBuffer, culler.batchIndirectOffset(0), readB, 0, 20);
        device.queue.submit([encA.finish(), encB.finish()]);

        await readA.mapAsync(BUF_MAP_READ);
        const indA = new Uint32Array(readA.getMappedRange().slice(0));
        readA.unmap();
        await readB.mapAsync(BUF_MAP_READ);
        const indB = new Uint32Array(readB.getMappedRange().slice(0));
        readB.unmap();
        expect(indA[1]).toBe(1);
        expect(indB[1]).toBe(0);
      } finally {
        readA.destroy();
        readB.destroy();
      }
    } finally {
      readIndirect.destroy();
      readVis.destroy();
      culler.dispose();
    }
    assertZeroLeaks("core-render-cull");
  }, 30_000);

  test("core/render/cull clamps overflowing batch instanceCount to batchStride without corrupting batch 1", async () => {
    const device = sharedDevice;
    const vite = sharedVite;
    if (!device || !vite) throw new Error("Dawn test fixture unavailable");
    gpuErrors = [];

    const camModRaw = await vite.ssrLoadModule("/core/render/camera.ts");
    const cullModRaw = await vite.ssrLoadModule("/core/render/cull.ts");
    const batches = Array.from({ length: 8 }, () => ({ count: 36 }));
    const culler = cullModRaw["createGpuFrustumCuller"]({
      device, batches, allowReadback: true, label: "test-cull-overflow",
    });
    const visBytes: number = cullModRaw["CULL_VISIBLE_SLAB_BYTES"];
    const readIndirect = device.createBuffer({ label: "read-ov-ind", size: 160, usage: BUF_MAP_READ | BUF_COPY_DST });
    const readVis = device.createBuffer({ label: "read-ov-vis", size: visBytes, usage: BUF_MAP_READ | BUF_COPY_DST });
    try {
      const v = new Float32Array(16), p = new Float32Array(16), vp = new Float32Array(16);
      camModRaw["computeViewProjInto"](v, p, vp, {
        eyeX: 0, eyeY: 5, eyeZ: -20, targetX: 0, targetY: 0, targetZ: 0,
        fovRad: 0.8, aspect: 16 / 9, near: 0.5, far: 100,
      });
      const pack: (b: number, a: boolean, s: number) => number = cullModRaw["packCullItemMeta"];
      const total = 272;
      const cx = new Float32Array(total), cy = new Float32Array(total), cz = new Float32Array(total);
      const rad = new Float32Array(total).fill(2.0);
      const packed = new Uint32Array(total);
      for (let i = 0; i < 270; i++) packed[i] = pack(0, true, 1000 + i);
      packed[270] = pack(1, true, 9001);
      packed[271] = pack(1, true, 9002);
      culler.uploadItems(cx, cy, cz, rad, packed, total);

      const enc = device.createCommandEncoder({ label: "cull-overflow-enc" });
      culler.encode(enc, vp, total);
      enc.copyBufferToBuffer(culler.indirectBuffer, culler.batchIndirectOffset(0), readIndirect, 0, 160);
      enc.copyBufferToBuffer(culler.visibleBuffer, 0, readVis, 0, visBytes);
      device.queue.submit([enc.finish()]);

      await readIndirect.mapAsync(BUF_MAP_READ);
      const ind = new Uint32Array(readIndirect.getMappedRange().slice(0));
      readIndirect.unmap();
      await readVis.mapAsync(BUF_MAP_READ);
      const visU32 = new Uint32Array(readVis.getMappedRange().slice(0));
      readVis.unmap();

      // Batch 0 had 270 visible items -> MUST clamp to batchStride (256), never 270!
      expect(ind[1]).toBe(256);
      expect(ind[6]).toBe(2);
      const visOffRaw: unknown = cullModRaw["CULL_VISIBLE_INDICES_OFFSET"];
      const visBase = (typeof visOffRaw === "number" ? visOffRaw : 0) / 4;
      const b1Slots = [visU32[visBase + culler.batchBase(1)], visU32[visBase + culler.batchBase(1) + 1]].sort();
      expect(b1Slots).toEqual([9001, 9002]);
    } finally {
      readIndirect.destroy();
      readVis.destroy();
      culler.dispose();
    }
    assertZeroLeaks("core-render-cull-overflow");
  }, 30_000);

  test("parts/particles killY defaults disabled (y=-50 survives) and enforces explicit killY=-4.0 with 0/0/0 leaks", async () => {
    const device = sharedDevice;
    const vite = sharedVite;
    if (!device || !vite) throw new Error("Dawn test fixture unavailable");
    gpuErrors = [];

    const poolMod = await vite.ssrLoadModule("/parts/particles/pool.ts");
    const computeMod = await vite.ssrLoadModule("/parts/particles/pool.hull?compute");
    const kinOff: number = computeMod["GPU_TABLES"].VfxParticles.columns.kinematics.relOffset;

    const runProbe = async (killY: number | null): Promise<number[]> => {
      const pool = poolMod["createGpuParticlePool"]({ device, killY, allowReadback: true, label: `p-${killY}` });
      const readBuf = device.createBuffer({ label: "read-kin", size: 64, usage: BUF_MAP_READ | BUF_COPY_DST });
      try {
        for (const y of [0, -3.9, -4.1, -50]) {
          pool.spawn({ x: 0, y, z: 0, radius: 0.5, maxLife: 2.0, style: 0 });
        }
        const enc = device.createCommandEncoder({ label: "p-step" });
        pool.step(enc, 1 / 60);
        enc.copyBufferToBuffer(pool.buffer, kinOff, readBuf, 0, 64);
        device.queue.submit([enc.finish()]);
        await readBuf.mapAsync(BUF_MAP_READ);
        const f32 = new Float32Array(readBuf.getMappedRange().slice(0));
        readBuf.unmap();
        return [f32[3] ?? 0, f32[7] ?? 0, f32[11] ?? 0, f32[15] ?? 0];
      } finally {
        readBuf.destroy();
        pool.dispose();
      }
    };

    expect(await runProbe(null)).toEqual([1, 1, 1, 1]);
    expect(await runProbe(-4.0)).toEqual([1, 1, 0, 0]);
    assertZeroLeaks("parts-particles-killy");
  }, 30_000);

  test("sunny-cove proof game renders clear_day sky, calm ocean, underwater bubbles (y=-12), and 0/0/0 leaks", async () => {
    const device = sharedDevice;
    const vite = sharedVite;
    if (!device || !vite) throw new Error("Dawn test fixture unavailable");
    gpuErrors = [];

    const coveModRaw = await vite.ssrLoadModule("/tests/fixtures/cove/cove.hull?wasm");
    const renderModRaw = await vite.ssrLoadModule("/tests/fixtures/cove/render.ts");
    const mlpModRaw = await vite.ssrLoadModule("/parts/nn/mlp_infer.hull?wasm");
    const weightsMod = await vite.ssrLoadModule("/parts/nn/weights.ts");
    const poolComputeMod = await vite.ssrLoadModule("/parts/particles/pool.hull?compute");
    const kinOff: number = poolComputeMod["GPU_TABLES"].VfxParticles.columns.kinematics.relOffset;
    const posOff: number = poolComputeMod["GPU_TABLES"].VfxParticles.columns.pos_radius.relOffset;

    const prog = coveModRaw["createProgram"]();
    const mlp = mlpModRaw["createProgram"]();
    const runner = weightsMod["createWasmMlpRunner"](mlp, weightsMod["createRandomWeights"](7));
    const renderer = renderModRaw["createCoveRenderer"]({
      device, targetFormat: "rgba8unorm", width: 640, height: 360, msaaCount: 4, allowReadback: true,
    });
    const colorTex = device.createTexture({
      label: "cove-color", size: [640, 360, 1], format: "rgba8unorm",
      usage: TEX_RENDER_ATTACHMENT | TEX_COPY_SRC,
    });
    const bytesPerRow = alignBytesPerRow(640 * 4);
    const readPx = device.createBuffer({ label: "cove-px", size: bytesPerRow * 360, usage: BUF_MAP_READ | BUF_COPY_DST });
    const bubbleReadBytes = 6 * 16;
    const readKin = device.createBuffer({ label: "cove-kin", size: bubbleReadBytes, usage: BUF_MAP_READ | BUF_COPY_DST });
    const readPos = device.createBuffer({ label: "cove-pos", size: bubbleReadBytes, usage: BUF_MAP_READ | BUF_COPY_DST });
    try {
      prog.actions.reset_cove(42, 0.016666668);
      const actVec = new Float32Array(6);
      const view = colorTex.createView();
      for (let f = 0; f < 6; f++) {
        runner.inferVector(prog.tables.AgentObs.obs, 0, actVec);
        prog.actions.set_buoy_input(actVec[0] ?? 0, actVec[1] ?? 0);
        prog.actions.step_tick();
        renderer.renderFrame(prog, view, 640, 360);
      }
      const enc = device.createCommandEncoder({ label: "cove-read" });
      enc.copyTextureToBuffer({ texture: colorTex }, { buffer: readPx, bytesPerRow, rowsPerImage: 360 }, { width: 640, height: 360, depthOrArrayLayers: 1 });
      enc.copyBufferToBuffer(renderer.pool.buffer, kinOff, readKin, 0, bubbleReadBytes);
      enc.copyBufferToBuffer(renderer.pool.buffer, posOff, readPos, 0, bubbleReadBytes);
      device.queue.submit([enc.finish()]);
      await readPx.mapAsync(BUF_MAP_READ);
      const px = new Uint8Array(readPx.getMappedRange());
      let blueSky = 0;
      for (let y = 0; y < 80; y += 2) {
        for (let x = 0; x < 640; x += 4) {
          const off = y * bytesPerRow + x * 4;
          const r = px[off] ?? 0, g = px[off + 1] ?? 0, b = px[off + 2] ?? 0;
          if (b > 110 && b > r + 20 && g > 70) blueSky += 1;
        }
      }
      readPx.unmap();
      expect(blueSky).toBeGreaterThan(200);

      await readKin.mapAsync(BUF_MAP_READ);
      const kinF32 = new Float32Array(readKin.getMappedRange().slice(0));
      readKin.unmap();
      await readPos.mapAsync(BUF_MAP_READ);
      const posF32 = new Float32Array(readPos.getMappedRange().slice(0));
      readPos.unmap();
      let aliveDeepBubbles = 0;
      for (let i = 0; i < 6; i++) {
        if ((kinF32[i * 4 + 3] ?? 0) === 1.0 && (posF32[i * 4 + 1] ?? 0) < -4.0) aliveDeepBubbles += 1;
      }
      expect(aliveDeepBubbles).toBeGreaterThanOrEqual(1);
    } finally {
      readPos.destroy();
      readKin.destroy();
      readPx.destroy();
      colorTex.destroy();
      renderer.dispose();
      runner.dispose();
      prog.dispose();
    }
    assertZeroLeaks("sunny-cove-parts-proof");
  }, 30_000);

  test("default createCoreRenderTargets + createSkyPass + createOceanPass + createParticleRenderPass compose with 0 errors and 0/0/0 leaks", async () => {
    const device = sharedDevice;
    const vite = sharedVite;
    if (!device || !vite) throw new Error("Dawn test fixture unavailable");
    gpuErrors = [];

    const targetsMod = await vite.ssrLoadModule("/core/render/targets.ts");
    const camMod = await vite.ssrLoadModule("/core/render/camera.ts");
    const skyMod = await vite.ssrLoadModule("/parts/atmosphere/sky.ts");
    const oceanMod = await vite.ssrLoadModule("/parts/water/ocean.ts");
    const poolMod = await vite.ssrLoadModule("/parts/particles/pool.ts");
    const pRenderMod = await vite.ssrLoadModule("/parts/particles/render.ts");

    const format: GPUTextureFormat = "rgba8unorm";
    const rt = targetsMod["createCoreRenderTargets"](device, 160, 90, format);
    const sky = skyMod["createSkyPass"]({ device, format });
    const ocean = oceanMod["createOceanPass"]({ device, format, gridRes: 16 });
    const pool = poolMod["createGpuParticlePool"]({ device });
    const pPass = pRenderMod["createParticleRenderPass"]({ device, format, pool, depthFormat: "depth24plus" });
    const colorTex = device.createTexture({
      label: "default-compose-color", size: [160, 90, 1], format, usage: TEX_RENDER_ATTACHMENT | TEX_COPY_SRC,
    });
    try {
      const v = new Float32Array(16), p = new Float32Array(16), vp = new Float32Array(16), inv = new Float32Array(16);
      const basis = new Float32Array(9);
      camMod["computeViewProjInto"](v, p, vp, {
        eyeX: 0, eyeY: 8, eyeZ: -18, targetX: 0, targetY: 0, targetZ: 0,
        fovRad: 0.8, aspect: 160 / 90, near: 0.25, far: 400,
      }, basis);
      camMod["mat4InvertInto"](inv, vp);
      pool.spawn({ x: 0, y: 2, z: 0, radius: 0.5, maxLife: 2, style: 0 });
      sky.update(inv, [0, 8, -18], 0.5);
      ocean.update(vp, [0, 8, -18], 0.5);
      pPass.update(vp, basis);

      const enc = device.createCommandEncoder({ label: "default-compose-enc" });
      pool.step(enc, 1 / 60);
      const pass = enc.beginRenderPass({
        colorAttachments: [{
          view: rt.msaaColorView,
          resolveTarget: colorTex.createView(),
          loadOp: "clear",
          storeOp: "discard",
          clearValue: { r: 0, g: 0, b: 0, a: 1 },
        }],
        depthStencilAttachment: {
          view: rt.depthView,
          depthClearValue: 1.0,
          depthLoadOp: "clear",
          depthStoreOp: "discard",
        },
      });
      ocean.draw(pass);
      sky.draw(pass);
      pPass.draw(pass);
      pass.end();
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();
    } finally {
      colorTex.destroy();
      pPass.dispose();
      pool.dispose();
      ocean.dispose();
      sky.dispose();
      targetsMod["destroyCoreRenderTargets"](rt);
    }
    assertZeroLeaks("default-parts-compose");
  }, 30_000);
});
