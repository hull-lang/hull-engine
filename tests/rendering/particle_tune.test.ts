// Headless Dawn/Metal WebGPU verification for GPU `@tune` in `parts/particles/pool.{hull,ts}`:
// real GPU autotuning, cache hits, 0/0/0 GPU leak invariants, partial-init rollback, and
// 0-byte bit-exact parity across default vs tuned (including forced vec=4, items=4, wg=128).

import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { existsSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import {
  createTuneCache, type GpuTuneConfig, type HullGpuTuneSpace,
  type TuneCacheHandle, type TuneComputeKernelOptions,
} from "@hull-lang/sdk";
import {
  installGpuLeakGuard, requestDawnDevice, resolveHullBin,
  type DawnAdapterLike, type GpuLeakGuardHandle,
} from "@hull-lang/vite";
import { createServer, type ViteDevServer } from "vite";
import type {
  GpuParticlePool, GpuParticlePoolOptions,
  TunedGpuParticlePool, TunedGpuParticlePoolOptions,
} from "../../parts/particles/pool.ts";

const ROOT = resolve(import.meta.dir, "../..");
const SIBLING_HULL = resolve(ROOT, "../hull/zig-out/bin/hull");
const HULL_BIN =
  process.env.HULL_BIN ?? (existsSync(SIBLING_HULL) ? SIBLING_HULL : resolveHullBin(ROOT));
const DAWN_CANDIDATES = [
  ...(process.env.DAWN_WEBGPU_PATH ? [resolve(process.env.DAWN_WEBGPU_PATH)] : []),
  resolve(ROOT, "node_modules/webgpu/index.js"),
  resolve(ROOT, "../hull-cosmos/node_modules/webgpu/index.js"),
];
const HAS_DAWN_MODULE = DAWN_CANDIDATES.some((p) => existsSync(p));
const BUF_MAP_READ = 0x0001;
const BUF_COPY_DST = 0x0008;

let keepDawnAlive: { requestAdapter(): Promise<DawnAdapterLike | null> } | null = null;
let sharedDevice: GPUDevice | null = null;
let sharedGuard: GpuLeakGuardHandle | null = null;
let sharedVite: ViteDevServer | null = null;
let gpuErrors: string[] = [];

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function isGpuDevice(v: unknown): v is GPUDevice {
  return (
    isRecord(v) && "queue" in v && typeof v["createBuffer"] === "function" &&
    typeof v["createComputePipeline"] === "function" && typeof v["createCommandEncoder"] === "function"
  );
}

async function acquireDawnDevice(): Promise<GPUDevice> {
  let mod: unknown = null;
  for (const p of DAWN_CANDIDATES) {
    if (existsSync(p)) { mod = await import(pathToFileURL(p).href); break; }
  }
  if (!isRecord(mod) || typeof mod["create"] !== "function") {
    throw new Error(`Dawn 'webgpu' package not found in: ${DAWN_CANDIDATES.join(", ")}`);
  }
  if (isRecord(mod["globals"])) {
    for (const [k, v] of Object.entries(mod["globals"])) if (!(k in globalThis)) Reflect.set(globalThis, k, v);
  }
  const gpuRaw: unknown = mod["create"](["disable-dawn-features=timestamp_quantization"]);
  if (!isRecord(gpuRaw) || typeof gpuRaw["requestAdapter"] !== "function") {
    throw new Error("Dawn create() did not return a valid GPU provider");
  }
  const reqAdapter = gpuRaw["requestAdapter"];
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
    label, t: 0, b: 0, m: 0,
  });
}

async function readFullBuffer(device: GPUDevice, src: GPUBuffer, byteLength: number): Promise<Uint8Array> {
  const readBuf = device.createBuffer({
    label: "particle-parity-readback", size: byteLength, usage: BUF_MAP_READ | BUF_COPY_DST,
  });
  try {
    const enc = device.createCommandEncoder({ label: "particle-parity-copy" });
    enc.copyBufferToBuffer(src, 0, readBuf, 0, byteLength);
    device.queue.submit([enc.finish()]);
    await readBuf.mapAsync(BUF_MAP_READ);
    const bytes = new Uint8Array(readBuf.getMappedRange().slice(0));
    readBuf.unmap();
    return bytes;
  } finally {
    readBuf.destroy();
  }
}

function spawnDiverseParticles(pool: GpuParticlePool): void {
  // Non-multiple of 4/64/128/256 exercises live particles, streaks, delays, expiration, killY, and dead tail slots.
  for (let i = 0; i < 3075; i++) {
    const mode = i % 6;
    if (mode === 0) {
      pool.spawn({
        x: (i % 31) * 0.5, y: 3.0 + (i % 7) * 0.4, z: -2.0 + (i % 13) * 0.3,
        radius: 0.2, vx: 2.5, vy: 5.0, vz: -1.5, drag: 1.4, gravity: 9.8,
        maxLife: 2.0, radiusGrowth: 0.15, style: 0, shade: 0.3, opacity: 0.9, heat: 0.4,
      });
    } else if (mode === 1) {
      pool.spawn({
        x: -1.0, y: 1.5, z: 4.0, radius: 0.1, length: 0.75,
        vx: -4.0, vy: 6.5, vz: 3.0, drag: 0.8, gravity: 9.8, maxLife: 1.5, style: 1, opacity: 1.0,
      });
    } else if (mode === 2) {
      pool.spawn({ x: 0.5, y: 2.0, z: 0.5, radius: 0.3, vy: 1.5, maxLife: 1.0, delaySec: 0.08, style: 2 });
    } else if (mode === 3) {
      pool.spawn({ x: 1.0, y: 4.0, z: 1.0, radius: 0.25, vy: 0.5, maxLife: 0.04, style: 3 });
    } else if (mode === 4) {
      pool.spawn({ x: 0.0, y: -3.85, z: 0.0, radius: 0.4, vy: -3.5, gravity: 9.8, maxLife: 4.0, style: 4 });
    } else {
      pool.spawn({
        x: -3.0, y: 0.5, z: 2.0, radius: 0.35, vx: 1.0, vy: 0.2, vz: -0.5,
        drag: 0.0, gravity: 0.0, maxLife: 3.0, style: 5,
      });
    }
  }
}

function stepPoolSequence(device: GPUDevice, pool: GpuParticlePool): void {
  const steps: readonly (readonly [number, number, number])[] = [
    [1 / 60, 3.0, -1.5], [1 / 60, 3.0, -1.5], [1 / 30, -2.0, 2.5], [0.0, 1.0, 1.0],
    [1 / 60, 0.0, 4.0], [1 / 30, -1.5, -2.0], [1 / 60, 2.0, 0.5], [1 / 60, 2.0, 0.5],
  ];
  for (const [dt, wx, wz] of steps) {
    const enc = device.createCommandEncoder({ label: "particle-parity-step" });
    pool.step(enc, dt, wx, wz);
    device.queue.submit([enc.finish()]);
  }
}

describe.skipIf(!HAS_DAWN_MODULE && process.env.HULL_REQUIRE_DAWN !== "1")(
  "Dawn/Metal GPU @tune verification for parts/particles/pool",
  () => {
    beforeAll(async () => {
      process.env.HULL_BIN = HULL_BIN;
      sharedDevice = await acquireDawnDevice();
      sharedDevice.addEventListener("uncapturederror", (ev) => {
        ev.preventDefault();
        gpuErrors.push(ev.error.message.trim());
      });
      sharedGuard = installGpuLeakGuard(sharedDevice);
      sharedVite = await createServer({
        root: ROOT, server: { middlewareMode: true }, logLevel: "error", appType: "custom",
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

    test("createTunedGpuParticlePool tunes on real Dawn/Metal, caches, matches default 0-byte diff, and leaks 0 buffers", async () => {
      const device = sharedDevice;
      const vite = sharedVite;
      if (!device || !vite) throw new Error("Dawn test fixture unavailable");
      gpuErrors = [];

      const poolMod = await vite.ssrLoadModule("/parts/particles/pool.ts");
      const computeMod = await vite.ssrLoadModule("/parts/particles/pool.hull?compute");
      const createDefault: (o: GpuParticlePoolOptions) => GpuParticlePool = poolMod["createGpuParticlePool"];
      const createTuned: (o: TunedGpuParticlePoolOptions) => Promise<TunedGpuParticlePool> =
        poolMod["createTunedGpuParticlePool"];
      const space: HullGpuTuneSpace = poolMod["STEP_PARTICLES_TUNE_SPACE"];
      const slabBytes: number = computeMod["GPU_TABLES"].VfxParticles.byteLength;

      expect(space.entryPoint).toBe("step_particles");
      expect(space.vec4EntryPoint).toBe("step_particles_vec4");
      expect(space.workgroups).toEqual([32, 64, 128, 256]);
      expect(space.items).toEqual([1, 2, 4]);
      expect(space.vecs).toEqual([1, 4]);
      expect(space.bitExact).toBe(true);

      const memCache = createTuneCache({ indexedDB: null, localStorage: null });
      let lastCacheKey: string | null = null;
      const spyCache: TuneCacheHandle = {
        get backend() { return memCache.backend; },
        get: <T>(key: string) => { lastCacheKey = key; return memCache.get<T>(key); },
        set: <T>(key: string, value: T, ttlMs?: number) => { lastCacheKey = key; return memCache.set<T>(key, value, ttlMs); },
        delete: (key: string) => memCache.delete(key),
        clear: () => memCache.clear(),
        invalidate: (p) => memCache.invalidate(p),
        close: () => memCache.close(),
      };
      const tuneOpts: TuneComputeKernelOptions = { budgetMs: 5000, minSampleMs: 0.5, cache: spyCache };

      const defaultPool = createDefault({ device, killY: -4.0, allowReadback: true, label: "ref-pool" });
      const tunedPool = await createTuned({
        device, killY: -4.0, allowReadback: true, label: "tuned-pool", tune: tuneOpts,
      });

      try {
        // Only the 4 live buffers (2 per pool) may remain alive: 0 leaked scratch/timestamp buffers.
        expect(sharedGuard?.getStats().liveBuffers).toBe(4);
        expect(tunedPool.tuneResult.cached).toBe(false);
        expect(tunedPool.tuneResult.stats.completed).toBe(true);
        expect(tunedPool.tuneResult.stats.evaluations).toBeGreaterThan(0);
        expect(space.workgroups).toContain(tunedPool.tuneResult.config.workgroup);
        expect(space.items).toContain(tunedPool.tuneResult.config.items);
        expect(space.vecs).toContain(tunedPool.tuneResult.config.vec);

        expect(tunedPool.pendingCount).toBe(0);
        expect(tunedPool.disposed).toBe(false);
        spawnDiverseParticles(defaultPool);
        spawnDiverseParticles(tunedPool);
        expect(tunedPool.pendingCount).toBeGreaterThan(0);
        expect(tunedPool.flush()).toBeGreaterThan(0);
        expect(tunedPool.pendingCount).toBe(0);
        defaultPool.flush();

        stepPoolSequence(device, defaultPool);
        stepPoolSequence(device, tunedPool);

        const defaultBytes = await readFullBuffer(device, defaultPool.buffer, slabBytes);
        const tunedBytes = await readFullBuffer(device, tunedPool.buffer, slabBytes);
        expect(tunedBytes.byteLength).toBe(slabBytes);
        expect(Buffer.compare(defaultBytes, tunedBytes)).toBe(0);

        // Second call with same cache hits cache with 0 evaluations and exact same config.
        const cachedPool = await createTuned({
          device, killY: -4.0, allowReadback: true, label: "cached-pool", tune: tuneOpts,
        });
        try {
          expect(cachedPool.tuneResult.cached).toBe(true);
          expect(cachedPool.tuneResult.stats.evaluations).toBe(0);
          expect(cachedPool.tuneResult.config).toEqual(tunedPool.tuneResult.config);
        } finally {
          cachedPool.dispose();
          expect(cachedPool.disposed).toBe(true);
        }

        // Explicitly force non-default vec4 + items=4 + workgroup=128 via cache and verify 0-byte diff.
        expect(lastCacheKey).not.toBeNull();
        const forcedCfg: GpuTuneConfig = { workgroup: 128, items: 4, vec: 4 };
        if (lastCacheKey !== null) {
          await memCache.set<GpuTuneConfig>(lastCacheKey, forcedCfg);
        }
        const seededPool = await createTuned({
          device, killY: -4.0, allowReadback: true, label: "vec4-forced-pool", tune: { cache: memCache },
        });
        try {
          expect(seededPool.tuneResult.config).toEqual(forcedCfg);
          expect(seededPool.tuneResult.entryPoint).toBe("step_particles_vec4");
          expect(seededPool.tuneResult.workgroupSize).toBe(128);
          expect(seededPool.tuneResult.elementsPerInvocation).toBe(16);
          spawnDiverseParticles(seededPool);
          stepPoolSequence(device, seededPool);
          const vec4Bytes = await readFullBuffer(device, seededPool.buffer, slabBytes);
          expect(Buffer.compare(defaultBytes, vec4Bytes)).toBe(0);
        } finally {
          seededPool.dispose();
        }
        await memCache.clear();
      } finally {
        tunedPool.dispose();
        defaultPool.dispose();
        expect(tunedPool.disposed).toBe(true);
      }

      assertZeroLeaks("parts-particles-autotune-parity");
    }, 30_000);

    test("createTunedGpuParticlePool unwinds cleanly with 0/0/0 leaks on scratch, mid-tune, and live-pool faults", async () => {
      const device = sharedDevice;
      const vite = sharedVite;
      if (!device || !vite) throw new Error("Dawn test fixture unavailable");
      gpuErrors = [];

      const poolMod = await vite.ssrLoadModule("/parts/particles/pool.ts");
      const createTuned: (o: TunedGpuParticlePoolOptions) => Promise<TunedGpuParticlePool> =
        poolMod["createTunedGpuParticlePool"];

      // 1) Failure on 2nd scratch buffer allocation
      const origCreateBuffer = device.createBuffer.bind(device);
      let calls = 0;
      device.createBuffer = (desc: GPUBufferDescriptor): GPUBuffer => {
        calls += 1;
        if (calls === 2) throw new Error("fault-injection: 2nd scratch buffer failed");
        return origCreateBuffer(desc);
      };
      try {
        await expect(createTuned({ device, label: "fault-scratch" })).rejects.toThrow("2nd scratch buffer failed");
      } finally {
        device.createBuffer = origCreateBuffer;
      }
      expect(calls).toBe(2);
      assertZeroLeaks("parts-particles-autotune-fault-scratch");

      // 2) Failure during tuning (createShaderModule throws after both scratch buffers exist)
      const origCreateShader = device.createShaderModule.bind(device);
      device.createShaderModule = (): GPUShaderModule => { throw new Error("fault-injection: tune shader failed"); };
      try {
        const freshCache = createTuneCache({ indexedDB: null, localStorage: null });
        await expect(createTuned({ device, label: "fault-mid-tune", tune: { cache: freshCache } })).rejects.toThrow(
          "tune shader failed",
        );
      } finally {
        device.createShaderModule = origCreateShader;
      }
      assertZeroLeaks("parts-particles-autotune-fault-mid-tune");

      // 3) Failure building live pool AFTER tuning succeeds (fail on live uniform buffer, 4th createBuffer on cached hit)
      const warmCache = createTuneCache({ indexedDB: null, localStorage: null });
      const warmPool = await createTuned({
        device, label: "fault-live-warm", tune: { budgetMs: 5000, minSampleMs: 0.5, cache: warmCache },
      });
      warmPool.dispose();
      assertZeroLeaks("parts-particles-autotune-fault-live-warm");

      let liveCalls = 0;
      device.createBuffer = (desc: GPUBufferDescriptor): GPUBuffer => {
        liveCalls += 1;
        if (liveCalls === 4) throw new Error("fault-injection: live uniform buffer failed");
        return origCreateBuffer(desc);
      };
      try {
        await expect(createTuned({ device, label: "fault-live", tune: { cache: warmCache } })).rejects.toThrow(
          "live uniform buffer failed",
        );
      } finally {
        device.createBuffer = origCreateBuffer;
      }
      expect(liveCalls).toBe(4);
      assertZeroLeaks("parts-particles-autotune-fault-live");
    }, 30_000);
  },
);
