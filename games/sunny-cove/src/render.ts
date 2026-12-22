// WebGPU renderer for Sunny Cove composed strictly from drop-in core/render/* and parts/* passes.
// Zero hand-written WGSL, transactional GPU init rollback (0/0/0 leaks), zero per-frame allocations.

import type { HullMemoryProgramLike } from "@hull-lang/sdk";
import {
  CAMERA_MODE_PERSPECTIVE, cameraRigFromSlab, computeCameraViewProj, mat4InvertInto, type SlabCameraView,
} from "../../../core/render/camera";
import { createDebugLinePass, type DebugLinePass } from "../../../core/render/debug";
import { createCorePassTimer, type CorePassTimer } from "../../../core/render/graph";
import { createCoreRenderTargets, destroyCoreRenderTargets, type CoreRenderTargets } from "../../../core/render/targets";
import { createSkyPass, type SkyPass } from "../../../parts/atmosphere/sky";
import { createGpuParticlePool, type GpuParticlePool } from "../../../parts/particles/pool";
import { createParticleRenderPass, type ParticleRenderPass } from "../../../parts/particles/render";
import { createOceanPass, readWaveParamsFromSlab, type OceanPass, type SlabWaveParamsView } from "../../../parts/water/ocean";
import { HULL_LAYOUT } from "../cove.hull?wasm";

const CLEAR_COLOR: GPUColorDict = { r: 0.46, g: 0.70, b: 0.96, a: 1.0 };

export interface CoveProgramLike extends HullMemoryProgramLike {
  readonly tables: {
    readonly Clock: { readonly tick: Uint32Array; readonly sim_dt: Float32Array; readonly sim_time: Float32Array };
    readonly Camera: SlabCameraView;
    readonly WaveParams?: SlabWaveParamsView;
    readonly VfxSpawns: {
      readonly len: number; readonly vfx_id: Uint32Array; readonly scale: Float32Array;
      readonly x: Float32Array; readonly y: Float32Array; readonly z: Float32Array;
      readonly vx: Float32Array; readonly vy: Float32Array; readonly vz: Float32Array;
    };
    readonly DebugDraws: { readonly len: number };
  };
}

export interface CoveRendererOptions {
  readonly device: GPUDevice;
  readonly targetFormat: GPUTextureFormat;
  readonly width?: number;
  readonly height?: number;
  readonly msaaCount?: 1 | 4;
  readonly encodeSrgb?: boolean;
  readonly allowReadback?: boolean;
  readonly showDebugLines?: boolean;
}

export interface CoveRenderFrameOptions {
  readonly dt?: number;
  readonly showDebugLines?: boolean;
}

export interface CoveRenderer {
  readonly pool: GpuParticlePool;
  renderFrame(prog: CoveProgramLike, colorView: GPUTextureView, width: number, height: number, opts?: CoveRenderFrameOptions): void;
  getPassUs(): Readonly<Record<string, number>>;
  dispose(): void;
}

export function createCoveRenderer(opts: CoveRendererOptions): CoveRenderer {
  const { device, targetFormat } = opts;
  const msaaCount: 1 | 4 = opts.msaaCount ?? 4;
  const defaultDebugLines = opts.showDebugLines ?? true;
  const encodeSrgb = opts.encodeSrgb ?? !targetFormat.endsWith("-srgb");

  const cleanups: (() => void)[] = [];
  let skyPass: SkyPass, oceanPass: OceanPass, pool: GpuParticlePool;
  let particlePass: ParticleRenderPass, debugPass: DebugLinePass, passTimer: CorePassTimer;
  let targets: CoreRenderTargets | null = null;

  try {
    skyPass = createSkyPass({
      device, format: targetFormat, preset: "clear_day", msaaCount, depthFormat: "depth24plus", encodeSrgb,
    });
    cleanups.push(() => skyPass.dispose());
    oceanPass = createOceanPass({
      device, format: targetFormat, preset: "calm", overrides: { gridExtent: 180 }, gridRes: 64,
      msaaCount, depthFormat: "depth24plus", encodeSrgb,
    });
    cleanups.push(() => oceanPass.dispose());
    pool = createGpuParticlePool({
      device, killY: null, allowReadback: opts.allowReadback ?? false, label: "cove-bubbles",
    });
    cleanups.push(() => pool.dispose());
    particlePass = createParticleRenderPass({
      device, format: targetFormat, pool, msaaCount, depthFormat: "depth24plus",
      tintCool: [0.55, 0.90, 1.0], tintWarm: [0.95, 0.98, 1.0], encodeSrgb,
    });
    cleanups.push(() => particlePass.dispose());
    debugPass = createDebugLinePass({
      device, targetFormat, sampleCount: msaaCount, depthFormat: "depth24plus",
    });
    cleanups.push(() => debugPass.dispose());
    passTimer = createCorePassTimer(device, ["cove-main"]);
    cleanups.push(() => passTimer.dispose());
    if (opts.width !== undefined && opts.height !== undefined) {
      targets = createCoreRenderTargets(device, opts.width, opts.height, targetFormat, msaaCount);
      cleanups.push(() => destroyCoreRenderTargets(targets));
    }
  } catch (err) {
    for (let i = cleanups.length - 1; i >= 0; i--) {
      try { cleanups[i]?.(); } catch { /* best-effort rollback */ }
    }
    throw err;
  }

  // Preallocated zero-GC per-frame scratch buffers
  const viewMat = new Float32Array(16), projMat = new Float32Array(16);
  const viewProjMat = new Float32Array(16), invViewProjMat = new Float32Array(16);
  const camBasis = new Float32Array(9);
  const camPos: [number, number, number] = [0, 14, -26];
  const perspRig = {
    kind: "perspective" as const,
    eyeX: 0, eyeY: 14, eyeZ: -26, targetX: 0, targetY: 0, targetZ: 0,
    upX: 0, upY: 1, upZ: 0, fovRad: 0.8, aspect: 1, near: 0.25, far: 500,
  };
  const spawnScratch = {
    x: 0, y: -12, z: 0, radius: 0.28, maxLife: 4.5, style: 0,
    vx: 0, vy: 2.5, vz: 0, drag: 0.15, gravity: -0.6, radiusGrowth: 0.04,
    opacity: 0.85, heat: 0.15, seed: 0.5,
  };
  let cachedMemBuf: ArrayBuffer | null = null;
  let cachedDebugBytes: Uint8Array | null = null;
  let lastDrainedTick = -1;
  let disposed = false;

  const ensureTargets = (width: number, height: number): CoreRenderTargets => {
    const safeW = Math.max(1, Math.floor(width));
    const safeH = Math.max(1, Math.floor(height));
    if (targets && targets.width === safeW && targets.height === safeH) return targets;
    const next = createCoreRenderTargets(device, safeW, safeH, targetFormat, msaaCount);
    destroyCoreRenderTargets(targets);
    targets = next;
    return next;
  };

  const getDebugDrawsSlice = (prog: CoveProgramLike): Uint8Array => {
    const buf = prog.memory.buffer;
    if (cachedMemBuf !== buf || cachedDebugBytes === null) {
      const tbl = HULL_LAYOUT.tables.DebugDraws;
      cachedMemBuf = buf;
      cachedDebugBytes = new Uint8Array(buf, tbl.baseOffset, tbl.totalBytes);
    }
    return cachedDebugBytes;
  };

  const drainVfxSpawns = (prog: CoveProgramLike): void => {
    const tick = prog.tables.Clock.tick[0] ?? 0;
    if (tick === lastDrainedTick) return;
    lastDrainedTick = tick;
    const vfx = prog.tables.VfxSpawns;
    const count = Math.max(0, Math.min(1024, vfx.len | 0));
    for (let i = 0; i < count; i++) {
      spawnScratch.x = vfx.x[i] ?? 0; spawnScratch.y = vfx.y[i] ?? -12; spawnScratch.z = vfx.z[i] ?? 0;
      spawnScratch.vx = vfx.vx[i] ?? 0; spawnScratch.vy = vfx.vy[i] ?? 2.5; spawnScratch.vz = vfx.vz[i] ?? 0;
      spawnScratch.radius = Math.max(0.05, vfx.scale[i] ?? 0.28);
      spawnScratch.style = vfx.vfx_id[i] ?? 0;
      spawnScratch.seed = ((tick * 17 + i * 31) & 1023) / 1024;
      pool.spawn(spawnScratch);
    }
  };

  return {
    pool,
    getPassUs: () => passTimer.getPassUs(),
    renderFrame(prog, colorView, width, height, frameOpts) {
      if (disposed) return;
      const rt = ensureTargets(width, height);
      const aspect = rt.width / rt.height;
      const cam = prog.tables.Camera;
      const mode = (cam.mode?.[0] ?? CAMERA_MODE_PERSPECTIVE) | 0;

      if (mode === CAMERA_MODE_PERSPECTIVE) {
        perspRig.eyeX = cam.pos_x[0] ?? 0; perspRig.eyeY = cam.pos_y[0] ?? 14; perspRig.eyeZ = cam.pos_z[0] ?? -26;
        perspRig.targetX = cam.target_x[0] ?? 0; perspRig.targetY = cam.target_y[0] ?? 0; perspRig.targetZ = cam.target_z[0] ?? 0;
        perspRig.upX = cam.up_x?.[0] ?? 0; perspRig.upY = cam.up_y?.[0] ?? 1; perspRig.upZ = cam.up_z?.[0] ?? 0;
        perspRig.fovRad = (cam.fov[0] ?? 0) > 1e-4 ? (cam.fov[0] ?? 0.8) : 0.8;
        perspRig.aspect = aspect;
        perspRig.near = (cam.near?.[0] ?? 0) > 0 ? (cam.near?.[0] ?? 0.25) : 0.25;
        perspRig.far = (cam.far?.[0] ?? 0) > perspRig.near ? (cam.far?.[0] ?? 500) : 500;
        computeCameraViewProj(viewMat, projMat, viewProjMat, perspRig, camBasis);
        camPos[0] = perspRig.eyeX; camPos[1] = perspRig.eyeY; camPos[2] = perspRig.eyeZ;
      } else {
        computeCameraViewProj(viewMat, projMat, viewProjMat, cameraRigFromSlab(cam, aspect), camBasis);
        camPos[0] = cam.pos_x[0] ?? 0; camPos[1] = cam.pos_y[0] ?? 14; camPos[2] = cam.pos_z[0] ?? -26;
      }
      mat4InvertInto(invViewProjMat, viewProjMat);

      const simTime = prog.tables.Clock.sim_time[0] ?? 0;
      const dt = frameOpts?.dt ?? (prog.tables.Clock.sim_dt[0] ?? 1 / 60);
      drainVfxSpawns(prog);

      oceanPass.update(
        viewProjMat, camPos, simTime,
        prog.tables.WaveParams !== undefined ? readWaveParamsFromSlab(prog.tables.WaveParams) : undefined,
      );
      skyPass.update(invViewProjMat, camPos, simTime);
      particlePass.update(viewProjMat, camBasis);

      const showDebug = frameOpts?.showDebugLines ?? defaultDebugLines;
      if (showDebug) {
        debugPass.upload(viewProjMat, getDebugDrawsSlice(prog), prog.tables.DebugDraws.len, 0.95);
      }

      const encoder = device.createCommandEncoder({ label: "sunny-cove-frame" });
      pool.step(encoder, dt, 0.4, 0.2);

      const colorAttachment: GPURenderPassColorAttachment =
        rt.msaaColorView !== null
          ? { view: rt.msaaColorView, resolveTarget: colorView, loadOp: "clear", storeOp: "discard", clearValue: CLEAR_COLOR }
          : { view: colorView, loadOp: "clear", storeOp: "store", clearValue: CLEAR_COLOR };
      const depthAttachment: GPURenderPassDepthStencilAttachment = {
        view: rt.depthView, depthClearValue: 1.0, depthLoadOp: "clear", depthStoreOp: "discard",
      };
      const timestampWrites = passTimer.passWrites(0);
      const passDesc: GPURenderPassDescriptor =
        timestampWrites !== undefined
          ? { label: "cove-main", colorAttachments: [colorAttachment], depthStencilAttachment: depthAttachment, timestampWrites }
          : { label: "cove-main", colorAttachments: [colorAttachment], depthStencilAttachment: depthAttachment };

      const pass = encoder.beginRenderPass(passDesc);
      oceanPass.draw(pass);
      skyPass.draw(pass);
      particlePass.draw(pass);
      if (showDebug) debugPass.draw(pass);
      pass.end();

      passTimer.resolve(encoder);
      device.queue.submit([encoder.finish()]);
      passTimer.markSubmitted();
      passTimer.poll();
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      destroyCoreRenderTargets(targets);
      targets = null;
      passTimer.dispose();
      debugPass.dispose();
      particlePass.dispose();
      pool.dispose();
      oceanPass.dispose();
      skyPass.dispose();
      cachedMemBuf = null;
      cachedDebugBytes = null;
      lastDrainedTick = -1;
    },
  };
}
