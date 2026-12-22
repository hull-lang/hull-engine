// Reusable GPU-accelerated cosmetic particle pool backed by `parts/particles/pool.hull?compute`.
// Stages only newly spawned ring slots (contiguous per-column writeBuffer slices) and
// advances all live particles on the GPU via `dispatchCoalescedCompute` with zero per-frame allocs.

import {
  createShaderBindGroup,
  dispatchCoalescedCompute,
  type ComputeDispatchSpec,
  type ComputePassDescriptorLike,
} from "@hull-lang/sdk";
import poolComputeWgsl, {
  ENTRY_BINDINGS,
  ENTRY_POINTS,
  GPU_TABLES,
  STRUCT_SIZES,
} from "./pool.hull?compute";

const BUF_COPY_SRC = 0x0004;
const BUF_COPY_DST = 0x0008;
const BUF_UNIFORM = 0x0040;
const BUF_STORAGE = 0x0080;

const WORKGROUP_SIZE = 64;
const BATCH_CAPACITY = 512;

// Compiler-emitted canonical byte offsets from `VfxParticlesSlab` (`GPU_TABLES.VfxParticles.columns`).
export const PARTICLE_POOL_CAPACITY = GPU_TABLES.VfxParticles.capacity;
if (PARTICLE_POOL_CAPACITY <= 0 || (PARTICLE_POOL_CAPACITY & (PARTICLE_POOL_CAPACITY - 1)) !== 0) {
  throw new Error(`PARTICLE_POOL_CAPACITY must be a power of 2 (got ${PARTICLE_POOL_CAPACITY})`);
}
const PARTICLE_COLS = GPU_TABLES.VfxParticles.columns;
const COL_AXIS_LEN_OFFSET = PARTICLE_COLS.axis_len.relOffset;
const COL_KINEMATICS_OFFSET = PARTICLE_COLS.kinematics.relOffset;
const COL_LIFE_OFFSET = PARTICLE_COLS.life.relOffset;
const COL_LOOK_OFFSET = PARTICLE_COLS.look.relOffset;
const COL_POS_RADIUS_OFFSET = PARTICLE_COLS.pos_radius.relOffset;
const COL_VEL_DRAG_OFFSET = PARTICLE_COLS.vel_drag.relOffset;
const EXPECTED_SLAB_BYTES = GPU_TABLES.VfxParticles.byteLength;

export interface GpuParticlePoolOptions {
  readonly device: GPUDevice;
  readonly killY?: number | null;
  readonly windCoupling?: number;
  readonly maxWindCoupling?: number;
  readonly allowReadback?: boolean;
  readonly label?: string;
}

export interface ParticleSpawnParams {
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly radius: number;
  readonly maxLife: number;
  readonly style: number;
  readonly axisX?: number;
  readonly axisY?: number;
  readonly axisZ?: number;
  readonly length?: number;
  readonly vx?: number;
  readonly vy?: number;
  readonly vz?: number;
  readonly drag?: number;
  readonly gravity?: number;
  readonly radiusGrowth?: number;
  readonly shade?: number;
  readonly opacity?: number;
  readonly heat?: number;
  readonly seed?: number;
  readonly depthBias?: number;
  readonly delaySec?: number;
}

export interface GpuParticlePool {
  readonly buffer: GPUBuffer;
  readonly capacity: number;
  readonly pendingCount: number;
  readonly disposed: boolean;
  spawn(params: ParticleSpawnParams): number;
  spawnRaw(
    x: number, y: number, z: number, radius: number,
    axisX: number, axisY: number, axisZ: number, length: number,
    vx: number, vy: number, vz: number, drag: number,
    gravity: number, maxLife: number, radiusGrowth: number,
    style: number, shade: number, opacity: number,
    heat: number, seed: number, depthBias: number, delaySec: number,
  ): number;
  flush(): number;
  step(
    encoder: GPUCommandEncoder,
    dt: number,
    windX?: number,
    windZ?: number,
    passDescriptor?: ComputePassDescriptorLike,
  ): void;
  setKillY(killY: number | null): void;
  clear(encoder?: GPUCommandEncoder): void;
  dispose(): void;
}

export function createGpuParticlePool(opts: GpuParticlePoolOptions): GpuParticlePool {
  const { device } = opts;
  const labelPrefix = opts.label ?? "hull-particle-pool";
  const windCoupling = opts.windCoupling ?? 0.35;
  const maxWindCoupling = opts.maxWindCoupling ?? 0.75;
  let killYValue: number | null =
    opts.killY !== undefined && opts.killY !== null && Number.isFinite(opts.killY)
      ? opts.killY
      : null;

  if (STRUCT_SIZES.VfxParticlesSlab !== EXPECTED_SLAB_BYTES) {
    throw new Error(
      `VfxParticlesSlab byte size mismatch: shader reports ${STRUCT_SIZES.VfxParticlesSlab}, expected ${EXPECTED_SLAB_BYTES}`,
    );
  }

  const owned: GPUBuffer[] = [];
  let particleBuffer: GPUBuffer;
  let uniformBuffer: GPUBuffer;
  let pipeline: GPUComputePipeline;
  let bindGroup: GPUBindGroup;

  try {
    particleBuffer = device.createBuffer({
      label: `${labelPrefix}-particles`,
      size: STRUCT_SIZES.VfxParticlesSlab,
      usage: BUF_STORAGE | BUF_COPY_DST | (opts.allowReadback ? BUF_COPY_SRC : 0),
    });
    owned.push(particleBuffer);

    uniformBuffer = device.createBuffer({
      label: `${labelPrefix}-step-uniforms`,
      size: STRUCT_SIZES.VfxStepUniformsUniform,
      usage: BUF_UNIFORM | BUF_COPY_DST,
    });
    owned.push(uniformBuffer);

    const module = device.createShaderModule({
      label: `${labelPrefix}-compute-shader`,
      code: poolComputeWgsl,
    });

    pipeline = device.createComputePipeline({
      label: `${labelPrefix}-step-pipeline`,
      layout: "auto",
      compute: { module, entryPoint: ENTRY_POINTS.step_particles },
    });

    bindGroup = createShaderBindGroup(
      device,
      pipeline,
      ENTRY_BINDINGS.step_particles,
      0,
      { _tbl_VfxStepUniforms: uniformBuffer, _tbl_VfxParticles: particleBuffer },
      { label: `${labelPrefix}-step-bg` },
    );
  } catch (err) {
    for (let i = owned.length - 1; i >= 0; i--) {
      try {
        owned[i]?.destroy();
      } catch {
        // Best-effort transactional rollback
      }
    }
    throw err;
  }

  // Write `_len = capacity, _gen = 0` header so the compute shader's `_hull_gid.x >= _len` guard passes.
  const headerScratch = new Uint32Array([PARTICLE_POOL_CAPACITY, 0]);
  device.queue.writeBuffer(particleBuffer, 0, headerScratch);

  // Reusable per-column ring staging buffers (zero per-frame allocations).
  const stageAxisLen = new Float32Array(BATCH_CAPACITY * 4);
  const stageKinematics = new Float32Array(BATCH_CAPACITY * 4);
  const stageLife = new Float32Array(BATCH_CAPACITY * 4);
  const stageLook = new Float32Array(BATCH_CAPACITY * 4);
  const stagePosRadius = new Float32Array(BATCH_CAPACITY * 4);
  const stageVelDrag = new Float32Array(BATCH_CAPACITY * 4);
  const uniformScratch = new Float32Array(STRUCT_SIZES.VfxStepUniformsUniform / 4);

  const workgroupCount = Math.ceil(PARTICLE_POOL_CAPACITY / WORKGROUP_SIZE);
  const dispatchSpecs: readonly [ComputeDispatchSpec] = [
    {
      label: `${labelPrefix}-step`,
      pipeline,
      bindGroups: [bindGroup],
      workgroups: [workgroupCount, 1, 1],
    },
  ];

  let head = 0;
  let pendingStart = 0;
  let pending = 0;
  let isDisposed = false;

  const writeColumnSlice = (colOffset: number, src: Float32Array, count: number): void => {
    device.queue.writeBuffer(
      particleBuffer,
      colOffset + pendingStart * 16,
      src.buffer,
      src.byteOffset,
      count * 16,
    );
  };

  const flush = (): number => {
    if (isDisposed || pending === 0) return 0;
    const count = pending;
    writeColumnSlice(COL_AXIS_LEN_OFFSET, stageAxisLen, count);
    writeColumnSlice(COL_KINEMATICS_OFFSET, stageKinematics, count);
    writeColumnSlice(COL_LIFE_OFFSET, stageLife, count);
    writeColumnSlice(COL_LOOK_OFFSET, stageLook, count);
    writeColumnSlice(COL_POS_RADIUS_OFFSET, stagePosRadius, count);
    writeColumnSlice(COL_VEL_DRAG_OFFSET, stageVelDrag, count);
    pending = 0;
    pendingStart = head;
    return count;
  };

  const spawnRaw = (
    x: number, y: number, z: number, radius: number,
    axisX: number, axisY: number, axisZ: number, length: number,
    vx: number, vy: number, vz: number, drag: number,
    gravity: number, maxLife: number, radiusGrowth: number,
    style: number, shade: number, opacity: number,
    heat: number, seed: number, depthBias: number, delaySec: number,
  ): number => {
    if (isDisposed || maxLife <= 0) return -1;
    if (pending >= BATCH_CAPACITY || (pending > 0 && head === 0)) {
      flush();
    }
    if (pending === 0) {
      pendingStart = head;
    }

    const slot = head;
    const o = pending * 4;
    const invMaxLife = 1 / maxLife;
    const initAgeSec = -Math.max(0, delaySec);

    stagePosRadius[o] = x; stagePosRadius[o + 1] = y; stagePosRadius[o + 2] = z; stagePosRadius[o + 3] = radius;
    stageAxisLen[o] = axisX; stageAxisLen[o + 1] = axisY; stageAxisLen[o + 2] = axisZ; stageAxisLen[o + 3] = length;
    stageLife[o] = initAgeSec * invMaxLife; stageLife[o + 1] = seed; stageLife[o + 2] = heat; stageLife[o + 3] = opacity;
    stageLook[o] = style; stageLook[o + 1] = shade; stageLook[o + 2] = initAgeSec; stageLook[o + 3] = depthBias;
    stageVelDrag[o] = vx; stageVelDrag[o + 1] = vy; stageVelDrag[o + 2] = vz; stageVelDrag[o + 3] = drag;
    stageKinematics[o] = gravity; stageKinematics[o + 1] = invMaxLife; stageKinematics[o + 2] = radiusGrowth; stageKinematics[o + 3] = 1;

    pending += 1;
    head = (head + 1) & (PARTICLE_POOL_CAPACITY - 1);
    return slot;
  };

  const spawn = (p: ParticleSpawnParams): number =>
    spawnRaw(
      p.x, p.y, p.z, p.radius,
      p.axisX ?? 0, p.axisY ?? 1, p.axisZ ?? 0, p.length ?? 0,
      p.vx ?? 0, p.vy ?? 0, p.vz ?? 0, p.drag ?? 0,
      p.gravity ?? 0, p.maxLife, p.radiusGrowth ?? 0,
      p.style, p.shade ?? 0, p.opacity ?? 1,
      p.heat ?? 0, p.seed ?? 0.5, p.depthBias ?? 0, p.delaySec ?? 0,
    );

  const setKillY = (killY: number | null): void => {
    killYValue = killY !== null && Number.isFinite(killY) ? killY : null;
  };

  const step = (
    encoder: GPUCommandEncoder,
    dt: number,
    windX = 0,
    windZ = 0,
    passDescriptor?: ComputePassDescriptorLike,
  ): void => {
    if (isDisposed) return;
    flush();

    // VfxStepUniformsUniform std140 layout: counts @ offset 0, dt_env @ offset 16.
    uniformScratch[0] = PARTICLE_POOL_CAPACITY;
    uniformScratch[1] = killYValue !== null ? 1 : 0;
    uniformScratch[2] = killYValue ?? 0;
    uniformScratch[3] = maxWindCoupling;
    uniformScratch[4] = dt;
    uniformScratch[5] = windX;
    uniformScratch[6] = windZ;
    uniformScratch[7] = windCoupling;
    device.queue.writeBuffer(uniformBuffer, 0, uniformScratch.buffer, uniformScratch.byteOffset, uniformScratch.byteLength);

    dispatchCoalescedCompute(encoder, dispatchSpecs, passDescriptor);
  };

  const clear = (encoder?: GPUCommandEncoder): void => {
    if (isDisposed) return;
    head = 0;
    pendingStart = 0;
    pending = 0;
    if (encoder !== undefined) {
      encoder.clearBuffer(
        particleBuffer,
        COL_AXIS_LEN_OFFSET,
        STRUCT_SIZES.VfxParticlesSlab - COL_AXIS_LEN_OFFSET,
      );
    } else {
      device.queue.writeBuffer(particleBuffer, COL_KINEMATICS_OFFSET, new Uint8Array(PARTICLE_COLS.kinematics.bytes));
      device.queue.writeBuffer(particleBuffer, COL_LIFE_OFFSET, new Uint8Array(PARTICLE_COLS.life.bytes));
    }
    device.queue.writeBuffer(particleBuffer, 0, headerScratch);
  };

  const dispose = (): void => {
    if (isDisposed) return;
    isDisposed = true;
    pending = 0;
    particleBuffer.destroy();
    uniformBuffer.destroy();
  };

  return {
    get buffer() { return particleBuffer; },
    get capacity() { return PARTICLE_POOL_CAPACITY; },
    get pendingCount() { return pending; },
    get disposed() { return isDisposed; },
    spawn,
    spawnRaw,
    flush,
    step,
    setKillY,
    clear,
    dispose,
  };
}
