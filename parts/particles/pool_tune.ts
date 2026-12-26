// GPU compute pipeline creation, resource allocation, and scratch-buffer autotuning
// for `parts/particles/pool.hull?compute`.

import {
  createShaderBindGroup,
  tuneComputeKernel,
  type HullGpuTuneSpace,
  type TuneComputeKernelOptions,
  type TuneComputeKernelResult,
} from "@hull-lang/sdk";
import poolComputeWgsl, {
  ENTRY_BINDINGS,
  ENTRY_POINTS,
  GPU_TABLES,
  STRUCT_SIZES,
  TUNE_SPACES,
} from "./pool.hull?compute";

const BUF_COPY_SRC = 0x0004;
const BUF_COPY_DST = 0x0008;
const BUF_UNIFORM = 0x0040;
const BUF_STORAGE = 0x0080;

const PARTICLE_COLS = GPU_TABLES.VfxParticles.columns;

export const STEP_PARTICLES_TUNE_SPACE: HullGpuTuneSpace = TUNE_SPACES.step_particles;

export interface ParticleStepPipelineSpec {
  readonly pipeline: GPUComputePipeline;
  readonly entryPoint: string;
  readonly workgroupSize: number;
  readonly elementsPerInvocation: number;
}

export interface ParticlePoolGpuResources {
  readonly particleBuffer: GPUBuffer;
  readonly uniformBuffer: GPUBuffer;
  readonly bindGroup: GPUBindGroup;
  readonly stepSpec: ParticleStepPipelineSpec;
}

function assertValidSlabSize(): void {
  const expected = GPU_TABLES.VfxParticles.byteLength;
  if (STRUCT_SIZES.VfxParticlesSlab !== expected) {
    throw new Error(
      `VfxParticlesSlab byte size mismatch: shader reports ${STRUCT_SIZES.VfxParticlesSlab}, expected ${expected}`,
    );
  }
}

export function createParticleStepBindGroup(
  device: GPUDevice,
  pipeline: GPUComputePipeline,
  entryPoint: string,
  uniformBuffer: GPUBuffer,
  particleBuffer: GPUBuffer,
  label: string,
): GPUBindGroup {
  const bindings =
    entryPoint === ENTRY_POINTS.step_particles_vec4
      ? ENTRY_BINDINGS.step_particles_vec4
      : entryPoint === ENTRY_POINTS.step_particles_items
        ? ENTRY_BINDINGS.step_particles_items
        : ENTRY_BINDINGS.step_particles;
  return createShaderBindGroup(
    device,
    pipeline,
    bindings,
    0,
    { _tbl_VfxStepUniforms: uniformBuffer, _tbl_VfxParticles: particleBuffer },
    { label },
  );
}

export function createDefaultParticleStepPipeline(
  device: GPUDevice,
  labelPrefix: string,
): ParticleStepPipelineSpec {
  const space = STEP_PARTICLES_TUNE_SPACE;
  const entryPoint =
    space.defaultVec === 4 && space.vec4EntryPoint !== undefined
      ? space.vec4EntryPoint
      : space.entryPoint;
  const module = device.createShaderModule({
    label: `${labelPrefix}-compute-shader`,
    code: poolComputeWgsl,
  });
  const pipeline = device.createComputePipeline({
    label: `${labelPrefix}-step-pipeline`,
    layout: "auto",
    compute: { module, entryPoint },
  });
  return {
    pipeline,
    entryPoint,
    workgroupSize: space.defaultWorkgroup,
    elementsPerInvocation: space.defaultItems * space.defaultVec,
  };
}

export function createParticlePoolGpuResources(
  device: GPUDevice,
  labelPrefix: string,
  allowReadback: boolean,
  prebuilt?: ParticleStepPipelineSpec,
): ParticlePoolGpuResources {
  assertValidSlabSize();
  const owned: GPUBuffer[] = [];
  try {
    const particleBuffer = device.createBuffer({
      label: `${labelPrefix}-particles`,
      size: STRUCT_SIZES.VfxParticlesSlab,
      usage: BUF_STORAGE | BUF_COPY_DST | (allowReadback ? BUF_COPY_SRC : 0),
    });
    owned.push(particleBuffer);

    const uniformBuffer = device.createBuffer({
      label: `${labelPrefix}-step-uniforms`,
      size: STRUCT_SIZES.VfxStepUniformsUniform,
      usage: BUF_UNIFORM | BUF_COPY_DST,
    });
    owned.push(uniformBuffer);

    const stepSpec = prebuilt ?? createDefaultParticleStepPipeline(device, labelPrefix);
    const bindGroup = createParticleStepBindGroup(
      device,
      stepSpec.pipeline,
      stepSpec.entryPoint,
      uniformBuffer,
      particleBuffer,
      `${labelPrefix}-step-bg`,
    );
    return { particleBuffer, uniformBuffer, bindGroup, stepSpec };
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
}

function seedScratchParticles(
  device: GPUDevice,
  particleBuffer: GPUBuffer,
  uniformBuffer: GPUBuffer,
): void {
  const cap = GPU_TABLES.VfxParticles.capacity;
  device.queue.writeBuffer(particleBuffer, 0, new Uint32Array([cap, 0]));

  const axisLen = new Float32Array(cap * 4);
  const kinematics = new Float32Array(cap * 4);
  const life = new Float32Array(cap * 4);
  const look = new Float32Array(cap * 4);
  const posRadius = new Float32Array(cap * 4);
  const velDrag = new Float32Array(cap * 4);

  for (let i = 0; i < cap; i++) {
    const o = i * 4;
    axisLen[o + 1] = 1.0;
    axisLen[o + 3] = 0.5;
    kinematics[o] = 9.8;
    kinematics[o + 1] = 1e-6;
    kinematics[o + 2] = 0.05;
    kinematics[o + 3] = 1.0;
    life[o + 1] = 0.5;
    life[o + 2] = 0.5;
    life[o + 3] = 1.0;
    posRadius[o] = i * 0.01;
    posRadius[o + 1] = 2.0;
    posRadius[o + 3] = 0.25;
    velDrag[o] = 1.5;
    velDrag[o + 1] = 4.0;
    velDrag[o + 2] = -1.0;
    velDrag[o + 3] = 1.5;
  }

  device.queue.writeBuffer(particleBuffer, PARTICLE_COLS.axis_len.relOffset, axisLen);
  device.queue.writeBuffer(particleBuffer, PARTICLE_COLS.kinematics.relOffset, kinematics);
  device.queue.writeBuffer(particleBuffer, PARTICLE_COLS.life.relOffset, life);
  device.queue.writeBuffer(particleBuffer, PARTICLE_COLS.look.relOffset, look);
  device.queue.writeBuffer(particleBuffer, PARTICLE_COLS.pos_radius.relOffset, posRadius);
  device.queue.writeBuffer(particleBuffer, PARTICLE_COLS.vel_drag.relOffset, velDrag);

  const uniforms = new Float32Array([cap, 0, 0, 0.75, 1 / 60, 2.0, -1.0, 0.35]);
  device.queue.writeBuffer(uniformBuffer, 0, uniforms);
}

/**
 * Autotunes `step_particles` over `(workgroup, items, vec)` against isolated scratch
 * GPU buffers and destroys all scratch allocations unconditionally before returning.
 */
export async function tuneParticleStepPipeline(
  device: GPUDevice,
  labelPrefix: string,
  tuneOpts?: TuneComputeKernelOptions,
): Promise<TuneComputeKernelResult<GPUComputePipeline>> {
  assertValidSlabSize();
  const owned: GPUBuffer[] = [];
  try {
    const scratchParticles = device.createBuffer({
      label: `${labelPrefix}-tune-particles`,
      size: STRUCT_SIZES.VfxParticlesSlab,
      usage: BUF_STORAGE | BUF_COPY_DST,
    });
    owned.push(scratchParticles);

    const scratchUniforms = device.createBuffer({
      label: `${labelPrefix}-tune-uniforms`,
      size: STRUCT_SIZES.VfxStepUniformsUniform,
      usage: BUF_UNIFORM | BUF_COPY_DST,
    });
    owned.push(scratchUniforms);

    seedScratchParticles(device, scratchParticles, scratchUniforms);

    return await tuneComputeKernel(
      device,
      poolComputeWgsl,
      STEP_PARTICLES_TUNE_SPACE,
      (pipeline, specialized) =>
        createParticleStepBindGroup(
          device,
          pipeline,
          specialized.entryPoint,
          scratchUniforms,
          scratchParticles,
          `${labelPrefix}-tune-bg`,
        ),
      GPU_TABLES.VfxParticles.capacity,
      tuneOpts,
    );
  } finally {
    for (let i = owned.length - 1; i >= 0; i--) {
      try {
        owned[i]?.destroy();
      } catch {
        // Best-effort scratch cleanup
      }
    }
  }
}
