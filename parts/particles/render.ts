// Drop-in default GPU particle billboard & streak render pass backed by `parts/particles/render.hull?render`.
// Zero hand-written WGSL, typed @hull-lang/sdk bind groups, transactional init rollback, zero per-frame allocs.

import { createRenderBindGroup, type ShaderBindingMap } from "@hull-lang/sdk";
import type { GpuParticlePool } from "./pool";
import rawParticleRenderShader, {
  ENTRY_BINDINGS as RAW_PARTICLE_RENDER_ENTRY_BINDINGS,
  ENTRY_POINTS as RAW_PARTICLE_RENDER_ENTRY_POINTS,
  STRUCT_SIZES as RAW_PARTICLE_RENDER_STRUCT_SIZES,
} from "./render.hull?render";

export const particleRenderShader: string = rawParticleRenderShader;
export const PARTICLE_RENDER_ENTRY_POINTS: { readonly vs_particles: "vs_particles"; readonly fs_particles: "fs_particles" } = RAW_PARTICLE_RENDER_ENTRY_POINTS;
export const PARTICLE_RENDER_ENTRY_BINDINGS: { readonly vs_particles: ShaderBindingMap; readonly fs_particles: ShaderBindingMap } = RAW_PARTICLE_RENDER_ENTRY_BINDINGS;
export const PARTICLE_RENDER_STRUCT_SIZES: {
  readonly VfxParticlesSlab: number;
  readonly VfxStepUniformsUniform: number;
  readonly ParticleRenderUniformsUniform: number;
  readonly ParticleVsOut: number;
} = RAW_PARTICLE_RENDER_STRUCT_SIZES;
export default particleRenderShader;

const BUF_COPY_DST = 0x0008;
const BUF_UNIFORM = 0x0040;
const DEFAULT_TINT_COOL: readonly [number, number, number] = [0.88, 0.92, 0.96];
const DEFAULT_TINT_WARM: readonly [number, number, number] = [1.0, 0.62, 0.24];
const DEFAULT_SOFTNESS = 0.55;

export interface ParticleRenderPassOptions {
  readonly device: GPUDevice;
  readonly format: GPUTextureFormat;
  readonly pool: GpuParticlePool;
  readonly msaaCount?: 1 | 4;
  readonly depthFormat?: GPUTextureFormat;
  readonly depthCompare?: GPUCompareFunction;
  readonly blendMode?: "alpha" | "additive";
  readonly encodeSrgb?: boolean;
  readonly softness?: number;
  readonly tintCool?: readonly [number, number, number];
  readonly tintWarm?: readonly [number, number, number];
  readonly label?: string;
}

export interface ParticleRenderUpdateOverrides {
  readonly tintCool?: readonly [number, number, number];
  readonly tintWarm?: readonly [number, number, number];
  readonly exposure?: number;
  readonly softness?: number;
}

export interface ParticleRenderPass {
  readonly disposed: boolean;
  update(
    viewProj: Float32Array,
    camBasis: Float32Array,
    overrides?: ParticleRenderUpdateOverrides,
  ): void;
  draw(pass: GPURenderPassEncoder): void;
  dispose(): void;
}

export function createParticleRenderPass(opts: ParticleRenderPassOptions): ParticleRenderPass {
  const { device, pool } = opts;
  const labelPrefix = opts.label ?? "hull-particle-render";
  const msaaCount = opts.msaaCount ?? 4;
  const blendMode = opts.blendMode ?? "alpha";
  const encodeSrgbFlag = (opts.encodeSrgb ?? !opts.format.endsWith("-srgb")) ? 1 : 0;
  const baseSoftness = opts.softness ?? DEFAULT_SOFTNESS;
  const baseCool = opts.tintCool ?? DEFAULT_TINT_COOL;
  const baseWarm = opts.tintWarm ?? DEFAULT_TINT_WARM;

  const blend: GPUBlendState =
    blendMode === "additive"
      ? {
          color: { srcFactor: "src-alpha", dstFactor: "one", operation: "add" },
          alpha: { srcFactor: "zero", dstFactor: "one", operation: "add" },
        }
      : {
          color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha", operation: "add" },
          alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
        };

  const owned: GPUBuffer[] = [];
  let uniformBuffer: GPUBuffer;
  let pipeline: GPURenderPipeline;
  let bindGroup: GPUBindGroup;

  try {
    uniformBuffer = device.createBuffer({
      label: `${labelPrefix}-uniforms`,
      size: PARTICLE_RENDER_STRUCT_SIZES.ParticleRenderUniformsUniform,
      usage: BUF_UNIFORM | BUF_COPY_DST,
    });
    owned.push(uniformBuffer);

    const module = device.createShaderModule({
      label: `${labelPrefix}-shader`,
      code: particleRenderShader,
    });

    const pipelineDesc: GPURenderPipelineDescriptor = {
      label: `${labelPrefix}-pipeline`,
      layout: "auto",
      vertex: { module, entryPoint: PARTICLE_RENDER_ENTRY_POINTS.vs_particles },
      fragment: {
        module,
        entryPoint: PARTICLE_RENDER_ENTRY_POINTS.fs_particles,
        targets: [{ format: opts.format, blend }],
      },
      primitive: { topology: "triangle-list", cullMode: "none" },
      multisample: { count: msaaCount },
      ...(opts.depthFormat !== undefined
        ? {
            depthStencil: {
              format: opts.depthFormat,
              depthWriteEnabled: false,
              depthCompare: opts.depthCompare ?? "less",
            },
          }
        : {}),
    };

    pipeline = device.createRenderPipeline(pipelineDesc);

    bindGroup = createRenderBindGroup(
      device,
      pipeline,
      PARTICLE_RENDER_ENTRY_BINDINGS.vs_particles,
      PARTICLE_RENDER_ENTRY_BINDINGS.fs_particles,
      0,
      {
        _tbl_ParticleRenderUniforms: uniformBuffer,
        _tbl_VfxParticles: pool.buffer,
      },
      { label: `${labelPrefix}-bg` },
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

  const uniformScratch = new Float32Array(
    PARTICLE_RENDER_STRUCT_SIZES.ParticleRenderUniformsUniform / 4,
  );
  let isDisposed = false;

  const update = (
    viewProj: Float32Array,
    camBasis: Float32Array,
    overrides?: ParticleRenderUpdateOverrides,
  ): void => {
    if (isDisposed || pool.disposed) return;
    const cool = overrides?.tintCool ?? baseCool;
    const warm = overrides?.tintWarm ?? baseWarm;
    const exposure = overrides?.exposure ?? 1.0;
    const softness = overrides?.softness ?? baseSoftness;

    // ParticleRenderUniformsUniform std140 layout:
    // cam_right @ 0, cam_up @ 16, tint_cool @ 32, tint_warm @ 48, view_proj @ 64.
    uniformScratch[0] = camBasis[0] ?? 1; uniformScratch[1] = camBasis[1] ?? 0; uniformScratch[2] = camBasis[2] ?? 0; uniformScratch[3] = encodeSrgbFlag;
    uniformScratch[4] = camBasis[3] ?? 0; uniformScratch[5] = camBasis[4] ?? 1; uniformScratch[6] = camBasis[5] ?? 0; uniformScratch[7] = exposure;
    uniformScratch[8] = cool[0]; uniformScratch[9] = cool[1]; uniformScratch[10] = cool[2]; uniformScratch[11] = softness;
    uniformScratch[12] = warm[0]; uniformScratch[13] = warm[1]; uniformScratch[14] = warm[2]; uniformScratch[15] = 0;
    for (let i = 0; i < 16; i++) {
      uniformScratch[16 + i] = viewProj[i] ?? 0;
    }
    device.queue.writeBuffer(uniformBuffer, 0, uniformScratch.buffer, uniformScratch.byteOffset, uniformScratch.byteLength);
  };

  const draw = (pass: GPURenderPassEncoder): void => {
    if (isDisposed || pool.disposed) return;
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.draw(6, pool.capacity, 0, 0);
  };

  const dispose = (): void => {
    if (isDisposed) return;
    isDisposed = true;
    uniformBuffer.destroy();
  };

  return {
    get disposed() {
      return isDisposed;
    },
    update,
    draw,
    dispose,
  };
}
