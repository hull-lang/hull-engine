// Typed atmosphere presets and drop-in WebGPU sky pass compiled from `parts/atmosphere/sky.hull?render`.
// Zero hand-written WGSL, transactional GPU init rollback, zero per-frame allocations.

import { createRenderBindGroup, type ShaderBindingMap } from "@hull-lang/sdk";
import rawSkyShader, {
  ENTRY_BINDINGS as RAW_SKY_ENTRY_BINDINGS,
  ENTRY_POINTS as RAW_SKY_ENTRY_POINTS,
  STRUCT_SIZES as RAW_SKY_STRUCT_SIZES,
} from "./sky.hull?render";

export const skyShader: string = rawSkyShader;
export const SKY_ENTRY_POINTS: { readonly vs_sky: "vs_sky"; readonly fs_sky: "fs_sky" } = RAW_SKY_ENTRY_POINTS;
export const SKY_ENTRY_BINDINGS: { readonly vs_sky: ShaderBindingMap; readonly fs_sky: ShaderBindingMap } = RAW_SKY_ENTRY_BINDINGS;
export const SKY_STRUCT_SIZES: { readonly SkyUniformsUniform: number; readonly SkyVsOut: number } = RAW_SKY_STRUCT_SIZES;
export default skyShader;

const BUF_UNIFORM = 0x0040;
const BUF_COPY_DST = 0x0008;

export type SkyPresetName = "clear_day" | "overcast" | "storm" | "night" | "space";
export type Vec3Tuple = readonly [number, number, number];

export interface SkyParams {
  readonly zenithColor: Vec3Tuple;
  readonly horizonColor: Vec3Tuple;
  readonly sunTint: Vec3Tuple;
  readonly cloudColor: Vec3Tuple;
  readonly sunDir: Vec3Tuple;
  readonly sunIntensity: number;
  readonly sunSize: number;
  readonly cloudCover: number;
  readonly cloudThickness: number;
  readonly cloudSpeed: number;
  readonly hazeStrength: number;
  readonly rainStrength: number;
  readonly flash: number;
  readonly windAngle: number;
  readonly camHeightOverride: number;
  readonly exposure: number;
  readonly starIntensity: number;
  readonly fogStart: number;
  readonly fogEnd: number;
  readonly fogDensity: number;
}

export const SKY_PRESETS: Readonly<Record<SkyPresetName, SkyParams>> = {
  clear_day: {
    zenithColor: [0.06, 0.24, 0.72],
    horizonColor: [0.46, 0.70, 0.96],
    sunTint: [1.0, 0.95, 0.84],
    cloudColor: [0.95, 0.97, 1.0],
    sunDir: [0.42, 0.56, -0.71],
    sunIntensity: 1.35, sunSize: 1.0,
    cloudCover: 0.0, cloudThickness: 0.20, cloudSpeed: 0.40,
    hazeStrength: 0.65, rainStrength: 0.0, flash: 0.0,
    windAngle: 0.35, camHeightOverride: 0.0, exposure: 1.05, starIntensity: 0.0,
    fogStart: 80.0, fogEnd: 900.0, fogDensity: 0.35,
  },
  overcast: {
    zenithColor: [0.18, 0.23, 0.30],
    horizonColor: [0.42, 0.47, 0.53],
    sunTint: [0.85, 0.86, 0.88],
    cloudColor: [0.40, 0.44, 0.49],
    sunDir: [0.35, 0.42, -0.84],
    sunIntensity: 0.45, sunSize: 1.40,
    cloudCover: 0.88, cloudThickness: 0.68, cloudSpeed: 0.65,
    hazeStrength: 0.85, rainStrength: 0.0, flash: 0.0,
    windAngle: 0.50, camHeightOverride: 0.0, exposure: 1.05, starIntensity: 0.0,
    fogStart: 40.0, fogEnd: 520.0, fogDensity: 0.75,
  },
  storm: {
    zenithColor: [0.018, 0.028, 0.056],
    horizonColor: [0.056, 0.082, 0.116],
    sunTint: [1.0, 0.405, 0.095],
    cloudColor: [0.046, 0.062, 0.096],
    sunDir: [0.58, 0.16, -0.80],
    sunIntensity: 1.0, sunSize: 1.10,
    cloudCover: 0.84, cloudThickness: 0.88, cloudSpeed: 1.0,
    hazeStrength: 1.0, rainStrength: 0.95, flash: 0.0,
    windAngle: 0.45, camHeightOverride: 0.0, exposure: 1.10, starIntensity: 0.0,
    fogStart: 18.0, fogEnd: 405.0, fogDensity: 1.0,
  },
  night: {
    zenithColor: [0.004, 0.008, 0.024],
    horizonColor: [0.016, 0.026, 0.052],
    sunTint: [0.55, 0.68, 0.95],
    cloudColor: [0.018, 0.024, 0.042],
    sunDir: [-0.45, 0.42, -0.79],
    sunIntensity: 0.35, sunSize: 0.80,
    cloudCover: 0.15, cloudThickness: 0.35, cloudSpeed: 0.35,
    hazeStrength: 0.45, rainStrength: 0.0, flash: 0.0,
    windAngle: 0.20, camHeightOverride: 0.0, exposure: 1.15, starIntensity: 0.90,
    fogStart: 35.0, fogEnd: 500.0, fogDensity: 0.55,
  },
  space: {
    zenithColor: [0.001, 0.0015, 0.004],
    horizonColor: [0.001, 0.0015, 0.004],
    sunTint: [1.0, 0.96, 0.90],
    cloudColor: [0.0, 0.0, 0.0],
    sunDir: [0.60, 0.36, -0.71],
    sunIntensity: 1.20, sunSize: 0.55,
    cloudCover: 0.0, cloudThickness: 0.0, cloudSpeed: 0.0,
    hazeStrength: 0.0, rainStrength: 0.0, flash: 0.0,
    windAngle: 0.0, camHeightOverride: 0.0, exposure: 1.10, starIntensity: 1.0,
    fogStart: 10000.0, fogEnd: 20000.0, fogDensity: 0.0,
  },
};

export interface SkyPassOptions {
  readonly device: GPUDevice;
  readonly format: GPUTextureFormat;
  readonly preset?: SkyPresetName;
  readonly overrides?: Partial<SkyParams>;
  readonly msaaCount?: 1 | 4;
  readonly depthFormat?: GPUTextureFormat;
  readonly encodeSrgb?: boolean;
  readonly label?: string;
}

export interface SkyPass {
  update(
    invViewProj: Float32Array,
    camPos: Vec3Tuple,
    timeSec: number,
    overrides?: Partial<SkyParams>,
  ): void;
  draw(pass: GPURenderPassEncoder): void;
  getParams(): Readonly<SkyParams>;
  dispose(): void;
}

type MutableSkyParams = {
  -readonly [K in keyof SkyParams]: SkyParams[K] extends Vec3Tuple
    ? [number, number, number]
    : SkyParams[K];
};

function copyVec3(dst: [number, number, number], src: Vec3Tuple): void {
  dst[0] = src[0];
  dst[1] = src[1];
  dst[2] = src[2];
}

function applySkyOverrides(dst: MutableSkyParams, src: Partial<SkyParams>): void {
  if (src.zenithColor !== undefined) copyVec3(dst.zenithColor, src.zenithColor);
  if (src.horizonColor !== undefined) copyVec3(dst.horizonColor, src.horizonColor);
  if (src.sunTint !== undefined) copyVec3(dst.sunTint, src.sunTint);
  if (src.cloudColor !== undefined) copyVec3(dst.cloudColor, src.cloudColor);
  if (src.sunDir !== undefined) copyVec3(dst.sunDir, src.sunDir);
  if (src.sunIntensity !== undefined) dst.sunIntensity = src.sunIntensity;
  if (src.sunSize !== undefined) dst.sunSize = src.sunSize;
  if (src.cloudCover !== undefined) dst.cloudCover = src.cloudCover;
  if (src.cloudThickness !== undefined) dst.cloudThickness = src.cloudThickness;
  if (src.cloudSpeed !== undefined) dst.cloudSpeed = src.cloudSpeed;
  if (src.hazeStrength !== undefined) dst.hazeStrength = src.hazeStrength;
  if (src.rainStrength !== undefined) dst.rainStrength = src.rainStrength;
  if (src.flash !== undefined) dst.flash = src.flash;
  if (src.windAngle !== undefined) dst.windAngle = src.windAngle;
  if (src.camHeightOverride !== undefined) dst.camHeightOverride = src.camHeightOverride;
  if (src.exposure !== undefined) dst.exposure = src.exposure;
  if (src.starIntensity !== undefined) dst.starIntensity = src.starIntensity;
  if (src.fogStart !== undefined) dst.fogStart = src.fogStart;
  if (src.fogEnd !== undefined) dst.fogEnd = src.fogEnd;
  if (src.fogDensity !== undefined) dst.fogDensity = src.fogDensity;
}

export function createSkyPass(opts: SkyPassOptions): SkyPass {
  const { device } = opts;
  const tag = opts.label ?? "parts-sky";
  const base = SKY_PRESETS[opts.preset ?? "clear_day"];
  const params: MutableSkyParams = {
    ...base,
    zenithColor: [base.zenithColor[0], base.zenithColor[1], base.zenithColor[2]],
    horizonColor: [base.horizonColor[0], base.horizonColor[1], base.horizonColor[2]],
    sunTint: [base.sunTint[0], base.sunTint[1], base.sunTint[2]],
    cloudColor: [base.cloudColor[0], base.cloudColor[1], base.cloudColor[2]],
    sunDir: [base.sunDir[0], base.sunDir[1], base.sunDir[2]],
  };
  if (opts.overrides !== undefined) applySkyOverrides(params, opts.overrides);

  // is_srgb = 1 when hardware swapchain encodes sRGB; 0 when shader applies software gamma + dither.
  const isSrgbTarget = opts.encodeSrgb !== undefined
    ? (opts.encodeSrgb ? 0.0 : 1.0)
    : (opts.format.endsWith("-srgb") ? 1.0 : 0.0);

  const uniformBytes = SKY_STRUCT_SIZES.SkyUniformsUniform;
  const scratch = new Float32Array(uniformBytes / 4);
  let uniformBuffer: GPUBuffer | null = null;
  let pipeline: GPURenderPipeline;
  let bindGroup: GPUBindGroup;

  try {
    uniformBuffer = device.createBuffer({
      label: `${tag}-uniforms`,
      size: uniformBytes,
      usage: BUF_UNIFORM | BUF_COPY_DST,
    });
    const module = device.createShaderModule({ label: `${tag}-shader`, code: skyShader });
    pipeline = device.createRenderPipeline({
      label: `${tag}-pipeline`,
      layout: "auto",
      vertex: { module, entryPoint: SKY_ENTRY_POINTS.vs_sky },
      fragment: { module, entryPoint: SKY_ENTRY_POINTS.fs_sky, targets: [{ format: opts.format }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: {
        format: opts.depthFormat ?? "depth24plus",
        depthWriteEnabled: false,
        depthCompare: "less-equal",
      },
      multisample: { count: opts.msaaCount ?? 4 },
    });
    bindGroup = createRenderBindGroup(
      device,
      pipeline,
      SKY_ENTRY_BINDINGS.vs_sky,
      SKY_ENTRY_BINDINGS.fs_sky,
      0,
      { _tbl_SkyUniforms: uniformBuffer },
      { label: `${tag}-bg` },
    );
  } catch (err) {
    try {
      uniformBuffer?.destroy();
    } catch {
      // Best-effort rollback cleanup
    }
    throw err;
  }

  const ownedUniform = uniformBuffer;
  let disposed = false;

  return {
    update(invViewProj, camPos, timeSec, overrides) {
      if (disposed) return;
      if (overrides !== undefined) applySkyOverrides(params, overrides);

      // SkyUniformsUniform std140 layout (208 bytes / 52 f32s)
      scratch[0] = camPos[0]; scratch[1] = camPos[1]; scratch[2] = camPos[2]; scratch[3] = 0.0;
      scratch[4] = params.cloudColor[0]; scratch[5] = params.cloudColor[1]; scratch[6] = params.cloudColor[2]; scratch[7] = params.cloudCover;
      scratch[8] = timeSec; scratch[9] = params.rainStrength; scratch[10] = params.flash; scratch[11] = isSrgbTarget;
      scratch[12] = params.windAngle; scratch[13] = params.camHeightOverride; scratch[14] = params.exposure; scratch[15] = params.starIntensity;
      scratch[16] = params.fogStart; scratch[17] = params.fogEnd; scratch[18] = params.fogDensity; scratch[19] = params.cloudThickness;
      scratch[20] = params.horizonColor[0]; scratch[21] = params.horizonColor[1]; scratch[22] = params.horizonColor[2]; scratch[23] = params.sunSize;
      for (let i = 0; i < 16; i++) scratch[24 + i] = invViewProj[i] ?? 0.0;
      scratch[40] = params.sunDir[0]; scratch[41] = params.sunDir[1]; scratch[42] = params.sunDir[2]; scratch[43] = params.sunIntensity;
      scratch[44] = params.sunTint[0]; scratch[45] = params.sunTint[1]; scratch[46] = params.sunTint[2]; scratch[47] = params.cloudSpeed;
      scratch[48] = params.zenithColor[0]; scratch[49] = params.zenithColor[1]; scratch[50] = params.zenithColor[2]; scratch[51] = params.hazeStrength;

      device.queue.writeBuffer(ownedUniform, 0, scratch.buffer, scratch.byteOffset, scratch.byteLength);
    },

    draw(pass) {
      if (disposed) return;
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.draw(3, 1, 0, 0);
    },

    getParams() {
      return params;
    },

    dispose() {
      if (disposed) return;
      disposed = true;
      ownedUniform.destroy();
    },
  };
}
