// Typed water presets, grid builder, and drop-in WebGPU ocean pass compiled from `parts/water/ocean.hull?render`.
// Zero hand-written WGSL, transactional GPU init rollback, zero per-frame allocations.

import { createRenderBindGroup, type ShaderBindingMap } from "@hull-lang/sdk";
import rawOceanShader, {
  ENTRY_BINDINGS as RAW_OCEAN_ENTRY_BINDINGS,
  ENTRY_POINTS as RAW_OCEAN_ENTRY_POINTS,
  STRUCT_SIZES as RAW_OCEAN_STRUCT_SIZES,
} from "./ocean.hull?render";

export const oceanShader: string = rawOceanShader;
export const OCEAN_ENTRY_POINTS: { readonly vs_ocean: "vs_ocean"; readonly fs_ocean: "fs_ocean" } = RAW_OCEAN_ENTRY_POINTS;
export const OCEAN_ENTRY_BINDINGS: { readonly vs_ocean: ShaderBindingMap; readonly fs_ocean: ShaderBindingMap } = RAW_OCEAN_ENTRY_BINDINGS;
export const OCEAN_STRUCT_SIZES: {
  readonly WaveParamsSlab: number;
  readonly OceanUniformsUniform: number;
  readonly OceanVsOut: number;
} = RAW_OCEAN_STRUCT_SIZES;
export default oceanShader;

const BUF_INDEX = 0x0010;
const BUF_UNIFORM = 0x0040;
const BUF_COPY_DST = 0x0008;
const DEFAULT_GRID_RES = 148;

export type OceanPresetName = "calm" | "swell" | "storm";
export type Vec3Tuple = readonly [number, number, number];

export interface OceanWake { readonly x: number; readonly z: number; readonly vx: number; readonly vz: number }
export interface OceanWaveComponent {
  readonly dx: number; readonly dz: number; readonly freq: number;
  readonly speed: number; readonly amp: number; readonly steep: number;
}
export type OceanWaveSpectrum = readonly [OceanWaveComponent, OceanWaveComponent, OceanWaveComponent, OceanWaveComponent];

export interface SlabWaveParamsView {
  readonly amp_scale: ArrayLike<number>;
  readonly w0_dx: ArrayLike<number>; readonly w0_dz: ArrayLike<number>; readonly w0_freq: ArrayLike<number>;
  readonly w0_speed: ArrayLike<number>; readonly w0_amp: ArrayLike<number>; readonly w0_steep: ArrayLike<number>;
  readonly w1_dx: ArrayLike<number>; readonly w1_dz: ArrayLike<number>; readonly w1_freq: ArrayLike<number>;
  readonly w1_speed: ArrayLike<number>; readonly w1_amp: ArrayLike<number>; readonly w1_steep: ArrayLike<number>;
  readonly w2_dx: ArrayLike<number>; readonly w2_dz: ArrayLike<number>; readonly w2_freq: ArrayLike<number>;
  readonly w2_speed: ArrayLike<number>; readonly w2_amp: ArrayLike<number>; readonly w2_steep: ArrayLike<number>;
  readonly w3_dx: ArrayLike<number>; readonly w3_dz: ArrayLike<number>; readonly w3_freq: ArrayLike<number>;
  readonly w3_speed: ArrayLike<number>; readonly w3_amp: ArrayLike<number>; readonly w3_steep: ArrayLike<number>;
}

/** Reads `WaveParams[0]` from a compiled Hull slab into `OceanParams` overrides for 100% CPU/GPU parity. */
export function readWaveParamsFromSlab(
  slab: SlabWaveParamsView,
): { readonly waveAmp: number; readonly waves: OceanWaveSpectrum } {
  return {
    waveAmp: slab.amp_scale[0] ?? 0,
    waves: [
      { dx: slab.w0_dx[0] ?? 0, dz: slab.w0_dz[0] ?? 1, freq: slab.w0_freq[0] ?? 0.075, speed: slab.w0_speed[0] ?? 1.35, amp: slab.w0_amp[0] ?? 1.15, steep: slab.w0_steep[0] ?? 0.28 },
      { dx: slab.w1_dx[0] ?? 0.58, dz: slab.w1_dz[0] ?? 0.81, freq: slab.w1_freq[0] ?? 0.115, speed: slab.w1_speed[0] ?? 1.72, amp: slab.w1_amp[0] ?? 0.52, steep: slab.w1_steep[0] ?? 0.24 },
      { dx: slab.w2_dx[0] ?? -0.58, dz: slab.w2_dz[0] ?? 0.81, freq: slab.w2_freq[0] ?? 0.128, speed: slab.w2_speed[0] ?? 1.88, amp: slab.w2_amp[0] ?? 0.48, steep: slab.w2_steep[0] ?? 0.24 },
      { dx: slab.w3_dx[0] ?? 0, dz: slab.w3_dz[0] ?? -1, freq: slab.w3_freq[0] ?? 0.26, speed: slab.w3_speed[0] ?? 2.75, amp: slab.w3_amp[0] ?? 0.16, steep: slab.w3_steep[0] ?? 0.18 },
    ],
  };
}

function canonicalWaves(s0: number, s1: number, s2: number, s3: number): OceanWaveSpectrum {
  return [
    { dx: 0.0, dz: 1.0, freq: 0.075, speed: 1.35, amp: 1.15, steep: s0 },
    { dx: 0.58, dz: 0.81, freq: 0.115, speed: 1.72, amp: 0.52, steep: s1 },
    { dx: -0.58, dz: 0.81, freq: 0.128, speed: 1.88, amp: 0.48, steep: s2 },
    { dx: 0.0, dz: -1.0, freq: 0.26, speed: 2.75, amp: 0.16, steep: s3 },
  ];
}

const DEFAULT_WAVES: OceanWaveSpectrum = canonicalWaves(0.28, 0.24, 0.24, 0.18);

export interface OceanParams {
  readonly deepColor: Vec3Tuple; readonly shallowColor: Vec3Tuple; readonly subsurfaceColor: Vec3Tuple;
  readonly foamColor: Vec3Tuple; readonly sunColor: Vec3Tuple; readonly horizonColor: Vec3Tuple;
  readonly zenithColor: Vec3Tuple; readonly sunDir: Vec3Tuple; readonly sunIntensity: number;
  readonly waveAmp: number; readonly chopScale: number; readonly windAngle: number; readonly windSpeed: number;
  readonly foamStrength: number; readonly fresnelStrength: number; readonly skyReflectStrength: number;
  readonly glitterStrength: number; readonly subsurfaceStrength: number;
  readonly fogStart: number; readonly fogEnd: number; readonly fogDensity: number;
  readonly flash: number; readonly exposure: number; readonly gridExtent: number;
  readonly wakeHalfLength: number; readonly wakeBeam: number; readonly wakeStrength: number;
  readonly wakeTrailLength: number; readonly wakes: readonly OceanWake[]; readonly waves?: OceanWaveSpectrum;
}

export const OCEAN_PRESETS: Readonly<Record<OceanPresetName, OceanParams>> = {
  calm: {
    deepColor: [0.008, 0.075, 0.165], shallowColor: [0.025, 0.240, 0.310], subsurfaceColor: [0.030, 0.340, 0.340],
    foamColor: [0.85, 0.92, 0.96], sunColor: [1.0, 0.95, 0.84], horizonColor: [0.46, 0.70, 0.96],
    zenithColor: [0.06, 0.24, 0.72], sunDir: [0.42, 0.56, -0.71],
    sunIntensity: 1.35, waveAmp: 0.04, chopScale: 0.22,
    windAngle: 0.35, windSpeed: 3.5, foamStrength: 0.12,
    fresnelStrength: 0.78, skyReflectStrength: 0.92, glitterStrength: 0.95, subsurfaceStrength: 0.45,
    fogStart: 80.0, fogEnd: 900.0, fogDensity: 0.35, flash: 0.0, exposure: 1.05, gridExtent: 460.0,
    wakeHalfLength: 4.0, wakeBeam: 2.0, wakeStrength: 0.85, wakeTrailLength: 44.0, wakes: [],
    waves: canonicalWaves(0.10, 0.08, 0.08, 0.06),
  },
  swell: {
    deepColor: [0.005, 0.030, 0.088], shallowColor: [0.012, 0.092, 0.165], subsurfaceColor: [0.016, 0.195, 0.215],
    foamColor: [0.76, 0.84, 0.90], sunColor: [1.0, 0.90, 0.72], horizonColor: [0.34, 0.52, 0.74],
    zenithColor: [0.05, 0.16, 0.44], sunDir: [0.48, 0.40, -0.78],
    sunIntensity: 1.15, waveAmp: 0.45, chopScale: 0.62,
    windAngle: 0.40, windSpeed: 9.0, foamStrength: 0.48,
    fresnelStrength: 0.74, skyReflectStrength: 0.82, glitterStrength: 1.0, subsurfaceStrength: 0.75,
    fogStart: 45.0, fogEnd: 620.0, fogDensity: 0.62, flash: 0.0, exposure: 1.08, gridExtent: 460.0,
    wakeHalfLength: 5.0, wakeBeam: 2.5, wakeStrength: 0.95, wakeTrailLength: 52.0, wakes: [],
    waves: canonicalWaves(0.18, 0.16, 0.16, 0.12),
  },
  storm: {
    deepColor: [0.0030, 0.0090, 0.0205], shallowColor: [0.0060, 0.0310, 0.0420], subsurfaceColor: [0.011, 0.158, 0.106],
    foamColor: [0.58, 0.64, 0.70], sunColor: [1.0, 0.64, 0.265], horizonColor: [0.056, 0.082, 0.116],
    zenithColor: [0.018, 0.028, 0.056], sunDir: [0.58, 0.16, -0.80],
    sunIntensity: 1.0, waveAmp: 1.17, chopScale: 1.15,
    windAngle: 0.45, windSpeed: 18.0, foamStrength: 1.05,
    fresnelStrength: 0.68, skyReflectStrength: 0.72, glitterStrength: 1.0, subsurfaceStrength: 1.0,
    fogStart: 18.0, fogEnd: 405.0, fogDensity: 1.0, flash: 0.0, exposure: 1.10, gridExtent: 460.0,
    wakeHalfLength: 6.2, wakeBeam: 3.0, wakeStrength: 1.0, wakeTrailLength: 60.0, wakes: [],
    waves: DEFAULT_WAVES,
  },
};

export interface OceanPassOptions {
  readonly device: GPUDevice;
  readonly format: GPUTextureFormat;
  readonly preset?: OceanPresetName;
  readonly overrides?: Partial<OceanParams>;
  readonly gridRes?: number;
  readonly msaaCount?: 1 | 4;
  readonly depthFormat?: GPUTextureFormat;
  readonly encodeSrgb?: boolean;
  readonly label?: string;
}

export interface OceanPass {
  update(
    viewProj: Float32Array,
    camPos: Vec3Tuple,
    timeSec: number,
    overrides?: Partial<OceanParams>,
  ): void;
  draw(pass: GPURenderPassEncoder): void;
  getParams(): Readonly<OceanParams>;
  dispose(): void;
}

type MutableOceanParams = {
  -readonly [K in keyof OceanParams]: OceanParams[K] extends Vec3Tuple
    ? [number, number, number]
    : OceanParams[K];
};

function copyVec3(dst: [number, number, number], src: Vec3Tuple): void {
  dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2];
}

function applyOceanOverrides(dst: MutableOceanParams, src: Partial<OceanParams>): void {
  if (src.deepColor !== undefined) copyVec3(dst.deepColor, src.deepColor);
  if (src.shallowColor !== undefined) copyVec3(dst.shallowColor, src.shallowColor);
  if (src.subsurfaceColor !== undefined) copyVec3(dst.subsurfaceColor, src.subsurfaceColor);
  if (src.foamColor !== undefined) copyVec3(dst.foamColor, src.foamColor);
  if (src.sunColor !== undefined) copyVec3(dst.sunColor, src.sunColor);
  if (src.horizonColor !== undefined) copyVec3(dst.horizonColor, src.horizonColor);
  if (src.zenithColor !== undefined) copyVec3(dst.zenithColor, src.zenithColor);
  if (src.sunDir !== undefined) copyVec3(dst.sunDir, src.sunDir);
  if (src.sunIntensity !== undefined) dst.sunIntensity = src.sunIntensity;
  if (src.waveAmp !== undefined) dst.waveAmp = src.waveAmp;
  if (src.chopScale !== undefined) dst.chopScale = src.chopScale;
  if (src.windAngle !== undefined) dst.windAngle = src.windAngle;
  if (src.windSpeed !== undefined) dst.windSpeed = src.windSpeed;
  if (src.foamStrength !== undefined) dst.foamStrength = src.foamStrength;
  if (src.fresnelStrength !== undefined) dst.fresnelStrength = src.fresnelStrength;
  if (src.skyReflectStrength !== undefined) dst.skyReflectStrength = src.skyReflectStrength;
  if (src.glitterStrength !== undefined) dst.glitterStrength = src.glitterStrength;
  if (src.subsurfaceStrength !== undefined) dst.subsurfaceStrength = src.subsurfaceStrength;
  if (src.fogStart !== undefined) dst.fogStart = src.fogStart;
  if (src.fogEnd !== undefined) dst.fogEnd = src.fogEnd;
  if (src.fogDensity !== undefined) dst.fogDensity = src.fogDensity;
  if (src.flash !== undefined) dst.flash = src.flash;
  if (src.exposure !== undefined) dst.exposure = src.exposure;
  if (src.gridExtent !== undefined) dst.gridExtent = src.gridExtent;
  if (src.wakeHalfLength !== undefined) dst.wakeHalfLength = src.wakeHalfLength;
  if (src.wakeBeam !== undefined) dst.wakeBeam = src.wakeBeam;
  if (src.wakeStrength !== undefined) dst.wakeStrength = src.wakeStrength;
  if (src.wakeTrailLength !== undefined) dst.wakeTrailLength = src.wakeTrailLength;
  if (src.wakes !== undefined) dst.wakes = src.wakes;
  if (src.waves !== undefined) dst.waves = src.waves;
}

/** Builds CCW +Y-facing triangle indices for a `(gridRes + 1) x (gridRes + 1)` ocean mesh. */
export function buildOceanGridIndices(gridRes: number): Uint32Array {
  const res = Math.max(1, Math.floor(gridRes));
  const stride = res + 1;
  const out = new Uint32Array(res * res * 6);
  let k = 0;
  for (let gz = 0; gz < res; gz++) {
    const row = gz * stride;
    for (let gx = 0; gx < res; gx++) {
      const i0 = row + gx;
      const i1 = i0 + 1;
      const i2 = i0 + stride;
      out[k++] = i0; out[k++] = i2; out[k++] = i1;
      out[k++] = i1; out[k++] = i2; out[k++] = i2 + 1;
    }
  }
  return out;
}

export function createOceanPass(opts: OceanPassOptions): OceanPass {
  const { device } = opts;
  const tag = opts.label ?? "parts-ocean";
  const gridRes = Math.max(1, Math.floor(opts.gridRes ?? DEFAULT_GRID_RES));
  const base = OCEAN_PRESETS[opts.preset ?? "calm"];
  const params: MutableOceanParams = {
    ...base,
    deepColor: [base.deepColor[0], base.deepColor[1], base.deepColor[2]],
    shallowColor: [base.shallowColor[0], base.shallowColor[1], base.shallowColor[2]],
    subsurfaceColor: [base.subsurfaceColor[0], base.subsurfaceColor[1], base.subsurfaceColor[2]],
    foamColor: [base.foamColor[0], base.foamColor[1], base.foamColor[2]],
    sunColor: [base.sunColor[0], base.sunColor[1], base.sunColor[2]],
    horizonColor: [base.horizonColor[0], base.horizonColor[1], base.horizonColor[2]],
    zenithColor: [base.zenithColor[0], base.zenithColor[1], base.zenithColor[2]],
    sunDir: [base.sunDir[0], base.sunDir[1], base.sunDir[2]],
  };
  if (opts.overrides !== undefined) applyOceanOverrides(params, opts.overrides);

  const isSrgbTarget = opts.encodeSrgb !== undefined
    ? (opts.encodeSrgb ? 0.0 : 1.0)
    : (opts.format.endsWith("-srgb") ? 1.0 : 0.0);

  const uniformBytes = OCEAN_STRUCT_SIZES.OceanUniformsUniform;
  const scratch = new Float32Array(uniformBytes / 4);
  const indices = buildOceanGridIndices(gridRes);
  const indexCount = indices.length;
  const owned: GPUBuffer[] = [];
  let indexBuffer: GPUBuffer;
  let uniformBuffer: GPUBuffer;
  let pipeline: GPURenderPipeline;
  let bindGroup: GPUBindGroup;

  try {
    indexBuffer = device.createBuffer({ label: `${tag}-indices`, size: indices.byteLength, usage: BUF_INDEX | BUF_COPY_DST });
    owned.push(indexBuffer);
    device.queue.writeBuffer(indexBuffer, 0, indices.buffer, indices.byteOffset, indices.byteLength);

    uniformBuffer = device.createBuffer({ label: `${tag}-uniforms`, size: uniformBytes, usage: BUF_UNIFORM | BUF_COPY_DST });
    owned.push(uniformBuffer);

    const module = device.createShaderModule({ label: `${tag}-shader`, code: oceanShader });
    pipeline = device.createRenderPipeline({
      label: `${tag}-pipeline`,
      layout: "auto",
      vertex: { module, entryPoint: OCEAN_ENTRY_POINTS.vs_ocean },
      fragment: { module, entryPoint: OCEAN_ENTRY_POINTS.fs_ocean, targets: [{ format: opts.format }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: opts.depthFormat ?? "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
      multisample: { count: opts.msaaCount ?? 4 },
    });
    bindGroup = createRenderBindGroup(
      device, pipeline, OCEAN_ENTRY_BINDINGS.vs_ocean, OCEAN_ENTRY_BINDINGS.fs_ocean, 0,
      { _tbl_OceanUniforms: uniformBuffer }, { label: `${tag}-bg` },
    );
  } catch (err) {
    for (let i = owned.length - 1; i >= 0; i--) {
      try { owned[i]?.destroy(); } catch { /* best-effort rollback */ }
    }
    throw err;
  }

  let disposed = false;

  return {
    update(viewProj, camPos, timeSec, overrides) {
      if (disposed) return;
      if (overrides !== undefined) applyOceanOverrides(params, overrides);

      const wakeCount = Math.min(params.wakes.length, 4);
      const waves = params.waves ?? DEFAULT_WAVES;
      const w0 = waves[0], w1 = waves[1], w2 = waves[2], w3 = waves[3];
      // OceanUniformsUniform std140 layout (448 bytes / 112 f32s; alphabetical fields):
      // 0..47: cam_pos..sun_dir (0..192), 48..63: view_proj (192..256),
      // 64..87: w0..w3, w_amp, w_steep (256..352), 88..107: wake0..wake_dims (352..432), 108..111: zenith_col (432..448)
      scratch[0] = camPos[0]; scratch[1] = camPos[1]; scratch[2] = camPos[2]; scratch[3] = 0.0;
      scratch[4] = params.deepColor[0]; scratch[5] = params.deepColor[1]; scratch[6] = params.deepColor[2]; scratch[7] = params.chopScale;
      scratch[8] = timeSec; scratch[9] = params.waveAmp; scratch[10] = params.windAngle; scratch[11] = params.windSpeed;
      scratch[12] = params.flash; scratch[13] = isSrgbTarget; scratch[14] = params.exposure; scratch[15] = wakeCount;
      scratch[16] = params.foamColor[0]; scratch[17] = params.foamColor[1]; scratch[18] = params.foamColor[2]; scratch[19] = params.foamStrength;
      scratch[20] = params.fogStart; scratch[21] = params.fogEnd; scratch[22] = params.fogDensity; scratch[23] = params.fresnelStrength;
      scratch[24] = camPos[0]; scratch[25] = camPos[2]; scratch[26] = gridRes; scratch[27] = params.gridExtent;
      scratch[28] = params.horizonColor[0]; scratch[29] = params.horizonColor[1]; scratch[30] = params.horizonColor[2]; scratch[31] = params.skyReflectStrength;
      scratch[32] = params.shallowColor[0]; scratch[33] = params.shallowColor[1]; scratch[34] = params.shallowColor[2]; scratch[35] = params.glitterStrength;
      scratch[36] = params.subsurfaceColor[0]; scratch[37] = params.subsurfaceColor[1]; scratch[38] = params.subsurfaceColor[2]; scratch[39] = params.subsurfaceStrength;
      scratch[40] = params.sunColor[0]; scratch[41] = params.sunColor[1]; scratch[42] = params.sunColor[2]; scratch[43] = params.sunIntensity;
      scratch[44] = params.sunDir[0]; scratch[45] = params.sunDir[1]; scratch[46] = params.sunDir[2]; scratch[47] = 0.0;
      for (let i = 0; i < 16; i++) scratch[48 + i] = viewProj[i] ?? 0.0;
      scratch[64] = w0.dx; scratch[65] = w0.dz; scratch[66] = w0.freq; scratch[67] = w0.speed;
      scratch[68] = w1.dx; scratch[69] = w1.dz; scratch[70] = w1.freq; scratch[71] = w1.speed;
      scratch[72] = w2.dx; scratch[73] = w2.dz; scratch[74] = w2.freq; scratch[75] = w2.speed;
      scratch[76] = w3.dx; scratch[77] = w3.dz; scratch[78] = w3.freq; scratch[79] = w3.speed;
      scratch[80] = w0.amp; scratch[81] = w1.amp; scratch[82] = w2.amp; scratch[83] = w3.amp;
      scratch[84] = w0.steep; scratch[85] = w1.steep; scratch[86] = w2.steep; scratch[87] = w3.steep;
      for (let w = 0; w < 4; w++) {
        const b = 88 + w * 4;
        const wk = params.wakes[w];
        if (wk !== undefined) {
          scratch[b] = wk.x; scratch[b + 1] = wk.z; scratch[b + 2] = wk.vx; scratch[b + 3] = wk.vz;
        } else {
          scratch[b] = 0.0; scratch[b + 1] = 0.0; scratch[b + 2] = 0.0; scratch[b + 3] = 0.0;
        }
      }
      scratch[104] = params.wakeHalfLength; scratch[105] = params.wakeBeam; scratch[106] = params.wakeStrength; scratch[107] = params.wakeTrailLength;
      scratch[108] = params.zenithColor[0]; scratch[109] = params.zenithColor[1]; scratch[110] = params.zenithColor[2]; scratch[111] = 0.0;

      device.queue.writeBuffer(uniformBuffer, 0, scratch.buffer, scratch.byteOffset, scratch.byteLength);
    },

    draw(pass) {
      if (disposed) return;
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.setIndexBuffer(indexBuffer, "uint32");
      pass.drawIndexed(indexCount, 1, 0, 0, 0);
    },

    getParams() {
      return params;
    },

    dispose() {
      if (disposed) return;
      disposed = true;
      indexBuffer.destroy();
      uniformBuffer.destroy();
    },
  };
}
