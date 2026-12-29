// Transactional GPU compute decoder for `hull-ntc` neural materials (`parts/pbr/ntc.hull?compute`).

import { createShaderBindGroup, type ShaderBindingMap } from "@hull-lang/sdk";
import rawNtcShader, {
  ENTRY_BINDINGS as RAW_NTC_ENTRY_BINDINGS,
  ENTRY_POINTS as RAW_NTC_ENTRY_POINTS,
  GPU_TABLES as RAW_NTC_GPU_TABLES,
  STRUCT_SIZES as RAW_NTC_STRUCT_SIZES,
} from "./ntc.hull?compute";
import {
  packNtcLatentsToWords,
  validateNtcData,
  type NtcMaterialData,
} from "./ntc_codec.ts";

export {
  createConstantNtcMaterial,
  decodeNtcMaterial,
  encodeNtcMaterial,
  evaluateNtcMaterialCpu,
  float16ToFloat32,
  float32ToFloat16,
  NTC_COARSE_CH,
  NTC_COARSE_COUNT,
  NTC_COARSE_RES,
  NTC_FINE_CH,
  NTC_FINE_COUNT,
  NTC_FINE_RES,
  NTC_HEADER_BYTES,
  NTC_INT4_BYTES,
  NTC_INT4_LATENT_BYTES,
  NTC_INT8_BYTES,
  NTC_INT8_LATENT_BYTES,
  NTC_MAGIC,
  NTC_MLP_BYTES,
  NTC_MLP_PARAMS,
  NTC_VERSION,
  packNtcLatentsToWords,
  type NtcMaterialData,
  type NtcQuantMode,
  type NtcSurfaceSample,
  type NtcVec3,
} from "./ntc_codec.ts";

export const ntcShader: string = rawNtcShader;
export const NTC_ENTRY_POINTS: { readonly decode_ntc_material: "decode_ntc_material" } = RAW_NTC_ENTRY_POINTS;
export const NTC_ENTRY_BINDINGS: { readonly decode_ntc_material: ShaderBindingMap } = RAW_NTC_ENTRY_BINDINGS;
export const NTC_STRUCT_SIZES: { readonly NtcDecodeCfgUniform: number } = {
  NtcDecodeCfgUniform: RAW_NTC_STRUCT_SIZES.NtcDecodeCfgUniform,
};

export interface NtcDecodeTargetOptions {
  readonly width: number;
  readonly height: number;
  readonly albedoOffset: number;
  readonly normalOffset: number;
  readonly ormOffset: number;
}

export interface NtcGpuDecoder {
  readonly disposed: boolean;
  decodeIntoTexels(
    encoder: GPUCommandEncoder,
    data: NtcMaterialData,
    texelsBuffer: GPUBuffer,
    opts: NtcDecodeTargetOptions,
  ): void;
  dispose(): void;
}

const BUF_COPY_DST = 0x0008;
const BUF_UNIFORM = 0x0040;
const BUF_STORAGE = 0x0080;

/** Creates a transactional GPU compute decoder for `hull-ntc` materials (`shader-f16` required). */
export function createNtcGpuDecoder(device: GPUDevice, opts: { readonly label?: string } = {}): NtcGpuDecoder {
  if (!device.features.has("shader-f16")) {
    throw new Error('createNtcGpuDecoder requires WebGPU feature "shader-f16" on GPUDevice');
  }
  const tag = opts.label ?? "parts-pbr-ntc";
  const owned: GPUBuffer[] = [];
  let cfgBuf: GPUBuffer, weightsBuf: GPUBuffer, latentsBuf: GPUBuffer, pipeline: GPUComputePipeline;
  const weightsTbl = RAW_NTC_GPU_TABLES.NtcWeights;
  const latentsTbl = RAW_NTC_GPU_TABLES.NtcLatents;
  try {
    cfgBuf = device.createBuffer({ label: `${tag}-cfg`, size: NTC_STRUCT_SIZES.NtcDecodeCfgUniform, usage: BUF_UNIFORM | BUF_COPY_DST });
    owned.push(cfgBuf);
    weightsBuf = device.createBuffer({ label: `${tag}-weights`, size: weightsTbl.byteLength, usage: BUF_STORAGE | BUF_COPY_DST });
    owned.push(weightsBuf);
    latentsBuf = device.createBuffer({ label: `${tag}-latents`, size: latentsTbl.byteLength, usage: BUF_STORAGE | BUF_COPY_DST });
    owned.push(latentsBuf);
    const module = device.createShaderModule({ label: `${tag}-shader`, code: ntcShader });
    pipeline = device.createComputePipeline({
      label: `${tag}-pipe`,
      layout: "auto",
      compute: { module, entryPoint: NTC_ENTRY_POINTS.decode_ntc_material },
    });
  } catch (err) {
    for (let i = owned.length - 1; i >= 0; i--) { try { owned[i]?.destroy(); } catch { /* rollback */ } }
    throw err;
  }

  const cfgScratch = new Float32Array(12);
  const usedEncoders = new WeakSet<GPUCommandEncoder>();
  let disposed = false;
  return {
    get disposed() { return disposed; },
    decodeIntoTexels(encoder, data, texelsBuffer, decodeOpts) {
      if (disposed) throw new Error("NtcGpuDecoder has been disposed");
      if (usedEncoders.has(encoder)) {
        throw new Error(
          "NtcGpuDecoder.decodeIntoTexels() called twice on the same GPUCommandEncoder; submit between decodes or create separate decoders",
        );
      }
      usedEncoders.add(encoder);
      validateNtcData(data);
      const w = Math.max(1, Math.floor(decodeOpts.width));
      const h = Math.max(1, Math.floor(decodeOpts.height));
      cfgScratch[0] = w; cfgScratch[1] = h; cfgScratch[2] = data.mode === "int8" ? 1 : 0; cfgScratch[3] = 0;
      cfgScratch[4] = decodeOpts.albedoOffset; cfgScratch[5] = decodeOpts.normalOffset; cfgScratch[6] = decodeOpts.ormOffset; cfgScratch[7] = 0;
      cfgScratch[8] = data.coarseScale; cfgScratch[9] = data.coarseMin; cfgScratch[10] = data.fineScale; cfgScratch[11] = data.fineMin;
      device.queue.writeBuffer(cfgBuf, 0, cfgScratch.buffer, cfgScratch.byteOffset, cfgScratch.byteLength);
      device.queue.writeBuffer(weightsBuf, 0, new Uint32Array([weightsTbl.capacity, 0]));
      device.queue.writeBuffer(weightsBuf, weightsTbl.columns.w.relOffset, data.weightsF16.buffer, data.weightsF16.byteOffset, data.weightsF16.byteLength);
      const latWords = packNtcLatentsToWords(data);
      device.queue.writeBuffer(latentsBuf, 0, new Uint32Array([latentsTbl.capacity, 0]));
      device.queue.writeBuffer(latentsBuf, latentsTbl.columns.words.relOffset, latWords.buffer, latWords.byteOffset, latWords.byteLength);

      const bg = createShaderBindGroup(device, pipeline, NTC_ENTRY_BINDINGS.decode_ntc_material, 0, {
        _tbl_NtcDecodeCfg: cfgBuf,
        _tbl_NtcWeights: weightsBuf,
        _tbl_NtcLatents: latentsBuf,
        _tbl_PbrTexels: texelsBuffer,
      }, { label: `${tag}-bg` });
      const pass = encoder.beginComputePass({ label: `${tag}-decode` });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8), 1);
      pass.end();
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      for (let i = owned.length - 1; i >= 0; i--) owned[i]?.destroy();
    },
  };
}
