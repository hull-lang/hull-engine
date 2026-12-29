// Pure-TypeScript binary codec, IEEE-754 f16 helpers, latent packer, and deterministic CPU
// reference evaluator for `hull-ntc` 51 KB INT4 / 99 KB INT8 neural materials.

export const NTC_MAGIC = "HNTC";
export const NTC_VERSION = 1;
export const NTC_HEADER_BYTES = 64;
export const NTC_COARSE_RES = 64;
export const NTC_COARSE_CH = 8;
export const NTC_FINE_RES = 128;
export const NTC_FINE_CH = 4;
export const NTC_COARSE_COUNT = NTC_COARSE_RES * NTC_COARSE_RES * NTC_COARSE_CH; // 32,768
export const NTC_FINE_COUNT = NTC_FINE_RES * NTC_FINE_RES * NTC_FINE_CH; // 65,536
export const NTC_MLP_PARAMS = 12 * 32 + 32 + 32 * 32 + 32 + 32 * 8 + 8; // 1,736 f16 params
export const NTC_MLP_BYTES = NTC_MLP_PARAMS * 2; // 3,472 bytes
export const NTC_INT4_LATENT_BYTES = (NTC_COARSE_COUNT + NTC_FINE_COUNT) / 2; // 49,152 bytes
export const NTC_INT8_LATENT_BYTES = NTC_COARSE_COUNT + NTC_FINE_COUNT; // 98,304 bytes
export const NTC_INT4_BYTES = NTC_HEADER_BYTES + NTC_MLP_BYTES + NTC_INT4_LATENT_BYTES; // 52,688 B (~51.45 KiB)
export const NTC_INT8_BYTES = NTC_HEADER_BYTES + NTC_MLP_BYTES + NTC_INT8_LATENT_BYTES; // 101,840 B (~99.45 KiB)

export type NtcQuantMode = "int4" | "int8";
export type NtcVec3 = readonly [number, number, number];

export interface NtcSurfaceSample {
  readonly albedo: NtcVec3;
  readonly roughness: number;
  readonly normal: NtcVec3;
  readonly metallic: number;
  readonly ao: number;
  readonly emissive: NtcVec3;
}

export interface NtcMaterialData {
  readonly mode: NtcQuantMode;
  readonly coarseScale: number;
  readonly coarseMin: number;
  readonly fineScale: number;
  readonly fineMin: number;
  readonly weightsF16: Uint16Array;
  readonly coarseLatents: Uint8Array;
  readonly fineLatents: Uint8Array;
}

const F32_BUF = new Float32Array(1);
const U32_BUF = new Uint32Array(F32_BUF.buffer);

/** Converts a finite JS number to IEEE-754 binary16 (exact round-to-nearest-even). */
export function float32ToFloat16(val: number): number {
  if (!Number.isFinite(val)) return val !== val ? 0x7e00 : val > 0 ? 0x7c00 : 0xfc00;
  F32_BUF[0] = val;
  const bits = U32_BUF[0] ?? 0;
  const sign = (bits >>> 16) & 0x8000;
  const exp = ((bits >>> 23) & 0xff) - 127 + 15;
  const mant = bits & 0x7fffff;
  if (exp <= 0) {
    if (exp < -10) return sign;
    const shift = 14 - exp;
    const full = mant | 0x800000;
    const half = full >>> shift;
    const rem = full & ((1 << shift) - 1);
    const mid = 1 << (shift - 1);
    const roundUp = rem > mid || (rem === mid && (half & 1) !== 0);
    return sign | (half + (roundUp ? 1 : 0));
  }
  if (exp >= 31) return sign | 0x7c00;
  const rounded = mant + 0x0fff + ((mant >>> 13) & 1);
  if ((rounded & 0x800000) !== 0) return sign | ((exp + 1) << 10);
  return sign | (exp << 10) | (rounded >>> 13);
}

/** Converts an IEEE-754 binary16 bit pattern to float32. */
export function float16ToFloat32(h: number): number {
  const s = (h & 0x8000) << 16;
  const e = (h >>> 10) & 0x1f;
  const m = h & 0x03ff;
  if (e === 0) {
    if (m === 0) return s !== 0 ? -0 : 0;
    let shift = 0;
    let mm = m;
    while ((mm & 0x0400) === 0) { mm <<= 1; shift++; }
    U32_BUF[0] = s | ((127 - 14 - shift) << 23) | ((mm & 0x03ff) << 13);
    return F32_BUF[0] ?? 0;
  }
  if (e === 31) {
    U32_BUF[0] = s | 0x7f800000 | (m << 13);
    return F32_BUF[0] ?? 0;
  }
  U32_BUF[0] = s | ((e + (127 - 15)) << 23) | (m << 13);
  return F32_BUF[0] ?? 0;
}

export function validateNtcData(data: NtcMaterialData): void {
  if (data.mode !== "int4" && data.mode !== "int8") throw new RangeError(`Unsupported NTC mode "${String(data.mode)}"`);
  if (!Number.isFinite(data.coarseScale) || !Number.isFinite(data.coarseMin) || !Number.isFinite(data.fineScale) || !Number.isFinite(data.fineMin)) {
    throw new RangeError("NTC quantization scale/min must be finite numbers");
  }
  if (data.weightsF16.length !== NTC_MLP_PARAMS) throw new RangeError(`NTC weightsF16 length=${data.weightsF16.length} != ${NTC_MLP_PARAMS}`);
  if (data.coarseLatents.length !== NTC_COARSE_COUNT) throw new RangeError(`NTC coarseLatents length=${data.coarseLatents.length} != ${NTC_COARSE_COUNT}`);
  if (data.fineLatents.length !== NTC_FINE_COUNT) throw new RangeError(`NTC fineLatents length=${data.fineLatents.length} != ${NTC_FINE_COUNT}`);
}

/** Encodes a validated `hull-ntc` material into a 52,688 B (INT4) or 101,840 B (INT8) binary blob. */
export function encodeNtcMaterial(data: NtcMaterialData): Uint8Array {
  validateNtcData(data);
  const isInt8 = data.mode === "int8";
  const out = new Uint8Array(isInt8 ? NTC_INT8_BYTES : NTC_INT4_BYTES);
  const dv = new DataView(out.buffer);
  out[0] = 0x48; out[1] = 0x4e; out[2] = 0x54; out[3] = 0x43; // "HNTC"
  dv.setUint32(4, NTC_VERSION, true);
  dv.setUint32(8, isInt8 ? 1 : 0, true);
  dv.setUint32(12, NTC_COARSE_RES, true);
  dv.setUint32(16, NTC_FINE_RES, true);
  dv.setUint32(20, NTC_MLP_PARAMS, true);
  dv.setFloat32(24, data.coarseScale, true);
  dv.setFloat32(28, data.coarseMin, true);
  dv.setFloat32(32, data.fineScale, true);
  dv.setFloat32(36, data.fineMin, true);

  let off = NTC_HEADER_BYTES;
  for (let i = 0; i < NTC_MLP_PARAMS; i++) dv.setUint16(off + i * 2, data.weightsF16[i] ?? 0, true);
  off += NTC_MLP_BYTES;
  if (isInt8) {
    out.set(data.coarseLatents, off);
    out.set(data.fineLatents, off + NTC_COARSE_COUNT);
  } else {
    for (let i = 0; i < NTC_COARSE_COUNT; i += 2) {
      out[off++] = ((data.coarseLatents[i] ?? 0) & 0x0f) | (((data.coarseLatents[i + 1] ?? 0) & 0x0f) << 4);
    }
    for (let i = 0; i < NTC_FINE_COUNT; i += 2) {
      out[off++] = ((data.fineLatents[i] ?? 0) & 0x0f) | (((data.fineLatents[i + 1] ?? 0) & 0x0f) << 4);
    }
  }
  return out;
}

/** Strictly parses and validates a binary `hull-ntc` blob into typed MLP weights and latent arrays. */
export function decodeNtcMaterial(bytes: Uint8Array): NtcMaterialData {
  if (bytes.byteLength < NTC_HEADER_BYTES) throw new RangeError(`NTC blob too short (${bytes.byteLength}B)`);
  if (bytes[0] !== 0x48 || bytes[1] !== 0x4e || bytes[2] !== 0x54 || bytes[3] !== 0x43) {
    throw new Error("Invalid NTC blob magic (expected HNTC)");
  }
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (dv.getUint32(4, true) !== NTC_VERSION) throw new Error(`Unsupported NTC version ${dv.getUint32(4, true)}`);
  const modeCode = dv.getUint32(8, true);
  if (modeCode !== 0 && modeCode !== 1) throw new Error(`Invalid NTC quant mode ${modeCode}`);
  const mode: NtcQuantMode = modeCode === 1 ? "int8" : "int4";
  const expected = mode === "int8" ? NTC_INT8_BYTES : NTC_INT4_BYTES;
  if (bytes.byteLength !== expected) throw new RangeError(`NTC ${mode} blob length=${bytes.byteLength} != expected ${expected}`);
  if (dv.getUint32(12, true) !== NTC_COARSE_RES || dv.getUint32(16, true) !== NTC_FINE_RES || dv.getUint32(20, true) !== NTC_MLP_PARAMS) {
    throw new Error("NTC blob header grid/MLP dimensions mismatch");
  }
  const coarseScale = dv.getFloat32(24, true);
  const coarseMin = dv.getFloat32(28, true);
  const fineScale = dv.getFloat32(32, true);
  const fineMin = dv.getFloat32(36, true);
  if (!Number.isFinite(coarseScale) || !Number.isFinite(coarseMin) || !Number.isFinite(fineScale) || !Number.isFinite(fineMin)) {
    throw new Error("NTC blob contains non-finite quantization scale/min");
  }

  const weightsF16 = new Uint16Array(NTC_MLP_PARAMS);
  let off = NTC_HEADER_BYTES;
  for (let i = 0; i < NTC_MLP_PARAMS; i++) weightsF16[i] = dv.getUint16(off + i * 2, true);
  off += NTC_MLP_BYTES;

  const coarseLatents = new Uint8Array(NTC_COARSE_COUNT);
  const fineLatents = new Uint8Array(NTC_FINE_COUNT);
  if (mode === "int8") {
    coarseLatents.set(bytes.subarray(off, off + NTC_COARSE_COUNT));
    fineLatents.set(bytes.subarray(off + NTC_COARSE_COUNT, off + NTC_COARSE_COUNT + NTC_FINE_COUNT));
  } else {
    for (let i = 0; i < NTC_COARSE_COUNT; i += 2) {
      const b = bytes[off++] ?? 0;
      coarseLatents[i] = b & 0x0f;
      coarseLatents[i + 1] = (b >>> 4) & 0x0f;
    }
    for (let i = 0; i < NTC_FINE_COUNT; i += 2) {
      const b = bytes[off++] ?? 0;
      fineLatents[i] = b & 0x0f;
      fineLatents[i + 1] = (b >>> 4) & 0x0f;
    }
  }
  return { mode, coarseScale, coarseMin, fineScale, fineMin, weightsF16, coarseLatents, fineLatents };
}

function logitSafe(p: number): number {
  const c = Math.max(0.0005, Math.min(0.9995, p));
  return Math.log(c / (1 - c));
}

/** Synthesizes a valid `hull-ntc` blob encoding a constant target PBR material via MLP output biases. */
export function createConstantNtcMaterial(
  sample: { readonly albedo: NtcVec3; readonly normal?: NtcVec3; readonly ao?: number; readonly roughness?: number; readonly metallic?: number },
  mode: NtcQuantMode = "int4",
): Uint8Array {
  const weightsF16 = new Uint16Array(NTC_MLP_PARAMS);
  const b3Off = 12 * 32 + 32 + 32 * 32 + 32 + 32 * 8;
  const n = sample.normal ?? [0, 0, 1];
  const targets = [
    sample.albedo[0], sample.albedo[1], sample.albedo[2],
    n[0] * 0.5 + 0.5, n[1] * 0.5 + 0.5,
    sample.ao ?? 1.0, sample.roughness ?? 0.5, sample.metallic ?? 0.0,
  ];
  for (let k = 0; k < 8; k++) weightsF16[b3Off + k] = float32ToFloat16(logitSafe(targets[k] ?? 0.5));
  const inv = 1 / (mode === "int8" ? 255 : 15);
  return encodeNtcMaterial({
    mode, coarseScale: inv, coarseMin: 0, fineScale: inv, fineMin: 0,
    weightsF16, coarseLatents: new Uint8Array(NTC_COARSE_COUNT), fineLatents: new Uint8Array(NTC_FINE_COUNT),
  });
}

/** Packs decoded NTC latents into `NtcLatents[24576]` u32 words matching `parts/pbr/ntc.hull`. */
export function packNtcLatentsToWords(data: NtcMaterialData): Uint32Array {
  validateNtcData(data);
  const words = new Uint32Array(24576);
  if (data.mode === "int8") {
    const dv = new DataView(words.buffer);
    for (let i = 0; i < NTC_COARSE_COUNT; i++) dv.setUint8(i, data.coarseLatents[i] ?? 0);
    for (let i = 0; i < NTC_FINE_COUNT; i++) dv.setUint8(NTC_COARSE_COUNT + i, data.fineLatents[i] ?? 0);
    return words;
  }
  for (let p = 0; p < 4096; p++) {
    const b = p * 8;
    let w = 0;
    for (let c = 0; c < 8; c++) w |= ((data.coarseLatents[b + c] ?? 0) & 0x0f) << (c * 4);
    words[p] = w >>> 0;
  }
  for (let p = 0; p < 16384; p += 2) {
    const b0 = p * 4;
    const b1 = (p + 1) * 4;
    let w = 0;
    for (let c = 0; c < 4; c++) {
      w |= ((data.fineLatents[b0 + c] ?? 0) & 0x0f) << (c * 4);
      w |= ((data.fineLatents[b1 + c] ?? 0) & 0x0f) << (16 + c * 4);
    }
    words[4096 + (p >>> 1)] = w >>> 0;
  }
  return words;
}

/** Deterministic CPU reference evaluator matching `decode_ntc_material` in `parts/pbr/ntc.hull`. */
export function evaluateNtcMaterialCpu(data: NtcMaterialData, u: number, v: number): NtcSurfaceSample {
  const sampleGrid = (arr: Uint8Array, res: number, ch: number, scale: number, minV: number, dst: Float32Array, off: number): void => {
    const mask = res - 1;
    const fx = u * res - 0.5, fy = v * res - 0.5;
    const x0 = Math.floor(fx) & mask, y0 = Math.floor(fy) & mask;
    const x1 = (x0 + 1) & mask, y1 = (y0 + 1) & mask;
    const tx = fx - Math.floor(fx), ty = fy - Math.floor(fy);
    const i00 = (y0 * res + x0) * ch, i10 = (y0 * res + x1) * ch;
    const i01 = (y1 * res + x0) * ch, i11 = (y1 * res + x1) * ch;
    for (let c = 0; c < ch; c++) {
      const v00 = (arr[i00 + c] ?? 0) * scale + minV, v10 = (arr[i10 + c] ?? 0) * scale + minV;
      const v01 = (arr[i01 + c] ?? 0) * scale + minV, v11 = (arr[i11 + c] ?? 0) * scale + minV;
      const top = v00 + (v10 - v00) * tx;
      const bot = v01 + (v11 - v01) * tx;
      dst[off + c] = float16ToFloat32(float32ToFloat16(top + (bot - top) * ty));
    }
  };
  const x = new Float32Array(12);
  sampleGrid(data.coarseLatents, NTC_COARSE_RES, NTC_COARSE_CH, data.coarseScale, data.coarseMin, x, 0);
  sampleGrid(data.fineLatents, NTC_FINE_RES, NTC_FINE_CH, data.fineScale, data.fineMin, x, 8);

  const w = data.weightsF16;
  const h1 = new Float32Array(32);
  for (let n = 0; n < 32; n++) {
    let acc = float16ToFloat32(w[384 + n] ?? 0);
    for (let k = 0; k < 12; k++) acc += float16ToFloat32(w[n * 12 + k] ?? 0) * (x[k] ?? 0);
    h1[n] = Math.max(0, float16ToFloat32(float32ToFloat16(acc)));
  }
  const h2 = new Float32Array(32);
  for (let n = 0; n < 32; n++) {
    let acc = float16ToFloat32(w[1440 + n] ?? 0);
    for (let k = 0; k < 32; k++) acc += float16ToFloat32(w[416 + n * 32 + k] ?? 0) * (h1[k] ?? 0);
    h2[n] = Math.max(0, float16ToFloat32(float32ToFloat16(acc)));
  }
  const out = new Float32Array(8);
  for (let k = 0; k < 8; k++) {
    let acc = float16ToFloat32(w[1728 + k] ?? 0);
    for (let n = 0; n < 32; n++) acc += float16ToFloat32(w[1472 + k * 32 + n] ?? 0) * (h2[n] ?? 0);
    out[k] = 1 / (1 + Math.exp(-Math.max(-12, Math.min(12, acc))));
  }
  const nx = (out[3] ?? 0.5) * 2 - 1;
  const ny = (out[4] ?? 0.5) * 2 - 1;
  const nz = Math.sqrt(Math.max(1 - nx * nx - ny * ny, 0.0001));
  return {
    albedo: [out[0] ?? 0, out[1] ?? 0, out[2] ?? 0],
    normal: [nx, ny, nz],
    ao: out[5] ?? 1,
    roughness: out[6] ?? 0.5,
    metallic: out[7] ?? 0,
    emissive: [0, 0, 0],
  };
}
