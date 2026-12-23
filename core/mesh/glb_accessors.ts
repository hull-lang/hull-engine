// Strict glTF 2.0 typed accessor decoders supporting interleaved byteStride,
// KHR_mesh_quantization (BYTE/UNSIGNED_BYTE/SHORT/UNSIGNED_SHORT, normalized & unnormalized),
// COLOR_0, TANGENT, JOINTS_0 (packed 4x u8), WEIGHTS_0, indices, and MAT4 inverse binds.

import type { GlbContainer, GltfAccessor } from "./glb_container.ts";

export const COMP_I8 = 5120;
export const COMP_U8 = 5121;
export const COMP_I16 = 5122;
export const COMP_U16 = 5123;
export const COMP_U32 = 5125;
export const COMP_F32 = 5126;

export function typeComponentCount(accType: string): number {
  switch (accType) {
    case "SCALAR": return 1;
    case "VEC2": return 2;
    case "VEC3": return 3;
    case "VEC4": return 4;
    case "MAT2": return 4;
    case "MAT3": return 9;
    case "MAT4": return 16;
    default: throw new Error(`Unsupported GLB accessor type "${accType}"`);
  }
}

function componentByteSize(compType: number): number {
  switch (compType) {
    case COMP_I8:
    case COMP_U8: return 1;
    case COMP_I16:
    case COMP_U16: return 2;
    case COMP_U32:
    case COMP_F32: return 4;
    default: throw new Error(`Unsupported GLB componentType=${compType}`);
  }
}

function resolveAccessorSlice(
  c: GlbContainer,
  acc: GltfAccessor,
  elemBytes: number,
  attrName: string,
): { readonly baseOff: number; readonly stride: number } {
  const bv = c.bufferViews[acc.bufferView];
  if (!bv) throw new Error(`GLB ${attrName} bufferView ${acc.bufferView} missing`);
  const stride = bv.byteStride ?? elemBytes;
  if (stride < elemBytes) {
    throw new Error(`GLB ${attrName} byteStride=${stride} < element size ${elemBytes}`);
  }
  const baseOff = bv.byteOffset + acc.byteOffset;
  if (acc.count > 0) {
    const endRel = acc.byteOffset + (acc.count - 1) * stride + elemBytes;
    if (endRel > bv.byteLength || bv.byteOffset + endRel > c.binView.byteLength) {
      throw new Error(`GLB ${attrName} accessor overflows bufferView/BIN bounds`);
    }
  }
  return { baseOff, stride };
}

function readComponentFloat(
  dv: DataView,
  off: number,
  compType: number,
  normalized: boolean,
): number {
  switch (compType) {
    case COMP_F32: return dv.getFloat32(off, true);
    case COMP_I8: {
      const v = dv.getInt8(off);
      return normalized ? Math.max(v / 127, -1) : v;
    }
    case COMP_U8: {
      const v = dv.getUint8(off);
      return normalized ? v / 255 : v;
    }
    case COMP_I16: {
      const v = dv.getInt16(off, true);
      return normalized ? Math.max(v / 32767, -1) : v;
    }
    case COMP_U16: {
      const v = dv.getUint16(off, true);
      return normalized ? v / 65535 : v;
    }
    default:
      throw new Error(`Unsupported GLB float/quantized componentType=${compType}`);
  }
}

/**
 * Reads SCALAR/VEC2/VEC3/VEC4/MAT4 accessors as f32, honoring KHR_mesh_quantization
 * (BYTE/UNSIGNED_BYTE/SHORT/UNSIGNED_SHORT, normalized and unnormalized) and byteStride.
 */
export function readFloatAccessor(
  c: GlbContainer,
  accIdx: number,
  expectedTypes: readonly string[],
  attrName: string,
  forceNormalized = false,
): { readonly data: Float32Array; readonly comps: number; readonly count: number } {
  const acc = c.accessors[accIdx];
  if (!acc) throw new Error(`GLB ${attrName} accessor index ${accIdx} out of bounds`);
  if (acc.hasSparse) throw new Error(`GLB ${attrName} accessor[${accIdx}].sparse is not supported`);
  if (!expectedTypes.includes(acc.type)) {
    throw new Error(
      `GLB ${attrName} must have type ${expectedTypes.join("|")}, got "${acc.type}"`,
    );
  }
  if (
    acc.componentType !== COMP_F32 &&
    acc.componentType !== COMP_I8 &&
    acc.componentType !== COMP_U8 &&
    acc.componentType !== COMP_I16 &&
    acc.componentType !== COMP_U16
  ) {
    throw new Error(`GLB ${attrName} unsupported componentType=${acc.componentType}`);
  }

  const comps = typeComponentCount(acc.type);
  const out = new Float32Array(acc.count * comps);
  if (acc.bufferView < 0 || acc.count === 0) return { data: out, comps, count: acc.count };

  const compBytes = componentByteSize(acc.componentType);
  const elemBytes = comps * compBytes;
  const { baseOff, stride } = resolveAccessorSlice(c, acc, elemBytes, attrName);
  const norm = acc.componentType !== COMP_F32 && (acc.normalized || forceNormalized);

  for (let i = 0; i < acc.count; i++) {
    const rowOff = baseOff + i * stride;
    for (let k = 0; k < comps; k++) {
      const v = readComponentFloat(c.binView, rowOff + k * compBytes, acc.componentType, norm);
      if (!Number.isFinite(v)) {
        throw new Error(`GLB ${attrName}[${i}][${k}] is not finite`);
      }
      out[i * comps + k] = v;
    }
  }
  return { data: out, comps, count: acc.count };
}

export function readIndicesAccessor(c: GlbContainer, accIdx: number): Uint32Array {
  const acc = c.accessors[accIdx];
  if (!acc) throw new Error(`GLB indices accessor index ${accIdx} out of bounds`);
  if (acc.hasSparse) throw new Error(`GLB indices accessor[${accIdx}].sparse is not supported`);
  if (acc.type !== "SCALAR") {
    throw new Error(`GLB indices accessor must have type "SCALAR", got "${acc.type}"`);
  }
  let elemBytes = 0;
  if (acc.componentType === COMP_U8) elemBytes = 1;
  else if (acc.componentType === COMP_U16) elemBytes = 2;
  else if (acc.componentType === COMP_U32) elemBytes = 4;
  else throw new Error(`Unsupported GLB index componentType=${acc.componentType}`);

  const out = new Uint32Array(acc.count);
  if (acc.bufferView < 0 || acc.count === 0) return out;
  const { baseOff, stride } = resolveAccessorSlice(c, acc, elemBytes, "indices");
  for (let i = 0; i < acc.count; i++) {
    const off = baseOff + i * stride;
    if (acc.componentType === COMP_U8) out[i] = c.binView.getUint8(off);
    else if (acc.componentType === COMP_U16) out[i] = c.binView.getUint16(off, true);
    else out[i] = c.binView.getUint32(off, true);
  }
  return out;
}

/** Reads `JOINTS_0` (VEC4 U8/U16) and packs 4x u8 bone indices little-endian into a `u32`. */
export function readJointsAccessor(c: GlbContainer, accIdx: number): Uint32Array {
  const acc = c.accessors[accIdx];
  if (!acc) throw new Error(`GLB JOINTS_0 accessor index ${accIdx} out of bounds`);
  if (acc.hasSparse) throw new Error(`GLB JOINTS_0 accessor[${accIdx}].sparse is not supported`);
  if (acc.type !== "VEC4") {
    throw new Error(`GLB JOINTS_0 must have type "VEC4", got "${acc.type}"`);
  }
  if (acc.componentType !== COMP_U8 && acc.componentType !== COMP_U16) {
    throw new Error(`GLB JOINTS_0 must use U8 (5121) or U16 (5123), got ${acc.componentType}`);
  }
  if (acc.normalized) {
    throw new Error("GLB JOINTS_0 accessor must not be normalized");
  }
  const out = new Uint32Array(acc.count);
  if (acc.bufferView < 0 || acc.count === 0) return out;
  const compBytes = acc.componentType === COMP_U8 ? 1 : 2;
  const { baseOff, stride } = resolveAccessorSlice(c, acc, 4 * compBytes, "JOINTS_0");

  for (let i = 0; i < acc.count; i++) {
    const off = baseOff + i * stride;
    const j0 = compBytes === 1 ? c.binView.getUint8(off) : c.binView.getUint16(off, true);
    const j1 = compBytes === 1 ? c.binView.getUint8(off + 1) : c.binView.getUint16(off + 2, true);
    const j2 = compBytes === 1 ? c.binView.getUint8(off + 2) : c.binView.getUint16(off + 4, true);
    const j3 = compBytes === 1 ? c.binView.getUint8(off + 3) : c.binView.getUint16(off + 6, true);
    if (j0 > 255 || j1 > 255 || j2 > 255 || j3 > 255) {
      throw new Error(
        `GLB JOINTS_0[${i}] joint index exceeds 255 (${j0},${j1},${j2},${j3}); packed 4x u8 limit is 256 bones`,
      );
    }
    out[i] = ((j3 << 24) | (j2 << 16) | (j1 << 8) | j0) >>> 0;
  }
  return out;
}

/** Reads `WEIGHTS_0` (VEC4 F32 or normalized U8/U16) and renormalizes per-vertex sum to 1.0. */
export function readWeightsAccessor(c: GlbContainer, accIdx: number): Float32Array {
  const acc = c.accessors[accIdx];
  if (!acc) throw new Error(`GLB WEIGHTS_0 accessor index ${accIdx} out of bounds`);
  if (acc.componentType !== COMP_F32 && acc.componentType !== COMP_U8 && acc.componentType !== COMP_U16) {
    throw new Error(`GLB WEIGHTS_0 unsupported componentType=${acc.componentType}`);
  }
  const { data, count } = readFloatAccessor(c, accIdx, ["VEC4"], "WEIGHTS_0", true);
  for (let i = 0; i < count; i++) {
    const o = i * 4;
    let w0 = data[o] ?? 0, w1 = data[o + 1] ?? 0, w2 = data[o + 2] ?? 0, w3 = data[o + 3] ?? 0;
    if (w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4 || w3 < -1e-4) {
      throw new Error(`GLB WEIGHTS_0[${i}] contains negative weight`);
    }
    if (w0 < 0) w0 = 0; if (w1 < 0) w1 = 0; if (w2 < 0) w2 = 0; if (w3 < 0) w3 = 0;
    const sum = w0 + w1 + w2 + w3;
    if (sum > 1e-6) {
      const inv = 1 / sum;
      data[o] = w0 * inv;
      data[o + 1] = w1 * inv;
      data[o + 2] = w2 * inv;
      data[o + 3] = w3 * inv;
    } else {
      data[o] = 0; data[o + 1] = 0; data[o + 2] = 0; data[o + 3] = 0;
    }
  }
  return data;
}

/** Reads `COLOR_0` (VEC3/VEC4, F32 or normalized U8/U16) into linear RGBA float4 per vertex. */
export function readColorAccessor(c: GlbContainer, accIdx: number): Float32Array {
  const acc = c.accessors[accIdx];
  if (!acc) throw new Error(`GLB COLOR_0 accessor index ${accIdx} out of bounds`);
  if (acc.componentType !== COMP_F32 && acc.componentType !== COMP_U8 && acc.componentType !== COMP_U16) {
    throw new Error(`GLB COLOR_0 unsupported componentType=${acc.componentType}`);
  }
  const { data, comps, count } = readFloatAccessor(c, accIdx, ["VEC3", "VEC4"], "COLOR_0", true);
  const out = new Float32Array(count * 4);
  for (let i = 0; i < count; i++) {
    out[i * 4] = Math.max(0, Math.min(1, data[i * comps] ?? 1));
    out[i * 4 + 1] = Math.max(0, Math.min(1, data[i * comps + 1] ?? 1));
    out[i * 4 + 2] = Math.max(0, Math.min(1, data[i * comps + 2] ?? 1));
    out[i * 4 + 3] = comps === 4 ? Math.max(0, Math.min(1, data[i * comps + 3] ?? 1)) : 1;
  }
  return out;
}
