// Strict zero-dependency GLB 2.0 binary mesh parser honoring interleaved byteStride,
// accessor bounds/component validation, and optional 16-bit index ceiling checks.

export interface ParseGlbOptions {
  readonly name?: string;
  readonly meshIndex?: number;
  readonly primitiveIndex?: number;
  readonly maxIndex16?: boolean;
  readonly defaultColor?: readonly [number, number, number, number];
  readonly defaultMaterialId?: number;
}

export interface ParsedGlbMesh {
  readonly name: string;
  readonly positions: Float32Array;
  readonly normals: Float32Array;
  readonly uvsColors: Float32Array;
  readonly indices: Uint32Array;
  readonly vertexCount: number;
  readonly indexCount: number;
}

interface GltfBufferView {
  readonly byteOffset: number;
  readonly byteLength: number;
  readonly byteStride: number | undefined;
}

interface GltfAccessor {
  readonly bufferView: number;
  readonly byteOffset: number;
  readonly componentType: number;
  readonly count: number;
  readonly type: string;
}

const GLB_MAGIC = 0x46546c67;
const CHUNK_JSON = 0x4e4f534a;
const CHUNK_BIN = 0x004e4942;

const COMP_U8 = 5121;
const COMP_U16 = 5123;
const COMP_U32 = 5125;
const COMP_F32 = 5126;

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function readOptionalNonNegInt(obj: Record<string, unknown>, key: string, ctx: string): number | undefined {
  const val = obj[key];
  if (val === undefined) return undefined;
  if (typeof val !== "number" || !Number.isInteger(val) || val < 0) {
    throw new Error(`Invalid GLB ${ctx}.${key}: expected non-negative integer`);
  }
  return val;
}

function readRequiredNonNegInt(obj: Record<string, unknown>, key: string, ctx: string): number {
  const val = readOptionalNonNegInt(obj, key, ctx);
  if (val === undefined) throw new Error(`Missing GLB ${ctx}.${key}`);
  return val;
}

function packRgba8Safe(r: number, g: number, b: number, a: number): number {
  const alpha = (a & 127) === 127 ? (a & 255) - 1 : a & 255;
  return ((alpha << 24) | ((b & 255) << 16) | ((g & 255) << 8) | (r & 255)) >>> 0;
}

function triPlanarUv(x: number, y: number, z: number, nx: number, ny: number, nz: number): readonly [number, number] {
  const ax = Math.abs(nx);
  const ay = Math.abs(ny);
  const az = Math.abs(nz);
  if (ay >= ax && ay >= az) return [x * 0.25, z * 0.25];
  if (ax >= az) return [z * 0.25, y * 0.25];
  return [x * 0.25, y * 0.25];
}

function parseBufferView(raw: unknown, idx: number, binLen: number): GltfBufferView {
  if (!isRecord(raw)) throw new Error(`Invalid GLB bufferViews[${idx}]`);
  const byteOffset = readOptionalNonNegInt(raw, "byteOffset", `bufferViews[${idx}]`) ?? 0;
  const byteLength = readRequiredNonNegInt(raw, "byteLength", `bufferViews[${idx}]`);
  const byteStride = readOptionalNonNegInt(raw, "byteStride", `bufferViews[${idx}]`);
  if (byteStride !== undefined && byteStride === 0) {
    throw new Error(`Invalid GLB bufferViews[${idx}].byteStride=0`);
  }
  if (byteOffset + byteLength > binLen) {
    throw new Error(
      `GLB bufferViews[${idx}] [${byteOffset}, +${byteLength}) exceeds BIN chunk (${binLen}B)`,
    );
  }
  return { byteOffset, byteLength, byteStride };
}

function parseAccessor(raw: unknown, idx: number, bvCount: number): GltfAccessor {
  if (!isRecord(raw)) throw new Error(`Invalid GLB accessors[${idx}]`);
  const bufferView = readRequiredNonNegInt(raw, "bufferView", `accessors[${idx}]`);
  if (bufferView >= bvCount) {
    throw new Error(`GLB accessors[${idx}].bufferView=${bufferView} out of range (${bvCount})`);
  }
  const typeVal = raw["type"];
  if (typeof typeVal !== "string") throw new Error(`Missing GLB accessors[${idx}].type`);
  return {
    bufferView,
    byteOffset: readOptionalNonNegInt(raw, "byteOffset", `accessors[${idx}]`) ?? 0,
    componentType: readRequiredNonNegInt(raw, "componentType", `accessors[${idx}]`),
    count: readRequiredNonNegInt(raw, "count", `accessors[${idx}]`),
    type: typeVal,
  };
}

function readFloatVecAttribute(
  binView: DataView,
  accessors: readonly GltfAccessor[],
  bufferViews: readonly GltfBufferView[],
  accIdx: number,
  expectedType: "VEC2" | "VEC3",
  comps: 2 | 3,
  attrName: string,
): Float32Array {
  const acc = accessors[accIdx];
  if (!acc) throw new Error(`GLB ${attrName} accessor index ${accIdx} out of bounds`);
  if (acc.componentType !== COMP_F32) {
    throw new Error(`GLB ${attrName} must use FLOAT (5126), got componentType=${acc.componentType}`);
  }
  if (acc.type !== expectedType) {
    throw new Error(`GLB ${attrName} must have type "${expectedType}", got "${acc.type}"`);
  }
  const bv = bufferViews[acc.bufferView];
  if (!bv) throw new Error(`GLB ${attrName} bufferView ${acc.bufferView} missing`);
  const elemBytes = comps * 4;
  const stride = bv.byteStride ?? elemBytes;
  if (stride < elemBytes) {
    throw new Error(`GLB ${attrName} byteStride=${stride} < element size ${elemBytes}`);
  }
  const baseOff = bv.byteOffset + acc.byteOffset;
  if (acc.count > 0) {
    const endRel = acc.byteOffset + (acc.count - 1) * stride + elemBytes;
    if (endRel > bv.byteLength || bv.byteOffset + endRel > binView.byteLength) {
      throw new Error(`GLB ${attrName} accessor overflows bufferView/BIN bounds`);
    }
  }

  const out = new Float32Array(acc.count * comps);
  for (let i = 0; i < acc.count; i++) {
    const off = baseOff + i * stride;
    for (let c = 0; c < comps; c++) {
      const v = binView.getFloat32(off + c * 4, true);
      if (!Number.isFinite(v)) {
        throw new Error(`GLB ${attrName}[${i}][${c}] is not finite`);
      }
      out[i * comps + c] = v;
    }
  }
  return out;
}

function readIndicesAccessor(
  binView: DataView,
  accessors: readonly GltfAccessor[],
  bufferViews: readonly GltfBufferView[],
  accIdx: number,
): Uint32Array {
  const acc = accessors[accIdx];
  if (!acc) throw new Error(`GLB indices accessor index ${accIdx} out of bounds`);
  if (acc.type !== "SCALAR") {
    throw new Error(`GLB indices accessor must have type "SCALAR", got "${acc.type}"`);
  }
  const bv = bufferViews[acc.bufferView];
  if (!bv) throw new Error(`GLB indices bufferView ${acc.bufferView} missing`);
  let elemBytes = 0;
  if (acc.componentType === COMP_U8) elemBytes = 1;
  else if (acc.componentType === COMP_U16) elemBytes = 2;
  else if (acc.componentType === COMP_U32) elemBytes = 4;
  else throw new Error(`Unsupported GLB index componentType=${acc.componentType}`);

  const stride = bv.byteStride ?? elemBytes;
  if (stride < elemBytes) {
    throw new Error(`GLB indices byteStride=${stride} < element size ${elemBytes}`);
  }
  const baseOff = bv.byteOffset + acc.byteOffset;
  if (acc.count > 0) {
    const endRel = acc.byteOffset + (acc.count - 1) * stride + elemBytes;
    if (endRel > bv.byteLength || bv.byteOffset + endRel > binView.byteLength) {
      throw new Error("GLB indices accessor overflows bufferView/BIN bounds");
    }
  }

  const out = new Uint32Array(acc.count);
  for (let i = 0; i < acc.count; i++) {
    const off = baseOff + i * stride;
    if (acc.componentType === COMP_U8) out[i] = binView.getUint8(off);
    else if (acc.componentType === COMP_U16) out[i] = binView.getUint16(off, true);
    else out[i] = binView.getUint32(off, true);
  }
  return out;
}

/** Parses a GLB 2.0 binary buffer into vertex-pulling vec4 arrays + u32 indices. */
export function parseGlb(
  input: Uint8Array | ArrayBuffer,
  opts: ParseGlbOptions = {},
): ParsedGlbMesh {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
  if (bytes.byteLength < 28) throw new Error("GLB buffer truncated (< 28 bytes)");

  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (view.getUint32(0, true) !== GLB_MAGIC) throw new Error("Invalid GLB magic header");
  const version = view.getUint32(4, true);
  if (version !== 2) throw new Error(`Unsupported GLB version ${version} (expected 2)`);
  const declaredLen = view.getUint32(8, true);
  if (declaredLen > bytes.byteLength || declaredLen < 28) {
    throw new Error(`Invalid GLB declared length ${declaredLen} vs buffer ${bytes.byteLength}`);
  }

  const jsonLen = view.getUint32(12, true);
  const jsonType = view.getUint32(16, true);
  if (jsonType !== CHUNK_JSON) throw new Error("GLB chunk 0 is not JSON");
  const jsonEnd = 20 + jsonLen;
  if (jsonEnd > declaredLen) throw new Error("GLB JSON chunk overflows buffer");

  const jsonText = new TextDecoder().decode(bytes.subarray(20, jsonEnd));
  const gltfRaw: unknown = JSON.parse(jsonText);
  if (!isRecord(gltfRaw)) throw new Error("GLB JSON root must be an object");

  let binBytes: Uint8Array = new Uint8Array(0);
  if (jsonEnd + 8 <= declaredLen) {
    const binLen = view.getUint32(jsonEnd, true);
    const binType = view.getUint32(jsonEnd + 4, true);
    if (binType !== CHUNK_BIN) throw new Error("GLB chunk 1 is not BIN");
    const binStart = jsonEnd + 8;
    if (binStart + binLen > declaredLen) throw new Error("GLB BIN chunk overflows buffer");
    binBytes = bytes.subarray(binStart, binStart + binLen);
  }
  const binView = new DataView(binBytes.buffer, binBytes.byteOffset, binBytes.byteLength);

  const bvRaw = gltfRaw["bufferViews"];
  const accRaw = gltfRaw["accessors"];
  const meshesRaw = gltfRaw["meshes"];
  if (!Array.isArray(bvRaw) || !Array.isArray(accRaw) || !Array.isArray(meshesRaw)) {
    throw new Error("GLB JSON missing bufferViews, accessors, or meshes");
  }

  const bufferViews = bvRaw.map((bv, i) => parseBufferView(bv, i, binBytes.byteLength));
  const accessors = accRaw.map((acc, i) => parseAccessor(acc, i, bufferViews.length));

  const meshIdx = opts.meshIndex ?? 0;
  const primIdx = opts.primitiveIndex ?? 0;
  const meshObj = meshesRaw[meshIdx];
  if (!isRecord(meshObj) || !Array.isArray(meshObj["primitives"])) {
    throw new Error(`GLB mesh[${meshIdx}] missing primitives`);
  }
  const primObj = meshObj["primitives"][primIdx];
  if (!isRecord(primObj) || !isRecord(primObj["attributes"])) {
    throw new Error(`GLB mesh[${meshIdx}].primitives[${primIdx}] missing attributes`);
  }
  const attrs = primObj["attributes"];
  const posIdx = readRequiredNonNegInt(attrs, "POSITION", "primitive.attributes");
  const normIdx = readOptionalNonNegInt(attrs, "NORMAL", "primitive.attributes");
  const uvIdx = readOptionalNonNegInt(attrs, "TEXCOORD_0", "primitive.attributes");

  const pos3 = readFloatVecAttribute(binView, accessors, bufferViews, posIdx, "VEC3", 3, "POSITION");
  const vertexCount = pos3.length / 3;
  const norm3 =
    normIdx !== undefined
      ? readFloatVecAttribute(binView, accessors, bufferViews, normIdx, "VEC3", 3, "NORMAL")
      : null;
  if (norm3 && norm3.length / 3 !== vertexCount) {
    throw new Error(`GLB NORMAL count (${norm3.length / 3}) != POSITION count (${vertexCount})`);
  }
  const uv2 =
    uvIdx !== undefined
      ? readFloatVecAttribute(binView, accessors, bufferViews, uvIdx, "VEC2", 2, "TEXCOORD_0")
      : null;
  if (uv2 && uv2.length / 2 !== vertexCount) {
    throw new Error(`GLB TEXCOORD_0 count (${uv2.length / 2}) != POSITION count (${vertexCount})`);
  }

  let indices: Uint32Array;
  const indicesIdx = readOptionalNonNegInt(primObj, "indices", "primitive");
  if (indicesIdx !== undefined) {
    indices = readIndicesAccessor(binView, accessors, bufferViews, indicesIdx);
  } else {
    indices = new Uint32Array(vertexCount);
    for (let i = 0; i < vertexCount; i++) indices[i] = i;
  }

  if (opts.maxIndex16 && vertexCount > 65536) {
    throw new Error(`GLB vertexCount=${vertexCount} exceeds 16-bit index limit (65536)`);
  }
  for (let i = 0; i < indices.length; i++) {
    const idx = indices[i] ?? 0;
    if (idx >= vertexCount) {
      throw new Error(`GLB index[${i}]=${idx} out of bounds (vertexCount=${vertexCount})`);
    }
    if (opts.maxIndex16 && idx >= 65536) {
      throw new Error(`GLB index[${i}]=${idx} exceeds 16-bit index limit (65535)`);
    }
  }

  const positions = new Float32Array(vertexCount * 4);
  const normals = new Float32Array(vertexCount * 4);
  const uvsColors = new Float32Array(vertexCount * 4);
  const uvcWords = new Uint32Array(uvsColors.buffer);
  const rgba = opts.defaultColor ?? [235, 235, 235, 254];
  const packedColor = packRgba8Safe(rgba[0], rgba[1], rgba[2], rgba[3]);
  const matId = opts.defaultMaterialId ?? 0;

  for (let i = 0; i < vertexCount; i++) {
    const px = pos3[i * 3] ?? 0;
    const py = pos3[i * 3 + 1] ?? 0;
    const pz = pos3[i * 3 + 2] ?? 0;
    const nx = norm3 ? (norm3[i * 3] ?? 0) : 0;
    const ny = norm3 ? (norm3[i * 3 + 1] ?? 1) : 1;
    const nz = norm3 ? (norm3[i * 3 + 2] ?? 0) : 0;
    const uv = uv2
      ? [uv2[i * 2] ?? 0, uv2[i * 2 + 1] ?? 0]
      : triPlanarUv(px, py, pz, nx, ny, nz);

    positions[i * 4] = px;
    positions[i * 4 + 1] = py;
    positions[i * 4 + 2] = pz;
    positions[i * 4 + 3] = 1.0;

    normals[i * 4] = nx;
    normals[i * 4 + 1] = ny;
    normals[i * 4 + 2] = nz;
    normals[i * 4 + 3] = 0.0;

    uvsColors[i * 4] = uv[0] ?? 0;
    uvsColors[i * 4 + 1] = uv[1] ?? 0;
    uvcWords[i * 4 + 2] = packedColor;
    uvsColors[i * 4 + 3] = matId;
  }

  const meshName = opts.name ?? (typeof meshObj["name"] === "string" && meshObj["name"].length > 0 ? meshObj["name"] : "glb_mesh");
  return { name: meshName, positions, normals, uvsColors, indices, vertexCount, indexCount: indices.length };
}
