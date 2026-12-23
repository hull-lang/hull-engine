// Binary GLB 2.0 container validator & JSON/BIN chunk parser plus shared primitive guards.

export interface GltfBufferView {
  readonly byteOffset: number;
  readonly byteLength: number;
  readonly byteStride: number | undefined;
}

export interface GltfAccessor {
  readonly bufferView: number;
  readonly byteOffset: number;
  readonly componentType: number;
  readonly count: number;
  readonly type: string;
  readonly normalized: boolean;
  readonly hasSparse: boolean;
}

export interface GlbContainer {
  readonly gltf: Record<string, unknown>;
  readonly binBytes: Uint8Array;
  readonly binView: DataView;
  readonly bufferViews: readonly GltfBufferView[];
  readonly accessors: readonly GltfAccessor[];
}

export const GLB_MAGIC = 0x46546c67;
export const CHUNK_JSON = 0x4e4f534a;
export const CHUNK_BIN = 0x004e4942;

export function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

export function readOptionalNonNegInt(
  obj: Record<string, unknown>,
  key: string,
  ctx: string,
): number | undefined {
  const val = obj[key];
  if (val === undefined) return undefined;
  if (typeof val !== "number" || !Number.isInteger(val) || val < 0) {
    throw new Error(`Invalid GLB ${ctx}.${key}: expected non-negative integer`);
  }
  return val;
}

export function readRequiredNonNegInt(
  obj: Record<string, unknown>,
  key: string,
  ctx: string,
): number {
  const val = readOptionalNonNegInt(obj, key, ctx);
  if (val === undefined) throw new Error(`Missing GLB ${ctx}.${key}`);
  return val;
}

export function readOptionalFiniteNum(
  obj: Record<string, unknown>,
  key: string,
  ctx: string,
): number | undefined {
  const val = obj[key];
  if (val === undefined) return undefined;
  if (typeof val !== "number" || !Number.isFinite(val)) {
    throw new Error(`Invalid GLB ${ctx}.${key}: expected finite number`);
  }
  return val;
}

export function readOptionalString(obj: Record<string, unknown>, key: string): string | undefined {
  const val = obj[key];
  return typeof val === "string" && val.length > 0 ? val : undefined;
}

export function readFiniteTuple(raw: unknown, len: number, ctx: string): number[] {
  if (!Array.isArray(raw) || raw.length !== len) {
    throw new Error(`Invalid GLB ${ctx}: expected ${len} finite numbers`);
  }
  const out: number[] = [];
  for (let i = 0; i < len; i++) {
    const v = raw[i];
    if (typeof v !== "number" || !Number.isFinite(v)) {
      throw new Error(`Invalid GLB ${ctx}[${i}]: expected finite number`);
    }
    out.push(v);
  }
  return out;
}

export function packRgba8Safe(r: number, g: number, b: number, a: number): number {
  const cr = Math.max(0, Math.min(255, Math.round(r))) & 255;
  const cg = Math.max(0, Math.min(255, Math.round(g))) & 255;
  const cb = Math.max(0, Math.min(255, Math.round(b))) & 255;
  const caRaw = Math.max(0, Math.min(255, Math.round(a))) & 255;
  // Avoid NaN float bit patterns (exponent bits 23..30 all 1s -> alpha & 127 === 127).
  const alpha = (caRaw & 127) === 127 ? caRaw - 1 : caRaw;
  return ((alpha << 24) | (cb << 16) | (cg << 8) | cr) >>> 0;
}

export function triPlanarUv(
  x: number, y: number, z: number,
  nx: number, ny: number, nz: number,
): readonly [number, number] {
  const ax = Math.abs(nx);
  const ay = Math.abs(ny);
  const az = Math.abs(nz);
  if (ay >= ax && ay >= az) return [x * 0.25, z * 0.25];
  if (ax >= az) return [z * 0.25, y * 0.25];
  return [x * 0.25, y * 0.25];
}

function parseBufferView(raw: unknown, idx: number, binLen: number): GltfBufferView {
  if (!isRecord(raw)) throw new Error(`Invalid GLB bufferViews[${idx}]`);
  const bufIdx = readOptionalNonNegInt(raw, "buffer", `bufferViews[${idx}]`);
  if (bufIdx !== undefined && bufIdx !== 0) {
    throw new Error(`GLB bufferViews[${idx}].buffer=${bufIdx} unsupported (only buffer 0 is embedded)`);
  }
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

const SUPPORTED_REQUIRED_EXTENSIONS = new Set<string>([
  "KHR_mesh_quantization",
  "KHR_texture_transform",
]);

function parseAccessor(raw: unknown, idx: number, bvCount: number): GltfAccessor {
  if (!isRecord(raw)) throw new Error(`Invalid GLB accessors[${idx}]`);
  const bvOpt = readOptionalNonNegInt(raw, "bufferView", `accessors[${idx}]`);
  if (bvOpt !== undefined && bvOpt >= bvCount) {
    throw new Error(`GLB accessors[${idx}].bufferView=${bvOpt} out of range (${bvCount})`);
  }
  const typeVal = raw["type"];
  if (typeof typeVal !== "string") throw new Error(`Missing GLB accessors[${idx}].type`);
  const normRaw = raw["normalized"];
  if (normRaw !== undefined && typeof normRaw !== "boolean") {
    throw new Error(`Invalid GLB accessors[${idx}].normalized: expected boolean`);
  }
  return {
    bufferView: bvOpt ?? -1,
    byteOffset: readOptionalNonNegInt(raw, "byteOffset", `accessors[${idx}]`) ?? 0,
    componentType: readRequiredNonNegInt(raw, "componentType", `accessors[${idx}]`),
    count: readRequiredNonNegInt(raw, "count", `accessors[${idx}]`),
    type: typeVal,
    normalized: normRaw ?? false,
    hasSparse: raw["sparse"] !== undefined,
  };
}

/** Validates and parses the binary GLB 2.0 header, JSON chunk, BIN chunk, bufferViews, and accessors. */
export function parseGlbContainer(input: Uint8Array | ArrayBuffer): GlbContainer {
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

  const reqExtRaw = gltfRaw["extensionsRequired"];
  if (reqExtRaw !== undefined) {
    if (!Array.isArray(reqExtRaw)) throw new Error("Invalid GLB extensionsRequired");
    for (let i = 0; i < reqExtRaw.length; i++) {
      const ext = reqExtRaw[i];
      if (typeof ext !== "string") throw new Error(`Invalid GLB extensionsRequired[${i}]`);
      if (!SUPPORTED_REQUIRED_EXTENSIONS.has(ext)) {
        throw new Error(`Unsupported required glTF extension "${ext}"`);
      }
    }
  }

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
  if (bvRaw !== undefined && !Array.isArray(bvRaw)) throw new Error("Invalid GLB bufferViews");
  if (accRaw !== undefined && !Array.isArray(accRaw)) throw new Error("Invalid GLB accessors");

  const bufferViews = Array.isArray(bvRaw)
    ? bvRaw.map((bv, i) => parseBufferView(bv, i, binBytes.byteLength))
    : [];
  const accessors = Array.isArray(accRaw)
    ? accRaw.map((acc, i) => parseAccessor(acc, i, bufferViews.length))
    : [];

  return { gltf: gltfRaw, binBytes, binView, bufferViews, accessors };
}
