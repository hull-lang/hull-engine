// Domain-neutral Storage-Buffer Vertex Pulling Mega-Buffer codec (hull-megabuf-v1).
// Pure TypeScript, zero external dependencies, strict 16-byte alignment & bounds validation.
// Supports optional vertex sections: `tangents` (vec4<f32>), `joints` (u32 4x u8), `weights` (vec4<f32>).

export { packRgba8Safe } from "./glb_container.ts";

export interface MegaBufSection {
  readonly byteOffset: number;
  readonly byteLength: number;
  readonly stride: number;
  readonly format: string;
}

export interface MegaBufMeshDesc {
  readonly name: string;
  readonly vertexOffset: number;
  readonly vertexCount: number;
  readonly indexOffset: number;
  readonly indexCount: number;
  readonly boundsRadius: number;
  readonly aabbMin: readonly [number, number, number];
  readonly aabbMax: readonly [number, number, number];
}

export interface MegaBufManifest {
  readonly format: "hull-megabuf-v1";
  readonly coordinateSystem: "y-up-rh";
  readonly totalVertices: number;
  readonly totalIndices: number;
  readonly byteLength: number;
  readonly sections: {
    readonly positions: MegaBufSection;
    readonly normals: MegaBufSection;
    readonly uvsColors: MegaBufSection;
    readonly indices: MegaBufSection;
    readonly tangents?: MegaBufSection;
    readonly joints?: MegaBufSection;
    readonly weights?: MegaBufSection;
  };
  readonly meshes: readonly MegaBufMeshDesc[];
}

export interface MegaBufMeshInput {
  readonly name: string;
  readonly positions: Float32Array;
  readonly normals: Float32Array;
  readonly uvsColors: Float32Array;
  readonly indices: Uint32Array;
  readonly tangents?: Float32Array;
  readonly joints?: Uint32Array;
  readonly weights?: Float32Array;
}

export interface MegaBufBuildResult {
  readonly buffer: ArrayBuffer;
  readonly manifest: MegaBufManifest;
  readonly positions: Float32Array;
  readonly normals: Float32Array;
  readonly uvsColors: Float32Array;
  readonly indices: Uint32Array;
  readonly tangents?: Float32Array;
  readonly joints?: Uint32Array;
  readonly weights?: Float32Array;
}

const ALIGN_16 = (n: number): number => (n + 15) & ~15;

function isRecord(v: unknown): v is Record<string, unknown> { return typeof v === "object" && v !== null && !Array.isArray(v); }

function readNonNegInt(obj: Record<string, unknown>, key: string, ctx: string): number {
  const val = obj[key];
  if (typeof val !== "number" || !Number.isInteger(val) || val < 0) throw new Error(`Invalid MegaBuf ${ctx}.${key}: expected non-negative integer`);
  return val;
}

function readFiniteNum(obj: Record<string, unknown>, key: string, ctx: string): number {
  const val = obj[key];
  if (typeof val !== "number" || !Number.isFinite(val)) throw new Error(`Invalid MegaBuf ${ctx}.${key}: expected finite number`);
  return val;
}

function readTuple3(val: unknown, ctx: string): readonly [number, number, number] {
  if (!Array.isArray(val) || val.length !== 3) throw new Error(`Invalid MegaBuf ${ctx}: expected 3 finite numbers`);
  const [a, b, c] = [val[0], val[1], val[2]];
  if (typeof a !== "number" || typeof b !== "number" || typeof c !== "number" || !Number.isFinite(a) || !Number.isFinite(b) || !Number.isFinite(c)) {
    throw new Error(`Invalid MegaBuf ${ctx}: expected 3 finite numbers`);
  }
  return [a, b, c];
}

function parseSection(raw: unknown, name: string): MegaBufSection {
  if (!isRecord(raw)) throw new Error(`Invalid MegaBuf section "${name}"`);
  const format = raw["format"];
  if (typeof format !== "string" || format.length === 0) throw new Error(`Invalid MegaBuf section "${name}".format`);
  return {
    byteOffset: readNonNegInt(raw, "byteOffset", `sections.${name}`),
    byteLength: readNonNegInt(raw, "byteLength", `sections.${name}`),
    stride: readNonNegInt(raw, "stride", `sections.${name}`),
    format,
  };
}

/** Parses an untrusted JSON object into a validated MegaBufManifest structure. */
export function parseMegaBufManifest(raw: unknown): MegaBufManifest {
  if (!isRecord(raw)) throw new Error("MegaBuf manifest must be a JSON object");
  if (raw["format"] !== "hull-megabuf-v1") throw new Error(`Unsupported MegaBuf format "${String(raw["format"])}"`);
  if (raw["coordinateSystem"] !== "y-up-rh") throw new Error(`Unsupported MegaBuf coordinateSystem "${String(raw["coordinateSystem"])}"`);
  const sectionsRaw = raw["sections"];
  if (!isRecord(sectionsRaw)) throw new Error("MegaBuf manifest missing sections object");
  const meshesRaw = raw["meshes"];
  if (!Array.isArray(meshesRaw)) throw new Error("MegaBuf manifest missing meshes array");

  const meshes: MegaBufMeshDesc[] = [];
  for (let i = 0; i < meshesRaw.length; i++) {
    const m = meshesRaw[i];
    if (!isRecord(m)) throw new Error(`MegaBuf manifest meshes[${i}] must be an object`);
    const name = m["name"];
    if (typeof name !== "string" || name.length === 0) throw new Error(`MegaBuf manifest meshes[${i}] missing non-empty name`);
    meshes.push({
      name,
      vertexOffset: readNonNegInt(m, "vertexOffset", `meshes[${i}]`),
      vertexCount: readNonNegInt(m, "vertexCount", `meshes[${i}]`),
      indexOffset: readNonNegInt(m, "indexOffset", `meshes[${i}]`),
      indexCount: readNonNegInt(m, "indexCount", `meshes[${i}]`),
      boundsRadius: readFiniteNum(m, "boundsRadius", `meshes[${i}]`),
      aabbMin: readTuple3(m["aabbMin"], `meshes[${i}].aabbMin`),
      aabbMax: readTuple3(m["aabbMax"], `meshes[${i}].aabbMax`),
    });
  }

  const tangents = sectionsRaw["tangents"] !== undefined ? parseSection(sectionsRaw["tangents"], "tangents") : undefined;
  const joints = sectionsRaw["joints"] !== undefined ? parseSection(sectionsRaw["joints"], "joints") : undefined;
  const weights = sectionsRaw["weights"] !== undefined ? parseSection(sectionsRaw["weights"], "weights") : undefined;
  if ((joints !== undefined) !== (weights !== undefined)) {
    throw new Error('MegaBuf manifest skinning requires both "joints" and "weights" sections together');
  }

  return {
    format: "hull-megabuf-v1", coordinateSystem: "y-up-rh",
    totalVertices: readNonNegInt(raw, "totalVertices", "manifest"),
    totalIndices: readNonNegInt(raw, "totalIndices", "manifest"),
    byteLength: readNonNegInt(raw, "byteLength", "manifest"),
    sections: {
      positions: parseSection(sectionsRaw["positions"], "positions"),
      normals: parseSection(sectionsRaw["normals"], "normals"),
      uvsColors: parseSection(sectionsRaw["uvsColors"], "uvsColors"),
      indices: parseSection(sectionsRaw["indices"], "indices"),
      ...(tangents !== undefined ? { tangents } : {}),
      ...(joints !== undefined ? { joints } : {}),
      ...(weights !== undefined ? { weights } : {}),
    },
    meshes,
  };
}

export function findMeshDescriptor(manifest: MegaBufManifest, name: string): MegaBufMeshDesc | undefined {
  for (let i = 0; i < manifest.meshes.length; i++) {
    const desc = manifest.meshes[i];
    if (desc && desc.name === name) return desc;
  }
  return undefined;
}

/** Validates manifest invariants, 16-byte section alignment, non-overlapping bounds, and every u32 index. */
export function validateMegaBuf(manifest: MegaBufManifest, bytes: ArrayBuffer | Uint8Array): void {
  if (manifest.format !== "hull-megabuf-v1") throw new Error(`Invalid MegaBuf format "${String(manifest.format)}"`);
  if (manifest.coordinateSystem !== "y-up-rh") throw new Error(`Invalid MegaBuf coordinateSystem "${String(manifest.coordinateSystem)}"`);
  const buf = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  if (manifest.byteLength !== buf.byteLength) {
    throw new Error(`MegaBuf byteLength mismatch: manifest=${manifest.byteLength}B vs buffer=${buf.byteLength}B`);
  }
  if (!Number.isInteger(manifest.totalVertices) || manifest.totalVertices < 0) throw new Error(`Invalid MegaBuf totalVertices=${manifest.totalVertices}`);
  if (!Number.isInteger(manifest.totalIndices) || manifest.totalIndices < 0) throw new Error(`Invalid MegaBuf totalIndices=${manifest.totalIndices}`);

  const specs: Array<{ readonly name: string; readonly sec: MegaBufSection; readonly bytes: number; readonly stride: number; readonly fmt: string }> = [
    { name: "positions", sec: manifest.sections.positions, bytes: manifest.totalVertices * 16, stride: 16, fmt: "vec4<f32>" },
    { name: "normals", sec: manifest.sections.normals, bytes: manifest.totalVertices * 16, stride: 16, fmt: "vec4<f32>" },
    { name: "uvsColors", sec: manifest.sections.uvsColors, bytes: manifest.totalVertices * 16, stride: 16, fmt: "vec4<f32>" },
    { name: "indices", sec: manifest.sections.indices, bytes: manifest.totalIndices * 4, stride: 4, fmt: "u32" },
  ];
  if ((manifest.sections.joints !== undefined) !== (manifest.sections.weights !== undefined)) {
    throw new Error('MegaBuf skinning requires both "joints" and "weights" sections together');
  }
  if (manifest.sections.tangents !== undefined) specs.push({ name: "tangents", sec: manifest.sections.tangents, bytes: manifest.totalVertices * 16, stride: 16, fmt: "vec4<f32>" });
  if (manifest.sections.joints !== undefined) specs.push({ name: "joints", sec: manifest.sections.joints, bytes: manifest.totalVertices * 4, stride: 4, fmt: "u32" });
  if (manifest.sections.weights !== undefined) specs.push({ name: "weights", sec: manifest.sections.weights, bytes: manifest.totalVertices * 16, stride: 16, fmt: "vec4<f32>" });

  const ranges: Array<{ readonly name: string; readonly start: number; readonly end: number }> = [];
  for (const { name, sec, bytes: expectedBytes, stride, fmt } of specs) {
    if (!Number.isInteger(sec.byteOffset) || sec.byteOffset < 0 || sec.byteOffset % 16 !== 0) {
      throw new Error(`MegaBuf section "${name}" byteOffset=${sec.byteOffset} must be 16-byte aligned`);
    }
    if (!Number.isInteger(sec.byteLength) || sec.byteLength < 0 || sec.byteLength % 4 !== 0) {
      throw new Error(`MegaBuf section "${name}" byteLength=${sec.byteLength} must be 4-byte aligned`);
    }
    if (sec.stride !== stride) throw new Error(`MegaBuf section "${name}" stride=${sec.stride} != expected ${stride}`);
    if (sec.format !== fmt) throw new Error(`MegaBuf section "${name}" format="${sec.format}" != expected "${fmt}"`);
    if (sec.byteLength !== expectedBytes) throw new Error(`MegaBuf section "${name}" byteLength=${sec.byteLength} != expected ${expectedBytes}`);
    const end = sec.byteOffset + sec.byteLength;
    if (end > buf.byteLength) throw new Error(`MegaBuf section "${name}" [${sec.byteOffset}, ${end}) exceeds buffer (${buf.byteLength}B)`);
    if (sec.byteLength > 0) ranges.push({ name, start: sec.byteOffset, end });
  }

  ranges.sort((a, b) => a.start - b.start);
  for (let i = 1; i < ranges.length; i++) {
    const prev = ranges[i - 1], curr = ranges[i];
    if (prev && curr && prev.end > curr.start) {
      throw new Error(`MegaBuf sections "${prev.name}" [..${prev.end}) and "${curr.name}" [${curr.start}..) overlap`);
    }
  }

  for (const m of manifest.meshes) {
    const vOk = Number.isInteger(m.vertexOffset) && Number.isInteger(m.vertexCount) &&
      m.vertexOffset >= 0 && m.vertexCount >= 0 && m.vertexOffset + m.vertexCount <= manifest.totalVertices;
    if (!vOk) throw new Error(`MegaBuf mesh "${m.name}" vertices exceed totalVertices=${manifest.totalVertices}`);
    const iOk = Number.isInteger(m.indexOffset) && Number.isInteger(m.indexCount) &&
      m.indexOffset >= 0 && m.indexCount >= 0 && m.indexOffset + m.indexCount <= manifest.totalIndices;
    if (!iOk) throw new Error(`MegaBuf mesh "${m.name}" indices exceed totalIndices=${manifest.totalIndices}`);
    if (!Number.isFinite(m.boundsRadius) || m.boundsRadius < 0) throw new Error(`MegaBuf mesh "${m.name}" invalid boundsRadius=${m.boundsRadius}`);
  }

  const idxSec = manifest.sections.indices;
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  for (let i = 0; i < manifest.totalIndices; i++) {
    const idx = view.getUint32(idxSec.byteOffset + i * 4, true);
    if (idx >= manifest.totalVertices) throw new Error(`MegaBuf index[${i}]=${idx} out of bounds (totalVertices=${manifest.totalVertices})`);
  }
  for (const m of manifest.meshes) {
    for (let i = 0; i < m.indexCount; i++) {
      const idx = view.getUint32(idxSec.byteOffset + (m.indexOffset + i) * 4, true);
      if (idx >= m.vertexCount) throw new Error(`MegaBuf mesh "${m.name}" index[${i}]=${idx} out of local bounds (vertexCount=${m.vertexCount})`);
    }
  }
}

/** Packs meshes into a validated, 16-byte-aligned hull-megabuf-v1 binary + manifest (with optional tangent/skin sections). */
export function buildMegaBuf(meshes: readonly MegaBufMeshInput[]): MegaBufBuildResult {
  let totalVertices = 0, totalIndices = 0;
  let hasTangents = false, hasJoints = false, hasWeights = false;
  const descriptors: MegaBufMeshDesc[] = [];

  for (const m of meshes) {
    if (m.positions.length % 4 !== 0 || m.normals.length !== m.positions.length || m.uvsColors.length !== m.positions.length) {
      throw new Error(`MegaBuf mesh "${m.name}" attribute arrays must share vec4 vertex count`);
    }
    const vcount = m.positions.length / 4;
    if (m.tangents !== undefined) {
      if (m.tangents.length !== m.positions.length) throw new Error(`MegaBuf mesh "${m.name}" tangents length mismatch`);
      for (let i = 0; i < m.tangents.length; i++) if (!Number.isFinite(m.tangents[i])) throw new Error(`MegaBuf mesh "${m.name}" non-finite tangent`);
      hasTangents = true;
    }
    if ((m.joints !== undefined) !== (m.weights !== undefined)) {
      throw new Error(`MegaBuf mesh "${m.name}" skinning requires both "joints" and "weights" together`);
    }
    if (m.joints !== undefined) {
      if (m.joints.length !== vcount) throw new Error(`MegaBuf mesh "${m.name}" joints length mismatch`);
      hasJoints = true;
    }
    if (m.weights !== undefined) {
      if (m.weights.length !== m.positions.length) throw new Error(`MegaBuf mesh "${m.name}" weights length mismatch`);
      for (let i = 0; i < m.weights.length; i++) if (!Number.isFinite(m.weights[i])) throw new Error(`MegaBuf mesh "${m.name}" non-finite weight`);
      hasWeights = true;
    }

    let minX = vcount > 0 ? Infinity : 0, minY = vcount > 0 ? Infinity : 0, minZ = vcount > 0 ? Infinity : 0;
    let maxX = vcount > 0 ? -Infinity : 0, maxY = vcount > 0 ? -Infinity : 0, maxZ = vcount > 0 ? -Infinity : 0;
    let maxR2 = 0;
    for (let i = 0; i < vcount; i++) {
      const x = m.positions[i * 4] ?? 0, y = m.positions[i * 4 + 1] ?? 0, z = m.positions[i * 4 + 2] ?? 0;
      if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) throw new Error(`MegaBuf mesh "${m.name}" non-finite position`);
      if (Number.isNaN(m.uvsColors[i * 4 + 2])) throw new Error(`MegaBuf mesh "${m.name}" vertex ${i} has NaN packed color in uvsColors.z (use packRgba8Safe)`);
      if (x < minX) minX = x; if (y < minY) minY = y; if (z < minZ) minZ = z;
      if (x > maxX) maxX = x; if (y > maxY) maxY = y; if (z > maxZ) maxZ = z;
      const r2 = x * x + y * y + z * z;
      if (r2 > maxR2) maxR2 = r2;
    }
    descriptors.push({
      name: m.name, vertexOffset: totalVertices, vertexCount: vcount, indexOffset: totalIndices, indexCount: m.indices.length,
      boundsRadius: Number(Math.sqrt(maxR2).toFixed(4)),
      aabbMin: [Number(minX.toFixed(4)), Number(minY.toFixed(4)), Number(minZ.toFixed(4))],
      aabbMax: [Number(maxX.toFixed(4)), Number(maxY.toFixed(4)), Number(maxZ.toFixed(4))],
    });
    totalVertices += vcount;
    totalIndices += m.indices.length;
  }

  const posBytes = totalVertices * 16, normBytes = totalVertices * 16, uvcBytes = totalVertices * 16, idxBytes = totalIndices * 4;
  const tanBytes = hasTangents ? totalVertices * 16 : 0;
  const jntBytes = hasJoints ? totalVertices * 4 : 0;
  const wgtBytes = hasWeights ? totalVertices * 16 : 0;

  let cursor = 0;
  const posOff = cursor; cursor = ALIGN_16(cursor + posBytes);
  const normOff = cursor; cursor = ALIGN_16(cursor + normBytes);
  const uvcOff = cursor; cursor = ALIGN_16(cursor + uvcBytes);
  const idxOff = cursor; cursor = ALIGN_16(cursor + idxBytes);
  const tanOff = cursor; if (hasTangents) cursor = ALIGN_16(cursor + tanBytes);
  const jntOff = cursor; if (hasJoints) cursor = ALIGN_16(cursor + jntBytes);
  const wgtOff = cursor; if (hasWeights) cursor = ALIGN_16(cursor + wgtBytes);

  const buffer = new ArrayBuffer(cursor);
  const positions = new Float32Array(buffer, posOff, totalVertices * 4);
  const normals = new Float32Array(buffer, normOff, totalVertices * 4);
  const uvsColors = new Float32Array(buffer, uvcOff, totalVertices * 4);
  const indices = new Uint32Array(buffer, idxOff, totalIndices);
  const tangents = hasTangents ? new Float32Array(buffer, tanOff, totalVertices * 4) : undefined;
  const joints = hasJoints ? new Uint32Array(buffer, jntOff, totalVertices) : undefined;
  const weights = hasWeights ? new Float32Array(buffer, wgtOff, totalVertices * 4) : undefined;

  let vCursor = 0, iCursor = 0;
  for (const m of meshes) {
    const vc = m.positions.length / 4;
    positions.set(m.positions, vCursor * 4);
    normals.set(m.normals, vCursor * 4);
    uvsColors.set(m.uvsColors, vCursor * 4);
    indices.set(m.indices, iCursor);
    if (tangents) {
      if (m.tangents) tangents.set(m.tangents, vCursor * 4);
      else for (let i = 0; i < vc; i++) { tangents[(vCursor + i) * 4] = 1; tangents[(vCursor + i) * 4 + 3] = 1; }
    }
    if (joints && m.joints) joints.set(m.joints, vCursor);
    if (weights && m.weights) weights.set(m.weights, vCursor * 4);
    vCursor += vc;
    iCursor += m.indices.length;
  }

  const manifest: MegaBufManifest = {
    format: "hull-megabuf-v1", coordinateSystem: "y-up-rh", totalVertices, totalIndices, byteLength: cursor,
    sections: {
      positions: { byteOffset: posOff, byteLength: posBytes, stride: 16, format: "vec4<f32>" },
      normals: { byteOffset: normOff, byteLength: normBytes, stride: 16, format: "vec4<f32>" },
      uvsColors: { byteOffset: uvcOff, byteLength: uvcBytes, stride: 16, format: "vec4<f32>" },
      indices: { byteOffset: idxOff, byteLength: idxBytes, stride: 4, format: "u32" },
      ...(hasTangents ? { tangents: { byteOffset: tanOff, byteLength: tanBytes, stride: 16, format: "vec4<f32>" } } : {}),
      ...(hasJoints ? { joints: { byteOffset: jntOff, byteLength: jntBytes, stride: 4, format: "u32" } } : {}),
      ...(hasWeights ? { weights: { byteOffset: wgtOff, byteLength: wgtBytes, stride: 16, format: "vec4<f32>" } } : {}),
    },
    meshes: descriptors,
  };
  validateMegaBuf(manifest, buffer);
  return {
    buffer, manifest, positions, normals, uvsColors, indices,
    ...(tangents !== undefined ? { tangents } : {}),
    ...(joints !== undefined ? { joints } : {}),
    ...(weights !== undefined ? { weights } : {}),
  };
}
