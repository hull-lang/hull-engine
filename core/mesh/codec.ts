// Domain-neutral Storage-Buffer Vertex Pulling Mega-Buffer codec (hull-megabuf-v1).
// Pure TypeScript, zero external dependencies, strict bounds & alignment validation.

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
  };
  readonly meshes: readonly MegaBufMeshDesc[];
}

export interface MegaBufMeshInput {
  readonly name: string;
  readonly positions: Float32Array;
  readonly normals: Float32Array;
  readonly uvsColors: Float32Array;
  readonly indices: Uint32Array;
}

export interface MegaBufBuildResult {
  readonly buffer: ArrayBuffer;
  readonly manifest: MegaBufManifest;
  readonly positions: Float32Array;
  readonly normals: Float32Array;
  readonly uvsColors: Float32Array;
  readonly indices: Uint32Array;
}

const ALIGN_16 = (n: number): number => (n + 15) & ~15;

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function readNonNegInt(obj: Record<string, unknown>, key: string, ctx: string): number {
  const val = obj[key];
  if (typeof val !== "number" || !Number.isInteger(val) || val < 0) {
    throw new Error(`Invalid MegaBuf ${ctx}.${key}: expected non-negative integer`);
  }
  return val;
}

function readFiniteNum(obj: Record<string, unknown>, key: string, ctx: string): number {
  const val = obj[key];
  if (typeof val !== "number" || !Number.isFinite(val)) {
    throw new Error(`Invalid MegaBuf ${ctx}.${key}: expected finite number`);
  }
  return val;
}

function readTuple3(val: unknown, ctx: string): readonly [number, number, number] {
  if (!Array.isArray(val) || val.length !== 3) {
    throw new Error(`Invalid MegaBuf ${ctx}: expected 3 finite numbers`);
  }
  const [a, b, c] = [val[0], val[1], val[2]];
  if (
    typeof a !== "number" || typeof b !== "number" || typeof c !== "number" ||
    !Number.isFinite(a) || !Number.isFinite(b) || !Number.isFinite(c)
  ) {
    throw new Error(`Invalid MegaBuf ${ctx}: expected 3 finite numbers`);
  }
  return [a, b, c];
}

function parseSection(raw: unknown, name: string): MegaBufSection {
  if (!isRecord(raw)) throw new Error(`Invalid MegaBuf section "${name}"`);
  const format = raw["format"];
  if (typeof format !== "string" || format.length === 0) {
    throw new Error(`Invalid MegaBuf section "${name}".format`);
  }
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
  if (raw["format"] !== "hull-megabuf-v1") {
    throw new Error(`Unsupported MegaBuf format "${String(raw["format"])}"`);
  }
  if (raw["coordinateSystem"] !== "y-up-rh") {
    throw new Error(`Unsupported MegaBuf coordinateSystem "${String(raw["coordinateSystem"])}"`);
  }
  const sectionsRaw = raw["sections"];
  if (!isRecord(sectionsRaw)) throw new Error("MegaBuf manifest missing sections object");
  const meshesRaw = raw["meshes"];
  if (!Array.isArray(meshesRaw)) throw new Error("MegaBuf manifest missing meshes array");

  const meshes: MegaBufMeshDesc[] = [];
  for (let i = 0; i < meshesRaw.length; i++) {
    const m = meshesRaw[i];
    if (!isRecord(m)) throw new Error(`MegaBuf manifest meshes[${i}] must be an object`);
    const name = m["name"];
    if (typeof name !== "string" || name.length === 0) {
      throw new Error(`MegaBuf manifest meshes[${i}] missing non-empty name`);
    }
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

  return {
    format: "hull-megabuf-v1",
    coordinateSystem: "y-up-rh",
    totalVertices: readNonNegInt(raw, "totalVertices", "manifest"),
    totalIndices: readNonNegInt(raw, "totalIndices", "manifest"),
    byteLength: readNonNegInt(raw, "byteLength", "manifest"),
    sections: {
      positions: parseSection(sectionsRaw["positions"], "positions"),
      normals: parseSection(sectionsRaw["normals"], "normals"),
      uvsColors: parseSection(sectionsRaw["uvsColors"], "uvsColors"),
      indices: parseSection(sectionsRaw["indices"], "indices"),
    },
    meshes,
  };
}

export function findMeshDescriptor(
  manifest: MegaBufManifest,
  name: string,
): MegaBufMeshDesc | undefined {
  for (let i = 0; i < manifest.meshes.length; i++) {
    const desc = manifest.meshes[i];
    if (desc && desc.name === name) return desc;
  }
  return undefined;
}

/** Validates manifest invariants, 4-byte alignment, non-overlapping sections, and every u32 index. */
export function validateMegaBuf(
  manifest: MegaBufManifest,
  bytes: ArrayBuffer | Uint8Array,
): void {
  if (manifest.format !== "hull-megabuf-v1") throw new Error(`Invalid MegaBuf format "${String(manifest.format)}"`);
  if (manifest.coordinateSystem !== "y-up-rh") throw new Error(`Invalid MegaBuf coordinateSystem "${String(manifest.coordinateSystem)}"`);
  const buf = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  if (manifest.byteLength !== buf.byteLength) {
    throw new Error(`MegaBuf byteLength mismatch: manifest=${manifest.byteLength}B vs buffer=${buf.byteLength}B`);
  }
  if (!Number.isInteger(manifest.totalVertices) || manifest.totalVertices < 0) {
    throw new Error(`Invalid MegaBuf totalVertices=${manifest.totalVertices}`);
  }
  if (!Number.isInteger(manifest.totalIndices) || manifest.totalIndices < 0) {
    throw new Error(`Invalid MegaBuf totalIndices=${manifest.totalIndices}`);
  }

  const sectionSpecs = [
    { name: "positions", sec: manifest.sections.positions, expectedBytes: manifest.totalVertices * 16 },
    { name: "normals", sec: manifest.sections.normals, expectedBytes: manifest.totalVertices * 16 },
    { name: "uvsColors", sec: manifest.sections.uvsColors, expectedBytes: manifest.totalVertices * 16 },
    { name: "indices", sec: manifest.sections.indices, expectedBytes: manifest.totalIndices * 4 },
  ] as const;

  const ranges: Array<{ readonly name: string; readonly start: number; readonly end: number }> = [];
  for (const { name, sec, expectedBytes } of sectionSpecs) {
    if (!Number.isInteger(sec.byteOffset) || sec.byteOffset < 0 || sec.byteOffset % 4 !== 0) {
      throw new Error(`MegaBuf section "${name}" byteOffset=${sec.byteOffset} must be 4-byte aligned`);
    }
    if (!Number.isInteger(sec.byteLength) || sec.byteLength < 0 || sec.byteLength % 4 !== 0) {
      throw new Error(`MegaBuf section "${name}" byteLength=${sec.byteLength} must be 4-byte aligned`);
    }
    if (sec.byteLength !== expectedBytes) {
      throw new Error(`MegaBuf section "${name}" byteLength=${sec.byteLength} != expected ${expectedBytes}`);
    }
    const end = sec.byteOffset + sec.byteLength;
    if (end > buf.byteLength) {
      throw new Error(`MegaBuf section "${name}" [${sec.byteOffset}, ${end}) exceeds buffer (${buf.byteLength}B)`);
    }
    if (sec.byteLength > 0) ranges.push({ name, start: sec.byteOffset, end });
  }

  ranges.sort((a, b) => a.start - b.start);
  for (let i = 1; i < ranges.length; i++) {
    const prev = ranges[i - 1];
    const curr = ranges[i];
    if (prev && curr && prev.end > curr.start) {
      throw new Error(
        `MegaBuf sections "${prev.name}" [..${prev.end}) and "${curr.name}" [${curr.start}..) overlap`,
      );
    }
  }

  for (const m of manifest.meshes) {
    const vOk = Number.isInteger(m.vertexOffset) && Number.isInteger(m.vertexCount) &&
      m.vertexOffset >= 0 && m.vertexCount >= 0 && m.vertexOffset + m.vertexCount <= manifest.totalVertices;
    if (!vOk) {
      throw new Error(`MegaBuf mesh "${m.name}" vertices [${m.vertexOffset}, +${m.vertexCount}) exceed totalVertices=${manifest.totalVertices}`);
    }
    const iOk = Number.isInteger(m.indexOffset) && Number.isInteger(m.indexCount) &&
      m.indexOffset >= 0 && m.indexCount >= 0 && m.indexOffset + m.indexCount <= manifest.totalIndices;
    if (!iOk) {
      throw new Error(`MegaBuf mesh "${m.name}" indices [${m.indexOffset}, +${m.indexCount}) exceed totalIndices=${manifest.totalIndices}`);
    }
    if (!Number.isFinite(m.boundsRadius) || m.boundsRadius < 0) {
      throw new Error(`MegaBuf mesh "${m.name}" has invalid boundsRadius=${m.boundsRadius}`);
    }
  }

  const idxSec = manifest.sections.indices;
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  for (let i = 0; i < manifest.totalIndices; i++) {
    const idx = view.getUint32(idxSec.byteOffset + i * 4, true);
    if (idx >= manifest.totalVertices) {
      throw new Error(
        `MegaBuf index[${i}]=${idx} out of bounds (totalVertices=${manifest.totalVertices})`,
      );
    }
  }
}

/** Packs an array of meshes into a validated, 16-byte-aligned hull-megabuf-v1 binary + manifest. */
export function buildMegaBuf(meshes: readonly MegaBufMeshInput[]): MegaBufBuildResult {
  let totalVertices = 0;
  let totalIndices = 0;
  const descriptors: MegaBufMeshDesc[] = [];

  for (const m of meshes) {
    if (
      m.positions.length % 4 !== 0 ||
      m.normals.length !== m.positions.length ||
      m.uvsColors.length !== m.positions.length
    ) {
      throw new Error(`MegaBuf mesh "${m.name}" attribute arrays must share vec4 vertex count`);
    }
    const vcount = m.positions.length / 4;
    const icount = m.indices.length;
    let minX = vcount > 0 ? Infinity : 0, minY = vcount > 0 ? Infinity : 0, minZ = vcount > 0 ? Infinity : 0;
    let maxX = vcount > 0 ? -Infinity : 0, maxY = vcount > 0 ? -Infinity : 0, maxZ = vcount > 0 ? -Infinity : 0;
    let maxR2 = 0;

    for (let i = 0; i < vcount; i++) {
      const x = m.positions[i * 4] ?? 0, y = m.positions[i * 4 + 1] ?? 0, z = m.positions[i * 4 + 2] ?? 0;
      if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
        throw new Error(`MegaBuf mesh "${m.name}" vertex ${i} contains non-finite position`);
      }
      if (x < minX) minX = x; if (y < minY) minY = y; if (z < minZ) minZ = z;
      if (x > maxX) maxX = x; if (y > maxY) maxY = y; if (z > maxZ) maxZ = z;
      const r2 = x * x + y * y + z * z;
      if (r2 > maxR2) maxR2 = r2;
    }

    descriptors.push({
      name: m.name,
      vertexOffset: totalVertices,
      vertexCount: vcount,
      indexOffset: totalIndices,
      indexCount: icount,
      boundsRadius: Number(Math.sqrt(maxR2).toFixed(4)),
      aabbMin: [Number(minX.toFixed(4)), Number(minY.toFixed(4)), Number(minZ.toFixed(4))],
      aabbMax: [Number(maxX.toFixed(4)), Number(maxY.toFixed(4)), Number(maxZ.toFixed(4))],
    });
    totalVertices += vcount;
    totalIndices += icount;
  }

  const posBytes = totalVertices * 16;
  const normBytes = totalVertices * 16;
  const uvcBytes = totalVertices * 16;
  const idxBytes = totalIndices * 4;

  const posOff = 0;
  const normOff = ALIGN_16(posOff + posBytes);
  const uvcOff = ALIGN_16(normOff + normBytes);
  const idxOff = ALIGN_16(uvcOff + uvcBytes);
  const totalBytes = ALIGN_16(idxOff + idxBytes);

  const buffer = new ArrayBuffer(totalBytes);
  const positions = new Float32Array(buffer, posOff, totalVertices * 4);
  const normals = new Float32Array(buffer, normOff, totalVertices * 4);
  const uvsColors = new Float32Array(buffer, uvcOff, totalVertices * 4);
  const indices = new Uint32Array(buffer, idxOff, totalIndices);

  let vCursor = 0;
  let iCursor = 0;
  for (const m of meshes) {
    positions.set(m.positions, vCursor * 4);
    normals.set(m.normals, vCursor * 4);
    uvsColors.set(m.uvsColors, vCursor * 4);
    indices.set(m.indices, iCursor);
    vCursor += m.positions.length / 4;
    iCursor += m.indices.length;
  }

  const manifest: MegaBufManifest = {
    format: "hull-megabuf-v1",
    coordinateSystem: "y-up-rh",
    totalVertices,
    totalIndices,
    byteLength: totalBytes,
    sections: {
      positions: { byteOffset: posOff, byteLength: posBytes, stride: 16, format: "vec4<f32>" },
      normals: { byteOffset: normOff, byteLength: normBytes, stride: 16, format: "vec4<f32>" },
      uvsColors: { byteOffset: uvcOff, byteLength: uvcBytes, stride: 16, format: "vec4<f32>" },
      indices: { byteOffset: idxOff, byteLength: idxBytes, stride: 4, format: "u32" },
    },
    meshes: descriptors,
  };

  validateMegaBuf(manifest, buffer);
  return { buffer, manifest, positions, normals, uvsColors, indices };
}
