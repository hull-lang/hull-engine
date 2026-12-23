// glTF 2.0 PBR materials, texture references (Albedo, Normal, Packed ORM, Occlusion, Emissive),
// sampler descriptors, KHR_texture_transform, and embedded binary image slices parser.

import {
  isRecord,
  readFiniteTuple,
  readOptionalFiniteNum,
  readOptionalNonNegInt,
  readOptionalString,
  readRequiredNonNegInt,
  type GlbContainer,
} from "./glb_container.ts";

export interface GlbImageSlice {
  readonly name: string;
  readonly mimeType: string;
  readonly bytes: Uint8Array;
  readonly bufferView: number;
}

export interface GlbTextureTransform {
  readonly offset: readonly [number, number];
  readonly rotation: number;
  readonly scale: readonly [number, number];
  readonly texCoord?: number;
}

export type GlbFilterMode = "nearest" | "linear";
export type GlbAddressMode = "clamp-to-edge" | "mirror-repeat" | "repeat";

export interface GlbTextureSampler {
  readonly magFilter: GlbFilterMode;
  readonly minFilter: GlbFilterMode;
  readonly mipmapFilter: GlbFilterMode;
  readonly addressModeU: GlbAddressMode;
  readonly addressModeV: GlbAddressMode;
}

export interface GlbTextureRef {
  readonly index: number;
  readonly imageIndex: number;
  readonly texCoord: number;
  readonly scale?: number;
  readonly strength?: number;
  readonly transform?: GlbTextureTransform;
  readonly sampler?: GlbTextureSampler;
}

export type GlbAlphaMode = "OPAQUE" | "MASK" | "BLEND";

export interface GlbMaterial {
  readonly name: string;
  readonly baseColorFactor: readonly [number, number, number, number];
  readonly metallicFactor: number;
  readonly roughnessFactor: number;
  readonly emissiveFactor: readonly [number, number, number];
  readonly alphaMode: GlbAlphaMode;
  readonly alphaCutoff: number;
  readonly doubleSided: boolean;
  readonly baseColorTexture?: GlbTextureRef;
  readonly normalTexture?: GlbTextureRef;
  readonly metallicRoughnessTexture?: GlbTextureRef;
  readonly occlusionTexture?: GlbTextureRef;
  readonly emissiveTexture?: GlbTextureRef;
}

function sniffMimeType(bytes: Uint8Array): string {
  if (bytes.byteLength >= 4 && bytes[0] === 0x89 && bytes[1] === 0x50 && bytes[2] === 0x4e && bytes[3] === 0x47) return "image/png";
  if (bytes.byteLength >= 3 && bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff) return "image/jpeg";
  return "application/octet-stream";
}

function decodeBase64DataUri(uri: string, ctx: string): { readonly mimeType: string; readonly bytes: Uint8Array } {
  const comma = uri.indexOf(",");
  if (comma < 0) throw new Error(`Malformed data URI in GLB ${ctx}`);
  const parts = uri.slice(5, comma).split(";");
  const mimeType = parts[0] && parts[0].length > 0 ? parts[0] : "application/octet-stream";
  if (!parts.includes("base64")) throw new Error(`GLB ${ctx} data URI must be base64 encoded`);
  const bin = atob(uri.slice(comma + 1));
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return { mimeType, bytes };
}

export function parseGlbImages(c: GlbContainer): GlbImageSlice[] {
  const raw = c.gltf["images"];
  if (raw === undefined) return [];
  if (!Array.isArray(raw)) throw new Error("Invalid GLB images array");
  const out: GlbImageSlice[] = [];
  for (let i = 0; i < raw.length; i++) {
    const item = raw[i];
    if (!isRecord(item)) throw new Error(`Invalid GLB images[${i}]`);
    const name = readOptionalString(item, "name") ?? `image_${i}`;
    const bvIdx = readOptionalNonNegInt(item, "bufferView", `images[${i}]`);
    if (bvIdx !== undefined) {
      const bv = c.bufferViews[bvIdx];
      if (!bv) throw new Error(`GLB images[${i}].bufferView=${bvIdx} out of bounds`);
      const bytes = c.binBytes.subarray(bv.byteOffset, bv.byteOffset + bv.byteLength);
      out.push({ name, mimeType: readOptionalString(item, "mimeType") ?? sniffMimeType(bytes), bytes, bufferView: bvIdx });
    } else {
      const uri = readOptionalString(item, "uri");
      if (!uri || !uri.startsWith("data:")) throw new Error(`GLB images[${i}] must embed a bufferView or base64 data URI`);
      const decoded = decodeBase64DataUri(uri, `images[${i}]`);
      out.push({ name, mimeType: decoded.mimeType, bytes: decoded.bytes, bufferView: -1 });
    }
  }
  return out;
}

function mapWrapMode(code: number | undefined, ctx: string): GlbAddressMode {
  if (code === undefined || code === 10497) return "repeat";
  if (code === 33071) return "clamp-to-edge";
  if (code === 33648) return "mirror-repeat";
  throw new Error(`Unsupported GLB ${ctx} wrap mode ${code}`);
}

function parseGlbSamplers(c: GlbContainer): GlbTextureSampler[] {
  const raw = c.gltf["samplers"];
  if (raw === undefined) return [];
  if (!Array.isArray(raw)) throw new Error("Invalid GLB samplers array");
  const out: GlbTextureSampler[] = [];
  for (let i = 0; i < raw.length; i++) {
    const item = raw[i];
    if (!isRecord(item)) throw new Error(`Invalid GLB samplers[${i}]`);
    const ctx = `samplers[${i}]`;
    const mag = readOptionalNonNegInt(item, "magFilter", ctx);
    if (mag !== undefined && mag !== 9728 && mag !== 9729) throw new Error(`Unsupported GLB ${ctx}.magFilter=${mag}`);
    const min = readOptionalNonNegInt(item, "minFilter", ctx);
    let minFilter: GlbFilterMode = "linear", mipmapFilter: GlbFilterMode = "linear";
    if (min === 9728 || min === 9984) { minFilter = "nearest"; mipmapFilter = "nearest"; }
    else if (min === 9986) { minFilter = "nearest"; mipmapFilter = "linear"; }
    else if (min === 9729 || min === 9985) { minFilter = "linear"; mipmapFilter = "nearest"; }
    else if (min !== undefined && min !== 9987) throw new Error(`Unsupported GLB ${ctx}.minFilter=${min}`);
    out.push({
      magFilter: mag === 9728 ? "nearest" : "linear",
      minFilter,
      mipmapFilter,
      addressModeU: mapWrapMode(readOptionalNonNegInt(item, "wrapS", ctx), `${ctx}.wrapS`),
      addressModeV: mapWrapMode(readOptionalNonNegInt(item, "wrapT", ctx), `${ctx}.wrapT`),
    });
  }
  return out;
}

interface ParsedTextureEntry {
  readonly imageIndex: number;
  readonly sampler?: GlbTextureSampler;
}

function parseTextures(c: GlbContainer, imageCount: number): ParsedTextureEntry[] {
  const raw = c.gltf["textures"];
  if (raw === undefined) return [];
  if (!Array.isArray(raw)) throw new Error("Invalid GLB textures array");
  const samplers = parseGlbSamplers(c);
  const out: ParsedTextureEntry[] = [];
  for (let i = 0; i < raw.length; i++) {
    const item = raw[i];
    if (!isRecord(item)) throw new Error(`Invalid GLB textures[${i}]`);
    const src = readOptionalNonNegInt(item, "source", `textures[${i}]`);
    if (src !== undefined && src >= imageCount) throw new Error(`GLB textures[${i}].source=${src} out of range (${imageCount})`);
    const smpIdx = readOptionalNonNegInt(item, "sampler", `textures[${i}]`);
    if (smpIdx !== undefined && smpIdx >= samplers.length) throw new Error(`GLB textures[${i}].sampler=${smpIdx} out of range (${samplers.length})`);
    const sampler = smpIdx !== undefined ? samplers[smpIdx] : undefined;
    out.push({ imageIndex: src ?? -1, ...(sampler !== undefined ? { sampler } : {}) });
  }
  return out;
}

function parseTextureTransform(raw: unknown, ctx: string): GlbTextureTransform | undefined {
  if (!isRecord(raw)) return undefined;
  const tt = raw["KHR_texture_transform"];
  if (tt === undefined) return undefined;
  if (!isRecord(tt)) throw new Error(`Invalid GLB ${ctx}.extensions.KHR_texture_transform`);
  const tCtx = `${ctx}.KHR_texture_transform`;
  const offArr = tt["offset"] !== undefined ? readFiniteTuple(tt["offset"], 2, `${tCtx}.offset`) : null;
  const sclArr = tt["scale"] !== undefined ? readFiniteTuple(tt["scale"], 2, `${tCtx}.scale`) : null;
  const rotation = readOptionalFiniteNum(tt, "rotation", tCtx) ?? 0;
  const texCoord = readOptionalNonNegInt(tt, "texCoord", tCtx);
  return {
    offset: offArr ? [offArr[0] ?? 0, offArr[1] ?? 0] : [0, 0],
    rotation,
    scale: sclArr ? [sclArr[0] ?? 1, sclArr[1] ?? 1] : [1, 1],
    ...(texCoord !== undefined ? { texCoord } : {}),
  };
}

function parseTextureRef(raw: unknown, textures: readonly ParsedTextureEntry[], ctx: string): GlbTextureRef | undefined {
  if (raw === undefined) return undefined;
  if (!isRecord(raw)) throw new Error(`Invalid GLB ${ctx}`);
  const index = readRequiredNonNegInt(raw, "index", ctx);
  const entry = textures[index];
  if (!entry) throw new Error(`GLB ${ctx}.index=${index} out of range (${textures.length})`);
  const transform = parseTextureTransform(raw["extensions"], ctx);
  const texCoord = transform?.texCoord ?? readOptionalNonNegInt(raw, "texCoord", ctx) ?? 0;
  const scale = readOptionalFiniteNum(raw, "scale", ctx);
  const strength = readOptionalFiniteNum(raw, "strength", ctx);
  return {
    index,
    imageIndex: entry.imageIndex,
    texCoord,
    ...(scale !== undefined ? { scale } : {}),
    ...(strength !== undefined ? { strength } : {}),
    ...(transform !== undefined ? { transform } : {}),
    ...(entry.sampler !== undefined ? { sampler: entry.sampler } : {}),
  };
}

export function parseGlbMaterials(c: GlbContainer, imageCount: number): GlbMaterial[] {
  const raw = c.gltf["materials"];
  if (raw === undefined) return [];
  if (!Array.isArray(raw)) throw new Error("Invalid GLB materials array");
  const textures = parseTextures(c, imageCount);
  const out: GlbMaterial[] = [];

  for (let i = 0; i < raw.length; i++) {
    const item = raw[i];
    if (!isRecord(item)) throw new Error(`Invalid GLB materials[${i}]`);
    const ctx = `materials[${i}]`;
    const pbrRaw = item["pbrMetallicRoughness"];
    if (pbrRaw !== undefined && !isRecord(pbrRaw)) throw new Error(`Invalid GLB ${ctx}.pbrMetallicRoughness`);
    const pbr = isRecord(pbrRaw) ? pbrRaw : {};
    const bcfArr = pbr["baseColorFactor"] !== undefined ? readFiniteTuple(pbr["baseColorFactor"], 4, `${ctx}.baseColorFactor`) : null;
    const baseColorFactor: readonly [number, number, number, number] = bcfArr ? [bcfArr[0] ?? 1, bcfArr[1] ?? 1, bcfArr[2] ?? 1, bcfArr[3] ?? 1] : [1, 1, 1, 1];
    const metallicFactor = readOptionalFiniteNum(pbr, "metallicFactor", `${ctx}.pbr`) ?? 1;
    const roughnessFactor = readOptionalFiniteNum(pbr, "roughnessFactor", `${ctx}.pbr`) ?? 1;
    const emArr = item["emissiveFactor"] !== undefined ? readFiniteTuple(item["emissiveFactor"], 3, `${ctx}.emissiveFactor`) : null;
    const emissiveFactor: readonly [number, number, number] = emArr ? [emArr[0] ?? 0, emArr[1] ?? 0, emArr[2] ?? 0] : [0, 0, 0];

    const alphaRaw = item["alphaMode"];
    let alphaMode: GlbAlphaMode = "OPAQUE";
    if (alphaRaw !== undefined) {
      if (alphaRaw !== "OPAQUE" && alphaRaw !== "MASK" && alphaRaw !== "BLEND") throw new Error(`Invalid GLB ${ctx}.alphaMode="${String(alphaRaw)}"`);
      alphaMode = alphaRaw;
    }
    const alphaCutoff = readOptionalFiniteNum(item, "alphaCutoff", ctx) ?? 0.5;
    const doubleSidedRaw = item["doubleSided"];
    if (doubleSidedRaw !== undefined && typeof doubleSidedRaw !== "boolean") throw new Error(`Invalid GLB ${ctx}.doubleSided`);

    const baseColorTexture = parseTextureRef(pbr["baseColorTexture"], textures, `${ctx}.baseColorTexture`);
    const normalTexture = parseTextureRef(item["normalTexture"], textures, `${ctx}.normalTexture`);
    const metallicRoughnessTexture = parseTextureRef(pbr["metallicRoughnessTexture"], textures, `${ctx}.metallicRoughnessTexture`);
    const occlusionTexture = parseTextureRef(item["occlusionTexture"], textures, `${ctx}.occlusionTexture`);
    const emissiveTexture = parseTextureRef(item["emissiveTexture"], textures, `${ctx}.emissiveTexture`);

    out.push({
      name: readOptionalString(item, "name") ?? `material_${i}`,
      baseColorFactor, metallicFactor, roughnessFactor, emissiveFactor,
      alphaMode, alphaCutoff, doubleSided: doubleSidedRaw ?? false,
      ...(baseColorTexture !== undefined ? { baseColorTexture } : {}),
      ...(normalTexture !== undefined ? { normalTexture } : {}),
      ...(metallicRoughnessTexture !== undefined ? { metallicRoughnessTexture } : {}),
      ...(occlusionTexture !== undefined ? { occlusionTexture } : {}),
      ...(emissiveTexture !== undefined ? { emissiveTexture } : {}),
    });
  }
  return out;
}
