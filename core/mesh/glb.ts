// Strict zero-dependency GLB 2.0 binary mesh & scene parser honoring interleaved byteStride,
// accessor bounds/component validation, KHR_mesh_quantization, and optional 16-bit index limits.

import { COMP_F32, readFloatAccessor, readIndicesAccessor } from "./glb_accessors.ts";
import {
  isRecord,
  packRgba8Safe,
  parseGlbContainer,
  readOptionalNonNegInt,
  readRequiredNonNegInt,
  triPlanarUv,
  type GlbContainer,
} from "./glb_container.ts";

export {
  parseGlbScene,
  type GlbColliderHull,
  type GlbSceneNode,
  type GlbSceneNodeMarker,
  type GlbSubmesh,
  type ParsedGlbScene,
  type ParseGlbSceneOptions,
} from "./glb_scene.ts";
export type {
  GlbAddressMode,
  GlbAlphaMode,
  GlbFilterMode,
  GlbImageSlice,
  GlbMaterial,
  GlbTextureRef,
  GlbTextureSampler,
  GlbTextureTransform,
} from "./glb_materials.ts";
export type {
  GlbAnimationChannel,
  GlbAnimationClip,
  GlbAnimationInterpolation,
  GlbAnimationPath,
  GlbAnimationSampler,
  GlbSkin,
} from "./glb_rig.ts";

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

function assertLegacyFloat32(c: GlbContainer, accIdx: number, attrName: string): void {
  const acc = c.accessors[accIdx];
  if (acc && acc.componentType !== COMP_F32) {
    throw new Error(
      `GLB ${attrName} must use FLOAT (5126) in parseGlb() (got componentType=${acc.componentType}); use parseGlbScene() for KHR_mesh_quantization`,
    );
  }
}

/** Parses a single GLB 2.0 FLOAT mesh primitive into vertex-pulling vec4 arrays + u32 indices. */
export function parseGlb(
  input: Uint8Array | ArrayBuffer,
  opts: ParseGlbOptions = {},
): ParsedGlbMesh {
  const c = parseGlbContainer(input);
  const bvRaw = c.gltf["bufferViews"];
  const accRaw = c.gltf["accessors"];
  const meshesRaw = c.gltf["meshes"];
  if (!Array.isArray(bvRaw) || !Array.isArray(accRaw) || !Array.isArray(meshesRaw)) {
    throw new Error("GLB JSON missing bufferViews, accessors, or meshes");
  }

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

  assertLegacyFloat32(c, posIdx, "POSITION");
  if (normIdx !== undefined) assertLegacyFloat32(c, normIdx, "NORMAL");
  if (uvIdx !== undefined) assertLegacyFloat32(c, uvIdx, "TEXCOORD_0");

  const pos3 = readFloatAccessor(c, posIdx, ["VEC3"], "POSITION").data;
  const vertexCount = pos3.length / 3;
  const norm3 = normIdx !== undefined ? readFloatAccessor(c, normIdx, ["VEC3"], "NORMAL").data : null;
  if (norm3 && norm3.length / 3 !== vertexCount) {
    throw new Error(`GLB NORMAL count (${norm3.length / 3}) != POSITION count (${vertexCount})`);
  }
  const uv2 = uvIdx !== undefined ? readFloatAccessor(c, uvIdx, ["VEC2"], "TEXCOORD_0").data : null;
  if (uv2 && uv2.length / 2 !== vertexCount) {
    throw new Error(`GLB TEXCOORD_0 count (${uv2.length / 2}) != POSITION count (${vertexCount})`);
  }

  let indices: Uint32Array;
  const indicesIdx = readOptionalNonNegInt(primObj, "indices", "primitive");
  if (indicesIdx !== undefined) {
    indices = readIndicesAccessor(c, indicesIdx);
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

  const meshName =
    opts.name ??
    (typeof meshObj["name"] === "string" && meshObj["name"].length > 0 ? meshObj["name"] : "glb_mesh");
  return { name: meshName, positions, normals, uvsColors, indices, vertexCount, indexCount: indices.length };
}
