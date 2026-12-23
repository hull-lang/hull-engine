// Bridges `core/mesh/glb.ts` (`parseGlbScene`) into `AssetCatalog` (`AdaptedGlbAsset`).
// Handles per-group LOD selection (always retaining unsuffixed parts), fail-closed skinning
// validation, `UCX_*`/`col_*` collider extraction, materials, animations, and PNG IHDR dim peeking.
// Note: requires self-contained embedded images (`bufferView` or base64 data URI).

import type { MegaBufMeshInput } from "../mesh/codec.ts";
import { parseGlbScene, type GlbSubmesh, type ParseGlbSceneOptions } from "../mesh/glb.ts";
import type { AdaptedGlbAsset, AssetColliderMetadata } from "./catalog.ts";

export interface GlbSceneAssetOptions extends ParseGlbSceneOptions {
  /** Select this LOD level for `*_LOD<n>` groups while always retaining unsuffixed parts. */
  readonly lodLevel?: number;
}

const PNG_SIG = [137, 80, 78, 71, 13, 10, 26, 10] as const;
const LOD_SUFFIX_RE = /_LOD(\d+)$/i;

function peekPngMaxDim(bytes: Uint8Array): number | undefined {
  if (bytes.byteLength < 24) return undefined;
  for (let i = 0; i < 8; i++) if (bytes[i] !== PNG_SIG[i]) return undefined;
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (dv.getUint32(8, false) < 13 || dv.getUint32(12, false) !== 0x49484452) return undefined;
  const w = dv.getUint32(16, false), h = dv.getUint32(20, false);
  return w >= 1 && h >= 1 ? Math.max(w, h) : undefined;
}

function selectLodSubmeshes(
  assetId: string,
  submeshes: readonly GlbSubmesh[],
  requestedLod: number | undefined,
): readonly GlbSubmesh[] {
  const unsuffixed: GlbSubmesh[] = [];
  const groups = new Map<string, GlbSubmesh[]>();
  for (const s of submeshes) {
    const group = s.lodGroup ?? (() => {
      const m = LOD_SUFFIX_RE.exec(s.nodeName);
      return m ? s.nodeName.slice(0, m.index).toLowerCase() : undefined;
    })();
    if (group === undefined) {
      unsuffixed.push(s);
    } else {
      const list = groups.get(group);
      if (list) list.push(s);
      else groups.set(group, [s]);
    }
  }

  const out: GlbSubmesh[] = [...unsuffixed];
  for (const [base, list] of groups.entries()) {
    let target = requestedLod;
    if (target === undefined) {
      let minLod = Infinity;
      for (const s of list) if (s.lodLevel < minLod) minLod = s.lodLevel;
      target = Number.isFinite(minLod) ? minLod : 0;
    }
    const matched = list.filter((s) => s.lodLevel === target);
    if (matched.length === 0) {
      throw new Error(`adaptGlbScene("${assetId}"): LOD group "${base}" has no submeshes at lodLevel=${target}`);
    }
    for (const s of matched) out.push(s);
  }
  return out;
}

function mergeSubmeshes(assetId: string, submeshes: readonly GlbSubmesh[]): MegaBufMeshInput {
  let skinnedCount = 0;
  let skinId = -1;
  for (const s of submeshes) {
    if (s.skinIndex >= 0) {
      skinnedCount += 1;
      if (skinId < 0) skinId = s.skinIndex;
      else if (s.skinIndex !== skinId) {
        throw new Error(
          `adaptGlbScene("${assetId}"): cannot merge multiple skins (${skinId} and ${s.skinIndex}) into one asset`,
        );
      }
    }
  }
  if (skinnedCount > 0 && skinnedCount < submeshes.length) {
    throw new Error(
      `adaptGlbScene("${assetId}"): cannot merge mixed skinned (${skinnedCount}) and rigid (${submeshes.length - skinnedCount}) submeshes`,
    );
  }
  const isSkinned = skinnedCount === submeshes.length;

  if (submeshes.length === 1) {
    const only = submeshes[0];
    if (!only) throw new Error(`adaptGlbScene("${assetId}"): empty submesh list`);
    return {
      name: assetId,
      positions: only.positions,
      normals: only.normals,
      uvsColors: only.uvsColors,
      indices: only.indices,
      ...(only.tangents !== undefined ? { tangents: only.tangents } : {}),
      ...(isSkinned && only.joints !== undefined && only.weights !== undefined
        ? { joints: only.joints, weights: only.weights }
        : {}),
    };
  }

  let totalVerts = 0, totalIdx = 0;
  let allTangents = true;
  for (const s of submeshes) {
    totalVerts += s.vertexCount;
    totalIdx += s.indexCount;
    if (s.tangents === undefined) allTangents = false;
  }

  const positions = new Float32Array(totalVerts * 4);
  const normals = new Float32Array(totalVerts * 4);
  const uvsColors = new Float32Array(totalVerts * 4);
  const indices = new Uint32Array(totalIdx);
  const tangents = allTangents ? new Float32Array(totalVerts * 4) : undefined;
  const joints = isSkinned ? new Uint32Array(totalVerts) : undefined;
  const weights = isSkinned ? new Float32Array(totalVerts * 4) : undefined;

  let vOff = 0, iOff = 0;
  for (const s of submeshes) {
    positions.set(s.positions, vOff * 4);
    normals.set(s.normals, vOff * 4);
    uvsColors.set(s.uvsColors, vOff * 4);
    if (tangents && s.tangents) tangents.set(s.tangents, vOff * 4);
    if (joints && weights && s.joints && s.weights) {
      joints.set(s.joints, vOff);
      weights.set(s.weights, vOff * 4);
    }
    for (let i = 0; i < s.indexCount; i++) indices[iOff + i] = ((s.indices[i] ?? 0) + vOff) >>> 0;
    vOff += s.vertexCount;
    iOff += s.indexCount;
  }

  return {
    name: assetId,
    positions,
    normals,
    uvsColors,
    indices,
    ...(tangents !== undefined ? { tangents } : {}),
    ...(joints !== undefined && weights !== undefined ? { joints, weights } : {}),
  };
}

/**
 * Parses a self-contained GLB 2.0 scene via `parseGlbScene` and adapts it into an `AssetCatalog`
 * entry (supporting multi-primitive merge, node transforms, per-group LOD selection, quantization,
 * `UCX_*`/`col_*` colliders, PBR materials, animations, and PNG IHDR dimension detection).
 */
export function adaptGlbScene(
  bytes: Uint8Array,
  assetId: string,
  opts: GlbSceneAssetOptions = {},
): AdaptedGlbAsset {
  const scene = parseGlbScene(bytes, opts);
  if (scene.submeshes.length === 0) {
    throw new Error(`adaptGlbScene("${assetId}"): GLB scene contains zero renderable submeshes`);
  }

  const selected = selectLodSubmeshes(assetId, scene.submeshes, opts.lodLevel);
  if (selected.length === 0) {
    throw new Error(`adaptGlbScene("${assetId}"): no submeshes selected`);
  }

  const mesh = mergeSubmeshes(assetId, selected);
  const colliders: AssetColliderMetadata[] = scene.colliders.map((c) => ({
    name: c.name,
    kind: "convex",
    center: [(c.aabbMin[0] + c.aabbMax[0]) * 0.5, (c.aabbMin[1] + c.aabbMax[1]) * 0.5, (c.aabbMin[2] + c.aabbMax[2]) * 0.5],
    halfExtents: [Math.max(0, (c.aabbMax[0] - c.aabbMin[0]) * 0.5), Math.max(0, (c.aabbMax[1] - c.aabbMin[1]) * 0.5), Math.max(0, (c.aabbMax[2] - c.aabbMin[2]) * 0.5)],
  }));

  let knownMaxDim: number | undefined = undefined;
  let allImageDimsKnown = scene.images.length > 0;
  for (const img of scene.images) {
    const dim = peekPngMaxDim(img.bytes);
    if (dim === undefined) {
      allImageDimsKnown = false;
    } else {
      knownMaxDim = knownMaxDim === undefined ? dim : Math.max(knownMaxDim, dim);
    }
  }

  const rawMatNames = scene.materials.map((m) => m.name);
  return {
    mesh,
    colliders,
    animations: scene.animations.map((a) => a.name),
    materials: rawMatNames,
    materialSlots: rawMatNames,
    hasTextures: scene.images.length > 0,
    ...(allImageDimsKnown && knownMaxDim !== undefined ? { textureMaxDim: knownMaxDim } : {}),
    ...(knownMaxDim !== undefined ? { minTextureMaxDim: knownMaxDim } : {}),
  };
}
