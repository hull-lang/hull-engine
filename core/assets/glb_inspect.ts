// Fail-closed GLB 2.0 JSON inspector checking node transforms, primitive mode, multi-mesh/prim
// coverage, and texture/image presence so raw GLBs cannot silently bypass asset cook budgets.

import type { ParseGlbOptions } from "../mesh/glb.ts";

const GLB_MAGIC = 0x46546c67;
const CHUNK_JSON = 0x4e4f534a;
const GLTF_MODE_TRIANGLES = 4;
const EPS = 1e-6;

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function readGlbJsonRoot(bytes: Uint8Array): Record<string, unknown> | null {
  if (bytes.byteLength < 28) return null;
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (dv.getUint32(0, true) !== GLB_MAGIC || dv.getUint32(16, true) !== CHUNK_JSON) return null;
  const jsonLen = dv.getUint32(12, true);
  if (20 + jsonLen > bytes.byteLength) return null;
  const raw: unknown = JSON.parse(new TextDecoder().decode(bytes.subarray(20, 20 + jsonLen)));
  return isRecord(raw) ? raw : null;
}

function isVecClose(val: unknown, expected: readonly number[]): boolean {
  if (!Array.isArray(val) || val.length !== expected.length) return false;
  for (let i = 0; i < expected.length; i++) {
    const a = val[i];
    const b = expected[i] ?? 0;
    if (typeof a !== "number" || !Number.isFinite(a) || Math.abs(a - b) > EPS) return false;
  }
  return true;
}

const IDENTITY_MAT4: readonly number[] = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];

function hasNonIdentityTransform(node: Record<string, unknown>): boolean {
  if (node["matrix"] !== undefined && !isVecClose(node["matrix"], IDENTITY_MAT4)) return true;
  if (node["translation"] !== undefined && !isVecClose(node["translation"], [0, 0, 0])) return true;
  if (node["scale"] !== undefined && !isVecClose(node["scale"], [1, 1, 1])) return true;
  if (node["rotation"] !== undefined) {
    const isPosId = isVecClose(node["rotation"], [0, 0, 0, 1]);
    const isNegId = isVecClose(node["rotation"], [0, 0, 0, -1]);
    if (!isPosId && !isNegId) return true;
  }
  return false;
}

/** Detects whether a GLB 2.0 JSON chunk references any `images` or `textures`. */
export function detectGlbTextures(bytes: Uint8Array): boolean {
  const root = readGlbJsonRoot(bytes);
  if (!root) return false;
  const images = root["images"];
  const textures = root["textures"];
  return (Array.isArray(images) && images.length > 0) || (Array.isArray(textures) && textures.length > 0);
}

/**
 * Validates raw GLB 2.0 scene invariants when no `GlbSceneAdapter` is supplied:
 * rejects multi-mesh/multi-primitive GLBs without explicit selection, non-TRIANGLES primitive
 * modes, and non-identity transforms on the target mesh's node or any of its ancestors.
 */
export function inspectRawGlbForBudget(
  bytes: Uint8Array,
  assetId: string,
  parseOptions: ParseGlbOptions | undefined,
): { readonly hasTextures: boolean } {
  const root = readGlbJsonRoot(bytes);
  if (!root) return { hasTextures: false };

  const meshIdx = parseOptions?.meshIndex ?? 0;
  const primIdx = parseOptions?.primitiveIndex ?? 0;

  const meshes = root["meshes"];
  if (Array.isArray(meshes)) {
    if (meshes.length > 1 && parseOptions?.meshIndex === undefined) {
      throw new Error(
        `resolveAsset("${assetId}"): raw GLB has ${meshes.length} meshes; pass parseOptions.meshIndex or a GlbSceneAdapter`,
      );
    }
    const targetMesh = meshes[meshIdx];
    if (isRecord(targetMesh) && Array.isArray(targetMesh["primitives"])) {
      const prims = targetMesh["primitives"];
      if (prims.length > 1 && parseOptions?.primitiveIndex === undefined) {
        throw new Error(
          `resolveAsset("${assetId}"): raw GLB mesh has ${prims.length} primitives; pass parseOptions.primitiveIndex or a GlbSceneAdapter`,
        );
      }
      const prim = prims[primIdx];
      if (isRecord(prim) && prim["mode"] !== undefined && prim["mode"] !== GLTF_MODE_TRIANGLES) {
        throw new Error(
          `resolveAsset("${assetId}"): raw GLB primitive mode=${String(prim["mode"])} is not TRIANGLES (4); supply a GlbSceneAdapter`,
        );
      }
    }
  }

  const nodesRaw = root["nodes"];
  if (Array.isArray(nodesRaw)) {
    const parentOf = new Map<number, number>();
    for (let i = 0; i < nodesRaw.length; i++) {
      const n = nodesRaw[i];
      if (!isRecord(n) || !Array.isArray(n["children"])) continue;
      for (const child of n["children"]) {
        if (typeof child === "number" && Number.isInteger(child) && child >= 0 && child < nodesRaw.length) {
          parentOf.set(child, i);
        }
      }
    }
    for (let i = 0; i < nodesRaw.length; i++) {
      const n = nodesRaw[i];
      if (!isRecord(n) || n["mesh"] !== meshIdx) continue;
      const visited = new Set<number>();
      let cur: number | undefined = i;
      while (cur !== undefined && !visited.has(cur)) {
        visited.add(cur);
        const curNode = nodesRaw[cur];
        if (isRecord(curNode) && hasNonIdentityTransform(curNode)) {
          throw new Error(
            `resolveAsset("${assetId}"): raw GLB node[${cur}] has non-identity transform; bake transforms or supply a GlbSceneAdapter`,
          );
        }
        cur = parentOf.get(cur);
      }
    }
  }

  const images = root["images"];
  const textures = root["textures"];
  const hasTextures =
    (Array.isArray(images) && images.length > 0) ||
    (Array.isArray(textures) && textures.length > 0);
  return { hasTextures };
}
