// Build-time zero-dependency asset cooker with fail-closed geometry/budget/collider enforcement,
// MegaBuf binary packing, structured manifest generation, and matching JS + zero-`any` `.d.ts` emission.

import {
  buildMegaBuf,
  type MegaBufBuildResult,
  type MegaBufManifest,
  type MegaBufMeshDesc,
} from "../mesh/codec.ts";
import {
  isAssetCatalog,
  resolveAsset,
  type AssetBudgetMetadata,
  type AssetCatalog,
  type AssetColliderMetadata,
  type AssetDefinition,
  type ResolvedAssetEntry,
} from "./catalog.ts";

export type CookViolationCode =
  | "duplicateId"
  | "emptyMesh"
  | "invalidIndices"
  | "maxVertices"
  | "maxTriangles"
  | "nonFinitePosition"
  | "invalidNormal"
  | "invalidUv"
  | "invalidColor"
  | "invalidCollider"
  | "maxBoundsExtent"
  | "groundingMinY"
  | "maxTextureDim";

export interface CookViolation {
  readonly assetId: string;
  readonly code: CookViolationCode;
  readonly message: string;
}

export class CookBudgetError extends Error {
  readonly violations: readonly CookViolation[];

  constructor(violations: readonly CookViolation[]) {
    const summary = violations.map((v) => `[${v.assetId}] ${v.code}: ${v.message}`).join("\n");
    super(`Asset cook failed (${violations.length} violation${violations.length === 1 ? "" : "s"}):\n${summary}`);
    this.name = "CookBudgetError";
    this.violations = violations;
  }
}

export interface CookAssetsOptions {
  readonly maxTriangles?: number;
  readonly maxVertices?: number;
  readonly maxBoundsExtent?: number;
  readonly groundingMinY?: number | null;
  readonly groundingTolerance?: number;
  readonly maxTextureDim?: number;
  readonly minNormalLength?: number;
}

export interface CookedAssetRecord {
  readonly id: string;
  readonly meshIndex: number;
  readonly mesh: MegaBufMeshDesc;
  readonly triangleCount: number;
  readonly colliders: readonly AssetColliderMetadata[];
  readonly animations: readonly string[];
  readonly materials: readonly string[];
  readonly poses: readonly string[];
  readonly tags: readonly string[];
}

export interface CookedAssetManifest {
  readonly format: "hull-assets-v1";
  readonly megaBuf: MegaBufManifest;
  readonly assets: readonly CookedAssetRecord[];
  readonly animationNames: readonly string[];
  readonly materialNames: readonly string[];
}

export interface CookAssetsResult {
  readonly megaBuf: MegaBufBuildResult;
  readonly manifest: CookedAssetManifest;
  readonly js: string;
  readonly dts: string;
}

const DEFAULT_MAX_TRIANGLES = 65536;
const DEFAULT_MAX_VERTICES = 65536;
const DEFAULT_MAX_BOUNDS_EXTENT = 256;
const DEFAULT_GROUNDING_TOLERANCE = 0.02;
const DEFAULT_MIN_NORMAL_LENGTH = 1e-4;

function requireFiniteNonNeg(val: number, name: string): number {
  if (!Number.isFinite(val) || val < 0) {
    throw new RangeError(`cookAssets: ${name} must be a finite number >= 0 (got ${val})`);
  }
  return val;
}

function isFiniteVec3(v: readonly [number, number, number] | undefined, positiveOnly: boolean): boolean {
  if (!Array.isArray(v) || v.length !== 3) return false;
  for (let i = 0; i < 3; i++) {
    const n = v[i];
    if (typeof n !== "number" || !Number.isFinite(n) || (positiveOnly && n <= 0)) return false;
  }
  return true;
}

function validateColliders(
  colliders: readonly AssetColliderMetadata[],
  fail: (code: CookViolationCode, message: string) => void,
): void {
  for (let i = 0; i < colliders.length; i++) {
    const c = colliders[i];
    if (!c || typeof c.name !== "string" || c.name.trim().length === 0) {
      fail("invalidCollider", `colliders[${i}] must have a non-empty name`);
      continue;
    }
    if (!isFiniteVec3(c.center, false)) {
      fail("invalidCollider", `colliders[${i}] ("${c.name}") center must be 3 finite numbers`);
      continue;
    }
    if (c.kind === "box") {
      if (!isFiniteVec3(c.halfExtents, true)) {
        fail("invalidCollider", `colliders[${i}] ("${c.name}") box halfExtents must be 3 finite numbers > 0`);
      }
    } else if (c.kind === "sphere") {
      if (typeof c.radius !== "number" || !Number.isFinite(c.radius) || c.radius <= 0) {
        fail("invalidCollider", `colliders[${i}] ("${c.name}") sphere radius must be finite > 0`);
      }
    } else if (c.kind === "capsule") {
      if (
        typeof c.radius !== "number" || !Number.isFinite(c.radius) || c.radius <= 0 ||
        typeof c.halfHeight !== "number" || !Number.isFinite(c.halfHeight) || c.halfHeight < 0
      ) {
        fail("invalidCollider", `colliders[${i}] ("${c.name}") capsule requires finite radius > 0 and halfHeight >= 0`);
      }
    } else if (c.kind === "convex") {
      if (c.halfExtents !== undefined && !isFiniteVec3(c.halfExtents, true)) {
        fail("invalidCollider", `colliders[${i}] ("${c.name}") convex halfExtents must be 3 finite numbers > 0`);
      }
    } else {
      fail("invalidCollider", `colliders[${i}] has unknown kind`);
    }
  }
}

function resolveEffectiveBudget(globalOpts: CookAssetsOptions, perAsset: AssetBudgetMetadata | undefined) {
  const maxTriangles = requireFiniteNonNeg(perAsset?.maxTriangles ?? globalOpts.maxTriangles ?? DEFAULT_MAX_TRIANGLES, "maxTriangles");
  const maxVertices = requireFiniteNonNeg(perAsset?.maxVertices ?? globalOpts.maxVertices ?? DEFAULT_MAX_VERTICES, "maxVertices");
  const maxBoundsExtent = requireFiniteNonNeg(perAsset?.maxBoundsExtent ?? globalOpts.maxBoundsExtent ?? DEFAULT_MAX_BOUNDS_EXTENT, "maxBoundsExtent");
  const groundingMinY = perAsset?.groundingMinY !== undefined ? perAsset.groundingMinY : (globalOpts.groundingMinY ?? null);
  if (groundingMinY !== null && !Number.isFinite(groundingMinY)) {
    throw new RangeError(`cookAssets: groundingMinY must be finite or null (got ${groundingMinY})`);
  }
  const groundingTolerance = requireFiniteNonNeg(perAsset?.groundingTolerance ?? globalOpts.groundingTolerance ?? DEFAULT_GROUNDING_TOLERANCE, "groundingTolerance");
  const rawMaxTex = perAsset?.maxTextureDim ?? globalOpts.maxTextureDim;
  if (rawMaxTex !== undefined && (!Number.isFinite(rawMaxTex) || rawMaxTex < 1)) {
    throw new RangeError(`cookAssets: maxTextureDim must be a finite number >= 1 (got ${rawMaxTex})`);
  }
  const minNormalLength = requireFiniteNonNeg(globalOpts.minNormalLength ?? DEFAULT_MIN_NORMAL_LENGTH, "minNormalLength");
  return { maxTriangles, maxVertices, maxBoundsExtent, groundingMinY, groundingTolerance, maxTextureDim: rawMaxTex, minNormalLength };
}

function validateAssetEntry(entry: ResolvedAssetEntry, globalOpts: CookAssetsOptions, violations: CookViolation[]): void {
  const b = resolveEffectiveBudget(globalOpts, entry.budget);
  const { positions, normals, uvsColors, indices } = entry.mesh;
  const fail = (code: CookViolationCode, message: string): void => {
    violations.push({ assetId: entry.id, code, message });
  };

  validateColliders(entry.colliders, fail);

  if (positions.length % 4 !== 0 || normals.length !== positions.length || uvsColors.length !== positions.length) {
    fail("emptyMesh", "positions, normals, and uvsColors must have matching vec4 lengths");
    return;
  }
  const vertexCount = positions.length / 4;
  const indexCount = indices.length;
  if (vertexCount === 0 || indexCount === 0) {
    fail("emptyMesh", `mesh must have >= 1 vertex and >= 3 indices (got v=${vertexCount}, i=${indexCount})`);
    return;
  }
  if (indexCount % 3 !== 0) fail("invalidIndices", `indexCount=${indexCount} is not a multiple of 3`);

  const triangleCount = Math.floor(indexCount / 3);
  if (vertexCount > b.maxVertices) fail("maxVertices", `vertexCount=${vertexCount} exceeds maxVertices=${b.maxVertices}`);
  if (triangleCount > b.maxTriangles) fail("maxTriangles", `triangleCount=${triangleCount} exceeds maxTriangles=${b.maxTriangles}`);

  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  let badPos = false, badNorm = false, badUv = false, badColor = false;

  for (let i = 0; i < vertexCount; i++) {
    const px = positions[i * 4] ?? 0, py = positions[i * 4 + 1] ?? 0, pz = positions[i * 4 + 2] ?? 0;
    if (!Number.isFinite(px) || !Number.isFinite(py) || !Number.isFinite(pz)) {
      if (!badPos) { badPos = true; fail("nonFinitePosition", `vertex ${i} has non-finite position (${px}, ${py}, ${pz})`); }
    } else {
      if (px < minX) minX = px; if (py < minY) minY = py; if (pz < minZ) minZ = pz;
      if (px > maxX) maxX = px; if (py > maxY) maxY = py; if (pz > maxZ) maxZ = pz;
    }

    const nx = normals[i * 4] ?? 0, ny = normals[i * 4 + 1] ?? 0, nz = normals[i * 4 + 2] ?? 0;
    if (!Number.isFinite(nx) || !Number.isFinite(ny) || !Number.isFinite(nz) || Math.hypot(nx, ny, nz) < b.minNormalLength) {
      if (!badNorm) { badNorm = true; fail("invalidNormal", `vertex ${i} has non-finite or near-zero normal (${nx}, ${ny}, ${nz})`); }
    }

    const u = uvsColors[i * 4] ?? 0, v = uvsColors[i * 4 + 1] ?? 0, matId = uvsColors[i * 4 + 3] ?? 0;
    if (!Number.isFinite(u) || !Number.isFinite(v) || !Number.isFinite(matId)) {
      if (!badUv) { badUv = true; fail("invalidUv", `vertex ${i} has non-finite UV/material lane (${u}, ${v}, mat=${matId})`); }
    }
    if (Number.isNaN(uvsColors[i * 4 + 2])) {
      if (!badColor) {
        badColor = true;
        fail("invalidColor", `vertex ${i} has NaN float bits in packed uvsColors.z (use packRgba8Safe)`);
      }
    }
  }

  for (let i = 0; i < indexCount; i++) {
    const idx = indices[i] ?? 0;
    if (idx >= vertexCount) { fail("invalidIndices", `index[${i}]=${idx} out of bounds for vertexCount=${vertexCount}`); break; }
  }

  if (!badPos) {
    const extent = Math.max(maxX - minX, maxY - minY, maxZ - minZ);
    if (extent > b.maxBoundsExtent) fail("maxBoundsExtent", `bounds extent ${extent.toFixed(4)} exceeds maxBoundsExtent=${b.maxBoundsExtent}`);
    if (b.groundingMinY !== null && Math.abs(minY - b.groundingMinY) > b.groundingTolerance) {
      fail("groundingMinY", `aabbMin.y=${minY.toFixed(4)} deviates from expected ${b.groundingMinY} by > ${b.groundingTolerance}`);
    }
  }

  if (entry.textureMaxDim !== undefined) {
    if (!Number.isFinite(entry.textureMaxDim) || entry.textureMaxDim < 1) {
      fail("maxTextureDim", `textureMaxDim=${entry.textureMaxDim} must be finite >= 1`);
    } else if (b.maxTextureDim !== undefined && entry.textureMaxDim > b.maxTextureDim) {
      fail("maxTextureDim", `textureMaxDim=${entry.textureMaxDim} exceeds cap ${b.maxTextureDim}`);
    }
  } else if (b.maxTextureDim !== undefined && entry.hasTextures) {
    fail("maxTextureDim", `asset references textures but textureMaxDim is unknown under cap ${b.maxTextureDim}`);
  }
}

function collectUniqueOrdered(lists: readonly (readonly string[])[]): readonly string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const list of lists) {
    for (const name of list) {
      if (name.length === 0 || seen.has(name)) continue;
      seen.add(name);
      out.push(name);
    }
  }
  return out;
}

function emitConstMapDts(constName: string, typeName: string, keys: readonly string[]): string[] {
  if (keys.length === 0) {
    return [`export declare const ${constName}: Readonly<Record<string, never>>;`, `export type ${typeName} = never;`];
  }
  const lines: string[] = [`export declare const ${constName}: {`];
  for (let i = 0; i < keys.length; i++) lines.push(`  readonly ${JSON.stringify(keys[i] ?? "")}: ${i};`);
  lines.push("};", `export type ${typeName} = keyof typeof ${constName};`);
  return lines;
}

function emitConstMapJs(constName: string, keys: readonly string[]): string[] {
  if (keys.length === 0) return [`export const ${constName} = Object.freeze({});`];
  const lines: string[] = [`export const ${constName} = Object.freeze({`];
  // Computed property names ensure keys like "__proto__" define own properties matching `.d.ts`.
  for (let i = 0; i < keys.length; i++) lines.push(`  [${JSON.stringify(keys[i] ?? "")}]: ${i},`);
  lines.push("});");
  return lines;
}

/** Emits strict zero-`any` TypeScript declarations matching `emitAssetsJs(manifest)`. */
export function emitAssetsDts(manifest: CookedAssetManifest): string {
  return [
    "// Generated by @hull-lang/engine core/assets/cook.ts (strict typed asset declarations).", "",
    ...emitConstMapDts("ASSET_IDS", "AssetId", manifest.assets.map((a) => a.id)), "",
    ...emitConstMapDts("ANIM_IDS", "AnimId", manifest.animationNames), "",
    ...emitConstMapDts("MAT_IDS", "MatId", manifest.materialNames), "",
  ].join("\n");
}

/** Emits matching runtime ESM JavaScript constants (`ASSET_IDS`, `ANIM_IDS`, `MAT_IDS`). */
export function emitAssetsJs(manifest: CookedAssetManifest): string {
  return [
    "// Generated by @hull-lang/engine core/assets/cook.ts (runtime asset ID tables).", "",
    ...emitConstMapJs("ASSET_IDS", manifest.assets.map((a) => a.id)), "",
    ...emitConstMapJs("ANIM_IDS", manifest.animationNames), "",
    ...emitConstMapJs("MAT_IDS", manifest.materialNames), "",
  ].join("\n");
}

/** Validates every asset fail-closed, packs MegaBuf (remapping material lanes to `MAT_IDS`), and emits JS + `.d.ts`. */
export function cookAssets(
  inputs: AssetCatalog | readonly (AssetDefinition | ResolvedAssetEntry)[],
  opts: CookAssetsOptions = {},
): CookAssetsResult {
  resolveEffectiveBudget(opts, undefined);
  const entries: ResolvedAssetEntry[] = isAssetCatalog(inputs) ? inputs.list().slice() : inputs.map((item) => resolveAsset(item));
  const violations: CookViolation[] = [], seenIds = new Set<string>();
  for (const entry of entries) {
    if (seenIds.has(entry.id)) { violations.push({ assetId: entry.id, code: "duplicateId", message: `duplicate asset id "${entry.id}"` }); continue; }
    seenIds.add(entry.id);
    validateAssetEntry(entry, opts, violations);
  }
  if (violations.length > 0) throw new CookBudgetError(violations);

  const materialNames = collectUniqueOrdered(entries.map((e) => e.materials));
  const globalMatIdx = new Map<string, number>();
  for (let i = 0; i < materialNames.length; i++) globalMatIdx.set(materialNames[i] ?? "", i);

  const remappedMeshes = entries.map((e) => {
    const slots = e.materialSlots.length > 0 ? e.materialSlots : e.materials;
    if (slots.length === 0) return e.mesh;
    const uvc = new Float32Array(e.mesh.uvsColors);
    for (let i = 3; i < uvc.length; i += 4) {
      const localIdx = Math.round(uvc[i] ?? -1), matName = localIdx >= 0 ? slots[localIdx] : undefined;
      const gIdx = matName !== undefined ? globalMatIdx.get(matName) : undefined;
      if (gIdx !== undefined) uvc[i] = gIdx;
    }
    return { ...e.mesh, uvsColors: uvc };
  });

  const megaBuf = buildMegaBuf(remappedMeshes);
  const assets: CookedAssetRecord[] = [];
  for (let i = 0; i < entries.length; i++) {
    const entry = entries[i], desc = megaBuf.manifest.meshes[i];
    if (!entry || !desc) continue;
    assets.push({
      id: entry.id, meshIndex: i, mesh: desc, triangleCount: Math.floor(desc.indexCount / 3),
      colliders: entry.colliders, animations: entry.animations, materials: entry.materials,
      poses: entry.poses.map((p) => p.name), tags: entry.tags,
    });
  }
  const manifest: CookedAssetManifest = {
    format: "hull-assets-v1", megaBuf: megaBuf.manifest, assets,
    animationNames: collectUniqueOrdered(assets.map((a) => a.animations)), materialNames,
  };
  return { megaBuf, manifest, js: emitAssetsJs(manifest), dts: emitAssetsDts(manifest) };
}
