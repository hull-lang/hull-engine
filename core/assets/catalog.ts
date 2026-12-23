// Typed domain-neutral AssetCatalog registry supporting procedural MegaBuf meshes, raw GLB 2.0
// binaries (via core/mesh/glb or pluggable glTF scene adapters), custom `.hull?render` pose passes,
// named pose specs, and discriminated collider/budget metadata.

import type { MegaBufBuildResult, MegaBufMeshDesc, MegaBufMeshInput } from "../mesh/codec.ts";
import { parseGlb, type ParseGlbOptions } from "../mesh/glb.ts";
import { detectGlbTextures, inspectRawGlbForBudget } from "./glb_inspect.ts";
import { adaptGlbScene, type GlbSceneAssetOptions } from "./glb_scene_adapter.ts";

export { adaptGlbScene, type GlbSceneAssetOptions } from "./glb_scene_adapter.ts";

export type AssetColliderMetadata =
  | {
      readonly name: string;
      readonly kind: "box";
      readonly center: readonly [number, number, number];
      readonly halfExtents: readonly [number, number, number];
    }
  | {
      readonly name: string;
      readonly kind: "sphere";
      readonly center: readonly [number, number, number];
      readonly radius: number;
    }
  | {
      readonly name: string;
      readonly kind: "capsule";
      readonly center: readonly [number, number, number];
      readonly radius: number;
      readonly halfHeight: number;
    }
  | {
      readonly name: string;
      readonly kind: "convex";
      readonly center: readonly [number, number, number];
      readonly halfExtents?: readonly [number, number, number];
    };

export interface AssetBudgetMetadata {
  readonly maxTriangles?: number;
  readonly maxVertices?: number;
  readonly maxBoundsExtent?: number;
  readonly groundingMinY?: number | null;
  readonly groundingTolerance?: number;
  readonly maxTextureDim?: number;
}

export interface TurntableCameraOverride {
  readonly yawRad?: number;
  readonly pitchRad?: number;
  readonly distanceScale?: number;
}

export interface AssetPoseSpec {
  readonly name: string;
  readonly clip?: string;
  readonly timeSec?: number;
  readonly params?: Readonly<Record<string, number>>;
  readonly uniforms?: Float32Array;
  readonly view?: TurntableCameraOverride;
}

export interface AdaptedGlbAsset {
  readonly mesh: MegaBufMeshInput;
  readonly colliders?: readonly AssetColliderMetadata[];
  readonly animations?: readonly string[];
  readonly materials?: readonly string[];
  /** Preserves original glTF material slot order (including duplicate names) for vertex lane remapping. */
  readonly materialSlots?: readonly string[];
  readonly textureMaxDim?: number;
  /** Lower bound on embedded texture dimensions (e.g. from decoded PNG headers alongside non-PNGs). */
  readonly minTextureMaxDim?: number;
  readonly hasTextures?: boolean;
}

export type GlbSceneAdapter = (bytes: Uint8Array, assetId: string) => AdaptedGlbAsset;

export interface ProceduralAssetSource {
  readonly kind: "procedural";
  readonly mesh: MegaBufMeshInput;
}

export interface GlbAssetSource {
  readonly kind: "glb";
  readonly bytes: Uint8Array | ArrayBuffer;
  /** Explicit legacy single-primitive parser options (uses `parseGlb`). Omit to use full `parseGlbScene`. */
  readonly parseOptions?: ParseGlbOptions;
  /** Full glTF 2.0 scene options (used by default via `parseGlbScene` when `adapter`/`parseOptions` are omitted). */
  readonly sceneOptions?: GlbSceneAssetOptions;
  readonly adapter?: GlbSceneAdapter;
}

export type AssetSource = ProceduralAssetSource | GlbAssetSource;

export interface AssetPoseRenderContext {
  readonly device: GPUDevice;
  readonly format: GPUTextureFormat;
  readonly depthFormat: GPUTextureFormat;
  readonly sampleCount: 1 | 4;
  readonly asset: ResolvedAssetEntry;
  readonly mesh: MegaBufMeshDesc;
  readonly megaBuf: MegaBufBuildResult;
  readonly positionsBuffer: GPUBuffer;
  readonly normalsBuffer: GPUBuffer;
  readonly uvsColorsBuffer: GPUBuffer;
  readonly indicesBuffer: GPUBuffer;
}

export interface AssetPoseFrame {
  readonly pose: AssetPoseSpec;
  readonly poseIndex: number;
  readonly viewProj: Float32Array;
  readonly view: Float32Array;
  readonly proj: Float32Array;
  readonly camPos: readonly [number, number, number];
  readonly target: readonly [number, number, number];
  readonly boundsRadius: number;
  readonly encodeSrgb: boolean;
}

export interface AssetPosePass {
  update(frame: AssetPoseFrame): void;
  draw(pass: GPURenderPassEncoder): void;
  dispose(): void;
}

export type AssetPosePassFactory = (ctx: AssetPoseRenderContext) => AssetPosePass;

export interface AssetDefinition<TId extends string = string> {
  readonly id: TId;
  readonly source: AssetSource;
  readonly poses?: readonly AssetPoseSpec[];
  readonly createPosePass?: AssetPosePassFactory;
  readonly colliders?: readonly AssetColliderMetadata[];
  readonly animations?: readonly string[];
  readonly materials?: readonly string[];
  readonly textureMaxDim?: number;
  readonly hasTextures?: boolean;
  readonly budget?: AssetBudgetMetadata;
  readonly tags?: readonly string[];
}

export interface ResolvedAssetEntry<TId extends string = string> {
  readonly kind: "resolved_asset";
  readonly id: TId;
  readonly mesh: MegaBufMeshInput;
  readonly poses: readonly AssetPoseSpec[];
  readonly createPosePass: AssetPosePassFactory | undefined;
  readonly colliders: readonly AssetColliderMetadata[];
  readonly animations: readonly string[];
  readonly materials: readonly string[];
  readonly materialSlots: readonly string[];
  readonly textureMaxDim: number | undefined;
  readonly hasTextures: boolean;
  readonly budget: AssetBudgetMetadata | undefined;
  readonly tags: readonly string[];
}

export interface AssetCatalog<TId extends string = string> {
  readonly kind: "asset_catalog";
  readonly ids: readonly TId[];
  readonly size: number;
  has(id: string): id is TId;
  get(id: TId): ResolvedAssetEntry<TId>;
  list(): readonly ResolvedAssetEntry<TId>[];
  byTag(tag: string): readonly ResolvedAssetEntry<TId>[];
}

function assertNonEmptyId(id: string, ctx: string): void {
  if (typeof id !== "string" || id.trim().length === 0) {
    throw new Error(`${ctx}: asset id must be a non-empty string`);
  }
}

function validatePoses(assetId: string, poses: readonly AssetPoseSpec[] | undefined, ctx: string): void {
  if (poses === undefined) return;
  const poseNames = new Set<string>();
  for (let i = 0; i < poses.length; i++) {
    const p = poses[i];
    if (!p || typeof p.name !== "string" || p.name.trim().length === 0) {
      throw new Error(`${ctx}("${assetId}"): poses[${i}].name must be non-empty`);
    }
    if (poseNames.has(p.name)) {
      throw new Error(`${ctx}("${assetId}"): duplicate pose name "${p.name}"`);
    }
    poseNames.add(p.name);
  }
}

function dedupeStrings(values: readonly string[]): readonly string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const v of values) {
    if (v.length === 0 || seen.has(v)) continue;
    seen.add(v);
    out.push(v);
  }
  return out;
}

/** Validates and returns a strongly typed AssetDefinition preserving its literal `id`. */
export function defineAsset<const TId extends string>(def: AssetDefinition<TId>): AssetDefinition<TId> {
  assertNonEmptyId(def.id, "defineAsset");
  validatePoses(def.id, def.poses, "defineAsset");
  return def;
}

/** Resolves an AssetDefinition (parsing raw GLB bytes when needed) into a normalized entry. */
export function resolveAsset<TId extends string>(
  def: AssetDefinition<TId> | ResolvedAssetEntry<TId>,
): ResolvedAssetEntry<TId> {
  if (isResolvedAssetEntry(def)) return def;
  assertNonEmptyId(def.id, "resolveAsset");
  validatePoses(def.id, def.poses, "resolveAsset");

  let mesh: MegaBufMeshInput;
  let adaptedColliders: readonly AssetColliderMetadata[] = [];
  let adaptedAnimations: readonly string[] = [];
  let adaptedMaterials: readonly string[] = [];
  let adaptedMaterialSlots: readonly string[] | undefined = undefined;
  let adaptedTexMaxDim: number | undefined = undefined;
  let adaptedMinTexMaxDim: number | undefined = undefined;
  let detectedTextures = false;

  if (def.source.kind === "procedural") {
    mesh = { ...def.source.mesh, name: def.id };
  } else {
    const bytes = def.source.bytes instanceof Uint8Array ? def.source.bytes : new Uint8Array(def.source.bytes);
    if (def.source.adapter !== undefined) {
      const adapted = def.source.adapter(bytes, def.id);
      mesh = { ...adapted.mesh, name: def.id };
      adaptedColliders = adapted.colliders ?? [];
      adaptedAnimations = adapted.animations ?? [];
      adaptedMaterials = adapted.materials ?? [];
      adaptedMaterialSlots = adapted.materialSlots;
      adaptedTexMaxDim = adapted.textureMaxDim;
      adaptedMinTexMaxDim = adapted.minTextureMaxDim;
      detectedTextures = adapted.hasTextures ?? (adaptedTexMaxDim !== undefined || detectGlbTextures(bytes));
    } else if (def.source.parseOptions !== undefined) {
      detectedTextures = inspectRawGlbForBudget(bytes, def.id, def.source.parseOptions).hasTextures;
      const parsed = parseGlb(bytes, { ...def.source.parseOptions, name: def.id });
      mesh = {
        name: def.id,
        positions: parsed.positions,
        normals: parsed.normals,
        uvsColors: parsed.uvsColors,
        indices: parsed.indices,
      };
    } else {
      const adapted = adaptGlbScene(bytes, def.id, def.source.sceneOptions);
      mesh = { ...adapted.mesh, name: def.id };
      adaptedColliders = adapted.colliders ?? [];
      adaptedAnimations = adapted.animations ?? [];
      adaptedMaterials = adapted.materials ?? [];
      adaptedMaterialSlots = adapted.materialSlots;
      adaptedTexMaxDim = adapted.textureMaxDim;
      adaptedMinTexMaxDim = adapted.minTextureMaxDim;
      detectedTextures = adapted.hasTextures === true;
    }
  }

  let textureMaxDim =
    def.textureMaxDim !== undefined && adaptedTexMaxDim !== undefined
      ? (!Number.isFinite(adaptedTexMaxDim) || adaptedTexMaxDim < 1
          ? adaptedTexMaxDim
          : !Number.isFinite(def.textureMaxDim) || def.textureMaxDim < 1
            ? def.textureMaxDim
            : Math.max(def.textureMaxDim, adaptedTexMaxDim))
      : (def.textureMaxDim ?? adaptedTexMaxDim);
  if (
    textureMaxDim !== undefined &&
    Number.isFinite(textureMaxDim) &&
    textureMaxDim >= 1 &&
    adaptedMinTexMaxDim !== undefined &&
    Number.isFinite(adaptedMinTexMaxDim) &&
    adaptedMinTexMaxDim > textureMaxDim
  ) {
    textureMaxDim = adaptedMinTexMaxDim;
  }

  return {
    kind: "resolved_asset",
    id: def.id,
    mesh,
    poses: def.poses ? def.poses.slice() : [],
    createPosePass: def.createPosePass,
    colliders: [...adaptedColliders, ...(def.colliders ?? [])],
    animations: dedupeStrings([...adaptedAnimations, ...(def.animations ?? [])]),
    materials: dedupeStrings([...adaptedMaterials, ...(def.materials ?? [])]),
    materialSlots: adaptedMaterialSlots ?? [...adaptedMaterials, ...(def.materials ?? [])],
    textureMaxDim,
    hasTextures: def.hasTextures === true || detectedTextures || textureMaxDim !== undefined,
    budget: def.budget,
    tags: dedupeStrings(def.tags ?? []),
  };
}

export function isResolvedAssetEntry<TId extends string = string>(
  v: AssetDefinition<TId> | ResolvedAssetEntry<TId>,
): v is ResolvedAssetEntry<TId> {
  return "kind" in v && v.kind === "resolved_asset";
}

export function isAssetCatalog(v: unknown): v is AssetCatalog {
  return typeof v === "object" && v !== null && !Array.isArray(v) && "kind" in v && v.kind === "asset_catalog";
}

/** Creates an immutable, fail-closed AssetCatalog resolving all registered assets eagerly. */
export function createAssetCatalog<const TId extends string>(
  defs: readonly AssetDefinition<TId>[],
): AssetCatalog<TId> {
  const byId = new Map<string, ResolvedAssetEntry<TId>>();
  const ordered: ResolvedAssetEntry<TId>[] = [];
  const ids: TId[] = [];
  for (let i = 0; i < defs.length; i++) {
    const raw = defs[i];
    if (!raw) continue;
    const entry = resolveAsset(raw);
    if (byId.has(entry.id)) throw new Error(`createAssetCatalog: duplicate asset id "${entry.id}"`);
    byId.set(entry.id, entry);
    ordered.push(entry);
    ids.push(entry.id);
  }
  return {
    kind: "asset_catalog",
    ids,
    size: ordered.length,
    has(id: string): id is TId { return byId.has(id); },
    get(id: TId): ResolvedAssetEntry<TId> {
      const found = byId.get(id);
      if (!found) throw new Error(`AssetCatalog: unknown asset id "${id}"`);
      return found;
    },
    list(): readonly ResolvedAssetEntry<TId>[] { return ordered; },
    byTag(tag: string): readonly ResolvedAssetEntry<TId>[] { return ordered.filter((e) => e.tags.includes(tag)); },
  };
}
